import os
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from rtsp_health import rtsp_health_monitor
import cv2
import yaml
import torch
import threading
import time
import warnings
import logging
import homeassistant
import joblib
import numpy as np
from PIL import Image
import timm
from ultralytics import YOLO

# Suppress deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning)

app = FastAPI()

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(module)s:%(lineno)d - %(message)s')
logger = logging.getLogger(__name__)

# Load configuration file
with open('config.yaml') as f:
    config = yaml.safe_load(f)
cover_entity = config['homeassistant']['cover_entity']

# Configure log level from environment or config
log_level_name = os.environ.get('LOG_LEVEL', config.get('log_level', 'INFO')).upper()
log_level = getattr(logging, log_level_name, logging.INFO)
logger.setLevel(log_level)

ultralytics_logger = logging.getLogger('ultralytics')
if log_level == logging.DEBUG:
    ultralytics_logger.setLevel(logging.DEBUG)
else:
    ultralytics_logger.setLevel(logging.WARNING)

try:
    from ultralytics.utils import LOGGER as ULTRALYTICS_LOGGER
    if log_level == logging.DEBUG:
        ULTRALYTICS_LOGGER.setLevel(logging.DEBUG)
    else:
        ULTRALYTICS_LOGGER.setLevel(logging.WARNING)
except Exception:
    pass

# Load YOLO and classifier models
prediction_threshold = float(config.get('prediction_threshold', 0.95))
detector_confidence = float(config.get('detector_confidence', 0.25))

logger.info("Loading YOLO11 detector")
yolo_model = YOLO("yolo11m.pt")

logger.info("Loading DINOv2 embedding model")
device = "cuda" if torch.cuda.is_available() else "cpu"
embedding_model = timm.create_model("vit_base_patch14_dinov2", pretrained=True, num_classes=0)
embedding_model.eval()
embedding_model.to(device)
embedding_model_cfg = timm.data.resolve_model_data_config(embedding_model)
embedding_transform = timm.data.create_transform(**embedding_model_cfg, is_training=False)

logger.info("Loading cat classifier")
classifier_path = os.path.join(os.getcwd(), "cat_classifier.joblib")
if not os.path.exists(classifier_path):
    raise FileNotFoundError(f"Classifier not found at {classifier_path}")
classifier_bundle = joblib.load(classifier_path)
classifier = classifier_bundle["pipeline"]
class_names = classifier_bundle["class_names"]

# Setup detection label callbacks
callbacks: dict[str, callable] = {
    'madisyn': lambda: homeassistant.open_cover(cover_entity),
    'orion': lambda: homeassistant.close_cover(cover_entity),
}

running = False
latest_frame = None
latest_labeled_frame = None
last_action = None

high_detection_rate = 15
low_detection_rate = 2

def _stop_detection():
    global running
    running = False

    global latest_frame
    latest_frame = None

def _get_video_capture():
    logger.info(f"Attempting to open RTSP stream")
    cap = cv2.VideoCapture(config['rtsp_url'])
    logger.info(f"Video stream opened successfully: {cap.isOpened()}")
    if not cap.isOpened():
        logger.error("Cannot open video stream")
        cap = None
        return None
    return cap

def _stream_reader():
    global latest_frame
    cap = None
    while True:
        try:
            if cap is None:
                cap = _get_video_capture()
            ret, frame = cap.read()

            # If we fail to read a frame, try reopening the stream
            if not ret:
                logger.error("Failed to read frame")
                cap = _get_video_capture()  # Try to reopen the stream
                continue

            latest_frame = frame.copy()  # Update latest frame for streaming
        except Exception as e:
            logger.error(f"Error reading from stream: {e}")
            time.sleep(30) # Wait before retrying to avoid tight error loop
            cap = None

def _extract_embedding_from_frame(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    tensor = embedding_transform(pil_image).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = embedding_model(tensor)
    return embedding.squeeze(0).cpu().numpy().astype(np.float32)


def _classify_cropped_cat(frame, box):
    x1, y1, x2, y2 = box
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = max(0, int(x2))
    y2 = max(0, int(y2))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    embedding = _extract_embedding_from_frame(crop)
    embedding_vector = embedding.reshape(1, -1)

    predicted_index = int(classifier.predict(embedding_vector)[0])
    probabilities = classifier.predict_proba(embedding_vector)[0]
    confidence = float(probabilities[predicted_index])
    predicted_name = str(class_names[predicted_index]) if predicted_index < len(class_names) else str(predicted_index)

    return predicted_name, confidence, (x1, y1, x2, y2)


def _distance_to_fixed_point(box):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    fx = config['fixed_point']['x']
    fy = config['fixed_point']['y']
    return ((cx - fx) ** 2 + (cy - fy) ** 2) ** 0.5


def detection_loop():
    global running
    global latest_frame
    global latest_labeled_frame
    global last_action

    no_detection_start = None
    while True:
        # Introduce a slight delay based on our desired frame processing rate to avoid maxing out CPU
        _time_to_wait = 1.0 / (high_detection_rate if running else low_detection_rate)
        time.sleep(_time_to_wait)

        logger.debug(f"Running: {running}, Loop wait time: {_time_to_wait:.3f}s")

        _current_frame = latest_frame
        if _current_frame is None:
            logger.debug("No frame available yet, waiting 5 seconds.")
            time.sleep(5)  # Sleep briefly to avoid tight loop when no frames are available
            continue

        _model_start = time.time()
        results = yolo_model(_current_frame, stream=False, conf=detector_confidence, classes=[16], imgsz=640)
        logger.debug(f"Model inference time: {time.time() - _model_start:.3f} seconds")

        detections = []
        for result in results:
            for box in result.boxes:
                confidence = float(box.conf[0]) if hasattr(box.conf, '__len__') else float(box.conf)
                if confidence < detector_confidence:
                    continue

                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].cpu().tolist()]
                classification = _classify_cropped_cat(_current_frame, (x1, y1, x2, y2))
                if classification is None:
                    continue

                predicted_name, probability, _ = classification
                if predicted_name not in callbacks:
                    continue

                detections.append((predicted_name, probability, x1, y1, x2, y2))
        if detections:
            yolo_labels = [result.names[int(box.cls[0])] for result in results for box in result.boxes]
            logger.info(f"Yolo Labels: {yolo_labels}")
            logger.debug(f"Detections: {detections}")
            if not running:
                running = True
                logger.info("Detection started due to new detection")

            no_detection_start = None

            # Prefer our closest valid cat among predictions that pass the confidence threshold.
            valid_detections = [det for det in detections if det[1] >= prediction_threshold]

            if valid_detections:
                predicted_name, probability, x1, y1, x2, y2 = min(
                    valid_detections,
                    key=lambda item: _distance_to_fixed_point(item[2:])
                )
            else:
                predicted_name, probability, x1, y1, x2, y2 = max(detections, key=lambda item: item[1])

            # Draw detection overlays
            for name, conf, box_x1, box_y1, box_x2, box_y2 in detections:
                color = (0, 255, 0) if name == predicted_name else (255, 0, 0)
                cv2.rectangle(_current_frame, (int(box_x1), int(box_y1)), (int(box_x2), int(box_y2)), color, 2)
                cv2.putText(_current_frame, f"{name} ({conf:.2f})", (int(box_x1), int(box_y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            fx, fy = config['fixed_point']['x'], config['fixed_point']['y']
            cv2.circle(_current_frame, (int(fx), int(fy)), 10, (0, 0, 255), -1)
            cv2.putText(_current_frame, "Fixed Point", (int(fx) + 15, int(fy)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            if probability >= prediction_threshold:
                logger.info(f"Successful classification: {predicted_name} at {probability:.2f}")
                action = "open" if predicted_name == "madisyn" else "close" if predicted_name == "orion" else None
                if action is not None:
                    if last_action != action:
                        logger.info(f"{predicted_name} predicted with {probability:.2f}; triggering {action}")
                        if action == "open":
                            homeassistant.open_cover(cover_entity)
                        else:
                            homeassistant.close_cover(cover_entity)
                        last_action = action
                    else:
                        logger.debug(f"Skipping repeated {action} action for {predicted_name}")
                else:
                    logger.debug(f"Classifier returned unsupported label: {predicted_name}")
            else:
                logger.debug(f"Prediction confidence {probability:.2f} below threshold {prediction_threshold:.2f}")
        else:
            if running:
                if no_detection_start is None:
                    no_detection_start = time.time()
                elif time.time() - no_detection_start > config['no_detection_timeout']:
                    logger.info("No detections for configured timeout, reducing inference rate.")
                    running = False
                    no_detection_start = None

        # Update latest labeled frame for streaming
        latest_labeled_frame = _current_frame

@app.post("/start")
def start_detection():
    global running
    if not running:
        running = True
        return {"status": "Detection started"}
    return {"status": "Detection already running"}

@app.post("/stop")
def stop_detection():
    _stop_detection()
    return {"status": "Detection stopped"}

@app.get("/status")
def get_status():
    return {"running": running}

def generate_frames():
    while True:
        frame = latest_labeled_frame
        ret, buffer = cv2.imencode('.jpg', frame)
        if ret:
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.get("/monitor")
def monitor():
    if latest_labeled_frame is None:
        return HTMLResponse(content="<html><body><h1>No video feed available</h1></body></html>", status_code=404)
    return StreamingResponse(generate_frames(), media_type='multipart/x-mixed-replace; boundary=frame', headers={"Cache-Control": "no-cache"})

@app.on_event("startup")
async def startup_event():
    logger = logging.getLogger("uvicorn.access")
    console_formatter = uvicorn.logging.ColourizedFormatter(
        "{asctime} {levelprefix} : {message}",
        style="{", use_colors=True)
    logger.handlers[0].setFormatter(console_formatter)

@app.on_event("startup")
def start_background_tasks():
    def unhealthy_callback():
        # If we can't ping the RTSP host, stop detection and close the cover.
        _stop_detection()
        homeassistant.close_cover(cover_entity)

    threading.Thread(
        target=rtsp_health_monitor,
        daemon=True,
        args=(config['rtsp_url'], unhealthy_callback)
    ).start()
    threading.Thread(
        target=_stream_reader,
        daemon=True
    ).start()
    threading.Thread(
        target=detection_loop,
        daemon=True
    ).start()



