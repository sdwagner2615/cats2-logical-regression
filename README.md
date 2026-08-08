# cats2-logical-regression

I built this project to trigger smart home actions (like opening a pet door or a feeder) based on the specific identity of a cat in a video stream.

Initially, I tried training a YOLOv5 model (similar to my [arduino-mqtt-wmd](https://github.com/sdwagner2615/arduino-mqtt-wmd) project), but it required thousands of labeled images and struggled with high false-positive rates. To create a system that was faster to train and more robust, I pivoted to using **DINOv2** embeddings combined with a simple **Logistic Regression** classifier instead of a heavy end-to-end model.

## How I built it

I split the pipeline into three main parts:

1.  **Embedding Generation**: I use a pre-trained DINOv2 model to turn images of my cats into feature vectors. This turns visual appearance into a mathematical space where similar-looking cats are grouped together.
2.  **Training**: I train a Logistic Regression model on those vectors. Since the embeddings do most of the heavy lifting, the classifier itself is tiny and runs extremely quickly.
3.  **Real-time Detection & Action**: 
    *   I use **YOLO11** to detect "cats" in the RTSP stream.
    *   When a cat is detected, I crop that area and pass it through the DINOv2 + Logistic Regression pipeline.
    *   If the confidence is high enough, I trigger an action in **Home Assistant** (e.g., opening or closing a cover).

## Tech Stack

*   **ML/AI**: PyTorch, `timm` (DINOv2), Ultralytics (YOLO11), Scikit-learn
*   **App**: FastAPI, OpenCV, Pillow
*   **DevOps**: Docker, Docker Compose, Makefile

## How to replicate my setup

### 1. Preparing the data

To get my training data ready, I didn't manually organize photos. Instead, I leveraged existing YOLOv5 training data. I wrote the `extract-dataset.py` script to automatically crop the labeled objects and organize them into the correct directory structure:

```bash
# Extract crops from a YOLO dataset
python extract-dataset.py /path/to/your/yolo_dataset --output training-data
```

This script parses the `data.yaml`, extracts the bounding boxes, applies a bit of padding for better context, and saves the crops into `training-data/<class_name>/`.

### 2. Training the model

I used a `Makefile` to handle the Dockerized training workflow:

```bash
# 1. Generate embeddings
make embeddings TRAINING_DATA_DIR=training-data

# 2. Train the classifier
# (Replace <embeddings_file> with the generated .npz file)
make training EMBEDDINGS_OUTPUT=cat_embeddings_v0.npz
```

### 3. Running the detection app

To run the app, I first configured the settings and then launched everything with Docker Compose:

1.  **Configure**: Copy `detection-app/config.yaml.example` to `detection-app/config.yaml` and add your RTSP URL, Home Assistant token, and the entity you want to control.
2.  **Launch**:
    ```bash
    cd detection-app
    docker compose up --build -d
    ```

The live stream is available at `http://localhost:8000/monitor`.

## Configuration

The behavior is controlled via `detection-app/config.yaml`:
*   `rtsp_url`: The camera stream source.
*   `fixed_point`: X/Y coordinates to prioritize detections (e.g., where the pet door is located).
*   `prediction_threshold`: How confident the classifier needs to be before I trigger an action.
*   `homeassistant`: Connection details and the `cover_entity` to control.

