# Ensure we are using a version of pytorch/cuda that is compatible with my Nvidia P4 (Pascal).
FROM pytorch/pytorch:2.6.0-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1-mesa-glx \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip \
    && pip install --no-cache-dir \
        "numpy<2" \
        "scikit-learn>=1.6" \
        "joblib>=1.4" \
        "timm" \
        "pillow>=10.3.0"

COPY train.py /app/train.py

ENTRYPOINT ["python3", "/app/train.py"]
CMD ["-h"]
