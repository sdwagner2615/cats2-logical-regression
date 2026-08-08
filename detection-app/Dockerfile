# Ensure we are using a version of pytorch/cuda that is compatible with my Nvidia P4 (Pascal).
FROM pytorch/pytorch:2.6.0-cuda12.6-cudnn9-runtime

# Set working directory
WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive

# Set environment variable to fix OpenCV RTSP issue where it tries to use UDP by default
# https://github.com/opencv/opencv/issues/27091
# Only needed for opencv version 4.11.0 and above
#ENV OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_flags;tcp"

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1-mesa-glx \
    iputils-ping \
    netcat-openbsd \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt ./requirements.txt
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application files and required assets
COPY . ./

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
