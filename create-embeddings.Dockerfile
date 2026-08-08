# Ensure we are using a version of pytorch/cuda that is compatible with my Nvidia P4 (Pascal).
FROM pytorch/pytorch:2.6.0-cuda12.6-cudnn9-runtime

WORKDIR /app

RUN pip install timm pillow tqdm numpy
COPY create-embeddings.py /app/

ENTRYPOINT ["python", "/app/create-embeddings.py"]
CMD ["-h"]
