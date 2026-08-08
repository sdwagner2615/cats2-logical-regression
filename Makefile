.PHONY: help embeddings-container embeddings training-container training

ROOT_DIR := $(CURDIR)
MOUNT_DIR := /mount
TRAINING_DATA_DIR ?= training-data
TIMESTAMP := $(shell date +%Y%m%d_%H%M%S)
EMBEDDINGS_OUTPUT ?= cat_embeddings_$(TIMESTAMP).npz
MODEL_OUTPUT ?= cat_classifier_$(TIMESTAMP).joblib

help:
	@echo "Available targets:"
	@echo "  make embeddings-container"
	@echo "  make embeddings TRAINING_DATA_DIR=some-folder"
	@echo "  make training-container"
	@echo "  make training"
	@echo "  Outputs are timestamped by default"

embeddings-container:
	docker build $(ROOT_DIR) -t create-embeddings:latest -f $(ROOT_DIR)/create-embeddings.Dockerfile

embeddings: embeddings-container
	docker run -v $(ROOT_DIR):$(MOUNT_DIR) --gpus all create-embeddings:latest -o $(MOUNT_DIR)/$(EMBEDDINGS_OUTPUT) $(MOUNT_DIR)/$(TRAINING_DATA_DIR)

training-container:
	docker build $(ROOT_DIR) -t train-embeddings:latest -f $(ROOT_DIR)/train.Dockerfile

training: training-container
	docker run -v $(ROOT_DIR):$(MOUNT_DIR) --gpus all train-embeddings:latest $(MOUNT_DIR)/$(EMBEDDINGS_OUTPUT) -o $(MOUNT_DIR)/$(MODEL_OUTPUT)
