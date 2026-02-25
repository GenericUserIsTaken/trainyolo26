#!/bin/bash
#https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
# Get directory of this script
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Create venv
#python3.13 -m venv "$SCRIPT_DIR/laptop_vision_test"
PYLAUNCHER_ALLOW_INSTALL=1 py -3.13 -m venv "$SCRIPT_DIR/laptop_vision_test"

# Activate venv
source "$SCRIPT_DIR/laptop_vision_test/Scripts/activate"

# Install dependencies
pip install ultralytics opencv-python

# Download model files if required
curl -L -z yoloe-26l-seg.pt -o yoloe-26l-seg.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26l-seg.pt
curl -L -z yolo26l.pt       -o yolo26l.pt       https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt

curl -L -z yoloe-26x-seg.pt -o yoloe-26x-seg.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26x-seg.pt
curl -L -z yolo26x.pt       -o yolo26x.pt       https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x.pt

# Create directories
mkdir -p training_data/finished_annotations/bottle_images
mkdir -p training_data/finished_annotations/hammer_images
mkdir -p training_data/finished_annotations/mallet_images

mkdir -p training_data/vids/bottle_vids
mkdir -p training_data/vids/hammer_vids
mkdir -p training_data/vids/mallet_vids

mkdir -p training_data/text
mkdir -p training_data/unfiltered
