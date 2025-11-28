import os

# -----------------------------------------------------------------------------
# Project Configuration
# -----------------------------------------------------------------------------

# Path to the root directory of the KTH dataset.
# Structure should be: dataset_path/action_class/video_file.avi.
DATASET_PATH = "data/kth_dataset"

# Directory where we will save the trained model and metrics.
OUTPUT_PATH = "output"

# The six action classes defined in the KTH dataset.
CLASSES = ["boxing", "handclapping", "handwaving", "jogging", "running", "walking"]

# Image dimensions (Standard KTH resolution).
# We use the full frame analysis (160x120) to ensure stability and context.
IMG_WIDTH = 160
IMG_HEIGHT = 120

# Sampling rate for feature extraction.
# Processes every 10th frame to balance speed and accuracy.
FRAME_SAMPLE_RATE = 10

# Support Vector Machine (SVM) parameters.
# "linear" kernel is chosen for efficiency with high-dimensional HOG features.
SVM_KERNEL = "linear"

# Ensure the output directory exists.
if not os.path.exists(OUTPUT_PATH):
    os.makedirs(OUTPUT_PATH)

print(f"Configuration loaded. Dataset path: {DATASET_PATH}.")
print(f"Target Image Size: {IMG_WIDTH}x{IMG_HEIGHT}.")