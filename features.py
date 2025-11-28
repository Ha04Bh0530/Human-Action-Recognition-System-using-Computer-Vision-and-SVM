import os
import glob
import numpy as np
from skimage.feature import hog
from preprocessing import VideoPreprocessor
import config

def extract_hog_features(image, visualize=False):
    """
    Computes the Histogram of Oriented Gradients (HOG) for a single image/frame.
    
    Args:
        image (numpy.ndarray): The binary mask (160x120).
        visualize (bool): If True, returns a tuple (features, hog_image). 
                          If False, returns only the feature vector.

    Returns:
        numpy.ndarray or tuple: The flattened HOG feature vector, and optionally the visualization.
    """
    # Standard HOG parameters optimized for the KTH resolution.
    # orientations=9: Number of orientation bins.
    # pixels_per_cell=(8, 8): Size of a cell.
    # cells_per_block=(2, 2): Normalizes the histogram to account for lighting changes.
    output = hog(
        image, 
        orientations=9, 
        pixels_per_cell=(8, 8), 
        cells_per_block=(2, 2), 
        block_norm='L2-Hys', 
        transform_sqrt=True, 
        feature_vector=True,
        visualize=visualize
    )
    
    return output

def load_dataset_features():
    """
    Iterates through the dataset directory, processes videos, and extracts HOG features.
    
    Returns:
        tuple: (X, y) where X is features and y is labels.
    """
    print("Starting feature extraction process...")
    
    preprocessor = VideoPreprocessor()
    X = []
    y = []

    # Loop through each action class defined in config.
    for action_label in config.CLASSES:
        action_folder = os.path.join(config.DATASET_PATH, action_label)
        
        # Find all .avi files.
        video_files = glob.glob(os.path.join(action_folder, "*.avi"))
        
        print(f"Processing class '{action_label}' with {len(video_files)} videos...")

        for video_file in video_files:
            processed_frames = preprocessor.process_video(video_file)

            for frame in processed_frames:
                if np.sum(frame) > 0:
                    # Default visualize=False returns just the vector, ensuring training compatibility.
                    hog_vector = extract_hog_features(frame, visualize=False)
                    X.append(hog_vector)
                    y.append(action_label)

    print(f"Feature extraction complete. Total samples: {len(X)}.")
    return np.array(X), np.array(y)

if __name__ == "__main__":
    if os.path.exists(config.DATASET_PATH):
        X, y = load_dataset_features()
        print(f"Data Shape: {X.shape}.")
    else:
        print("Dataset path not found. Please check config.py.")