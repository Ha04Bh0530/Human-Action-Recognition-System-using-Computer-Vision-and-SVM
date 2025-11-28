import cv2
import numpy as np
import config

class VideoPreprocessor:
    """
    Handles low-level video processing tasks:
    Frame Extraction, Grayscale Conversion, Background Subtraction, and Noise Cleaning.
    """

    def __init__(self):
        """
        Initializes the background subtractor.
        MOG2 is a standard Gaussian Mixture-based Background/Foreground Segmentation Algorithm.
        """
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, 
            varThreshold=16, 
            detectShadows=False
        )

    def preprocess_frame(self, frame):
        """
        Applies the preprocessing pipeline to a single frame.
        
        Steps:
        1. Resize to standard resolution (160x120).
        2. Grayscale conversion.
        3. Background Subtraction.
        4. Morphological Cleaning (Noise Removal).

        Args:
            frame (numpy.ndarray): The raw frame from the video.

        Returns:
            numpy.ndarray: The processed binary mask (160x120).
        """
        # 1. Resize to the standard resolution (160x120).
        frame_resized = cv2.resize(frame, (config.IMG_WIDTH, config.IMG_HEIGHT))

        # 2. Convert to Grayscale.
        gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)

        # 3. Background Subtraction.
        fg_mask = self.bg_subtractor.apply(gray)

        # 4. Morphological Noise Removal.
        # We use an elliptical kernel to smooth edges.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        
        # 'Open' removes small isolated white dots (noise).
        clean_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

        # 'Dilate' ensures the person's limbs are connected and solid.
        clean_mask = cv2.dilate(clean_mask, kernel, iterations=2)

        return clean_mask

    def process_video(self, video_path):
        """
        Reads a video file and returns a list of processed frames (masks).
        
        Args:
            video_path (str): Path to the video file.
            
        Returns:
            list: List of processed frames.
        """
        cap = cv2.VideoCapture(video_path)
        processed_frames = []
        frame_count = 0

        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}.")
            return []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Only process every Nth frame based on sample rate.
            if frame_count % config.FRAME_SAMPLE_RATE == 0:
                processed_frame = self.preprocess_frame(frame)
                
                # Only add if the frame isn't totally empty.
                if np.sum(processed_frame) > 0:
                    processed_frames.append(processed_frame)
            
            frame_count += 1

        cap.release()
        return processed_frames