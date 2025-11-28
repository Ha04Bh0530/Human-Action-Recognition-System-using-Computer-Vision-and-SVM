import os
import tempfile
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from skimage import exposure

# Import local project modules.
import config
import features
from preprocessing import VideoPreprocessor

# -----------------------------------------------------------------------------
# App Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Action Recognition AI",
    page_icon="📹",
    layout="wide"
)

st.title("📹 Human Action Recognition System")
st.markdown("""
This system uses **Computer Vision (HOG)** and **Machine Learning (SVM)** to analyze video sequences 
and classify human actions into six categories: 
**Boxing, Handclapping, Handwaving, Jogging, Running, and Walking**.
""")

# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
# Initialize session state to store inspection data.
# This ensures data persists when the user interacts with the slider (triggering a re-run).
if 'inspector_data' not in st.session_state:
    st.session_state.inspector_data = None

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------

@st.cache_resource
def load_model():
    """
    Loads the trained SVM model from the output directory.
    """
    model_path = os.path.join(config.OUTPUT_PATH, "svm_action_model.pkl")
    if not os.path.exists(model_path):
        st.error("Model not found! Please run 'train_model.py' first.")
        return None
    return joblib.load(model_path)


def save_uploaded_file(uploaded_file):
    """
    Saves the uploaded Streamlit file to a temporary file on disk.
    """
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.avi') as tmp_file:
            tmp_file.write(uploaded_file.read())
            return tmp_file.name
    except Exception as e:
        st.error(f"Error saving file: {e}.")
        return None


def analyze_pipeline_inspection(video_path, model):
    """
    Runs the full pipeline in 'Debug Mode' to visualize every step.
    
    Returns:
        list: A list of dictionaries containing the Mask, HOG Image, and Prediction for each frame.
    """
    preprocessor = VideoPreprocessor()
    
    # 1. Process Video (Get Background Subtracted Frames).
    processed_frames = preprocessor.process_video(video_path)
    
    if not processed_frames:
        return []

    results = []
    
    # 2. Loop through frames and extract all layers.
    for frame in processed_frames:
        # Ensure frame has content (not just a black screen).
        if np.sum(frame) > 0:
            # Step A: Extract features AND the visualization image.
            hog_vector, hog_image = features.extract_hog_features(frame, visualize=True)
            
            # Step B: Predict using the vector.
            # Reshape vector because SVM expects a 2D array.
            pred = model.predict(hog_vector.reshape(1, -1))[0]
            
            # Step C: Enhance HOG image visibility.
            # HOG gradients are often too faint for human vision; rescaling improves contrast.
            if hog_image.max() > 0:
                hog_image_rescaled = exposure.rescale_intensity(
                    hog_image, 
                    in_range='image', 
                    out_range=(0, 255)
                ).astype(np.uint8)
            else:
                hog_image_rescaled = hog_image.astype(np.uint8)
            
            results.append({
                "mask": frame,              # The Binary Mask (Input).
                "hog": hog_image_rescaled,  # The HOG Features (Intermediate).
                "prediction": pred          # The SVM Label (Output).
            })

    return results


def analyze_video_standard(video_path, model):
    """
    Runs the standard fast analysis for the final report.
    """
    preprocessor = VideoPreprocessor()
    processed_frames = preprocessor.process_video(video_path)
    
    if not processed_frames:
        return None, None

    predictions = []
    
    for frame in processed_frames:
        if np.sum(frame) > 0:
            hog_vector = features.extract_hog_features(frame, visualize=False)
            pred = model.predict(hog_vector.reshape(1, -1))[0]
            predictions.append(pred)

    return predictions, processed_frames

# -----------------------------------------------------------------------------
# Main App Layout
# -----------------------------------------------------------------------------

st.sidebar.header("Input Configuration")
uploaded_file = st.sidebar.file_uploader("Upload a Video (.avi, .mp4)", type=["avi", "mp4", "mov"])

# Separate buttons for different viewing modes.
mode = st.sidebar.radio("Select Analysis Mode", ["Standard Report", "Pipeline Inspector"])

model = load_model()

if uploaded_file is not None and model is not None:
    # 1. Display the uploaded video.
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Raw Video Input")
        st.video(uploaded_file)

    # 2. Handle "Standard Report" Mode.
    if mode == "Standard Report":
        if st.sidebar.button("Analyze Action"):
            with st.spinner("Processing video frames..."):
                temp_path = save_uploaded_file(uploaded_file)
                
                if temp_path:
                    predictions, _ = analyze_video_standard(temp_path, model)
                    os.remove(temp_path)

                    if predictions:
                        vote_counts = Counter(predictions)
                        winner = vote_counts.most_common(1)[0][0]
                        confidence = vote_counts[winner] / len(predictions)

                        st.success("Analysis Complete!")
                        st.markdown(f"## 🎯 Prediction: **{winner.upper()}**")
                        st.write(f"Confidence: **{confidence * 100:.1f}%**.")
                        
                        st.subheader("Frame-by-Frame Voting")
                        df_votes = pd.DataFrame.from_dict(vote_counts, orient='index', columns=['Votes'])
                        st.bar_chart(df_votes)
                    else:
                        st.warning("Could not detect enough motion features.")

    # 3. Handle "Pipeline Inspector" Mode (The Professor View).
    elif mode == "Pipeline Inspector":
        st.sidebar.info("ℹ️ This mode visualizes the internal state of the AI pipeline frame-by-frame.")
        
        # Trigger Logic: Run if button clicked OR if data already exists in session state.
        if st.sidebar.button("Run Inspector"):
            with st.spinner("Deconstructing video layers..."):
                temp_path = save_uploaded_file(uploaded_file)
                
                if temp_path:
                    results = analyze_pipeline_inspection(temp_path, model)
                    os.remove(temp_path)
                    
                    # Save to session state so it survives the slider refresh.
                    st.session_state.inspector_data = results
        
        # Display Logic: Render if data exists in memory.
        if st.session_state.inspector_data:
            data = st.session_state.inspector_data
            st.success(f"Extracted {len(data)} frames for inspection.")
            
            # Slider to scrub through the video.
            frame_index = st.slider(
                "Scrub through Video Frames", 
                0, len(data)-1, 0
            )
            
            current_data = data[frame_index]
            
            # Create the 3-Column Layout.
            c1, c2, c3 = st.columns(3)
            
            with c1:
                st.subheader("1. Preprocessing")
                st.caption("Binary Mask (Background Removed)")
                st.image(
                    current_data['mask'], 
                    caption="Source: preprocessing.py", 
                    clamp=True, 
                    channels='GRAY',
                    use_container_width=True
                )
            
            with c2:
                st.subheader("2. Feature Extraction")
                st.caption("HOG Gradients (What AI Sees)")
                st.image(
                    current_data['hog'], 
                    caption="Source: features.py", 
                    clamp=True,
                    use_container_width=True
                )

            with c3:
                st.subheader("3. SVM Classification")
                st.caption("LinearSVC Prediction")
                
                prediction = current_data['prediction']
                
                # Dynamic visual feedback based on prediction.
                if prediction in ["boxing", "handclapping", "handwaving"]:
                    emoji = "🙆"
                    color = "orange"
                elif prediction in ["jogging", "running", "walking"]:
                    emoji = "🏃"
                    color = "green"
                else:
                    emoji = "❓"
                    color = "gray"

                st.markdown(f"<h1 style='text-align: center; color: {color};'>{emoji}</h1>", unsafe_allow_html=True)
                st.markdown(f"<h3 style='text-align: center;'>{prediction.upper()}</h3>", unsafe_allow_html=True)
                st.info("The model maps the HOG vector from Step 2 to this label.")

                # Reset button to clear the view and memory.
                if st.button("Clear Inspection"):
                    st.session_state.inspector_data = None
                    st.rerun()

        elif not st.session_state.inspector_data and not uploaded_file:
             st.warning("Please upload a video to begin inspection.")