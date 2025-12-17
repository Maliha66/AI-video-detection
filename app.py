import streamlit as st
import tensorflow as tf
import cv2
import numpy as np
import tempfile
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Video Detector",
    page_icon="📹",
    layout="centered"
)

# --- Load Model Function (Cached) ---
# We use @st.cache_resource so the model loads only once, making the app faster.
@st.cache_resource
def load_trained_model():
    try:
        # Load the model file you saved in the notebook
        model = tf.keras.models.load_model('my_video_frame_classifier.keras')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# --- Frame Extraction & Preprocessing Function ---
def process_video(video_path, model):
    cap = cv2.VideoCapture(video_path)
    predictions = []
    frames_processed = 0
    frame_rate = 30  # Process every 30th frame (same as your notebook)
    count = 0

    # Create a progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()

    # Get total frame count for progress bar (approximate)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Only process every 'frame_rate' frame
        if count % frame_rate == 0:
            # 1. Resize the frame to (224, 224) as required by MobileNetV2
            resized_frame = cv2.resize(frame, (224, 224))
            
            # 2. Convert to array and Normalize (1./255)
            # MobileNetV2 expects pixel values between 0 and 1
            frame_array = tf.keras.preprocessing.image.img_to_array(resized_frame)
            frame_array = np.expand_dims(frame_array, axis=0) / 255.0
            
            # 3. Predict
            pred = model.predict(frame_array, verbose=0)
            predictions.append(pred[0][0])
            frames_processed += 1
            
            # Update progress
            if total_frames > 0:
                progress = min(count / total_frames, 1.0)
                progress_bar.progress(progress)
                status_text.text(f"Processing frame {count}...")

        count += 1

    cap.release()
    progress_bar.empty()
    status_text.empty()
    
    return predictions, frames_processed

# --- Main Interface ---
st.title("📹 AI vs Real Video Detector")
st.write("Upload a video to check if it is **Real** or **AI-Generated**.")

# 1. Load the model
model = load_trained_model()

if model is not None:
    # 2. File Uploader
    uploaded_file = st.file_uploader("Choose a video file...", type=["mp4", "avi", "mov", "mkv"])

    if uploaded_file is not None:
        # Display the uploaded video
        st.video(uploaded_file)

        if st.button("Analyze Video"):
            # 3. Save uploaded file to a temporary file
            # OpenCV requires a file path, it cannot read directly from Streamlit's RAM object
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_file.read())
            video_path = tfile.name
            tfile.close()

            try:
                with st.spinner('Analyzing video frames... this may take a moment.'):
                    # 4. Run processing
                    preds, frame_count = process_video(video_path, model)

                # 5. Calculate Results
                if frame_count > 0:
                    avg_pred = np.mean(preds)
                    
                    # Display metrics
                    col1, col2 = st.columns(2)
                    col1.metric("Frames Analyzed", frame_count)
                    col2.metric("Prediction Score", f"{avg_pred:.4f}")

                    st.divider()

                    # Final Verdict logic from your notebook
                    # > 0.5 is Real, < 0.5 is AI
                    if avg_pred > 0.5:
                        st.success(f"### ✅ Prediction: Real Video")
                        st.write(f"Confidence: {avg_pred * 100:.2f}%")
                    else:
                        st.error(f"### 🤖 Prediction: AI-Generated Video")
                        st.write(f"Confidence: {(1 - avg_pred) * 100:.2f}%")
                else:
                    st.warning("Could not extract any frames from the video. Please try a longer video.")

            except Exception as e:
                st.error(f"An error occurred during processing: {e}")
            
            finally:
                # Clean up the temporary file
                if os.path.exists(video_path):
                    os.remove(video_path)