import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import os

# ============================
# Page Config
# ============================
st.set_page_config(
    page_title="Angry vs Happy Classifier",
    page_icon="😄",
    layout="wide"
)

# ============================
# Constants
# ============================
MODEL_PATH = "FacialFeelings2_infer.h5"
IMG_SIZE = (128, 128)

# Label mapping confirmed by you:
# 0 -> Angry, 1 -> Happy
class_names = ["Angry", "Happy"]

# Image placeholders (replace later)
TOP_BANNER = "Poster.png"
SIDEBAR_LOGO = "SideBarLogo.png"
SIDEBAR_SIGNATURE = "Signature.png"

SUMMARY_TEXT = (
    "A simple demo app that classifies facial expressions as Angry or Happy using a trained CNN model. "
    
)

# ============================
# Load Model
# ============================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# ============================
# Helper: Safe image loader
# ============================
def show_image_if_exists(path, **kwargs):
    if os.path.exists(path):
        st.image(path, **kwargs)
    else:
        # Placeholder box if image isn't added yet
        st.markdown(
            """
            <div style="
                border:1px dashed #999;
                padding:20px;
                border-radius:12px;
                text-align:center;
                color:#777;
                font-size:14px;">
                Image placeholder: add file here later<br>
                <b>{}</b>
            </div>
            """.format(path),
            unsafe_allow_html=True
        )

# ============================================================
# MAIN PAGE (Top Banner + Summary)
# ============================================================
show_image_if_exists(TOP_BANNER, use_container_width=True)

st.markdown(
    f"""
    <div style="
        margin-top:12px;
        padding:18px 20px;
        border-radius:14px;
        background:#f6f8fb;
        border:1px solid #e6e9ef;">
        <h3 style="margin:0 0 6px 0;">Summary</h3>
        <p style="margin:0; font-size:16px; color:#222;">
            {SUMMARY_TEXT}
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")  # spacing

# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
if "prob_happy" not in st.session_state:
    st.session_state.prob_happy = None
if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None

# ============================================================
# SIDEBAR (Logo + Contacts + Signature)
# ============================================================
with st.sidebar:
    # 1) Logo at top
    show_image_if_exists(SIDEBAR_LOGO, use_container_width=True)
    st.write("")

    # 2) Contacts
    st.markdown(
        """
        ### Contact
        **Owner:** Mohammed AlMAhel  
        **Email:** mmahel@gmail.com  
        **Mobile:** 966503409483
        """
    )

    st.markdown("---")

    # Optional app controls
    st.markdown("### Settings")
    threshold = 0.5  # Fixed threshold
    show_probs = st.toggle("Show probability details", value=True)

    st.markdown("---")

    # 3) Signature at bottom
    show_image_if_exists(SIDEBAR_SIGNATURE, use_container_width=True)


# ============================================================
# MAIN BODY (2-column Pro Layout)
# ============================================================
left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("📤 Upload Image")

    uploaded = st.file_uploader(
        "Choose a face photo",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    # Handle file upload logic
    if uploaded is not None:
        # If a file is present in the uploader, check if it's a new one
        if uploaded != st.session_state.uploaded_file:
            st.session_state.uploaded_file = uploaded
            st.session_state.prob_happy = None  # Clear previous prediction
    else:
        # If uploader is cleared, reset session state
        st.session_state.uploaded_file = None
        st.session_state.prob_happy = None

    # Display image and predict button if a file is available
    if st.session_state.uploaded_file is not None:
        img = Image.open(st.session_state.uploaded_file).convert("RGB")
        st.image(img, caption="Input image", use_container_width=True)

        if st.button("🔍 Predict Expression", use_container_width=True):
            with st.spinner("Analyzing..."):
                # Preprocess the image
                img_resized = img.resize(IMG_SIZE)
                x = np.array(img_resized) / 255.0
                x = np.expand_dims(x, axis=0)

                # Predict and store in session state
                st.session_state.prob_happy = float(model.predict(x)[0][0])
    else:
        st.info("Upload a JPG/PNG face image to start.")


with right:
    st.subheader("📌 Prediction Result")

    # Display results only if a prediction has been made
    if st.session_state.prob_happy is not None:
        prob_happy = st.session_state.prob_happy
        prob_angry = 1 - prob_happy

        pred_idx = 1 if prob_happy >= threshold else 0
        pred_label = class_names[pred_idx]

        # ---- Pro Result Card ----
        st.markdown(
            f"""
            <div style="
                padding:22px;
                border-radius:16px;
                background:#0f172a;
                color:white;
                text-align:center;
                font-size:30px;
                font-weight:800;">
                {pred_label}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")
        st.metric("Happy Confidence", f"{prob_happy:.2%}")

        # Confidence bar
        st.progress(min(max(prob_happy, 0.0), 1.0))

        # Probability breakdown
        if show_probs:
            st.markdown("**Probability details**")
            st.write({
                "Angry": prob_angry,
                "Happy": prob_happy
            })
    else:
        st.info("Prediction will appear here after uploading an image and clicking 'Predict'.")


# ============================================================
# FOOTER (optional professional touch)
# ============================================================

with st.expander("⚠️ Limitations"):
    st.write(
        "Works best with clear, front-facing faces. "
        "Poor lighting, occlusions, or extreme angles may reduce accuracy."
    )
