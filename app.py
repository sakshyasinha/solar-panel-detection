"""Streamlit frontend for solar panel fault classification."""

from __future__ import annotations

import base64
from io import BytesIO

import pandas as pd
import streamlit as st
from PIL import Image

from config.config import Config

PREDICTOR_IMPORT_ERROR = None
try:
  from src.predict import Predictor
except ModuleNotFoundError as exc:
  Predictor = None
  PREDICTOR_IMPORT_ERROR = exc


st.set_page_config(
    page_title="Solar Panel Fault Detector",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if PREDICTOR_IMPORT_ERROR is not None:
  st.error("TensorFlow is missing in the Python interpreter running this app.")
  st.code(".venv-tf/Scripts/python.exe -m streamlit run app.py", language="bash")
  st.info("You can also run run_app.bat (CMD/PowerShell) or run_app.sh (Git Bash).")
  st.stop()

CUSTOM_CSS = """
<style>
  .stApp {
    background:
      radial-gradient(circle at top left, rgba(79, 209, 197, 0.16), transparent 28%),
      radial-gradient(circle at top right, rgba(247, 201, 72, 0.18), transparent 24%),
      linear-gradient(145deg, #07111f 0%, #10253d 100%);
    color: #edf4ff;
  }
  .hero {
    padding: 1.5rem 1.75rem;
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 24px;
    background: rgba(8, 16, 28, 0.82);
    box-shadow: 0 24px 80px rgba(0,0,0,0.32);
  }
  .eyebrow {
    color: #4fd1c5;
    text-transform: uppercase;
    letter-spacing: 0.18em;
    font-size: 0.78rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
  }
  .big-title {
    font-size: clamp(2rem, 4vw, 3.8rem);
    line-height: 1;
    margin: 0.2rem 0 0.8rem 0;
    font-weight: 800;
  }
  .lede {
    color: #b7c7db;
    font-size: 1.02rem;
    line-height: 1.7;
    max-width: 64ch;
  }
  .metric-card {
    padding: 1rem 1.1rem;
    border-radius: 18px;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.10);
    text-align: center;
  }
  .metric-card h3 {
    margin: 0;
    font-size: 1.4rem;
  }
  .metric-card p {
    margin: 0.35rem 0 0;
    color: #b7c7db;
    font-size: 0.9rem;
  }
  .result-box {
    padding: 1.1rem 1.25rem;
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 20px;
    background: rgba(255,255,255,0.04);
  }
  .confidence {
    color: #f7c948;
    font-size: 1.9rem;
    font-weight: 800;
  }
  .hint {
    color: #b7c7db;
    font-size: 0.95rem;
  }
</style>
"""


@st.cache_resource
def get_predictor():
    return Predictor(Config())


predictor = get_predictor()
config = Config()

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">VGG19 Transfer Learning</div>
      <div class="big-title">Solar Panel Fault Detection</div>
      <div class="lede">
        Upload a panel image and the model will classify it into one of the six fault categories.
        This interface is built as a custom Streamlit app with a clean upload flow and prediction summary.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown('<div class="metric-card"><h3>6</h3><p>fault classes</p></div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="metric-card"><h3>83.6%</h3><p>validation accuracy</p></div>', unsafe_allow_html=True)
with col3:
    st.markdown('<div class="metric-card"><h3>VGG19</h3><p>ImageNet backbone</p></div>', unsafe_allow_html=True)

st.write("")
left, right = st.columns([1.1, 0.9], gap="large")

with left:
    uploaded_file = st.file_uploader(
        "Choose a solar panel image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=False,
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        st.image(image, caption=uploaded_file.name, use_container_width=True)

        if st.button("Classify image", type="primary"):
            with st.spinner("Running model inference..."):
                result = predictor.predict_image_bytes(image_bytes)

            st.markdown(
                f"""
                <div class="result-box">
                  <div class="eyebrow">Prediction</div>
                  <div style="font-size:2rem;font-weight:800;margin:0.2rem 0 0.4rem 0;">{result['class_label']}</div>
                  <div class="confidence">{result['confidence'] * 100:.2f}%</div>
                  <div class="hint">Model confidence for the selected class</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            probability_frame = pd.DataFrame(
                {
                    "Class": predictor.class_names,
                    "Probability": [prob * 100 for prob in result["probabilities"]],
                }
            ).set_index("Class")
            st.subheader("Class probabilities")
            st.bar_chart(probability_frame)
            st.dataframe(
                probability_frame.style.format({"Probability": "{:.2f}%"}),
                use_container_width=True,
            )
    else:
        st.info("Upload an image to see the prediction result here.")

with right:
    st.subheader("What the model detects")
    st.write("""
    - Bird-drop
    - Clean
    - Dusty
    - Electrical-damage
    - Physical-Damage
    - Snow-Covered
    """)

    st.subheader("Notes")
    st.write(
        "The app uses your trained checkpoint from `models/`. If a legacy `.h5` file is present, the loader falls back to a compatible inference path."
    )

    if st.checkbox("Show current model paths", value=False):
        st.write([str(p) for p in config.MODEL_CANDIDATES])

st.caption("Built for solar panel fault detection with a custom Streamlit frontend.")
