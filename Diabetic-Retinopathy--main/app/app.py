import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from preprocess import preprocess_bgr, quality_check
from gradcam import make_gradcam, overlay_heatmap

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

REFERRAL = {
    "No DR": "Routine follow-up according to the local screening protocol.",
    "Mild": "Refer for eye-care review; timing should follow the camp's clinical protocol.",
    "Moderate": "Prioritize ophthalmic review and referral.",
    "Severe": "Urgent specialist referral is recommended.",
    "Proliferative DR": "Urgent specialist referral is recommended."
}

MODEL_OPTIONS = {
    "EfficientNet-B0": ROOT / "models" / "ruraldr_efficientnetb0.keras",
    "ResNet50": ROOT / "models" / "ruraldr_resnet50.keras",
    "DenseNet121": ROOT / "models" / "ruraldr_densenet121.keras",
    "MobileNetV3": ROOT / "models" / "ruraldr_mobilenetv3.keras",
}

st.set_page_config(page_title="RuralDR", page_icon="👁️", layout="wide")

st.title("RuralDR")
st.subheader("Explainable AI-Based Diabetic Retinopathy Screening System")
st.info(
    "Prototype for preliminary screening and referral support. "
    "It is not a final medical diagnosis and must be reviewed by a qualified eye-care professional."
)

with st.sidebar:
    st.header("Screening Configuration")
    model_name = st.selectbox("AI Model", list(MODEL_OPTIONS.keys()))
    uploaded = st.file_uploader(
        "Upload fundus image",
        type=["jpg", "jpeg", "png"]
    )

@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(path)

if uploaded is None:
    st.markdown("""
    ### Rural camp workflow
    1. Capture a retinal fundus image.
    2. Upload the image.
    3. The system checks image quality.
    4. The image is preprocessed using retinal cropping, CLAHE and Gaussian filtering.
    5. The CNN predicts one of five DR severity stages.
    6. Grad-CAM highlights image regions influencing the prediction.
    7. The system presents a referral recommendation for specialist review.
    """)
    st.stop()

file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

if bgr is None:
    st.error("The uploaded file could not be read.")
    st.stop()

quality = quality_check(bgr)

col1, col2 = st.columns(2)

with col1:
    st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Uploaded fundus image")

with col2:
    st.markdown("### Image Quality Assessment")
    st.write(f"Blur score: **{quality['blur_score']}**")
    st.write(f"Mean brightness: **{quality['mean_brightness']}**")
    st.write(f"Dark-pixel ratio: **{quality['dark_ratio']}**")
    st.write(f"Bright-pixel ratio: **{quality['bright_ratio']}**")

    if not quality["usable"]:
        st.error("Image quality check: REJECT / RECAPTURE")
        for reason in quality["reasons"]:
            st.write("•", reason)
        st.warning("Please capture another fundus image before AI classification.")
        st.stop()

    st.success("Image quality check: ACCEPT")

processed_rgb = preprocess_bgr(bgr)
model_path = MODEL_OPTIONS[model_name]

if not model_path.exists():
    st.error(
        f"Trained model not found: {model_path}. "
        "Train a model first using src/train.py."
    )
    st.stop()

model = load_model(str(model_path))
input_tensor = np.expand_dims(processed_rgb.astype(np.float32) / 255.0, axis=0)

predictions = model.predict(input_tensor, verbose=0)[0]
pred_index = int(np.argmax(predictions))
pred_class = CLASS_NAMES[pred_index]
confidence = float(predictions[pred_index])

st.markdown("---")
st.header("AI Screening Result")

r1, r2, r3 = st.columns(3)
r1.metric("Predicted Stage", pred_class)
r2.metric("Confidence", f"{confidence * 100:.2f}%")
r3.metric("Quality", "Accepted")

st.markdown("### Class probabilities")
for name, prob in zip(CLASS_NAMES, predictions):
    st.write(f"**{name}** — {prob * 100:.2f}%")
    st.progress(float(prob))

try:
    heatmap = make_gradcam(model, input_tensor, class_index=pred_index)
    explanation = overlay_heatmap(processed_rgb, heatmap)
    st.markdown("### Grad-CAM Explainability")
    st.image(
        explanation,
        caption="Regions highlighted by Grad-CAM as influential for the selected prediction."
    )
except Exception as exc:
    st.warning(f"Grad-CAM could not be generated for this model: {exc}")

st.markdown("### Referral Guidance")
st.warning(REFERRAL[pred_class])

st.caption(
    "Clinical staff should interpret the result together with patient history, "
    "clinical examination and local referral guidelines."
)
