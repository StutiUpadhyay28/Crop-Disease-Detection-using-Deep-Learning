"""
Optional Streamlit demo for interactive inference.

A lightweight UI to upload a leaf image and see the predicted class with a
confidence breakdown — handy for a portfolio walkthrough or live demo.

Run:
    pip install streamlit
    streamlit run app.py
"""

import numpy as np

try:
    import streamlit as st
    import cv2
except ImportError:  # keeps `python -c "import app"` from blowing up
    st = None

import config
from inference import CropDiseaseClassifier, _pretty


@st.cache_resource
def _load_classifier():
    return CropDiseaseClassifier()


def run():
    st.set_page_config(page_title="Crop Disease Detection", page_icon="🌿")
    st.title("🌿 Crop Disease Detection")
    st.caption("Upload a leaf image; a CNN predicts the crop's health status.")

    if not config.MODEL_PATH.exists():
        st.error("No trained model found. Run `python train.py` first.")
        return

    clf = _load_classifier()
    uploaded = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png", "bmp"])
    if uploaded is None:
        return

    file_bytes = np.frombuffer(uploaded.read(), np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_column_width=True)

    with st.spinner("Classifying ..."):
        result = clf.predict(image_bgr)

    label = _pretty(result["label"])
    if result["uncertain"]:
        st.warning(f"Prediction: **{label}** "
                   f"({result['confidence'] * 100:.1f}%) — low confidence")
    else:
        st.success(f"Prediction: **{label}** ({result['confidence'] * 100:.1f}%)")

    st.subheader("Top predictions")
    ranked = sorted(result["probabilities"].items(),
                    key=lambda kv: kv[1], reverse=True)[:5]
    for name, prob in ranked:
        st.write(_pretty(name))
        st.progress(min(1.0, float(prob)))


if st is not None:
    run()
