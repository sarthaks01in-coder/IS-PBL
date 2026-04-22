"""Streamlit web UI for uploading a signature image and seeing the genuine/forged prediction."""

import tempfile
import joblib
import numpy as np
import streamlit as st

from preprocess import preprocess
from features import extract_hog

MODEL_PATH = "model.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.sidebar.header("About")
st.sidebar.write(
    "This app verifies whether a handwritten signature is genuine or forged. "
    "Each image is preprocessed (grayscale, Otsu threshold, cropped, resized), "
    "then described with Histogram of Oriented Gradients (HOG) features, and "
    "classified by an RBF-kernel Support Vector Machine trained on the CEDAR dataset."
)

st.title("Signature Verification System")
st.write("Upload a signature image and the trained SVM will classify it.")

uploaded = st.file_uploader("Upload a signature image", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    st.image(uploaded, caption="Uploaded signature", use_column_width=True)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = tmp.name

    clf = load_model()
    feats = extract_hog(preprocess(tmp_path)).reshape(1, -1)
    probs = clf.predict_proba(feats)[0]
    best_idx = int(np.argmax(probs))
    verdict = "GENUINE" if clf.classes_[best_idx] == 1 else "FORGED"
    confidence = float(probs[best_idx])

    color = "#16a34a" if verdict == "GENUINE" else "#dc2626"
    st.markdown(f"<h1 style='color:{color};text-align:center;'>{verdict}</h1>", unsafe_allow_html=True)
    st.metric("Confidence", f"{confidence:.2%}")
