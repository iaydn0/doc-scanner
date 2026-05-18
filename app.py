"""
Streamlit interface for the document scanner.

Run:
    python -m streamlit run app.py
"""

from __future__ import annotations

import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from scanner import scan_document_array


st.set_page_config(page_title="Document Scanner", page_icon="DOC", layout="wide")

st.title("Document Scanner")
st.caption("Upload a photo, crop the paper automatically, fix perspective, and enhance the text.")

with st.sidebar:
    st.header("Settings")
    output_mode = st.radio(
        "Output style",
        ["Black-white scan", "Enhanced color"],
        index=0,
    )
    show_steps = st.checkbox("Show processing steps", value=False)

uploaded_file = st.file_uploader("Upload document photo", type=["jpg", "jpeg", "png"])

if uploaded_file is None:
    st.info("Upload an image to start.")
    st.stop()

pil_image = Image.open(uploaded_file).convert("RGB")
input_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
mode = "color" if output_mode == "Enhanced color" else "bw"

with st.spinner("Scanning document..."):
    result = scan_document_array(input_bgr, enhance_mode=mode)

if not result.detected or result.final is None:
    st.error(result.message)
    cols = st.columns(2)
    cols[0].image(pil_image, caption="Original", use_container_width=True)
    cols[1].image(result.steps["edges"], caption="Detected edges", use_container_width=True, clamp=True)
    st.stop()

display_original = input_bgr.copy()
cv2.polylines(display_original, [result.points.astype(np.int32)], True, (0, 220, 0), 4)

left, right = st.columns(2)
left.image(cv2.cvtColor(display_original, cv2.COLOR_BGR2RGB), caption="Detected paper", use_container_width=True)
right.image(cv2.cvtColor(result.final, cv2.COLOR_BGR2RGB), caption="Final scanned image", use_container_width=True)

if show_steps:
    with st.expander("Processing steps", expanded=True):
        step_cols = st.columns(4)
        step_cols[0].image(cv2.cvtColor(input_bgr, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
        step_cols[1].image(result.steps["blurred"], caption="Preprocessed", use_container_width=True, clamp=True)
        step_cols[2].image(result.steps["edges"], caption="Edges", use_container_width=True, clamp=True)
        step_cols[3].image(cv2.cvtColor(result.warped, cv2.COLOR_BGR2RGB), caption="Perspective fixed", use_container_width=True)

output_rgb = cv2.cvtColor(result.final, cv2.COLOR_BGR2RGB)
buffer = io.BytesIO()
Image.fromarray(output_rgb).save(buffer, format="JPEG", quality=95)

st.download_button(
    "Download scanned image",
    data=buffer.getvalue(),
    file_name="scanned_document.jpg",
    mime="image/jpeg",
    use_container_width=True,
)
