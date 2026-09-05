import os

import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from skimage.morphology import skeletonize

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Crack Analysis AI", layout="wide")

st.markdown("<h1 style='text-align: center;'>🔥 Crack Analysis System</h1>", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "final_model.h5")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
class_names = ['Minor', 'Moderate', 'No_Crack', 'Severe']

# =========================
# FUNCTIONS
# =========================

from tensorflow.keras.applications.resnet50 import preprocess_input

def predict_severity(img):
    img = cv2.resize(img, (224,224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)
    return class_names[np.argmax(preds)]

def get_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    return cv2.Canny(blur, 50, 150)

# 🔥 INTENSITY
def get_intensity(edges):
    return (np.sum(edges > 0) / edges.size) * 1000

# 🔥 AGE
def get_age(edges):
    binary = edges > 0
    skeleton = skeletonize(binary)

    density = np.sum(edges > 0) / edges.size

    if density < 0.01:
        return "Recent Crack"
    elif density < 0.03:
        return "Moderate Age"
    else:
        return "Old Crack"

# 🔥 CAUSE + VISUALIZATION
def get_cause_visual(img, edges):

    lines = cv2.HoughLines(edges, 1, np.pi/180, 100)

    img_lines = img.copy()
    angles = []

    if lines is not None:
        for line in lines[:20]:
            rho, theta = line[0]

            a = np.cos(theta)
            b = np.sin(theta)
            x0 = a*rho
            y0 = b*rho

            x1 = int(x0 + 1000*(-b))
            y1 = int(y0 + 1000*(a))
            x2 = int(x0 - 1000*(-b))
            y2 = int(y0 - 1000*(a))

            cv2.line(img_lines, (x1,y1), (x2,y2), (0,255,0), 1)

            angles.append(theta * 180/np.pi)

    avg_angle = np.mean(angles) if angles else 0

    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    branching = len(contours)

    if 80 < avg_angle < 100:
        cause = "Structural Stress"
    elif branching > 50:
        cause = "Overloading"
    else:
        cause = "Shrinkage / Thermal"

    return cause, img_lines
# =========================
# UI
# =========================

uploaded_file = st.file_uploader("📤 Upload Crack Image", type=["jpg","png"])

if uploaded_file:

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    edges = get_edges(img)

    severity = predict_severity(img)
    intensity = get_intensity(edges)
    age = get_age(edges)
    cause, cause_img = get_cause_visual(img, edges)

    # =========================
    # LAYOUT
    # =========================

    col1, col2 = st.columns(2)

    with col1:
        st.image(img, caption="Original Image", width="stretch")

    with col2:
        st.image(edges, caption="Crack Edges (Intensity Map)", width="stretch")

    st.markdown("---")

    # 🔥 RESULTS
    col3, col4, col5, col6 = st.columns(4)

    col3.metric("Severity", severity)
    col4.metric("Intensity", f"{intensity:.2f}")
    col5.metric("Age", age)
    col6.metric("Cause", cause)

    st.markdown("---")

    # 🔥 CAUSE VISUALIZATION
    st.subheader("🧠 Cause Analysis Visualization")
    st.image(cause_img, caption="Detected Crack Orientation", width="stretch")