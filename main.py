import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="DR Detection", layout="centered")
st.title("🩺 Diabetic Retinopathy Detection System")

# -----------------------------
# MODEL PATH
# -----------------------------
MODEL_PATH = "best_stage1_binary_b4.pth"

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    model = models.efficientnet_b4(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

# Check model file
if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found! Place best_stage1_binary_b4.pth in this folder.")
    st.stop()

model = load_model()

# -----------------------------
# IMAGE TRANSFORMS
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((380, 380)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# -----------------------------
# IMAGE UPLOAD
# -----------------------------
uploaded_image = st.file_uploader(
    "Upload a retinal fundus image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_image is not None:
    image = Image.open(uploaded_image).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Retina Image", use_column_width=True)

    with col2:
        if st.button("🧠 Run AI Prediction"):
            with st.spinner("Analyzing image..."):
                img = transform(image).unsqueeze(0)

                with torch.no_grad():
                    output = model(img)
                    prediction = torch.argmax(output, dim=1).item()

            if prediction == 0:
                st.success("✅ No Diabetic Retinopathy Detected")
            else:
                st.error("⚠️ Diabetic Retinopathy Detected")
