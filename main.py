import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import numpy as np
import cv2

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="RetinoGuard AI",
    page_icon="🩺",
    layout="wide"
)

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>
.main .block-container {
    padding: 2rem 3rem;
    max-width: 1200px;
    margin: auto;
}
.login-box {
    max-width: 420px;
    margin: 6rem auto;
    padding: 2.5rem;
    border: 1px solid #2a2a2a;
    border-radius: 16px;
    background: #1a1a1a;
}
.login-title {
    text-align: center;
    font-size: 28px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 0.2rem;
}
.login-sub {
    text-align: center;
    font-size: 14px;
    color: #888;
    margin-bottom: 2rem;
}
.app-header {
    font-size: 32px;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 0.2rem;
}
.app-sub {
    font-size: 15px;
    color: #888;
    margin-bottom: 2rem;
}
.section-title {
    font-size: 18px;
    font-weight: 600;
    color: #ffffff;
    margin: 1.5rem 0 0.8rem 0;
}
.result-box-dr {
    background: #2d1a1a;
    border: 1px solid #ff4444;
    border-radius: 10px;
    padding: 1rem 1.5rem;
    margin: 1rem 0;
}
.result-box-ok {
    background: #1a2d1a;
    border: 1px solid #44ff88;
    border-radius: 10px;
    padding: 1rem 1.5rem;
    margin: 1rem 0;
}
div[data-testid="stHorizontalBlock"] {
    align-items: flex-start;
}
div[data-testid="stImage"] img {
    max-width: 380px;
    max-height: 380px;
    width: 100%;
    height: auto;
    object-fit: contain;
    border-radius: 10px;
    display: block;
    margin: 0 auto;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# AUTH CONFIG
# -----------------------------
USERS = {
    "parkkavi": "parkz@1234",
    "admin": "admin@123"
}

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None


# -----------------------------
# LOGIN PAGE
# -----------------------------
def show_login():
    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        st.markdown("""
        <div class="login-title">🩺 RetinoGuard AI</div>
        <div class="login-sub">Diabetic Retinopathy Detection System</div>
        """, unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("#### Login to continue")
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            st.markdown(" ", unsafe_allow_html=True)

            if st.button("🔐 Login", use_container_width=True, type="primary"):
                if username in USERS and USERS[username] == password:
                    st.session_state.logged_in = True
                    st.session_state.username = username
                    st.rerun()
                else:
                    st.error("❌ Invalid username or password")

            st.markdown(
                "<div style='text-align:center; color:#888; margin-top:1rem;'>"
                "Demo: parkkavi / parkz@1234</div>",
                unsafe_allow_html=True
            )


# -----------------------------
# MODEL LOADING
# -----------------------------
MODEL_PATH = "best_stage1_binary_b4.pth"

@st.cache_resource
def load_model():
    model = models.efficientnet_b4(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


transform = transforms.Compose([
    transforms.Resize((380, 380)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# -----------------------------
# GRAD-CAM
# -----------------------------
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, img_tensor, class_idx):
        self.model.zero_grad()
        output = self.model(img_tensor)
        score = output[0][class_idx]
        score.backward()

        pooled_grads = self.gradients.mean(dim=[0, 2, 3])
        activations = self.activations[0]

        for i in range(activations.shape[0]):
            activations[i, :, :] *= pooled_grads[i]

        heatmap = activations.mean(dim=0).numpy()
        heatmap = np.maximum(heatmap, 0)
        if heatmap.max() != 0:
            heatmap /= heatmap.max()
        return heatmap


def overlay_heatmap(original_image, heatmap, alpha=0.5):
    img_array = np.array(original_image.resize((380, 380)))
    heatmap_resized = cv2.resize(heatmap, (380, 380))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlay = (alpha * heatmap_colored + (1 - alpha) * img_array).astype(np.uint8)
    return Image.fromarray(overlay)


def analyse_regions(heatmap, image_size=380):
    h = cv2.resize(heatmap, (image_size, image_size))
    cx, cy = image_size // 2, image_size // 2
    r = image_size // 6

    def zone_mean(y1, x1, y2, x2):
        region = h[y1:y2, x1:x2]
        return float(np.mean(region)) if region.size > 0 else 0.0

    return {
        "Optic disc (nasal)": zone_mean(cy - r, cx + r, cy + r, cx + 3 * r),
        "Macula (central)": zone_mean(cy - r, cx - r, cy + r, cx + r),
        "Superior arcade": zone_mean(cy - 3 * r, cx - 2 * r, cy - r, cx + 2 * r),
        "Inferior arcade": zone_mean(cy + r, cx - 2 * r, cy + 3 * r, cx + 2 * r),
        "Peripheral retina": zone_mean(0, 0, r, image_size),
    }


# -----------------------------
# MAIN APP
# -----------------------------
def show_app():
    col_title, col_logout = st.columns([5, 1])
    with col_title:
        st.markdown('<div class="app-header">🩺 RetinoGuard AI</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="app-sub">Welcome, {st.session_state.username} '
            f'| Diabetic Retinopathy Detection System</div>',
            unsafe_allow_html=True
        )
    with col_logout:
        st.markdown(" ", unsafe_allow_html=True)
        if st.button("🚪 Logout", use_container_width=True):
            for key in ["logged_in", "username", "prediction_result", "confidence", "heatmap", "image"]:
                st.session_state.pop(key, None)
            st.rerun()

    st.divider()

    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Model file not found! Place `{MODEL_PATH}` in this folder.")
        st.stop()

    model = load_model()

    # Single centered vertical column for the whole flow
    spacer_l, main_col, spacer_r = st.columns([1, 2, 1])

    with main_col:
        # --- STEP 1: Upload ---
        st.markdown('<div class="section-title">📤 Upload Retinal Image</div>', unsafe_allow_html=True)
        uploaded_image = st.file_uploader(
            "Upload image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )

        if uploaded_image:
            image = Image.open(uploaded_image).convert("RGB")

            # --- STEP 2: Show uploaded image ---
            st.image(image, caption="Uploaded Retina Image", use_container_width=True)

            # --- STEP 3: Predict button ---
            st.markdown(" ", unsafe_allow_html=True)
            if st.button("🧠 Run AI Prediction", use_container_width=True, type="primary"):
                with st.spinner("Analyzing retinal image..."):
                    img_tensor = transform(image).unsqueeze(0)
                    img_tensor.requires_grad_()

                    target_layer = model.features[-1]
                    gradcam = GradCAM(model, target_layer)

                    with torch.enable_grad():
                        output = model(img_tensor)
                        prediction = torch.argmax(output, dim=1).item()
                        confidence = torch.softmax(output, dim=1)[0][prediction].item()
                        heatmap = gradcam.generate(img_tensor, class_idx=prediction)

                    st.session_state.prediction_result = prediction
                    st.session_state.confidence = confidence
                    st.session_state.heatmap = heatmap
                    st.session_state.image = image
                    st.rerun()

        if st.session_state.prediction_result is not None:
            prediction = st.session_state.prediction_result
            confidence = st.session_state.confidence
            heatmap = st.session_state.heatmap
            image = st.session_state.image

            st.divider()

            # --- Prediction Result ---
            st.markdown('<div class="section-title">🩺 Prediction Result</div>', unsafe_allow_html=True)

            if prediction == 0:
                st.markdown(
                    '<div class="result-box-ok">'
                    '<b>✅ No Diabetic Retinopathy Detected</b><br>'
                    'The retina appears healthy. Continue routine check-ups.'
                    '</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="result-box-dr">'
                    '<b>⚠️ Diabetic Retinopathy Detected</b><br>'
                    'Please consult an ophthalmologist immediately.'
                    '</div>',
                    unsafe_allow_html=True
                )

            st.metric("Confidence Score", f"{confidence * 100:.1f}%")
            st.divider()

            # --- STEP 4: Original image + Grad-CAM side by side ---
            st.markdown('<div class="section-title">🔬 Grad-CAM Saliency Map</div>', unsafe_allow_html=True)
            overlay = overlay_heatmap(image, heatmap)

            og_col, cam_col = st.columns(2)
            with og_col:
                st.image(image.resize((380, 380)), caption="Original", use_container_width=True)
            with cam_col:
                st.image(overlay, caption="Activation Heatmap", use_container_width=True)

            st.markdown(
                "<div style='text-align:center;'>🔴 Red = high activation (model focused here)"
                "&nbsp;&nbsp;&nbsp;🔵 Blue = low activation</div>",
                unsafe_allow_html=True
            )
            st.divider()

            # --- STEP 5: Region activation ---
            st.markdown('<div class="section-title">📍 Retinal Region Activation</div>', unsafe_allow_html=True)
            regions = analyse_regions(heatmap)
            for region, score in regions.items():
                level = "🔴 High" if score > 0.6 else "🟡 Moderate" if score > 0.3 else "🟢 Low"
                st.progress(score, text=f"{region}: {level} ({score:.2f})")

            st.info(
                "ℹ️ High activation in the macula or arcades may indicate "
                "microaneurysms, hemorrhages, or exudates — common DR features."
            )
        elif not uploaded_image:
            st.markdown(" ", unsafe_allow_html=True)
            st.markdown(
                "<div style='text-align:center; color:#888;'>👆 Upload a retinal image above, "
                "then click <b>Run AI Prediction</b> to see results</div>",
                unsafe_allow_html=True
            )


# -----------------------------
# ROUTER
# -----------------------------
if not st.session_state.logged_in:
    show_login()
else:
    show_app()