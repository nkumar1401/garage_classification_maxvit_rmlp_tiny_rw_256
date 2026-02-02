import streamlit as st
import torch
import timm
import cv2
import numpy as np
from PIL import Image
import torch.nn.functional as F
import os

# --- PAGE CONFIGURATION ---
page_icon = Image.open("Gemini_Generated_Image_nnumr1nnumr1nnum.png")
st.set_page_config(
    page_title="Swachh Bharat AI - Garbage Classifier",
    page_icon=page_icon,
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS (SWACHH BHARAT THEME) ---
# Colors: Saffron (#FF9933), White (#FFFFFF), Green (#138808), Blue Wheel (#000080)
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #f8f9fa;
    }
    
    /* Header Gradient */
    .main-header {
        background: linear-gradient(90deg, #FF9933 0%, #FFFFFF 50%, #138808 100%);
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .main-header h1 {
        color: #000080; /* Navy Blue like Ashoka Chakra */
        font-family: 'Helvetica Neue', sans-serif;
        font-weight: 800;
        text-shadow: 1px 1px 2px rgba(255,255,255,0.8);
        margin: 0;
    }
    
    .main-header p {
        color: #333;
        font-weight: 600;
        font-size: 1.2rem;
        margin-top: 10px;
    }

    /* File Uploader styling */
    .stFileUploader {
        border: 2px dashed #138808;
        border-radius: 10px;
        padding: 20px;
        background-color: #f0fff4;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(45deg, #FF9933, #ffbd69);
        color: white;
        border: none;
        padding: 10px 24px;
        text-align: center;
        text-decoration: none;
        display: inline-block;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 25px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.2);
        font-weight: bold;
        width: 100%;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.3);
    }

    /* Result Card */
    .result-card {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        border-left: 10px solid #138808;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        text-align: center;
        margin-top: 2rem;
    }
    
    .result-title {
        color: #138808;
        font-size: 2rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    
    .confidence-text {
        color: #666;
        font-size: 1.1rem;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background-color: #fff;
    }
    
    .sidebar-text {
        font-size: 1.1rem;
        color: #444;
    }

</style>
""", unsafe_allow_html=True)

# --- HEADER SECTION ---
st.markdown("""
<div class="main-header">
    <h1>♻️ Swachh Bharat Abhiyan AI 🇮🇳</h1>
    <p>Smart Garbage Classification for a Cleaner India</p>
</div>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.image("gemini_generated_image_nnumr1nnumr1nnum.png", use_container_width=True)
    st.markdown("### About")
    st.info(
        """
        This AI-powered dashboard helps segregate waste by classifying it into 12 distinct categories.
        
        **Supported Categories:**
        - Battery, Biological, Brown Glass
        - Cardboard, Clothes, Green Glass
        - Metal, Paper, Plastic
        - Shoes, Trash, White Glass
        
        *Contribute to a cleaner nation by segregating waste correctly!*
        """
    )
    st.markdown("### 🧠 How it Works")
    st.info(
        """
        **1. It Can't "Read":**  
        The AI looks at **shapes, textures, and colors** (like a baby). It does not read text on labels (like "Moisturizer").
        
        **2. Mixed Objects:**  
        If an image has **Eggs (Biological)** AND **Plastic**, the AI is forced to pick the *one* strongest match. It cannot say "Both".
        """
    )
    st.markdown("---")
    st.write("Developed for **Guvi Music RNN Project**")

# --- MODEL LOADING ---
@st.cache_resource
def load_model(model_path="best_model.pth", num_classes=12):
    try:
        model = timm.create_model('maxvit_rmlp_tiny_rw_256', pretrained=False, num_classes=num_classes)
        # Load weights
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint, strict=False) # strict=False to handle potential minor mismatches if any
        model.to(device)
        model.eval()
        return model, device
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

# --- CONSTANTS ---
CLASSES = [
    'battery', 'biological', 'brown-glass', 'cardboard', 'clothes', 
    'green-glass', 'metal', 'paper', 'plastic', 'shoes', 'trash', 'white-glass'
]
IMG_SIZE = 256

# --- MAIN LOGIC ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload Waste Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Uploaded Image', use_container_width=True, channels="RGB")

with col2:
    st.subheader("🔍 Classification")
    if uploaded_file is not None:
        # Load Model
        with st.spinner('Loading AI Model...'):
            model, device = load_model()
        
        if model:
            # Preprocess
            img = image.resize((IMG_SIZE, IMG_SIZE))
            img_array = np.array(img).astype(np.float32) / 255.0
            # Normalize (ImageNet stats)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_array = (img_array - mean) / std
            
            # To Tensor
            img_array = img_array.astype(np.float32)
            img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0).to(device)
            
            # Predict
            if st.button("Classify Waste", key="classify_btn"):
                with st.spinner('Analyzing content...'):
                    with torch.no_grad():
                        # 1. Original Prediction
                        out1 = model(img_tensor)
                        
                        # 2. Flipped Prediction (TTA)
                        img_flip = torch.flip(img_tensor, dims=[3])
                        out2 = model(img_flip)
                        
                        # Average
                        outputs = (out1 + out2) / 2.0
                        
                        probs = F.softmax(outputs, dim=1)[0].cpu().numpy()
                        pred_idx = np.argmax(probs)
                        confidence = probs[pred_idx] * 100
                        pred_label = CLASSES[pred_idx]
                
                # Display Result
                if confidence < 40.0:
                     st.markdown(f"""
                    <div class="result-card" style="border-left: 10px solid #ffcc00;">
                        <div class="result-title" style="color: #bc8c00;">⚠️ UNCERTAIN</div>
                        <div class="confidence-text">Confidence is low ({confidence:.2f}%).<br>
                        This object might not belong to the 12 trained categories, or the image is unclear.<br>
                        <em>Closest match: {pred_label.upper()}</em></div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-title">{pred_label.upper()}</div>
                        <div class="confidence-text">Confidence: {confidence:.2f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Show top 3 probabilities
                st.markdown("### Top 3 Predictions")
                top3_idx = probs.argsort()[-3:][::-1]
                for idx in top3_idx:
                    label = CLASSES[idx]
                    score = probs[idx] * 100
                    st.progress(int(score))
                    st.caption(f"{label.capitalize()}: {score:.1f}%")

    else:
        st.info("Please upload an image to begin classification.")
        st.markdown("""
        <div style="text-align: center; margin-top: 50px; opacity: 0.5;">
            <h1>🗑️ ➡️ ♻️</h1>
            <p>Waiting for input...</p>
        </div>
        """, unsafe_allow_html=True)

# --- FOOTER ---
st.markdown("""
<div style="text-align: center; margin-top: 5rem; color: #888;">
    <small>Powered by Advanced MaxViT Transformer Model &bull; Promote Recycling</small>
</div>
""", unsafe_allow_html=True)
