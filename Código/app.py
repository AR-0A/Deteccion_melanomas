import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image
import os
import matplotlib
matplotlib.use('Agg') # Avoid GUI issues in non-interactive environments
import matplotlib.pyplot as plt

# Local imports
try:
    from model import MelanomaHybridModel
    from features import extract_features
    from gradcam import GradCAM, overlay_heatmap
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from model import MelanomaHybridModel
    from features import extract_features
    from gradcam import GradCAM, overlay_heatmap

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MelanomaHybridModel(backbone_name='efficientnet_b0')
    
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "best_model.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    else:
        st.warning("No se encontraron los pesos del modelo. Usando pesos aleatorios para la demostración.")
    
    model.to(device)
    model.eval()
    return model, device

def apply_custom_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        
        .stApp {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        }
        
        .main-card {
            background: rgba(255, 255, 255, 0.4);
            backdrop-filter: blur(12px);
            border-radius: 20px;
            padding: 30px;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
            margin-bottom: 25px;
            color: #1a2a6c;
        }
        
        .feature-card {
            background: rgba(255, 255, 255, 0.3);
            backdrop-filter: blur(8px);
            border-radius: 12px;
            padding: 15px;
            border: 1px solid rgba(255, 255, 255, 0.2);
            margin-bottom: 10px;
        }
        
        .feature-name {
            font-weight: 600;
            color: #1a2a6c;
            font-size: 0.9em;
        }
        
        .feature-value {
            font-family: monospace;
            color: #2c3e50;
            font-size: 1.1em;
            float: right;
        }
        
        .result-card {
            padding: 25px;
            border-radius: 15px;
            color: white;
            text-align: center;
            font-weight: 700;
            font-size: 24px;
            margin: 20px 0;
            animation: fadeIn 0.8s ease-in-out;
        }
        
        .benign {
            background: linear-gradient(90deg, #11998e 0%, #38ef7d 100%);
            box-shadow: 0 4px 15px rgba(56, 239, 125, 0.4);
        }
        
        .malignant {
            background: linear-gradient(90deg, #cb2d3e 0%, #ef473a 100%);
            box-shadow: 0 4px 15px rgba(239, 71, 58, 0.4);
        }
        
        @keyframes fadeIn {
            0% { opacity: 0; transform: translateY(10px); }
            100% { opacity: 1; transform: translateY(0); }
        }
        
        .sidebar .sidebar-content {
            background-color: #ffffff;
        }
        
        h1, h2, h3, h4 {
            color: #1a2a6c;
            font-weight: 700;
        }
    </style>
    """, unsafe_allow_html=True)

def main():
    st.set_page_config(page_title="Detector de Melanoma", page_icon="⚕️", layout="wide")
    apply_custom_css()
    
    # Header with Logo
    logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")
    
    col_logo, col_title = st.columns([1, 6])
    with col_logo:
        if os.path.exists(logo_path):
            st.image(logo_path, width=80)
    with col_title:
        st.title("🔎 Detector de Melanoma")
        st.markdown("**Sistema Avanzado de Análisis Dermatoscópico**")

    st.markdown("""
    <div class="main-card">
    Suba una imagen dermatoscópica para evaluar el riesgo de melanoma (Benigno vs Maligno).
    El sistema utiliza Aprendizaje Profundo (EfficientNet) combinado con características morfológicas de asimetría y color.
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.header("Opciones de Visualización")
    show_gradcam = st.sidebar.checkbox("Mostrar Explicabilidad (Grad-CAM)", value=True)
    show_features = st.sidebar.checkbox("Mostrar Características Manuales", value=True)
    
    # File Uploader
    st.sidebar.divider()
    uploaded_file = st.sidebar.file_uploader("Subir Imagen", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Load Image
        image = Image.open(uploaded_file).convert('RGB')
        img_np = np.array(image)
        
        # Display
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Imagen Subida", use_container_width=True)
        
        with col2:
            st.write("### Análisis de la Lesión")
            if st.button("🚀 Analizar Lesión"):
                with st.spinner("Analizando imagen... (Extrayendo características y procesando)"):
                    model, device = load_model()
                    
                    # Preprocess for Model
                    features = extract_features(img_np)
                    feat_tensor = torch.from_numpy(features).unsqueeze(0).to(device)
                    
                    img_resized = image.resize((224, 224))
                    from torchvision import transforms
                    preprocess = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    ])
                    img_tensor = preprocess(img_resized).unsqueeze(0).to(device)
                    
                    # Inference
                    with torch.no_grad():
                        logits = model(img_tensor, feat_tensor)
                        prob = torch.sigmoid(logits).item()
                        
                    # Results
                    st.divider()
                    
                    if prob > 0.5:
                        st.markdown(f'<div class="result-card malignant">Predicción: MALIGNO</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="result-card benign">Predicción: BENIGNO</div>', unsafe_allow_html=True)
                    
                    # Detailed Information panels
                    st.write("---")
                    cols = st.columns(2)
                    
                    if show_features:
                        with cols[0]:
                            st.write("#### 📊 Características")
                            
                            # Custom feature display instead of st.json
                            feat_labels = [
                                ("Asimetría Horizontal", f"{features[0]:.4f}"),
                                ("Asimetría Vertical", f"{features[1]:.4f}"),
                                ("Desviación Color (R)", f"{features[2]:.4f}"),
                                ("Entropía Color (R)", f"{features[5]:.4f}")
                            ]
                            
                            for label, val in feat_labels:
                                st.markdown(f"""
                                <div class="feature-card">
                                    <span class="feature-name">{label}</span>
                                    <span class="feature-value">{val}</span>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            # Interpretation
                            if features[0] > 0.2 or features[1] > 0.2:
                                st.warning("⚠️ Alta Asimetría Detectada")
                            if features[2] > 0.3:
                                st.warning("⚠️ Alta Variabilidad de Color Detectada")

                    if show_gradcam:
                        with cols[1]:
                            st.write("#### 🎯 Mapa de Calor")
                            cam_hook = GradCAM(model, model.get_cam_layer())
                            cam = cam_hook(img_tensor, feat_tensor)
                            
                            img_resized_np = np.array(img_resized)
                            heatmap_img = overlay_heatmap(img_resized_np, cam, alpha=0.6)
                            
                            st.image(heatmap_img, caption="Zona roja = Mayor importancia diagnóstica", use_container_width=True)

if __name__ == "__main__":
    main()
