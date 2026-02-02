import torch
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import argparse
from src.model import create_model

# Constants
IMG_SIZE = 256
NUM_CLASSES = 12
# Define class names manually or load from dataset directory structure
CLASS_NAMES = [
    'battery', 'biological', 'brown-glass', 'cardboard', 'clothes',
    'green-glass', 'metal', 'paper', 'plastic', 'shoes', 'trash', 'white-glass'
]

def get_inference_transforms():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2(),
    ])

def predict_image(image_path, model, device):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Image not found at {image_path}")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transform = get_inference_transforms()
    augmented = transform(image=image)
    image_tensor = augmented['image'].unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(probs, 1)
        
    return CLASS_NAMES[pred_idx.item()], confidence.item()

def main():
    parser = argparse.ArgumentParser(description="Garbage Classification Inference")
    parser.add_argument('--image', type=str, required=True, help='Path to image')
    parser.add_argument('--model_path', type=str, default='best_model.pth', help='Path to trained weights')
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load Model
    model = create_model('maxvit_rmlp_tiny_rw_256', NUM_CLASSES).to(device)
    
    if os.path.exists(args.model_path):
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Loaded weights from {args.model_path}")
    else:
        print(f"Warning: Weights file {args.model_path} not found. Using random weights.")
        
    model.eval()
    
    # Predict
    try:
        label, conf = predict_image(args.image, model, device)
        print(f"\nPrediction: {label.upper()}")
        print(f"Confidence: {conf:.4f}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    import os
    main()
