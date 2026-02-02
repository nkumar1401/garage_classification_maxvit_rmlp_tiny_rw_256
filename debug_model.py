import torch
import timm
import os
import sys

MODEL_PATH = "best_model.pth"
MODEL_NAME = 'maxvit_rmlp_tiny_rw_256'
NUM_CLASSES = 12

def check_model():
    print(f"Checking model: {MODEL_NAME}")
    print(f"Path: {MODEL_PATH}")

    if not os.path.exists(MODEL_PATH):
        print("ERROR: best_model.pth not found!")
        return

    try:
        # Load State Dict
        sd = torch.load(MODEL_PATH, map_location='cpu')
        print("State dict loaded keys:", list(sd.keys())[:5])
        
        # Create Model
        model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NUM_CLASSES)
        print("Model created.")
        
        # Load Weights
        incompatible = model.load_state_dict(sd, strict=False)
        print(f"Load result: {incompatible}")
        
        if incompatible.missing_keys:
             print(f"WARNING: {len(incompatible.missing_keys)} missing keys.")
        if incompatible.unexpected_keys:
             print(f"WARNING: {len(incompatible.unexpected_keys)} unexpected keys. This hints at architecture mismatch!")
             
    except Exception as e:
        print(f"EXCEPTION: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    check_model()
