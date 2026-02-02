import timm
import torch.nn as nn

def create_model(model_name, num_classes, pretrained=True):
    """
    Creates a timm model.
    Recommended: 'maxvit_rmlp_tiny_rw_256' for ImageNet-level performance on limited compute.
    """
    print(f"Creating model: {model_name}")
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes
    )
    return model
