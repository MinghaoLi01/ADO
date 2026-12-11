"""Utilities required by ADO."""
from PIL import Image

def freeze_params(params):
    for param in params:
        param.requires_grad_(False)

def numpy_to_pil(images):
    if images.ndim == 3:
        images = images[None, ...]
    images = (images * 255).round().astype("uint8")
    return [Image.fromarray(image) for image in images]
