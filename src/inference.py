"""The back end: everything needed to go from an image to a result.

Both the dashboard (app.py) and the command-line tool (predict.py) call these
three functions, so there is exactly one place where prediction happens.
"""
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from config import CHECKPOINT, CLASSES, FIRE_CLASS_IDS, IMG_H, IMG_W
from model import FireNet
from utils import decode


def load_model():
    """Build the network and load the trained weights. Uses the GPU if there is one,
    otherwise the CPU (the hosted dashboard runs on CPU)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FireNet().to(device)
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()  # switch off dropout and use the stored batch-norm statistics
    return model, device


def predict_image(model, device, image, conf_threshold):
    """Run one PIL image through the model.

    Returns a dictionary with the predicted class, the probability of every class,
    and the fire boxes in pixel coordinates of the ORIGINAL image.
    """
    image = image.convert("RGB")
    # Same preprocessing as in training: resize to 384x288, scale pixels to 0..1.
    resized = np.array(image.resize((IMG_W, IMG_H), Image.BILINEAR))
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)

    start = time.perf_counter()
    with torch.no_grad():  # no gradients needed when we are not training
        class_scores, grid = model(tensor)
    elapsed_ms = (time.perf_counter() - start) * 1000

    probabilities = torch.softmax(class_scores[0], dim=0).cpu().numpy()
    class_id = int(probabilities.argmax())

    # Boxes come out in 0..1, so multiply by the original width and height.
    width, height = image.size
    boxes = [{"x1": round(x1 * width), "y1": round(y1 * height),
              "x2": round(x2 * width), "y2": round(y2 * height), "confidence": float(score)}
             for x1, y1, x2, y2, score in decode(grid, conf_threshold)[0]]

    return {
        "class_id": class_id,
        "class_name": CLASSES[class_id],
        "confidence": float(probabilities[class_id]),
        "probabilities": {name: float(p) for name, p in zip(CLASSES, probabilities)},
        "is_fire": class_id in FIRE_CLASS_IDS,
        "boxes": boxes,
        "time_ms": elapsed_ms,
    }


def draw_result(image, result):
    """Return a copy of the image with the fire boxes drawn on it."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    line = max(2, annotated.width // 200)
    font = ImageFont.load_default(size=max(12, annotated.width // 40))
    for box in result["boxes"]:
        draw.rectangle([box["x1"], box["y1"], box["x2"], box["y2"]], outline="red", width=line)
        label = f"fire {box['confidence']:.0%}"
        text_box = draw.textbbox((box["x1"], box["y1"]), label, font=font, anchor="lb")
        if text_box[1] < 0:  # no room above the box, so put the label below it
            text_box = draw.textbbox((box["x1"], box["y2"]), label, font=font, anchor="lt")
        draw.rectangle(text_box, fill="red")
        draw.text((text_box[0], text_box[1]), label, fill="white", font=font, anchor="lt")
    return annotated
