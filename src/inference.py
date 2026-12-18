"""The back end: everything needed to go from an image to a result.

Both the dashboard (app.py) and the command-line tool (predict.py) call these
functions, so there is exactly one place where prediction happens.
"""
import json
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from config import CHECKPOINT, CONF_THRESHOLD, FIRE, IMG_H, IMG_W, OBJECTS, OUTPUT_DIR, SMOKE
from model import FireNet
from utils import decode

BOX_COLOURS = {"fire": (230, 30, 30), "smoke": (30, 130, 255)}


def load_model(weights=CHECKPOINT):
    """Build the network and load the trained weights. Uses the GPU if there is one,
    otherwise the CPU (the hosted dashboard runs on CPU)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FireNet().to(device)
    checkpoint = torch.load(weights, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()  # switch off dropout and use the stored batch-norm statistics
    return model, device


def default_thresholds(file=OUTPUT_DIR / "metrics.json"):
    """The box-confidence thresholds chosen on the validation set by evaluate.py."""
    saved = json.loads(file.read_text()).get("thresholds") if file.exists() else None
    return saved or {name: CONF_THRESHOLD for name in OBJECTS}


def predict_image(model, device, image, thresholds=None):
    """Run one PIL image through the model.

    thresholds: {"smoke": 0.4, "fire": 0.4}, the minimum confidence for a box to count.
    Returns a dictionary with the fire and smoke probabilities for the whole image and
    the boxes in pixel coordinates of the ORIGINAL image.
    """
    thresholds = thresholds or default_thresholds()
    image = image.convert("RGB")
    # Same preprocessing as in training: resize to 384x288, scale pixels to 0..1.
    resized = np.array(image.resize((IMG_W, IMG_H), Image.BILINEAR))
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)

    start = time.perf_counter()
    with torch.no_grad():  # no gradients needed when we are not training
        class_scores, grid = model(tensor)
    elapsed_ms = (time.perf_counter() - start) * 1000

    probabilities = torch.sigmoid(class_scores[0]).cpu().numpy()
    # Boxes come out in 0..1, so multiply by the original width and height.
    width, height = image.size
    detections = decode(grid, [thresholds[name] for name in OBJECTS])[0]
    boxes = [{"type": OBJECTS[int(class_id)], "confidence": float(score),
              "x1": round(x1 * width), "y1": round(y1 * height),
              "x2": round(x2 * width), "y2": round(y2 * height)}
             for x1, y1, x2, y2, score, class_id in detections]
    boxes.sort(key=lambda box: -box["confidence"])

    # An image counts as containing fire if EITHER head says so: the classifier is
    # confident, or the detector found at least one fire box. Same for smoke.
    has_fire = bool(probabilities[FIRE] > 0.5 or any(b["type"] == "fire" for b in boxes))
    has_smoke = bool(probabilities[SMOKE] > 0.5 or any(b["type"] == "smoke" for b in boxes))
    return {
        "fire_probability": float(probabilities[FIRE]),
        "smoke_probability": float(probabilities[SMOKE]),
        "has_fire": has_fire,
        "has_smoke": has_smoke,
        "verdict": ("fire and smoke" if has_fire and has_smoke else "fire" if has_fire else
                    "smoke" if has_smoke else "no fire or smoke"),
        "boxes": boxes,
        "time_ms": elapsed_ms,
    }


def draw_result(image, result):
    """Return a copy of the image with the boxes drawn on it (red = fire, blue = smoke)."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    line = max(2, annotated.width // 200)
    font = ImageFont.load_default(size=max(12, annotated.width // 40))
    for box in sorted(result["boxes"], key=lambda b: b["type"] == "fire"):  # fire drawn on top
        colour = BOX_COLOURS[box["type"]]
        draw.rectangle([box["x1"], box["y1"], box["x2"], box["y2"]], outline=colour, width=line)
        label = f"{box['type']} {box['confidence']:.0%}"
        text_box = draw.textbbox((box["x1"], box["y1"]), label, font=font, anchor="lb")
        if text_box[1] < 0:  # no room above the box, so put the label inside its top edge
            text_box = draw.textbbox((box["x1"], box["y1"]), label, font=font, anchor="lt")
        draw.rectangle(text_box, fill=colour)
        draw.text((text_box[0], text_box[1]), label, fill="white", font=font, anchor="lt")
    return annotated
