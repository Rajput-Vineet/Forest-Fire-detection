"""The back end: everything needed to go from an image to a result.

Both the dashboard (app.py) and the command-line tool (predict.py) call these
functions, so there is exactly one place where prediction happens.
"""
import json
import time

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from config import CHECKPOINT, CONF_THRESHOLD, FIRE, IMG_H, IMG_W, OBJECTS, OUTPUT_DIR, SMOKE
from model import FireNet
from utils import decode

BOX_COLOURS = {"fire": (230, 30, 30), "smoke": (30, 130, 255)}
AREA_LEVEL = 0.4   # a spot belongs to the fire area if its evidence is at least 40% of the strongest spot
AREA_TINT = 0.18  # how strongly the area is tinted (0 = not at all, 1 = solid colour)


def load_model():
    """Build the network and load the trained weights. Uses the GPU if there is one,
    otherwise the CPU (the hosted dashboard runs on CPU)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FireNet().to(device)
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()  # switch off dropout and use the stored batch-norm statistics
    return model, device


def default_thresholds():
    """The box-confidence thresholds chosen on the validation set by evaluate.py."""
    file = OUTPUT_DIR / "metrics.json"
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
        class_scores, grid, evidence = model(tensor, with_evidence=True)
    elapsed_ms = (time.perf_counter() - start) * 1000

    probabilities = torch.sigmoid(class_scores[0]).cpu().numpy()
    evidence = evidence[0].cpu().numpy()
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

    # Areas: where the CLASSIFIER saw fire or smoke. The detector draws a box around a
    # fire it can treat as one object; a wall of flame that fills the picture has no
    # clear centre or edges, so it gets few boxes. The classifier's evidence map still
    # covers it. Only given when the classifier itself says yes for that type.
    areas = {}
    for class_id, name in enumerate(OBJECTS):
        if probabilities[class_id] > 0.5 and evidence[class_id].max() > 0:
            areas[name] = np.clip(evidence[class_id] / evidence[class_id].max(), 0, 1)
    return {
        "areas": areas,
        "area_share": {name: float((smooth(area, (96, 72)) >= AREA_LEVEL).mean()) for name, area in areas.items()},
        "fire_probability": float(probabilities[FIRE]),
        "smoke_probability": float(probabilities[SMOKE]),
        "has_fire": has_fire,
        "has_smoke": has_smoke,
        "verdict": ("fire and smoke" if has_fire and has_smoke else "fire" if has_fire else
                    "smoke" if has_smoke else "no fire or smoke"),
        "boxes": boxes,
        "time_ms": elapsed_ms,
    }


def smooth(area, size):
    """Enlarge a 9 x 12 evidence map (values 0..1) to `size` = (width, height), smoothly."""
    small = Image.fromarray((area * 255).astype(np.uint8))
    return np.asarray(small.resize(size, Image.BICUBIC), dtype=np.float32) / 255


def draw_areas(annotated, areas):
    """Shade and outline the parts of the image where the classifier saw fire or smoke."""
    line = max(2, annotated.width // 200)
    for name in ("smoke", "fire"):  # fire drawn last, so it is on top
        if name not in areas:
            continue
        inside = smooth(areas[name], annotated.size) >= AREA_LEVEL
        mask = Image.fromarray((inside * 255).astype(np.uint8))
        colour = Image.new("RGB", annotated.size, BOX_COLOURS[name])
        # A light tint inside the area ...
        annotated.paste(colour, mask=mask.point(lambda v: v * AREA_TINT))
        # ... and a solid line along its edge (the mask minus a slightly shrunken copy).
        edge = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(2 * line + 1)))
        annotated.paste(colour, mask=edge)
    return annotated


def draw_result(image, result, show_areas=True):
    """Return a copy of the image with the result drawn on it (red = fire, blue = smoke):
    shaded areas from the classifier and boxes from the detector."""
    annotated = image.convert("RGB").copy()
    if show_areas:
        draw_areas(annotated, result.get("areas", {}))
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
