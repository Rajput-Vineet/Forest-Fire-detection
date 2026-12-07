"""Step 7: use the trained model on any image (or a folder of images) from the terminal.

Run:  python src/predict.py path/to/image.png
      python src/predict.py path/to/folder --conf 0.4

Prints the predicted class and fire boxes, and saves a copy of each image with the
boxes drawn on it in outputs/predictions/.
"""
import argparse
import json
from pathlib import Path

from PIL import Image

from config import CONF_THRESHOLD, OUTPUT_DIR
from inference import draw_result, load_model, predict_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="an image file or a folder of images")
    parser.add_argument("--conf", type=float, default=None, help="minimum box confidence")
    args = parser.parse_args()

    # Use the threshold chosen by evaluate.py if it has been run.
    threshold = args.conf
    metrics_file = OUTPUT_DIR / "metrics.json"
    if threshold is None:
        threshold = (json.loads(metrics_file.read_text())["conf_threshold"]
                     if metrics_file.exists() else CONF_THRESHOLD)

    model, device = load_model()
    source = Path(args.path)
    files = ([source] if source.is_file() else
             sorted(p for p in source.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}))
    save_dir = OUTPUT_DIR / "predictions"
    save_dir.mkdir(parents=True, exist_ok=True)

    for file in files:
        image = Image.open(file)
        result = predict_image(model, device, image, threshold)
        draw_result(image, result).save(save_dir / f"{file.stem}_pred.png")
        print(f"{file.name}: {result['class_name']} ({result['confidence']:.0%}), "
              f"fire boxes: {len(result['boxes'])}")
    print("annotated images saved in", save_dir)


if __name__ == "__main__":
    main()
