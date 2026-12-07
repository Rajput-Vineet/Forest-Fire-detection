"""Step 7: use the trained model on any image (or a folder of images) from the terminal.

Run:  python src/predict.py path/to/image.jpg
      python src/predict.py path/to/folder --conf 0.3

Prints the result for each image and saves a copy with the boxes drawn on it in
outputs/predictions/.
"""
import argparse
from pathlib import Path

from PIL import Image

from config import OBJECTS, OUTPUT_DIR
from inference import default_thresholds, draw_result, load_model, predict_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="an image file or a folder of images")
    parser.add_argument("--conf", type=float, default=None,
                        help="minimum box confidence (default: the values chosen by evaluate.py)")
    args = parser.parse_args()
    thresholds = {name: args.conf for name in OBJECTS} if args.conf is not None else default_thresholds()

    model, device = load_model()
    source = Path(args.path)
    files = ([source] if source.is_file() else
             sorted(p for p in source.iterdir()
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}))
    save_dir = OUTPUT_DIR / "predictions"
    save_dir.mkdir(parents=True, exist_ok=True)

    for file in files:
        image = Image.open(file)
        result = predict_image(model, device, image, thresholds)
        draw_result(image, result).save(save_dir / f"{file.stem}_pred.png")
        fire_boxes = sum(box["type"] == "fire" for box in result["boxes"])
        print(f"{file.name}: {result['verdict'].upper()}  "
              f"(fire {result['fire_probability']:.0%}, smoke {result['smoke_probability']:.0%}, "
              f"{fire_boxes} fire boxes, {len(result['boxes']) - fire_boxes} smoke boxes)")
    print("annotated images saved in", save_dir)


if __name__ == "__main__":
    main()
