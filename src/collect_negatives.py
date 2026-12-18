"""Step 1b (optional): make "no fire, no smoke" training images from aerial videos.

On real drone footage the model raised false alarms on fog, haze, pale rock, water and
autumn colours. Its training data has few aerial views of such things, so this collects
them: frames from aerial videos that contain no fire and no smoke at all.

Run:  python src/collect_negatives.py
      then python src/prepare_data.py, which adds the frames as a third dataset.

It reads <data folder>/aerial_negatives/clips.csv, one row per video, with the columns
  clip      a short name, used for the frame folder and file names
  file      the video's file name in aerial_negatives/videos/
  split     train, val or test: every frame of a video goes to the same split
  url       where to download the video if it is not there yet
  category, licence, author, page   where it came from (CC BY needs the author named)

From each video one frame every --every seconds is checked with the current model.
  train videos: every frame where the model wrongly sees fire or smoke is kept (those are
                the ones it learns most from), plus a random choice of the others.
  val and test: frames are kept evenly through the video, so the false-alarm rate measured
                on them later is not inflated by picking the hard frames.
Frames are saved at twice the model's size in frames/<clip>/; report.csv lists, per video,
how often the current model was fooled.
"""
import argparse
import csv
import random
import time
import urllib.request
from pathlib import Path

import cv2

from config import IMG_H, IMG_W, NEGATIVES_DIR, NEGATIVES_MANIFEST, SEED
from inference import default_thresholds, load_model
from live import predict_frame

USER_AGENT = "ForestFireDetector/1.0 (training data; one file at a time)"


def download(url, path):
    """Download one file, waiting and retrying if the server says it is too busy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(1, 5):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            partial.replace(path)
            return
        except Exception as error:  # HTTP 429 (too many requests), dropped connection, ...
            print(f"    download failed ({error}), waiting {30 * attempt} s")
            partial.unlink(missing_ok=True)
            time.sleep(30 * attempt)
    raise SystemExit(f"could not download {url}")


def sample_frames(video, every, model, device, thresholds):
    """Check one frame every `every` seconds. Returns a list of (seconds, fooled_fire,
    fooled_smoke, jpeg bytes at twice the model's size)."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * every))
    frames, index = [], 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        result = predict_frame(model, device, frame, thresholds)
        small = cv2.resize(frame, (2 * IMG_W, 2 * IMG_H), interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        frames.append((index / fps, result["has_fire"], result["has_smoke"], jpeg))
        for _ in range(step - 1):  # skip ahead by decoding, not seeking: seeking is unreliable in some videos
            if not capture.grab():
                break
        index += step
    capture.release()
    return frames


def choose(frames, split, max_per_clip, min_random, rng):
    if split == "train":
        fooled = [f for f in frames if f[1] or f[2]]
        others = [f for f in frames if not (f[1] or f[2])]
        rng.shuffle(fooled)
        fooled = fooled[:max_per_clip]
        n_others = min(len(others), max(min_random, len(fooled)), max_per_clip - len(fooled))
        return sorted(fooled + rng.sample(others, n_others))
    # val and test: evenly spaced
    if len(frames) <= max_per_clip:
        return frames
    return [frames[round(i * (len(frames) - 1) / (max_per_clip - 1))] for i in range(max_per_clip)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--every", type=float, default=2.0, help="seconds between checked frames (default 2)")
    parser.add_argument("--max-per-clip", type=int, default=150, help="most frames kept from one video")
    parser.add_argument("--min-random", type=int, default=20,
                        help="train videos: at least this many frames that did not fool the model")
    args = parser.parse_args()
    if not NEGATIVES_MANIFEST.exists():
        raise SystemExit(f"no list of videos: {NEGATIVES_MANIFEST}")
    # utf-8-sig: Excel and Notepad often start a CSV with an invisible byte-order mark
    with NEGATIVES_MANIFEST.open(newline="", encoding="utf-8-sig") as file:
        clips = list(csv.DictReader(file))
    # Check every row before downloading anything (a comma in an unquoted field shifts the columns).
    bad = [c.get("clip") for c in clips if c.get("split") not in ("train", "val", "test")
           or not (c.get("url") or "").startswith(("http://", "https://"))]
    if bad:
        raise SystemExit(f"clips.csv: split must be train, val or test and url a web address; check rows {bad}")

    model, device = load_model()
    thresholds = default_thresholds()
    rng = random.Random(SEED)
    report = []
    for clip in clips:
        video = NEGATIVES_DIR / "videos" / clip["file"]
        if not video.exists():
            print(f"{clip['clip']}: downloading ...")
            download(clip["url"], video)
            time.sleep(5)  # be gentle with the server between files
        frames = sample_frames(video, args.every, model, device, thresholds)
        kept = choose(frames, clip["split"], args.max_per_clip, args.min_random, rng)
        out_dir = NEGATIVES_DIR / "frames" / clip["clip"]
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("*.jpg"):  # a re-run replaces the clip's frames
            old.unlink()
        for seconds, _, _, jpeg in kept:
            (out_dir / f"{clip['clip']}_{round(seconds * 10):06d}.jpg").write_bytes(jpeg)
        row = {"clip": clip["clip"], "split": clip["split"], "category": clip.get("category", ""),
               "frames_checked": len(frames),
               "fire_false_alarms": sum(f[1] for f in frames),
               "smoke_false_alarms": sum(f[2] for f in frames),
               "kept": len(kept)}
        report.append(row)
        print(f"{clip['clip']:<22} {clip['split']:<5} checked {len(frames):4}, model fooled: fire "
              f"{row['fire_false_alarms']:3}, smoke {row['smoke_false_alarms']:3}; kept {len(kept)}")

    with (NEGATIVES_DIR / "report.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    for split in ("train", "val", "test"):
        rows = [r for r in report if r["split"] == split]
        checked = sum(r["frames_checked"] for r in rows)
        if checked:
            fooled = sum(max(r["fire_false_alarms"], r["smoke_false_alarms"]) for r in rows)
            print(f"{split:<5}: {len(rows)} videos, {sum(r['kept'] for r in rows)} frames kept; "
                  f"the current model was fooled on at least {fooled / checked:.0%} of the frames checked")
    print("saved", NEGATIVES_DIR / "report.csv", "- next: python src/prepare_data.py")


if __name__ == "__main__":
    main()
