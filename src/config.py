"""Central settings for the whole project. Every other file imports from here."""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
RAW_IMAGES = ROOT / "dataset" / "raw" / "images"
RAW_ANNOTATIONS = ROOT / "dataset" / "raw" / "annotations"
SPLIT_FILE = ROOT / "dataset" / "splits.json"
OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT = OUTPUT_DIR / "best_model.pt"

# ---------------------------------------------------------------- classes
# The folder names under dataset/raw/images, in the order used as class ids 0..3.
CLASSES = ["pre_evening_forest", "evening_forest", "pre_evening_fire", "evening_fire"]
FIRE_CLASS_IDS = {2, 3}  # the two classes that contain fire

# ---------------------------------------------------------------- image / grid
# Every image is resized to 384x288 (the same 4:3 shape as the 640x480 originals).
IMG_W, IMG_H = 384, 288
# The backbone halves the image 4 times (2*2*2*2 = 16), so the detection head
# sees a grid of 24 x 18 cells. Each cell is responsible for one 16x16 pixel patch.
STRIDE = 16
GRID_W, GRID_H = IMG_W // STRIDE, IMG_H // STRIDE

# ---------------------------------------------------------------- data split
SEED = 42
BLOCK_SIZE = 10          # consecutive frames kept together in one split
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15      # the remaining 0.15 is the test set

# ---------------------------------------------------------------- training
EPOCHS = 60
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# ---------------------------------------------------------------- loss weights
LAMBDA_BOX = 5.0     # box-coordinate errors matter more than objectness errors
LAMBDA_NOOBJ = 0.5   # empty cells vastly outnumber fire cells, so down-weight them

# ---------------------------------------------------------------- detection
CONF_THRESHOLD = 0.5   # default score a box needs to be shown
NMS_IOU = 0.45         # boxes overlapping more than this are treated as duplicates
MATCH_IOU = 0.5        # a prediction counts as correct if IoU with a true box >= 0.5
