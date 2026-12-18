"""Central settings for the whole project. Every other file imports from here."""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT = OUTPUT_DIR / "best_model.pt"
SPLIT_FILE = ROOT / "dataset" / "splits.json"

# The datasets are large, so they live outside the project folder: in <your user
# folder>/datasets, or in the folder named by the FIRE_DATA_HOME environment variable.
DATA_HOME = Path(os.environ.get("FIRE_DATA_HOME", Path.home() / "datasets"))

# Dataset 1: UAVs-FFDB (one site, filmed from a drone, fire boxes only). Read from
# <data home>/uavs_ffdb/ if that folder exists, otherwise from dataset/raw/ in the project.
UAV_ROOT = DATA_HOME / "uavs_ffdb" if (DATA_HOME / "uavs_ffdb").is_dir() else ROOT / "dataset" / "raw"
UAV_IMAGES = UAV_ROOT / "images"
UAV_ANNOTATIONS = UAV_ROOT / "annotations"
UAV_FIRE_FOLDERS = {"pre_evening_fire", "evening_fire"}

# Dataset 2: D-Fire (21,500 varied images, fire and smoke boxes).
DFIRE_DIR = DATA_HOME / "dfire" / "extracted"

# Dataset 3 (optional): aerial frames with no fire and no smoke but with things that look
# like them from the air (fog, cloud, pale rock, water, autumn colours), made by
# collect_negatives.py from the videos listed in clips.csv.
NEGATIVES_DIR = DATA_HOME / "aerial_negatives"
NEGATIVES_MANIFEST = NEGATIVES_DIR / "clips.csv"
# Every image from both datasets is resized once and stored here as a small JPEG.
CACHE_DIR = DATA_HOME / "fire_cache"

# ---------------------------------------------------------------- what the model looks for
# The ids match the D-Fire label files: 0 = smoke, 1 = fire.
OBJECTS = ["smoke", "fire"]
SMOKE, FIRE = 0, 1

# ---------------------------------------------------------------- image / grid
# Every image is resized to 384x288.
IMG_W, IMG_H = 384, 288
# The detection head works on a grid of 24 x 18 cells; each cell covers 16x16 pixels.
STRIDE = 16
GRID_W, GRID_H = IMG_W // STRIDE, IMG_H // STRIDE

# ---------------------------------------------------------------- UAV data split
SEED = 42
BLOCK_SIZE = 10          # consecutive frames kept together in one split
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15      # the remaining 0.15 is the test set

# ---------------------------------------------------------------- training
EPOCHS = 30
BATCH_SIZE = 32
LR_HEADS = 1e-3          # the new layers start from random values, so they learn fast
LR_BACKBONE = 2e-4       # the pretrained layers are already good, so they change slowly
WEIGHT_DECAY = 1e-4
WORKERS = 4              # background processes that load and augment images

# ---------------------------------------------------------------- loss weights
LAMBDA_BOX = 2.0     # weight of the box-overlap loss
LAMBDA_NOOBJ = 0.5   # empty cells vastly outnumber object cells, so down-weight them

# ---------------------------------------------------------------- detection
CONF_THRESHOLD = 0.4   # default score a box needs to be shown
NMS_IOU = 0.45         # boxes overlapping more than this are treated as duplicates
MATCH_IOU = 0.5        # a prediction counts as correct if IoU with a true box >= 0.5
