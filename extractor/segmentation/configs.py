"""PV-Hawk settings retained independently of the legacy model library."""

from pathlib import Path
import numpy as np

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


class PVConfig:
    NAME = "pv_modules"
    DATASET_TRAIN_PATH = "/pv_segmentation_dataset/train"
    DATASET_VAL_PATH = "/pv_segmentation_dataset/val"
    MODEL_DIR = str(WEIGHTS_DIR / "logs")
    USE_TRUNCATED_MODULES = False
    GPU_COUNT = 1
    IMAGES_PER_GPU = 2
    NUM_CLASSES = 2
    MAX_GT_INSTANCES = 200
    DETECTION_MAX_INSTANCES = 200
    DETECTION_MIN_CONFIDENCE = 0.9
    LEARNING_RATE = 0.001
    LEARNING_MOMENTUM = 0.9
    WEIGHT_DECAY = 0.0001
    TRAIN_BN = False

    def __init__(self):
        self.BATCH_SIZE = max(1, self.GPU_COUNT * self.IMAGES_PER_GPU)

    def display(self):
        for key in sorted(dir(self)):
            if key.isupper():
                print(f"{key:30} {getattr(self, key)}")


class PVConfigIR(PVConfig):
    DATASET_MODE = "ir"
    IMAGE_MIN_DIM = 512
    IMAGE_MAX_DIM = 640
    MEAN_PIXEL = np.array([129.4, 129.4, 129.4])


class PVConfigRGB(PVConfig):
    DATASET_MODE = "rgb"
    IMAGES_PER_GPU = 1
    IMAGE_MIN_DIM = 720
    IMAGE_MAX_DIM = 1280
    MEAN_PIXEL = np.array([102.99604791, 108.6435939, 125.23814966])
