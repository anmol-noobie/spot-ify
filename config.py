from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DATASET_DIR = DATASET_DIR / "raw"
PROCESSED_DATASET_DIR = DATASET_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
MANUAL_TEST_DIR = PROJECT_ROOT / "unused" / "manual_test_images"

CROP_SIZE = 64
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 1e-3

MODEL_PATH = MODELS_DIR / "parking_cnn.pth"
SPACE_DETECTOR_PATH = MODELS_DIR / "space_detector.pth"
