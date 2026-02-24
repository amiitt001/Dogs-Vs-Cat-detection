"""Configuration constants for the project."""

IMG_SIZE = 224
BATCH_SIZE = 32
FEATURE_EXTRACTION_EPOCHS = 5
FINE_TUNE_EPOCHS = 3
FINE_TUNE_LAYERS = 30
FINE_TUNE_LR = 1e-5
MODEL_SAVE_PATH = "cat_dog_finetuned.h5"
YOLO_MODEL = "yolov8n.pt"
YOLO_CONF = 0.3
