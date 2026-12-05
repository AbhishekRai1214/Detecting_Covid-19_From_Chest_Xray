from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABELS = ("non_covid", "covid")
MODEL_NAMES = {
    "compact-cnn": "Compact CNN",
    "resnet50": "ResNet50",
    "vgg16": "VGG16",
    "xception": "Xception",
}
DEFAULT_MODEL = "compact-cnn"
DEFAULT_SIZES = {"compact-cnn": 128, "resnet50": 224, "vgg16": 224, "xception": 299}
