from tensorflow import keras

from .spec import DEFAULT_MODEL, LABELS

BACKBONES = {
    "resnet50": (keras.applications.ResNet50, keras.applications.resnet50.preprocess_input),
    "vgg16": (keras.applications.VGG16, keras.applications.vgg16.preprocess_input),
    "xception": (keras.applications.Xception, keras.applications.xception.preprocess_input),
}


def build_model(architecture: str, size: int, weights: str | None = "imagenet") -> keras.Model:
    layers = keras.layers
    inputs = keras.Input((size, size, 3), dtype="uint8", name="rgb_pixels")
    x = layers.RandomRotation(0.025, fill_mode="constant")(inputs)
    x = layers.RandomTranslation(0.04, 0.04, fill_mode="constant")(x)

    if architecture == DEFAULT_MODEL:
        x = layers.Rescaling(1.0 / 255)(x)
        for filters in (16, 24, 40, 64):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
            x = layers.MaxPooling2D()(x)
    else:
        application, preprocess_input = BACKBONES[architecture]
        backbone = application(include_top=False, weights=weights, input_shape=(size, size, 3))
        backbone.trainable = weights is None
        x = backbone(preprocess_input(x))

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(len(LABELS), activation="softmax", name="class_scores")(x)
    return keras.Model(inputs, outputs, name=architecture.replace("-", "_"))
