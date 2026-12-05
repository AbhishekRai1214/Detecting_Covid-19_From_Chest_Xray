"""Train and evaluate a CNN on the COVID-19 Radiography Database."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
import tensorflow as tf
from tensorflow import keras

from .data import Example, class_weights, collect_examples, split_examples
from .images import InvalidImage, decode_image, image_array
from .models import build_model
from .spec import DEFAULT_MODEL, DEFAULT_SIZES, LABELS, MODEL_NAMES, PROJECT_ROOT


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--architecture", choices=MODEL_NAMES, default=DEFAULT_MODEL)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--size", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-per-category", type=int)
    parser.add_argument("--from-scratch", action="store_true", help="Skip ImageNet weights.")
    args = parser.parse_args()
    args.size = args.size if args.size is not None else DEFAULT_SIZES[args.architecture]
    if args.epochs < 1 or args.batch_size < 1 or not 96 <= args.size <= 512:
        parser.error("Use positive epochs and batch size, and an image size from 96 to 512.")
    if args.max_per_category is not None and args.max_per_category < 20:
        parser.error("--max-per-category must be at least 20 when supplied.")
    return args


def batches(records: list[Example], args: argparse.Namespace, shuffle: bool = False) -> tf.data.Dataset:
    paths_and_labels = ([str(item.path) for item in records], [item.label for item in records])
    dataset = tf.data.Dataset.from_tensor_slices(paths_and_labels)
    if shuffle:
        dataset = dataset.shuffle(len(records), seed=args.seed)

    def read_pixels(path_tensor: tf.Tensor) -> np.ndarray:
        path = Path(os.fsdecode(path_tensor.numpy()))
        try:
            return image_array(decode_image(path.read_bytes()), args.size)
        except InvalidImage as exc:
            raise ValueError(f"Invalid dataset image {path}: {exc}") from exc

    def read_example(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        pixels = tf.py_function(read_pixels, [path], Tout=tf.uint8)
        pixels.set_shape((args.size, args.size, 3))
        return pixels, label

    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return (
        dataset.with_options(options)
        .map(read_example, num_parallel_calls=2)
        .batch(args.batch_size)
        .prefetch(1)
    )


def evaluate(y_true: np.ndarray, scores: np.ndarray) -> dict:
    predicted = np.argmax(scores, axis=1)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    tn, fp, _, _ = matrix.ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predicted, average="binary", zero_division=0
    )
    return {
        "samples": len(y_true),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "covid_precision": float(precision),
        "covid_recall": float(recall),
        "covid_f1": float(f1),
        "specificity": float(tn / (tn + fp)),
        "roc_auc": float(roc_auc_score(y_true, scores[:, 1])),
        "average_precision": float(average_precision_score(y_true, scores[:, 1])),
        "confusion_matrix": matrix.tolist(),
    }


def train(args: argparse.Namespace) -> None:
    target = (args.run_dir or PROJECT_ROOT / "artifacts" / args.architecture).resolve()
    if target.exists():
        raise ValueError(f"{target} already exists. Choose a new --run-dir for this run.")

    keras.utils.set_random_seed(args.seed)
    records, skipped = collect_examples(args.data_dir, args.seed, args.max_per_category)
    splits = split_examples(records, args.seed)
    counts = {
        name: dict(Counter(item.category for item in items)) for name, items in splits.items()
    }
    print(json.dumps({"splits": counts, "duplicate_files_excluded": skipped}, indent=2), flush=True)

    weights = None if args.from_scratch or args.architecture == DEFAULT_MODEL else "imagenet"
    model = build_model(args.architecture, args.size, weights)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".training-", dir=target.parent) as temporary:
        run = Path(temporary) / "run"
        run.mkdir()
        best_model = run / "model.keras"
        history = model.fit(
            batches(splits["train"], args, shuffle=True),
            validation_data=batches(splits["validation"], args),
            class_weight=class_weights(splits["train"]),
            epochs=args.epochs,
            callbacks=[
                keras.callbacks.ModelCheckpoint(best_model, monitor="val_loss", save_best_only=True),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5),
                keras.callbacks.EarlyStopping(monitor="val_loss", patience=4),
            ],
            verbose=2,
        )

        best = keras.models.load_model(best_model, compile=False)
        test_scores = best.predict(batches(splits["test"], args), verbose=0)
        test_labels = np.array([item.label for item in splits["test"]])
        metrics = evaluate(test_labels, test_scores)
        report = {
            "schema_version": 1,
            "architecture": args.architecture,
            "input_size": args.size,
            "labels": list(LABELS),
            "initial_weights": weights,
            "seed": args.seed,
            "max_per_category": args.max_per_category,
            "splits": counts,
            "duplicate_files_excluded": skipped,
            "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
            "history": history.history,
            "test_metrics": metrics,
        }
        (run / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        with (run / "split.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["split", "file", "category", "label", "sha256"])
            for name, items in splits.items():
                for item in items:
                    writer.writerow([
                        name, item.path.relative_to(args.data_dir).as_posix(), item.category,
                        LABELS[item.label], item.digest,
                    ])

        run.rename(target)
    print(json.dumps({"saved": str(target), "test_metrics": metrics}, indent=2))


if __name__ == "__main__":
    try:
        train(get_args())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
