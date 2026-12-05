from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import random

from sklearn.model_selection import train_test_split

LABELS = ("non_covid", "covid")
CATEGORIES = {"Normal": 0, "Lung_Opacity": 0, "Viral Pneumonia": 0, "COVID": 1}
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}


@dataclass(frozen=True)
class Example:
    path: Path
    category: str
    label: int
    digest: str


def collect_examples(
    root: Path, seed: int, max_per_category: int | None = None
) -> tuple[list[Example], int]:
    rng = random.Random(seed)
    unique: dict[str, Example] = {}
    conflicts: set[str] = set()
    skipped = 0
    for category, label in CATEGORIES.items():
        directory = root / category / "images"
        files = sorted(path for path in directory.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise ValueError(f"No images found in {directory}.")

        if max_per_category is not None and len(files) > max_per_category:
            files = sorted(rng.sample(files, max_per_category))

        for path in files:
            # Hash the original files before splitting. Identical files cannot cross splits.
            digest = sha256(path.read_bytes()).hexdigest()
            previous = unique.get(digest)
            if digest in conflicts or previous is not None:
                skipped += 1
                if previous is not None and previous.label != label:
                    del unique[digest]
                    conflicts.add(digest)
                    skipped += 1
                continue
            unique[digest] = Example(path, category, label, digest)

    return list(unique.values()), skipped


def split_examples(examples: list[Example], seed: int) -> dict[str, list[Example]]:
    train, held_out = train_test_split(
        examples, test_size=0.30, random_state=seed,
        stratify=[item.category for item in examples],
    )
    validation, test = train_test_split(
        held_out, test_size=0.50, random_state=seed,
        stratify=[item.category for item in held_out],
    )
    splits = {"train": train, "validation": validation, "test": test}
    for name, records in splits.items():
        if set(item.category for item in records) != set(CATEGORIES):
            raise ValueError(f"The {name} split needs more examples from each category.")
    return splits


def class_weights(examples: list[Example]) -> dict[int, float]:
    counts = Counter(item.label for item in examples)
    return {label: len(examples) / (len(LABELS) * count) for label, count in counts.items()}
