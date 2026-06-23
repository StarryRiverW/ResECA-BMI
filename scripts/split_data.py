from __future__ import annotations

import csv
import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar


# =========================
# 数据集划分配置
# =========================
# preprocess.py生成的CSV路径
PREPROCESSED_CSV_PATH = "data/mtcnn_data/mtcnn_faces_metadata.csv"
# 保存预处理后人脸裁剪图的目录
PREPROCESSED_FACES_DIR = "data/mtcnn_data/mtcnn_faces"
# 划分后的train/val/test CSV输出目录
SPLIT_OUTPUT_DIR = "data/mtcnn_data/splits"
# 保留用于验证的数据比例
VAL_RATIO = 0.2
# 保留用于最终测试的数据比例
TEST_RATIO = 0.1
# 用于数据划分的随机种子
SEED = 42

TRAIN_CSV_NAME = "train.csv"
VAL_CSV_NAME = "val.csv"
TEST_CSV_NAME = "test.csv"
SUMMARY_JSON_NAME = "split_summary.json"


SampleT = TypeVar("SampleT")
DatasetT = TypeVar("DatasetT")


def split_train_val_test_samples(
    preprocessed_samples: Sequence[SampleT],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[SampleT], list[SampleT], list[SampleT]]:
    """Split preprocessed samples into train, validation, and test samples."""
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("VAL_RATIO + TEST_RATIO must be less than 1.0.")

    val_size = max(1, int(len(preprocessed_samples) * val_ratio))
    test_size = max(1, int(len(preprocessed_samples) * test_ratio))
    train_size = len(preprocessed_samples) - val_size - test_size
    if train_size < 1:
        raise ValueError("The preprocessed dataset is too small for the configured train/val/test split.")

    indices = list(range(len(preprocessed_samples)))
    random.Random(seed).shuffle(indices)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]

    return (
        [preprocessed_samples[i] for i in train_indices],
        [preprocessed_samples[i] for i in val_indices],
        [preprocessed_samples[i] for i in test_indices],
    )


def build_split_datasets(
    preprocessed_samples: Sequence[SampleT],
    dataset_factory: Callable[..., DatasetT],
    train_transform,
    eval_transform,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[DatasetT, DatasetT, DatasetT]:
    """Build train/val/test datasets from the same split logic."""
    train_samples, val_samples, test_samples = split_train_val_test_samples(
        preprocessed_samples,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    return (
        dataset_factory(train_samples, transform=train_transform),
        dataset_factory(val_samples, transform=eval_transform),
        dataset_factory(test_samples, transform=eval_transform),
    )


def load_preprocessed_rows(csv_path: str | Path, faces_dir: str | Path) -> tuple[list[dict[str, str]], list[str]]:
    csv_path = Path(csv_path)
    faces_dir = Path(faces_dir)
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} does not exist. Run preprocess.py first.")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"{csv_path} is empty or missing a header row.")

        fieldnames = list(reader.fieldnames)
        if "bmi" not in fieldnames:
            raise ValueError("Preprocessed metadata must contain a 'bmi' column.")

        path_col = get_image_path_column(fieldnames)
        rows = []
        for row in reader:
            if not row.get("bmi") or not row.get(path_col):
                continue
            image_path = resolve_image_path(row[path_col], faces_dir)
            if image_path.exists():
                row[path_col] = str(image_path)
                rows.append(row)

    if not rows:
        raise ValueError("No valid preprocessed image/BMI samples were found.")
    return rows, fieldnames


def get_image_path_column(fieldnames: Sequence[str]) -> str:
    if "face_image_path" in fieldnames:
        return "face_image_path"
    for candidate in ("crop_path", "image_path", "filename", "file_name", "path"):
        if candidate in fieldnames:
            return candidate
    raise ValueError(
        "Preprocessed metadata must contain a face image path column, "
        "such as 'face_image_path' or 'crop_path'."
    )


def resolve_image_path(value: str, faces_dir: Path) -> Path:
    normalized = Path(value.replace("\\", "/"))
    if normalized.is_absolute():
        return normalized
    if normalized.exists():
        return normalized
    return faces_dir / normalized.name


def save_split_csv(rows: Sequence[dict[str, str]], fieldnames: Sequence[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_split_summary(
    output_dir: str | Path,
    total_count: int,
    train_count: int,
    val_count: int,
    test_count: int,
) -> None:
    output_dir = Path(output_dir)
    summary = {
        "preprocessed_csv_path": PREPROCESSED_CSV_PATH,
        "preprocessed_faces_dir": PREPROCESSED_FACES_DIR,
        "split_output_dir": SPLIT_OUTPUT_DIR,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "seed": SEED,
        "total_samples": total_count,
        "train_samples": train_count,
        "val_samples": val_count,
        "test_samples": test_count,
        "train_csv": str(output_dir / TRAIN_CSV_NAME),
        "val_csv": str(output_dir / VAL_CSV_NAME),
        "test_csv": str(output_dir / TEST_CSV_NAME),
    }
    with (output_dir / SUMMARY_JSON_NAME).open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def main() -> None:
    rows, fieldnames = load_preprocessed_rows(PREPROCESSED_CSV_PATH, PREPROCESSED_FACES_DIR)
    train_rows, val_rows, test_rows = split_train_val_test_samples(
        rows,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO,
        seed=SEED,
    )

    output_dir = Path(SPLIT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_split_csv(train_rows, fieldnames, output_dir / TRAIN_CSV_NAME)
    save_split_csv(val_rows, fieldnames, output_dir / VAL_CSV_NAME)
    save_split_csv(test_rows, fieldnames, output_dir / TEST_CSV_NAME)
    save_split_summary(
        output_dir,
        total_count=len(rows),
        train_count=len(train_rows),
        val_count=len(val_rows),
        test_count=len(test_rows),
    )

    print(
        f"Saved split CSVs to {output_dir}: "
        f"train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}"
    )


if __name__ == "__main__":
    main()
