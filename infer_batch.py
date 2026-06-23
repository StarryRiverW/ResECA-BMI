from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path
from tempfile import gettempdir

import torch
from PIL import Image


os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "matplotlib"))

import train as training


# =========================
# 批量推理配置
# =========================
# split_data.py生成的测试集CSV路径
TEST_CSV_PATH = "data/mtcnn_data/splits/test.csv"
# 保存预处理后人脸裁剪图的目录；CSV中的相对路径找不到时会回退到该目录按文件名查找
PREPROCESSED_FACES_DIR = "data/mtcnn_data/mtcnn_faces"
# 训练得到的checkpoint路径，通常使用runs目录下的best.pt或last.pt
CHECKPOINT_PATH = "runs/ECA核大小修改为15,效果最好的一次,4.43/best.pt"
# 批量推理结果输出目录
OUTPUT_DIR = "results"
# 推理设备；可选 "cuda" 或 "cpu"
DEVICE = "cpu"
# 批量推理batch大小
BATCH_SIZE = 32

PREDICTIONS_CSV_NAME = "predictions.csv"
METRICS_JSON_NAME = "metrics.json"


def load_checkpoint(checkpoint_path: str | Path, device: torch.device) -> dict:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location=device, weights_only=False)


def apply_checkpoint_config(config: dict) -> None:
    training.MODEL_NAME = config.get("model_name", training.MODEL_NAME)
    training.IMG_SIZE = int(config.get("img_size", training.IMG_SIZE))
    training.REGRESSION_HEAD_HIDDEN_DIMS = tuple(
        config.get("regression_head_hidden_dims", training.REGRESSION_HEAD_HIDDEN_DIMS)
    )
    training.REGRESSION_HEAD_DROPOUT = float(
        config.get("regression_head_dropout", training.REGRESSION_HEAD_DROPOUT)
    )

    training.USE_CBAM = bool(config.get("use_cbam", training.USE_CBAM))
    training.USE_ECA = bool(config.get("use_eca", training.USE_ECA))
    training.CBAM_REDUCTION = int(config.get("cbam_reduction", training.CBAM_REDUCTION))
    training.ECA_INSERT_POSITION = config.get("eca_insert_position", training.ECA_INSERT_POSITION)
    training.VALID_ECA_INSERT_POSITIONS = {
        training.ECA_INSERT_BEFORE_RESIDUAL_ADD,
        training.ECA_INSERT_AFTER_RESIDUAL_ADD,
        training.ECA_INSERT_POSITION,
    }
    training.USE_MULTI_SCALE_ECA = bool(config.get("use_multi_scale_eca", training.USE_MULTI_SCALE_ECA))
    training.ECA_ADAPTIVE_KERNEL_SIZE = bool(
        config.get("eca_adaptive_kernel_size", training.ECA_ADAPTIVE_KERNEL_SIZE)
    )
    training.ECA_GAMMA = int(config.get("eca_gamma", training.ECA_GAMMA))
    training.ECA_B = int(config.get("eca_b", training.ECA_B))
    training.ECA_KERNEL_SIZE = int(config.get("eca_kernel_size", training.ECA_KERNEL_SIZE))
    training.ECA_KERNEL_SIZES = tuple(config.get("eca_kernel_sizes", training.ECA_KERNEL_SIZES))
    training.ECA_USE_MAXPOOL_BRANCH = bool(
        config.get("eca_use_maxpool_branch", training.ECA_USE_MAXPOOL_BRANCH)
    )

    if not hasattr(training, "VIT_MODEL_NAMES"):
        training.VIT_MODEL_NAMES = set()


def build_model_from_checkpoint(checkpoint: dict, device: torch.device) -> tuple[torch.nn.Module, dict]:
    config = checkpoint.get("config", {})
    apply_checkpoint_config(config)

    model = training.build_model(training.MODEL_NAME, pretrained=False)
    state_dict = checkpoint.get("model", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, config


def load_test_rows(csv_path: str | Path, faces_dir: str | Path) -> tuple[list[dict], list[str], str]:
    csv_path = Path(csv_path)
    faces_dir = Path(faces_dir)
    if not csv_path.exists():
        raise FileNotFoundError(f"Test CSV does not exist: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"{csv_path} is empty or missing a header row.")

        fieldnames = list(reader.fieldnames)
        if "bmi" not in fieldnames:
            raise ValueError("Test CSV must contain a 'bmi' column.")
        path_col = get_image_path_column(fieldnames)

        rows = []
        for row in reader:
            if not row.get("bmi") or not row.get(path_col):
                continue
            image_path = resolve_image_path(row[path_col], faces_dir)
            if not image_path.exists():
                continue
            row["_resolved_image_path"] = str(image_path)
            rows.append(row)

    if not rows:
        raise ValueError("No valid rows with existing image files were found in the test CSV.")
    return rows, fieldnames, path_col


def get_image_path_column(fieldnames: list[str]) -> str:
    if "face_image_path" in fieldnames:
        return "face_image_path"
    for candidate in ("crop_path", "image_path", "filename", "file_name", "path"):
        if candidate in fieldnames:
            return candidate
    raise ValueError("Test CSV must contain an image path column, such as 'face_image_path' or 'crop_path'.")


def resolve_image_path(value: str, faces_dir: Path) -> Path:
    normalized = Path(value.replace("\\", "/"))
    if normalized.is_absolute():
        return normalized
    if normalized.exists():
        return normalized
    return faces_dir / normalized.name


def load_image_tensor(image_path: str | Path, transform) -> torch.Tensor:
    with Image.open(image_path) as image:
        return transform(image.convert("RGB"))


@torch.no_grad()
def predict_rows(
    model: torch.nn.Module,
    rows: list[dict],
    transform,
    device: torch.device,
    batch_size: int,
) -> tuple[list[dict], float]:
    predictions = []
    total_inference_time = 0.0

    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start + batch_size]
        images = [
            load_image_tensor(row["_resolved_image_path"], transform)
            for row in batch_rows
        ]
        batch_tensor = torch.stack(images, dim=0).to(device)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()
        batch_predictions = model(batch_tensor).squeeze(1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        total_inference_time += time.perf_counter() - start_time

        for row, prediction in zip(batch_rows, batch_predictions.detach().cpu().tolist(), strict=True):
            target = float(row["bmi"])
            error = float(prediction) - target
            predictions.append(
                {
                    "image_path": row["_resolved_image_path"],
                    "target_bmi": target,
                    "predicted_bmi": float(prediction),
                    "error": error,
                    "absolute_error": abs(error),
                    "squared_error": error * error,
                }
            )

    return predictions, total_inference_time


def compute_metrics(predictions: list[dict], inference_time: float) -> dict:
    count = len(predictions)
    if count == 0:
        raise ValueError("Cannot compute metrics without predictions.")

    errors = [row["error"] for row in predictions]
    abs_errors = [row["absolute_error"] for row in predictions]
    squared_errors = [row["squared_error"] for row in predictions]
    targets = [row["target_bmi"] for row in predictions]
    predictions_values = [row["predicted_bmi"] for row in predictions]

    mae = sum(abs_errors) / count
    mse = sum(squared_errors) / count
    rmse = math.sqrt(mse)
    bias = sum(errors) / count
    max_abs_error = max(abs_errors)
    mean_target = sum(targets) / count
    target_variance_sum = sum((target - mean_target) ** 2 for target in targets)
    residual_sum = sum(squared_errors)
    r2 = None if target_variance_sum == 0 else 1 - residual_sum / target_variance_sum
    nonzero_targets = [row for row in predictions if row["target_bmi"] != 0]
    mape = None
    if nonzero_targets:
        mape = (
            sum(row["absolute_error"] / abs(row["target_bmi"]) for row in nonzero_targets)
            / len(nonzero_targets)
            * 100
        )

    return {
        "sample_count": count,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "mape_percent": mape,
        "bias": bias,
        "max_absolute_error": max_abs_error,
        "target_bmi_mean": mean_target,
        "predicted_bmi_mean": sum(predictions_values) / count,
        "r2": r2,
        "total_inference_time_seconds": inference_time,
        "average_inference_time_ms": inference_time / count * 1000,
    }


def save_predictions(predictions: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_path",
        "target_bmi",
        "predicted_bmi",
        "error",
        "absolute_error",
        "squared_error",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(predictions)


def save_metrics(metrics: dict, config: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "test_csv_path": TEST_CSV_PATH,
        "checkpoint_path": CHECKPOINT_PATH,
        "device": DEVICE,
        "batch_size": BATCH_SIZE,
        "model_name": config.get("model_name", training.MODEL_NAME),
        "metrics": metrics,
    }
    with (output_dir / METRICS_JSON_NAME).open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main() -> None:
    device = torch.device(DEVICE)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("DEVICE must be either 'cpu' or 'cuda'.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available.")
    if BATCH_SIZE < 1:
        raise ValueError("BATCH_SIZE must be at least 1.")

    checkpoint = load_checkpoint(CHECKPOINT_PATH, device)
    model, config = build_model_from_checkpoint(checkpoint, device)
    rows, _fieldnames, _path_col = load_test_rows(TEST_CSV_PATH, PREPROCESSED_FACES_DIR)
    transform = training.FaceTransform(train=False)

    predictions, inference_time = predict_rows(
        model=model,
        rows=rows,
        transform=transform,
        device=device,
        batch_size=BATCH_SIZE,
    )
    metrics = compute_metrics(predictions, inference_time)

    output_dir = Path(OUTPUT_DIR)
    save_predictions(predictions, output_dir / PREDICTIONS_CSV_NAME)
    save_metrics(metrics, config, output_dir)

    print(f"checkpoint: {CHECKPOINT_PATH}")
    print(f"test_csv: {TEST_CSV_PATH}")
    print(f"output_dir: {output_dir}")
    print(
        f"samples={metrics['sample_count']} "
        f"mae={metrics['mae']:.4f} "
        f"rmse={metrics['rmse']:.4f} "
        f"r2={metrics['r2'] if metrics['r2'] is not None else 'N/A'}"
    )


if __name__ == "__main__":
    main()
