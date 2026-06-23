import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

try:
    from facenet_pytorch import MTCNN
except ImportError as exc:
    raise ImportError("This script requires facenet-pytorch. Install it before preprocessing.") from exc


# =========================
# 预处理配置
# =========================
# 原始数据csv
CSV_PATH = "data/orin_data/metadata.csv"
# 原始数据图像文件夹
FACES_DIR = "data/orin_data/faces"
# mtcnn处理后图像保存文件夹
OUTPUT_FACES_DIR = "data/mtcnn_data/mtcnn_faces"
# mtcnn处理后csv保存路径
OUTPUT_CSV_PATH = "data/mtcnn_data/mtcnn_faces_metadata.csv"

# 最小人脸尺寸
MTCNN_MIN_FACE_SIZE = 20
# 人脸边界
MTCNN_MARGIN_RATIO = 0.15
# 人脸最小置信度
MTCNN_MIN_CONFIDENCE = 0.90

# 种子
SEED = 42
# 是否使用CPU进行处理（默认GPU）
ALLOW_CPU = False

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_image_path(value, faces_dir):
    normalized = Path(value.replace("\\", "/"))
    if normalized.is_absolute():
        return normalized
    if normalized.exists():
        return normalized
    return Path(faces_dir) / normalized.name


def load_metadata_samples(csv_path, faces_dir):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    if "bmi" not in df.columns:
        raise ValueError("metadata.csv must contain a 'bmi' column.")

    path_col = "face_image_path" if "face_image_path" in df.columns else None
    if path_col is None:
        for candidate in ("image_path", "filename", "file_name", "path"):
            if candidate in df.columns:
                path_col = candidate
                break
    if path_col is None:
        raise ValueError(
            "metadata.csv must contain a face image path column, "
            "such as 'face_image_path', 'image_path', or 'filename'."
        )

    samples = []
    for _, row in df.iterrows():
        bmi = row["bmi"]
        image_value = row[path_col]
        if pd.isna(bmi) or pd.isna(image_value):
            continue

        image_path = resolve_image_path(str(image_value), faces_dir)
        if image_path.exists():
            samples.append((image_path, float(bmi)))

    if not samples:
        raise ValueError("No valid image/BMI samples were found.")
    return samples


def crop_with_margin(image, box, margin_ratio):
    width, height = image.size
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1
    margin_x = box_width * margin_ratio
    margin_y = box_height * margin_ratio

    left = max(0, int(x1 - margin_x))
    top = max(0, int(y1 - margin_y))
    right = min(width, int(x2 + margin_x))
    bottom = min(height, int(y2 + margin_y))
    return image.crop((left, top, right, bottom))


def preprocess_faces():
    seed_everything(SEED)

    if not torch.cuda.is_available() and not ALLOW_CPU:
        raise RuntimeError("CUDA is not available. Set ALLOW_CPU = True only if you intentionally want CPU preprocessing.")
    device = torch.device("cuda")

    output_faces_dir = Path(OUTPUT_FACES_DIR)
    output_faces_dir.mkdir(parents=True, exist_ok=True)

    raw_samples = load_metadata_samples(CSV_PATH, FACES_DIR)
    mtcnn = MTCNN(
        keep_all=True,
        min_face_size=MTCNN_MIN_FACE_SIZE,
        post_process=False,
        device=device,
    )

    records = []
    skipped = 0

    progress = tqdm(raw_samples, desc="MTCNN preprocess")
    for index, (image_path, bmi) in enumerate(progress):
        try:
            image = Image.open(image_path).convert("RGB")
            boxes, probs = mtcnn.detect(image)
        except Exception:
            skipped += 1
            continue

        if boxes is None or probs is None or len(boxes) == 0:
            skipped += 1
            continue

        best_idx = int(np.nanargmax(probs))
        confidence = float(probs[best_idx])
        if confidence < MTCNN_MIN_CONFIDENCE:
            skipped += 1
            continue

        cropped = crop_with_margin(image, boxes[best_idx], MTCNN_MARGIN_RATIO)
        crop_path = output_faces_dir / f"{index:06d}_{image_path.stem}.jpg"
        cropped.save(crop_path, quality=95)

        records.append(
            {
                "source_path": str(image_path),
                "face_image_path": str(crop_path),
                "bmi": bmi,
                "confidence": confidence,
                "x1": float(boxes[best_idx][0]),
                "y1": float(boxes[best_idx][1]),
                "x2": float(boxes[best_idx][2]),
                "y2": float(boxes[best_idx][3]),
            }
        )
        progress.set_postfix(saved=len(records), skipped=skipped)

    if not records:
        raise ValueError("MTCNN did not detect any usable faces.")

    output_csv_path = Path(OUTPUT_CSV_PATH)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output_csv_path, index=False)

    print(f"Device: {device}")
    print(f"Raw samples: {len(raw_samples)}")
    print(f"Saved cropped faces: {len(records)}")
    print(f"Skipped samples: {skipped}")
    print(f"Output faces dir: {output_faces_dir}")
    print(f"Output metadata: {output_csv_path}")


if __name__ == "__main__":
    preprocess_faces()
