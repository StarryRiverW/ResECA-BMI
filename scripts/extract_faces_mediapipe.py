"""
读取前面爬到的图片和 metadata，用 MediaPipe 直接裁出可用的人脸

输入：
  data/metadata_raw.csv
  data/raw_images/*.jpg

输出：
  data/faces/*.jpg
  data/metadata.csv
  data/rejected.csv
  data/summary.txt
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options
from tqdm import tqdm


@dataclass
class FaceRecord:
    # 通过初筛的人脸样本，保留标签、质量指标和裁剪位置
    post_id: str
    source_url: str
    stage: str
    gender: str
    age: str
    height_m: float
    weight_kg: float
    bmi: float
    raw_image_path: str
    face_image_path: str
    face_score: float
    face_area_ratio: float
    eye_distance: float
    landmark_inside_ratio: float
    blur_var: float
    brightness: float
    region: str


@dataclass
class RejectRecord:
    # 没通过的样本也单独记录，便于统计是哪一步筛掉的
    post_id: str
    source_url: str
    stage: str
    raw_image_path: str
    reason: str
    notes: str


def write_csv(path: Path, records, cls) -> None:
    # dataclass字段就是csv列顺序，避免手写表头时漏列
    fields = list(cls.__dataclass_fields__.keys())
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def blur_variance(image) -> float:
    # 拉普拉斯方差越小，图片越可能是糊的
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness_mean(image) -> float:
    # 平均灰度用来粗略排除过暗或过曝图片
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def make_mp_image(rgb):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def detect_faces(face_detector, rgb):
    result = face_detector.detect(make_mp_image(rgb))
    return result.detections or []


def bbox_to_pixels(detection, width: int, height: int) -> tuple[int, int, int, int]:
    # MediaPipe返回的是检测框，这里裁到图片边界内，避免索引越界
    box = detection.bounding_box
    x1 = max(0, int(box.origin_x))
    y1 = max(0, int(box.origin_y))
    x2 = min(width, int(box.origin_x + box.width))
    y2 = min(height, int(box.origin_y + box.height))
    return x1, y1, x2, y2


def expanded_box(box: tuple[int, int, int, int], width: int, height: int, margin: float) -> tuple[int, int, int, int]:
    # 在检测框外加一点边，后面resize时脸不会太贴边
    x1, y1, x2, y2 = box
    box_w = x2 - x1
    box_h = y2 - y1
    pad_x = int(box_w * margin)
    pad_y = int(box_h * margin)
    return max(0, x1 - pad_x), max(0, y1 - pad_y), min(width, x2 + pad_x), min(height, y2 + pad_y)


def landmark_metrics(face_landmarker, rgb) -> tuple[bool, float, float]:
    result = face_landmarker.detect(make_mp_image(rgb))
    faces = result.face_landmarks or []
    if len(faces) != 1:
        # 初筛阶段只保留单人脸，避免一张图里多个候选混在一起
        return False, 0.0, 0.0

    landmarks = faces[0]
    # 关键点落在图内的比例太低，通常说明脸被裁掉或检测不稳
    inside = sum(1 for point in landmarks if 0.0 <= point.x <= 1.0 and 0.0 <= point.y <= 1.0)
    inside_ratio = inside / len(landmarks)

    # 两眼距离既能反映脸的大小，也能辅助判断裁剪是否太远
    left_eye = np.array([(landmarks[33].x + landmarks[133].x) / 2, (landmarks[33].y + landmarks[133].y) / 2])
    right_eye = np.array([(landmarks[362].x + landmarks[263].x) / 2, (landmarks[362].y + landmarks[263].y) / 2])
    eye_distance = float(np.linalg.norm(left_eye - right_eye))

    top = np.array([landmarks[10].x, landmarks[10].y])
    chin = np.array([landmarks[152].x, landmarks[152].y])
    nose = np.array([landmarks[1].x, landmarks[1].y])
    mouth = np.array([(landmarks[13].x + landmarks[14].x) / 2, (landmarks[13].y + landmarks[14].y) / 2])
    eye_mid = (left_eye + right_eye) / 2

    xs = np.array([point.x for point in landmarks])
    ys = np.array([point.y for point in landmarks])
    aspect = float((xs.max() - xs.min()) / max(ys.max() - ys.min(), 1e-6))
    face_height = float(np.linalg.norm(top - chin))

    # 这些阈值不是精确姿态估计，只是把明显缺脸、歪脸、侧脸先排掉
    ok = (
        inside_ratio >= 0.96
        and 0.12 <= eye_distance <= 0.65
        and 0.25 <= face_height <= 1.20
        and float(mouth[1] - eye_mid[1]) >= 0.10
        and float(nose[1] - eye_mid[1]) >= 0.04
        and abs(float(left_eye[1] - right_eye[1])) <= 0.20
        and 0.45 <= aspect <= 1.20
    )
    return ok, eye_distance, inside_ratio


def candidate_regions(image, row: pd.Series):
    height, width = image.shape[:2]
    before_weight = str(row.get("weight_before_kg", "")).strip()
    after_weight = str(row.get("weight_after_kg", "")).strip()
    before_bmi = str(row.get("bmi_before", "")).strip()
    after_bmi = str(row.get("bmi_after", "")).strip()
    has_before = before_weight and before_bmi
    has_after = after_weight and after_bmi
    has_pair = has_before and has_after

    # before/after都有时，多数图片是左右或上下对比图，先拆成候选区域再检测
    if has_pair and width >= height:
        mid = width // 2
        yield "before", "left_half", image[:, :mid], before_weight, before_bmi
        yield "after", "right_half", image[:, mid:], after_weight, after_bmi
    elif has_pair and height >= int(width * 1.2):
        # 竖版对比图一般是上before、下after
        mid = height // 2
        yield "before", "top_half", image[:mid, :], before_weight, before_bmi
        yield "after", "bottom_half", image[mid:, :], after_weight, after_bmi
    elif has_before:
        # 只有before标签时，整张图按before样本处理
        yield "before", "full_image", image, before_weight, before_bmi
    elif has_after:
        # 只有after标签时，整张图按after样本处理
        yield "after", "full_image", image, after_weight, after_bmi


def reject(row: pd.Series, stage: str, reason: str, notes: str = "") -> RejectRecord:
    # 统一构造拒绝记录，后面统计rejected.csv时格式更干净
    return RejectRecord(
        post_id=str(row.get("post_id", "")),
        source_url=str(row.get("source_url", "")),
        stage=stage,
        raw_image_path=str(row.get("local_image_path", "")),
        reason=reason,
        notes=notes,
    )


def process_region(
    *,
    face_detector,
    face_landmarker,
    row: pd.Series,
    stage: str,
    region_name: str,
    region_image,
    weight_kg: str,
    bmi_value: str,
    output_face_path: Path,
    min_bmi: float,
    max_bmi: float,
    min_score: float,
    min_face_area: float,
    max_face_area: float,
    min_blur: float,
    min_brightness: float,
    max_brightness: float,
    output_size: int,
) -> tuple[FaceRecord | None, RejectRecord | None]:
    bmi_float = float(bmi_value)
    # BMI范围先拦一下，防止标题解析错出来的极端值进入数据集
    if not (min_bmi <= bmi_float <= max_bmi):
        return None, reject(row, stage, "bmi_out_of_range", f"bmi={bmi_float:.3f}")

    height, width = region_image.shape[:2]
    rgb = cv2.cvtColor(region_image, cv2.COLOR_BGR2RGB)
    # 先找脸框，再根据置信度和面积挑出最像主脸的框
    detections = detect_faces(face_detector, rgb)
    if not detections:
        return None, reject(row, stage, "face_not_found", region_name)

    scored = []
    for detection in detections:
        score = float(detection.categories[0].score)
        x1, y1, x2, y2 = bbox_to_pixels(detection, width, height)
        area = max(0, x2 - x1) * max(0, y2 - y1) / max(width * height, 1)
        # 只有置信度和面积都合理的框才进入候选列表
        if score >= min_score and min_face_area <= area <= max_face_area:
            scored.append((score, area, (x1, y1, x2, y2)))

    if not scored:
        # 没有合格框时，也把最好分数写进notes，方便调阈值
        best = max(detections, key=lambda det: float(det.categories[0].score))
        return None, reject(row, stage, "low_quality_face_box", f"{region_name}; best_score={float(best.categories[0].score):.3f}")

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    # 第二张脸面积接近主脸时宁可丢掉，避免混进多人合照
    if len(scored) >= 2 and scored[1][1] >= scored[0][1] * 0.65:
        return None, reject(row, stage, "multiple_faces", region_name)

    score, area, box = scored[0]
    x1, y1, x2, y2 = expanded_box(box, width, height, 0.25)
    crop = region_image[y1:y2, x1:x2]
    if crop.size == 0:
        return None, reject(row, stage, "empty_crop", region_name)

    # 所有输出统一到224 x 224, 后续模型训练不用再处理尺寸差异
    crop = cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_AREA)
    blur = blur_variance(crop)
    brightness = brightness_mean(crop)
    # 清晰度和亮度先过一遍，明显不可用的图不再跑关键点
    if blur < min_blur:
        return None, reject(row, stage, "too_blurry", f"blur={blur:.3f}")
    if brightness < min_brightness:
        return None, reject(row, stage, "too_dark", f"brightness={brightness:.3f}")
    if brightness > max_brightness:
        return None, reject(row, stage, "too_bright", f"brightness={brightness:.3f}")

    # 裁完以后再检查关键点，主要排除脸被截断、角度太偏的样本
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    landmark_ok, eye_distance, inside_ratio = landmark_metrics(face_landmarker, crop_rgb)
    if not landmark_ok:
        return None, reject(row, stage, "landmark_check_failed", region_name)

    cv2.imwrite(str(output_face_path), crop)
    # 返回FaceRecord时把检测质量一起写进去，后面严格清洗还会用到
    return (
        FaceRecord(
            post_id=str(row.get("post_id", "")),
            source_url=str(row.get("source_url", "")),
            stage=stage,
            gender=str(row.get("gender", "")),
            age=str(row.get("age", "")),
            height_m=float(row.get("height_m")),
            weight_kg=float(weight_kg),
            bmi=bmi_float,
            raw_image_path=str(row.get("local_image_path", "")),
            face_image_path=str(output_face_path),
            face_score=score,
            face_area_ratio=area,
            eye_distance=eye_distance,
            landmark_inside_ratio=inside_ratio,
            blur_var=blur,
            brightness=brightness,
            region=region_name,
        ),
        None,
    )


def write_summary(path: Path, input_rows: int, accepted: list[FaceRecord], rejected: list[RejectRecord]) -> None:
    reason_counts = Counter(item.reason for item in rejected)
    lines = [
        f"input_records={input_rows}",
        f"accepted_faces={len(accepted)}",
        f"rejected_regions={len(rejected)}",
        "rejected_reasons:",
    ]
    lines.extend(f"  {reason}: {count}" for reason, count in reason_counts.most_common())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and validate faces from crawled progress pictures with MediaPipe.")
    parser.add_argument("--metadata", default="data/metadata_raw.csv")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--face-detector-model", default="models/blaze_face_short_range.tflite")
    parser.add_argument("--face-landmarker-model", default="models/face_landmarker.task")
    parser.add_argument("--min-bmi", type=float, default=16.0)
    parser.add_argument("--max-bmi", type=float, default=60.0)
    parser.add_argument("--min-score", type=float, default=0.72)
    parser.add_argument("--min-face-area", type=float, default=0.01)
    parser.add_argument("--max-face-area", type=float, default=0.90)
    parser.add_argument("--min-blur", type=float, default=20.0)
    parser.add_argument("--min-brightness", type=float, default=25.0)
    parser.add_argument("--max-brightness", type=float, default=235.0)
    parser.add_argument("--output-size", type=int, default=224)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    faces_dir = output_dir / "faces"
    faces_dir.mkdir(parents=True, exist_ok=True)
    # metadata全部按字符串读，避免空值被pandas转成nan字符串外的类型
    metadata = pd.read_csv(args.metadata, dtype=str).fillna("")
    accepted: list[FaceRecord] = []
    rejected: list[RejectRecord] = []

    # detector负责找框，landmarker负责确认关键点位置，两步分开更容易排查拒绝原因
    detector_options = vision.FaceDetectorOptions(
        base_options=base_options.BaseOptions(model_asset_path=args.face_detector_model),
        min_detection_confidence=args.min_score,
    )
    landmarker_options = vision.FaceLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=args.face_landmarker_model),
        num_faces=1,
        min_face_detection_confidence=args.min_score,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    with vision.FaceDetector.create_from_options(detector_options) as face_detector:
        with vision.FaceLandmarker.create_from_options(landmarker_options) as face_landmarker:
            for _, row in tqdm(metadata.iterrows(), total=len(metadata), desc="extract faces"):
                if str(row.get("parse_status", "")) != "ok":
                    # 原始字段不完整的样本也写进rejected，后面统计时能看到损失在哪里
                    rejected.append(reject(row, "", "metadata_incomplete", str(row.get("notes", ""))))
                    continue

                image_path = Path(str(row.get("local_image_path", "")))
                image = cv2.imread(str(image_path))
                if image is None:
                    # 图片读不出来就只记拒绝原因，不让单个坏文件影响整批处理
                    rejected.append(reject(row, "", "image_decode_failed", str(image_path)))
                    continue

                has_candidate = False
                # 一张进度图可能拆出before和after两个样本，这里逐块处理
                for stage, region_name, region, weight, bmi_value in candidate_regions(image, row):
                    has_candidate = True
                    face_path = faces_dir / f"{row.get('post_id')}_{stage}.jpg"
                    face, rejected_item = process_region(
                        face_detector=face_detector,
                        face_landmarker=face_landmarker,
                        row=row,
                        stage=stage,
                        region_name=region_name,
                        region_image=region,
                        weight_kg=weight,
                        bmi_value=bmi_value,
                        output_face_path=face_path,
                        min_bmi=args.min_bmi,
                        max_bmi=args.max_bmi,
                        min_score=args.min_score,
                        min_face_area=args.min_face_area,
                        max_face_area=args.max_face_area,
                        min_blur=args.min_blur,
                        min_brightness=args.min_brightness,
                        max_brightness=args.max_brightness,
                        output_size=args.output_size,
                    )
                    if face:
                        # 一个原始帖子最多可能贡献before/after两条样本
                        accepted.append(face)
                    if rejected_item:
                        rejected.append(rejected_item)
                if not has_candidate:
                    # 没有可用体重和BMI时，不进入人脸检测
                    rejected.append(reject(row, "", "label_missing", "no stage has usable weight and BMI"))

    # accepted和rejected分开写，方便后续清洗时只读可用样本，同时保留丢弃原因
    write_csv(output_dir / "metadata.csv", accepted, FaceRecord)
    write_csv(output_dir / "rejected.csv", rejected, RejectRecord)
    write_summary(output_dir / "summary.txt", len(metadata), accepted, rejected)
    print(f"accepted_faces={len(accepted)} rejected_regions={len(rejected)} output_dir={output_dir}")


if __name__ == "__main__":
    main()
