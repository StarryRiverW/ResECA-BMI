"""BMI inference core shared by the desktop UI and future deployment tools."""

from __future__ import annotations

import io
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from facenet_pytorch import MTCNN
from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms
from torchvision.models.resnet import Bottleneck, ResNet


IMG_SIZE = 224
MARGIN_RATIO = 0.15
MIN_FACE_CONFIDENCE = 0.90
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
PADDING_COLOR = tuple(round(value * 255) for value in IMAGENET_MEAN)


class ECALayer(nn.Module):
    """Efficient Channel Attention used by the supplied checkpoint."""

    def __init__(self, kernel_size: int = 15) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2, bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        weights = self.sigmoid(self.conv(weights))
        weights = weights.transpose(-1, -2).unsqueeze(-1)
        return x * weights.expand_as(x)


class ECABottleneck(Bottleneck):
    """Torchvision Bottleneck with ECA before the residual addition."""

    def __init__(self, *args: Any, eca_kernel_size: int = 15, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.eca = ECALayer(eca_kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = self.eca(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return self.relu(out)


def build_model() -> nn.Module:
    """Build the ResNet101 + ECA architecture recorded in best.pt."""
    model = ResNet(ECABottleneck, [3, 4, 23, 3])
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def crop_bounds_with_margin(
    image_size: tuple[int, int], box: np.ndarray, margin_ratio: float = MARGIN_RATIO
) -> tuple[int, int, int, int]:
    width, height = image_size
    x1, y1, x2, y2 = (float(value) for value in box)
    box_width, box_height = x2 - x1, y2 - y1
    return (
        max(0, int(x1 - box_width * margin_ratio)),
        max(0, int(y1 - box_height * margin_ratio)),
        min(width, int(x2 + box_width * margin_ratio)),
        min(height, int(y2 + box_height * margin_ratio)),
    )


def square_crop_with_margin(
    image: Image.Image,
    box: np.ndarray,
    margin_ratio: float = MARGIN_RATIO,
    padding_color: tuple[int, int, int] = PADDING_COLOR,
) -> tuple[Image.Image, tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Create a square face crop, using real image context before padding."""
    image_width, image_height = image.size
    x1, y1, x2, y2 = (float(value) for value in box)
    box_width, box_height = x2 - x1, y2 - y1
    if box_width <= 0 or box_height <= 0:
        raise ValueError("检测到的人脸框无效，请更换一张清晰照片。")

    side = max(1, math.ceil(max(box_width, box_height) * (1 + 2 * margin_ratio)))
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2

    def source_axis(center: float, length: int) -> tuple[int, int]:
        if side >= length:
            return 0, length
        start = round(center - side / 2)
        start = min(max(0, start), length - side)
        return start, start + side

    source_left, source_right = source_axis(center_x, image_width)
    source_top, source_bottom = source_axis(center_y, image_height)
    source_crop = image.crop((source_left, source_top, source_right, source_bottom))

    pad_width = side - source_crop.width
    pad_height = side - source_crop.height
    pad_left, pad_top = pad_width // 2, pad_height // 2
    pad_right, pad_bottom = pad_width - pad_left, pad_height - pad_top
    if pad_width or pad_height:
        square = Image.new("RGB", (side, side), padding_color)
        square.paste(source_crop, (pad_left, pad_top))
    else:
        square = source_crop

    return (
        square,
        (source_left, source_top, source_right, source_bottom),
        (pad_left, pad_top, pad_right, pad_bottom),
    )


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def letterbox_image(
    image: Image.Image,
    target_size: int = IMG_SIZE,
    padding_color: tuple[int, int, int] = PADDING_COLOR,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Resize without distortion and center-pad to a square target."""
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("裁剪后的人脸图片尺寸无效。")

    scale = min(target_size / width, target_size / height)
    resized_width = min(target_size, max(1, round(width * scale)))
    resized_height = min(target_size, max(1, round(height * scale)))
    resized = image.resize(
        (resized_width, resized_height),
        resample=Image.Resampling.LANCZOS,
    )

    left = (target_size - resized_width) // 2
    top = (target_size - resized_height) // 2
    right = target_size - resized_width - left
    bottom = target_size - resized_height - top
    canvas = Image.new("RGB", (target_size, target_size), padding_color)
    canvas.paste(resized, (left, top))
    return canvas, (left, top, right, bottom)


def bmi_category(value: float) -> tuple[str, str]:
    """Return the standard adult BMI category and a UI accent color."""
    if value < 18.5:
        return "偏瘦", "#56b4e9"
    if value < 24.0:
        return "正常", "#45b97c"
    if value < 28.0:
        return "超重", "#f0a33a"
    return "肥胖", "#e76f51"


class BMIInferenceEngine:
    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"找不到模型文件：{self.model_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model()
        self._load_checkpoint()
        self.model.to(self.device)
        self.model.eval()

        self.mtcnn = MTCNN(
            keep_all=True,
            min_face_size=20,
            post_process=False,
            device=self.device,
        )
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def _load_checkpoint(self) -> None:
        try:
            # The source checkpoint also contains optimizer state. Keep that data off
            # the GPU, then move only the populated inference model to the device.
            checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=True)
        except TypeError:  # PyTorch < 2.0
            checkpoint = torch.load(self.model_path, map_location="cpu")

        if not isinstance(checkpoint, dict):
            raise ValueError("模型文件格式错误：检查点应为字典。")
        state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
        if not isinstance(state_dict, dict):
            raise ValueError("模型文件中没有找到 model/state_dict。")
        if state_dict and next(iter(state_dict)).startswith("module."):
            state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=True)

    @property
    def device_label(self) -> str:
        if self.device.type == "cuda":
            return f"CUDA · {torch.cuda.get_device_name(self.device)}"
        return "CPU"

    @torch.inference_mode()
    def predict(self, image_path: str | Path) -> dict[str, Any]:
        started = time.perf_counter()
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError("图片文件不存在。")

        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError) as exc:
            raise ValueError("无法读取该图片，请选择有效的 JPG、PNG、BMP 或 WEBP 文件。") from exc

        boxes, probs = self.mtcnn.detect(image)
        if boxes is None or probs is None or len(boxes) == 0:
            raise ValueError("未检测到人脸，请使用正面、清晰且光线充足的照片。")

        valid_probs = np.nan_to_num(probs, nan=-1.0)
        best_index = int(valid_probs.argmax())
        confidence = float(valid_probs[best_index])
        if confidence < MIN_FACE_CONFIDENCE:
            raise ValueError(
                f"人脸置信度过低（{confidence:.1%}），要求至少 {MIN_FACE_CONFIDENCE:.0%}。"
            )

        best_box = boxes[best_index]
        face, crop_box, source_padding = square_crop_with_margin(image, best_box)
        model_image, model_padding = letterbox_image(face)
        tensor = self.transform(model_image).unsqueeze(0).to(self.device)
        if tuple(tensor.shape) != (1, 3, IMG_SIZE, IMG_SIZE):
            raise RuntimeError(f"预处理张量尺寸异常：{tuple(tensor.shape)}")

        prediction = self.model(tensor)
        bmi = float(prediction.reshape(-1)[0].item())
        if not np.isfinite(bmi):
            raise RuntimeError("模型输出了无效数值。")

        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        x1, y1, x2, y2 = (int(round(value)) for value in best_box)
        line_width = max(3, min(image.size) // 180)
        draw.rectangle((x1, y1, x2, y2), outline="#35d39a", width=line_width)

        category, color = bmi_category(bmi)
        return {
            "bmi": bmi,
            "category": category,
            "color": color,
            "confidence": confidence,
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "face_count": len(boxes),
            "crop_box": crop_box,
            "source_padding": source_padding,
            "model_padding": model_padding,
            "tensor_shape": tuple(tensor.shape),
            "device": self.device_label,
            "annotated_png": image_to_png_bytes(annotated),
            "face_png": image_to_png_bytes(model_image),
        }
