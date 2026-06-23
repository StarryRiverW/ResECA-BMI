import random
import json
import math
import shutil
import subprocess
import urllib.request
from datetime import datetime
from pathlib import Path
from types import MethodType

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.transforms import functional as TF
from tqdm import tqdm


# =========================
# 训练配置
# =========================
# preprocess.py生成的CSV，包含裁剪后的人脸路径、BMI 标签以及可选的人脸框
PREPROCESSED_CSV_PATH = "data/mtcnn_data/mtcnn_faces_metadata.csv"
# 保存预处理后MTCNN人脸裁剪图的目录
PREPROCESSED_FACES_DIR = "data/mtcnn_data/mtcnn_faces"
# 每次训练运行写入检查点、指标和可视化结果的根目录
RUNS_DIR = "runs"
# 创建带时间戳的运行输出目录时使用的前缀
EXPERIMENT_NAME = "bmi_mtcnn_resnet"

# BMI 回归使用的 ResNet 主干网络
MODEL_NAME = "resnet101"  # 可选：resnet18, resnet34, resnet50, resnet101
# 是否使用 torchvision 预训练权重初始化 ResNet 主干网络
PRETRAINED = True
# BMI回归头的隐藏层维度；空元组表示仅保留一个线性输出层
REGRESSION_HEAD_HIDDEN_DIMS = ()
# BMI回归头每个隐藏层后插入的 Dropout 概率
REGRESSION_HEAD_DROPOUT = 0.0
# 是否在layer1到layer4的每个残差块中插入CBAM模块
USE_CBAM = False
# 是否在layer1到layer4的每个残差块中插入ECA模块
USE_ECA = True
# ECA插入位置："before_residual_add"表示残差相加前，"after_residual_add"表示残差相加后
ECA_INSERT_POSITION = "before_residual_add"
# CBAM通道注意力中的通道压缩比例   
CBAM_REDUCTION = 16
# 是否使用k=3/5/7并联的多尺度 ECA；False时使用原始单尺度ECA
USE_MULTI_SCALE_ECA = False
# 原始单尺度ECA是否根据残差块通道数自适应计算卷积核大小
ECA_ADAPTIVE_KERNEL_SIZE = False
# 原始单尺度 ECA 自适应卷积核公式中的gamma系数
ECA_GAMMA = 2
# 原始单尺度 ECA 自适应卷积核公式中的b偏置
ECA_B = 1
# ECA_ADAPTIVE_KERNEL_SIZE为False时使用的固定一维卷积核大小
ECA_KERNEL_SIZE = 15
# 多尺度ECA使用的并联一维卷积核大小
ECA_KERNEL_SIZES = (13, 15, 17)
# ECA是否同时使用全局平均池化和全局最大池化描述子
ECA_USE_MAXPOOL_BRANCH = False
# 是否在CBAM空间注意力图上添加人脸区域监督损失
ATTENTION_SUPERVISION = False
# 人脸区域监督损失加入BMI MSE损失前的权重
ATTENTION_LOSS_WEIGHT = 15
# 构建软椭圆人脸掩码时使用的高斯模糊半径
FACE_MASK_BLUR_RADIUS = 10
# 元数据没有有效人脸框时使用的人脸掩码尺寸比例
FACE_MASK_FALLBACK_SCALE = 0.82
# 预处理时检测人脸框周围使用的边距比例
PREPROCESS_FACE_MARGIN_RATIO = 0.15

# =========================
# 几何特征融合配置
# =========================
# 是否启用“人脸关键点几何特征 + ResNet/ECA深度特征”的融合回归
USE_GEOMETRY_FEATURES = True
# 几何特征提取后缓存到CSV，避免每次训练重复跑 MediaPipe
GEOMETRY_FEATURE_CACHE_PATH = "data/mtcnn_data/geometry_features_mediapipe.csv"
# MediaPipe 0.10.35+ 使用 Tasks API，需要单独的 FaceLandmarker 模型文件。
GEOMETRY_FACE_LANDMARKER_MODEL_PATH = "data/mtcnn_data/face_landmarker.task"
GEOMETRY_FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
GEOMETRY_AUTO_DOWNLOAD_FACE_LANDMARKER_MODEL = True
# 使用MediaPipe Face Mesh近似论文中的 ASM 关键点
GEOMETRY_BACKEND = "mediapipe"
# 8个几何特征：5个已有比例特征 + 论文新增的RAR/MJWR/CWHR
GEOMETRY_FEATURE_NAMES = (
    "CJWR",      # cheek-to-jaw-width ratio，颊颌宽度比
    "WHR",       # width-to-height ratio，面部宽高比
    "PAR",       # perimeter-to-area ratio，面部周长面积比
    "LFH_FH",    # lower face height / face height，下半脸高度比
    "FW_LFH",    # face width / lower face height，颧高/下半脸高度比
    "RAR",       # region-to-area ratio，面部区域面积比
    "MJWR",      # mouth-to-jaw-width ratio，嘴颌宽度比
    "CWHR",      # cheek width-to-height ratio，颊宽高度比
)
# 几何分支的小型MLP维度；空元组表示直接拼接原始归一化几何特征
GEOMETRY_BRANCH_HIDDEN_DIMS = (32,)
# 融合回归头隐藏层
FUSION_HEAD_HIDDEN_DIMS = (512, 128)
FUSION_HEAD_DROPOUT = 0.2
# 是否按BMI等级进行分层划分，减少 train/val/test BMI 分布不一致
STRATIFIED_BMI_SPLIT = True

# 完整训练轮数
EPOCHS = 300
# 早停轮数阈值
EARLY_STOPPING_PATIENCE = 50
# 训练、验证和测试DataLoader使用的mini-batch大小
BATCH_SIZE = 32
# 图像缩放后输入网络的正方形边长
IMG_SIZE = 224
# 训练使用的优化器
OPTIMIZER_NAME = "sgd"  # 可选：adamw, adam, sgd
# 优化器初始学习率
LEARNING_RATE = 1e-4
# 优化器权重衰减系数
WEIGHT_DECAY = 1e-4
# 计为一次改善所需的最小验证MAE下降幅度
EARLY_STOPPING_MIN_DELTA = 1e-4
# 保留用于验证的数据比例
VAL_RATIO = 0.2
# 保留用于最终测试的数据比例
TEST_RATIO = 0.1
# 每个DataLoader使用的工作进程数
NUM_WORKERS = 16
# 用于数据划分、可视化采样和可复现初始化的随机种子
SEED = 42
# 保存 CBAM 注意力可视化时使用的测试样本数量
CBAM_VIS_NUM_SAMPLES = 6
# 保存 ECA 注意力可视化时使用的测试样本数量
ECA_VIS_NUM_SAMPLES = 6

# 保持False表示必须使用CUDA；只有明确需要CPU训练时才设为True
ALLOW_CPU = False

ECA_INSERT_BEFORE_RESIDUAL_ADD = "before_residual_add"
ECA_INSERT_AFTER_RESIDUAL_ADD = "after_residual_add"
VALID_ECA_INSERT_POSITIONS = {
    ECA_INSERT_BEFORE_RESIDUAL_ADD,
}

def resize_with_padding(image, size=224, fill=0):
    w, h = image.size
    scale = size / max(w, h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    image = TF.resize(image, (new_h, new_w))

    pad_left = (size - new_w) // 2
    pad_top = (size - new_h) // 2
    pad_right = size - new_w - pad_left
    pad_bottom = size - new_h - pad_top

    return TF.pad(
        image,
        [pad_left, pad_top, pad_right, pad_bottom],
        fill=fill
    )

class FaceBMIDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, bmi, face_box, geometry_features = unpack_sample(self.samples[index])
        image = Image.open(image_path).convert("RGB")
        face_mask = make_face_mask(image.size, face_box)
        if self.transform:
            image, face_mask = self.transform(image, face_mask)
        target = torch.tensor([bmi], dtype=torch.float32)
        geometry_features = torch.tensor(geometry_features, dtype=torch.float32)
        return image, target, face_mask, geometry_features


class FaceTransform:
    def __init__(self, train):
        self.train = train
        self.color_jitter = transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1)
        self.affine_degrees = 8
        self.affine_translate = (0.03, 0.03)
        self.affine_scale = (0.92, 1.08)
        self.affine_shear = 3
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __call__(self, image, mask=None):
        image = resize_with_padding(image, IMG_SIZE, fill=0)
        if mask is not None:
            mask = TF.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BILINEAR)

        if self.train:
            angle, translations, scale, shear = transforms.RandomAffine.get_params(
                degrees=(-self.affine_degrees, self.affine_degrees),
                translate=self.affine_translate,
                scale_ranges=self.affine_scale,
                shears=(-self.affine_shear, self.affine_shear),
                img_size=[IMG_SIZE, IMG_SIZE],
            )
            image = TF.affine(
                image,
                angle=angle,
                translate=translations,
                scale=scale,
                shear=shear,
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=0,
            )
            if mask is not None:
                mask = TF.affine(
                    mask,
                    angle=angle,
                    translate=translations,
                    scale=scale,
                    shear=shear,
                    interpolation=transforms.InterpolationMode.BILINEAR,
                    fill=0,
                )

        if self.train and random.random() < 0.5:
            image = TF.hflip(image)
            if mask is not None:
                mask = TF.hflip(mask)

        if self.train:
            image = self.color_jitter(image)

        image = self.normalize(TF.to_tensor(image))
        if mask is None:
            return image
        return image, TF.to_tensor(mask)


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden_channels = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(torch.mean(x, dim=(2, 3), keepdim=True))
        max_out = self.mlp(torch.amax(x, dim=(2, 3), keepdim=True))
        return x * self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.attention_map = None

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out = torch.amax(x, dim=1, keepdim=True)
        attention = torch.cat([avg_out, max_out], dim=1)
        attention_map = self.sigmoid(self.conv(attention))
        self.attention_map = attention_map
        return x * attention_map


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, spatial_kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

    @property
    def spatial_attention_map(self):
        return self.spatial_attention.attention_map


class ECA(nn.Module):
    def __init__(self, channels, kernel_size=None, kernel_sizes=(3, 5, 7), use_multi_scale=False, gamma=2, b=1):
        super().__init__()
        if kernel_size is None:
            kernel_size = calculate_eca_kernel_size(channels, gamma=gamma, b=b)
        if kernel_size % 2 == 0:
            raise ValueError("ECA_KERNEL_SIZE must be odd so the attention shape is preserved.")
        self.channels = channels
        self.kernel_size = kernel_size
        self.use_multi_scale = use_multi_scale
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        if self.use_multi_scale:
            if not kernel_sizes:
                raise ValueError("ECA_KERNEL_SIZES must contain at least one odd kernel size.")
            if any(multi_scale_kernel_size % 2 == 0 for multi_scale_kernel_size in kernel_sizes):
                raise ValueError("All ECA kernel sizes must be odd so the attention shape is preserved.")
            self.kernel_sizes = tuple(kernel_sizes)
            self.convs = nn.ModuleList(
                [
                    nn.Conv1d(
                        1,
                        1,
                        kernel_size=multi_scale_kernel_size,
                        padding=multi_scale_kernel_size // 2,
                        bias=False,
                    )
                    for multi_scale_kernel_size in self.kernel_sizes
                ]
            )
        else:
            self.kernel_sizes = None
            self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.attention_weights = None
        self.attention_map = None

    def forward(self, x):
        avg_descriptor = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        if self.use_multi_scale:
            branch_weights = [conv(avg_descriptor) for conv in self.convs]
            if ECA_USE_MAXPOOL_BRANCH:
                max_descriptor = self.max_pool(x).squeeze(-1).transpose(-1, -2)
                branch_weights.extend(conv(max_descriptor) for conv in self.convs)
            weights = torch.stack(branch_weights, dim=0).mean(dim=0)
        elif ECA_USE_MAXPOOL_BRANCH:
            avg_weights = self.conv(avg_descriptor)
            max_descriptor = self.max_pool(x).squeeze(-1).transpose(-1, -2)
            max_weights = self.conv(max_descriptor)
            weights = avg_weights + max_weights
        else:
            weights = self.conv(avg_descriptor)
        weights = self.sigmoid(weights).transpose(-1, -2).unsqueeze(-1)
        self.attention_weights = weights
        weighted_features = x * weights
        self.attention_map = torch.mean(torch.relu(weighted_features), dim=1, keepdim=True)
        return weighted_features


def calculate_eca_kernel_size(channels, gamma=2, b=1):
    kernel_size = int(abs((math.log2(channels) + b) / gamma))
    kernel_size = max(kernel_size, 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    return kernel_size


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def make_face_mask(image_size, face_box):
    width, height = image_size
    if face_box is None:
        box_width = width * FACE_MASK_FALLBACK_SCALE
        box_height = height * FACE_MASK_FALLBACK_SCALE
        left = (width - box_width) / 2
        top = (height - box_height) / 2
        right = left + box_width
        bottom = top + box_height
    else:
        left, top, right, bottom = face_box

    left = max(0, min(width, left))
    top = max(0, min(height, top))
    right = max(left + 1, min(width, right))
    bottom = max(top + 1, min(height, bottom))

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((left, top, right, bottom), fill=255)
    if FACE_MASK_BLUR_RADIUS > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=FACE_MASK_BLUR_RADIUS))
    return mask


def resolve_face_box(row, image_path):
    required_columns = ("x1", "y1", "x2", "y2")
    if not all(column in row.index for column in required_columns):
        return None
    if any(pd.isna(row[column]) for column in required_columns):
        return None

    x1 = float(row["x1"])
    y1 = float(row["y1"])
    x2 = float(row["x2"])
    y2 = float(row["y2"])
    box_width = x2 - x1
    box_height = y2 - y1
    if box_width <= 1 or box_height <= 1:
        return None

    crop_left = x1 - box_width * PREPROCESS_FACE_MARGIN_RATIO
    crop_top = y1 - box_height * PREPROCESS_FACE_MARGIN_RATIO

    if "source_path" in row.index and not pd.isna(row["source_path"]):
        source_path = resolve_image_path(str(row["source_path"]), Path(image_path).parent)
        if source_path.exists():
            try:
                with Image.open(source_path) as source_image:
                    source_width, source_height = source_image.size
                crop_left = max(0, crop_left)
                crop_top = max(0, crop_top)
                crop_right = min(source_width, x2 + box_width * PREPROCESS_FACE_MARGIN_RATIO)
                crop_bottom = min(source_height, y2 + box_height * PREPROCESS_FACE_MARGIN_RATIO)
                crop_width = max(crop_right - crop_left, 1)
                crop_height = max(crop_bottom - crop_top, 1)
            except OSError:
                crop_width = box_width * (1 + 2 * PREPROCESS_FACE_MARGIN_RATIO)
                crop_height = box_height * (1 + 2 * PREPROCESS_FACE_MARGIN_RATIO)
        else:
            crop_width = box_width * (1 + 2 * PREPROCESS_FACE_MARGIN_RATIO)
            crop_height = box_height * (1 + 2 * PREPROCESS_FACE_MARGIN_RATIO)
    else:
        crop_left = max(0, crop_left)
        crop_top = max(0, crop_top)
        crop_width = box_width * (1 + 2 * PREPROCESS_FACE_MARGIN_RATIO)
        crop_height = box_height * (1 + 2 * PREPROCESS_FACE_MARGIN_RATIO)

    try:
        with Image.open(image_path) as crop_image:
            image_width, image_height = crop_image.size
    except OSError:
        return None

    scale_x = image_width / max(crop_width, 1)
    scale_y = image_height / max(crop_height, 1)
    return (
        (x1 - crop_left) * scale_x,
        (y1 - crop_top) * scale_y,
        (x2 - crop_left) * scale_x,
        (y2 - crop_top) * scale_y,
    )


def load_preprocessed_samples(csv_path, faces_dir):
    csv_path = Path(csv_path)
    faces_dir = Path(faces_dir)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} does not exist. Run preprocess.py first to generate cropped face images."
        )

    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    if "bmi" not in df.columns:
        raise ValueError("Preprocessed metadata must contain a 'bmi' column.")

    path_col = "face_image_path" if "face_image_path" in df.columns else None
    if path_col is None:
        for candidate in ("crop_path", "image_path", "filename", "file_name", "path"):
            if candidate in df.columns:
                path_col = candidate
                break
    if path_col is None:
        raise ValueError(
            "Preprocessed metadata must contain a face image path column, "
            "such as 'face_image_path' or 'crop_path'."
        )

    samples = []
    for _, row in df.iterrows():
        bmi = row["bmi"]
        image_value = row[path_col]
        if pd.isna(bmi) or pd.isna(image_value):
            continue

        image_path = resolve_image_path(str(image_value), faces_dir)
        if image_path.exists():
            samples.append((image_path, float(bmi), resolve_face_box(row, image_path)))

    if not samples:
        raise ValueError("No valid preprocessed image/BMI samples were found.")
    return samples


def resolve_image_path(value, faces_dir):
    normalized = Path(value.replace("\\", "/"))
    if normalized.is_absolute():
        return normalized
    if normalized.exists():
        return normalized
    return faces_dir / normalized.name


def unpack_sample(sample):
    """兼容旧格式(sample=(path,bmi,box))和新格式(sample=(path,bmi,box,geometry))。"""
    if len(sample) == 4:
        return sample
    image_path, bmi, face_box = sample
    return image_path, bmi, face_box, np.zeros(len(GEOMETRY_FEATURE_NAMES), dtype=np.float32)


def polygon_area(points):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygon_perimeter(points):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return 0.0
    closed = np.vstack([points, points[0]])
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def point_distance(point_a, point_b):
    return float(np.linalg.norm(np.asarray(point_a, dtype=np.float64) - np.asarray(point_b, dtype=np.float64)))


def safe_ratio(numerator, denominator):
    denominator = float(denominator)
    if abs(denominator) < 1e-8:
        return np.nan
    return float(numerator) / denominator


def bmi_group_id(bmi):
    """WHO BMI 分组，用于分层划分和分组评估。"""
    bmi = float(bmi)
    if bmi < 18.5:
        return 0
    if bmi < 25:
        return 1
    if bmi < 30:
        return 2
    if bmi < 35:
        return 3
    if bmi < 40:
        return 4
    return 5


def bmi_group_name(group_id):
    return {
        0: "偏瘦(BMI<18.5)",
        1: "正常(18.5<=BMI<25)",
        2: "超重(25<=BMI<30)",
        3: "肥胖(30<=BMI<35)",
        4: "重度肥胖(35<=BMI<40)",
        5: "极重度肥胖(BMI>=40)",
    }.get(int(group_id), "未知")


class MediaPipeGeometryExtractor:
    FACE_OVAL = [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
        361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
        176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
        162, 21, 54, 103, 67, 109,
    ]
    LEFT_CHEEK = 234
    RIGHT_CHEEK = 454
    LEFT_JAW = 172
    RIGHT_JAW = 397
    CHIN = 152
    FACE_TOP = 10
    NOSE_BASE = 2
    LEFT_MOUTH = 61
    RIGHT_MOUTH = 291
    LEFT_EYE_OUTER = 33
    RIGHT_EYE_OUTER = 263

    def __init__(self):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ImportError(
                "启用 USE_GEOMETRY_FEATURES=True 时需要安装 mediapipe：pip install mediapipe"
            ) from exc

        mp_file = getattr(mp, "__file__", None)
        self.backend = None
        self.face_mesh = None
        self.face_landmarker = None
        self.mp_image_cls = None
        self.mp_image_format = None

        try:
            from mediapipe.python.solutions import face_mesh as mp_face_mesh
        except ImportError:
            try:
                from mediapipe.solutions import face_mesh as mp_face_mesh
            except ImportError:
                try:
                    mp_face_mesh = mp.solutions.face_mesh
                except AttributeError:
                    mp_face_mesh = None

        self.mp = mp
        if mp_face_mesh is not None:
            self.backend = "solutions_face_mesh"
            self.face_mesh = mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
            return

        try:
            from mediapipe.tasks.python.core import base_options as base_options_module
            from mediapipe.tasks.python.vision import face_landmarker
            from mediapipe.tasks.python.vision.core import image as image_module
        except ImportError as exc:
            raise ImportError(
                "当前导入的 mediapipe 包既不包含旧版 Face Mesh solutions API，"
                "也无法导入新版 FaceLandmarker Tasks API。"
                f"mediapipe 路径：{mp_file}。"
                "请确认运行脚本的 Python 环境安装的是官方 mediapipe 包。"
            ) from exc

        model_path = self._ensure_face_landmarker_model()
        base_options = base_options_module.BaseOptions(model_asset_path=str(model_path))
        options = face_landmarker.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
        )
        self.backend = "tasks_face_landmarker"
        self.face_landmarker = face_landmarker.FaceLandmarker.create_from_options(options)
        self.mp_image_cls = image_module.Image
        self.mp_image_format = image_module.ImageFormat

    def close(self):
        if self.face_mesh is not None:
            self.face_mesh.close()
        if self.face_landmarker is not None:
            self.face_landmarker.close()

    @staticmethod
    def _ensure_face_landmarker_model():
        model_path = Path(GEOMETRY_FACE_LANDMARKER_MODEL_PATH)
        if model_path.exists():
            return model_path

        if GEOMETRY_AUTO_DOWNLOAD_FACE_LANDMARKER_MODEL:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = model_path.with_suffix(model_path.suffix + ".tmp")
            try:
                with urllib.request.urlopen(
                    GEOMETRY_FACE_LANDMARKER_MODEL_URL, timeout=120
                ) as response, tmp_path.open("wb") as output_file:
                    shutil.copyfileobj(response, output_file)
                tmp_path.replace(model_path)
                return model_path
            except Exception as exc:
                if tmp_path.exists():
                    tmp_path.unlink()
                raise FileNotFoundError(
                    "MediaPipe 0.10.35+ 需要 FaceLandmarker 模型文件，但自动下载失败。"
                    f"请手动下载 {GEOMETRY_FACE_LANDMARKER_MODEL_URL} "
                    f"并保存为 {model_path}"
                ) from exc

        raise FileNotFoundError(
            "MediaPipe 0.10.35+ 需要 FaceLandmarker 模型文件。"
            f"请下载 {GEOMETRY_FACE_LANDMARKER_MODEL_URL} 并保存为 {model_path}"
        )

    def extract(self, image_path):
        try:
            image = Image.open(image_path).convert("RGB")
        except OSError:
            return np.full(len(GEOMETRY_FEATURE_NAMES), np.nan, dtype=np.float32), False

        width, height = image.size
        image_np = np.asarray(image)
        if self.backend == "solutions_face_mesh":
            results = self.face_mesh.process(image_np)
            if not results.multi_face_landmarks:
                return np.full(len(GEOMETRY_FEATURE_NAMES), np.nan, dtype=np.float32), False
            landmarks = results.multi_face_landmarks[0].landmark
        else:
            mp_image = self.mp_image_cls(
                image_format=self.mp_image_format.SRGB,
                data=np.ascontiguousarray(image_np),
            )
            results = self.face_landmarker.detect(mp_image)
            if not results.face_landmarks:
                return np.full(len(GEOMETRY_FEATURE_NAMES), np.nan, dtype=np.float32), False
            landmarks = results.face_landmarks[0]

        points = np.asarray([[lm.x * width, lm.y * height] for lm in landmarks], dtype=np.float64)
        try:
            features = self.compute_features(points)
        except Exception:
            return np.full(len(GEOMETRY_FEATURE_NAMES), np.nan, dtype=np.float32), False

        features = np.asarray(features, dtype=np.float32)
        valid = bool(np.all(np.isfinite(features)))
        if not valid:
            features = np.where(np.isfinite(features), features, np.nan).astype(np.float32)
        return features, valid

    def compute_features(self, points):
        face_oval = points[self.FACE_OVAL]
        face_area = polygon_area(face_oval)
        face_perimeter = polygon_perimeter(face_oval)

        face_width = point_distance(points[self.LEFT_CHEEK], points[self.RIGHT_CHEEK])
        cheek_width = face_width
        jaw_width = point_distance(points[self.LEFT_JAW], points[self.RIGHT_JAW])
        face_height = point_distance(points[self.FACE_TOP], points[self.CHIN])
        lower_face_height = point_distance(points[self.NOSE_BASE], points[self.CHIN])
        mouth_width = point_distance(points[self.LEFT_MOUTH], points[self.RIGHT_MOUTH])

        # 近似论文 RAR 的分母区域：左右眼外角 + 左右嘴角围成的中下面部区域
        inner_region = points[
            [self.LEFT_EYE_OUTER, self.LEFT_MOUTH, self.RIGHT_MOUTH, self.RIGHT_EYE_OUTER]
        ]
        inner_region_area = polygon_area(inner_region)

        cjwr = safe_ratio(cheek_width, jaw_width)
        whr = safe_ratio(face_width, face_height)
        par = safe_ratio(face_perimeter, face_area)
        lfh_fh = safe_ratio(lower_face_height, face_height)
        fw_lfh = safe_ratio(face_width, lower_face_height)
        rar = safe_ratio(face_area, inner_region_area)
        mjwr = safe_ratio(mouth_width, jaw_width)
        cwhr = safe_ratio(cheek_width, face_height)
        return [cjwr, whr, par, lfh_fh, fw_lfh, rar, mjwr, cwhr]


def load_geometry_cache(cache_path):
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return {}
    df = pd.read_csv(cache_path, encoding="utf-8-sig")
    if "image_path" not in df.columns:
        return {}
    cache = {}
    for _, row in df.iterrows():
        image_path = str(row["image_path"])
        values = []
        missing_column = False
        for name in GEOMETRY_FEATURE_NAMES:
            if name not in row.index:
                missing_column = True
                break
            values.append(row[name])
        if missing_column:
            continue
        cache[image_path] = np.asarray(values, dtype=np.float32)
    return cache


def save_geometry_cache(cache_path, geometry_by_path):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_path, features in geometry_by_path.items():
        row = {"image_path": str(image_path)}
        for name, value in zip(GEOMETRY_FEATURE_NAMES, features):
            row[name] = float(value) if np.isfinite(value) else np.nan
        row["valid_geometry"] = bool(np.all(np.isfinite(features)))
        rows.append(row)
    pd.DataFrame(rows).to_csv(cache_path, index=False, encoding="utf-8-sig")


def attach_geometry_features(samples, cache_path):
    """为每个样本附加原始几何特征。后续会基于训练集统计量做归一化与缺失值填充。"""
    if not USE_GEOMETRY_FEATURES:
        return [(*sample, np.zeros(0, dtype=np.float32)) if len(sample) == 3 else sample for sample in samples]

    geometry_by_path = load_geometry_cache(cache_path)
    missing_samples = [sample for sample in samples if str(sample[0]) not in geometry_by_path]

    if missing_samples:
        extractor = MediaPipeGeometryExtractor()
        try:
            for image_path, _bmi, _face_box in tqdm(missing_samples, desc="Extract geometry features"):
                features, _valid = extractor.extract(image_path)
                geometry_by_path[str(image_path)] = features
        finally:
            extractor.close()
        save_geometry_cache(cache_path, geometry_by_path)

    attached = []
    for sample in samples:
        image_path, bmi, face_box = sample[:3]
        features = geometry_by_path.get(
            str(image_path),
            np.full(len(GEOMETRY_FEATURE_NAMES), np.nan, dtype=np.float32),
        )
        attached.append((image_path, bmi, face_box, np.asarray(features, dtype=np.float32)))
    return attached


def normalize_geometry_features(samples, train_indices, output_dir=None):
    """
    仅使用训练集统计量归一化几何特征，避免验证/测试集信息泄漏。
    缺失关键点时，用训练集均值填充。
    """
    if not USE_GEOMETRY_FEATURES:
        return samples, None

    features = np.stack([unpack_sample(sample)[3] for sample in samples], axis=0).astype(np.float32)
    train_features = features[np.asarray(train_indices, dtype=np.int64)]

    mean = np.nanmean(train_features, axis=0)
    std = np.nanstd(train_features, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0).astype(np.float32)

    imputed = np.where(np.isfinite(features), features, mean[None, :]).astype(np.float32)
    normalized = ((imputed - mean[None, :]) / std[None, :]).astype(np.float32)

    normalized_samples = []
    for sample, feature in zip(samples, normalized):
        image_path, bmi, face_box, _old_feature = unpack_sample(sample)
        normalized_samples.append((image_path, bmi, face_box, feature))

    stats = {
        "feature_names": list(GEOMETRY_FEATURE_NAMES),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "raw_nan_count_by_feature": np.isnan(features).sum(axis=0).astype(int).tolist(),
        "raw_valid_sample_count": int(np.isfinite(features).all(axis=1).sum()),
        "raw_total_sample_count": int(features.shape[0]),
    }
    if output_dir is not None:
        save_json(Path(output_dir) / "geometry_feature_stats.json", stats)
    return normalized_samples, stats


def stratified_bmi_split(samples, val_ratio, test_ratio, seed):
    """按 BMI 等级分层划分。少数类别样本过少时，会优先保留到训练集。"""
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("VAL_RATIO + TEST_RATIO must be less than 1.0.")

    rng = random.Random(seed)
    groups = {}
    for idx, sample in enumerate(samples):
        _image_path, bmi, _face_box, _geometry_features = unpack_sample(sample)
        groups.setdefault(bmi_group_id(bmi), []).append(idx)

    train_indices, val_indices, test_indices = [], [], []
    for _group_id, indices in sorted(groups.items()):
        indices = indices[:]
        rng.shuffle(indices)
        n = len(indices)
        if n < 3:
            train_indices.extend(indices)
            continue

        test_count = int(round(n * test_ratio))
        val_count = int(round(n * val_ratio))
        test_count = max(1, test_count) if test_ratio > 0 else 0
        val_count = max(1, val_count) if val_ratio > 0 else 0

        # 保证每个组至少有1个训练样本
        while test_count + val_count >= n:
            if val_count >= test_count and val_count > 0:
                val_count -= 1
            elif test_count > 0:
                test_count -= 1
            else:
                break

        test_indices.extend(indices[:test_count])
        val_indices.extend(indices[test_count:test_count + val_count])
        train_indices.extend(indices[test_count + val_count:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    if not train_indices or not val_indices or not test_indices:
        raise ValueError("Stratified split produced an empty split. Please reduce VAL_RATIO/TEST_RATIO or add more data.")
    return train_indices, val_indices, test_indices


def plain_random_split_indices(samples, val_ratio, test_ratio, seed):
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("VAL_RATIO + TEST_RATIO must be less than 1.0.")
    indices = list(range(len(samples)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_size = max(1, int(len(samples) * val_ratio))
    test_size = max(1, int(len(samples) * test_ratio))
    train_size = len(samples) - val_size - test_size
    if train_size < 1:
        raise ValueError("The preprocessed dataset is too small for the configured train/val/test split.")
    val_indices = indices[:val_size]
    test_indices = indices[val_size:val_size + test_size]
    train_indices = indices[val_size + test_size:]
    return train_indices, val_indices, test_indices


class ImageGeometryFusionModel(nn.Module):
    """ResNet/ECA 图像特征 + 人脸几何特征的融合回归模型。"""

    def __init__(
        self,
        backbone,
        image_feature_dim,
        geometry_dim,
        geometry_hidden_dims=(),
        fusion_hidden_dims=(512, 128),
        dropout=0.2,
    ):
        super().__init__()
        self.backbone = backbone
        self.geometry_dim = geometry_dim

        geometry_layers = []
        current_dim = geometry_dim
        for hidden_dim in geometry_hidden_dims:
            geometry_layers.append(nn.Linear(current_dim, hidden_dim))
            geometry_layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                geometry_layers.append(nn.Dropout(p=dropout))
            current_dim = hidden_dim
        self.geometry_branch = nn.Sequential(*geometry_layers) if geometry_layers else nn.Identity()
        geometry_output_dim = current_dim

        self.regression_head = build_mlp_regression_head(
            image_feature_dim + geometry_output_dim,
            hidden_dims=fusion_hidden_dims,
            dropout=dropout,
        )

    def forward(self, images, geometry_features=None):
        image_features = self.backbone(images)
        if geometry_features is None:
            geometry_features = image_features.new_zeros((image_features.size(0), self.geometry_dim))
        geometry_features = geometry_features.to(dtype=image_features.dtype)
        geometry_features = self.geometry_branch(geometry_features)
        fused_features = torch.cat([image_features, geometry_features], dim=1)
        return self.regression_head(fused_features)


def build_model(model_name, pretrained):
    validate_attention_config()
    weights = "DEFAULT" if pretrained else None

    if model_name == "resnet18":
        model = models.resnet18(weights=weights)
    elif model_name == "resnet34":
        model = models.resnet34(weights=weights)
    elif model_name == "resnet50":
        model = models.resnet50(weights=weights)
    elif model_name == "resnet101":
        model = models.resnet101(weights=weights)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    if USE_CBAM or USE_ECA:
        add_attention_to_layer_blocks(model.layer1, CBAM_REDUCTION)
        add_attention_to_layer_blocks(model.layer2, CBAM_REDUCTION)
        add_attention_to_layer_blocks(model.layer3, CBAM_REDUCTION)
        add_attention_to_layer_blocks(model.layer4, CBAM_REDUCTION)

    image_feature_dim = model.fc.in_features
    if USE_GEOMETRY_FEATURES:
        model.fc = nn.Identity()
        return ImageGeometryFusionModel(
            backbone=model,
            image_feature_dim=image_feature_dim,
            geometry_dim=len(GEOMETRY_FEATURE_NAMES),
            geometry_hidden_dims=GEOMETRY_BRANCH_HIDDEN_DIMS,
            fusion_hidden_dims=FUSION_HEAD_HIDDEN_DIMS,
            dropout=FUSION_HEAD_DROPOUT,
        )

    model.fc = build_regression_head(image_feature_dim)
    return model


def validate_attention_config():
    if USE_ECA and ECA_INSERT_POSITION not in VALID_ECA_INSERT_POSITIONS:
        raise ValueError(
            "ECA_INSERT_POSITION must be one of "
            f"{sorted(VALID_ECA_INSERT_POSITIONS)}, got {ECA_INSERT_POSITION!r}."
        )


def build_mlp_regression_head(in_features, hidden_dims=(), dropout=0.0):
    if not hidden_dims:
        return nn.Linear(in_features, 1)

    layers = []
    current_features = in_features
    for hidden_features in hidden_dims:
        layers.append(nn.Linear(current_features, hidden_features))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout(p=dropout))
        current_features = hidden_features
    layers.append(nn.Linear(current_features, 1))
    return nn.Sequential(*layers)


def build_regression_head(in_features):
    return build_mlp_regression_head(
        in_features,
        hidden_dims=REGRESSION_HEAD_HIDDEN_DIMS,
        dropout=REGRESSION_HEAD_DROPOUT,
    )


def build_optimizer(parameters):
    optimizer_name = OPTIMIZER_NAME.lower()
    if optimizer_name == "adamw":
        return torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    if optimizer_name == "adam":
        return torch.optim.Adam(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    if optimizer_name == "sgd":
        return torch.optim.SGD(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, momentum=0.9)
    raise ValueError(f"Unsupported optimizer name: {OPTIMIZER_NAME}")


def add_attention_to_layer_blocks(layer, reduction):
    for block in layer:
        channels = get_resnet_block_channels(block)
        attach_attention_to_resnet_block(block, channels, reduction)


def get_resnet_block_channels(block):
    if hasattr(block, "conv3"):
        return block.conv3.out_channels
    return block.conv2.out_channels


def attach_attention_to_resnet_block(block, channels, reduction):
    if USE_CBAM:
        block.cbam = CBAM(channels, reduction=reduction)
    if USE_ECA:
        eca_kernel_size = None if ECA_ADAPTIVE_KERNEL_SIZE else ECA_KERNEL_SIZE
        block.eca = ECA(
            channels,
            kernel_size=eca_kernel_size,
            kernel_sizes=ECA_KERNEL_SIZES,
            use_multi_scale=USE_MULTI_SCALE_ECA,
            gamma=ECA_GAMMA,
            b=ECA_B,
        )
    if hasattr(block, "conv3"):
        block.forward = MethodType(bottleneck_forward_with_attention, block)
    else:
        block.forward = MethodType(basic_block_forward_with_attention, block)


def apply_pre_residual_add_attention(block, x):
    if hasattr(block, "cbam"):
        x = block.cbam(x)
    if should_apply_eca_before_residual_add(block):
        x = block.eca(x)
    return x


def apply_post_residual_add_attention(block, x):
    if should_apply_eca_after_residual_add(block):
        x = block.eca(x)
    return x


def should_apply_eca_before_residual_add(block):
    return hasattr(block, "eca") and ECA_INSERT_POSITION == ECA_INSERT_BEFORE_RESIDUAL_ADD


def should_apply_eca_after_residual_add(block):
    return hasattr(block, "eca") and ECA_INSERT_POSITION == ECA_INSERT_AFTER_RESIDUAL_ADD


def basic_block_forward_with_attention(self, x):
    identity = x

    out = self.conv1(x)
    out = self.bn1(out)
    out = self.relu(out)

    out = self.conv2(out)
    out = self.bn2(out)
    out = apply_pre_residual_add_attention(self, out)

    if self.downsample is not None:
        identity = self.downsample(x)

    out += identity
    out = apply_post_residual_add_attention(self, out)
    out = self.relu(out)
    return out


def bottleneck_forward_with_attention(self, x):
    identity = x

    out = self.conv1(x)
    out = self.bn1(out)
    out = self.relu(out)

    out = self.conv2(out)
    out = self.bn2(out)
    out = self.relu(out)

    out = self.conv3(out)
    out = self.bn3(out)
    out = apply_pre_residual_add_attention(self, out)

    if self.downsample is not None:
        identity = self.downsample(x)

    out += identity
    out = apply_post_residual_add_attention(self, out)
    out = self.relu(out)
    return out


def compute_attention_loss(model, masks):
    if not USE_CBAM or not ATTENTION_SUPERVISION:
        return masks.new_tensor(0.0)

    attention_maps = [
        module.spatial_attention_map
        for module in model.modules()
        if isinstance(module, CBAM) and module.spatial_attention_map is not None
    ]
    if not attention_maps:
        return masks.new_tensor(0.0)

    attention_losses = []
    for attention_map in attention_maps:
        target_mask = F.interpolate(masks, size=attention_map.shape[-2:], mode="bilinear", align_corners=False)
        attention_losses.append(F.mse_loss(attention_map.float(), target_mask.float()))
    return torch.stack(attention_losses).mean()


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch):
    model.train()
    total_loss = 0.0
    total_bmi_loss = 0.0
    total_attention_loss = 0.0
    total_mae = 0.0
    total_samples = 0

    progress = tqdm(loader, desc=f"Epoch {epoch} train", leave=False)
    for images, targets, masks, geometry_features in progress:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        geometry_features = geometry_features.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            predictions = model(images, geometry_features) if USE_GEOMETRY_FEATURES else model(images)
            bmi_loss = criterion(predictions, targets)
            attention_loss = compute_attention_loss(model, masks)
            loss = bmi_loss + ATTENTION_LOSS_WEIGHT * attention_loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_bmi_loss += bmi_loss.item() * batch_size
        total_attention_loss += attention_loss.detach().item() * batch_size
        total_mae += torch.abs(predictions.detach() - targets).sum().item()
        total_samples += batch_size

        progress.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            bmi=f"{total_bmi_loss / total_samples:.4f}",
            mae=f"{total_mae / total_samples:.4f}",
            attn=f"{total_attention_loss / total_samples:.4f}",
        )

    return (
        total_loss / total_samples,
        total_bmi_loss / total_samples,
        total_attention_loss / total_samples,
        total_mae / total_samples,
    )


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc):
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    total_samples = 0

    progress = tqdm(loader, desc=desc, leave=False)
    for images, targets, _masks, geometry_features in progress:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        geometry_features = geometry_features.to(device, non_blocking=True)

        predictions = model(images, geometry_features) if USE_GEOMETRY_FEATURES else model(images)
        loss = criterion(predictions, targets)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_mae += torch.abs(predictions - targets).sum().item()
        total_samples += batch_size

        progress.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            mae=f"{total_mae / total_samples:.4f}",
        )

    return total_loss / total_samples, total_mae / total_samples


@torch.no_grad()
def evaluate_by_bmi_group(model, loader, device):
    model.eval()
    group_abs_errors = {}
    group_counts = {}

    for images, targets, _masks, geometry_features in tqdm(loader, desc="BMI group eval", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        geometry_features = geometry_features.to(device, non_blocking=True)
        predictions = model(images, geometry_features) if USE_GEOMETRY_FEATURES else model(images)
        abs_errors = torch.abs(predictions - targets).detach().cpu().numpy().reshape(-1)
        bmi_values = targets.detach().cpu().numpy().reshape(-1)

        for bmi, abs_error in zip(bmi_values, abs_errors):
            group_id = bmi_group_id(float(bmi))
            group_abs_errors[group_id] = group_abs_errors.get(group_id, 0.0) + float(abs_error)
            group_counts[group_id] = group_counts.get(group_id, 0) + 1

    result = {}
    for group_id in sorted(group_counts):
        result[bmi_group_name(group_id)] = {
            "count": group_counts[group_id],
            "mae": group_abs_errors[group_id] / max(group_counts[group_id], 1),
        }
    return result


def get_gpu_usage(device):
    if device.type != "cuda":
        return "gpu=N/A"

    gpu_index = torch.cuda.current_device()
    memory_allocated = torch.cuda.memory_allocated(gpu_index) / 1024**3
    memory_reserved = torch.cuda.memory_reserved(gpu_index) / 1024**3

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        util, memory_used, memory_total = [item.strip() for item in result.stdout.strip().split(",")]
        return (
            f"gpu_util={util}% "
            f"gpu_mem={memory_used}/{memory_total}MB "
            f"torch_mem={memory_allocated:.2f}/{memory_reserved:.2f}GB"
        )
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        return f"gpu_util=N/A torch_mem={memory_allocated:.2f}/{memory_reserved:.2f}GB"


def get_resnet_stage_output_channels(model_name):
    if model_name in ("resnet18", "resnet34"):
        return {
            "layer1": 64,
            "layer2": 128,
            "layer3": 256,
            "layer4": 512,
        }
    return {
        "layer1": 256,
        "layer2": 512,
        "layer3": 1024,
        "layer4": 2048,
    }


def get_eca_kernel_size_by_channels():
    if USE_MULTI_SCALE_ECA:
        return {
            layer_name: {
                "channels": channels,
                "kernel_sizes": ECA_KERNEL_SIZES,
            }
            for layer_name, channels in get_resnet_stage_output_channels(MODEL_NAME).items()
        }
    if not ECA_ADAPTIVE_KERNEL_SIZE:
        return {"fixed": ECA_KERNEL_SIZE}

    return {
        layer_name: {
            "channels": channels,
            "kernel_size": calculate_eca_kernel_size(channels, gamma=ECA_GAMMA, b=ECA_B),
        }
        for layer_name, channels in get_resnet_stage_output_channels(MODEL_NAME).items()
    }


def get_config(output_dir):
    return {
        "preprocessed_csv_path": PREPROCESSED_CSV_PATH,
        "preprocessed_faces_dir": PREPROCESSED_FACES_DIR,
        "runs_dir": RUNS_DIR,
        "experiment_name": EXPERIMENT_NAME,
        "output_dir": str(output_dir),
        "model_name": MODEL_NAME,
        "pretrained": PRETRAINED,
        "regression_head_hidden_dims": REGRESSION_HEAD_HIDDEN_DIMS,
        "regression_head_dropout": REGRESSION_HEAD_DROPOUT,
        "use_cbam": USE_CBAM,
        "use_eca": USE_ECA,
        "eca_insert_position": ECA_INSERT_POSITION,
        "cbam_reduction": CBAM_REDUCTION,
        "use_multi_scale_eca": USE_MULTI_SCALE_ECA,
        "eca_adaptive_kernel_size": ECA_ADAPTIVE_KERNEL_SIZE,
        "eca_gamma": ECA_GAMMA,
        "eca_b": ECA_B,
        "eca_kernel_size": ECA_KERNEL_SIZE,
        "eca_kernel_sizes": ECA_KERNEL_SIZES,
        "eca_use_maxpool_branch": ECA_USE_MAXPOOL_BRANCH,
        "eca_kernel_size_by_channels": get_eca_kernel_size_by_channels(),
        "attention_supervision": ATTENTION_SUPERVISION,
        "attention_loss_weight": ATTENTION_LOSS_WEIGHT,
        "face_mask_blur_radius": FACE_MASK_BLUR_RADIUS,
        "face_mask_fallback_scale": FACE_MASK_FALLBACK_SCALE,
        "preprocess_face_margin_ratio": PREPROCESS_FACE_MARGIN_RATIO,
        "use_geometry_features": USE_GEOMETRY_FEATURES,
        "geometry_backend": GEOMETRY_BACKEND,
        "geometry_feature_cache_path": GEOMETRY_FEATURE_CACHE_PATH,
        "geometry_feature_names": GEOMETRY_FEATURE_NAMES,
        "geometry_branch_hidden_dims": GEOMETRY_BRANCH_HIDDEN_DIMS,
        "fusion_head_hidden_dims": FUSION_HEAD_HIDDEN_DIMS,
        "fusion_head_dropout": FUSION_HEAD_DROPOUT,
        "stratified_bmi_split": STRATIFIED_BMI_SPLIT,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "img_size": IMG_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "early_stopping_min_delta": EARLY_STOPPING_MIN_DELTA,
        "optimizer_name": OPTIMIZER_NAME,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "num_workers": NUM_WORKERS,
        "seed": SEED,
        "cbam_vis_num_samples": CBAM_VIS_NUM_SAMPLES,
        "eca_vis_num_samples": ECA_VIS_NUM_SAMPLES,
        "allow_cpu": ALLOW_CPU,
    }


def create_run_dir():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    runs_dir = Path(RUNS_DIR)
    base_name = f"{EXPERIMENT_NAME}_{timestamp}"
    output_dir = runs_dir / base_name
    suffix = 1

    while output_dir.exists():
        output_dir = runs_dir / f"{base_name}_{suffix}"
        suffix += 1

    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_mae, config, best_metrics=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "best_mae": best_mae,
            "best_metrics": best_metrics,
            "config": config,
        },
        path,
    )


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def summarize_bmi_labels(samples):
    labels = np.asarray([unpack_sample(sample)[1] for sample in samples], dtype=np.float32)
    if labels.size == 0:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "median": None,
            "q1": None,
            "q3": None,
        }

    return {
        "count": int(labels.size),
        "min": float(labels.min()),
        "max": float(labels.max()),
        "mean": float(labels.mean()),
        "std": float(labels.std(ddof=0)),
        "median": float(np.median(labels)),
        "q1": float(np.percentile(labels, 25)),
        "q3": float(np.percentile(labels, 75)),
    }


def save_label_distribution(sample_groups, output_dir):
    stats = {name: summarize_bmi_labels(samples) for name, samples in sample_groups.items()}
    save_json(output_dir / "label_distribution.json", stats)

    rows = []
    for split_name, samples in sample_groups.items():
        if split_name == "all":
            continue
        for sample in samples:
            image_path, bmi, _face_box, _geometry_features = unpack_sample(sample)
            rows.append({"split": split_name, "image_path": str(image_path), "bmi": bmi})
    pd.DataFrame(rows).to_csv(output_dir / "label_distribution.csv", index=False)

    all_samples = sample_groups.get("all")
    if all_samples is None:
        all_samples = [sample for samples in sample_groups.values() for sample in samples]
    all_labels = np.asarray([unpack_sample(sample)[1] for sample in all_samples], dtype=np.float32)
    if all_labels.size == 0:
        return stats

    figure_path = output_dir / "label_distribution.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    bins = min(40, max(10, int(np.sqrt(all_labels.size))))

    axes[0].hist(all_labels, bins=bins, color="#2f6f9f", edgecolor="white", alpha=0.9)
    axes[0].axvline(float(all_labels.mean()), color="#d1495b", linestyle="--", linewidth=2, label="mean")
    axes[0].axvline(float(np.median(all_labels)), color="#edae49", linestyle=":", linewidth=2, label="median")
    axes[0].set_title("BMI Label Distribution")
    axes[0].set_xlabel("BMI")
    axes[0].set_ylabel("Sample count")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.3)

    split_names = [name for name, samples in sample_groups.items() if name != "all" and samples]
    split_labels = [
        [unpack_sample(sample)[1] for sample in sample_groups[name]]
        for name in split_names
    ]
    if split_labels:
        axes[1].boxplot(split_labels, labels=split_names, showmeans=True)
        axes[1].set_title("BMI by Split")
        axes[1].set_ylabel("BMI")
        axes[1].grid(True, axis="y", linestyle="--", alpha=0.3)
    else:
        axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)
    return stats


def save_training_results(history, output_dir):
    results_path = output_dir / "results.csv"
    figure_path = output_dir / "results.png"

    history_df = pd.DataFrame(history)
    history_df.to_csv(results_path, index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    plots = [
        ("train_loss", "Train Loss"),
        ("val_loss", "Val Loss"),
        ("train_mae", "Train MAE"),
        ("val_mae", "Val MAE"),
    ]

    for ax, (column, title) in zip(axes.ravel(), plots):
        ax.plot(history_df["epoch"], history_df[column], marker="o", linewidth=2, markersize=3)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(column)
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("MTCNN + ResNet BMI Training Results", fontsize=16)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)


def find_last_cbam(model):
    last_cbam = None
    for module in model.modules():
        if isinstance(module, CBAM):
            last_cbam = module
    return last_cbam


def get_cbam_modules_by_resnet_layer(model):
    return get_attention_modules_by_resnet_layer(model, CBAM)


def get_eca_modules_by_resnet_layer(model):
    return get_attention_modules_by_resnet_layer(model, ECA)


def get_attention_modules_by_resnet_layer(model, module_type):
    layer_modules = {layer_name: [] for layer_name in ("layer1", "layer2", "layer3", "layer4")}
    for name, module in model.named_modules():
        if not isinstance(module, module_type):
            continue
        name_parts = name.split(".")
        for layer_name in layer_modules:
            if layer_name in name_parts:
                layer_modules[layer_name].append((name, module))
                break
    return {layer_name: modules for layer_name, modules in layer_modules.items() if modules}


def summarize_layer_attention(modules, attention_map_getter):
    attention_maps = []
    for _name, module in modules:
        attention_map = attention_map_getter(module)
        if attention_map is not None:
            attention_maps.append(attention_map.detach().cpu()[0, 0])

    if not attention_maps:
        return None

    target_size = attention_maps[-1].shape[-2:]
    resized_maps = [
        F.interpolate(attention_map[None, None].float(), size=target_size, mode="bilinear", align_corners=False)[0, 0]
        for attention_map in attention_maps
    ]
    return normalize_heatmap(torch.stack(resized_maps, dim=0).mean(dim=0).numpy())


def get_cbam_attention_map(module):
    return module.spatial_attention_map


def get_eca_attention_map(module):
    return module.attention_map


def save_cbam_feature_maps(model, samples, transform, output_dir, device):
    if not USE_CBAM:
        return

    save_attention_feature_maps(
        model=model,
        samples=samples,
        transform=transform,
        output_dir=output_dir,
        device=device,
        layer_modules=get_cbam_modules_by_resnet_layer(model),
        attention_map_getter=get_cbam_attention_map,
        attention_name="CBAM",
        vis_num_samples=CBAM_VIS_NUM_SAMPLES,
        output_filename="attention_visualizations.png",
    )


def save_eca_feature_maps(model, samples, transform, output_dir, device):
    if not USE_ECA:
        return

    save_attention_feature_maps(
        model=model,
        samples=samples,
        transform=transform,
        output_dir=output_dir,
        device=device,
        layer_modules=get_eca_modules_by_resnet_layer(model),
        attention_map_getter=get_eca_attention_map,
        attention_name="ECA",
        vis_num_samples=ECA_VIS_NUM_SAMPLES,
        output_filename="eca_attention_visualizations.png",
    )


def save_attention_feature_maps(
    model,
    samples,
    transform,
    output_dir,
    device,
    layer_modules,
    attention_map_getter,
    attention_name,
    vis_num_samples,
    output_filename,
):
    if not layer_modules:
        return

    sample_count = min(vis_num_samples, len(samples))
    if sample_count == 0:
        return

    selected_indices = random.Random(SEED).sample(range(len(samples)), sample_count)
    hook_data = {}

    def hook_fn(module, inputs, output):
        hook_data["feature"] = output
        output.register_hook(lambda grad: hook_data.__setitem__("gradient", grad))

    last_attention_module = list(layer_modules.values())[-1][-1][1]
    hook = last_attention_module.register_forward_hook(hook_fn)
    model.eval()

    layer_names = list(layer_modules.keys())
    column_count = 3 + len(layer_names)
    fig, axes = plt.subplots(sample_count, column_count, figsize=(4 * column_count, 4 * sample_count))
    if sample_count == 1:
        axes = np.expand_dims(axes, axis=0)

    try:
        for row, index in enumerate(selected_indices):
            image_path, bmi, face_box, geometry_features = unpack_sample(samples[index])
            image = Image.open(image_path).convert("RGB")
            input_tensor = transform(image).unsqueeze(0).to(device)
            geometry_tensor = torch.tensor(geometry_features, dtype=torch.float32).unsqueeze(0).to(device)

            hook_data.clear()
            model.zero_grad(set_to_none=True)
            prediction = model(input_tensor, geometry_tensor) if USE_GEOMETRY_FEATURES else model(input_tensor)
            prediction.backward()

            feature = hook_data["feature"].detach().cpu()[0]
            gradient = hook_data["gradient"].detach().cpu()[0]

            grad_cam = compute_grad_cam(feature, gradient)

            display_image = image.resize((IMG_SIZE, IMG_SIZE))
            display_mask = make_face_mask(image.size, face_box).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            mask_overlay = make_mask_overlay(display_image, display_mask)
            grad_cam_overlay = make_heatmap_overlay(display_image, grad_cam)

            axes[row, 0].imshow(display_image)
            axes[row, 0].set_title(f"Original | BMI {bmi:.2f}")
            axes[row, 0].axis("off")

            axes[row, 1].imshow(mask_overlay)
            axes[row, 1].set_title("Face mask")
            axes[row, 1].axis("off")

            for column_offset, layer_name in enumerate(layer_names, start=2):
                layer_attention = summarize_layer_attention(layer_modules[layer_name], attention_map_getter)
                if layer_attention is None:
                    axes[row, column_offset].imshow(display_image)
                else:
                    axes[row, column_offset].imshow(make_heatmap_overlay(display_image, layer_attention))
                axes[row, column_offset].set_title(f"{layer_name} {attention_name} attention")
                axes[row, column_offset].axis("off")

            axes[row, -1].imshow(grad_cam_overlay)
            axes[row, -1].set_title(f"Last {attention_name} Grad-CAM | Pred {prediction.item():.2f}")
            axes[row, -1].axis("off")
    finally:
        hook.remove()

    fig.suptitle(f"{attention_name} Attention by ResNet Layer and Last-Layer Grad-CAM", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_dir / output_filename, dpi=200)
    plt.close(fig)


def compute_grad_cam(feature, gradient):
    weights = gradient.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * feature).sum(dim=0)).numpy()
    return normalize_heatmap(cam)


def normalize_heatmap(heatmap):
    heatmap = heatmap - heatmap.min()
    max_value = heatmap.max()
    if max_value > 0:
        heatmap = heatmap / max_value
    return heatmap


def make_heatmap_overlay(image, heatmap):
    resized_heatmap = Image.fromarray(np.uint8(heatmap * 255)).resize(image.size, Image.BILINEAR)
    heatmap_array = np.asarray(resized_heatmap) / 255.0
    image_array = np.asarray(image).astype(np.float32) / 255.0
    color_map = plt.get_cmap("jet")(heatmap_array)[..., :3]
    overlay = image_array * 0.55 + color_map * 0.45
    return np.clip(overlay, 0, 1)


def make_mask_overlay(image, mask):
    image_array = np.asarray(image).astype(np.float32) / 255.0
    mask_array = np.asarray(mask).astype(np.float32) / 255.0
    red_overlay = np.zeros_like(image_array)
    red_overlay[..., 0] = 1.0
    alpha = mask_array[..., None] * 0.45
    return np.clip(image_array * (1 - alpha) + red_overlay * alpha, 0, 1)


def build_transforms():
    return FaceTransform(train=True), FaceTransform(train=False)


def main():
    seed_everything(SEED)

    if not torch.cuda.is_available() and not ALLOW_CPU:
        raise RuntimeError("CUDA is not available. Set ALLOW_CPU = True only if you intentionally want CPU training.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = create_run_dir()
    config = get_config(output_dir)
    save_json(output_dir / "config.json", config)
    train_transform, eval_transform = build_transforms()

    preprocessed_samples = load_preprocessed_samples(PREPROCESSED_CSV_PATH, PREPROCESSED_FACES_DIR)
    preprocessed_samples = attach_geometry_features(preprocessed_samples, GEOMETRY_FEATURE_CACHE_PATH)

    if STRATIFIED_BMI_SPLIT:
        train_indices, val_indices, test_indices = stratified_bmi_split(
            preprocessed_samples, VAL_RATIO, TEST_RATIO, SEED
        )
    else:
        train_indices, val_indices, test_indices = plain_random_split_indices(
            preprocessed_samples, VAL_RATIO, TEST_RATIO, SEED
        )

    preprocessed_samples, geometry_stats = normalize_geometry_features(
        preprocessed_samples, train_indices, output_dir=output_dir
    )

    train_dataset = FaceBMIDataset([preprocessed_samples[i] for i in train_indices], transform=train_transform)
    val_dataset = FaceBMIDataset([preprocessed_samples[i] for i in val_indices], transform=eval_transform)
    test_dataset = FaceBMIDataset([preprocessed_samples[i] for i in test_indices], transform=eval_transform)
    label_distribution = save_label_distribution(
        {
            "all": preprocessed_samples,
            "train": train_dataset.samples,
            "val": val_dataset.samples,
            "test": test_dataset.samples,
        },
        output_dir,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )

    model = build_model(MODEL_NAME, PRETRAINED).to(device)
    criterion = nn.MSELoss()
    optimizer = build_optimizer(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    last_path = output_dir / "last.pt"
    best_path = output_dir / "best.pt"
    best_alias_path = output_dir / "best.p"
    best_mae = float("inf")
    best_metrics = None
    epochs_without_improvement = 0
    early_stopped = False
    history = []

    print(f"Device: {device}")
    print(f"Preprocessed samples: {len(preprocessed_samples)}")
    print(f"Samples: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")
    print(
        "BMI labels: "
        f"mean={label_distribution['all']['mean']:.3f} "
        f"std={label_distribution['all']['std']:.3f} "
        f"min={label_distribution['all']['min']:.3f} "
        f"max={label_distribution['all']['max']:.3f}"
    )
    print(f"Checkpoints: {last_path}, {best_path}")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_bmi_loss, train_attention_loss, train_mae = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch
        )
        val_loss, val_mae = evaluate(model, val_loader, criterion, device, f"Epoch {epoch} val")
        scheduler.step()

        save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_mae, config, best_metrics)

        is_best = val_mae < best_mae - EARLY_STOPPING_MIN_DELTA
        if is_best:
            best_mae = val_mae
            epochs_without_improvement = 0
            best_metrics = {
                "best_epoch": epoch,
                "best_val_loss": val_loss,
                "best_val_mae": val_mae,
                "train_loss_at_best": train_loss,
                "train_bmi_loss_at_best": train_bmi_loss,
                "train_attention_loss_at_best": train_attention_loss,
                "train_mae_at_best": train_mae,
            }
            save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_mae, config, best_metrics)
            shutil.copyfile(best_path, best_alias_path)
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_bmi_loss": train_bmi_loss,
                "train_attention_loss": train_attention_loss,
                "train_mae": train_mae,
                "val_loss": val_loss,
                "val_mae": val_mae,
                "best_mae": best_mae,
                "epochs_without_improvement": epochs_without_improvement,
                "lr": scheduler.get_last_lr()[0],
            }
        )
        save_training_results(history, output_dir)

        gpu_usage = get_gpu_usage(device)
        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} train_bmi_loss={train_bmi_loss:.4f} "
            f"train_attn_loss={train_attention_loss:.4f} train_mae={train_mae:.4f} | "
            f"val_loss={val_loss:.4f} val_mae={val_mae:.4f} | "
            f"best_mae={best_mae:.4f} | "
            f"early_stop={epochs_without_improvement}/{EARLY_STOPPING_PATIENCE} | "
            f"{gpu_usage}"
        )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            early_stopped = True
            print(
                f"Early stopping at epoch {epoch:03d}: "
                f"validation MAE did not improve by at least {EARLY_STOPPING_MIN_DELTA:g} "
                f"for {EARLY_STOPPING_PATIENCE} consecutive epochs."
            )
            break

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    test_loss, test_mae = evaluate(model, test_loader, criterion, device, "Final test")
    test_group_metrics = evaluate_by_bmi_group(model, test_loader, device)
    save_json(output_dir / "test_bmi_group_metrics.json", test_group_metrics)
    history[-1]["test_loss"] = test_loss
    history[-1]["test_mae"] = test_mae
    save_training_results(history, output_dir)
    final_metrics = {
        "best_epoch": checkpoint["epoch"],
        "best_val_mae": checkpoint["best_mae"],
        "best_val_loss": (checkpoint.get("best_metrics") or {}).get("best_val_loss"),
        "test_loss": test_loss,
        "test_mae": test_mae,
        "test_bmi_group_metrics": test_group_metrics,
        "early_stopped": early_stopped,
        "stopped_epoch": history[-1]["epoch"],
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "early_stopping_min_delta": EARLY_STOPPING_MIN_DELTA,
        "final_epoch": history[-1]["epoch"],
        "final_train_loss": history[-1]["train_loss"],
        "final_train_bmi_loss": history[-1]["train_bmi_loss"],
        "final_train_attention_loss": history[-1]["train_attention_loss"],
        "final_train_mae": history[-1]["train_mae"],
        "final_val_loss": history[-1]["val_loss"],
        "final_val_mae": history[-1]["val_mae"],
    }
    training_summary = {
        "config": config,
        "dataset": {
            "total_samples": len(preprocessed_samples),
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "test_samples": len(test_dataset),
            "label_distribution": label_distribution,
            "geometry_stats": geometry_stats,
            "test_bmi_group_metrics": test_group_metrics,
        },
        "best_model_metrics": {
            **(checkpoint.get("best_metrics") or {}),
            "test_loss": test_loss,
            "test_mae": test_mae,
        },
        "performance": final_metrics,
    }
    save_json(output_dir / "final_metrics.json", final_metrics)
    save_json(output_dir / "training_summary.json", training_summary)
    save_cbam_feature_maps(model, test_dataset.samples, eval_transform, output_dir, device)
    save_eca_feature_maps(model, test_dataset.samples, eval_transform, output_dir, device)
    print(
        f"Final test with best.pt | "
        f"test_loss={test_loss:.4f} test_mae={test_mae:.4f} | "
        f"best_epoch={checkpoint['epoch']}"
    )


if __name__ == "__main__":
    main()
