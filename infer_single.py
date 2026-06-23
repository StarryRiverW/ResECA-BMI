import os
import time
from pathlib import Path
from tempfile import gettempdir

import torch
from PIL import Image

os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "matplotlib"))

import train as training


# =========================
# 推理配置
# =========================
# 模型路径
CHECKPOINT_PATH = Path("runs/ECA核大小修改为15,效果最好的一次,4.43/best.pt")
# 需要预测BMI的单张人脸图片路径
IMAGE_PATH = Path("test.jpg")
# 推理设备；可选 "cuda" 或 "cpu"
DEVICE = "cuda"


def load_checkpoint(checkpoint_path, device):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location=device, weights_only=False)


def apply_checkpoint_config(config):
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

def build_model_from_checkpoint(checkpoint, device):
    config = checkpoint.get("config", {})
    apply_checkpoint_config(config)

    model = training.build_model(training.MODEL_NAME, pretrained=False)
    state_dict = checkpoint.get("model", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, config


def load_image_tensor(image_path, device):
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    image = Image.open(image_path).convert("RGB")
    transform = training.FaceTransform(train=False)
    image_tensor = transform(image).unsqueeze(0).to(device)
    return image_tensor


@torch.no_grad()
def predict_bmi(model, image_tensor):
    if image_tensor.device.type == "cuda":
        torch.cuda.synchronize(image_tensor.device)
    start_time = time.perf_counter()
    prediction = model(image_tensor)
    if image_tensor.device.type == "cuda":
        torch.cuda.synchronize(image_tensor.device)
    inference_time = time.perf_counter() - start_time
    return float(prediction.squeeze().detach().cpu().item()), inference_time


def main():
    device = torch.device(DEVICE)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("DEVICE must be either 'cpu' or 'cuda'.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available.")

    checkpoint = load_checkpoint(CHECKPOINT_PATH, device)
    model, config = build_model_from_checkpoint(checkpoint, device)
    image_tensor = load_image_tensor(IMAGE_PATH, device)
    bmi, inference_time = predict_bmi(model, image_tensor)

    print(f"checkpoint: {CHECKPOINT_PATH}")
    print(f"image: {IMAGE_PATH}")
    print(f"model_name: {config.get('model_name', training.MODEL_NAME)}")
    print(f"predicted_bmi: {bmi:.4f}")
    print(f"inference_time: {inference_time * 1000:.2f} ms ({inference_time:.6f} s)")


if __name__ == "__main__":
    main()
