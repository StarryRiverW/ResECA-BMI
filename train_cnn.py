import random
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from tqdm import tqdm


# =========================
# 训练配置
# =========================
# 原始 metadata.csv 路径
CSV_PATH = "data/orin_data/metadata.csv"
# 原始人脸图片所在目录
FACES_DIR = "data/orin_data/faces"
# 每次训练运行写入检查点、指标和可视化结果的根目录
RUNS_DIR = "runs"
# 创建带时间戳的运行输出目录时使用的前缀
EXPERIMENT_NAME = "bmi_cnn"

# 完整训练轮数。
EPOCHS = 300
# 早停轮数阈值
EARLY_STOPPING_PATIENCE = 50
# 一次改善所需的最小验证MAE下降幅度
EARLY_STOPPING_MIN_DELTA = 1e-4
# 训练、验证和测试DataLoader使用的 mini-batch 大小。
BATCH_SIZE = 32
# 图像缩放后输入网络的正方形边长
IMG_SIZE = 224
# AdamW 优化器的初始学习率
LEARNING_RATE = 1e-4
# AdamW 优化器的权重衰减系数
WEIGHT_DECAY = 1e-4
# 保留用于验证的数据比例
VAL_RATIO = 0.2
# 保留用于最终测试的数据比例
TEST_RATIO = 0.1
# 每个 DataLoader 使用的工作进程数
NUM_WORKERS = 16
# 用于数据划分和可复现初始化的随机种子
SEED = 42

# 保持 False 表示必须使用 CUDA；只有明确需要 CPU 训练时才设为 True。
ALLOW_CPU = False


class FaceBMIDataset(Dataset):
    def __init__(self, csv_path, faces_dir, transform=None):
        self.csv_path = Path(csv_path)
        self.faces_dir = Path(faces_dir)
        self.transform = transform

        df = pd.read_csv(self.csv_path, encoding="utf-8-sig")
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

            image_path = self._resolve_image_path(str(image_value))
            if image_path.exists():
                samples.append((image_path, float(bmi)))

        if not samples:
            raise ValueError("No valid image/BMI samples were found.")

        self.samples = samples

    def _resolve_image_path(self, value):
        normalized = Path(value.replace("\\", "/"))
        if normalized.is_absolute():
            return normalized
        if normalized.exists():
            return normalized
        return self.faces_dir / normalized.name

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, bmi = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        target = torch.tensor([bmi], dtype=torch.float32)
        return image, target


class BMIConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            self._conv_block(3, 32),
            self._conv_block(32, 64),
            self._conv_block(64, 128),
            self._conv_block(128, 256),
            self._conv_block(256, 512),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(64, 1),
        )

    @staticmethod
    def _conv_block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.regressor(x)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch):
    model.train()
    total_loss = 0.0
    total_mae = 0.0
    total_samples = 0

    progress = tqdm(loader, desc=f"Epoch {epoch} train", leave=False)
    for images, targets in progress:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            predictions = model(images)
            loss = criterion(predictions, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        mae = torch.abs(predictions.detach() - targets).sum().item()
        total_loss += loss.item() * batch_size
        total_mae += mae
        total_samples += batch_size

        progress.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            mae=f"{total_mae / total_samples:.4f}",
        )

    return total_loss / total_samples, total_mae / total_samples


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc):
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    total_samples = 0

    progress = tqdm(loader, desc=desc, leave=False)
    for images, targets in progress:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        predictions = model(images)
        loss = criterion(predictions, targets)

        batch_size = images.size(0)
        mae = torch.abs(predictions - targets).sum().item()
        total_loss += loss.item() * batch_size
        total_mae += mae
        total_samples += batch_size

        progress.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            mae=f"{total_mae / total_samples:.4f}",
        )

    return total_loss / total_samples, total_mae / total_samples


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


def get_config(output_dir):
    return {
        "csv_path": CSV_PATH,
        "faces_dir": FACES_DIR,
        "runs_dir": RUNS_DIR,
        "experiment_name": EXPERIMENT_NAME,
        "output_dir": str(output_dir),
        "epochs": EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "early_stopping_min_delta": EARLY_STOPPING_MIN_DELTA,
        "batch_size": BATCH_SIZE,
        "img_size": IMG_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "num_workers": NUM_WORKERS,
        "seed": SEED,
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
    labels = np.asarray([bmi for _image_path, bmi in samples], dtype=np.float32)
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
        for image_path, bmi in samples:
            rows.append({"split": split_name, "image_path": str(image_path), "bmi": bmi})
    pd.DataFrame(rows).to_csv(output_dir / "label_distribution.csv", index=False)

    all_samples = sample_groups.get("all")
    if all_samples is None:
        all_samples = [sample for samples in sample_groups.values() for sample in samples]
    all_labels = np.asarray([bmi for _image_path, bmi in all_samples], dtype=np.float32)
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
        [bmi for _image_path, bmi in sample_groups[name]]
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

    fig.suptitle("CNN BMI Training Results", fontsize=16)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)


def build_transforms():
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, eval_transform


def main():
    seed_everything(SEED)

    if not torch.cuda.is_available() and not ALLOW_CPU:
        raise RuntimeError("CUDA is not available. Set ALLOW_CPU = True only if you intentionally want CPU training.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = create_run_dir()
    config = get_config(output_dir)
    save_json(output_dir / "config.json", config)
    train_transform, eval_transform = build_transforms()

    full_dataset = FaceBMIDataset(CSV_PATH, FACES_DIR, transform=None)

    if VAL_RATIO + TEST_RATIO >= 1.0:
        raise ValueError("VAL_RATIO + TEST_RATIO must be less than 1.0.")

    val_size = max(1, int(len(full_dataset) * VAL_RATIO))
    test_size = max(1, int(len(full_dataset) * TEST_RATIO))
    train_size = len(full_dataset) - val_size - test_size
    if train_size < 1:
        raise ValueError("The dataset is too small for the configured train/val/test split.")

    train_subset, val_subset, test_subset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(SEED),
    )

    train_dataset = FaceBMIDataset(CSV_PATH, FACES_DIR, transform=train_transform)
    train_dataset.samples = [full_dataset.samples[i] for i in train_subset.indices]
    val_dataset = FaceBMIDataset(CSV_PATH, FACES_DIR, transform=eval_transform)
    val_dataset.samples = [full_dataset.samples[i] for i in val_subset.indices]
    test_dataset = FaceBMIDataset(CSV_PATH, FACES_DIR, transform=eval_transform)
    test_dataset.samples = [full_dataset.samples[i] for i in test_subset.indices]
    label_distribution = save_label_distribution(
        {
            "all": full_dataset.samples,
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

    model = BMIConvNet().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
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
    print(
        "BMI labels: "
        f"mean={label_distribution['all']['mean']:.3f} "
        f"std={label_distribution['all']['std']:.3f} "
        f"min={label_distribution['all']['min']:.3f} "
        f"max={label_distribution['all']['max']:.3f}"
    )
    print(f"Samples: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")
    print(f"Checkpoints: {last_path}, {best_path}")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_mae = train_one_epoch(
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
            f"train_loss={train_loss:.4f} train_mae={train_mae:.4f} | "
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
    history[-1]["test_loss"] = test_loss
    history[-1]["test_mae"] = test_mae
    save_training_results(history, output_dir)
    final_metrics = {
        "best_epoch": checkpoint["epoch"],
        "best_val_mae": checkpoint["best_mae"],
        "best_val_loss": (checkpoint.get("best_metrics") or {}).get("best_val_loss"),
        "test_loss": test_loss,
        "test_mae": test_mae,
        "early_stopped": early_stopped,
        "stopped_epoch": history[-1]["epoch"],
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "early_stopping_min_delta": EARLY_STOPPING_MIN_DELTA,
        "final_epoch": history[-1]["epoch"],
        "final_train_loss": history[-1]["train_loss"],
        "final_train_mae": history[-1]["train_mae"],
        "final_val_loss": history[-1]["val_loss"],
        "final_val_mae": history[-1]["val_mae"],
    }
    training_summary = {
        "config": config,
        "dataset": {
            "total_samples": len(full_dataset),
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "test_samples": len(test_dataset),
            "label_distribution": label_distribution,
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
    print(
        f"Final test with best.pt | "
        f"test_loss={test_loss:.4f} test_mae={test_mae:.4f} | "
        f"best_epoch={checkpoint['epoch']}"
    )


if __name__ == "__main__":
    main()
