"""Remove training-only optimizer state from the supplied checkpoint."""

from pathlib import Path

import torch


SOURCE = Path(__file__).resolve().parent / "best.pt"
OUTPUT = Path(__file__).resolve().parent / "best_inference.pt"


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {SOURCE}")

    try:
        checkpoint = torch.load(SOURCE, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(SOURCE, map_location="cpu")

    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("best.pt does not contain a model state dictionary.")

    inference_checkpoint = {
        "model": checkpoint["model"],
        "config": {
            "model_name": "resnet101",
            "use_eca": True,
            "eca_kernel_size": 15,
            "img_size": 224,
        },
    }
    torch.save(inference_checkpoint, OUTPUT)
    source_mb = SOURCE.stat().st_size / 1024**2
    output_mb = OUTPUT.stat().st_size / 1024**2
    print(f"Inference checkpoint: {OUTPUT}")
    print(f"Size: {source_mb:.1f} MB -> {output_mb:.1f} MB")


if __name__ == "__main__":
    main()
