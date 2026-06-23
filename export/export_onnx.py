"""Export the BMI regression network for Android/iOS inference runtimes."""

from pathlib import Path

import onnx
import torch

from bmi_core import IMG_SIZE, build_model


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "runs/ECA核大小修改为15,效果最好的一次,4.43/best.pt"
OUTPUT_DIR = ROOT / "mobile"
OUTPUT = OUTPUT_DIR / "bmi_resnet101_eca.onnx"


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError("best_inference.pt was not found. Run export_inference_model.py first.")

    try:
        checkpoint = torch.load(SOURCE, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(SOURCE, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("The inference checkpoint does not contain model weights.")

    model = build_model()
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    example = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        example,
        OUTPUT,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["bmi"],
    )
    exported = onnx.load(OUTPUT)
    onnx.checker.check_model(exported)
    print(f"Mobile BMI model: {OUTPUT}")
    print(f"Size: {OUTPUT.stat().st_size / 1024**2:.1f} MB")
    print("Input: image float32 [1, 3, 224, 224]")
    print("Output: bmi float32 [1, 1]")


if __name__ == "__main__":
    main()
