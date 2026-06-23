# FaceBMI PC 端

## 功能

- 点击选择或拖放 JPG、PNG、BMP、WEBP 图片
- 自动处理 EXIF 方向并转换为 RGB
- MTCNN 检测全部人脸，选择置信度最高者，最低置信度为 0.90
- 检测框增加 15% margin，以人脸中心扩展为正方形并优先使用原图上下文，不足部分 padding，再缩放到 224 x 224
- 严格执行 RGB tensor、`[1, 3, 224, 224]`、`[0, 1]` 与 ImageNet 标准化
- 后台线程加载和推理，避免大模型阻塞 UI
- 展示检测框、裁剪图、BMI、区间、置信度、检测数量、耗时和设备

## 安装与启动

必须使用 64 位 Python 3.10 或 3.11，不要使用 Python 3.13。最简单的方式是先安装
Python 3.11，然后双击 `setup_pc.bat`。脚本会创建独立的 `.venv`、安装依赖并启动程序。

以后运行只需双击 `run_pc.bat`。

也可以在本目录打开 PowerShell 手动安装：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python bmi_app.py
```

程序会自动优先使用 CUDA，没有可用 CUDA 时回退到 CPU。
CPU 可以运行，但首次加载和单张推理会明显慢于 GPU。

## 处理流程

1. PIL 读取原图、纠正 EXIF 方向并 `convert("RGB")`。
2. MTCNN 使用 `keep_all=True` 检测人脸。
3. 选择置信度最高的人脸，置信度低于 0.90 时终止。
4. 检测框按宽、高分别向四周扩展 15%，并限制在原图范围内。
5. 以人脸中心生成正方形区域，优先扩展原图中的真实内容；图片边缘不足时使用 ImageNet mean 对应的 RGB `(124, 116, 104)` 补边，再等比例缩放到 224 x 224。
6. `ToTensor()` 得到 RGB `[0, 1]` tensor。
7. 使用 ImageNet mean/std 标准化并增加 batch 维度。
8. ResNet101-ECA 推理，直接读取 BMI 标量。

`final_data/faces/*.png` 是 attention supervision 使用的黑白人脸 mask 标签，不是 BMI 模型的
RGB 输入图片，不能拿来预测。训练输入应使用 CSV 中 `source_clean_face_image_path` 指向的彩色人脸图。

若希望正式使用“等比例 Padding”且保持精度，训练和验证的数据处理也必须改用与
`letterbox_image()` 完全相同的缩放、padding、ToTensor 和 ImageNet 标准化，然后重新训练或微调模型。

## 移动端准备

推理与 UI 已分离在 `bmi_core.py` 和 `bmi_app.py`。移动端阶段仍需完成两部分：

- 将 BMI 网络导出为 ONNX、TorchScript 或目标平台格式，并进行体积/延迟优化；
- 选用移动端人脸检测器，保持最高置信度、15% margin、224 RGB 和相同标准化契约。

当前 `best.pt` 包含训练优化器状态，约 487 MB，不应直接放入手机应用。后续导出仅推理权重后，
还应评估 ResNet101 的量化或蒸馏方案。

## Linux

Linux 版本必须在 Linux 系统中构建，不能直接使用 Windows 的 EXE。在 Ubuntu 等系统中运行：

```bash
chmod +x setup_linux.sh run_linux.sh build_linux.sh
./setup_linux.sh
./run_linux.sh
```

生成无需 Python 环境的 Linux 目录版：

```bash
./build_linux.sh
./release/FaceBMI-linux/FaceBMI
```

PyInstaller 产物依赖构建系统的 glibc。需要兼容较老发行版时，应在计划支持的最老 Linux
发行版上构建。

## Android 与 iOS

运行 `export_mobile_onnx.bat` 可生成 BMI 网络：

```text
mobile\bmi_resnet101_eca.onnx
```

完整移动端流程和约束见 `MOBILE_DEPLOYMENT.md`。ONNX 只包含 BMI 网络，MTCNN 仍需独立移动化；
Android 应使用 Kotlin/Java 和移动推理运行时，iOS 应使用 Swift/SwiftUI，并在 macOS/Xcode 中构建。

## 生成 Windows 软件

先确保 `setup_pc.bat` 已成功运行，然后双击 `build_pc.bat`。打包完成后，软件位于：

```text
release\FaceBMI\FaceBMI.exe
```

发布时必须保留并复制整个 `release\FaceBMI` 文件夹。它是无需安装 Python 的绿色软件目录；
不要只复制 `FaceBMI.exe`。首次打包需要下载 PyInstaller，构建时间和最终体积都比较大。
构建脚本会先生成 `best_inference.pt`，自动移除优化器等训练状态，以减少约 300 MB 的发布体积。

如需标准安装向导，可安装 Inno Setup 6，再双击 `build_installer.bat`。生成结果位于：

```text
release\installer\FaceBMI-Setup-1.0.0-x64.exe
```

由于当前模型和 PyTorch 本身较大，PC 发布目录可能超过 1 GB。这与手机端包无关；移动端仍需单独导出、量化模型并使用原生移动端推理运行时。
