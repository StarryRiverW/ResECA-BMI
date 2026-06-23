# ResECA-BMI  

本项目基于ResNet+ECA实现人脸图像BMI预测。项目以公开社交平台数据为基础，构建包含一万余张人脸图像及对应BMI标签的数据集，并通过人脸检测、关键点校验等方法完成数据预处理。在模型设计方面，采用ResNet101作为特征提取主干网络，引入ECA注意力机制增强模型对脸部特征的关注能力，提高预测精度。实验结果表明，优化后的模型在测试集上取得了较好的BMI回归效果。项目最终完成Windows/Linux/Android端可视化界面开发，实现用户上传人脸照片后自动预测BMI值。

## 1. 环境构建
```bash
conda env create -f environment.yaml
conda activate BMI
```
## 2. 快速使用
每一个脚本的开头都定义了相关的全局变量，可以根据含义自行修改
+ 从公开社交平台获取数据集
### 2.1 数据集准备
```bash
cd ResECA_BMI
python scripts/scrape_progresspics.py
```
此时得到最原始的数据集，建议保存的形式为：
```text
data/orin_data
    ├── faces       # 图像文件夹
    ├── metadata.csv
    ├── rejected.csv
    └── summary.txt
```
+ 数据清洗
```bash
python scripts/extract_faces_mediappe.py
```
此时得到清洗之后的数据集，建议保存的形式为：
```text
data/mtcnn_data
 ├── mtcnn_faces  # 图像文件夹 
 └── mtcnn_faces_metadata.csv
```
+ 数据集分割
```bash
python scripts/split_data.py
```
### 2.2 模型训练
+ 使用纯CNN网络训练
```bash
python train_cnn.py
```
+ 使用纯ResNet网络训练
```bash
python train_resnet.py
```
+ 使用带CBAM/ECA注意力机制的ResNet网络训练
```bash
python train.py
```
+ 模型推理
  + 单张图片推理
  ```bash
  python infer_single.py
  ```
  + test测试集上推理  
  这里的测试集需要使用`split_data.py`分割得到的结果
  ```bash
  python infer_batch.py
  ```
### 2.3 模型部署
APP相关文件结构
```text
FaceBMI_APP
├─ pc/          PC 端 PySide6 + PyTorch 推理程序和 Windows 打包脚本
├─ android/     Android Studio 工程，包含 ONNX Runtime + ML Kit 移动端实现
├─ linux/       Linux 下运行和打包 PC 软件所需文件
├─ mobile/      移动端 ONNX 模型和导出说明
├─ model/       PC/Linux 推理使用的 best_inference.pt
├─ branding/    软件封面、图标 SVG 资源
└─ docs/        项目说明文档
```
#### (1) python脚本
先将best.pt放入`FaceBMI_APP/pc`中
```bash
python FaceBMI_APP/pc/bmi_app.py
```
#### (2) Windows端运行
进入 `pc/` 目录后，先把 `model/best_inference.pt` 复制到 `pc/` 目录，或保持脚本按实际路径调整模型位置
```bat
setup_pc.bat
run_pc.bat
```
生成 Windows 软件和安装包：
```bat
build_pc.bat
build_installer.bat
```
#### (3) Linux 端运行
把 `linux/` 目录复制到 Linux 系统后执行：
```bash
chmod +x setup_linux.sh run_linux.sh build_linux.sh
./setup_linux.sh
./run_linux.sh
```
生成 Linux 可执行软件：
```bash
./build_linux.sh
```
#### (4) Android 端运行
用 Android Studio 打开 `android/` 目录，等待 Gradle 同步完成后连接手机运行即可。
模型文件已放在：
```text
android/app/src/main/assets/bmi_resnet101_eca.onnx
```
生成 APK：
```text
Build -> Build App Bundle(s) / APK(s) -> Build APK(s)
```