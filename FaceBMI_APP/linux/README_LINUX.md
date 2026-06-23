# FaceBMI Linux 构建包

此文件夹已经包含 Linux 运行和打包所需的源码及纯推理模型。请复制整个文件夹到
Linux，不要遗漏 `best_inference.pt`。

## 1. 安装系统依赖

以下命令适用于 Ubuntu 22.04/24.04：

```bash
sudo apt update
sudo apt install -y python3 python3-venv libgl1 libegl1 libxkbcommon-x11-0 libxcb-cursor0
```

其他发行版需要安装对应的 Python 3、Qt/XCB、OpenGL/EGL 运行库。

## 2. 创建环境并运行

```bash
cd linux_build_package
chmod +x setup_linux.sh run_linux.sh build_linux.sh
./setup_linux.sh
./run_linux.sh
```

`setup_linux.sh` 使用 CPU 版 PyTorch，目标电脑不需要 NVIDIA 显卡。

## 3. 生成 Linux 软件

```bash
./build_linux.sh
./release/FaceBMI-linux/FaceBMI
```

发布时复制整个 `release/FaceBMI-linux` 文件夹，不能只复制其中的 `FaceBMI` 文件。
目标电脑无需安装 Python，但仍需要常见的 Linux 图形系统库。

## 兼容性

PyInstaller 不是跨平台编译器，必须在 Linux 内运行 `build_linux.sh`。构建产物依赖构建
系统的 glibc；为了支持较老的 Linux 发行版，应在计划支持的最老发行版上构建。
