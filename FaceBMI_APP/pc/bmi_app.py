"""PySide6 desktop application for face-based BMI estimation."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPushButton, QSizePolicy, QSpacerItem,
    QVBoxLayout, QWidget,
)

from bmi_core import BMIInferenceEngine


# PyInstaller stores bundled data under _MEIPASS. Source runs use this file's folder.
APP_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
MODEL_PATH = APP_DIR / "best_inference.pt"
if not MODEL_PATH.is_file():
    MODEL_PATH = APP_DIR / "best.pt"
IMAGE_FILTER = "图片 (*.jpg *.jpeg *.png *.bmp *.webp);;所有文件 (*)"


class ImagePanel(QFrame):
    def __init__(self, title: str, hint: str = "") -> None:
        super().__init__()
        self.setObjectName("imagePanel")
        self.setMinimumSize(300, 280)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(10)
        heading = QLabel(title)
        heading.setObjectName("panelTitle")
        self.image = QLabel(hint)
        self.image.setObjectName("imagePreview")
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setMinimumSize(260, 220)
        self.image.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._pixmap: QPixmap | None = None
        layout.addWidget(heading)
        layout.addWidget(self.image, 1)

    def set_bytes(self, data: bytes) -> None:
        pixmap = QPixmap()
        pixmap.loadFromData(data)
        self._pixmap = pixmap
        self._refresh()

    def clear(self, hint: str = "等待图片") -> None:
        self._pixmap = None
        self.image.setPixmap(QPixmap())
        self.image.setText(hint)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._pixmap and not self._pixmap.isNull():
            self.image.setText("")
            self.image.setPixmap(
                self._pixmap.scaled(
                    self.image.size(), Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )


class InferenceWorker(QObject):
    ready = Signal(str)
    result = Signal(dict)
    failed = Signal(str)
    initialization_failed = Signal(str)

    def __init__(self, model_path: Path) -> None:
        super().__init__()
        self.model_path = model_path
        self.engine: BMIInferenceEngine | None = None

    @Slot()
    def initialize(self) -> None:
        try:
            self.engine = BMIInferenceEngine(self.model_path)
            self.ready.emit(self.engine.device_label)
        except Exception as exc:
            self.initialization_failed.emit(f"模型初始化失败：{exc}")

    @Slot(str)
    def predict(self, path: str) -> None:
        try:
            if self.engine is None:
                raise RuntimeError("模型尚未准备好。")
            self.result.emit(self.engine.predict(path))
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    predict_requested = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("FaceBMI · 人脸 BMI 智能评估")
        self.setMinimumSize(980, 680)
        self.resize(1180, 780)
        self.setAcceptDrops(True)
        self._busy = True
        self._initialized = False
        self._build_ui()
        self._apply_style()
        self._start_worker()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        page = QVBoxLayout(root)
        page.setContentsMargins(34, 28, 34, 26)
        page.setSpacing(20)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("FaceBMI")
        title.setObjectName("appTitle")
        subtitle = QLabel("基于 MTCNN 与 ResNet101-ECA 的人脸 BMI 评估")
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addItem(QSpacerItem(20, 10, QSizePolicy.Policy.Expanding))
        self.device_badge = QLabel("正在加载模型…")
        self.device_badge.setObjectName("badge")
        header.addWidget(self.device_badge)
        page.addLayout(header)

        content = QGridLayout()
        content.setHorizontalSpacing(18)
        content.setVerticalSpacing(18)
        self.original_panel = ImagePanel("原始图片 / 人脸检测", "拖放照片到窗口\n或点击下方选择图片")
        self.face_panel = ImagePanel("等比例缩放 / 居中 Padding", "检测后显示模型实际使用的 224 × 224 图片")
        content.addWidget(self.original_panel, 0, 0)
        content.addWidget(self.face_panel, 0, 1)

        result_card = QFrame()
        result_card.setObjectName("resultCard")
        result_layout = QVBoxLayout(result_card)
        result_layout.setContentsMargins(24, 20, 24, 20)
        result_layout.setSpacing(8)
        result_title = QLabel("预测结果")
        result_title.setObjectName("panelTitle")
        self.bmi_value = QLabel("--")
        self.bmi_value.setObjectName("bmiValue")
        self.category = QLabel("等待分析")
        self.category.setObjectName("category")
        self.details = QLabel("人脸置信度  --    ·    推理耗时  --    ·    张量  [1, 3, 224, 224]")
        self.details.setObjectName("details")
        result_layout.addWidget(result_title)
        result_layout.addWidget(self.bmi_value)
        result_layout.addWidget(self.category)
        result_layout.addStretch()
        result_layout.addWidget(self.details)
        content.addWidget(result_card, 1, 0, 1, 2)
        content.setRowStretch(0, 1)
        page.addLayout(content, 1)

        actions = QHBoxLayout()
        self.status = QLabel("正在初始化推理引擎，请稍候…")
        self.status.setObjectName("status")
        actions.addWidget(self.status, 1)
        self.clear_button = QPushButton("清空")
        self.clear_button.setObjectName("secondaryButton")
        self.clear_button.clicked.connect(self.clear_result)
        self.open_button = QPushButton("选择图片并预测")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self.choose_image)
        actions.addWidget(self.clear_button)
        actions.addWidget(self.open_button)
        page.addLayout(actions)

        note = QLabel("结果仅供课程研究与技术演示，不作为医疗诊断或健康建议。")
        note.setObjectName("note")
        note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        page.addWidget(note)

    def _start_worker(self) -> None:
        self.thread = QThread(self)
        self.worker = InferenceWorker(MODEL_PATH)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.initialize)
        self.predict_requested.connect(self.worker.predict)
        self.worker.ready.connect(self.on_ready)
        self.worker.result.connect(self.on_result)
        self.worker.failed.connect(self.on_failed)
        self.worker.initialization_failed.connect(self.on_initialization_failed)
        self.thread.start()

    @Slot(str)
    def on_ready(self, device: str) -> None:
        self._initialized = True
        self._busy = False
        self.open_button.setEnabled(True)
        self.device_badge.setText(f"推理设备 · {device}")
        self.status.setText("模型已就绪，可选择或拖入一张人脸照片。")

    def choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择人脸图片", str(Path.home()), IMAGE_FILTER)
        if path:
            self.start_prediction(path)

    def start_prediction(self, path: str) -> None:
        if self._busy:
            return
        suffix = Path(path).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            QMessageBox.warning(self, "文件格式不支持", "请选择 JPG、PNG、BMP 或 WEBP 图片。")
            return
        self._busy = True
        self.open_button.setEnabled(False)
        self.open_button.setText("正在分析…")
        self.status.setText(f"正在检测并分析：{Path(path).name}")
        self.bmi_value.setText("…")
        self.category.setText("MTCNN 人脸检测中")
        self.predict_requested.emit(path)

    @Slot(dict)
    def on_result(self, result: dict) -> None:
        self._set_idle()
        self.original_panel.set_bytes(result["annotated_png"])
        self.face_panel.set_bytes(result["face_png"])
        self.bmi_value.setText(f'{result["bmi"]:.2f}')
        self.category.setText(result["category"])
        self.category.setStyleSheet(
            f'color: {result["color"]}; background: {result["color"]}20; '
            f'border: 1px solid {result["color"]}55;'
        )
        self.details.setText(
            f'人脸置信度 {result["confidence"]:.1%}    ·    '
            f'检测到 {result["face_count"]} 张脸（已选最高置信度）    ·    '
            f'推理耗时 {result["elapsed_ms"]:.0f} ms    ·    张量 [1, 3, 224, 224]'
        )
        self.status.setText("分析完成。人脸已等比例缩放，优先使用原图内容补足正方形区域。")

    @Slot(str)
    def on_failed(self, message: str) -> None:
        self._set_idle()
        self.bmi_value.setText("--")
        self.category.setText("分析失败")
        self.category.setStyleSheet("")
        self.status.setText(message)
        QMessageBox.warning(self, "无法完成分析", message)

    @Slot(str)
    def on_initialization_failed(self, message: str) -> None:
        self._busy = False
        self._initialized = False
        self.open_button.setEnabled(False)
        self.device_badge.setText("模型不可用")
        self.status.setText(message)
        QMessageBox.critical(self, "启动失败", message)

    def _set_idle(self) -> None:
        self._busy = False
        self.open_button.setEnabled(True)
        self.open_button.setText("选择图片并预测")

    def clear_result(self) -> None:
        if self._busy or not self._initialized:
            return
        self.original_panel.clear("拖放照片到窗口\n或点击下方选择图片")
        self.face_panel.clear("检测后显示模型实际使用的 224 × 224 图片")
        self.bmi_value.setText("--")
        self.category.setText("等待分析")
        self.category.setStyleSheet("")
        self.details.setText("人脸置信度  --    ·    推理耗时  --    ·    张量  [1, 3, 224, 224]")
        self.status.setText("模型已就绪，可选择或拖入一张人脸照片。")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if not self._busy and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if urls:
            self.start_prediction(urls[0].toLocalFile())
            event.acceptProposedAction()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.thread.quit()
        # Model loading cannot be cancelled safely midway; wait for its slot to return.
        self.thread.wait()
        event.accept()

    def _apply_style(self) -> None:
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #0d1321; color: #e8edf5; font-family: "Microsoft YaHei UI"; font-size: 14px; }
            #appTitle { font-size: 34px; font-weight: 800; color: #f6f8fc; }
            #subtitle, #details, #status { color: #99a7ba; }
            #badge { color: #65dfb0; background: #132d2a; border: 1px solid #245e50; border-radius: 15px; padding: 7px 13px; }
            #imagePanel, #resultCard { background: #141d2e; border: 1px solid #25324a; border-radius: 14px; }
            #panelTitle { color: #c8d2e2; font-size: 15px; font-weight: 700; }
            #imagePreview { color: #718097; background: #0f1726; border: 1px dashed #33415c; border-radius: 10px; }
            #resultCard { min-height: 145px; }
            #bmiValue { color: #f6f8fc; font-size: 48px; font-weight: 800; }
            #category { color: #aab6c8; font-size: 15px; font-weight: 700; padding: 5px 12px; border-radius: 10px; }
            QPushButton { background: #35c999; color: #071512; border: 0; border-radius: 9px; padding: 11px 20px; font-weight: 700; }
            QPushButton:hover { background: #48dab0; }
            QPushButton:disabled { background: #27384a; color: #758398; }
            #secondaryButton { background: #202c40; color: #c8d2e2; border: 1px solid #33415c; }
            #secondaryButton:hover { background: #293950; }
            #note { color: #65738a; font-size: 12px; }
        """)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("FaceBMI")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
