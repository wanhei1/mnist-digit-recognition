"""
MNIST手写数字识别图形用户界面

这个模块实现了一个完整的PyQt5图形用户界面，提供以下功能：
1. 手写数字绘制画板
2. 实时数字识别
3. 模型切换功能
4. 图像预处理预览
5. 置信度显示
6. 中文界面支持

主要组件：
- DrawingCanvas: 绘制画板组件
- ImagePreviewCanvas: 图像预览组件
- DigitRecognitionApp: 主应用程序窗口

技术特点：
- 支持多种机器学习模型（SVM、MLP、KNN）
- 自动图像预处理和标准化
- 实时预测结果显示
- 用户友好的中文界面
- 画笔大小调节功能


"""

# 手写数字识别画板应用 - PyQt版本 (中文字体修复版)
import sys
import numpy as np
import joblib
import os
import warnings
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QComboBox,
    QTextEdit,
    QMessageBox,
    QSlider,
    QGroupBox,
)
from PyQt5.QtGui import QPainter, QPen, QPixmap, QFont
from PyQt5.QtCore import Qt, QPoint
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.font_manager as fm

# 导入MLPWithProgress类以支持模型加载
try:
    from train_high_res_model import MLPWithProgress
except ImportError:
    # 如果导入失败，创建一个占位符类
    class MLPWithProgress:
        pass


# 设置中文字体支持
def setup_chinese_font():
    """设置matplotlib中文字体支持"""
    try:
        # 抑制字体相关警告
        warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
        warnings.filterwarnings("ignore", message=".*Glyph.*")
        warnings.filterwarnings("ignore", message=".*font.*")

        # 寻找系统中可用的中文字体
        chinese_fonts = [
            "SimHei",  # 黑体
            "Microsoft YaHei",  # 微软雅黑
            "SimSun",  # 宋体
            "KaiTi",  # 楷体
            "FangSong",  # 仿宋
            "STHeiti",  # 华文黑体
            "STKaiti",  # 华文楷体
            "STSong",  # 华文宋体
            "NSimSun",  # 新宋体
            "WenQuanYi Micro Hei",  # 文泉驿微米黑
            "DejaVu Sans",  # 备选字体
        ]

        # 获取系统字体列表
        available_fonts = [f.name for f in fm.fontManager.ttflist]

        # 寻找第一个可用的中文字体
        selected_font = None
        for font in chinese_fonts:
            if font in available_fonts:
                selected_font = font
                break

        if selected_font:
            plt.rcParams["font.sans-serif"] = [selected_font]
            plt.rcParams["axes.unicode_minus"] = False
            print(f"已设置中文字体: {selected_font}")
        else:
            # 如果没有找到中文字体，使用默认字体但关闭Unicode减号
            plt.rcParams["axes.unicode_minus"] = False
            print("未找到中文字体，使用默认字体显示")

    except Exception as e:
        print(f"设置中文字体时出错: {e}")
        # 即使出错也要设置unicode_minus为False
        plt.rcParams["axes.unicode_minus"] = False


# 初始化中文字体
setup_chinese_font()


class DrawingCanvas(QWidget):
    """
    绘图画布组件

    提供手写数字绘制功能的自定义QWidget。
    支持鼠标绘制、画笔大小调节、清空画布等功能。

    主要特性：
    - 280×280像素的绘制区域
    - 可调节画笔大小
    - 黑色笔迹，白色背景
    - 平滑的绘制体验
    """

    def __init__(self, canvas_width=280, canvas_height=280):
        """
        初始化绘图画布

        Args:
            canvas_width (int): 画布宽度，默认280像素
            canvas_height (int): 画布高度，默认280像素
        """
        super().__init__()
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height

        # 创建绘图缓冲区
        self.image = QPixmap(canvas_width, canvas_height)
        self.image.fill(Qt.GlobalColor.white)  # 白色背景

        # 绘制状态变量
        self.drawing = False  # 是否正在绘制
        self.brush_size = 15  # 画笔大小
        self.last_point = QPoint()  # 上一个绘制点

        # 设置组件属性
        self.setFixedSize(canvas_width, canvas_height)
        self.setStyleSheet("border: 2px solid black;")

    def set_brush_size(self, size):
        """
        设置画笔大小

        Args:
            size (int): 画笔大小（像素）
        """
        self.brush_size = size

    def mousePressEvent(self, event):
        """
        鼠标按下事件处理

        当用户按下鼠标左键时开始绘制
        """
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = True
            self.last_point = event.pos()

    def mouseMoveEvent(self, event):
        """
        鼠标移动事件处理

        当用户拖动鼠标时绘制连续的线条
        """
        if event.buttons() & Qt.MouseButton.LeftButton and self.drawing:
            painter = QPainter(self.image)
            painter.setPen(
                QPen(
                    Qt.GlobalColor.black,
                    self.brush_size,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.drawLine(self.last_point, event.pos())
            self.last_point = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        """
        鼠标释放事件处理

        当用户释放鼠标左键时停止绘制
        """
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = False

    def paintEvent(self, event):
        """
        绘制事件处理

        将缓冲区中的图像绘制到组件上
        """
        canvas_painter = QPainter(self)
        canvas_painter.drawPixmap(self.rect(), self.image, self.image.rect())

    def clear_canvas(self):
        """
        清空画布

        将画布重新填充为白色背景
        """
        self.image.fill(Qt.GlobalColor.white)
        self.update()

    def get_image_array(self):
        """
        获取画布图像的numpy数组

        将QPixmap转换为numpy数组，供机器学习模型使用

        Returns:
            ndarray: 灰度图像数组，形状为(height, width)
        """
        # 将QPixmap转换为QImage
        qimage = self.image.toImage()
        width = qimage.width()
        height = qimage.height()

        # 尝试获取图像数据
        ptr = qimage.bits()
        if ptr is not None:
            ptr.setsize(qimage.byteCount())
            arr = np.array(ptr).reshape(height, width, 4)  # RGBA格式
        else:
            # 如果无法获取bits，创建空数组
            arr = np.zeros((height, width, 4), dtype=np.uint8)

        # 转换为灰度图（只取R通道，因为是黑白图像）
        gray_arr = arr[:, :, 0]

        return gray_arr


class ResultDisplayCanvas(FigureCanvas):
    """
    结果显示画布 - 支持中文字体

    使用matplotlib的FigureCanvas创建的图像显示组件。
    主要用于显示预处理后的28×28像素图像。

    特性：
    - 支持中文字体显示
    - 灰度图像显示
    - 自动调整图像大小
    - 清晰的标题显示
    """

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        """
        初始化结果显示画布

        Args:
            parent: 父组件
            width (int): 画布宽度（英寸）
            height (int): 画布高度（英寸）
            dpi (int): 分辨率（每英寸点数）
        """
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)

        # 创建子图
        self.axes = self.fig.add_subplot(111)
        self.axes.set_title("预处理后的图像 (28x28)")
        self.axes.axis("off")  # 隐藏坐标轴

    def display_processed_image(self, image_28x28):
        """
        显示预处理后的28×28图像

        Args:
            image_28x28 (ndarray): 28×28像素的灰度图像
        """
        try:
            self.axes.clear()
            self.axes.imshow(image_28x28, cmap="gray")

            # 尝试设置中文标题，如果失败则使用英文
            try:
                self.axes.set_title("预处理后的图像 (28x28)")
            except Exception as e:
                print(f"设置中文标题失败: {e}")
                self.axes.set_title("Preprocessed Image (28x28)")

            self.axes.axis("off")
            self.draw()
        except Exception as e:
            print(f"显示图像时出错: {e}")


class DigitRecognitionApp(QMainWindow):
    """
    手写数字识别主应用程序

    这是整个GUI应用的主窗口类，集成了所有功能组件：
    - 绘制画板
    - 模型选择和加载
    - 实时预测显示
    - 图像预处理预览
    - 用户界面控制

    主要特性：
    - 支持多种ML模型（SVM、MLP、KNN）
    - 实时数字识别
    - 画笔大小调节
    - 中文界面支持
    - 预处理结果可视化
    """

    def __init__(self):
        """
        初始化主应用程序

        设置窗口属性、创建UI组件、加载默认模型
        """
        super().__init__()
        self.model_data = None  # 当前加载的模型数据
        self.init_ui()  # 初始化用户界面
        self.load_default_model()  # 加载默认模型

    def init_ui(self):
        """
        初始化用户界面

        创建和布局所有UI组件：
        - 绘制画板
        - 控制按钮
        - 模型选择器
        - 结果显示区域
        """
        self.setWindowTitle("手写数字识别器 - PyQt版")
        self.setGeometry(100, 100, 1000, 700)

        # 设置应用程序字体
        try:
            # 尝试设置中文字体，按优先级顺序
            font = QFont("Microsoft YaHei", 9)  # 微软雅黑
            if not font.exactMatch():
                font = QFont("SimHei", 9)  # 黑体
            if not font.exactMatch():
                font = QFont("SimSun", 9)  # 宋体
            self.setFont(font)
        except Exception as e:
            print(f"设置字体失败: {e}")
            pass

        # 创建中央窗口
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局（水平分布）
        main_layout = QHBoxLayout(central_widget)

        # 左侧面板：绘制和控制区域
        left_panel = self.create_left_panel()
        main_layout.addWidget(left_panel)

        # 右侧面板：预测结果和图像预览
        right_panel = self.create_right_panel()
        main_layout.addWidget(right_panel)

    def create_left_panel(self):
        """创建左侧绘图面板"""
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)

        # 标题
        title_label = QLabel("手写数字画板")
        title_label.setFont(QFont("Microsoft YaHei", 16, QFont.Weight.Bold))
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(title_label)

        # 画布
        self.canvas = DrawingCanvas(280, 280)
        left_layout.addWidget(self.canvas)

        # 画笔大小控制
        brush_group = QGroupBox("画笔设置")
        brush_layout = QVBoxLayout(brush_group)

        brush_label = QLabel("画笔大小:")
        brush_layout.addWidget(brush_label)

        self.brush_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_slider.setMinimum(5)
        self.brush_slider.setMaximum(30)
        self.brush_slider.setValue(15)
        self.brush_slider.valueChanged.connect(self.change_brush_size)
        brush_layout.addWidget(self.brush_slider)

        self.brush_size_label = QLabel("15 像素")
        self.brush_size_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brush_layout.addWidget(self.brush_size_label)

        left_layout.addWidget(brush_group)

        # 按钮组
        button_layout = QHBoxLayout()

        self.clear_btn = QPushButton("清空画布")
        self.clear_btn.clicked.connect(self.clear_canvas)
        button_layout.addWidget(self.clear_btn)

        self.recognize_btn = QPushButton("识别数字")
        self.recognize_btn.clicked.connect(self.recognize_digit)
        self.recognize_btn.setStyleSheet(
            "background-color: #4CAF50; color: white; font-weight: bold;"
        )
        button_layout.addWidget(self.recognize_btn)

        left_layout.addLayout(button_layout)

        return left_widget

    def create_right_panel(self):
        """创建右侧结果面板"""
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)

        # 模型选择
        model_group = QGroupBox("模型设置")
        model_layout = QVBoxLayout(model_group)

        model_label = QLabel("选择模型:")
        model_layout.addWidget(model_label)

        self.model_combo = QComboBox()
        self.model_combo.addItems(["SVM模型", "MLP模型", "KNN模型"])
        self.model_combo.currentTextChanged.connect(self.change_model)
        model_layout.addWidget(self.model_combo)

        self.model_info_label = QLabel("当前模型: 未加载")
        model_layout.addWidget(self.model_info_label)

        right_layout.addWidget(model_group)

        # 识别结果
        result_group = QGroupBox("识别结果")
        result_layout = QVBoxLayout(result_group)

        self.result_label = QLabel("预测结果: --")
        self.result_label.setFont(QFont("Microsoft YaHei", 20, QFont.Weight.Bold))
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setStyleSheet(
            "color: blue; border: 2px solid blue; padding: 10px;"
        )
        result_layout.addWidget(self.result_label)

        self.confidence_label = QLabel("置信度: --")
        self.confidence_label.setFont(QFont("Microsoft YaHei", 12))
        self.confidence_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_layout.addWidget(self.confidence_label)

        right_layout.addWidget(result_group)

        # 预处理图像显示
        preview_group = QGroupBox("预处理预览")
        preview_layout = QVBoxLayout(preview_group)

        self.result_canvas = ResultDisplayCanvas(self, width=4, height=3, dpi=80)
        preview_layout.addWidget(self.result_canvas)

        right_layout.addWidget(preview_group)

        # 详细信息
        info_group = QGroupBox("详细信息")
        info_layout = QVBoxLayout(info_group)

        self.info_text = QTextEdit()
        self.info_text.setMaximumHeight(120)
        self.info_text.setPlainText("等待识别...")
        info_layout.addWidget(self.info_text)

        right_layout.addWidget(info_group)

        return right_widget

    def change_brush_size(self, value):
        """改变画笔大小"""
        self.canvas.set_brush_size(value)
        self.brush_size_label.setText(f"{value} 像素")

    def clear_canvas(self):
        """
        清空画布

        重置所有显示内容：
        - 清空绘制画板
        - 重置预测结果
        - 清空预览图像
        - 更新状态信息
        """
        self.canvas.clear_canvas()
        self.result_label.setText("预测结果: --")
        self.confidence_label.setText("置信度: --")
        self.info_text.setPlainText("画布已清空，等待绘制...")

        # 清空预览图像
        self.result_canvas.axes.clear()
        try:
            self.result_canvas.axes.set_title("预处理后的图像 (28x28)")
        except Exception as e:
            print(f"设置标题失败: {e}")
            self.result_canvas.axes.set_title("Preprocessed Image (28x28)")
        self.result_canvas.axes.axis("off")
        self.result_canvas.draw()

    def load_default_model(self):
        """
        加载默认模型

        在应用启动时自动加载默认的SVM模型
        """
        self.change_model("SVM模型")

    def change_model(self, model_name):
        """
        切换模型

        根据用户选择加载不同的机器学习模型

        Args:
            model_name (str): 模型名称（"SVM模型"、"MLP模型"、"KNN模型"）
        """
        try:
            model_path = ""  # 初始化变量
            if model_name == "SVM模型":
                model_path = "mnist_digit_model_svm.pkl"
            elif model_name == "MLP模型":
                model_path = "mnist_digit_model_mlp.pkl"
            elif model_name == "KNN模型":
                model_path = (
                    "mnist_digit_model_knn.pkl"  # 或者 mnist_digit_model_knn.pkl
                )
            else:
                model_path = "mnist_digit_model_svm.pkl"

            # 加载模型数据
            self.model_data = joblib.load(model_path)

            # 显示模型信息
            accuracy = self.model_data.get("accuracy", "Unknown")
            model_type = self.model_data.get("model_type", "Unknown")

            self.model_info_label.setText(
                f"当前模型: {model_type.upper()}, 准确率: {accuracy:.4f}"
            )
            self.info_text.setPlainText(
                f"模型加载成功!\n模型类型: {model_type}\n准确率: {accuracy:.4f}\n等待手写数字..."
            )

        except FileNotFoundError:
            QMessageBox.warning(self, "警告", "模型文件不存在!\n请先训练模型。")
            self.model_info_label.setText("当前模型: 未找到模型文件")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载模型时出错:\n{str(e)}")
            self.model_info_label.setText("当前模型: 加载失败")

    def preprocess_user_image(self, image_array):
        """
        改进的用户手绘图像预处理函数
        实现自动裁剪、居中和标准化
        """
        # 转换为PIL图像
        pil_image = Image.fromarray(image_array.astype("uint8"))

        # 转换为灰度图
        pil_image = pil_image.convert("L")

        # 反转颜色（如果需要）- 确保是黑色背景，白色数字
        # 检查图像的平均值来判断是否需要反转
        img_array = np.array(pil_image)
        if np.mean(img_array) > 127:  # 白色背景
            pil_image = ImageOps.invert(pil_image)

        # 获取数字的包围盒
        bbox = pil_image.getbbox()
        if bbox:
            # 裁剪到包围盒
            pil_image = pil_image.crop(bbox)

            # 计算缩放比例，保持宽高比
            width, height = pil_image.size
            max_dim = max(width, height)
            scale = 20.0 / max_dim  # 目标大小为20像素，留8像素边距

            new_width = int(width * scale)
            new_height = int(height * scale)

            # 缩放图像
            pil_image = pil_image.resize(
                (new_width, new_height), Image.Resampling.LANCZOS
            )

            # 创建28x28的黑色画布
            final_image = Image.new("L", (28, 28), 0)

            # 计算居中位置
            paste_x = (28 - new_width) // 2
            paste_y = (28 - new_height) // 2

            # 将数字粘贴到中心
            final_image.paste(pil_image, (paste_x, paste_y))

            # 转换为numpy数组并归一化
            result = np.array(final_image).astype("float32")
            result = result / 255.0 * 16  # 与训练数据相同的归一化

            return result, result
        else:
            # 如果没有找到数字，返回空白图像
            empty = np.zeros((28, 28), dtype="float32")
            return empty, empty

    def recognize_digit(self):
        """
        识别手写数字

        这是整个应用的核心功能，完成从图像到预测结果的完整流程：
        1. 获取用户绘制的图像
        2. 预处理图像（缩放、居中、归一化）
        3. 使用PCA降维
        4. 调用机器学习模型进行预测
        5. 显示预测结果和置信度
        6. 更新可视化界面
        """
        if self.model_data is None:
            QMessageBox.warning(self, "警告", "请先加载模型!")
            return

        try:
            # 1. 获取画布图像
            image_array = self.canvas.get_image_array()

            # 2. 预处理图像（转换为28×28标准格式）
            processed_flat, processed_image = self.preprocess_user_image(image_array)

            # 3. 在右侧面板显示预处理后的图像
            self.result_canvas.display_processed_image(processed_image)

            # 4. 检查是否有绘制内容
            if np.sum(processed_flat) < 10:  # 阈值检查
                self.result_label.setText("预测结果: 请先绘制数字")
                self.confidence_label.setText("置信度: --")
                self.info_text.setPlainText("检测到空白图像，请在画布上绘制数字。")
                return

            # 使用模型预测
            model = self.model_data["model"]
            pca = self.model_data["pca"]

            # PCA变换
            X_processed = pca.transform(processed_flat.reshape(1, -1))

            # 预测
            prediction = model.predict(X_processed)[0]

            # 获取置信度（如果模型支持）
            confidence = None
            if hasattr(model, "predict_proba"):
                try:
                    probabilities = model.predict_proba(X_processed)[0]
                    confidence = np.max(probabilities)

                    # 显示所有类别的概率
                    prob_info = "各数字概率:\n"
                    for i, prob in enumerate(probabilities):
                        prob_info += f"{i}: {prob:.3f}\n"

                except Exception:
                    confidence = None
                    prob_info = "置信度信息不可用"
            elif hasattr(model, "decision_function"):
                try:
                    # SVM的决策函数值
                    decision_scores = model.decision_function(X_processed)[0]
                    # 将决策分数转换为类似概率的值
                    confidence = np.max(decision_scores) / (
                        np.max(decision_scores) - np.min(decision_scores) + 1e-8
                    )
                    prob_info = f"SVM决策分数: {np.max(decision_scores):.3f}"
                except Exception:
                    confidence = None
                    prob_info = "置信度信息不可用"
            else:
                prob_info = "该模型不支持置信度计算"

            # 更新结果显示
            self.result_label.setText(f"预测结果: {prediction}")

            if confidence is not None:
                self.confidence_label.setText(f"置信度: {confidence:.3f}")
                color = (
                    "green"
                    if confidence > 0.7
                    else "orange"
                    if confidence > 0.5
                    else "red"
                )
            else:
                self.confidence_label.setText("置信度: N/A")
                color = "blue"

            self.result_label.setStyleSheet(
                f"color: {color}; border: 2px solid {color}; padding: 10px;"
            )

            # 更新详细信息
            model_type = self.model_data.get("model_type", "Unknown")
            model_accuracy = self.model_data.get("accuracy", "Unknown")

            info_text = f"""识别完成!

预测数字: {prediction}
模型类型: {model_type.upper()}
模型准确率: {model_accuracy:.4f}

{prob_info}

提示: 如果识别不准确，请尝试:
1. 将数字画得更清晰
2. 确保数字居中
3. 调整画笔大小"""

            self.info_text.setPlainText(info_text)

        except Exception as e:
            QMessageBox.critical(self, "错误", f"识别过程中出错:\n{str(e)}")
            self.info_text.setPlainText(f"识别出错: {str(e)}")


def main():
    """主函数"""
    app = QApplication(sys.argv)

    # 设置应用程序属性，改善中文显示
    app.setApplicationName("手写数字识别器")
    app.setApplicationVersion("1.0")

    # 设置默认字体
    try:
        font = QFont("Microsoft YaHei", 9)
        app.setFont(font)
    except Exception as e:
        print(f"设置应用字体失败: {e}")
        pass

    # 检查是否有可用的模型
    model_files = [
        "mnist_digit_model_svm.pkl",
        "mnist_digit_model_mlp.pkl",
        "mnist_digit_model.pkl",
    ]
    available_models = [f for f in model_files if os.path.exists(f)]

    if not available_models:
        QMessageBox.critical(
            None,
            "错误",
            "未找到训练好的模型文件!\n\n"
            "请先运行 train_high_res_model.py 训练模型。\n"
            "需要的文件: mnist_digit_model_svm.pkl",
        )
        sys.exit(1)

    window = DigitRecognitionApp()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
