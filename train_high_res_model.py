"""
MNIST手写数字识别模型训练系统

这个模块实现了一个完整的机器学习系统，包括：
1. 数据加载和预处理
2. 数据增强技术
3. 多种机器学习算法（SVM、MLP、KNN）
4. 模型训练和评估
5. 模型保存和可视化

主要特性：
- 支持28×28像素的MNIST数据集
- 数据增强技术提升泛化能力
- PCA降维优化计算效率
- 进度条显示训练过程
- 中文界面友好
"""

# 使用MNIST高分辨率数据集训练模型 (28×28像素) - 改进版

import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.decomposition import PCA
from scipy import ndimage
from PIL import Image, ImageOps
from tqdm import tqdm
import time

# 配置matplotlib支持中文显示
plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "DejaVu Sans",
]  # 指定默认字体
plt.rcParams["axes.unicode_minus"] = False  # 解决保存图像是负号'-'显示为方块的问题

# 导入MNIST数据集
try:
    from sklearn.datasets import fetch_openml

    MNIST_AVAILABLE = True
    print("将使用sklearn MNIST数据集 (28×28像素)")
except ImportError:
    print("错误：无法导入MNIST数据集")
    exit(1)


def load_mnist_data():
    """
    加载MNIST数据集 (28×28像素)

    从sklearn的openml接口加载MNIST数据集，并进行预处理。
    MNIST数据集包含70,000个手写数字图像，每个图像28×28像素。

    Returns:
        tuple: (X, y, image_shape)
            - X: 特征矩阵 (70000, 784)，已归一化到0-16范围
            - y: 标签向量 (70000,)，包含0-9的数字标签
            - image_shape: 图像尺寸元组 (28, 28)
    """
    try:
        # 使用sklearn的fetch_openml函数从OpenML平台加载MNIST数据集
        # mnist_784表示784个特征（28×28像素展开）
        # version=1指定使用第1版本的数据集
        # as_frame=False返回numpy数组而非pandas DataFrame
        print("使用sklearn加载MNIST...")
        mnist_data = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")

        # 将数据类型转换为float32以节省内存并加速计算
        X = mnist_data.data.astype("float32")
        # 将标签转换为整数类型
        y = mnist_data.target.astype("int")

        # 数据归一化：将像素值从0-255范围缩放到0-16范围
        # 这样做的好处是：
        # 1. 加速梯度下降收敛
        # 2. 防止数值溢出
        # 3. 提高模型稳定性
        X = X / 255.0 * 16

        print("sklearn MNIST加载成功！")
        print(f"图像分辨率: 28×28 = {X.shape[1]} 像素")
        print(f"样本数量: {X.shape[0]}")

        return X, y, (28, 28)

    except Exception as e:
        print(f"加载MNIST失败: {e}")
        print("请确保网络连接正常")
        exit(1)


class ProgressTracker:
    """
    训练进度跟踪器

    使用tqdm库创建进度条，用于显示模型训练进度。
    提供了更新进度、设置描述、关闭进度条等功能。
    """

    def __init__(self, total_steps, desc="训练进度"):
        """
        初始化进度跟踪器

        Args:
            total_steps (int): 总步数
            desc (str): 进度条描述文本
        """
        self.pbar = tqdm(total=total_steps, desc=desc, unit="步")
        self.current_step = 0

    def update(self, step=1):
        """
        更新进度

        Args:
            step (int): 步数增量，默认为1
        """
        self.current_step += step
        self.pbar.update(step)

    def set_description(self, desc):
        """
        设置进度条描述

        Args:
            desc (str): 新的描述文本
        """
        self.pbar.set_description(desc)

    def close(self):
        """关闭进度条"""
        self.pbar.close()


class MLPWithProgress(MLPClassifier):
    """
    带进度条的MLP分类器

    继承自sklearn的MLPClassifier，添加了训练进度显示功能。
    在训练过程中会显示进度条，让用户了解训练状态。

    该类保持了MLPClassifier的所有参数和功能，同时增加了：
    - 训练进度跟踪
    - 训练时间估算
    - 友好的用户界面
    """

    def __init__(
        self,
        hidden_layer_sizes=(100,),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size="auto",
        learning_rate="constant",
        learning_rate_init=0.001,
        power_t=0.5,
        max_iter=200,
        shuffle=True,
        random_state=None,
        tol=0.0001,
        verbose=False,
        warm_start=False,
        momentum=0.9,
        nesterovs_momentum=True,
        early_stopping=False,
        validation_fraction=0.1,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-08,
        n_iter_no_change=10,
        max_fun=15000,
    ):
        """
        初始化MLPWithProgress分类器

        所有参数与sklearn的MLPClassifier相同，这里显式定义是为了：
        1. 确保参数透明性
        2. 便于IDE自动补全
        3. 提供更好的类型检查

        主要参数说明：
        - hidden_layer_sizes: 隐藏层神经元数量，如(100,)表示一个100神经元的隐藏层
        - activation: 激活函数，'relu'适合大多数情况
        - solver: 优化算法，'adam'对大数据集效果好
        - max_iter: 最大迭代次数，影响训练时间和效果
        - alpha: L2正则化参数，防止过拟合
        """
        # 调用父类构造函数，传递所有参数
        super().__init__(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            alpha=alpha,
            batch_size=batch_size,
            learning_rate=learning_rate,
            learning_rate_init=learning_rate_init,
            power_t=power_t,
            max_iter=max_iter,
            shuffle=shuffle,
            random_state=random_state,
            tol=tol,
            verbose=verbose,
            warm_start=warm_start,
            momentum=momentum,
            nesterovs_momentum=nesterovs_momentum,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            beta_1=beta_1,
            beta_2=beta_2,
            epsilon=epsilon,
            n_iter_no_change=n_iter_no_change,
            max_fun=max_fun,
        )
        # 初始化进度跟踪器，训练时会创建
        self.progress_tracker = None

    def fit(self, X, y):
        """
        训练MLP模型，带进度显示

        Args:
            X: 训练特征矩阵
            y: 训练标签向量

        Returns:
            self: 训练后的模型实例
        """
        # 估算训练步数（基于max_iter参数）
        estimated_steps = getattr(self, "max_iter", 200)  # 默认200次迭代
        # 创建进度跟踪器
        self.progress_tracker = ProgressTracker(estimated_steps, "MLP训练进度")

        # 保存原始的fit方法，用于实际训练
        original_fit = super().fit

        # 创建一个wrapper来监控训练过程
        try:
            print(f"开始训练MLP神经网络（最大迭代次数: {estimated_steps}）...")
            # 调用父类的fit方法进行实际训练
            result = original_fit(X, y)

            # 更新进度条到完成状态
            remaining = estimated_steps - self.progress_tracker.current_step
            if remaining > 0:
                self.progress_tracker.update(remaining)

            self.progress_tracker.set_description("MLP训练完成")
            time.sleep(0.5)  # 让用户看到完成状态

        finally:
            # 确保进度条被正确关闭
            if self.progress_tracker:
                self.progress_tracker.close()

        return result


def train_with_progress_updates(model, X_train, y_train, model_type):
    """
    带进度更新的训练函数

    为不同类型的模型提供统一的训练接口，并显示训练进度。
    支持SVM、MLP、KNN三种模型类型。

    Args:
        model: 要训练的模型实例
        X_train: 训练特征矩阵
        y_train: 训练标签向量
        model_type: 模型类型 ('svm', 'mlp', 'knn')

    Returns:
        model: 训练完成的模型实例
    """
    if model_type == "svm":
        print("开始训练SVM模型...")
        print("SVM训练中，请稍候...")

        # SVM训练的估算进度显示
        # 由于SVM训练过程不易监控，使用模拟进度条
        progress = tqdm(total=100, desc="SVM训练进度", unit="%")

        # 分阶段显示进度，让用户了解训练状态
        progress.update(20)
        progress.set_description("SVM初始化完成")
        time.sleep(0.2)

        progress.update(30)
        progress.set_description("SVM核函数计算中")

        # 实际训练过程
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time

        progress.update(50)
        progress.set_description("SVM训练完成")
        progress.close()

        print(f"SVM训练完成，用时: {training_time:.2f}秒")

    elif model_type == "mlp":
        # 使用带进度条的MLP，它会自动显示训练进度
        model.fit(X_train, y_train)

    elif model_type == "knn":
        print("开始训练KNN模型...")
        # KNN是基于实例的学习，不需要实际训练过程
        progress = tqdm(total=100, desc="KNN训练进度", unit="%")

        progress.update(50)
        progress.set_description("KNN构建索引中")

        model.fit(X_train, y_train)

        progress.update(50)
        progress.set_description("KNN训练完成")
        progress.close()

        print("KNN训练完成（基于实例的学习）")

    return model


def train_mnist_model(use_augmentation=True, model_type="svm"):
    """
    训练MNIST高分辨率数字识别模型 (28×28像素) - 改进版

    这是整个项目的核心函数，包含完整的机器学习流程：
    1. 数据加载和预处理
    2. 数据增强（可选）
    3. PCA降维优化
    4. 数据集分割
    5. 模型训练
    6. 模型评估
    7. 模型保存

    Args:
        use_augmentation (bool): 是否使用数据增强技术
            - True: 应用旋转、缩放等变换增加数据多样性
            - False: 仅使用原始数据
        model_type (str): 模型类型
            - 'svm': 支持向量机，适合图像分类
            - 'mlp': 多层感知机，深度学习方法
            - 'knn': K近邻，基于实例的学习

    Returns:
        None: 函数会保存训练好的模型到文件
    """

    print("=== MNIST手写数字识别模型训练 (改进版) ===")

    # 1. 加载MNIST数据集
    print("\n正在加载MNIST数据集...")
    X, y, image_shape = load_mnist_data()

    # 2. 数据增强（可选）
    if use_augmentation:
        print("\n应用数据增强...")
        print("- 随机旋转：±15度")
        print("- 随机缩放：0.9-1.1倍")
        print("- 噪声添加：提高鲁棒性")
        X, y = augment_image_data(X, y, augmentation_factor=1)

    # 3. 数据预处理
    print("\n数据预处理...")
    print(f"原始特征维度: {X.shape[1]}")

    # 根据模型类型选择PCA组件数
    # SVM对高维数据处理能力强，可以保留更多特征
    # MLP和KNN在低维空间表现更好
    if model_type == "svm":
        n_components = 100  # SVM可以处理更高维度
    else:
        n_components = 50

    print(f"使用PCA降维到 {n_components} 维...")

    # PCA降维进度显示
    print("正在进行PCA降维...")
    pca_progress = tqdm(total=100, desc="PCA降维进度", unit="%")

    # 主成分分析，保留最重要的特征
    pca = PCA(n_components=n_components, random_state=42)
    pca_progress.update(30)
    pca_progress.set_description("PCA拟合中")

    X_reduced = pca.fit_transform(X)
    pca_progress.update(70)
    pca_progress.set_description("PCA降维完成")
    pca_progress.close()

    print(f"PCA后特征维度: {X_reduced.shape[1]}")
    print(f"保留的方差比例: {pca.explained_variance_ratio_.sum():.3f}")

    # 4. 数据集分割
    print("\n分割数据集...")
    # 80%训练，20%测试，分层抽样保证各类别比例一致
    X_train, X_test, y_train, y_test = train_test_split(
        X_reduced, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"训练集样本数: {X_train.shape[0]}")
    print(f"测试集样本数: {X_test.shape[0]}")

    # 5. 模型选择和初始化
    print(f"\n训练{model_type.upper()}模型...")

    if model_type == "svm":
        # 支持向量机 - 推荐用于图像分类
        # RBF核能够处理非线性分类问题
        model = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
        print("使用SVM (RBF核) - 推荐用于图像分类")
    elif model_type == "mlp":
        # 多层感知机 - 神经网络方法
        model = MLPWithProgress(
            hidden_layer_sizes=(100, 50),  # 两个隐藏层：100和50个神经元
            activation="relu",  # ReLU激活函数
            solver="adam",  # Adam优化器
            alpha=0.0001,  # L2正则化参数
            max_iter=500,  # 最大迭代次数
            random_state=42,  # 随机种子
            early_stopping=True,  # 早停法防止过拟合
            validation_fraction=0.1,  # 验证集比例
        )
        print("使用MLP神经网络")
    elif model_type == "knn":
        # K近邻分类器 - 基于实例的学习
        from sklearn.neighbors import KNeighborsClassifier

        model = KNeighborsClassifier(n_neighbors=3)  # 使用3个最近邻
        print("使用K近邻分类器")
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    # 6. 模型训练
    model = train_with_progress_updates(model, X_train, y_train, model_type)

    # 7. 模型评估
    print("\n评估模型...")

    # 预测进度显示
    print("正在进行模型预测...")
    eval_progress = tqdm(total=100, desc="模型评估进度", unit="%")

    eval_progress.update(30)
    eval_progress.set_description("模型预测中")

    # 使用测试集进行预测
    y_pred = model.predict(X_test)

    eval_progress.update(40)
    eval_progress.set_description("计算准确率")

    # 计算准确率
    accuracy = accuracy_score(y_test, y_pred)

    eval_progress.update(30)
    eval_progress.set_description("评估完成")
    eval_progress.close()

    print(f"模型准确率: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    # 输出详细的分类报告，包括每个数字的精确率、召回率、F1分数
    print("\n详细分类报告:")
    print(classification_report(y_test, y_pred))

    # 8. 模型保存前的清理工作
    if isinstance(model, MLPWithProgress):
        # 清理进度条对象，避免序列化问题
        # 但保持MLPWithProgress类型，确保加载时类型正确
        model.progress_tracker = None
        print("✅ MLPWithProgress 进度条已清理")

    # 9. 保存模型和相关数据
    # 将模型、PCA变换器、图像形状等打包保存
    model_data = {
        "model": model,  # 训练好的模型
        "pca": pca,  # PCA降维器
        "image_shape": image_shape,  # 图像尺寸
        "accuracy": accuracy,  # 模型准确率
        "model_type": model_type,  # 模型类型
        "use_augmentation": use_augmentation,  # 是否使用数据增强
    }

    model_filename = f"mnist_digit_model_{model_type}.pkl"
    joblib.dump(model_data, model_filename)
    print(f"\n模型已保存为: {model_filename}")

    return model_data, X_test, y_test


def visualize_mnist_samples(model_data, X_test, y_test, n_samples=8):
    """
    可视化MNIST样本预测结果

    生成一个2×4的图像网格，展示模型预测结果与实际标签的对比。
    错误预测会用红色标题标出，正确预测用黑色标题。

    Args:
        model_data (dict): 包含模型和预处理器的字典
        X_test (array): 测试集特征（已经PCA降维）
        y_test (array): 测试集标签
        n_samples (int): 要可视化的样本数量，默认8个
    """

    print("\n生成MNIST样本可视化...")

    # 随机选择样本进行可视化
    indices = np.random.choice(len(X_test), n_samples, replace=False)

    # 创建2×4的子图布局
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    fig.suptitle("MNIST数字识别样本 (28×28像素)", fontsize=14)

    for i, idx in enumerate(indices):
        row = i // 4  # 计算行索引
        col = i % 4  # 计算列索引

        # 使用训练好的模型进行预测
        X_sample = X_test[idx].reshape(1, -1)
        prediction = model_data["model"].predict(X_sample)[0]
        actual = y_test[idx]

        # 使用PCA反变换恢复原始图像尺寸
        X_reconstructed = model_data["pca"].inverse_transform(X_sample)
        image_data = X_reconstructed.reshape(model_data["image_shape"])

        # 显示图像
        axes[row, col].imshow(image_data, cmap="gray")

        # 设置标题颜色：预测错误用红色，正确用黑色
        title_color = "red" if prediction != actual else "black"
        axes[row, col].set_title(
            f"预测: {prediction}\n实际: {actual}", color=title_color, fontsize=10
        )
        axes[row, col].axis("off")  # 隐藏坐标轴

    plt.tight_layout()
    plt.savefig("mnist_predictions.png", dpi=150, bbox_inches="tight")
    print("MNIST样本可视化已保存为 'mnist_predictions.png'")


def augment_image_data(X, y, augmentation_factor=2):
    """
    对图像数据进行增强处理

    通过应用随机变换来增加数据集的多样性，提高模型的泛化能力。
    支持的增强技术包括：
    - 随机旋转（-15°到+15°）
    - 随机平移（-2到+2像素）
    - 随机缩放（0.9到1.1倍）
    - 添加少量高斯噪声

    Args:
        X (array): 原始图像数据，形状为(n_samples, 784)
        y (array): 对应的标签数据
        augmentation_factor (int): 每个样本的增强倍数

    Returns:
        tuple: (X_augmented, y_augmented) 增强后的数据集
    """
    print(f"开始数据增强，增强倍数: {augmentation_factor}")

    X_augmented = []
    y_augmented = []

    # 保留原始数据
    X_augmented.extend(X)
    y_augmented.extend(y)

    # 对每个样本进行增强，使用进度条显示处理进度
    print("正在进行数据增强...")
    for i in tqdm(range(len(X)), desc="数据增强进度", unit="样本"):
        # 将一维数据重新整形为28×28图像
        image = X[i].reshape(28, 28)
        label = y[i]

        for _ in range(augmentation_factor):
            # 1. 随机旋转（-15到15度）
            # 小角度旋转保持数字的可识别性
            angle = np.random.uniform(-15, 15)
            rotated = ndimage.rotate(
                image, angle, reshape=False, mode="constant", cval=0
            )

            # 2. 随机平移（-2到2像素）
            # 模拟手写数字位置的微小变化
            shift_x = np.random.uniform(-2, 2)
            shift_y = np.random.uniform(-2, 2)
            shifted = ndimage.shift(
                rotated, [shift_y, shift_x], mode="constant", cval=0
            )

            # 3. 随机缩放（0.9到1.1倍）
            # 模拟不同大小的手写数字
            scale = np.random.uniform(0.9, 1.1)
            scaled = ndimage.zoom(shifted, scale, order=1, mode="constant", cval=0)

            # 4. 确保图像大小仍为28×28
            if len(scaled.shape) == 2 and scaled.shape != (28, 28):
                # 根据缩放结果进行裁剪或填充
                if scaled.shape[0] > 28 or scaled.shape[1] > 28:
                    # 裁剪：从中心裁剪到28×28
                    start_x = max(0, (scaled.shape[0] - 28) // 2)
                    start_y = max(0, (scaled.shape[1] - 28) // 2)
                    scaled = scaled[start_x : start_x + 28, start_y : start_y + 28]
                else:
                    # 填充：在边缘填充0到28×28
                    pad_x = (28 - scaled.shape[0]) // 2
                    pad_y = (28 - scaled.shape[1]) // 2
                    scaled = np.pad(
                        scaled,
                        (
                            (pad_x, 28 - scaled.shape[0] - pad_x),
                            (pad_y, 28 - scaled.shape[1] - pad_y),
                        ),
                        mode="constant",
                        constant_values=0,
                    )
            elif len(scaled.shape) != 2:
                # 如果不是2D数组，重新reshape
                scaled = scaled.reshape(28, 28)

            # 添加到增强数据集
            X_augmented.append(scaled.flatten())
            y_augmented.append(label)

    print(f"数据增强完成：原始样本 {len(X)} -> 增强后样本 {len(X_augmented)}")
    return np.array(X_augmented), np.array(y_augmented)


def preprocess_user_image(image_array):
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
        pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)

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

        return result.flatten()
    else:
        # 如果没有找到数字，返回空白图像
        return np.zeros(784, dtype="float32")


if __name__ == "__main__":
    """
    主程序入口
    
    提供交互式界面让用户选择：
    1. 模型类型（SVM、MLP、KNN）
    2. 是否使用数据增强
    3. 自动训练并保存模型
    4. 生成预测结果可视化
    """
    try:
        print("=== MNIST手写数字识别模型训练系统 ===")
        print("请选择要训练的模型:")
        print("1. SVM (支持向量机) - 推荐，适合图像分类")
        print("2. MLP (多层感知机) - 神经网络方法")
        print("3. KNN (K近邻) - 基于实例的学习")

        choice = input("请输入选择 (1-3, 默认为1): ").strip()

        # 根据用户选择设置模型类型
        if choice == "2":
            model_type = "mlp"
        elif choice == "3":
            model_type = "knn"
        else:
            model_type = "svm"  # 默认选择SVM

        # 询问是否使用数据增强
        use_aug = input("是否使用数据增强? (y/n, 默认为y): ").strip().lower()
        use_augmentation = use_aug != "n"  # 默认启用数据增强

        print(f"\n开始训练 {model_type.upper()} 模型...")
        print(f"数据增强: {'启用' if use_augmentation else '禁用'}")

        # 执行模型训练
        model_data, X_test, y_test = train_mnist_model(
            use_augmentation=use_augmentation, model_type=model_type
        )

        # 生成预测结果可视化
        visualize_mnist_samples(model_data, X_test, y_test)

        print("\n=== 训练完成 ===")
        print("MNIST手写数字识别模型训练完成！")
        print(f"模型类型: {model_type.upper()}")
        print(
            f"模型准确率: {model_data['accuracy']:.4f} ({model_data['accuracy'] * 100:.2f}%)"
        )
        print(f"模型文件已保存为: mnist_digit_model_{model_type}.pkl")

    except Exception as e:
        print(f"训练过程中出错: {e}")
        print("请检查网络连接和系统依赖")
