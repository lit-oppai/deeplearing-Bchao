import cv2
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras._tf_keras.keras.preprocessing.image import ImageDataGenerator
# import serial


# 1. 数据处理与增强（处理所有图像）
def load_images_from_folder(folder, image_size=(224, 224)):
    """
    从指定文件夹加载并调整图像大小。

    参数:
        folder (str): 包含图像的文件夹路径。
        image_size (tuple, optional): 图像的期望大小。默认为(224, 224)。

    返回:
        list: 调整大小后的图像列表。
    """
    images = []
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, image_size)
            images.append(img)
    return images


def prepare_data(image_dir, batch_size=32, target_size=(224, 224)):
    """
    通过应用图像增强和将数据划分为训练和验证集来准备训练和验证数据。

    参数:
        image_dir (str): 包含图像的目录路径。
        batch_size (int, optional): 每批次生成器生成的图像数量。默认为32。
        target_size (tuple, optional): 所有找到的图像将被调整到的尺寸。默认为(224, 224)。

    返回:
        tuple: 包含以下内容的元组:
            - train_generator (DirectoryIterator): 训练数据的迭代器。
            - validation_generator (DirectoryIterator): 验证数据的迭代器。
            - num_classes (int): 训练数据中找到的唯一类别数。
    """
    # 图像增强
    datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2,  # 将数据划分为训练和验证
    )

    train_generator = datagen.flow_from_directory(
        image_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
    )

    validation_generator = datagen.flow_from_directory(
        image_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
    )

    num_classes = len(train_generator.class_indices)
    return train_generator, validation_generator, num_classes


# 2. 构建深度学习模型并进行多器官分类识别
def build_model(input_shape, num_classes):
    """
    构建并编译一个使用MobileNetV2作为基础模型的Keras模型。

    参数:
        input_shape (tuple): 输入数据的形状（高度，宽度，通道数）。
        num_classes (int): 分类任务的输出类别数。

    返回:
        tf.keras.Model: 编译好的Keras模型，准备进行训练。
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet"
    )
    base_model.trainable = False

    model = tf.keras.Sequential(
        [
            base_model,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def train_and_evaluate(model, train_generator, validation_generator, epochs=20):
    """
    使用提供的训练和验证数据生成器训练给定的模型。

    参数:
        model (tf.keras.Model): 要训练的模型。
        train_generator (tf.keras.utils.Sequence): 生成训练数据批次的生成器。
        validation_generator (tf.keras.utils.Sequence): 生成验证数据批次的生成器。
        epochs (int, optional): 训练模型的轮数。默认为20。

    返回:
        tf.keras.Model: 训练后的模型。
    """
    model.fit(train_generator, validation_data=validation_generator, epochs=epochs)
    return model


# 3. 图像处理、路径规划与探头控制
def process_ultrasound_images(image_dir):
    processed_data = []
    for img_name in os.listdir(image_dir):
        img_path = os.path.join(image_dir, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        blurred = cv2.GaussianBlur(img, (5, 5), 0)  # 高斯模糊去噪
        _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)  # 二值化
        edges = cv2.Canny(binary, 50, 150)  # 边缘检测

        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        center_x, center_y = x + w // 2, y + h // 2  # 中心坐标

        processed_data.append(
            {"image_name": img_name, "center": (center_x, center_y), "size": (w, h)}
        )

        # 可视化轮廓与中心点
        output_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(output_img, [largest_contour], -1, (0, 255, 0), 2)
        cv2.circle(output_img, (center_x, center_y), 5, (255, 0, 0), -1)
        cv2.imshow("Processed Image", output_img)
        cv2.waitKey(500)

    cv2.destroyAllWindows()
    return processed_data


def plan_path(center, width, height):
    scan_path = []
    step_size = 20
    for dx in range(-width // 2, width // 2, step_size):
        for dy in range(-height // 2, height // 2, step_size):
            x = center[0] + dx
            y = center[1] + dy
            scan_path.append((x, y))
    return scan_path


# def send_path_to_device(scan_path, port="COM3", baudrate=9600):
#     try:
#         ser = serial.Serial(port, baudrate, timeout=1)
#         for coord in scan_path:
#             command = f"{coord[0]},{coord[1]}\n"
#             ser.write(command.encode())
#             response = ser.readline().decode().strip()
#             print(f"Received: {response}")
#         ser.close()
#     except serial.SerialException as e:
#         print(f"Error: {e}")


# 主函数，整合三部分
if __name__ == "__main__":
    # 数据路径
    image_dir = "B_datasets/images/train"

    # 1. 数据处理与增强
    train_generator, validation_generator, num_classes = prepare_data(image_dir)

    # 2. 构建模型并进行训练
    model = build_model(input_shape=(449, 464, 3), num_classes=num_classes)
    model = train_and_evaluate(model, train_generator, validation_generator, epochs=20)

    # 3. 图像处理、路径规划与探头控制
    processed_data = process_ultrasound_images(image_dir)
    for data in processed_data:
        scan_path = plan_path(data["center"], data["size"][0], data["size"][1])
        print(f"Scan path for {data['image_name']}: {scan_path}")
        # send_path_to_device(scan_path, port='COM3', baudrate=9600)
