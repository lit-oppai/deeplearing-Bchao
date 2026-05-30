import cv2
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Model

# 1. 图像去噪
def denoise_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # 读取灰度图像
    denoised_img = cv2.bilateralFilter(img, 9, 75, 75)  # 双边滤波去噪
    return denoised_img

# 保存去噪后的图像
def save_image(img, save_path):
    cv2.imwrite(save_path, img)

# 2. 数据增强
def augment_data(image_dir, save_dir):
    datagen = ImageDataGenerator(
        rotation_range=30, 
        width_shift_range=0.1, 
        height_shift_range=0.1, 
        shear_range=0.2, 
        zoom_range=0.2, 
        horizontal_flip=True, 
        fill_mode='nearest'
    )

    for img_name in os.listdir(image_dir):
        img_path = os.path.join(image_dir, img_name)
        img = cv2.imread(img_path)  # 读取原始图像
        img = img.reshape((1,) + img.shape)  # 调整形状以适配ImageDataGenerator
        save_prefix = os.path.splitext(img_name)[0]

        # 生成增强图像并保存
        i = 0
        for batch in datagen.flow(img, batch_size=1, save_to_dir=save_dir, save_prefix=save_prefix, save_format='jpeg'):
            i += 1
            if i > 5:  # 增强5个样本后停止
                break

# 3. 迁移学习
def transfer_learning(input_shape, num_classes):
    # 加载预训练的VGG16模型，不包括顶层
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)

    # 冻结预训练的层
    for layer in base_model.layers:
        layer.trainable = False

    # 构建新的顶层
    x = Flatten()(base_model.output)
    x = Dense(256, activation='relu')(x)
    output = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=output)

    # 编译模型
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    return model

# 示例：图像去噪、增强和迁移学习模型的训练
if __name__ == "__main__":
    # 图像去噪处理
    img_path = 'path_to_your_image/image.jpeg'
    denoised_img = denoise_image(img_path)
    save_image(denoised_img, 'path_to_save/denoised_image.jpeg')

    # 数据增强
    augment_data('path_to_your_images', 'path_to_save_augmented_images')

    # 迁移学习
    model = transfer_learning(input_shape=(224, 224, 3), num_classes=5)
    model.summary()