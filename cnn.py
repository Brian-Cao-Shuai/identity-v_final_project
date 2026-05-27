import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from collections import Counter

# ====================== 关键配置（这次完全搞对！） ======================
# 你的图片：宽度98，高度92 → Keras里是 (height, width)
IMG_HEIGHT = 92
IMG_WIDTH = 98

DATASET_PATH = "datasets"
BATCH_SIZE = 8  # 小图用小batch，更稳
NUM_CLASSES = 7
# =====================================================================

# 第一步：先检查每个类别的样本数（防止数据不均衡）
print("=== 数据集样本分布检查 ===")
class_counts = {}
for class_name in os.listdir(DATASET_PATH):
    class_dir = os.path.join(DATASET_PATH, class_name)
    if os.path.isdir(class_dir):
        count = len(os.listdir(class_dir))
        class_counts[class_name] = count
        print(f"{class_name}: {count} 张")

print("\n=== 数据增强（强化版，防过拟合） ===")
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,          # 加大旋转范围
    width_shift_range=0.2,      # 加大平移
    height_shift_range=0.2,
    shear_range=0.2,            # 剪切变换
    zoom_range=0.2,             # 随机缩放
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

# 训练集
train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

# 验证集（只归一化）
val_generator = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
).flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print("\n=== 类别映射 ===")
print(train_generator.class_indices)

# ====================== 专为92x98小图设计的超轻量CNN ======================
def build_ultra_light_cnn(input_shape, num_classes):
    model = models.Sequential([
        # 第一层
        layers.Conv2D(8, (3,3), activation='relu', padding='same', input_shape=input_shape),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.2),
        
        # 第二层
        layers.Conv2D(16, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.3),
        
        # 第三层
        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.4),
        
        # 全连接层（极度精简）
        layers.Flatten(),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

input_shape = (IMG_HEIGHT, IMG_WIDTH, 3)
model = build_ultra_light_cnn(input_shape, NUM_CLASSES)

# 编译（用小学习率，更稳）
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n=== 模型结构 ===")
model.summary()

# 回调：早停 + 只保存最好模型
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy', patience=10, restore_best_weights=True, verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        'best_avatar_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1
    )
]

print("\n=== 开始训练 ===")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=50,
    callbacks=callbacks
)

# 可视化训练过程
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train acc')
plt.plot(history.history['val_accuracy'], label='val acc')
plt.legend()
plt.title('Accuracy')

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train loss')
plt.plot(history.history['val_loss'], label='val loss')
plt.legend()
plt.title('Loss')
plt.show()