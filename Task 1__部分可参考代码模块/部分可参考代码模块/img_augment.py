import imgaug.augmenters as iaa
import numpy as np
import cv2
import os

# 定义增强流水线
augmenter = iaa.Sequential([
    iaa.Fliplr(0.5),  # 50%的概率水平翻转
    iaa.Affine(rotate=(-30, 30)),  # 随机旋转
    iaa.Crop(percent=(0, 0.2)),  # 随机裁剪
    iaa.Multiply((0.8, 1.2)),  # 改变亮度
])


# 读取1类的图像
class_1_dir = 'path_to_class_1_images'
output_dir = 'path_to_augmented_images'
os.makedirs(output_dir, exist_ok=True)

for image_name in os.listdir(class_1_dir):
    image_path = os.path.join(class_1_dir, image_name)
    image = cv2.imread(image_path)
    
    # 扩增图像
    images_aug = augmenter(images=[image])
    
    # 保存扩增后的图像
    for i, img_aug in enumerate(images_aug):
        output_path = os.path.join(output_dir, f'aug_{i}_{image_name}')
        cv2.imwrite(output_path, img_aug)