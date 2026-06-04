import os
import pandas as pd
from sklearn.model_selection import train_test_split
import shutil

# 1. 读取CSV文件
csv_file = 'path_to_your_file.csv'  # CSV文件的路径
image_folder = 'path_to_your_image_folder'  # 图像文件夹的路径
data = pd.read_csv(csv_file)

# 2. 按比例划分数据集，70%训练集，15%验证集，15%测试集
train, temp = train_test_split(data, test_size=0.3, stratify=data['label'], random_state=42)
val, test = train_test_split(temp, test_size=0.5, stratify=temp['label'], random_state=42)

# 3. 创建输出文件夹
output_dir = 'output_dataset'
train_dir = os.path.join(output_dir, 'train')
val_dir = os.path.join(output_dir, 'val')
test_dir = os.path.join(output_dir, 'test')

# 为每个数据集创建0类和1类的子文件夹
os.makedirs(os.path.join(train_dir, '0'), exist_ok=True)
os.makedirs(os.path.join(train_dir, '1'), exist_ok=True)
os.makedirs(os.path.join(val_dir, '0'), exist_ok=True)
os.makedirs(os.path.join(val_dir, '1'), exist_ok=True)
os.makedirs(os.path.join(test_dir, '0'), exist_ok=True)
os.makedirs(os.path.join(test_dir, '1'), exist_ok=True)

# 4. 定义函数将图像复制到相应的文件夹
def move_images(dataset, target_dir):
    for _, row in dataset.iterrows():
        image_name = row['image_name']
        label = row['label']
        label_dir = os.path.join(target_dir, str(label))  # 按标签创建子文件夹路径
        src_path = os.path.join(image_folder, image_name)
        dst_path = os.path.join(label_dir, image_name)
        shutil.copy(src_path, dst_path)

# 5. 复制图像到训练集、验证集和测试集
move_images(train, train_dir)
move_images(val, val_dir)
move_images(test, test_dir)

print("数据集划分完毕！")