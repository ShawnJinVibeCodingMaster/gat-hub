# 2. 加载自定义数据集
# 假设你有一个按文件夹结构分类的自定义数据集
data_dir = 'path_to_your_custom_dataset'  # 自定义数据集路径

# 定义图像的预处理操作，假设图像是灰度图像（1通道），大小为28x28
transform = transforms.Compose([
   # transforms.Resize((28, 28)),  # 调整图像大小
    transforms.ToTensor(),
    #transforms.Normalize((0.5,), (0.5,))  # 归一化
])

# 使用 ImageFolder 加载自定义数据集
train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=transform)
val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)