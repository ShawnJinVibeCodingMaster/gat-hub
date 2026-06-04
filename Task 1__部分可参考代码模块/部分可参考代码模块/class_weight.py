# 计算类别权重（假设0类数量多，1类数量少）
class_counts = [num_class_0, num_class_1]
weights = torch.tensor([1.0 / class_counts[0], 1.0 / class_counts[1]], dtype=torch.float32).to(device)

# 使用带权重的交叉熵损失函数
criterion = nn.CrossEntropyLoss(weight=weights)