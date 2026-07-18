# train.py
import sys
import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import WeightedRandomSampler, DataLoader
import torchvision.transforms as transforms
import numpy as np
import copy

# 确保路径正确
sys.path.append(r"E:\BaiduSyncdisk\my_cnn_project") 

from src.dataset import BoneDataset
from src.model import build_model
from utils.plot_utils import plot_accuracy, plot_loss

# ==========================================
# 训练与评估主函数
# ==========================================
def train_model(csv_file, num_classes, output_dir, model_name, label_to_idx):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 构建模型
    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=True,
        freeze_backbone=True,  # 建议先冻结训练，后期再微调
    ).to(device)
    
    # 2. 定义数据增强
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. 初始化 Dataset (强制传入 label_to_idx)
    train_dataset = BoneDataset(csv_file, "train", train_transform, label_to_idx)
    val_dataset   = BoneDataset(csv_file, "val", val_transform, label_to_idx)

    # 4. 【核心修复】创建样本权重采样器 (解决 D0=0 的情况)
    train_labels = [label for _, label in train_dataset]
    # 计算每个类别的实际样本数
    counts = np.bincount(train_labels, minlength=num_classes)
    
    # 计算类别权重：1.0 / 样本数。若样本数为0，权重设为0
    class_weights = np.zeros_like(counts, dtype=np.float64)
    for i in range(num_classes):
        if counts[i] > 0:
            class_weights[i] = 1.0 / counts[i]
        else:
            class_weights[i] = 0.0
            
    # 为每个样本分配权重
    samples_weight = np.array([class_weights[t] for t in train_labels])
    samples_weight = torch.from_numpy(samples_weight).double()
    sampler = WeightedRandomSampler(samples_weight, len(samples_weight), replacement=True)

    # 5. 定义 DataLoader
    train_loader = DataLoader(train_dataset, batch_size=32, sampler=sampler, num_workers=4)
    val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)

    # 6. 损失函数与优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

    # 7. 训练循环配置
    num_epochs = 40
    patience = 8
    best_acc = 0.0
    trigger_times = 0
    best_model_state = copy.deepcopy(model.state_dict()) # 初始备份

    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    print(f"\n[START] 开始训练模型: {model_name} | Device: {device}")
    print(f"[INFO] 类别分布: {counts}")

    for epoch in range(num_epochs):
        # --- 训练阶段 ---
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = 100.0 * correct / total
        
        # --- 验证阶段 ---
        model.eval()
        val_loss_sum, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss_sum += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_loss_sum / len(val_loader)
        val_acc = 100.0 * val_correct / val_total

        # 记录数据
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        print(f"Epoch [{epoch+1:02d}/{num_epochs}] Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")

        # 保存最优模型并处理 Early Stopping
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())
            trigger_times = 0
            print(f"  --> 更优模型已存 (Acc: {best_acc:.2f}%)")
        else:
            trigger_times += 1
            if trigger_times >= patience:
                print(f"\n[EARLY STOP] 验证集准确率 {patience} 个 Epoch 未提升，停止训练。")
                break

    # 8. 保存模型文件 (包含核心元数据)
    model_save_path = os.path.join(output_dir, f"best_{model_name}_model.pth")
    torch.save({
        "model_name": model_name,
        "num_classes": num_classes,
        "label_to_idx": label_to_idx,  # 必须存入，GUI 加载以此为准
        "model_state_dict": best_model_state,
        "best_acc": best_acc,
        "train_history": {
            "loss": train_losses,
            "val_loss": val_losses,
            "acc": train_accuracies,
            "val_acc": val_accuracies
        }
    }, model_save_path)

    print(f"\n[FINISH] 最优模型已保存至: {model_save_path}")
    
    # 绘制曲线
    plot_accuracy(train_accuracies, val_accuracies, output_dir)
    plot_loss(train_losses, val_losses, output_dir)

# ==========================================
# 主程序入口
# ==========================================
if __name__ == "__main__":
    # 配置路径
    CSV_PATH = r"E:\BaiduSyncdisk\my_cnn_project\data\dataset_split_v1.csv"
    
    # 【核心修复】手动定义标准协议，绝不动态获取
    LABEL_TO_IDX = {
        'D0': 0, 'D1': 1, 'D2': 2, 'D3': 3, 
        'D4': 4, 'D5': 5, 'D6': 6
    }
    NUM_CLASSES = 7

    # 检查 CSV 完整性
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"找不到数据集索引文件: {CSV_PATH}")

    MODEL_NAME = "vgg16_bn"
    OUTPUT_DIR = rf"E:\BaiduSyncdisk\my_cnn_project\outputs\outputs_{MODEL_NAME}"

    # 开始任务
    train_model(
        csv_file=CSV_PATH,
        num_classes=NUM_CLASSES,
        output_dir=OUTPUT_DIR,
        model_name=MODEL_NAME,
        label_to_idx=LABEL_TO_IDX
    )
