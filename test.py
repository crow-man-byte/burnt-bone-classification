# src/test.py
import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms

# 确保项目根目录在路径中
sys.path.append(r"E:\BaiduSyncdisk\my_cnn_project") 

from src.dataset import BoneDataset
from src.model import build_model
from utils.plot_utils import plot_accuracy, plot_loss

# ======================
# 核心协议：必须与训练一致
# ======================
STANDARD_LABEL_TO_IDX = {
    'D0': 0, 'D1': 1, 'D2': 2, 'D3': 3, 
    'D4': 4, 'D5': 5, 'D6': 6
}
STANDARD_IDX_TO_LABEL = {v: k for k, v in STANDARD_LABEL_TO_IDX.items()}

def get_val_test_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

def test_model(model, test_loader, device, output_dir, model_name, checkpoint):
    model.eval()
    all_preds, all_labels = [], []

    print(f"正在测试模型: {model_name}...")
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = (all_preds == all_labels).mean() * 100
    print(f"\n[RESULT] Final Test Accuracy: {acc:.2f}%")

    # 生成展示用的标签列表 (0-6 顺序)
    target_names = [STANDARD_IDX_TO_LABEL[i] for i in range(7)]
    
    # 过滤掉测试集中完全没出现的类别，防止 classification_report 报错
    present_labels = np.unique(np.concatenate([all_labels, all_preds]))
    existing_names = [STANDARD_IDX_TO_LABEL[i] for i in present_labels]

    # 分类报告
    report = classification_report(all_labels, all_preds, 
                                   labels=present_labels,
                                   target_names=existing_names, 
                                   digits=4)
    print("\nClassification Report:")
    print(report)

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"{model_name}_test_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds, labels=range(7))
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_name}_confusion_matrix.png"))
    print(f"混淆矩阵已保存至: {output_dir}")

    # 绘制训练历史图
    if "train_history" in checkpoint:
        h = checkpoint["train_history"]
        plot_accuracy(h["acc"], h["val_acc"], output_dir)
        plot_loss(h["loss"], h["val_loss"], output_dir)
    elif all(k in checkpoint for k in ["train_accuracies", "val_accuracies"]):
        # 兼容旧格式
        plot_accuracy(checkpoint["train_accuracies"], checkpoint["val_accuracies"], output_dir)
        plot_loss(checkpoint["train_losses"], checkpoint["val_losses"], output_dir)

def get_latest_model_path(output_dir):
    pths = [f for f in os.listdir(output_dir) if f.endswith(".pth")]
    if not pths:
        raise FileNotFoundError(f"在 {output_dir} 中没找到模型文件。")
    pths.sort(key=lambda x: os.path.getmtime(os.path.join(output_dir, x)), reverse=True)
    latest = pths[0]
    match = re.match(r"best_(.+)_model\.pth", latest)
    m_name = match.group(1) if match else "convnext_base"
    return os.path.join(output_dir, latest), m_name

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    csv_file = r"E:\BaiduSyncdisk\my_cnn_project\data\dataset_split_v1.csv"
    model_base_name = "vgg16_bn"
    output_dir = rf"E:\BaiduSyncdisk\my_cnn_project\outputs\outputs_{model_base_name}"

    # 1. 加载模型文件 (先加载才能知道 num_classes)
    model_path, actual_model_name = get_latest_model_path(output_dir)
    checkpoint = torch.load(model_path, map_location=device)
    
    # 2. 构建测试集 (强制指定 label_to_idx 保证对齐)
    test_dataset = BoneDataset(csv_file, split="test", 
                               transform=get_val_test_transform(),
                               label_to_idx=STANDARD_LABEL_TO_IDX)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    # 3. 创建模型
    model = build_model(model_name=actual_model_name,
                        num_classes=checkpoint.get("num_classes", 7),
                        pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    # 4. 执行测试
    test_model(model=model,
               test_loader=test_loader,
               device=device,
               output_dir=output_dir,
               model_name=actual_model_name,
               checkpoint=checkpoint)