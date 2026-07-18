import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

class BoneDataset(Dataset):
    """
    BoneDataset
    修复说明：彻底移除了动态 labels 识别，强制使用静态 mapping。
    """
    def __init__(self, csv_file, split="train", transform=None, label_to_idx=None):
        # 1. 加载并过滤数据
        full_data = pd.read_csv(csv_file)
        self.data = full_data[full_data["split"] == split]
        self.transform = transform

        # 2. 【核心修复】：严禁在这里使用 self.data["label"].unique()
        # 如果不传映射表，直接报错或者给一个死掉的 7 分类列表
        if label_to_idx is None:
            # 这是一个“保命”操作：强制约定 D0-D6
            default_labels = ['D0', 'D1', 'D2', 'D3', 'D4', 'D5', 'D6']
            self.label_to_idx = {l: i for i, l in enumerate(default_labels)}
            print(f"警告：[{split}] 数据集未提供 label_to_idx，已使用强制约定映射。")
        else:
            self.label_to_idx = label_to_idx

        # 生成反向映射用于 debug
        self.idx_to_label = {i: l for l, i in self.label_to_idx.items()}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path, label = row["path"], row["label"]
        
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            raise

        if self.transform:
            image = self.transform(image)
            
        # 这里会直接根据你的 label_to_idx 字典返回索引
        # 只要 label_to_idx['D3'] 是 3，返回的就是 3，绝对不会错位
        return image, self.label_to_idx[label]