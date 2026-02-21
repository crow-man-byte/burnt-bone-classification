# 基于人工智能的实验烧骨表面颜色等级自动识别与定量分析研究

## 项目简介
利用CNN对实验烧骨图像进行D0-D6颜色等级分类

## 环境依赖
- Python 3.13
- PyTorch 2.8.0+cpu
- os
- pandas
- PIL
- torchvision
- matplotlib
- scikit-learn
- seaborn
- numpy

## 目录结构
- data/: 图像数据
- src/: 模型定义
- notebooks/: 实验笔记
- utils/: 工具函数

## 使用方法
1. 安装依赖
2. 运行训练脚本 train.py
3. 运行测试脚本 test.py

## 核心函数
- src/model.py: 定义CNN模型
- utils/data_loader.py: 图像加载函数

