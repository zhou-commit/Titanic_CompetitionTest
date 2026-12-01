# ============================================================
# Titanic 生存预测 · 浅层 MLP（PyTorch）
# 用法：Kaggle Notebook 右侧 Add Data 搜索 "Titanic" 添加数据集，
#       默认路径 /kaggle/input/titanic/{train,test}.csv
# ============================================================
import os
import numpy as np
import pandas as pd
import torch

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# ---------------- 1. 读取数据 ----------------
ROOT = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(ROOT, "train.csv")
test_path = os.path.join(ROOT, "test.csv")
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)
print("train:", train_df.shape, "test:", test_df.shape)