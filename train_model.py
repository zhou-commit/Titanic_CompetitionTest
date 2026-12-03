import numpy as np
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
from features_draft import *
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

# ---------------- 3. 划分数据集 + 标准化 ----------------
# 关键习惯：scaler 只在训练集上 fit，验证集/测试集只 transform
SEED = 42
torch.manual_seed(SEED)      # 固定权重初始化 + DataLoader 的 shuffle，保证每次运行结果可复现
X_tr, X_va, y_tr, y_va = train_test_split(
    X_all[:n_train], y, test_size=0.2, stratify=y, random_state=SEED)

num_idx = [all_X.columns.get_loc(c) for c in num_cols]
scaler = StandardScaler().fit(X_tr[:, num_idx])
X_tr[:, num_idx] = scaler.transform(X_tr[:, num_idx])
X_va[:, num_idx] = scaler.transform(X_va[:, num_idx])
X_test[:, num_idx] = scaler.transform(X_test[:, num_idx])

# 类似于ImageFloder的封装，这里使用的是tensordataset,返回的是（特征张量，标签张量），特征张量是二维的，形状为 (batch_size, 特征数量)
train_dataset = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
val_dataset = TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va))

# 当在训练循环中迭代 train_loader时（例如 for batch in train_loader:），每次返回的是一个包含两个张量的元组，特征张量同上，标签张量为（64，）
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last=False)
val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, drop_last=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ---------------- 4. 定义模型 ----------------
class TitanicMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2),  
        )
    def forward(self, x):
        return self.net(x)


model = TitanicMLP(X_all.shape[1]).to(device)     # shape[1]就是维度数量
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

# ---------------- 5. 训练循环（五件套） ----------------
EPOCHS, PATIENCE = 150, 20
scheduler = CosineAnnealingLR(optimizer, T_max=60, eta_min=1e-5)
best_auc, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0   # 最好验证AUC，最佳模型参数，最佳轮次，连续无用轮数

for epoch in range(1, EPOCHS + 1):
    # 训练模式：Dropout 生效
    model.train()
    running_loss = 0.0
    correct = 0

    for xb, yb in train_loader:          # train_loader返回的是（特征张量，标签张量）
        xb, yb = xb.to(device), yb.to(device)  # xb是特征张量，yb是标签张量

        optimizer.zero_grad()            # ① 梯度清零
        logits = model(xb)               # ② 前向传播
        loss = criterion(logits, yb)     # ③ 计算损失
        loss.backward()                  # ④ 反向传播，计算梯度
        optimizer.step()                 # ⑤ 用梯度更新权重

        correct += (logits.argmax(dim=1) == yb).sum().item()
        running_loss += loss.item() * xb.size(0)

    train_loss = running_loss / len(train_dataset)
    train_acc = correct / len(train_dataset)

    # 评估模式：Dropout关闭，且不需要建计算图
    model.eval()
    val_loss_sum, val_probs = 0.0, []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            val_loss_sum += criterion(logits, yb).item() * xb.size(0)   # val的损失累积
            val_probs.append(torch.softmax(logits, dim=1)[:, 1].cpu())  
            # 对输出施加Softmax激活函数（转为0~1之间的概率分布），并取第2列（索引为1，即预测为“生还”的概率），并将每个批次的生还概率预测结果收集到列表中

    val_probs = torch.cat(val_probs).numpy()    # 将列表中的所有概率张量拼接成一个完整的一维张量
    val_loss = val_loss_sum / len(val_dataset)    
    val_acc = accuracy_score(y_va, (val_probs >= 0.5).astype(int))  # 将概率转换为二分类标签（概率≥0.5视为生还1，否则为0）
    val_auc = roc_auc_score(y_va, val_probs)    # 计算验证集的 AUC

    cur_lr = scheduler.get_last_lr()[0]         # 用来监控余弦退火的lr的变化
    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} "
              f"| train_acc {train_acc:.4f} | val_acc {val_acc:.4f} "
              f"| val_auc {val_auc:.4f} | lr {cur_lr:.4f}")

    ''' 小数据集过拟合很快，保存最好的一轮，并做早停;其中用AUC而不是accuracy来选进行优是因为：
    验证集只有179条，accuracy差1个样本就是0.559个百分点，太容易被单点噪声带偏；AUC是连续值，对小样本波动更不敏感'''
    if val_auc > best_auc:
        best_auc = val_auc
        best_epoch, bad_epochs =  epoch, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        # detach().cpu().clone()：从计算图中分离，并将张量移动到CPU，然后进行深拷贝
    else:
        bad_epochs += 1                # 无进步轮次累加（是连续轮次，不是总轮次）
        if bad_epochs >= PATIENCE:     # 连续20个轮次都没有提升就停止
            print(f"早停于 epoch {epoch}，最佳验证 AUC {best_auc:.4f}（出现在第 {best_epoch} 轮）")
            break

    if scheduler is not None:
        scheduler.step()

# 极端情况保险：万一150轮里AUC始终没超过初始值，best_state会是None
if best_state is not None:
    model.load_state_dict(best_state)      # 将权重回滚到最佳的那一轮

# 早停时上面打印的是“当轮”分数，不一定是最佳模型的表现，这里用最佳权重在验证集上重算一次
model.eval()
with torch.no_grad():
    val_logits_best = model(torch.from_numpy(X_va).to(device))  
    best_val_loss = criterion(val_logits_best, torch.from_numpy(y_va).to(device)).item()
    best_val_probs = torch.softmax(val_logits_best, dim=1)[:, 1].cpu().numpy()
best_val_acc = accuracy_score(y_va, (best_val_probs >= 0.5).astype(int))
best_val_auc = roc_auc_score(y_va, best_val_probs)
print(f"最佳模型（epoch {best_epoch}）| val_loss {best_val_loss:.4f} "
      f"| val_acc {best_val_acc:.4f} | val_auc {best_val_auc:.4f}")

# 阈值0.5不一定最优（类别不平衡时尤其如此）：在验证集上扫一遍，挑准确率最高的阈值
threshold_grid = np.linspace(0.05, 0.95, 91)          
best_thr, best_thr_acc = 0.5, best_val_acc            
for t in threshold_grid:
    acc_t = accuracy_score(y_va, (best_val_probs >= t).astype(int))
    # 准确率并列时优先选更接近0.5的阈值，避免为了1个样本把阈值推到极端值
    if acc_t > best_thr_acc or (acc_t == best_thr_acc and abs(t - 0.5) < abs(best_thr - 0.5)):
        best_thr, best_thr_acc = t, acc_t
print(f"验证集最优阈值：{best_thr:.2f}（val_acc {best_thr_acc:.4f}，阈值 0.5 时 {best_val_acc:.4f}）")

# ---------------- 6. 测试集推理 + 生成提交文件 ----------------
model.eval()
with torch.no_grad():
    test_logits = model(torch.from_numpy(X_test).to(device))           # 输出的是未归一化的logits（418×2）
    test_probs = torch.softmax(test_logits, dim=1)[:, 1].cpu().numpy() # 沿类别归一化，取索引为1的那一列生存的概率

submission = pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": (test_probs >= best_thr).astype(int),   # 用验证集挑出的阈值，而不是死板的0.5
})
submission.to_csv("submission.csv", index=False)
print(submission.head())