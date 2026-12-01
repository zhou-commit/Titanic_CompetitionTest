import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
from features_draft import *
import torch

# ---------------- 3. 划分数据集 + 标准化 ----------------
# 关键习惯：scaler 只在训练集上 fit，验证集/测试集只 transform
SEED = 42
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
            nn.Linear(32, 2),  # 2 个 logits，配合 CrossEntropyLoss
        )

    def forward(self, x):
        return self.net(x)


model = TitanicMLP(X_all.shape[1]).to(device)     # shape[1]就是维度数量
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

# ---------------- 5. 训练循环（五件套） ----------------
EPOCHS, PATIENCE = 150, 20
best_acc, best_state, bad_epochs = 0.0, None, 0   # 最好验证准确率，最佳模型参数，无用轮数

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

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | train_loss {train_loss:.4f} | val_loss{val_loss:.4f} "
              f"| train_acc {train_acc:.4f} | val_acc {val_auc:.4f} "
              f"| val_p {np.exp(-val_loss):.4f}")

    # 小数据集过拟合很快，保存最好的一轮，并做早停
    if val_acc > best_acc:
        best_acc, bad_epochs = val_acc, 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print(f"早停于 epoch {epoch}，最佳验证准确率 {best_acc:.4f}")
            break

model.load_state_dict(best_state)

# ---------------- 6. 测试集推理 + 生成提交文件 ----------------
model.eval()
with torch.no_grad():
    test_logits = model(torch.from_numpy(X_test).to(device))
    test_probs = torch.softmax(test_logits, dim=1)[:, 1].cpu().numpy()

submission = pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": (test_probs >= 0.5).astype(int),
})
submission.to_csv("submission.csv", index=False)
print(submission.head())