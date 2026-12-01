# ============================================================
# Titanic 生存预测 · 随机森林 + 集成学习（sklearn，无 PyTorch）
# Kaggle Notebook 直接运行：Add Data 搜索 "Titanic" 添加数据集即可
# 全程 CPU，不依赖 GPU
# ============================================================

import os
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
'''一些函数的解析：fillna()用于填充缺失值，str.extract()用于正则表达式匹配，str.strip()用于去除字符串两端的空格，
   groupby()用于分组，transform()用于对分组后的数据进行操作，astype()用于转换数据类型，drop()用于删除数据，rename()用于重命名列
   merge()用于合并数据，pivot_table()用于创建透视表，sort_values()用于排序，loc[]用于定位数据，iloc[]用于按位置定位数据
   combo()用于组合数据,assign()用于添加新列''' 

SEED = 42
np.random.seed(SEED)

# ---------------- 1. 读取数据 ----------------
def find_file(name):
    """Kaggle 默认路径优先，其次当前目录，方便本地和线上通用"""
    for p in [f"/kaggle/input/titanic/{name}", name, f"./data/{name}"]:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"找不到 {name}，请改成你环境里的实际路径")

train_df = pd.read_csv(find_file("E:\\Code\\PyCharmCode\\Titanic_Competition\\train.csv"))
test_df = pd.read_csv(find_file("E:\\Code\\PyCharmCode\\Titanic_Competition\\test.csv"))
print("train:", train_df.shape, "test:", test_df.shape)

# ---------------- 2. 特征工程 ----------------
# 树模型的分数上限主要由特征决定，这一步比调参重要得多
def engineer_features(df):
    df = df.copy()

    # 从 Name 里拆头衔。Titanic 上最强的单列特征之一：Mr 生存率约 16%，Mrs 约 79%，Master（小男孩）约 57%
    title = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()

    title_map = {"Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
                 "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
    # 字典映射，将稀有头衔全部并入 Rare，否则每个稀有头衔只有 1~2 个样本，树会切出过拟合的碎片分支

    df["Title"] = title.map(title_map).fillna("Rare")    # 按字典序替换数据

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1     # 家庭成员数，自己加旁支亲戚
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)  # 判断是否单人

    # Cabin 缺 77%，直接扔掉浪费了信息：保留首字母（甲板层），缺失单独一类 "U"
    df["Deck"] = df["Cabin"].str[0].fillna("U")

    # 票价是长尾分布，log 压缩后树更容易找到有效切分点
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["FareLog"] = np.log1p(df["Fare"])                 # 对票价取对数

    df["Embarked"] = df["Embarked"].fillna("S")          # 只缺2个，填众数

    # Age 缺 177 个。按头衔分组取中位数：同为 Mr 的人群年龄分布才可比
    df["Age"] = df.groupby("Title")["Age"].transform(lambda s: s.fillna(s.median()))
    df["Age"] = df["Age"].fillna(df["Age"].median())

    # 人均票价（全家共享一张票时，总价虚高；除以家庭人数才反映真实消费水平）
    df["FarePP"] = np.log1p(df["Fare"] / df["FamilySize"].clip(lower=1))

    # 添加母亲标识（"妇女儿童优先"里女性按“是否带孩子”生存率差异巨大，带孩子的母亲获救率约 63%，无孩成年女性约 46%——这是性别内部的二次分化）     
    df["IsMother"] = (
        (df["Sex"] == "female") & (df["Parch"] > 0) &
        (df["Age"] > 18) & (df["Title"].isin(["Mrs", "Mme", "Ms"]))
    ).astype(int)

    # 添加孩童标识（男孩 Master 和女孩 Miss 待遇不同，生存率也不同
    df["IsChild"] = (df["Age"] <= 12).astype(int)
    return df

train_df = engineer_features(train_df)
test_df = engineer_features(test_df)

# ================= 同票团体特征 =================
# 原理：家人朋友共享同一张 Ticket 号 -> 按票号分组 -> 用“组内其他人的生还情况”
#        推测本人（比如丈夫遇难的家庭，妻子生还概率大降）。
# 注意：训练集和测试集要拼在一起分组！因为一家人可能一半在训练集一半在测试集,
#       分开分组会拆散家庭。这里只拼【特征列】，测试集的 Survived 本来就没有,
#       所以不存在"偷看答案"。
combo = pd.concat([train_df.drop(columns=["Survived"], errors="ignore"),  # 删除训练集的标签列，然后合并训练集与测试集的特征列
                   test_df], ignore_index=True)
y_all = pd.concat([train_df["Survived"],
                   pd.Series([np.nan] * len(test_df))], ignore_index=True) # 测试集没有标签，用NaN占位

grp = y_all.groupby(combo["Ticket"])          # 按票号分组，NaN 标签会被统计函数自动跳过
g_sum = grp.transform("sum").fillna(0)        # 组内生还人数（只出自训练集）无生还组置0
g_count = grp.transform("count")              # 组内“有标签(=在训练集)”的人数

# ★ 防自泄露的关键一步：给训练集样本算组生存率时，必须把自己排除在外！
#   否则“Mrs 生还=1”的组里，她本人的 1 直接进特征，模型等于看到了自己的答案,
#   CV 会飙到 0.95+ 但 Kaggle 上原形毕露（这就是你担心的“泄露生存标签”的常见入口）。
train_rate = (g_sum - y_all) / (g_count - 1)           # Leave-one-out(留一法)：去掉自己的组均值
test_rate  = g_sum / g_count                           # 测试集没有自己，直接用全组
combo["GroupSize"]   = grp.transform("size")           # 同行总人数（含测试集中的家人）
combo["GroupRate"]   = np.where(combo.index < len(train_df),
                                train_rate, test_rate)
combo["GroupRate"]   = combo["GroupRate"].fillna(y_all.mean())  # 独行侠(组内没有训练集同伴)填全局生还率0.384

# 按索引拆分切除特征
train_df = train_df.assign(GroupSize=combo.loc[:len(train_df)-1, "GroupSize"],
                           GroupRate=combo.loc[:len(train_df)-1, "GroupRate"])     # 切片取出前段训练集部分的新特征
test_df  = test_df.assign(GroupSize=combo.loc[len(train_df):, "GroupSize"].values,
                          GroupRate=combo.loc[len(train_df):, "GroupRate"].values) # 切片取出后段测试集部分新特征

num_cols = ["Age", "SibSp", "Parch", "FareLog", "FamilySize",
            "FarePP", "IsMother", "IsChild", "GroupSize", "GroupRate"]  # 数值型特征列表，本身就是数字，后续需进行标准化
cat_cols = ["Pclass", "Sex", "Embarked", "Title", "Deck", "IsAlone"]    # 分类型特征列表，本身是文字，需要进行one-hot编码

# 训练集和测试集拼在一起做 one-hot，保证两边列顺序、列集合完全一致。
all_df = pd.concat([train_df[num_cols + cat_cols],
                    test_df[num_cols + cat_cols]], ignore_index=True) # 不能碰标签，只拼特征，否则会造成数据泄露
all_X = pd.get_dummies(all_df, columns=cat_cols, dtype=np.float32)    # 进行独热编码  

# 分离训练集和测试集,要转化成Numpy数组才能进行划分
n_train = len(train_df)
X = all_X.iloc[:n_train].to_numpy(np.float32)
X_test = all_X.iloc[n_train:].to_numpy(np.float32)
y = train_df["Survived"].to_numpy()                                  # 提取标签，从训练集中提取标签，测试集没有所以无需提取y_test
print("特征维度:", X.shape[1])                                        # 打印特征维度,ont-hot编码后的维度会膨胀


# 无需进行数据的标准化预处理，标准化对树模型无影响。MLP需要，树不需要（这正是随机森林的重要特征之一）

# ---------------- 3. 交叉验证 ----------------
# 数据只有891行，单次 train/val 划分的结果能差 ±0.02，
# 所以用5折交叉验证取均值和标准差来比较模型，将数据分成五份，每次拿四份进行训练，一份进行验证
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

def cv_report(name, clf):
    """对同一个分类器做5折 CV，同时报ACC和AUC"""
    r = cross_validate(clf, X, y, cv=skf,
                       scoring={"acc": "accuracy", "auc": "roc_auc"})
    print(f"{name:18s} acc {r['test_acc'].mean():.4f} ± {r['test_acc'].std():.4f}"  # 输出的性能指标是（均值±标准差）
          f" | auc {r['test_auc'].mean():.4f}")
    return r["test_acc"].mean()

# ---------------- 4. 三个基模型 ----------------
rf = RandomForestClassifier(
    n_estimators=500,        # 树的数量。加树只会让方差趋近下限、不会过拟合，
                             
    max_features="sqrt",     # 每次分裂只随机看sqrt(d)列。这是随机森林和"一堆普通决策树"
                             # 的本质区别：强制每棵树看到不同的特征子集，让树的错误不相关。方差公式Var=ρσ²+(1-ρ)σ²/M，它压的就是 ρ，p是预测的相关系数
                             
    min_samples_leaf=2,      # 叶子至少2个样本。小数据上这是最有效的单树正则化,防止树为某一个幸存者单独长出一条分支
                             
    bootstrap=True,          # 每棵树用自助采样（有放回）训练，bagging 的标准做法，对应random forest
    oob_score=True,          # 每棵树没抽到的约37% 样本,[计算公式(1-1/n)^n极限等价于e^-1],作为验证集，不需要额外划分验证集就能估计泛化能力
                            
    n_jobs=-1,               # 并行CPU核心数，-1表示全部
    random_state=SEED,
)

et = ExtraTreesClassifier(   # 极端随机树，对特征的切分点也随机选，进一步降低方差
    n_estimators=500,
    max_features="sqrt",
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=SEED,
)
# 随机性更强 → 树之间更不相关（ρ 更小）→ 集成方差更低，代价是单树偏差略大（构造出来的树更浅）。
# 在 Titanic 这种小数据上它常和 RF 打平或略好。

gb = GradientBoostingClassifier(
    n_estimators=200,        # 梯度提升树，每棵新树拟合当前模型没解释掉的残差
                            
    learning_rate=0.05,      # 收缩系数：每棵树只贡献一部分，防止过拟合
    max_depth=3,             # 每棵树故意做浅（弱学习器），偏差交给"数量"去降
    subsample=0.9,           # 每轮训练只用 90% 样本，引入随机性进一步防过拟合
    random_state=SEED,
)

# ---------------- 5. 两个集成模型 ----------------
# clone 的作用：拿到参数完全相同但未训练的副本，避免这里定义的模型被集成器内部训练污染
voting = VotingClassifier(
    estimators=[("rf", clone(rf)), ("et", clone(et)), ("gb", clone(gb))],
    voting="soft",           # 软投票：平均三个模型的预测概率，而不是数硬标签的票数。概率携带置信度信息，通常比硬投票高零点几个百分点                            
)

stacking = StackingClassifier(
    estimators=[("rf", clone(rf)), ("et", clone(et)), ("gb", clone(gb))],
    final_estimator=LogisticRegression(max_iter=1000),   # 元学习器：学习"该在多大程度上信谁"
    cv=5,                    # 关键参数。元特征必须是折外（out-of-fold）预测，否则元学习器看到的是基模型在训练样本上"背过答案"的预测，最终导致严重过拟合
    stack_method="predict_proba",
)

# ---------------- 6. 逐个跑交叉验证 ----------------
print("\n===== 5 折交叉验证 =====")
scores = {
    "RandomForest":     cv_report("RandomForest", rf),
    "ExtraTrees":       cv_report("ExtraTrees", et),
    "GradientBoosting": cv_report("GradientBoosting", gb),
    "Voting(soft)":     cv_report("Voting(soft)", voting),
    "Stacking":         cv_report("Stacking", stacking),
}

# 根据字典中的分数值找出表现最好的模型名称
best_name = max(scores, key=scores.get)
print(f"\nCV 最优模型: {best_name} ({scores[best_name]:.4f})")

# ---------------- 7. 全量训练 + 特征重要性 ----------------
rf.fit(X, y)
print(f"RandomForest OOB 分数: {rf.oob_score_:.4f}")   # 输出袋外评分，就是用没抽到的约37%样本给它自己打分，直接反应泛化能力
print(f"总人数：{len(y)}  救活的人数：{int(rf.oob_score_ * len(y))}")

importance = pd.Series(rf.feature_importances_, index=all_X.columns) # 将重要性数组转换为Pandas序列，并指定特征列名为索引
importance = importance.sort_values(ascending=False)   # 按重要性从高到低排序
print("\nTop 15 特征重要性:")
print(importance.head(15).round(4))                    # 取前15个最重要的特征，并保留4位小数

# ---------------- 8. 用最优模型预测并生成提交文件 ----------------
# 生成CSV文件要放在生成图片之前，否则程序会阻塞等待清理图片窗口
final_models = {
    "RandomForest": rf, "ExtraTrees": et, "GradientBoosting": gb,
    "Voting(soft)": voting, "Stacking": stacking,      # 建立模型实例与名称的映射关系
}
best = final_models[best_name]
if best is not rf:                                     # rf上面已经在全量数据上fit过了
    best.fit(X, y)

test_proba = best.predict_proba(X_test)[:, 1]          # 用最优模型对测试集进行预测，输出每个乘客生还的概率
submission = pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": (test_proba >= 0.5).astype(int),       # 将生还概率转化为二分类标签（概率>=0.5视为生还）
})
submission.to_csv("submission.csv", index=False)       # 将结果保存为CSV文件
print("\n已生成 submission.csv")
print(submission.head())

# ---------------- 9. 绘图（放在最后：关不关窗口都不影响提交文件）----------------
import matplotlib.pyplot as plt
top = importance.head(15)[::-1]                        # 将15个特征的顺序反转
plt.figure(figsize=(8, 5))
plt.barh(top.index, top.values)
plt.xlabel("importance")
plt.title("RandomForest feature importance (top 15)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)         # 先存成图片文件，即使不盯着窗口也留了档
plt.show()                                             