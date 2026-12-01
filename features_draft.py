import numpy as np
import pandas as pd
from data_read import train_df, test_df

# ---------------- 2. 特征工程 ----------------
# 思路和图像不同：图像靠 transforms 做增广，表格靠"造列"提供信息,df就是代表表格数据
def engineer_features(df):
    df = df.copy()

    # 从姓名里拆出头衔，这是 Titanic 最强的单列特征之一
    title = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    title_map = {"Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
                 "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
    df["Title"] = title.map(title_map).fillna("Rare")

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    df["Deck"] = df["Cabin"].str[0].fillna("U")  # 缺失单独成一类 "U"

    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["FareLog"] = np.log1p(df["Fare"])  # 票价长尾，取对数

    df["Embarked"] = df["Embarked"].fillna("S")  # 只缺 2 个

    # Age 按头衔分组用中位数补，比全局中位数合理
    df["Age"] = df.groupby("Title")["Age"].transform(lambda s: s.fillna(s.median()))
    df["Age"] = df["Age"].fillna(df["Age"].median())
    return df


train_df = engineer_features(train_df)
test_df = engineer_features(test_df)

num_cols = ["Age", "SibSp", "Parch", "FareLog", "FamilySize"]
cat_cols = ["Pclass", "Sex", "Embarked", "Title", "Deck", "IsAlone"]

# 训练集 + 测试集一起做 one-hot，保证列完全对齐
all_df = pd.concat([train_df[num_cols + cat_cols],
                    test_df[num_cols + cat_cols]], ignore_index=True)
all_X = pd.get_dummies(all_df, columns=cat_cols, dtype=np.float32)

n_train = len(train_df)                       # 训练集长度
X_all = all_X.to_numpy(np.float32)            # 所有数据的特征总和
X_test = X_all[n_train:].copy()               # 测试集特征，训练集特征 X_all[:n_train] 的补集
y = train_df["Survived"].to_numpy(np.int64)   # 训练集标签
print("特征维度:", X_all.shape[1])