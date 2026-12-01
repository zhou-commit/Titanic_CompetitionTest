"""
置换重要性（Permutation Importance）演示 —— 承接 Random_Forest.py

核心思想：
    模型训练好之后已经冻结不动了。我拿测试集当考卷，先把某一张卷子
    的某一列（某个特征）的值全部随机打乱（相当于把这一列的信息“撕碎”），
    再看模型准确率掉了多少。
        掉得多  ->  这个特征对“做对没见过的题（泛化）”很关键
        掉得少/不掉 ->  这个特征没什么用，或者它的作用能被别的特征替代

为什么要用它（对比不纯度重要性 feature_importances_）：
    1. 它是在【测试集】上算的 -> 衡量的是“泛化能力”，而不是“训练集上拟合了什么”
    2. 它对任何模型都适用（不依赖基尼、树结构），不会因为特征取值多就虚高
    3. 但它对【相关特征】有“集体低估”的坑 —— 这正是本文件要动手验证的东西

回答特征高度相关与重要性被低估的关联性问题：
    结论：如果两个特征高度相关，打乱其中一个，另一个往往能“顶班”，
          导致准确率几乎不掉 -> 于是这两个相关特征的重要性都被【低估】。
    适用条件：当模型确实能从“未被打乱的那个相关特征”里恢复到足够信息时才成立。
    失效情形：若两个相关特征虽相关但并不完全等价（信息不完全重叠），
              或树本来就只依赖其中一个来分裂，则被打乱的那个仍会掉分，低估不明显。
    下面第 5 步会用“分组打乱”演示如何把这个坑绕开。
"""

# ---------------- 依赖导入 ----------------
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance   # 验证重点
import pandas as pd
import matplotlib.pyplot as plt

# 中文字体设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ================= 1. 准备数据（和 Random_Forest.py 完全一致，便于对比）=================
iris = load_iris()
X, y = iris.data, iris.target
feature_names = iris.feature_names

# 划分训练/测试集。random_state 固定 -> 每次划分结果相同，实验可复现
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ================= 2. 训练模型（注意：训练只准看训练集）=================
rf_clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf_clf.fit(X_train, y_train)

# ================= 3. 先算一次基线准确率 =================
# 置换重要性衡量的是“相对基线掉多少”，所以先要有个不打的基准分
baseline = rf_clf.score(X_test, y_test)
print(f"基线测试集准确率（未打乱任何列）： {baseline:.4f}\n")

# ================= 4. 计算置换重要性（一次打乱一列）=================
# 参数逐个解释：
#   estimator          : 训练好的模型
#   X_test, y_test     : 用来评估的【测试集】——这就是“面向泛化”的关键
#   n_repeats=30       : 每一列重复打乱 30 次取平均。
#                        为什么重复？因为“随机打乱”本身有运气成分，
#                        只打一次得到的分数随机性大；多次取平均更稳。
#   random_state=42    : 固定打乱的随机种子，结果可复现
#   n_jobs=-1          : 用全部 CPU 核心并行，加速（列多/重复多时明显）
result = permutation_importance(
    rf_clf, X_test, y_test,
    n_repeats=30, random_state=42, n_jobs=-1,
)

# result 里最重要的两个字段：
#   result.importances_mean  -> 每列打乱后“平均掉了多少分”（这就是重要性本体）
#   result.importances_std   -> 每列这些次的标准差（大白话：波动大小；
#                               波动越大说明这次排序越不可靠）
# 
# 版本兼容处理（很重要，否则你可能看到一堆负数或报错）：
#   sklearn >= 1.4 引入了 importances_mode，默认 'raw'：允许出现负数
#                  （负数=打乱后反而更准，纯属噪声，说明该特征基本没用）
#   sklearn <  1.4 没有这个参数，默认把负数截断为 0（叫 'valid' 行为）
#   这里我们手动统一成 raw，让“没用/可被替代”的特征露出真面目（可能是小负数）
try:
    raw_importances = permutation_importance(
        rf_clf, X_test, y_test,             # rf_clf是训练好的模型，用于测试集上的验证
        n_repeats=30, random_state=42, n_jobs=-1,
        importances_mode='raw',          
    )
    result = raw_importances
except TypeError:
    # 旧版没有 importances_mode，直接用第一次算出的 result（负数被截成 0）
    pass

# 创建 DataFrame 便于查看（表格数据）
imp_df = pd.DataFrame({     
    '特征': feature_names,
    '置换重要性(平均掉分)': result.importances_mean,
    '波动(标准差)': result.importances_std,
}).sort_values('置换重要性(平均掉分)', ascending=False)

print("================ 单列打乱：置换重要性排序 ================")
print(imp_df.to_string(index=False))
print()

# ================= 5. 动手验证相关特征会不会被低估 =================
# 背景：petal length（花瓣长）和 petal width（花瓣宽）高度相关（r≈0.96）。
# 猜测：因为打乱一个时另一个能顶班，所以两个的“单列打乱重要性”都被压低了。
#
# 对照实验：把它们当成【一组】，同时打乱两列 —— 这样就没有“相关搭档”来顶班了，
#          模型被迫只能靠剩下的 sepal 两列，分数会掉得更多。
#
# 怎么做“同时打乱一组”？permutation_importance 只支持逐列，
# 所以这里手写一个极简版：复制测试集 -> 只把指定列打乱 -> 重新评分。
def group_permutation_importance(model, X, y, col_idx, n_repeats=30, seed=42):
    """
    把 col_idx 这一组列一起打乱，返回“基线准确率 - 打乱后准确率”的平均值。
    col_idx: 要一起打乱的列下标列表，例如 [2, 3] 表示花瓣长+花瓣宽。
    """
    import numpy as np
    rng = np.random.default_rng(seed)                   # 局部随机源，不影响全局
    base = model.score(X, y)                            # 打乱之前的基线测试集准确率
    drops = []                                          # 创建一个空列表，用于存储每次打乱后相比于基准的下降值
    for _ in range(n_repeats):                          # 循环n_repeats次，_只是用来作占位符
        X_shuf = X.copy()                               # 复制测试集
        for c in col_idx:                               # 组内每一列都各自打乱，并且循环遍历指定索引
            X_shuf[:, c] = rng.permutation(X_shuf[:, c])# 打乱指定列的值
        drops.append(base - model.score(X_shuf, y))     # 计算准确率的下降值
    return sum(drops) / len(drops)                      # 取平均

# 先确认一下这两列到底有多相关（相关系数：-1~1，越接近1表示同涨同跌）
corr = pd.DataFrame(X_test, columns=feature_names).corr().loc[
    'petal length (cm)', 'petal width (cm)'
]
print(f"petal length 与 petal width 的相关系数 ≈ {corr:.3f}（非常高，几乎信息重叠）\n")

# (a) 单列打乱时，这两个各自的重要性（从上面的表里取）
single_len = result.importances_mean[feature_names.index('petal length (cm)')]
single_wid = result.importances_mean[feature_names.index('petal width (cm)')]
# (b) 两列【一起】打乱的重要性（组方法） 
group = group_permutation_importance(rf_clf, X_test, y_test, col_idx=[2, 3])  # col_idx=[2, 3] 表示花瓣长+花瓣宽

print("================ 相关特征低估现象 对照 ================")
print(f"单独打乱 petal length 的掉分： {single_len:.4f}")
print(f"单独打乱 petal width  的掉分： {single_wid:.4f}")
print(f"两者【一起】打乱的掉分：       {group:.4f}")
print(f"两个单列之和：                 {single_len + single_wid:.4f}\n")
print("怎么看这个结果：")
print("  若『一起打乱的掉分』明显 > 『各自单打的掉分』，")
print("  就证实了你的判断——单打时相关搭档来顶班，把单个特征的重要性压低了（低估）。")
print("  注意它未必等于两者之和，因为两列信息本就重叠，合起来才是这组特征的“真实贡献”。\n")

# ================= 6. 与不纯度重要性并排对比 =================
# 这一步让你直观看到：两种方法对同一模型给出的排序可能不同。
impure = pd.Series(rf_clf.feature_importances_, index=feature_names, name='不纯度重要性')
perm = pd.Series(result.importances_mean, index=feature_names, name='置换重要性(单打)')  # 单独打乱一列
compare = pd.concat([impure, perm], axis=1).sort_values('置换重要性(单打)', ascending=False)
print("================ 两种重要性对比 ================")
print(compare.to_string())
print("\n提示：两者若排序不同，通常以【置换重要性】为准，因为它面向泛化且不受特征取值数偏置影响。")

# ================= 7. 可视化（单列打乱的置换重要性，带误差棒）=================
# 误差棒 = 每列重复打乱的波动(标准差)。棒越长 -> 这个分数越不稳定
plot_df = imp_df.sort_values('置换重要性(平均掉分)')
plt.figure(figsize=(8, 5))
plt.barh(
    plot_df['特征'],
    plot_df['置换重要性(平均掉分)'],
    xerr=plot_df['波动(标准差)'],          # 误差棒
    color='steelblue', capsize=4,         # capsize：误差棒两端小横线的长度
)
plt.xlabel('打乱该列后，准确率平均下降了多少')
plt.title('置换重要性（单列打乱，面向泛化）')
plt.axvline(0, color='gray', lw=0.8)      # 画一条 0 参考线，方便看出“负数/零”的无用特征
plt.tight_layout()
plt.show()
