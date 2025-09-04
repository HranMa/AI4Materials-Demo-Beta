import pandas as pd
df = pd.read_csv("../data/mp_sample_small.csv")
print("shape:", df.shape)
print("columns:", df.columns.tolist())
print(df.head())
print("\nmissing per column:\n", df.isnull().sum())
# 查一查公式里是否出现惰性气体（简单字符串匹配）
for el in ["He","Ne","Ar"]:
    print(el, "count in formula_pretty:", df['formula_pretty'].str.contains(el).sum())
