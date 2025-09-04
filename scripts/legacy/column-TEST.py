import pandas as pd
df = pd.read_csv("/mnt/d/BIT/He Group/实验/tasks/AI+Materials/ML-beta/AI4Materials-Beta/data/features.csv")
print([c for c in df.columns if "electro" in c.lower() or "atomic" in c.lower()])
