
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

p=argparse.ArgumentParser()
p.add_argument("--real",required=True)
p.add_argument("--synthetic",required=True)
p.add_argument("--out",default="outputs/synthetic")
a=p.parse_args()
out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
real=pd.read_parquet(a.real); syn=pd.read_parquet(a.synthetic)
cols=[c for c in real.columns if c in syn.columns and c!="target"]
num=[c for c in cols if pd.api.types.is_numeric_dtype(real[c])]
for c in num:
    plt.figure(figsize=(6,4))
    sns.kdeplot(real[c].dropna(),label="Real")
    sns.kdeplot(syn[c].dropna(),label="Synthetic")
    plt.title(c); plt.legend(); plt.tight_layout()
    plt.savefig(out/f"{c}_distribution.png",dpi=180); plt.close()
diff=(real[num].corr()-syn[num].corr()).abs()
diff.to_csv(out/"absolute_correlation_difference.csv")
plt.figure(figsize=(13,10)); sns.heatmap(diff,cmap="magma")
plt.title("Absolute Correlation Difference"); plt.tight_layout()
plt.savefig(out/"correlation_difference.png",dpi=220); plt.close()
print("Saved:",out)
