import pandas as pd
import numpy as np
import glob, os
from sklearn.metrics import average_precision_score, roc_auc_score
import lightgbm as lgb

def load_hospital(data_dir, n_patients=5000):
    """Charge n patients d'un hôpital, ajoute les features temporelles ciblées."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.psv")))[:n_patients]
    dfs = []
    for f in files:
        d = pd.read_csv(f, sep="|")
        d["patient_id"] = os.path.basename(f).replace(".psv", "")
        dfs.append(d)
    data = pd.concat(dfs, ignore_index=True)

    # mêmes features temporelles que notre meilleur pipeline
    vital_cols = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
    g = data.groupby("patient_id")
    new = {}
    for col in vital_cols:
        new[f"{col}_diff"] = g[col].diff()
        new[f"{col}_mean6"] = g[col].transform(lambda s: s.rolling(6, min_periods=1).mean())
    data = pd.concat([data, pd.DataFrame(new)], axis=1)
    return data

print("Chargement hôpital A (train)...")
A = load_hospital(r"C:\Users\hp\training_setA", n_patients=5000)
print("Chargement hôpital B (test)...")
B = load_hospital(r"C:\Users\hp\training_setB", n_patients=5000)

# Aligner les colonnes (au cas où)
feature_cols = [c for c in A.columns if c not in ["SepsisLabel", "patient_id"]]

X_A, y_A = A[feature_cols], A["SepsisLabel"]
X_B, y_B = B[feature_cols], B["SepsisLabel"]

# Entraîner UNIQUEMENT sur A
neg, pos = (y_A == 0).sum(), (y_A == 1).sum()
model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                           scale_pos_weight=neg/pos, random_state=42)
model.fit(X_A, y_A)

# Tester sur A (référence) ET sur B (généralisation)
# Pour A, on garde un split patient honnête
from sklearn.model_selection import GroupShuffleSplit
sp = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr, te = next(sp.split(X_A, y_A, A["patient_id"]))
model_A = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                             scale_pos_weight=neg/pos, random_state=42)
model_A.fit(X_A.iloc[tr], y_A.iloc[tr])

proba_A = model_A.predict_proba(X_A.iloc[te])[:, 1]
proba_B = model.predict_proba(X_B)[:, 1]

print("\n=== GÉNÉRALISATION HÔPITAL A → B ===")
print(f"Test sur A (même hôpital)  : AUPRC {average_precision_score(y_A.iloc[te], proba_A):.3f} | "
      f"AUROC {roc_auc_score(y_A.iloc[te], proba_A):.3f}")
print(f"Test sur B (autre hôpital) : AUPRC {average_precision_score(y_B, proba_B):.3f} | "
      f"AUROC {roc_auc_score(y_B, proba_B):.3f}")
print(f"\nTaux de sepsis A : {y_A.mean():.3f}  |  B : {y_B.mean():.3f}")