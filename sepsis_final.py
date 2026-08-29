import pandas as pd
import numpy as np
import glob, os
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
import lightgbm as lgb
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 1. CHARGEMENT + FEATURES TEMPORELLES
# ----------------------------------------------------------------------
def load_hospital(data_dir, n_patients=5000):
    files = sorted(glob.glob(os.path.join(data_dir, "*.psv")))[:n_patients]
    dfs = []
    for f in files:
        d = pd.read_csv(f, sep="|")
        d["patient_id"] = os.path.basename(f).replace(".psv", "")
        dfs.append(d)
    data = pd.concat(dfs, ignore_index=True)
    vital_cols = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
    g = data.groupby("patient_id")
    new = {}
    for col in vital_cols:
        new[f"{col}_diff"] = g[col].diff()
        new[f"{col}_mean6"] = g[col].transform(lambda s: s.rolling(6, min_periods=1).mean())
    return pd.concat([data, pd.DataFrame(new)], axis=1)

print("Loading hospital A...")
A = load_hospital(r"C:\Users\hp\training_setA", n_patients=5000)
print("Loading hospital B...")
B = load_hospital(r"C:\Users\hp\training_setB", n_patients=5000)

feature_cols = [c for c in A.columns if c not in ["SepsisLabel", "patient_id"]]
X_A, y_A, groups_A = A[feature_cols], A["SepsisLabel"], A["patient_id"]
X_B, y_B = B[feature_cols], B["SepsisLabel"]

# ----------------------------------------------------------------------
# 2. BASELINE : split patient sur A
# ----------------------------------------------------------------------
sp = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr, te = next(sp.split(X_A, y_A, groups_A))
neg, pos = (y_A.iloc[tr] == 0).sum(), (y_A.iloc[tr] == 1).sum()

def make_model():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                              scale_pos_weight=neg/pos, random_state=42, verbose=-1)

model_A = make_model().fit(X_A.iloc[tr], y_A.iloc[tr])
proba_A = model_A.predict_proba(X_A.iloc[te])[:, 1]
auprc_A = average_precision_score(y_A.iloc[te], proba_A)
auroc_A = roc_auc_score(y_A.iloc[te], proba_A)

# ----------------------------------------------------------------------
# 3. GÉNÉRALISATION A -> B (entraîné sur tout A, testé sur tout B)
# ----------------------------------------------------------------------
model_full = make_model().fit(X_A, y_A)
proba_B = model_full.predict_proba(X_B)[:, 1]
auprc_B = average_precision_score(y_B, proba_B)
auroc_B = roc_auc_score(y_B, proba_B)

print("\n=== RESULTS ===")
print(f"Test on A (same hospital)  : AUPRC {auprc_A:.3f} | AUROC {auroc_A:.3f}")
print(f"Test on B (other hospital) : AUPRC {auprc_B:.3f} | AUROC {auroc_B:.3f}")
print(f"Sepsis rate  A: {y_A.mean():.3f}  B: {y_B.mean():.3f}")
print(f"AUPRC drop A->B: {100*(auprc_A-auprc_B)/auprc_A:.0f}%")

# ----------------------------------------------------------------------
# 4. FIGURES
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 4a. Importance des features (top 15)
imp = pd.Series(model_A.feature_importances_, index=feature_cols).sort_values(ascending=False).head(15)
axes[0].barh(imp.index[::-1], imp.values[::-1], color="#7A2E3C")
axes[0].set_title("Top 15 features driving sepsis prediction")
axes[0].set_xlabel("Importance (LightGBM)")

# 4b. Courbes PR : A vs B (le résultat de généralisation)
for proba, y_true, label, color in [
    (proba_A, y_A.iloc[te], f"Hospital A (AUPRC {auprc_A:.3f})", "#7A2E3C"),
    (proba_B, y_B, f"Hospital B (AUPRC {auprc_B:.3f})", "#2E6E7A")]:
    prec, rec, _ = precision_recall_curve(y_true, proba)
    axes[1].plot(rec, prec, lw=2, label=label, color=color)
axes[1].axhline(y_A.mean(), ls="--", color="gray", label="Random")
axes[1].set_title("Cross-hospital generalization")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend()

plt.tight_layout()
plt.savefig(r"C:\Users\hp\sepsis_figure.png", dpi=150)
print("\nFigure saved: C:\\Users\\hp\\sepsis_figure.png")