import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
import lightgbm as lgb
import matplotlib.pyplot as plt

# Recharger + features temporelles ciblées (notre meilleur pipeline)
data = pd.read_csv(r"C:\Users\hp\sepsis_data.csv")
vital_cols = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]
g = data.groupby("patient_id")
new_features = {}
for col in vital_cols:
    new_features[f"{col}_diff"] = g[col].diff()
    new_features[f"{col}_mean6"] = g[col].transform(lambda s: s.rolling(6, min_periods=1).mean())
data = pd.concat([data, pd.DataFrame(new_features)], axis=1)

y = data["SepsisLabel"]
groups = data["patient_id"]
X = data.drop(columns=["SepsisLabel", "patient_id"])

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

neg = (y_train == 0).sum(); pos = (y_train == 1).sum()
model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                           scale_pos_weight=neg/pos, random_state=42)
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
auprc = average_precision_score(y_test, proba)

# --- FIGURE 1 : importance des features (top 15) ---
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(15)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].barh(importances.index[::-1], importances.values[::-1], color="#7A2E3C")
axes[0].set_title("Top 15 features — what drives sepsis prediction")
axes[0].set_xlabel("Importance (LightGBM)")

# --- FIGURE 2 : courbe précision-rappel ---
prec, rec, _ = precision_recall_curve(y_test, proba)
axes[1].plot(rec, prec, color="#7A2E3C", lw=2)
axes[1].axhline(y_test.mean(), ls="--", color="gray", label=f"Random ({y_test.mean():.3f})")
axes[1].set_title(f"Precision-Recall curve (AUPRC = {auprc:.3f})")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
axes[1].legend()

plt.tight_layout()
plt.savefig(r"C:\Users\hp\sepsis_figure.png", dpi=150)
print("Figure sauvegardée : C:\\Users\\hp\\sepsis_figure.png")
plt.show()

# Affiche aussi le top 10 en texte
print("\nTop 10 features les plus importantes :")
print(importances.head(10))