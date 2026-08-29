import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score
import lightgbm as lgb

data = pd.read_csv(r"C:\Users\hp\sepsis_data.csv")
print(f"Données : {data.shape[0]} heures, {data['patient_id'].nunique()} patients")

# Colonnes de mesures (on exclut les colonnes fixes et la cible)
exclude = ["SepsisLabel", "patient_id", "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
# Seulement les signaux vitaux bien remplis (la dynamique y est fiable)
vital_cols = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]

# --- FEATURES TEMPORELLES ---
# Pour chaque patient, on ajoute : la valeur précédente, la moyenne des 6 dernières heures,
# et la tendance (différence avec l'heure d'avant).
print("Construction des features temporelles (peut prendre 1-2 min)...")
g = data.groupby("patient_id")
for col in vital_cols:
    data[f"{col}_diff"] = g[col].diff()               # variation depuis l'heure précédente
    data[f"{col}_mean6"] = g[col].transform(lambda s: s.rolling(6, min_periods=1).mean())  # moyenne 6h

print(f"Nouvelles dimensions : {data.shape[1]} colonnes")

# Séparer X, y, groups
y = data["SepsisLabel"]
groups = data["patient_id"]
X = data.drop(columns=["SepsisLabel", "patient_id"])

# Split patient (même random_state pour comparer équitablement)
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
auroc = roc_auc_score(y_test, proba)

print(f"\n=== RÉSULTATS AVEC FEATURES TEMPORELLES ===")
print(f"AUPRC : {auprc:.3f}   (avant : 0.071)")
print(f"AUROC : {auroc:.3f}   (avant : 0.757)")