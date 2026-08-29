import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score
import lightgbm as lgb

# 1. Recharger les données (rapide, un seul fichier)
data = pd.read_csv(r"C:\Users\hp\sepsis_data.csv")
print(f"Données : {data.shape[0]} heures, {data['patient_id'].nunique()} patients")

# 2. Séparer features (X), cible (y), et l'identité patient (groups)
y = data["SepsisLabel"]
groups = data["patient_id"]
X = data.drop(columns=["SepsisLabel", "patient_id"])

# 3. SPLIT AU NIVEAU PATIENT (le point crucial)
#    Aucun patient ne doit être à la fois dans train ET test.
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print(f"\nTrain : {len(X_train)} heures ({groups.iloc[train_idx].nunique()} patients)")
print(f"Test  : {len(X_test)} heures ({groups.iloc[test_idx].nunique()} patients)")
print(f"Vérification : patients partagés entre train et test = "
      f"{len(set(groups.iloc[train_idx]) & set(groups.iloc[test_idx]))}")  # doit être 0

# 4. Entraîner LightGBM
#    scale_pos_weight gère le déséquilibre (les positifs sont rares)
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
model = lgb.LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    scale_pos_weight=neg / pos,   # donne plus de poids à la classe rare
    random_state=42,
)
model.fit(X_train, y_train)

# 5. Prédire et évaluer sur le test
proba = model.predict_proba(X_test)[:, 1]   # probabilité de sepsis
auprc = average_precision_score(y_test, proba)
auroc = roc_auc_score(y_test, proba)

print(f"\n=== RÉSULTATS ===")
print(f"AUPRC (le chiffre clé) : {auprc:.3f}")
print(f"AUROC                  : {auroc:.3f}")
print(f"Base rate (hasard)     : {y_test.mean():.3f}")









