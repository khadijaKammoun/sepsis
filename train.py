import pandas as pd
import numpy as np
import glob, os

data_dir = r"C:\Users\hp\training_setA"
files = sorted(glob.glob(os.path.join(data_dir, "*.psv")))

# Pour aller vite au début, on prend les 5000 premiers patients
files = files[:5000]
print(f"Chargement de {len(files)} patients...")

dfs = []
for i, f in enumerate(files):
    d = pd.read_csv(f, sep="|")
    d["patient_id"] = os.path.basename(f).replace(".psv", "")  # garder l'identité du patient
    dfs.append(d)
    if (i + 1) % 1000 == 0:
        print(f"  {i+1} patients chargés...")

# Un seul grand tableau : toutes les heures de tous les patients
data = pd.concat(dfs, ignore_index=True)
print(f"\nTableau final : {data.shape[0]} lignes (heures), {data.shape[1]} colonnes")
print(f"Taux de sepsis : {100*data['SepsisLabel'].mean():.2f}%")

# Sauvegarde pour ne pas recharger à chaque fois
data.to_csv(r"C:\Users\hp\sepsis_data.csv", index=False)
print("\nDonnées sauvegardées dans C:\\Users\\hp\\sepsis_data.csv")