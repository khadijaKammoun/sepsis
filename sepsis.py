import pandas as pd
import glob
import os

data_dir = r"C:\Users\hp\training_setA"
files = glob.glob(os.path.join(data_dir, "*.psv"))
print(f"Nombre de fichiers patients trouvés : {len(files)}")

n_sepsis = 0
n_total_hours = 0
n_sepsis_hours = 0

for i, f in enumerate(files):
    df = pd.read_csv(f, sep="|")
    n_total_hours += len(df)
    n_sepsis_hours += int(df["SepsisLabel"].sum())
    if df["SepsisLabel"].max() == 1:
        n_sepsis += 1
    if (i + 1) % 2000 == 0:
        print(f"  {i+1} patients traités...")

print(f"\n=== RÉSUMÉ ===")
print(f"Patients au total         : {len(files)}")
print(f"Patients avec sepsis       : {n_sepsis} ({100*n_sepsis/len(files):.1f}%)")
print(f"Heures au total            : {n_total_hours}")
print(f"Heures avec label sepsis   : {n_sepsis_hours} ({100*n_sepsis_hours/n_total_hours:.2f}%)")