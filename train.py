"""Latih model final dan simpan ke model.joblib.

Pemakaian:  python train.py [--skenario "2. Pilihan peneliti"] [--csv data/namafile.csv]
"""
import argparse
import joblib
from model_utils import find_csv, load_data, get_scenarios, fit_scenario, X_ALL

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=find_csv())
ap.add_argument("--skenario", default="1. Data penuh")
a = ap.parse_args()
assert a.csv, "Letakkan file CSV di folder data/ atau pakai --csv"

df = load_data(a.csv)
skenario, _ = get_scenarios(df)
fit = fit_scenario(skenario[a.skenario])
print(fit["kinerja"].round(4))
best = fit["kinerja"]["RMSE_LOOCV"].idxmin()
print("Model terbaik (RMSE LOOCV):", best)
joblib.dump({"skenario": a.skenario, "model_terbaik": best, "fitur": X_ALL,
             "ridge": fit["ridge"], "ols_beta": fit["ols"]["beta"].tolist(),
             "stepwise_vars": fit["sel"], "stepwise_beta": fit["step"]["beta"].tolist()}, "model.joblib")
print("Tersimpan: model.joblib")
