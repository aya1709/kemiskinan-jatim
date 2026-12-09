# Dashboard Kemiskinan Jawa Timur (Flask)

Dashboard web dari notebook `analisis_kemiskinan_jawa_timur.ipynb`: EDA, OLS, Stepwise (AIC), Ridge,
evaluasi LOOCV, diagnostik asumsi, tiga skenario outlier, dan simulator estimasi.

## Struktur
```
app.py            # aplikasi Flask (5 halaman)
model_utils.py    # fungsi analisis dari notebook
train.py          # opsional: simpan model final ke model.joblib
templates/        # tampilan HTML
data/             # dataset CSV (file .csv pertama di folder ini dipakai)
requirements.txt  Procfile  .vscode/launch.json
```

## Menjalankan di VS Code
1. Ekstrak zip, lalu **File > Open Folder** dan pilih folder `kemiskinan-jatim`.
2. Buka terminal VS Code (**Ctrl+`**) dan buat environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. Tekan **Ctrl+Shift+P > Python: Select Interpreter**, pilih interpreter `.venv`.
4. Buka `app.py`, lalu klik tombol **Run ▶** di kanan atas (atau tekan **F5**; atau di terminal: `python app.py`).
5. Buka **http://127.0.0.1:5000** di browser. Hentikan dengan **Ctrl+C** di terminal.

Semua model dihitung otomatis saat halaman pertama dibuka (sekitar 1 detik).

## Deploy (opsional)
Folder ini siap untuk Render, Railway, atau PythonAnywhere. Perintah start produksi: `gunicorn app:app` (sudah ada di `Procfile`).
Unggah seluruh folder termasuk `data/*.csv`.

## Catatan
- Kolom wajib di CSV: `Kabupaten_Kota, Miskin, TPT, RLS, UHH, PDRB_perkapita, Kota` (`ln_PDRB` dihitung otomatis jika tidak ada).
- Daftar daerah "pilihan peneliti" ada di `model_utils.py` (`EXCLUDE_PILIHAN`).
- n = 38, data lintas daerah: hasil menjelaskan hubungan, bukan prediksi presisi.
