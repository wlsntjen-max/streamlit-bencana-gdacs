# Penyaring Awal Kejadian Bencana (GDACS)

Praktikum IS388 Course 13 (Evaluation and Deployment): evaluasi model Random Forest dan deployment memakai Streamlit.

**Demo:** (isi dengan link `https://nama-app.streamlit.app` setelah deploy)

## Struktur repo
```
.
├── Evaluasi_Model.ipynb      # evaluasi: metode, angka, underfit/overfit/good fit
├── README.md
├── .gitignore
└── app/
    ├── app.py                # tampilan Streamlit (Main file path saat deploy)
    ├── model.py              # data, pelatihan model, penilaian risiko
    ├── requirements.txt
    ├── data/kejadian.csv     # data GDACS 2000-2025
    └── .streamlit/config.toml
```

## Jalankan di komputer
```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud (gratis)
1. Push seluruh isi folder ini ke repo GitHub **public** (branch `main`).
2. Buka https://share.streamlit.io lalu login dengan GitHub.
3. Klik **Create app** -> pilih repo dan branch `main`.
4. **Main file path: `app/app.py`**.
5. Klik **Deploy**, tunggu beberapa menit sampai link muncul.
6. Salin link ke README ini dan ke dokumen praktikum.

Catatan: app "tidur" kalau lama tidak dibuka; klik *Wake up* dan tunggu sekitar 10 detik karena model dilatih saat pertama dimuat.
