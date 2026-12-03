"""Data, pelatihan model, dan penilaian risiko.
Model yang dipakai sama dengan Subbab 4.5 laporan: Random Forest (300 pohon, min_samples_leaf=5,
class_weight=balanced_subsample) dengan 20 fitur dan pembagian data 80:20 berstrata (random_state=42)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

JENIS = ["Drought", "Earthquake", "Eruption", "Flood", "Forest Fire", "Tropical Cyclone"]
VULN = {"Low": 0, "Medium": 1, "High": 2}
FITUR = ["severity_z", "log_exposed_pop", "vuln", "depth_km", "wind_kmh", "storm_surge_m", "cyclone_category", "vei", "pei",
         "log_duration", "log_gdp", "log_density", "latitude", "longitude"] + ["type_" + j for j in JENIS]
AMBANG_TINGGI = 0.46   # dari Subbab 4.5.4 (recall target 0,80 pada data latih)
AMBANG_PANTAU = 0.30   # ambang longgar (recall 0,88 pada data uji)
TIDAK_ADA = ["Off-shore", "Region/tidak teridentifikasi"]


def statistik_severity(train):
    out = {}
    for j in JENIS:
        s = train.loc[train.disaster_type == j, "severity_value"]
        out[j] = (s.mean(), s.std())
    return out


def buat_fitur(d, stat):
    """Mengubah kolom mentah menjadi 20 fitur model."""
    X = pd.DataFrame(index=d.index)
    z = pd.Series(np.nan, index=d.index)
    for j, (m, s) in stat.items():
        k = d.disaster_type == j
        if pd.notna(s) and s > 0:
            z[k] = (d.loc[k, "severity_value"] - m) / s
    X["severity_z"] = z
    X["log_exposed_pop"] = np.log1p(d.exposed_population)
    X["vuln"] = d.vulnerability.map(VULN)
    for c in ["depth_km", "wind_kmh", "storm_surge_m", "cyclone_category", "vei", "pei", "latitude", "longitude"]:
        X[c] = d[c]
    X["log_duration"] = np.log1p(d.duration_days.clip(lower=0))
    X["log_gdp"] = np.log1p(d.gdp_per_capita)
    X["log_density"] = np.log1p(d.pop_density)
    for j in JENIS:
        X["type_" + j] = (d.disaster_type == j).astype(float)
    return X[FITUR]


def kategori_siklon(angin):
    """Skala Saffir-Simpson dari kecepatan angin (km/jam); di bawah 119 km/jam tidak berkategori."""
    for batas, k in [(252, 5), (209, 4), (178, 3), (154, 2), (119, 1)]:
        if angin >= batas:
            return float(k)
    return np.nan


class Penilai:
    def __init__(self, path=None):
        if path is None:
            path = Path(__file__).parent / "data" / "kejadian.csv"
        d = pd.read_csv(path)
        y = d.high_alert.astype(int)
        tr, te = train_test_split(d.index, test_size=0.2, stratify=y, random_state=42)
        self.stat = statistik_severity(d.loc[tr])
        self.model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=-1))
        self.model.fit(buat_fitur(d.loc[tr], self.stat), y[tr])
        p = self.model.predict_proba(buat_fitur(d.loc[te], self.stat))[:, 1]
        self.uji = {"pr_auc": average_precision_score(y[te], p), "roc_auc": roc_auc_score(y[te], p), "n": len(te), "positif": int(y[te].sum()), "acak": float(y[te].mean())}
        self.ambang = {}
        for t in (AMBANG_PANTAU, AMBANG_TINGGI):
            ya = p >= t
            tp = int((ya & (y[te] == 1)).sum())
            self.ambang[t] = {"ditandai": int(ya.sum()), "tertangkap": tp, "palsu": int(ya.sum()) - tp, "recall": tp / int(y[te].sum()), "precision": tp / max(int(ya.sum()), 1)}
        # tabel negara: lokasi, PDB, kepadatan (nilai tengah dari data kejadian negara itu)
        n = d[~d.country_std.isin(TIDAK_ADA)].groupby("country_std").agg(
            lat=("latitude", "median"), lon=("longitude", "median"), gdp=("gdp_per_capita", "median"), dens=("pop_density", "median"), n=("high_alert", "size"))
        self.negara = n
        # nilai 'tipikal' tiap jenis bencana, dipakai untuk menjelaskan faktor pendorong skor
        self.tipikal = {j: d[d.disaster_type == j][["severity_value", "exposed_population", "duration_days"]].median() for j in JENIS}
        self.global_tipikal = d[["gdp_per_capita", "pop_density", "latitude", "longitude"]].median()

    def _baris(self, jenis, negara, ukuran, populasi, durasi, kedalaman):
        r = {c: np.nan for c in ["severity_value", "exposed_population", "depth_km", "wind_kmh", "storm_surge_m", "vulnerability",
                                  "cyclone_category", "vei", "pei", "gdp_per_capita", "pop_density", "latitude", "longitude"]}
        r["disaster_type"] = jenis
        r["duration_days"] = durasi
        if jenis == "Eruption":
            r["vei"] = ukuran
        else:
            r["severity_value"] = ukuran
        if jenis == "Tropical Cyclone":
            r["wind_kmh"] = ukuran
            r["cyclone_category"] = kategori_siklon(ukuran)
        if jenis == "Earthquake":
            r["depth_km"] = kedalaman
        r["exposed_population"] = populasi
        c = self.negara.loc[negara]
        r.update(gdp_per_capita=c.gdp, pop_density=c.dens, latitude=c.lat, longitude=c.lon)
        return r

    def skor(self, jenis, negara, ukuran, populasi=np.nan, durasi=0.0, kedalaman=10.0):
        r = self._baris(jenis, negara, ukuran, populasi, durasi, kedalaman)
        X = buat_fitur(pd.DataFrame([r]), self.stat)
        return float(self.model.predict_proba(X)[:, 1][0])

    def pendorong(self, jenis, negara, ukuran, populasi=np.nan, durasi=0.0, kedalaman=10.0):
        """Perkiraan: seberapa besar skor berubah bila satu kelompok faktor diganti nilai tipikal."""
        dasar = self.skor(jenis, negara, ukuran, populasi, durasi, kedalaman)
        t = self.tipikal[jenis]
        hasil = {}
        # ukuran bahaya diganti nilai tengah jenisnya
        if jenis == "Eruption":
            uk = 3.0
        else:
            uk = float(t.severity_value) if pd.notna(t.severity_value) else ukuran
        hasil["Ukuran bahaya"] = dasar - self.skor(jenis, negara, uk, populasi, durasi, kedalaman)
        if pd.notna(populasi):
            hasil["Penduduk terpapar"] = dasar - self.skor(jenis, negara, ukuran, float(t.exposed_population), durasi, kedalaman)
        # kondisi negara dan lokasi: ganti dengan nilai tengah seluruh dunia
        r = self._baris(jenis, negara, ukuran, populasi, durasi, kedalaman)
        g = self.global_tipikal
        r2 = dict(r, gdp_per_capita=g.gdp_per_capita, pop_density=g.pop_density)
        r3 = dict(r, latitude=g.latitude, longitude=g.longitude)
        for nama, rr in (("Kondisi negara (PDB dan kepadatan)", r2), ("Lokasi", r3)):
            hasil[nama] = dasar - float(self.model.predict_proba(buat_fitur(pd.DataFrame([rr]), self.stat))[:, 1][0])
        if durasi != t.duration_days:
            hasil["Durasi"] = dasar - self.skor(jenis, negara, ukuran, populasi, float(t.duration_days), kedalaman)
        return dasar, hasil
