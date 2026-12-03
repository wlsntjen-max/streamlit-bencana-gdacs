"""Penyaring Awal Kejadian Bencana (GDACS) - aplikasi Streamlit untuk laporan DATNAL.
Jalankan lokal:  streamlit run app.py"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from model import AMBANG_PANTAU, AMBANG_TINGGI, Penilai

# Path absolut relatif ke file ini, supaya jalan di lokal maupun Streamlit Cloud (yang menjalankan dari root repo)
DATA = Path(__file__).parent / "data" / "kejadian.csv"

st.set_page_config(page_title="Penyaring Awal Bencana", page_icon="🌍", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.kartu {border-radius: 14px; padding: 20px 22px; margin-bottom: 10px;}
.kartu h2 {margin: 0 0 4px 0; font-size: 1.45rem;}
.kartu p {margin: 0; font-size: 0.95rem;}
.merah {background: #FDECEA; border-left: 8px solid #D62828;}
.kuning {background: #FFF4E0; border-left: 8px solid #F4A261;}
.hijau {background: #E8F5EE; border-left: 8px solid #2A9D8F;}
.skala {position: relative; height: 14px; border-radius: 7px; margin: 18px 0 4px 0;
        background: linear-gradient(90deg, #2A9D8F 0%, #2A9D8F 30%, #F4A261 30%, #F4A261 46%, #D62828 46%, #D62828 100%);}
.penanda {position: absolute; top: -6px; width: 4px; height: 26px; background: #1F2933; border-radius: 2px;}
.label-skala {display: flex; justify-content: space-between; font-size: 0.75rem; color: #52606D;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Menyiapkan model (sekitar 10 detik pertama kali)...")
def muat_penilai():
    return Penilai(str(DATA))


P = muat_penilai()

# Pengaturan input untuk tiap jenis bencana: nama, label ukuran bahaya, rentang, bantuan
BAHAYA = {
    "Earthquake": dict(nama="Gempa bumi", label="Magnitudo gempa", min=4.0, max=9.5, awal=6.0, langkah=0.1, fmt="%.1f",
                       bantu="Gempa di bawah 5 sangat umum dan jarang parah; di atas 7 sudah besar.", pop=50_000),
    "Tropical Cyclone": dict(nama="Siklon tropis / topan", label="Kecepatan angin maksimum (km/jam)", min=50.0, max=350.0, awal=150.0, langkah=5.0, fmt="%.0f",
                             bantu="Badai kuat mulai sekitar 120 km/jam; di atas 250 km/jam termasuk sangat ekstrem.", pop=500_000),
    "Flood": dict(nama="Banjir", label="Indeks keparahan banjir (skala GDACS)", min=2.0, max=9.0, awal=5.5, langkah=0.1, fmt="%.1f",
                  bantu="Skala bawaan GDACS: sekitar 4 banjir kecil, 5-6 sedang, 7 ke atas besar.", pop=None),
    "Drought": dict(nama="Kekeringan", label="Luas wilayah terdampak (km²)", min=1_000.0, max=2_000_000.0, awal=70_000.0, langkah=1_000.0, fmt="%.0f",
                    bantu="Nilai umum sekitar 35.000 sampai 140.000 km².", pop=None),
    "Forest Fire": dict(nama="Kebakaran hutan", label="Luas area terbakar (hektar)", min=500.0, max=400_000.0, awal=8_000.0, langkah=500.0, fmt="%.0f",
                        bantu="Kebanyakan kejadian sekitar 5.000 sampai 14.000 hektar.", pop=None),
    "Eruption": dict(nama="Letusan gunung api", label="Indeks letusan (VEI, 0-8)", min=0.0, max=8.0, awal=3.0, langkah=1.0, fmt="%.0f",
                     bantu="VEI 0-2 kecil, 3-4 sedang, 5 ke atas sangat besar.", pop=500_000),
}
CONTOH = {
    "Siklon kuat, Filipina": ("Tropical Cyclone", "Philippines", 220.0, 1_500_000),
    "Gempa M6, Indonesia": ("Earthquake", "Indonesia", 6.0, 100_000),
    "Gempa M5, Jepang": ("Earthquake", "Japan", 5.0, 30_000),
    "Banjir besar, Pakistan": ("Flood", "Pakistan", 7.0, None),
}
negara_list = sorted(P.negara.index)
koma = lambda v: f"{v:.2f}".replace(".", ",")   # angka desimal pakai koma

# nilai awal
st.session_state.setdefault("jenis", "Earthquake")
st.session_state.setdefault("negara", "Indonesia")


def pakai_contoh(nama):
    jenis, negara, ukuran, pop = CONTOH[nama]
    st.session_state["jenis"] = jenis
    st.session_state["negara"] = negara
    st.session_state[f"ukuran_{jenis}"] = ukuran
    if pop is not None:
        st.session_state["pop_tahu"] = True
        st.session_state[f"pop_{jenis}"] = int(pop)
    st.session_state["durasi"] = 0


st.title("🌍 Penyaring Awal Kejadian Bencana")
st.markdown("Perkirakan apakah sebuah kejadian bencana berpotensi mencapai **alert Orange atau Red** (tingkat tinggi) menurut GDACS, "
            "sehingga bisa diprioritaskan untuk ditinjau lebih dulu.")

tab_pred, tab_tentang = st.tabs(["Prediksi", "Tentang model"])

with tab_pred:
    st.caption("Belum punya data? Coba salah satu contoh:")
    kolom_contoh = st.columns(len(CONTOH))
    for k, nama in zip(kolom_contoh, CONTOH):
        k.button(nama, on_click=pakai_contoh, args=(nama,), width="stretch")

    kiri, kanan = st.columns([1, 1], gap="large")

    with kiri:
        st.subheader("1. Isi data kejadian")
        jenis = st.selectbox("Jenis bencana", list(BAHAYA), format_func=lambda j: BAHAYA[j]["nama"], key="jenis")
        cfg = BAHAYA[jenis]
        negara = st.selectbox("Negara", negara_list, key="negara", help="Nama negara mengikuti data GDACS (bahasa Inggris).")
        c = P.negara.loc[negara]
        info = []
        info.append(f"PDB per kapita sekitar US$ {c.gdp:,.0f}".replace(",", ".") if pd.notna(c.gdp) else "data PDB tidak tersedia")
        info.append(f"kepadatan sekitar {c.dens:,.0f} orang/km²".replace(",", ".") if pd.notna(c.dens) else "data kepadatan tidak tersedia")
        st.caption("Terisi otomatis: " + "; ".join(info) + ".")

        ukuran = st.number_input(cfg["label"], min_value=cfg["min"], max_value=cfg["max"], value=cfg["awal"],
                                 step=cfg["langkah"], format=cfg["fmt"], key=f"ukuran_{jenis}", help=cfg["bantu"])
        populasi = np.nan
        if cfg["pop"] is not None:
            tahu = st.checkbox("Jumlah penduduk terpapar sudah diketahui", value=True, key="pop_tahu")
            if tahu:
                populasi = float(st.number_input("Jumlah penduduk terpapar (orang)", min_value=0, max_value=100_000_000,
                                                 value=cfg["pop"], step=10_000, key=f"pop_{jenis}",
                                                 help="Perkiraan jumlah orang di area yang terkena, sebagaimana dilaporkan GDACS."))
        else:
            st.caption("Untuk jenis bencana ini GDACS tidak mencatat jumlah penduduk terpapar, jadi kolom itu tidak dipakai.")
        with st.expander("Opsi lanjutan (boleh dilewati)"):
            durasi = st.number_input("Lama kejadian (hari)", min_value=0, max_value=3000, value=0, step=1, key="durasi",
                                     help="Isi 0 bila kejadian baru terjadi atau belum diketahui lamanya.")
            kedalaman = 10.0
            if jenis == "Earthquake":
                kedalaman = float(st.number_input("Kedalaman gempa (km)", min_value=0.0, max_value=700.0, value=10.0, step=1.0, key="depth"))

    skor, pendorong = P.pendorong(jenis, negara, float(ukuran), populasi, float(durasi), kedalaman)

    with kanan:
        st.subheader("2. Hasil")
        if skor >= AMBANG_TINGGI:
            kelas, judul, isi = "merah", "Risiko tinggi: prioritaskan untuk ditinjau", "Kejadian dengan ciri seperti ini cukup sering berakhir sebagai Orange/Red."
        elif skor >= AMBANG_PANTAU:
            kelas, judul, isi = "kuning", "Perlu dipantau", "Ada kemungkinan menjadi Orange/Red. Pantau perkembangannya dan tinjau bila ada tambahan informasi."
        else:
            kelas, judul, isi = "hijau", "Risiko rendah", "Ciri kejadian ini lebih mirip kejadian yang berakhir Green."
        st.markdown(f'<div class="kartu {kelas}"><h2>{judul}</h2><p>{isi}</p></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="skala"><div class="penanda" style="left: calc({min(skor, 1) * 100:.1f}% - 2px)"></div></div>'
                    '<div class="label-skala"><span>0</span><span>batas pantau 0,30</span><span>batas tinggi 0,46</span><span>1</span></div>',
                    unsafe_allow_html=True)
        st.metric("Skor risiko model", f"{skor:.2f}".replace(".", ","), help="Skor 0 sampai 1. Ini skor model, bukan peluang sebenarnya. Lihat tab 'Tentang model'.")

        st.markdown("**Apa yang mendorong skor ini?**")
        dr = pd.DataFrame({"Faktor": list(pendorong), "Pengaruh": list(pendorong.values())})
        dr["Arah"] = np.where(dr.Pengaruh >= 0, "Menaikkan skor", "Menurunkan skor")
        batas = max(0.1, float(dr.Pengaruh.abs().max()) * 1.15)
        grafik = alt.Chart(dr).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Faktor:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X("Pengaruh:Q", title="Perubahan skor dibanding kejadian tipikal", scale=alt.Scale(domain=[-batas, batas])),
            color=alt.Color("Arah:N", scale=alt.Scale(domain=["Menaikkan skor", "Menurunkan skor"], range=["#D62828", "#2A9D8F"]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Faktor", alt.Tooltip("Pengaruh:Q", format="+.2f")]).properties(height=alt.Step(34))
        st.altair_chart(grafik, width="stretch")
        st.caption("Perkiraan sederhana: tiap faktor diganti nilai tipikal lalu dilihat seberapa besar skor berubah. Faktor yang saling terkait dapat bergeser.")

    st.info("Alat bantu penyaringan awal, bukan pengganti alert resmi GDACS atau penilaian ahli. Model belajar dari 26.169 kejadian GDACS tahun 2000-2025.")

with tab_tentang:
    st.subheader("Untuk apa aplikasi ini?")
    st.markdown(
        "Lembaga koordinasi bencana harus memilih kejadian mana yang ditinjau lebih dulu, padahal kejadian yang paling sering terjadi (misalnya gempa bumi) "
        "justru jarang menjadi parah. Aplikasi ini menjadi **penyaring awal**: dari ciri kejadian, model memberi skor seberapa mirip kejadian itu dengan "
        "kejadian yang berakhir Orange/Red pada data 2000-2025.")
    st.subheader("Cara membaca skor")
    u = P.uji
    a_t, a_p = P.ambang[AMBANG_TINGGI], P.ambang[AMBANG_PANTAU]
    tabel = pd.DataFrame([
        {"Batas skor": "0,46 atau lebih (risiko tinggi)", "Orange/Red yang tertangkap": f"{a_t['tertangkap']} dari {u['positif']} ({a_t['recall']*100:.0f}%)",
         "Kejadian ditandai": a_t["ditandai"], "Alarm palsu": a_t["palsu"], "Ketepatan tanda": f"sekitar {a_t['precision']*100:.0f}%"},
        {"Batas skor": "0,30 atau lebih (pantau)", "Orange/Red yang tertangkap": f"{a_p['tertangkap']} dari {u['positif']} ({a_p['recall']*100:.0f}%)",
         "Kejadian ditandai": a_p["ditandai"], "Alarm palsu": a_p["palsu"], "Ketepatan tanda": f"sekitar {a_p['precision']*100:.0f}%"}])
    st.dataframe(tabel, hide_index=True, width="stretch")
    st.caption(f"Diuji pada {u['n']:,} kejadian yang tidak dipakai saat melatih model ({u['positif']} di antaranya Orange/Red).".replace(",", "."))
    st.markdown(
        f"- Skor **bukan peluang sebenarnya**. Model dilatih dengan pembobotan kelas agar kejadian langka tetap diperhatikan, sehingga skornya lebih tinggi daripada peluang asli.\n"
        f"- Kemampuan model: PR-AUC {koma(u['pr_auc'])} (tebakan acak hanya {koma(u['acak'])}) dan ROC-AUC {koma(u['roc_auc'])}. Artinya model jauh lebih baik daripada menebak.\n"
        "- Dengan batas 0,30, model menangkap sekitar 9 dari 10 kejadian Orange/Red dengan meninjau sekitar 9% kejadian, tetapi sekitar tiga dari empat tanda adalah alarm palsu.")
    st.subheader("Keterbatasan yang perlu diingat")
    st.markdown(
        "- **Dekat dengan cara alert dihitung.** Ukuran bahaya dan jumlah penduduk terpapar ikut menentukan alert GDACS, sehingga sebagian kemampuan model mencerminkan cara alert disusun.\n"
        "- **Data langka.** Hanya 2,6% kejadian berstatus Orange/Red, sehingga hasil untuk jenis bencana yang kejadiannya sedikit (erupsi, kekeringan) kurang stabil.\n"
        "- **Gempa bumi paling sulit.** Model hanya menemukan sekitar separuh gempa Orange/Red pada batas standar; gunakan batas 0,30 dan tinjau manual gempa yang memaparkan banyak orang.\n"
        "- **Belum diuji ke masa depan.** Data dibagi acak, bukan menurut waktu, dan pencatatan GDACS berubah selama 2000-2025.\n"
        "- **Lokasi diperkirakan** dari titik tengah kejadian di negara yang dipilih, dan PDB serta kepadatan memakai nilai tengah negara itu.")
