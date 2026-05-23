# ============================================================
# SPK PENENTUAN PRIORITAS ALOKASI BANTUAN MEDIS COVID-19
# Metode: Weighted Product (WP)
# Dataset: covid_19_indonesia_time_series_all.csv
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import io

# ─────────────────────────────────────────────
# KONFIGURASI HALAMAN
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="SPK Bantuan Medis COVID-19",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────
# LOAD CUSTOM CSS DARI FILE EKSTERNAL
# ─────────────────────────────────────────────
try:
    with open("style.css", "r", encoding="utf-8") as f: 
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    st.error("⚠️ File `style.css` tidak ditemukan. Pastikan file CSS berada di folder yang sama.")

# ─────────────────────────────────────────────
# KONSTANTA KRITERIA
# ─────────────────────────────────────────────
KRITERIA = {
    "C1": {"nama": "Total Cases per Million", "kolom": "Total Cases per Million",  "tipe": "benefit"},
    "C2": {"nama": "Case Fatality Rate (%)",  "kolom": "Case Fatality Rate",        "tipe": "benefit"},
    "C3": {"nama": "Population Density",      "kolom": "Population Density",        "tipe": "benefit"},
    "C4": {"nama": "Growth Factor New Cases", "kolom": "Growth Factor of New Cases","tipe": "benefit"},
    "C5": {"nama": "Case Recovery Rate (%)",  "kolom": "Case Recovered Rate",       "tipe": "cost"},
}

# ─────────────────────────────────────────────
# LOAD & PREPROCESSING DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    """
    Membaca CSV, mengambil baris tanggal terbaru per lokasi,
    membersihkan kolom persen, dan memfilter hanya level Provinsi.
    """
    df = pd.read_csv(path)

    # Konversi kolom Date ke datetime untuk pengurutan yang benar
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=False)

    # Ambil hanya data level Provinsi (buang 'Indonesia' sebagai agregat nasional)
    df = df[df["Location Level"] == "Province"].copy()

    # Ambil baris dengan tanggal TERBARU untuk tiap Location
    df = df.sort_values("Date").groupby("Location", as_index=False).last()

    # Bersihkan kolom persentase (hapus '%' dan konversi ke float)
    for col in ["Case Fatality Rate", "Case Recovered Rate"]:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace("%", "", regex=False)
            .str.strip()
            .replace("", "0")
            .astype(float)
        )

    # Isi NaN Growth Factor dengan 1 (netral)
    df["Growth Factor of New Cases"] = df["Growth Factor of New Cases"].fillna(1.0)

    # Pastikan tidak ada nilai nol/negatif pada kriteria (hindari error pemangkatan)
    for kode, info in KRITERIA.items():
        col = info["kolom"]
        df[col] = df[col].clip(lower=0.001)

    df = df.reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# ALGORITMA WEIGHTED PRODUCT (WP)
# ─────────────────────────────────────────────
def hitung_wp(df: pd.DataFrame, bobot_raw: dict) -> pd.DataFrame:
    """
    Menjalankan metode Weighted Product:
    1. Normalisasi bobot agar total = 1
    2. Hitung Vektor S  (pangkat positif = benefit, negatif = cost)
    3. Hitung Vektor V  (S_i / sum(S))
    4. Ranking berdasarkan V
    """
    # 1. Normalisasi bobot
    total_bobot = sum(bobot_raw.values())
    bobot = {k: v / total_bobot for k, v in bobot_raw.items()}

    hasil = df[["Location"]].copy()

    # 2. Hitung Vektor S
    S = np.ones(len(df))
    for kode, info in KRITERIA.items():
        col   = info["kolom"]
        tipe  = info["tipe"]
        w     = bobot[kode]
        nilai = df[col].values.astype(float)

        if tipe == "benefit":
            S *= nilai ** w
        else:
            S *= nilai ** (-w)

    hasil["Vektor S"] = np.round(S, 6)

    # 3. Hitung Vektor V
    total_S = S.sum()
    V = S / total_S
    hasil["Vektor V"] = np.round(V, 6)

    # 4. Ranking
    hasil = hasil.sort_values("Vektor V", ascending=False).reset_index(drop=True)
    hasil.index += 1
    hasil.insert(0, "Ranking", hasil.index)

    # Tambahkan nilai kriteria per alternatif
    for kode, info in KRITERIA.items():
        hasil[info["nama"]] = df.set_index("Location").loc[hasil["Location"], info["kolom"]].values

    return hasil


# ─────────────────────────────────────────────
# HELPER: DOWNLOAD CSV
# ─────────────────────────────────────────────
def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()


# ─────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────
def main():
    # Header hero
    st.markdown('<div class="hero-title">🏥 Sistem Pendukung Keputusan</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-subtitle">'
        'Prioritas Alokasi Bantuan Medis Daerah Terdampak COVID-19 '
        '— Metode <strong>Weighted Product (WP)</strong>'
        '</div>',
        unsafe_allow_html=True
    )

    # Load data
    DATA_PATH = "covid_19_indonesia_time_series_all.csv"
    try:
        df_raw = load_data(DATA_PATH)
    except FileNotFoundError:
        st.error(
            f"⚠️ File `{DATA_PATH}` tidak ditemukan. "
            "Pastikan file berada di direktori yang sama dengan script ini."
        )
        st.stop()

    # TABS
    tab1, tab2, tab3, tab4 = st.tabs([
        "📁 Dataset Explorer",
        "⚖️ Perhitungan SPK",
        "📊 Analisis Visual",
        "👥 Profil Kelompok",
    ])

    # TAB 1 – DATASET EXPLORER
    with tab1:
        st.subheader("📁 Dataset Mentah (Tanggal Terbaru per Provinsi)")

        col_info1, col_info2, col_info3 = st.columns(3)
        col_info1.metric("Jumlah Provinsi", len(df_raw))
        col_info2.metric("Jumlah Kolom",    len(df_raw.columns))
        col_info3.metric(
            "Tanggal Data Terbaru",
            df_raw["Date"].max().strftime("%d %b %Y")
        )

        st.divider()

        lokasi_pilihan = st.multiselect(
            "Filter Provinsi (kosongkan = tampilkan semua):",
            options=sorted(df_raw["Location"].tolist()),
            default=[]
        )
        tampil_df = df_raw if not lokasi_pilihan else df_raw[df_raw["Location"].isin(lokasi_pilihan)]

        st.dataframe(tampil_df, use_container_width=True, height=480)

        st.download_button(
            label="⬇️ Unduh Dataset sebagai CSV",
            data=df_to_csv_bytes(tampil_df),
            file_name="covid_indonesia_latest.csv",
            mime="text/csv"
        )

    # TAB 2 – PERHITUNGAN SPK
    with tab2:
        st.subheader("⚖️ Konfigurasi Bobot Kriteria")
        st.caption(
            "Atur bobot relatif untuk setiap kriteria (total tidak harus 100 — "
            "akan dinormalisasi otomatis)."
        )

        col_w = st.columns(5)
        labels = list(KRITERIA.keys())
        bobot_input = {}
        for i, kode in enumerate(labels):
            info = KRITERIA[kode]
            tipe_badge = "🔺 Benefit" if info["tipe"] == "benefit" else "🔻 Cost"
            with col_w[i]:
                bobot_input[kode] = st.slider(
                    f"{kode} — {info['nama']}",
                    min_value=1, max_value=10, value=5, step=1,
                    help=f"{tipe_badge}: {info['nama']}"
                )
                st.caption(tipe_badge)

        st.divider()

        if st.button("🚀 Eksekusi Perhitungan WP"):
            with st.spinner("Menghitung Vektor S dan Vektor V …"):
                hasil_wp = hitung_wp(df_raw, bobot_input)
                st.session_state["hasil_wp"]    = hasil_wp
                st.session_state["bobot_input"] = bobot_input

        if "hasil_wp" in st.session_state:
            hasil_wp    = st.session_state["hasil_wp"]
            bobot_input = st.session_state["bobot_input"]

            top1 = hasil_wp.iloc[0]
            st.markdown(f"""
            <div class="priority-card">
                <h2>🥇 Prioritas Utama Bantuan Medis</h2>
                <p><strong>Provinsi:</strong> {top1['Location']}</p>
                <p><strong>Vektor V:</strong> {top1['Vektor V']:.6f}</p>
                <p><strong>Vektor S:</strong> {top1['Vektor S']:.6f}</p>
            </div>
            """, unsafe_allow_html=True)

            st.subheader("🏆 Top 3 Daerah Prioritas")
            col_m = st.columns(3)
            medals = ["🥇", "🥈", "🥉"]
            for i, (col, medal) in enumerate(zip(col_m, medals)):
                row = hasil_wp.iloc[i]
                col.metric(
                    label=f"{medal} Peringkat {i+1}",
                    value=row["Location"],
                    delta=f"V = {row['Vektor V']:.6f}"
                )

            st.divider()

            st.subheader("📋 Tabel Hasil Perankingan (Semua Alternatif)")
            tampil_cols = ["Ranking", "Location", "Vektor S", "Vektor V"] + \
                          [KRITERIA[k]["nama"] for k in KRITERIA]
            st.dataframe(
                hasil_wp[tampil_cols].reset_index(drop=True),
                use_container_width=True,
                height=500
            )

            st.download_button(
                label="⬇️ Unduh Hasil Perankingan sebagai CSV",
                data=df_to_csv_bytes(hasil_wp),
                file_name="hasil_perankingan_wp.csv",
                mime="text/csv",
                key="dl_hasil"
            )
        else:
            st.info("👆 Atur bobot kriteria di atas lalu klik **Eksekusi Perhitungan WP** untuk melihat hasil.")

    # TAB 3 – ANALISIS VISUAL (dengan perbaikan title font dan heatmap)
    with tab3:
        st.subheader("📊 Analisis Visual Hasil SPK")

        if "hasil_wp" not in st.session_state:
            st.warning("⚠️ Jalankan perhitungan WP di tab **Perhitungan SPK** terlebih dahulu.")
        else:
            hasil_wp    = st.session_state["hasil_wp"]
            bobot_input = st.session_state["bobot_input"]

            total_bobot = sum(bobot_input.values())
            bobot_pct   = {k: round(v / total_bobot * 100, 1) for k, v in bobot_input.items()}

            # GRAFIK 1: Bar Chart
            st.markdown("### 📊 Grafik 1 — Peringkat 10 Daerah Prioritas Tertinggi")
            top10  = hasil_wp.head(10).sort_values("Vektor V", ascending=True)
            fig_bar = go.Figure(go.Bar(
                x=top10["Vektor V"],
                y=top10["Location"],
                orientation="h",
                marker=dict(
                    color=top10["Vektor V"],
                    colorscale="Teal",
                    showscale=True,
                    colorbar=dict(title="Skor V")
                ),
                text=[f"{v:.5f}" for v in top10["Vektor V"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Vektor V: %{x:.6f}<extra></extra>"
            ))
            fig_bar.update_layout(
                title="10 Provinsi dengan Prioritas Bantuan Medis Tertinggi",
                title_font=dict(color="white", size=18),
                xaxis_title="Nilai Vektor V",
                yaxis_title="Provinsi",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.04)",
                font=dict(color="white"),
                height=480,
                margin=dict(l=20, r=20, t=60, b=30)
            )
            fig_bar.update_xaxes(gridcolor="rgba(255,255,255,0.1)")
            st.plotly_chart(fig_bar, use_container_width=True)
            st.divider()

            # GRAFIK 2: Pie Chart
            st.markdown("### 🥧 Grafik 2 — Distribusi Bobot Kriteria")
            labels_pie  = [f"{k}: {KRITERIA[k]['nama']}" for k in bobot_pct]
            values_pie  = list(bobot_pct.values())
            colors_pie  = ["#1db8a4","#2f80ed","#f2c94c","#eb5757","#bb6bd9"]
            fig_pie = go.Figure(go.Pie(
                labels=labels_pie,
                values=values_pie,
                hole=0.40,
                marker=dict(colors=colors_pie, line=dict(color="#0f2027", width=2)),
                textinfo="label+percent",
                hovertemplate="<b>%{label}</b><br>Bobot: %{value}%<extra></extra>"
            ))
            fig_pie.update_layout(
                title="Distribusi Bobot Kriteria WP",
                title_font=dict(color="white", size=18),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#FFFFFF"),
                height=420,
                legend=dict(orientation="v", x=1.02, y=0.5)
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            st.divider()

            # GRAFIK 3: Scatter Plot
            st.markdown("### 🔵 Grafik 3 — Korelasi Kepadatan Penduduk vs Skor Akhir (V)")
            col_density = KRITERIA["C3"]["kolom"]
            scatter_df  = hasil_wp.copy()
            scatter_df["Kepadatan Penduduk"] = \
                df_raw.set_index("Location").loc[scatter_df["Location"], col_density].values
            fig_scatter = px.scatter(
                scatter_df,
                x="Kepadatan Penduduk",
                y="Vektor V",
                text="Location",
                size="Vektor V",
                color="Vektor V",
                color_continuous_scale="Teal",
                hover_data={"Location": True, "Ranking": True, "Vektor V": ":.6f"},
                title="Korelasi Kepadatan Penduduk (C3) dengan Skor Akhir (V)"
            )
            fig_scatter.update_traces(textposition="top center", textfont_size=9)
            fig_scatter.update_layout(
                title_font=dict(color="white", size=18),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.04)",
                font=dict(color="#FFFFFF"),
                height=500,
                xaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                coloraxis_colorbar=dict(title="Skor V")
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
            st.divider()

            # GRAFIK 4: Heatmap dengan teks putih
            st.markdown("### 🌡️ Grafik 4 — Heatmap Nilai Kriteria Top 10")
            heat_df = hasil_wp.head(10).set_index("Location")[
                [KRITERIA[k]["nama"] for k in KRITERIA]
            ]
            heat_norm = (heat_df - heat_df.min()) / (heat_df.max() - heat_df.min() + 1e-9)
            fig_heat = px.imshow(
                heat_norm,
                text_auto=".2f",
                color_continuous_scale="RdYlGn",
                aspect="auto",
                title="Heatmap Normalisasi Nilai Kriteria (Top 10 Prioritas)"
            )
            fig_heat.update_layout(
                title_font=dict(color="white", size=18),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#FFFFFF"),
                height=420,
                coloraxis_colorbar=dict(title="Skor Norm.")
            )
            fig_heat.update_traces(textfont=dict(color="white", size=10))
            st.plotly_chart(fig_heat, use_container_width=True)

    # TAB 4 – PROFIL KELOMPOK
    with tab4:
        st.subheader("👥 Profil Kelompok")
        st.caption(
            "Tugas Akhir / Proyek SPK — Sistem Pendukung Keputusan Alokasi Bantuan Medis COVID-19"
        )

        st.divider()

        anggota = [
            {"nama": "Muhammad Wafa Akmal", "nim": "123240113"},
            {"nama": "Liu Luqyana", "nim": "123240223"},
        ]

        col_a, col_b = st.columns(2)
        cols_anggota = [col_a, col_b, col_a, col_b]
        for i, (anggota_data, col) in enumerate(zip(anggota, cols_anggota)):
            with col:
                st.markdown(f"""
                <div class="member-card">
                    <h3>👤 {anggota_data['nama']}</h3>
                    <p>🎓 <strong>NIM:</strong> {anggota_data['nim']}</p>
                </div>
                """, unsafe_allow_html=True)

        st.divider()

        st.markdown("""
        <div class="member-card">
            <h3> Information Proyek</h3>
            <p> <strong>Mata Kuliah     :</strong> Praktikum Sistem Cerdas Pendukung Keputusan</p>
            <p> <strong>Institusi       :</strong> UPN "Veteran" Yogyakarta</p>
            <p> <strong>Tahun Academic  :</strong> 2025/2026</p>
            <p> <strong>Metode          :</strong> Weighted Product (WP)</p>
            <p> <strong>Dataset         :</strong> COVID-19 Indonesia Time Series (Kaggle)</p>
            <p> <strong>Tools           :</strong> Python · Streamlit · Pandas · NumPy · Plotly</p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()