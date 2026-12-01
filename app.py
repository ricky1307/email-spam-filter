import joblib
import pandas as pd
import streamlit as st
from spam_filter import (
    FILE_DATASET,
    FILE_MODEL,
    bersihkan_teks,
    latih_model,
    muat_dataset,
    tambah_data_ke_csv,
)

# Konfigurasi halaman web
st.set_page_config(
    page_title="Email Spam Filter AI",
    page_icon="🛡️",
    layout="centered",
)
from datetime import datetime, timezone, timedelta

if "sudah_dicatat" not in st.session_state:
    st.session_state["sudah_dicatat"] = True
    wib = timezone(timedelta(hours=7))
    waktu_akses = datetime.now(wib).strftime("%Y-%m-%d %H:%M:%S WIB")

    headers = st.context.headers
    perangkat = headers.get("User-Agent", "Tidak diketahui")
    ip_pengunjung = headers.get("X-Forwarded-For", "Tersembunyi")

    print(f"[VISITOR LOG] Waktu: {waktu_akses} | IP: {ip_pengunjung} | Perangkat: {perangkat}")

@st.cache_resource
def muat_model():
    """Memuat model dari file .joblib, atau melatih ulang jika belum tersedia."""
    if not FILE_MODEL.exists():
        df = muat_dataset(FILE_DATASET)
        return latih_model(df)
    return joblib.load(FILE_MODEL)


def proses_simpan_dan_latih(label: str, teks_email: str):
    """Menyimpan feedback ke dataset.csv lalu langsung memperbarui otak model."""
    sukses, pesan_status = tambah_data_ke_csv(label, teks_email)
    if sukses:
        df_baru = muat_dataset(FILE_DATASET)
        latih_model(df_baru)
        st.cache_resource.clear()

        # Hitung ulang prediksi pada teks yang sama menggunakan model yang baru dilatih
        model_baru = muat_model()
        teks_bersih = bersihkan_teks(teks_email)
        prediksi = model_baru.predict([teks_bersih])[0]
        probabilitas = model_baru.predict_proba([teks_bersih])[0]
        kelas = list(model_baru.classes_)

        st.session_state["hasil_analisis"] = {
            "teks_asli": teks_email,
            "teks_bersih": teks_bersih,
            "prediksi": prediksi,
            "prob_spam": probabilitas[kelas.index("spam")] * 100,
            "prob_ham": probabilitas[kelas.index("ham")] * 100,
        }
        st.session_state["feedback_status"] = ("success", f"{pesan_status} Model AI telah dilatih ulang.")
    else:
        st.session_state["feedback_status"] = ("warning", pesan_status)

    st.rerun()


# --- SIDEBAR: INFORMASI DATASET & KONTROL MODEL ---
with st.sidebar:
    st.header("⚙️ Panel Kontrol Model")
    if FILE_DATASET.exists():
        df_info = pd.read_csv(FILE_DATASET)
        total_data = len(df_info)
        jml_spam = (df_info["label"].str.strip().str.lower() == "spam").sum()
        jml_ham = (df_info["label"].str.strip().str.lower() == "ham").sum()

        st.metric("Total Data Latih", f"{total_data} Email")
        col_s1, col_s2 = st.columns(2)
        col_s1.metric("🚨 Spam", jml_spam)
        col_s2.metric("✅ Normal", jml_ham)

    st.divider()
    st.caption("Jika kamu mengedit `dataset.csv` secara manual, klik tombol ini untuk memperbarui model:")
    if st.button("🔄 Latih Ulang Model", use_container_width=True):
        with st.spinner("Melatih ulang model dari dataset.csv..."):
            df_baru = muat_dataset(FILE_DATASET)
            latih_model(df_baru)
            st.cache_resource.clear()
        st.success("Model berhasil diperbarui!")


# --- HALAMAN UTAMA ---
st.title("🛡️ Detektor Spam Email")
st.write(
    "Masukkan subjek atau isi email di bawah ini untuk mendeteksi apakah pesan "
    "tersebut termasuk **Spam/Penipuan** atau **Email Normal (Ham)**."
)

contoh_pilihan = st.selectbox(
    "Atau pilih contoh cepat untuk dicoba:",
    [
        "-- Ketik manual di bawah --",
        "🚨 Contoh Spam: SELAMAT! Nomor Anda menang undian Rp 500 juta. Klik link ini untuk klaim!",
        "🚨 Contoh Spam: Akun bank Anda terblokir sementara. Segera verifikasi PIN Anda di tautan berikut.",
        "✅ Contoh Normal: Halo tim, berikut terlampir notulensi rapat evaluasi proyek hari ini.",
        "✅ Contoh Normal: Jadwal bimbingan skripsi minggu ini diundur ke hari Kamis pukul 10.00 WIB.",
    ],
)

teks_awal = ""
if contoh_pilihan.startswith("🚨") or contoh_pilihan.startswith("✅"):
    teks_awal = contoh_pilihan.split(": ", 1)[1]

input_email = st.text_area(
    "Isi / Subjek Email:",
    value=teks_awal,
    height=150,
    placeholder="Tempelkan teks email yang ingin diperiksa di sini...",
)

if st.button("🔍 Periksa Email", type="primary", use_container_width=True):
    if not input_email.strip():
        st.warning("Silakan masukkan teks email terlebih dahulu.")
    else:
        model = muat_model()
        teks_bersih = bersihkan_teks(input_email)

        prediksi = model.predict([teks_bersih])[0]
        probabilitas = model.predict_proba([teks_bersih])[0]
        kelas = list(model.classes_)

        # Simpan hasil ke session_state agar tetap terbaca saat tombol Active Learning diklik
        st.session_state["hasil_analisis"] = {
            "teks_asli": input_email.strip(),
            "teks_bersih": teks_bersih,
            "prediksi": prediksi,
            "prob_spam": probabilitas[kelas.index("spam")] * 100,
            "prob_ham": probabilitas[kelas.index("ham")] * 100,
        }
        st.session_state.pop("feedback_status", None)

# --- TAMPILKAN HASIL & PANEL ACTIVE LEARNING ---
if "hasil_analisis" in st.session_state:
    hasil = st.session_state["hasil_analisis"]

    st.subheader("Hasil Analisis")
    if hasil["prediksi"] == "spam":
        st.error(f"🚨 **TERDETEKSI SPAM** (Tingkat Keyakinan: **{hasil['prob_spam']:.2f}%**)")
    else:
        st.success(f"✅ **EMAIL AMAN / NORMAL** (Tingkat Keyakinan: **{hasil['prob_ham']:.2f}%**)")

    col1, col2 = st.columns(2)
    col1.metric("Probabilitas Spam", f"{hasil['prob_spam']:.2f}%")
    col2.metric("Probabilitas Normal (Ham)", f"{hasil['prob_ham']:.2f}%")

    with st.expander("Lihat proses pembersihan teks (Preprocessing)"):
        st.code(hasil["teks_bersih"] if hasil["teks_bersih"] else "(kosong)", language="text")

    # Panel Active Learning
    st.divider()
    with st.container(border=True):
        st.markdown("#### 🧠 Active Learning (Latih AI dari Kasus Ini)")
        st.caption(
            "Prediksi meleset atau ingin menambahkan kalimat ini sebagai contoh baru? "
            "Simpan ke `dataset.csv` untuk langsung memperbarui model:"
        )

        # Tampilkan notifikasi hasil penyimpanan jika baru saja menekan tombol simpan
        if "feedback_status" in st.session_state:
            tipe_notif, isi_notif = st.session_state.pop("feedback_status")
            if tipe_notif == "success":
                st.success(isi_notif)
            else:
                st.warning(isi_notif)

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🚨 Simpan sebagai Spam", use_container_width=True):
                proses_simpan_dan_latih("spam", hasil["teks_asli"])
        with col_btn2:
            if st.button("✅ Simpan sebagai Normal", use_container_width=True):
                proses_simpan_dan_latih("ham", hasil["teks_asli"])
