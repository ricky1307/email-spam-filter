# 🛡️ Detektor Spam Email

Aplikasi web klasifikasi email berbasis *Machine Learning* untuk mendeteksi pesan **Spam/Penipuan** maupun **Email Normal (Ham)** secara *real-time* menggunakan algoritma **TF-IDF Vectorizer** dan **Multinomial Naive Bayes**.

🔗 **Live Demo:** [detektor-spam-email.streamlit.app](https://detektor-spam-email.streamlit.app)

## ✨ Fitur Utama
- **Deteksi Real-Time:** Mengklasifikasikan subjek atau isi email beserta persentase probabilitas tiap kelas.
- **Text Preprocessing Otomatis:** Normalisasi huruf kecil, penggantian tautan (`url`) dan angka (`angka`), serta pembersihan tanda baca sebelum diprediksi.
- **Active Learning:** Menambahkan data latih baru langsung dari antarmuka web ke `dataset.csv` (dilengkapi proteksi anti-duplikat) dan melatih ulang model secara otomatis.
- **Manajemen Dataset Modular:** Pemisahan data latih pada file CSV (`dataset.csv`) dari logika model (`spam_filter.py`) dan antarmuka pengguna (`app.py`).

## 🛠️ Teknologi yang Digunakan
- **Python 3.12**
- **Scikit-learn** (TF-IDF & Multinomial Naive Bayes Pipeline)
- **Pandas** (Pengolahan dataset CSV)
- **Streamlit** (Antarmuka web interaktif)
- **Joblib** (Serialisasi model terlatih)

## 🚀 Cara Menjalankan di Komputer Lokal
1. Instal seluruh dependensi:
   ```bash
   pip install -r requirements.txt
