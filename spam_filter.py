import re
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# Mengunci lokasi folder agar file selalu ditemukan di direktori script ini
BASE_DIR = Path(__file__).resolve().parent
FILE_DATASET = BASE_DIR / "dataset.csv"
FILE_MODEL = BASE_DIR / "model_spam.joblib"


def bersihkan_teks(teks: str) -> str:
    """Membersihkan karakter khusus dan mengubah teks menjadi huruf kecil."""
    teks = str(teks).lower()
    teks = re.sub(r"http\S+|www\S+", " url ", teks)  # Ganti link dengan token 'url'
    teks = re.sub(r"\d+", " angka ", teks)           # Ganti angka dengan token 'angka'
    teks = re.sub(r"[^a-z\s]", " ", teks)            # Hapus tanda baca
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks


def muat_dataset(path_csv: Path) -> pd.DataFrame:
    """Membaca dataset dari file CSV dan membersihkan baris yang kosong."""
    if not path_csv.exists():
        raise FileNotFoundError(
            f"File '{path_csv.name}' tidak ditemukan di folder {path_csv.parent}"
        )

    df = pd.read_csv(path_csv)
    df = df.dropna(subset=["label", "pesan"]).copy()
    df["label"] = df["label"].str.strip().str.lower()

    jumlah_spam = (df["label"] == "spam").sum()
    jumlah_ham = (df["label"] == "ham").sum()
    print("=== RINGKASAN DATASET ===")
    print(f"Sumber File : {path_csv.name}")
    print(f"Total Data  : {len(df)} baris (Spam: {jumlah_spam} | Ham: {jumlah_ham})\n")
    return df


def tambah_data_ke_csv(label: str, pesan: str) -> tuple[bool, str]:
    """Menambahkan data latih baru ke dataset.csv dengan pengecekan duplikat."""
    label_bersih = label.strip().lower()
    if label_bersih not in ("spam", "ham"):
        return False, "Label tidak valid (harus 'spam' atau 'ham')."

    # Rapikan enter/spasi berlebih agar tetap satu baris rapi di CSV
    pesan_rapi = re.sub(r"\s+", " ", pesan).strip()
    if not pesan_rapi:
        return False, "Teks email kosong dan tidak bisa disimpan."

    df = pd.read_csv(FILE_DATASET) if FILE_DATASET.exists() else pd.DataFrame(columns=["label", "pesan"])

    # Cek apakah teks email sudah pernah tersimpan sebelumnya
    sudah_ada = (df["pesan"].astype(str).str.strip().str.lower() == pesan_rapi.lower()).any()
    if sudah_ada:
        return False, "Email ini sudah ada di dalam dataset.csv (duplikat diabaikan)."

    baris_baru = pd.DataFrame([{"label": label_bersih, "pesan": pesan_rapi}])
    df_terbaru = pd.concat([df, baris_baru], ignore_index=True)
    df_terbaru.to_csv(FILE_DATASET, index=False)

    return True, f"Berhasil ditambahkan ke dataset.csv sebagai '{label_bersih.upper()}'!"


def latih_model(df: pd.DataFrame) -> Pipeline:
    """Melatih pipeline TF-IDF + Multinomial Naive Bayes dan mengevaluasi akurasinya."""
    df["pesan_bersih"] = df["pesan"].apply(bersihkan_teks)

    X_train, X_test, y_train, y_test = train_test_split(
        df["pesan_bersih"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("model", MultinomialNB(alpha=0.5)),
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("=== EVALUASI MODEL ===")
    print(f"Akurasi Data Uji : {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    joblib.dump(pipeline, FILE_MODEL)
    print(f"Model berhasil diperbarui ke '{FILE_MODEL.name}'\n")
    return pipeline


def mode_interaktif(pipeline: Pipeline):
    """Menguji teks email baru secara langsung lewat terminal."""
    print("=== UJI FILTER SPAM (Ketik 'exit' untuk keluar) ===")
    while True:
        email_baru = input("\nMasukkan isi/subjek email: ").strip()
        if email_baru.lower() == "exit":
            break
        if not email_baru:
            continue

        teks_bersih = bersihkan_teks(email_baru)
        prediksi = pipeline.predict([teks_bersih])[0]
        probabilitas = pipeline.predict_proba([teks_bersih])[0]
        kelas = list(pipeline.classes_)
        skor_keyakinan = probabilitas[kelas.index(prediksi)] * 100

        status = "🚨 SPAM" if prediksi == "spam" else "✅ AMAN (HAM)"
        print(f"Hasil      : {status}")
        print(f"Keyakinan  : {skor_keyakinan:.2f}%")


if __name__ == "__main__":
    dataset = muat_dataset(FILE_DATASET)
    model_terlatih = latih_model(dataset)
    mode_interaktif(model_terlatih)