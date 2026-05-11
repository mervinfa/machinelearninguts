# Dokumentasi Proyek ML - UTS 15679

## Deskripsi
Project UTS ini bertujuan untuk mendeteksi manipulasi ulasan pada e-commerce menggunakan teknik Klasifikasi. Fitur utama melibatkan TF-IDF untuk teks, fitur numerik (panjang kata, bintang), dan penanganan ketidakseimbangan data menggunakan SMOTE.

## 🛠️ Persiapan dan Instalasi (Setup)

Proyek ini menggunakan *Virtual Environment* (`.venv`) untuk mengisolasi *library* yang digunakan. Berikut adalah langkah-langkah untuk menjalankan kode ini di komputer lokal:

**1. Menempatkan File**
Jika Anda mengunduh proyek ini, pastikan Anda membuka folder utama proyek (`ml-uts-a11202415679-MervinFauzhanAtkly`) di VS Code.

**2. Aktifkan Virtual Environment**
Jika Anda menggunakan VS Code, *virtual environment* (`.venv`) biasanya akan aktif secara otomatis saat Anda membuka terminal. Jika belum aktif, jalankan perintah ini di terminal (PowerShell):
```bash
.\.venv\Scripts\Activate.ps1

**3. Install Semua Kebutuhan Library**

pip install -r requirements.txt

**4. Menjalankan Pipeline Model**

python src/train_naive_bayes.py

// https://drive.google.com/file/d/185D8GBmB69XOpO9umlFg20y7MwSayoTf/view?usp=sharing
**link video Presentasi**