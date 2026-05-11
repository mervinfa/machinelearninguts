import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

def evaluate():
    print("Mulai proses evaluasi model...")
    
    # 1. Load data
    try:
        df = pd.read_csv('data/dataset_bersih.csv').fillna('')
    except FileNotFoundError:
        print("Error: File 'data/dataset_bersih.csv' tidak ditemukan di folder data/.")
        return

    # --- FITUR PENDETEKSI KOLOM OTOMATIS ---
    # Ini akan mencegah program crash (KeyError) dan memberitahumu nama kolom yang asli
    print("\n[INFO] Kolom yang tersedia di file CSV-mu:")
    print(df.columns.tolist())
    print("-" * 40)
    
    kolom_teks = 'Ulasan_Bersih' 
    kolom_numerik = ['Ada_Foto', 'Panjang_Kata', 'Bintang'] 
    kolom_label = 'Label' 

    for col in kolom_numerik + [kolom_teks, kolom_label]:
        if col not in df.columns:
            print(f"\n[GAGAL] Kolom '{col}' tidak ditemukan!")
            print(f"Solusi: Ubah nama '{col}' di baris 24-26 kode evaluate.py agar sesuai dengan [INFO] di atas.")
            return

    # 2. Transformasi menggunakan model TF-IDF yang sudah dilatih
    try:
        tfidf = joblib.load('models/tfidf_vectorizer.joblib')
    except FileNotFoundError:
        print("\n[GAGAL] File 'models/tfidf_vectorizer.joblib' tidak ditemukan!")
        print("Solusi: Jalankan dulu file train_naive_bayes.py atau train_decision_tree.py")
        return

    X_tfidf = tfidf.transform(df[kolom_teks]).toarray()
    X_numeric = df[kolom_numerik].values
    X_final = np.hstack((X_tfidf, X_numeric))
    y = df[kolom_label]
    
    # 3. Split data (Kita hanya butuh data uji / test set 20%)
    _, X_test, _, y_test = train_test_split(X_final, y, test_size=0.2, random_state=42, stratify=y)

    # 4. Daftar model yang akan dievaluasi
    model_files = {
        "Naive Bayes": 'models/nb_model.joblib',
        "Decision Tree": 'models/dt_model.joblib',
        "KNN": 'models/knn_model.joblib'
    }

    best_f1 = 0
    best_name = ""
    best_model = None

    # 5. Looping untuk mengevaluasi tiap model
    for name, path in model_files.items():
        try:
            model = joblib.load(path)
            y_pred = model.predict(X_test)
            
            score = f1_score(y_test, y_pred, average='weighted') 
            
            print(f"\n--- HASIL EVALUASI {name.upper()} ---")
            print(classification_report(y_test, y_pred))
            
          
            if score > best_f1:
                best_f1 = score
                best_name = name
                best_model = model
        except FileNotFoundError:
            print(f"\n--- {name} ---")
            print(f"File {path} tidak ditemukan. Pastikan kamu sudah melatih model ini.")

    # 6. Simpan model pemenang sebagai 'best_model.joblib'
    if best_model is not None:
        joblib.dump(best_model, 'models/best_model.joblib')
        print(f"\n=======================================================")
        print(f"🏆 MODEL TERBAIK: {best_name}")
        print(f"F1-Score Gabungan : {best_f1:.2f}")
        print(f"Status            : Telah disalin ke 'best_model.joblib'")
        print(f"=======================================================")

if __name__ == "__main__":
    evaluate()