import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2

def main():
    print("--- PROSES SELEKSI ATRIBUT (CHI-SQUARE) ---")
    
    # 1. Load Data Bersih
    # Pastikan path ini sesuai jika file ini diletakkan di dalam folder src/
    df = pd.read_csv('data/dataset_bersih.csv').fillna('')
    X_text = df['Ulasan_Bersih']
    y = df['Label']

    # 2. Ekstraksi Fitur Teks menggunakan TF-IDF
    tfidf = TfidfVectorizer(max_features=1000)
    X_tfidf = tfidf.fit_transform(X_text).toarray()
    
    print(f"Jumlah dimensi fitur teks awal (TF-IDF): {X_tfidf.shape[1]} kata")

    # 3. Uji Statistik Chi-Square
    # Mencari 15 kata yang memiliki kaitan paling kuat dengan label (Asli/Spam)
    chi2_selector = SelectKBest(chi2, k=15)
    chi2_selector.fit(X_tfidf, y)
    
    # 4. Ambil nama kata-kata dan skornya
    kata_fitur = np.array(tfidf.get_feature_names_out())
    skor_chi2 = chi2_selector.scores_
    
    # 5. Gabungkan kata dan skor ke dalam DataFrame agar rapi, lalu urutkan
    df_fitur = pd.DataFrame({'Kata': kata_fitur, 'Skor_Penting': skor_chi2})
    df_fitur = df_fitur.sort_values(by='Skor_Penting', ascending=False).head(15)

    print("\n--- 15 KATA PALING BERPENGARUH (CHI-SQUARE) ---")
    print(df_fitur.to_string(index=False))
    
    print("\nKesimpulan:")
    print("Kata-kata di atas adalah fitur yang paling membedakan antara ulasan Asli dan Manipulasi.")
    print("Bukti ini memperkuat alasan mengapa TF-IDF sangat efektif untuk deteksi spam.")

if __name__ == "__main__":
    main()