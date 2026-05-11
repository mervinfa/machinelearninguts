import pandas as pd
import numpy as np
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from imblearn.over_sampling import SMOTE

def train():
    print("Mulai melatih model Multinomial Naive Bayes...")
    
    # 1. Load Data Bersih
    df = pd.read_csv('data/dataset_bersih.csv').fillna('')
    X_text = df['Ulasan_Bersih']
    X_numeric = df[['Ada_Foto', 'Panjang_Kata', 'Bintang']].values
    y = df['Label']

    # 2. Transformasi Teks ke TF-IDF
    tfidf = TfidfVectorizer(max_features=1000)
    X_tfidf = tfidf.fit_transform(X_text).toarray()
    
    # 3. Gabungkan Fitur Teks dan Numerik
    X_final = np.hstack((X_tfidf, X_numeric))

    # 4. Penanganan Class Imbalance dengan SMOTE
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_final, y)

    # 5. Pelatihan Model Naive Bayes
    model = MultinomialNB(alpha=1.0)
    model.fit(X_res, y_res)
    
    # 6. Simpan Model Terbaik ke Folder 'models'
    os.makedirs('models', exist_ok=True)
    output_path = 'models/nb_model.joblib'
    joblib.dump(model, output_path)
    
    print(f"Model Naive Bayes berhasil dilatih dan disimpan di {output_path}!")

if __name__ == "__main__":
    train()