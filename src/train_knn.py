import pandas as pd
import numpy as np
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from imblearn.over_sampling import SMOTE

def train():
    print("Mulai melatih model K-Nearest Neighbors (KNN)...")
    
    # 1. Load Data
    df = pd.read_csv('data/dataset_bersih.csv').fillna('')
    X_text = df['Ulasan_Bersih']
    X_numeric = df[['Ada_Foto', 'Panjang_Kata', 'Bintang']].values
    y = df['Label']

    # 2. TF-IDF Vectorization
    tfidf = TfidfVectorizer(max_features=1000)
    X_tfidf = tfidf.fit_transform(X_text).toarray()
    
    # 3. Gabung Fitur Teks dan Numerik
    X_final = np.hstack((X_tfidf, X_numeric))

    # 4. Handling Imbalance dengan SMOTE
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_final, y)

    # 5. Training Model KNN
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_res, y_res)
    
    # 6. Simpan Model dan TF-IDF
    os.makedirs('../models', exist_ok=True)
    joblib.dump(model, '../models/knn_model.joblib')
    
    # Simpan juga TF-IDF Vectorizer-nya di sini
    joblib.dump(tfidf, '../models/tfidf_vectorizer.joblib')
    
    print("Model KNN berhasil dilatih dan disimpan di folder models!")

if __name__ == "__main__":
    train()