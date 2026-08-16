import pandas as pd
import numpy as np
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

def train():
    print("Mulai melatih model Decision Tree...")
    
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

    # 4. Split data DULU sebelum SMOTE (Mencegah Overfitting)
    X_train, X_test, y_train, y_test = train_test_split(X_final, y, test_size=0.2, random_state=42, stratify=y)

    # 5. Handling Imbalance dengan SMOTE (Hanya di data latih)
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    # 6. Training Model
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train_res, y_train_res)
    
    # 7. Simpan Model dan TF-IDF (ALAMAT SUDAH DIPERBAIKI)
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/dt_model.joblib')
    joblib.dump(tfidf, 'models/tfidf_vectorizer.joblib')
    
    print("Model Decision Tree berhasil dilatih dan disimpan di folder models/ !")

if __name__ == "__main__":
    train()