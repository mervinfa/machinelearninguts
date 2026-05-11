import pandas as pd
import re
import os

def bersihkan_teks(text):
    """Fungsi untuk membersihkan teks: case folding dan hapus simbol non-alfabet"""
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    print("Mulai proses preprocessing data...")
    
    # 1. Tentukan path file
    input_path = 'data/Dataset Mendeley.xlsx'
    output_path = 'data/dataset_bersih.csv'
    
    try:
        # Load dataset mentah
        df = pd.read_excel(input_path, sheet_name='Dataset Experimental')
        print(f"Data awal berhasil dimuat: {df.shape[0]} baris.")
    except Exception as e:
        print(f"Gagal membaca data: {e}")
        print("Pastikan kamu menjalankan perintah dari root folder proyek.")
        return

    # 2. Hapus data duplikat
    df = df.drop_duplicates()
    
    # 3. Rekayasa Fitur: Deteksi ada tidaknya foto (Imputasi/Encoding)
    df['Ada_Foto'] = df['Foto 1'].notnull().astype(int)
    
    # 4. Pembuatan Label (Biner)
    # Bintang 1-3 = Spam/Manipulasi (1), Bintang 4-5 = Asli (0)
    df['Label'] = df['Bintang'].apply(lambda x: 1 if x <= 3 else 0)
    
    # 5. Pembersihan Teks Ulasan
    df['Ulasan_Bersih'] = df['Ulasan'].apply(bersihkan_teks)
    
    # 6. Buang kolom yang sudah tidak dipakai
    kolom_buang = ['No', 'Nama', 'English Review', 'Tanggal', 'Produk', 
                   'Bintang', 'Foto 1', 'Foto 2', 'Foto 3', 'Foto 4', 'Foto 5', 'Ulasan']
    df_clean = df.drop(columns=kolom_buang, errors='ignore')
    
    # 7. Simpan dataset yang sudah bersih ke format CSV
    os.makedirs('data', exist_ok=True)
    df_clean.to_csv(output_path, index=False)
    
    print(f"Preprocessing selesai! Data akhir: {df_clean.shape[0]} baris.")
    print(f"File disimpan di: {output_path}")

if __name__ == "__main__":
    main()