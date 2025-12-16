import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_data(input_path, output_path):
    print("Memulai proses otomatisasi preprocessing...")
    
    # 1. Cek apakah file input ada
    if not os.path.exists(input_path):
        print(f"Error: File {input_path} tidak ditemukan.")
        return

    # 2. Memuat Dataset
    print(f"Membaca data dari: {input_path}")
    df = pd.read_csv(input_path)
    
    # --- LOGIKA PREPROCESSING (Sesuai Notebook) ---
    
    # A. Handling Inconsistent Values
    if 'Accident_Severity' in df.columns:
        df['Accident_Severity'] = df['Accident_Severity'].replace('-', 'None')
    
    # B. Feature Engineering (Date Conversion)
    if 'Timestamp' in df.columns:
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%m-%Y %H:%M', errors='coerce')
        df['Hour'] = df['Timestamp'].dt.hour
        df['DayOfWeek'] = df['Timestamp'].dt.dayofweek
        # Drop kolom yang tidak relevan
        df = df.drop(columns=['Timestamp'])
    
    if 'Record_ID' in df.columns:
        df = df.drop(columns=['Record_ID'])

    # C. Encoding Data Kategorikal
    cat_columns = ['Road_ID', 'Vehicle_Type', 'Traffic_Density', 'Weather', 
                   'Road_Condition', 'Accident_Occurred', 'Accident_Severity', 
                   'Alert_Generated']
    
    le = LabelEncoder()
    for col in cat_columns:
        if col in df.columns:
            # Mengubah ke string dulu untuk menghindari error jika ada tipe data campuran
            df[col] = le.fit_transform(df[col].astype(str))

    # D. Normalisasi / Standarisasi
    num_columns = ['Latitude', 'Longitude', 'Vehicle_Count', 'Avg_Speed(km/h)', 
                   'Visibility(m)', 'temperature', 'humidity']
    
    # Pastikan kolom numerik ada sebelum di-scale
    existing_num_cols = [col for col in num_columns if col in df.columns]
    
    if existing_num_cols:
        scaler = StandardScaler()
        df[existing_num_cols] = scaler.fit_transform(df[existing_num_cols])

    # --- SIMPAN HASIL ---
    
    # Buat folder output jika belum ada
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Simpan ke CSV
    df.to_csv(output_path, index=False)
    print(f"Preprocessing selesai! Data disimpan di: {output_path}")

if __name__ == "__main__":
    # Menggunakan path relatif agar bisa jalan di komputer lokal maupun GitHub Actions
    # '..' berarti naik satu folder ke atas dari folder 'preprocessing'
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir)
    
    # Tentukan input dan output
    # Pastikan nama file CSV sesuai dengan yang ada di folder namadataset_raw
    INPUT_FILE = os.path.join(project_root, "dataset.csv") 
    OUTPUT_FILE = os.path.join(base_dir, "transportation_data_processed.csv")
    
    preprocess_data(INPUT_FILE, OUTPUT_FILE)