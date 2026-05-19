import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import argparse
 
def load_data(filepath):
    """Load dataset dari filepath yang diberikan."""
    df = pd.read_csv(filepath)
    print(f"[1] Data berhasil dimuat. Shape: {df.shape}")
    return df
 
def remove_duplicates(df):
    """Hapus baris duplikat."""
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    print(f"[2] Duplikat dihapus: {before - after} baris. Shape: {df.shape}")
    return df
 
def handle_outliers(df, numerical_cols):
    """Hapus outlier menggunakan metode IQR."""
    df_clean = df.copy()
    for col in numerical_cols:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        before = df_clean.shape[0]
        df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]
        after = df_clean.shape[0]
        print(f"   {col}: hapus {before - after} outlier")
    print(f"[3] Outlier selesai ditangani. Shape: {df_clean.shape}")
    return df_clean
 
def encode_features(df, categorical_cols):
    """One-hot encoding untuk fitur kategorikal."""
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=False)
    binary_cols = ['sex', 'fbs', 'exang', 'ca']
    for col in binary_cols:
        if col in df_encoded.columns:
            df_encoded[col] = df_encoded[col].astype(int)
    print(f"[4] Encoding selesai. Shape: {df_encoded.shape}")
    return df_encoded
 
def scale_features(df, numerical_cols):
    """Scaling fitur numerik menggunakan StandardScaler."""
    scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    print(f"[5] Scaling selesai.")
    return df_scaled
 
def split_and_save(df, output_dir, target_col='target', test_size=0.2, random_state=42):
    """Split data menjadi train dan test, lalu simpan ke CSV."""
    os.makedirs(output_dir, exist_ok=True)
 
    X = df.drop(target_col, axis=1)
    y = df[target_col]
 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
 
    train_data = pd.concat([X_train, y_train], axis=1)
    test_data = pd.concat([X_test, y_test], axis=1)
 
    train_path = os.path.join(output_dir, 'heart_preprocessing_train.csv')
    test_path = os.path.join(output_dir, 'heart_preprocessing_test.csv')
 
    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)
 
    print(f"[6] Data disimpan ke {output_dir}")
    print(f"   Train shape: {train_data.shape}")
    print(f"   Test shape : {test_data.shape}")
 
def preprocess(input_path, output_dir):
    """Fungsi utama preprocessing pipeline."""
    print("=" * 50)
    print("MEMULAI PREPROCESSING OTOMATIS")
    print("=" * 50)
 
    numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    categorical_cols = ['cp', 'restecg', 'slope', 'thal']
 
    df = load_data(input_path)
    df = remove_duplicates(df)
    df = handle_outliers(df, numerical_cols)
    df = encode_features(df, categorical_cols)
    df = scale_features(df, numerical_cols)
    split_and_save(df, output_dir)
 
    print("=" * 50)
    print("PREPROCESSING SELESAI!")
    print("=" * 50)
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Automate Preprocessing Heart Disease Dataset')
    parser.add_argument('--input', type=str, default='heart_raw.csv', help='Path ke file CSV input')
    parser.add_argument('--output', type=str, default='preprocessing', help='Folder output hasil preprocessing')
    args = parser.parse_args()
 
    preprocess(args.input, args.output)
 