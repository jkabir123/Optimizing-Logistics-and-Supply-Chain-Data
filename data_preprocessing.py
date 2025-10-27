"""
data_preprocessing.py
---------------------
Data preprocessing script for the INCOM 2024 delay dataset.

Author: Your Name
Date: 2025-10-27
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_data(file_path):
    """Load the dataset."""
    try:
        data = pd.read_csv(file_path)
        print("✅ Data loaded successfully!")
        print(f"Shape: {data.shape}")
        return data
    except FileNotFoundError:
        print("❌ File not found. Please check the path.")
        return None


def explore_data(data):
    """Display basic dataset information."""
    print("\n🔍 Basic Information:")
    print(data.info())
    print("\n📊 Summary Statistics:")
    print(data.describe())
    print("\n❓ Missing Values per Column:")
    print(data.isnull().sum())


def handle_missing_values(data, method='fill'):
    """
    Handle missing values in the dataset.

    method: 'drop' to remove rows, 'fill' to replace with column mean.
    """
    if method == 'drop':
        data = data.dropna()
        print("\n✅ Missing values dropped.")
    elif method == 'fill':
        data = data.fillna(data.mean(numeric_only=True))
        print("\n✅ Missing values filled with column means.")
    else:
        print("⚠️ Invalid method. Choose 'drop' or 'fill'.")
    return data


def encode_categorical(data):
    """Encode categorical columns using Label Encoding."""
    label_encoders = {}
    object_cols = data.select_dtypes(include=['object']).columns

    if len(object_cols) == 0:
        print("\nℹ️ No categorical columns found.")
        return data, label_encoders

    for col in object_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
        label_encoders[col] = le
        print(f"🔤 Encoded column: {col}")

    return data, label_encoders


def scale_numerical(data):
    """Scale numerical columns using StandardScaler."""
    scaler = StandardScaler()
    num_cols = data.select_dtypes(include=['int64', 'float64']).columns
    data[num_cols] = scaler.fit_transform(data[num_cols])
    print("\n📏 Numerical columns scaled.")
    return data, scaler


if __name__ == "__main__":
    # Define your file path
    file_path = "incom2024_delay_example_dataset.csv"

    df = load_data(file_path)
    if df is not None:
        explore_data(df)
        df = handle_missing_values(df, method='fill')
        df, encoders = encode_categorical(df)
        df, scaler = scale_numerical(df)

        print("\n✅ Data preprocessing complete!")
        print(df.head())

        # Save cleaned data
        df.to_csv("cleaned_incom2024_delay_dataset.csv", index=False)
        print("\n💾 Cleaned data saved as 'cleaned_incom2024_delay_dataset.csv'")
