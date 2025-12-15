# preprocess.py
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
import os

def preprocess(path="india_housing_prices.csv", save_path="processed.csv"):
    df = pd.read_csv(path)
    df.ffill(inplace=True)

    # Feature engineering
    df['Price_per_SqFt'] = (df['Price_in_Lakhs'] * 100000) / df['Size_in_SqFt']
    df['Age_of_Property'] = 2025 - df['Year_Built']
    median_price_sqft = df['Price_per_SqFt'].median()
    df['Good_Investment'] = (df['Price_per_SqFt'] <= median_price_sqft).astype(int)
    df['Future_Price_5Y'] = df['Price_in_Lakhs'] * (1 + 0.08) ** 5

    # Encode categoricals and save encoders
    categorical_cols = [
        'State','City','Locality','Property_Type',
        'Furnished_Status','Facing','Owner_Type','Availability_Status',
        'Security','Amenities','Public_Transport_Accessibility','Parking_Space'
    ]
    os.makedirs("encoders", exist_ok=True)
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            joblib.dump(le, f"encoders/{col}_encoder.pkl")

    # Save processed dataset
    os.makedirs("data", exist_ok=True)
    df.to_csv(save_path, index=False)
    print("✅ Preprocessing complete. Saved to", save_path)

    # Safety check
    non_numeric = df.select_dtypes(include=['object']).columns.tolist()
    if non_numeric:
        print("⚠️ Warning: Non-numeric columns still present:", non_numeric)
    else:
        print("🎉 All columns are numeric now!")

if __name__ == "__main__":
    preprocess()