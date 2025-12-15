# eda.py
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

def run_eda(path="processed.csv"):
    df = pd.read_csv(path)
    os.makedirs("plots", exist_ok=True)

    # Price distribution
    sns.histplot(df['Price_in_Lakhs'], bins=50, kde=True)
    plt.title("Distribution of Property Prices")
    plt.savefig("plots/price_distribution.png")
    plt.close()

    # Price per SqFt by Property Type
    sns.boxplot(x='Property_Type', y='Price_per_SqFt', data=df)
    plt.title("Price per SqFt by Property Type")
    plt.savefig("plots/price_sqft_propertytype.png")
    plt.close()

    # Correlation heatmap (numeric only)
    numeric_df = df.select_dtypes(include=['int64','float64'])
    corr = numeric_df.corr()
    sns.heatmap(corr, cmap="coolwarm")
    plt.title("Feature Correlation Heatmap")
    plt.savefig("plots/correlation_heatmap.png")
    plt.close()

    print("✅ EDA visuals saved in plots/")

if __name__ == "__main__":
    run_eda()