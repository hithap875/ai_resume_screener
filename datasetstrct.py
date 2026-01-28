import pandas as pd

df = pd.read_csv('AI_Resume_Screening.csv')  # Your file path
print("📊 Dataset loaded!")
print(f"Shape: {df.shape}")
print("\n📋 ALL COLUMN NAMES:")
print(df.columns.tolist())
print("\n🔍 First 3 rows:")
print(df.head(3))
print("\n📈 Sample of unique values in each column:")
for col in df.columns:
    print(f"{col}: {df[col].unique()[:5]}")  # First 5 unique values
