import pandas as pd
import re
import os

# FULL PATH to your CSV (change filename if different)
csv_path = r'D:\Resumescreening\AI_Resume_Screening.csv'
df = pd.read_csv(csv_path)
print("✅ Dataset loaded:", df.shape)
print("Columns:", df.columns.tolist())

# Combine text columns for matching
df['text'] = (df['Skills'].fillna('') + ' ' + 
              df['Education'].fillna('') + ' ' + 
              df['Certifications'].fillna('') + ' ' + 
              df['Job Role'].fillna(''))

# Clean text (simple regex, NO external libraries needed)
df['clean_text'] = df['text'].astype(str).str.lower()
df['clean_text'] = df['clean_text'].str.replace(r'[^a-zA-Z\s]', ' ', regex=True)
df['clean_text'] = df['clean_text'].str.replace(r'\s+', ' ', regex=True)
df['clean_text'] = df['clean_text'].str.strip()

# Create target: 1=Hire, 0=Reject
df['target'] = (df['Recruiter Decision'] == 'Hire').astype(int)

# Save cleaned data
df.to_csv(r'D:\Resumescreening\cleaned_data.csv', index=False)

print("\n✅ PHASE 2 PREP COMPLETE!")
print("Hire count:", df['target'].sum(), f"({df['target'].mean():.1%})")
print("Total resumes:", len(df))
print("\nSample cleaned text:")
print(df['clean_text'].iloc[0])
print("\nFeatures ready for Phase 3 training!")

