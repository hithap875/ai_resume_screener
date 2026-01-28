import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from scipy.sparse import hstack
import joblib

df = pd.read_csv(r'D:\Resumescreening\cleaned_data.csv')
print("Training", len(df), "resumes...")

# Text + TF-IDF
tfidf = TfidfVectorizer(max_features=1000)
X_text = tfidf.fit_transform(df['clean_text'])

# Numbers
nums = df[['Experience (Years)', 'Projects Count', 'AI Score (0-100)']].fillna(0)
X = hstack([X_text, nums])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, df['target'], test_size=0.2, random_state=42)

# Train model
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Results
y_pred = model.predict(X_test)
print(f"✅ Accuracy: {accuracy_score(y_test, y_pred):.1%}")

# Save
joblib.dump(model, r'D:\Resumescreening\resume_model.pkl')
joblib.dump(tfidf, r'D:\Resumescreening\tfidf.pkl')
print("✅ MODEL READY!")
