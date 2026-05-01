import pandas as pd
import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from preprocessing import clean_text

# ----------------------------
# PATH SETUP
# ----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(BASE_DIR, 'data/clean_data.csv')
model_path = os.path.join(BASE_DIR, 'models/model.pkl')
vectorizer_path = os.path.join(BASE_DIR, 'models/vectorizer.pkl')

print("📂 Reading data from:", data_path)

# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_csv(data_path)

# ----------------------------
# CLEAN TEXT
# ----------------------------
df['text'] = df['text'].apply(clean_text)

# ----------------------------
# 🔥 FIX: REMOVE SMALL CLASSES
# ----------------------------
df = df.groupby('sentiment').filter(lambda x: len(x) > 1)

print("\n📊 Class Distribution:")
print(df['sentiment'].value_counts())

# ----------------------------
# FEATURES & LABELS
# ----------------------------
X = df['text']
y = df['sentiment']

# ----------------------------
# TF-IDF (IMPROVED)
# ----------------------------
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=5000,
    min_df=1,
    max_df=0.9
)

X_vec = vectorizer.fit_transform(X)

# ----------------------------
# TRAIN TEST SPLIT (SAFE)
# ----------------------------
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42, stratify=y
    )
except ValueError:
    print("⚠️ Stratify failed — using normal split")
    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42
    )

# ----------------------------
# MODEL
# ----------------------------
model = LogisticRegression(max_iter=200)

model.fit(X_train, y_train)

# ----------------------------
# PREDICTION
# ----------------------------
pred = model.predict(X_test)

# ----------------------------
# EVALUATION
# ----------------------------
print("\n📊 Accuracy:", accuracy_score(y_test, pred))
print("\n📄 Classification Report:\n", classification_report(y_test, pred))

# ----------------------------
# SAVE MODEL
# ----------------------------
os.makedirs(os.path.join(BASE_DIR, 'models'), exist_ok=True)

with open(model_path, 'wb') as f:
    pickle.dump(model, f)

with open(vectorizer_path, 'wb') as f:
    pickle.dump(vectorizer, f)

print("\n✅ Model and vectorizer saved successfully!")