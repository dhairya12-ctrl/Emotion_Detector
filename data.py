import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
import joblib


df=pd.read_csv("Emotion_Detector\emotions.csv")

df = df.drop_duplicates()

df= df.drop_duplicates(subset=['text'], keep="first") 

X = df["text"].astype(str)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("\nCreating TF-IDF features...")

start = time.time()

vectorizer = TfidfVectorizer(
    max_features=150000,
    ngram_range=(1, 2),
    min_df=1,
    max_df=1.0,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print(
    f"TF-IDF completed in {(time.time() - start) / 60:.2f} minutes"
)

print("Training matrix shape:", X_train_tfidf.shape)
print("Testing matrix shape:", X_test_tfidf.shape)

print("\nTraining Linear SVM...")

start = time.time()

model = LinearSVC(
    C=1.0,
    max_iter=1000
)

model.fit(X_train_tfidf, y_train)

print(
    f"SVM training completed in {(time.time() - start) / 60:.2f} minutes"
)

print("\nEvaluating model...")

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

print("\n================================")
print(f"Accuracy: {accuracy:.4f}")
print("================================\n")

print(
    classification_report(
        y_test,
        predictions
    )
)

print("\nSaving model...")

joblib.dump(
    vectorizer,
    "emotion_tfidf_vectorizer.pkl"
)

joblib.dump(
    model,
    "emotion_svm_model.pkl"
)

print("Model saved successfully!")