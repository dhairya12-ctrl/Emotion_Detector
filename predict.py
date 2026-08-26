import joblib

# Load trained model
vectorizer = joblib.load("Emotion_Detector\emotion_tfidf_vectorizer.pkl")
model = joblib.load("Emotion_Detector\emotion_svm_model.pkl")

emotion_names = {
    0: "sad",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise"
}


def predict_emotion(text):
    text_tfidf = vectorizer.transform([text])

    prediction = model.predict(text_tfidf)[0]

    return emotion_names[prediction]


# Test
while True:

    text = input("\nEnter a sentence (or type 'quit'): ")

    if text.lower() == "quit":
        break

    emotion = predict_emotion(text)

    print("Predicted emotion:", emotion)