import joblib
from utils.preprocessing import preprocess_text

model = joblib.load("models/career_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

career_paths = {
    "tech": [
        "Software Developer",
        "Data Scientist",
        "AI Engineer",
        "Cybersecurity Analyst",
        "Cloud Engineer"
    ],
    "arts": [
        "Graphic Designer",
        "UI/UX Designer",
        "Animator",
        "Fashion Designer",
        "Content Creator"
    ],
    "commerce": [
        "Chartered Accountant",
        "Investment Banker",
        "Business Analyst",
        "Marketing Manager",
        "Financial Planner"
    ]
}

def predict_career(user_input):
    processed = preprocess_text(user_input)
    vectorized = vectorizer.transform([processed])
    prediction = model.predict(vectorized)[0]
    return prediction, career_paths[prediction]