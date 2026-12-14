
import os
from functools import lru_cache
import joblib
import pandas as pd
import numpy as np


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "academic_model.pkl"
)


# ==========================================
# 2. GRADE MAPPING
# ==========================================

GRADE_MAP = {
    1: "A1",
    2: "A2",
    3: "B3",
    4: "B4",
    5: "C5",
    6: "C6",
    7: "D7",
    8: "E8",
    9: "F9"
}


# Exact subject names represented in the synthetic dataset.
SUPPORTED_SUBJECTS = [
    "English",
    "Chinese",
    "Malay",
    "Tamil",
    "E-Math",
    "A-Math",
    "Science",
    "Biology",
    "Chemistry",
    "Physics",
    "Humanities",
    "Computing",
    "Principles of Accounting",
    "Art",
    "Music",
    "NFS",
    "D&T"
]


# ==========================================
# 3. LOAD MODEL
# ==========================================

@lru_cache(maxsize=1)
def load_model():

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            "EduMetrics model not found. Train the model first."
        )

    return joblib.load(MODEL_PATH)


# ==========================================
# 4. VALIDATE INPUT
# ==========================================

def validate_input(subject, grade_history):

    if subject not in SUPPORTED_SUBJECTS:

        raise ValueError(
            f"Unsupported subject: {subject}"
        )

    if not isinstance(grade_history, (list, tuple)):

        raise ValueError(
            "Grade history must be a list or tuple."
        )

    if len(grade_history) < 2:

        raise ValueError(
            "At least two examination grades are required."
        )

    for grade in grade_history:

        if (
            isinstance(grade, bool)
            or not isinstance(grade, (int, np.integer))
            or int(grade) not in GRADE_MAP
        ):

            raise ValueError(
                "Invalid grade history. Grades must be integers from 1 to 9."
            )


# ==========================================
# 5. CREATE PREDICTION INPUT
# ==========================================

def prepare_prediction_input(subject, grade_history):

    previous_grade = int(grade_history[-1])

    previous_grade_2 = int(grade_history[-2])

    average_grade = float(
        np.mean(grade_history)
    )

    trend = previous_grade - previous_grade_2

    next_exam_number = len(grade_history) + 1

    grade_volatility = float(
        np.std(grade_history)
    )

    input_data = pd.DataFrame([{

        "subject": subject,

        "previous_grade": previous_grade,

        "previous_grade_2": previous_grade_2,

        "average_grade": average_grade,

        "trend": trend,

        "exam_number": next_exam_number,

        "grade_volatility": grade_volatility

    }])

    return input_data


# ==========================================
# 6. PREDICT GRADE
# ==========================================

def predict_grade(subject, grade_history):

    validate_input(subject, grade_history)

    model = load_model()

    input_data = prepare_prediction_input(
        subject,
        grade_history
    )

    # Experimental Random Forest prediction
    prediction = float(
        model.predict(input_data)[0]
    )

    # Keep prediction within the recognised grade scale
    prediction = max(1, min(9, prediction))

    predicted_grade_number = round(prediction)

    # Previous-grade baseline
    baseline_prediction = int(
        grade_history[-1]
    )

    return {

        "subject": subject,

        # Preserve the original key for existing integrations
        "predicted_grade": GRADE_MAP[predicted_grade_number],

        "predicted_score": round(prediction, 2),

        "previous_grade": GRADE_MAP[baseline_prediction],

        "baseline_predicted_grade": GRADE_MAP[baseline_prediction],

        "baseline_score": float(baseline_prediction),

        "model": "Random Forest",

        "confidence": "Experimental prediction; not calibrated",

        "baseline_status": "Reference benchmark; currently more accurate in cross-validation"

    }


# ==========================================
# 7. TEST THE MODEL
# ==========================================

if __name__ == "__main__":

    test_history = [6, 5, 4]

    result = predict_grade(
        "English",
        test_history
    )

    print("\nEduMetrics AI Prediction")
    print("========================")

    for key, value in result.items():

        print(f"{key}: {value}")
