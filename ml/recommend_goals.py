
import os
import sys
import logging
import statistics

# Allow importing predict.py from the same folder.
sys.path.insert(
    0,
    os.path.dirname(os.path.abspath(__file__))
)

if __package__:
    from .predict import predict_grade, grade_map, G2_SUBJECTS
else:
    from predict import predict_grade, grade_map, G2_SUBJECTS


logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# ==========================================
# GRADE SYSTEM
# ==========================================

GRADE_VALUES = {
    "A1": 1,
    "A2": 2,
    "B3": 3,
    "B4": 4,
    "C5": 5,
    "C6": 6,
    "D7": 7,
    "E8": 8,
    "F9": 9
}

GRADE_NAMES = {
    value: key
    for key, value in GRADE_VALUES.items()
}


SUPPORTED_ML_SUBJECTS = {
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
}


# ==========================================
# PERFORMANCE ANALYSIS
# ==========================================

def get_trend(grade_history):
    """Analyse the direction of recent academic performance."""

    if len(grade_history) < 2:
        return "Insufficient history"

    previous_grade = grade_history[-2]
    latest_grade = grade_history[-1]

    difference = previous_grade - latest_grade

    if difference > 0:
        return "Improving"

    if difference < 0:
        return "Declining"

    return "Consistent"


def calculate_weighted_average(grade_history):
    """
    Calculate a weighted average.

    Recent examinations receive more importance
    than older examinations.
    """

    weights = list(range(1, len(grade_history) + 1))

    weighted_total = sum(
        grade * weight
        for grade, weight in zip(grade_history, weights)
    )

    return weighted_total / sum(weights)


def calculate_trend_slope(grade_history):
    """
    Calculate the approximate rate of grade change.

    Negative slope = improving.
    Positive slope = declining.
    Zero slope = consistent.
    """

    if len(grade_history) < 2:
        return 0.0

    recent = grade_history[-5:]

    x_values = list(range(len(recent)))
    x_mean = statistics.mean(x_values)
    y_mean = statistics.mean(recent)

    numerator = sum(
        (x - x_mean) * (y - y_mean)
        for x, y in zip(x_values, recent)
    )

    denominator = sum(
        (x - x_mean) ** 2
        for x in x_values
    )

    if denominator == 0:
        return 0.0

    return numerator / denominator


def calculate_volatility(grade_history):
    """Measure how much grades fluctuate."""

    if len(grade_history) < 2:
        return 0.0

    return statistics.pstdev(grade_history)


# ==========================================
# ADAPTIVE GOAL RECOMMENDATION
# ==========================================

def recommend_target(grade_history, level="G3"):
    """
    Generate an adaptive academic goal using
    historical performance.

    The recommendation considers:
    - Weighted average
    - Recent performance trend
    - Rate of grade change
    - Grade volatility

    This is a data-driven recommendation algorithm,
    not a separately trained machine-learning model.
    """

    latest_grade = grade_history[-1]

    weighted_average = calculate_weighted_average(
        grade_history
    )

    trend_slope = calculate_trend_slope(
        grade_history
    )

    volatility = calculate_volatility(
        grade_history
    )

    trend = get_trend(grade_history)

    # Estimate near-future performance.
    #
    # The trend adjustment is deliberately limited
    # so that one unusual examination does not
    # dominate the recommendation.

    trend_adjustment = max(
        -1.0,
        min(1.0, trend_slope * 0.5)
    )

    expected_grade = (
        weighted_average + trend_adjustment
    )

    # Determine how ambitious the goal should be.
    #
    # Stable performance allows a more ambitious goal.
    # Highly inconsistent performance receives a
    # more conservative goal.
    # Declining performance prioritises recovery.

    if trend == "Declining":
        ambition = 0.20

    elif volatility >= 1.5:
        ambition = 0.15

    elif trend == "Improving":
        ambition = 0.75

    elif volatility <= 0.5:
        ambition = 0.65

    else:
        ambition = 0.40

    recommended_value = expected_grade - ambition

    # Convert the estimated target into a grade.
    target_value = int(
        recommended_value + 0.5
    )

    # A goal cannot be worse than the latest actual grade.
    target_value = min(
        target_value,
        latest_grade
    )

    # Limit the maximum recommended improvement
    # to two grade levels at a time.
    target_value = max(
        latest_grade - 2,
        target_value
    )

    target_value = max(1, target_value)

    target_grade = grade_map(level)[target_value]

    # Explain why this goal was recommended.
    if target_value == latest_grade:
        reason = (
            "Maintain your current grade while "
            "working towards greater consistency."
        )

    elif trend == "Declining":
        reason = (
            "Your recent results show a decline. "
            "The recommendation focuses on a realistic "
            "recovery target."
        )

    elif trend == "Improving":
        reason = (
            "Your recent results show improvement. "
            "The recommendation accounts for your "
            "positive performance trend."
        )

    elif volatility >= 1.5:
        reason = (
            "Your grades fluctuate considerably. "
            "The recommendation uses a conservative "
            "target while prioritising consistency."
        )

    else:
        reason = (
            "Your historical results suggest that "
            "this target is a reasonable next step."
        )

    return {
        "target_grade": target_grade,
        "expected_grade_score": round(expected_grade, 2),
        "weighted_average": round(weighted_average, 2),
        "trend_slope": round(trend_slope, 2),
        "volatility": round(volatility, 2),
        "trend": trend,
        "reason": reason
    }


# ==========================================
# MAIN RECOMMENDATION ENGINE
# ==========================================

def recommend_goal(subject, grade_history, level="G3"):
    names = grade_map(level)

    if not isinstance(subject, str) or not subject.strip():
        raise ValueError("Invalid subject name.")

    if not isinstance(grade_history, list):
        raise ValueError("Grade history must be a list.")

    if not grade_history:
        raise ValueError(
            f"{subject} needs at least one examination result."
        )

    if any(
        type(grade) is not int or grade not in names
        for grade in grade_history
    ):
        raise ValueError("Invalid grade history.")

    # Use the latest 30 examination results.
    grade_history = grade_history[-30:]

    latest_grade = grade_history[-1]

    # --------------------------------------
    # 1. Analyse historical performance
    # --------------------------------------

    analysis = recommend_target(grade_history, level)

    target_grade = analysis["target_grade"]

    # --------------------------------------
    # 2. Experimental ML prediction
    # --------------------------------------

    predicted_grade = None
    predicted_score = None

    baseline_predicted_grade = names[latest_grade]
    baseline_score = float(latest_grade)

    prediction_method = "Not available"
    prediction_confidence = "Not applicable"

    SUBJECT_ALIASES = {
        "Principles of Accounts": "Principles of Accounting"
    }

    model_subject = SUBJECT_ALIASES.get(subject, subject)
    for category in ("Science", "Humanities"):
        if subject.startswith(category + " ("):
            model_subject = category

    if (
        len(grade_history) >= 2
        and model_subject in (G2_SUBJECTS if level == "G2" else SUPPORTED_ML_SUBJECTS)
    ):

        try:
            prediction = predict_grade(
                model_subject,
                grade_history, level
            )

            predicted_grade = prediction["predicted_grade"]
            predicted_score = prediction["predicted_score"]

            baseline_predicted_grade = prediction[
                "baseline_predicted_grade"
            ]

            baseline_score = prediction["baseline_score"]

            prediction_method = "Experimental Random Forest"
            prediction_confidence = prediction["confidence"]

        except Exception:

            logger.exception(
                "Experimental prediction failed for subject: %s",
                subject
            )

            prediction_method = "Rule-based fallback"

    # --------------------------------------
    # 3. Return recommendation
    # --------------------------------------

    return {
        "subject": subject,
        "level": level,

        "latest_grade": names[latest_grade],

        # Adaptive goal recommendation.
        "target_grade": target_grade,
        "goal_reason": analysis["reason"],
        "method": "Adaptive historical analysis",

        # Performance analysis.
        "trend": analysis["trend"],
        "improvement": (
            grade_history[-2] - latest_grade
            if len(grade_history) >= 2
            else None
        ),

        "weighted_average": analysis["weighted_average"],
        "expected_grade_score": analysis["expected_grade_score"],
        "trend_slope": analysis["trend_slope"],
        "volatility": analysis["volatility"],

        # Experimental prediction.
        "predicted_grade": predicted_grade,
        "predicted_score": predicted_score,
        "prediction_method": prediction_method,
        "confidence": prediction_confidence,

        # Previous-grade baseline.
        "baseline_predicted_grade": baseline_predicted_grade,
        "baseline_score": baseline_score
    }


# ==========================================
# TEST RECOMMENDATION ENGINE
# ==========================================

if __name__ == "__main__":

    student_results = {

        "English": [6, 5, 4],

        "E-Math": [4, 2, 1],

        "Science": [5, 4, 3],

        "Chinese": [6],

        "A-Math": [3, 2, 2],

        "Humanities": [5, 6],

        "Computing": [4, 3, 2],

        "Art": [5, 5, 4],

        "Biology": [4, 3, 3],

        "Physics": [5, 4, 3],

        "Malay": [6, 5, 4],

        "Music": [3, 5, 4],

        "D&T": [4, 4, 4]

    }

    print("\nEDUMETRICS ADAPTIVE GOAL RECOMMENDATIONS")
    print("========================================")

    for subject, history in student_results.items():

        result = recommend_goal(
            subject,
            history
        )

        print("\nSubject:", result["subject"])
        print("History:", history)
        print("Latest Grade:", result["latest_grade"])
        print("Trend:", result["trend"])
        print("Weighted Average:", result["weighted_average"])
        print("Volatility:", result["volatility"])
        print("Experimental Prediction:", result["predicted_grade"])
        print("Baseline:", result["baseline_predicted_grade"])
        print("Recommended Goal:", result["target_grade"])
        print("Reason:", result["goal_reason"])
        print("Goal Method:", result["method"])
