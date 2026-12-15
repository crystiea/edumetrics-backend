
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.model_selection import (
    GroupKFold,
    cross_val_predict,
    cross_val_score
)

from sklearn.metrics import mean_absolute_error


# ==========================================
# 1. LOAD SYNTHETIC DATASET
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "synthetic_results_g2.csv"
)

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(DATA_PATH)
if not df["grade"].isin(range(1, 7)).all():
    raise ValueError("G2 grades must be integers from 1 to 6")

print("EduMetrics Algorithm Comparison")
print("================================")

print("Total examination records:", len(df))


# ==========================================
# 2. PREPARE TRAINING DATA
# ==========================================

training_data = []

df = df.sort_values(
    ["student_id", "subject", "exam_number"]
)

for (student, subject), group in df.groupby(
    ["student_id", "subject"]
):

    grades = group["grade"].tolist()
    exams = group["exam_number"].tolist()

    for i in range(2, len(grades)):

        previous_grade = grades[i - 1]
        previous_grade_2 = grades[i - 2]

        average_grade = np.mean(grades[:i])

        trend = previous_grade - previous_grade_2

        grade_volatility = np.std(grades[:i])

        training_data.append({

            "student_id": student,
            "subject": subject,

            "previous_grade": previous_grade,
            "previous_grade_2": previous_grade_2,
            "average_grade": average_grade,
            "trend": trend,
            "exam_number": exams[i],
            "grade_volatility": grade_volatility,

            "target_grade": grades[i]

        })


training_df = pd.DataFrame(training_data)

X = training_df.drop(
    columns=["student_id", "target_grade"]
)

y = training_df["target_grade"]

groups = training_df["student_id"]

print("Training samples:", len(training_df))


# ==========================================
# 3. DEFINE FEATURES
# ==========================================

categorical_features = ["subject"]

numerical_features = [
    "previous_grade",
    "previous_grade_2",
    "average_grade",
    "trend",
    "exam_number",
    "grade_volatility"
]


# ==========================================
# 4. CREATE PREPROCESSOR
# ==========================================

def create_preprocessor():

    return ColumnTransformer(

        transformers=[

            (
                "subject_encoder",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )

        ],

        remainder="passthrough"

    )


# ==========================================
# 5. DEFINE ALGORITHMS
# ==========================================

def create_random_forest():

    return Pipeline([

        ("preprocessor", create_preprocessor()),

        ("regressor", RandomForestRegressor(

            n_estimators=200,
            max_depth=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1

        ))

    ])


def create_gradient_boosting():

    return Pipeline([

        ("preprocessor", create_preprocessor()),

        ("regressor", GradientBoostingRegressor(

            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=3,
            loss="absolute_error",
            random_state=42

        ))

    ])


models = {

    "Random Forest": create_random_forest(),

    "Gradient Boosting": create_gradient_boosting()

}


# ==========================================
# 6. BASELINE EVALUATION
# ==========================================

baseline_predictions = X["previous_grade"]

baseline_mae = mean_absolute_error(
    y,
    baseline_predictions
)

print("\nBASELINE EVALUATION")
print("===================")

print(f"Previous-grade baseline MAE: {baseline_mae:.3f}")


# ==========================================
# 7. CROSS-VALIDATION
# ==========================================

cv = GroupKFold(n_splits=3)

# ==========================================
# PAIRED BASELINE VS RANDOM FOREST
# ==========================================

print("\nPAIRED CROSS-VALIDATION COMPARISON")
print("=================================")

rf_fold_errors = []
baseline_fold_errors = []

for fold_number, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    fold_model = create_random_forest()

    fold_model.fit(X_train, y_train)

    rf_predictions = fold_model.predict(X_test)

    baseline_predictions = X_test["previous_grade"]

    rf_mae = mean_absolute_error(
        y_test,
        rf_predictions
    )

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_predictions
    )

    rf_fold_errors.append(rf_mae)
    baseline_fold_errors.append(baseline_mae)

    print(f"\nFold {fold_number}")
    print(f"Random Forest MAE: {rf_mae:.3f}")
    print(f"Baseline MAE: {baseline_mae:.3f}")

    print(
        "Difference:",
        f"{rf_mae - baseline_mae:+.3f}"
    )

print("\nAVERAGE RESULTS")
print("===============")

print(
    f"Random Forest: {np.mean(rf_fold_errors):.3f}"
)

print(
    f"Baseline: {np.mean(baseline_fold_errors):.3f}"
)

results = {}

predictions_by_model = {}

for model_name, model in models.items():

    print(f"\n{model_name.upper()} EVALUATION")
    print("=" * (len(model_name) + 11))

    predictions = cross_val_predict(

        model,
        X,
        y,
        groups=groups,
        cv=cv

    )

    fold_scores = -cross_val_score(

        model,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring="neg_mean_absolute_error"

    )

    overall_mae = mean_absolute_error(
        y,
        predictions
    )

    predictions_by_model[model_name] = predictions

    results[model_name] = {

        "overall_mae": overall_mae,
        "mean_fold_mae": fold_scores.mean(),
        "std_fold_mae": fold_scores.std()

    }

    print(f"Overall MAE: {overall_mae:.3f}")

    for fold_number, score in enumerate(
        fold_scores,
        start=1
    ):

        print(f"Fold {fold_number} MAE: {score:.3f}")

    print(f"Mean fold MAE: {fold_scores.mean():.3f}")

    print(f"MAE standard deviation: {fold_scores.std():.3f}")


# ==========================================
# 8. COMPARE ALGORITHMS
# ==========================================

print("\nALGORITHM COMPARISON")
print("====================")

comparison_df = pd.DataFrame.from_dict(
    results,
    orient="index"
)

comparison_df = comparison_df.sort_values(
    by="mean_fold_mae"
)

print(comparison_df.to_string())

best_model_name = comparison_df.index[0]

best_mae = results[best_model_name]["mean_fold_mae"]

print("\nBEST ALGORITHM")
print("==============")

print("Best model:", best_model_name)

print(f"Mean fold MAE: {best_mae:.3f}")

if best_mae < baseline_mae:

    print("Result: Beats the previous-grade baseline.")

else:

    print("Result: Does not beat the previous-grade baseline.")


# ==========================================
# 9. TRAIN BEST ALGORITHM
# ==========================================

best_model = create_random_forest()


best_model.fit(X, y)


# ==========================================
# 10. FEATURE IMPORTANCE
# ==========================================

print("\nFEATURE IMPORTANCE")
print("==================")

preprocessor = best_model.named_steps["preprocessor"]

regressor = best_model.named_steps["regressor"]

feature_names = preprocessor.get_feature_names_out()

importances = regressor.feature_importances_

importance_df = pd.DataFrame({

    "Feature": feature_names,
    "Importance": importances

}).sort_values(
    by="Importance",
    ascending=False
)

print(importance_df.to_string(index=False))


# ==========================================
# 11. SAVE EXPERIMENTAL MODEL
# ==========================================

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "academic_model_g2.pkl"
)

joblib.dump(
    best_model,
    MODEL_PATH
)

print("\n==============================")

print("EduMetrics algorithm comparison completed!")

print("Selected deployment algorithm: Random Forest")

print("G2 Random Forest model saved to:", MODEL_PATH)

print("==============================")