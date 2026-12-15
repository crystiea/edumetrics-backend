
import os
import numpy as np
import pandas as pd

# ==========================================
# EDUMETRICS SYNTHETIC DATA GENERATOR
# Version 2.0
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")

OUTPUT_PATH = os.path.join(
    DATA_DIR,
    "synthetic_results_g2.csv"
)

os.makedirs(DATA_DIR, exist_ok=True)

rng = np.random.default_rng(42)


# ==========================================
# 1. SUBJECT CONFIGURATION
# ==========================================

SUBJECTS = [
    "English",
    "Chinese",
    "Malay",
    "Tamil",
    "E-Math",
    "Math",
    "History",
    "Geography",
    "English Literature",
    "Science",
    "Humanities",
    "Computing",
    "Principles of Accounting",
    "Art",
    "Music",
    "NFS",
    "D&T"
]

# Synthetic subject difficulty adjustments.
# Positive values indicate slightly more challenging
# subjects; negative values indicate slightly easier ones.

SUBJECT_DIFFICULTY = {
    "English": 0.2,
    "Chinese": 0.5,
    "Malay": 0.1,
    "Tamil": 0.1,
    "E-Math": -0.2,
    "A-Math": 0.5,
    "Science": 0.1,
    "Biology": 0.3,
    "Chemistry": 0.4,
    "Physics": 0.5,
    "Humanities": 0.2,
    "Computing": -0.1,
    "Principles of Accounting": 0.3,
    "Art": -0.3,
    "Music": -0.2,
    "NFS": -0.1,
    "D&T": -0.1
}


# ==========================================
# 2. PERFORMANCE PATTERNS
# ==========================================

PATTERNS = [
    "improving",
    "declining",
    "consistent",
    "fluctuating"
]

PATTERN_WEIGHTS = [
    0.30,
    0.15,
    0.35,
    0.20
]


# ==========================================
# 3. DATASET CONFIGURATION
# ==========================================

NUMBER_OF_STUDENTS = 150
NUMBER_OF_EXAMS = 6

records = []


# ==========================================
# 4. GENERATE STUDENT RECORDS
# ==========================================

for student_number in range(1, NUMBER_OF_STUDENTS + 1):

    student_id = f"G2S{student_number:03d}"

    # Each student has an individual academic ability.
    student_ability = rng.uniform(1.7, 5.5)

    # Individual strengths and weaknesses.
    subject_strengths = {}

    for subject in SUBJECTS:

        subject_strengths[subject] = rng.normal(0, 0.9)

    # Generate results independently for each subject.
    for subject in SUBJECTS:

        # Each student-subject combination has its own pattern.
        pattern = rng.choice(
            PATTERNS,
            p=PATTERN_WEIGHTS
        )

        subject_difficulty = SUBJECT_DIFFICULTY.get(subject, 0.2)

        subject_ability = (
            student_ability
            + subject_strengths[subject]
            + subject_difficulty
        )

        starting_grade = np.clip(
            subject_ability + rng.normal(0, 0.35),
            1,
            6
        )

        # Individual learning progression.
        if pattern == "improving":
            trend = rng.uniform(-0.65, -0.25)

        elif pattern == "declining":
            trend = rng.uniform(0.20, 0.55)

        elif pattern == "consistent":
            trend = rng.uniform(-0.08, 0.08)

        else:
            trend = rng.uniform(-0.15, 0.15)

        # Individual volatility.
        if pattern == "fluctuating":
            volatility = rng.uniform(0.75, 1.35)

        elif pattern == "consistent":
            volatility = rng.uniform(0.15, 0.40)

        else:
            volatility = rng.uniform(0.30, 0.75)

        previous_grade = None

        # Generate six examination results.
        for exam_number in range(1, NUMBER_OF_EXAMS + 1):

            exam_noise = rng.normal(0, volatility)

            progression = trend * (exam_number - 1)

            grade_value = (
                starting_grade
                + progression
                + exam_noise
            )

            # Introduce occasional examination-specific variation.
            if rng.random() < 0.08:
                grade_value += rng.normal(0, 0.8)

            grade = int(
                np.clip(round(grade_value), 1, 6)
            )

            # Save examination record.
            records.append({

                "student_id": student_id,

                "subject": subject,

                "exam_number": exam_number,

                "grade": grade

            })

            previous_grade = grade


# ==========================================
# 5. CREATE DATAFRAME
# ==========================================

df = pd.DataFrame(records)

df = df.sort_values(
    ["student_id", "subject", "exam_number"]
).reset_index(drop=True)


# ==========================================
# 6. DATASET QUALITY ANALYSIS
# ==========================================

print("\nDATASET QUALITY ANALYSIS")
print("========================")

print("\nGrade distribution:")

print(
    df["grade"]
    .value_counts()
    .sort_index()
)

print("\nAverage grade by subject:")

print(
    df.groupby("subject")["grade"]
    .mean()
    .round(2)
    .sort_values()
)

print("\nAverage grade by examination:")

print(
    df.groupby("exam_number")["grade"]
    .mean()
    .round(2)
)

print("\nPerformance pattern distribution:")


# ==========================================
# 7. SAVE DATASET
# ==========================================

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ==========================================
# 8. GENERATION SUMMARY
# ==========================================

print("\nEDUMETRICS DATASET GENERATED")
print("============================")

print("Students:", NUMBER_OF_STUDENTS)

print("Subjects:", len(SUBJECTS))

print("Examinations per subject:", NUMBER_OF_EXAMS)

print("Total records:", len(df))

print("Performance patterns:", PATTERNS)

print("Unique students:", df["student_id"].nunique())

print("Unique subjects:", df["subject"].nunique())

print("Missing values:", df.isnull().sum().sum())

print("\nSaved to:", OUTPUT_PATH)

print("\nDataset generation completed successfully!")