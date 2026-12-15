import json

from recommend_study import recommend_study

subjects = [
    {
        "name": "English",
        "level": "G2",
        "history": ["3", "4", "4"],
        "target_grade": "3",
        "predicted_grade": "4",
        "days_until_exam": 5
    },
    {
        "name": "Chinese",
        "level": "G3",
        "history": ["C6", "D7", "E8"],
        "target_grade": "D7",
        "predicted_grade": "E8"
    },
    {
        "name": "E-Math",
        "level": "G3",
        "history": ["A2", "A1", "A1"],
        "target_grade": "A1",
        "predicted_grade": "A1"
    },
    {
        "name": "A-Math",
        "level": "G3",
        "history": ["B3", "A2", "A1"],
        "target_grade": "A1",
        "predicted_grade": "A1"
    },
    {
        "name": "Science (Chemistry, Physics)",
        "level": "G3",
        "history": ["B4", "C5", "C6"],
        "target_grade": "C5",
        "predicted_grade": "C6"
    },
    {
        "name": "Humanities (Social Studies, Geography)",
        "level": "G2",
        "history": ["4", "3", "2"],
        "target_grade": "1",
        "predicted_grade": "2"
    },
    {
        "name": "Principles of Accounts",
        "level": "G2",
        "history": ["3", "2", "1"],
        "target_grade": "1",
        "predicted_grade": "1"
    }
]

result = recommend_study(
    subjects=subjects,
    stream="SBB",
    weekly_hours=10,
    aggregate_targets={"ELMAB3": 12}
)

print(json.dumps(result, indent=4))