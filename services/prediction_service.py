import hashlib
import json
from pathlib import Path
from firebase_admin import firestore
from ml.recommend_goals import recommend_goal, GRADE_VALUES
from ml.predict import MODEL_PATH
from services.firebase_service import db

STAGES = ['WA1','WA2','WA3','WA4','EOY','PRELIM','O_LEVEL','N_LEVEL','SBB_NATIONAL']
# Bump when feature extraction or recommendation logic changes.
VERSION = '2026-12-v1'


def number(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def sort_key(exam):
    stage = exam.get('type')
    created = exam.get('createdAt')
    return (number(exam.get('year')), number(exam.get('level')),
            STAGES.index(stage) if stage in STAGES else -1,
            str(exam.get('date') or ''),
            created.timestamp() if hasattr(created, 'timestamp') else 0,
            exam['id'])


def build_histories(exams):
    histories = {}
    for exam in sorted(exams, key=sort_key):
        if exam.get('type') not in STAGES:
            continue
        subjects = exam.get('subjects')
        if not isinstance(subjects, list):
            continue
        for subject in subjects:
            if not isinstance(subject, dict):
                continue
            name = subject.get('name')
            grade = subject.get('grade')
            level = str(subject.get('level') or subject.get('stream') or exam.get('stream') or '').upper()
            if not isinstance(name, str) or not name.strip() or not isinstance(grade, str):
                continue
            grade = grade.strip().upper()
            if level not in ('', 'G3') or grade not in GRADE_VALUES:
                continue
            histories.setdefault(name.strip(), []).append(GRADE_VALUES[grade])
    return {name: grades[-30:] for name, grades in histories.items()}


def get_predictions(uid):
    user = db.collection('users').document(uid)
    exams = [dict(d.to_dict() or {}, id=d.id) for d in user.collection('examinations').stream()]
    histories = build_histories(exams)
    model = Path(MODEL_PATH)
    model_hash = hashlib.sha256(model.read_bytes()).hexdigest() if model.is_file() else 'missing'
    fingerprint = hashlib.sha256(json.dumps([VERSION, model_hash, histories], sort_keys=True).encode()).hexdigest()
    ref = user.collection('aiPredictions').document('current')
    cached = ref.get().to_dict() or {}
    if cached.get('fingerprint') == fingerprint and isinstance(cached.get('predictions'), list):
        return {'predictions': cached['predictions'], 'skipped': cached.get('skipped', []), 'cached': True}
    predictions, skipped = [], []
    for name, history in histories.items():
        try:
            result = recommend_goal(name, history)
            result['history_count'] = len(history)
            predictions.append(result)
        except ValueError as error:
            skipped.append({'subject': name, 'reason': str(error)})
    # Avoid permanently caching transient model failures.
    if not any(p.get('prediction_method') == 'Rule-based fallback' for p in predictions):
        ref.set({'fingerprint': fingerprint, 'version': VERSION, 'predictions': predictions,
                 'skipped': skipped, 'updatedAt': firestore.SERVER_TIMESTAMP})
    else:
        ref.delete()
    return {'predictions': predictions, 'skipped': skipped, 'cached': False}
