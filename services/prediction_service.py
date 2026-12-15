import hashlib
import json
from pathlib import Path
from firebase_admin import firestore
from ml.recommend_goals import recommend_goal, GRADE_VALUES
from ml.predict import MODEL_PATH, MODEL_PATH_G2
from services.firebase_service import db

STAGES = ['WA1','WA2','WA3','WA4','EOY','PRELIM','O_LEVEL','N_LEVEL','SBB_NATIONAL']
# Bump when feature extraction or recommendation logic changes.
VERSION = '2026-12-v3'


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
            if not isinstance(name, str) or not name.strip():
                continue
            name = name.strip()
            grade = str(grade).strip().upper()
            if level in ('', 'SBB'):
                level = 'G3' if grade in GRADE_VALUES else 'G2' if grade in ('1','2','3','4','5','6') else ''
            if level not in ('G2', 'G3'):
                continue
            entry = histories.get(name)
            if entry is None or entry['level'] != level:
                entry = histories[name] = {'level': level, 'grades': []}
            values = GRADE_VALUES if level == 'G3' else {str(i): i for i in range(1,7)}
            if grade in values:
                entry['grades'].append(values[grade])
    return {name: {'level': entry['level'], 'grades': entry['grades'][-30:]} for name, entry in histories.items()}


def get_predictions(uid):
    user = db.collection('users').document(uid)
    exams = [dict(d.to_dict() or {}, id=d.id) for d in user.collection('examinations').stream()]
    histories = build_histories(exams)
    model_hash = [hashlib.sha256(model.read_bytes()).hexdigest() if model.is_file() else "missing" for model in map(Path, (MODEL_PATH, MODEL_PATH_G2))]
    fingerprint = hashlib.sha256(json.dumps([VERSION, model_hash, histories], sort_keys=True).encode()).hexdigest()
    ref = user.collection('aiPredictions').document('current')
    cached = ref.get().to_dict() or {}
    if cached.get('fingerprint') == fingerprint and isinstance(cached.get('predictions'), list):
        return {'predictions': cached['predictions'], 'skipped': cached.get('skipped', []), 'cached': True}
    predictions, skipped = [], []
    for name, entry in histories.items():
        history = entry["grades"]
        try:
            result = recommend_goal(name, history, entry["level"])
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
