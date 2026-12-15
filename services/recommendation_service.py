"""Authenticated-user recommendation orchestration. No client-supplied UID."""
import hashlib
import json
from datetime import datetime, date
from zoneinfo import ZoneInfo
from math import isfinite
from firebase_admin import firestore
from services.firebase_service import db
from services.prediction_service import build_histories, get_predictions
from ml.recommend_study import recommend_study, label, points, VERSION as ENGINE_VERSION

VERSION = 'recommendations-v2'


def key(value):
    return str(value or '').strip().casefold()


def read_doc(user, collection, document):
    return user.collection(collection).document(document).get().to_dict() or {}


def prepare_subjects(profile, histories, predictions, goals, calendar, today):
    stream = str(profile.get('stream') or '').upper()
    if stream not in ('G2', 'G3', 'SBB'):
        raise ValueError('Complete your student profile first.')
    subjects = profile.get('subjects') or profile.get('selectedSubjects') or []
    history_map = {key(n): h for n, h in histories.items()}
    forecast_map = {(key(p.get('subject')), p.get('level')): p for p in predictions}
    rows, seen = [], set()
    for item in subjects:
        name = str(item.get('subject') or item.get('name') or item.get('title') or '').strip() if isinstance(item, dict) else str(item or '').strip()
        raw_level = item.get('level') or item.get('stream') if isinstance(item, dict) else None
        level = str(raw_level or '').strip().upper()
        if level not in ('G2', 'G3'):
            if stream in ('G2', 'G3'):
                level = stream
            else:
                level = history_map.get(key(name), {}).get('level')
                if level not in ('G2', 'G3'):
                    level = 'G3' if key(name) in ('a-math', 'additional mathematics') else None
        if not name or level not in ('G2', 'G3'):
            raise ValueError(f'Check the subject name and G2/G3 level in your profile: {name or "unnamed subject"}.')
        ident = (key(name), level)
        if ident in seen:
            continue
        seen.add(ident)
        h = history_map.get(key(name), {})
        history = [label(g, level) for g in h.get('grades', [])] if h.get('level') == level else []
        p = forecast_map.get(ident, {}) if history else {}
        target = p.get('target_grade')
        matching = [g for g in goals if key(g.get('subject')) == key(name) and str(g.get('level') or stream).upper() == level and key(g.get('status')) not in ('completed','achieved','expired') and points(g.get('target'), level) is not None]
        if matching:
            stages = ['WA1','WA2','WA3','WA4','EOY','PRELIM','O_LEVEL','N_LEVEL','SBB_NATIONAL']
            def goal_order(g):
                stage = g.get('targetExamType')
                return (str(g.get('targetExamYear') or '9999'), stages.index(stage) if stage in stages else 99)
            target = min(matching, key=goal_order)['target']
        days = []
        for exam in calendar:
            exam_subject = key(exam.get('subject'))
            if exam_subject != key(name) and not exam_subject.startswith(key(name) + ' ('):
                continue
            try:
                delta = (date.fromisoformat(str(exam.get('date'))) - today).days
            except (ValueError, TypeError):
                continue
            if delta >= 0:
                days.append(delta)
        rows.append(dict(name=name, level=level, history=history, target_grade=target,
                         predicted_grade=p.get('predicted_grade') if p.get('prediction_method') == 'Experimental Random Forest' else None,
                         days_until_exam=min(days) if days else None))
    return stream, rows


def get_recommendations(uid, weekly_hours=None):
    user = db.collection('users').document(uid)
    profile = user.get().to_dict() or {}
    exams = [dict(d.to_dict() or {}, id=d.id) for d in user.collection('examinations').stream()]
    histories = build_histories(exams)
    prediction_result = get_predictions(uid)
    goals = read_doc(user, 'academicGoals', 'current').get('goals') or []
    calendar = [d.to_dict() or {} for d in user.collection('examCalendar').stream()]
    settings = read_doc(user, 'aggregateSettings', 'elr2b2')
    preferences = read_doc(user, 'studyPreferences', 'current')
    hours = preferences.get('weeklyHours', 10) if weekly_hours is None else weekly_hours
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not isfinite(hours) or not 0 <= hours <= 168:
        raise ValueError('Weekly study hours must be between 0 and 168.')
    today = datetime.now(ZoneInfo('Asia/Singapore')).date()
    stream, subjects = prepare_subjects(profile, histories, prediction_result['predictions'], goals, calendar, today)
    r2 = [settings.get('subjectOne'), settings.get('subjectTwo')]
    if not all(r2) or r2[0] == r2[1]:
        r2 = None
    allowed = ('ELMAB3',) if stream in ('G2','SBB') else ('L1R4','L1R5','ELR2B2')
    raw_targets = preferences.get('aggregateTargets') or {}
    targets = {k:v for k,v in raw_targets.items() if k in allowed and type(v) is int and v > 0} if isinstance(raw_targets, dict) else {}
    fingerprint = hashlib.sha256(json.dumps([VERSION, ENGINE_VERSION, today.isoformat(), stream, subjects, hours, r2, targets], sort_keys=True).encode()).hexdigest()
    ref = user.collection('aiRecommendations').document('current')
    cached = ref.get().to_dict() or {}
    transient = any(p.get('prediction_method') == 'Rule-based fallback' for p in prediction_result['predictions'])
    if not transient and cached.get('fingerprint') == fingerprint and isinstance(cached.get('result'), dict):
        return dict(cached['result'], cached=True)
    result = recommend_study(subjects, stream=stream, weekly_hours=hours, r2=r2, aggregate_targets=targets)
    result.update(weekly_hours=hours, aggregate_targets=targets, as_of=today.isoformat(), cached=False)
    if not transient:
        ref.set(dict(fingerprint=fingerprint, version=VERSION, result=result, updatedAt=firestore.SERVER_TIMESTAMP))
    return result
