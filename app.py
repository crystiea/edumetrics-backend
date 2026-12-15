import os
from flask import Flask, jsonify, g, request
from flask_cors import CORS
from services.auth_service import require_firebase_auth
from services.prediction_service import get_predictions
from services.recommendation_service import get_recommendations

app = Flask(__name__)
origins = os.environ.get('FRONTEND_ORIGINS', 'http://127.0.0.1:5500,http://localhost:5500')
CORS(app, resources={r'/api/*': {'origins': [x.strip() for x in origins.split(',') if x.strip()]}})

@app.get('/')
def home():
    return jsonify(status='success', message='EduMetrics AI Backend is running!')

@app.get('/api/auth-check')
@require_firebase_auth
def auth_check():
    return jsonify(status='success', uid=g.user_uid, message='Firebase authentication successful.')

@app.post('/api/predict')
@app.post('/api/recommend-goals')
@require_firebase_auth
def predictions():
    try:
        result = get_predictions(g.user_uid)
        return jsonify(status='success', **result, recommendations=result['predictions'], skipped_subjects=result['skipped'])
    except Exception:
        app.logger.exception('Prediction request failed')
        return jsonify(status='error', message='Unable to generate predictions.'), 500

@app.get('/api/recommendations')
@require_firebase_auth
def recommendations():
    try:
        hours = request.args.get('weekly_hours')

        if hours is not None:
            hours = float(hours)

        result = get_recommendations(
            g.user_uid,
            weekly_hours=hours
        )

        return jsonify({
            **result,
            'status': 'success'
        })

    except ValueError as error:
        return jsonify(
            status='error',
            message=str(error)
        ), 400

    except Exception:
        app.logger.exception(
            'Recommendation request failed'
        )

        return jsonify(
            status='error',
            message='Unable to generate recommendations.'
        ), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', '5000')), debug=False)
