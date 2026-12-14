import json
import os
from pathlib import Path
import firebase_admin
from firebase_admin import credentials, firestore


def initialize_firebase():
    try:
        firebase_admin.get_app()
    except ValueError:
        raw = os.environ.get('FIREBASE_SERVICE_ACCOUNT_JSON')
        local = Path(__file__).resolve().parents[1] / 'secrets' / 'serviceAccountKey.json'
        if raw:
            cred = credentials.Certificate(json.loads(raw))
        elif os.environ.get('GOOGLE_APPLICATION_CREDENTIALS'):
            cred = credentials.ApplicationDefault()
        elif local.is_file():
            cred = credentials.Certificate(str(local))
        else:
            cred = credentials.ApplicationDefault()
        firebase_admin.initialize_app(cred)
    return firestore.client()


db = initialize_firebase()
