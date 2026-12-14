
from functools import wraps

from flask import request, jsonify, g
from firebase_admin import auth


def require_firebase_auth(function):

    @wraps(function)
    def decorated_function(*args, **kwargs):

        authorization = request.headers.get("Authorization", "")

        if not authorization.startswith("Bearer "):

            return jsonify({
                "status": "error",
                "message": "Authentication required."
            }), 401

        token = authorization.split(" ", 1)[1]

        if not token:
            return jsonify({
                "status": "error",
                "message": "Missing authentication token."
            }), 401

        try:

            decoded_token = auth.verify_id_token(token)

            # Obtain UID only from the verified token.
            g.user_uid = decoded_token["uid"]

        except Exception:

            return jsonify({
                "status": "error",
                "message": "Invalid or expired authentication token."
            }), 401

        return function(*args, **kwargs)

    return decorated_function
