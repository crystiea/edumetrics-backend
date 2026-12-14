from services.firebase_service import db

try:

    collections = list(db.collections())

    print("EduMetrics Firebase Connection")
    print("===============================")

    print("Firebase connected successfully!")

    print("Root collections:", [
        collection.id for collection in collections
    ])

except Exception as error:

    print("Firebase connection failed:")
    print(error)