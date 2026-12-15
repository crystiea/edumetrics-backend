# EduMetrics — Academic Analytics Backend

A Python and Flask backend for EduMetrics, an academic analytics application designed for secondary school students in Singapore. The system combines experimental machine learning, statistical analysis and rule-based academic recommendations.

**[Launch EduMetrics](https://crystiea.github.io/edumetrics/dashboard.html)** · **[Frontend repository](https://github.com/crystiea/crystiea.github.io/tree/main/edumetrics)** · **[Portfolio](https://crystiea.github.io/)**

## Objectives

- Explore how historical examination results can inform academic planning.
- Compare machine learning predictions against a simple previous-grade baseline.
- Generate adaptive goals and personalised study recommendations.
- Support G2, G3 and mixed subject-level profiles.

## Architecture

```mermaid
flowchart TD
    A[EduMetrics web frontend] -->|Firebase ID token| B[Flask API]
    A --> C[Firebase Authentication and Firestore]
    B --> C
    B --> D[Grade prediction models]
    B --> E[Adaptive goal and study recommendation engines]
    D --> E
```

The frontend is hosted on GitHub Pages and the backend on Render. Firebase provides authentication and academic record storage. The API verifies Firebase ID tokens for protected requests.

## Technology stack

Python · Flask · pandas · NumPy · scikit-learn · Firebase Admin SDK · Gunicorn · Render

## Machine learning methodology

Separate models were developed for G2 and G3 grading scales. Each synthetic dataset contains 150 simulated students, 17 subjects and six examinations, producing 15,300 records and 10,200 training samples per grading scale.

The models use subject identity, previous grades, historical average, performance trend, examination number and grade volatility. Grouped cross-validation separates simulated students across training and validation folds.

### Evaluation results

Mean absolute error (MAE), measured in native grade points. Lower is better.

| Model | G3 MAE | G2 MAE |
| --- | ---: | ---: |
| Previous-grade baseline | **0.661** | **0.601** |
| Random Forest | 0.683 | 0.639 |
| Gradient Boosting | 0.727 | 0.650 |

### G3 feature comparison

| Feature configuration | MAE |
| --- | ---: |
| Previous-grade features only | 0.723 |
| Previous grades and average | 0.698 |
| Full feature set | 0.683 |

Additional features improved the tested Random Forest configurations, but neither final Random Forest model outperformed its previous-grade baseline. This is an important experimental finding, rather than evidence of predictive superiority.

The forecasts remain experimental. Academic goals and study recommendations use a hybrid approach incorporating historical performance, trends, academic rules and available forecasts. Synthetic-data evaluation does not establish accuracy on real student populations. G2 and G3 MAE values are measured on different grading scales and should not be directly compared as equivalent errors.

## Recommendation engine

The system includes adaptive academic goals, heuristic academic health scoring, subject prioritisation, aggregate improvement scenarios, subject-specific study strategies, weekly study time allocation and academic risk indicators. These outputs are planning aids, not validated assessments of student ability.

## API overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Service status |
| GET | `/api/auth-check` | Authentication check |
| POST | `/api/recommend-goals` | Adaptive academic goals |
| GET | `/api/predict` | Experimental grade predictions |
| GET | `/api/recommendations` | Academic and study recommendations |

Protected endpoints require a valid Firebase ID token in the `Authorization: Bearer <token>` header. Consult `app.py` for the exact current methods, parameters and response schemas.

## Local development

Clone the repository, create a virtual environment and install the dependencies:

```powershell
git clone https://github.com/crystiea/edumetrics-backend.git
cd edumetrics-backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Configure your own Firebase project and service account credentials using the environment configuration expected by the application. Deployment uses `FIREBASE_SERVICE_ACCOUNT_JSON` and `FRONTEND_ORIGINS`. Never commit service account credentials or private environment files. Ensure the required model files are present before starting the API.

```powershell
python app.py
```

## Limitations and future work

- Training and evaluation use synthetic rather than representative real-world academic data.
- Current models do not outperform the previous-grade baseline.
- Forecasts are not calibrated confidence estimates.
- Academic health and priority scores are heuristic, not clinically or educationally validated measures.
- Aggregate and pathway estimates are planning tools, not official admissions eligibility determinations.
- Future work could include stronger baselines, longitudinal evaluation, improved uncertainty estimates and testing with appropriately licensed or consented, privacy-preserving data.

## Author

Developed by Crystal as a personal learning and portfolio project exploring full-stack development, data analytics and applied artificial intelligence.

[GitHub profile](https://github.com/crystiea)
