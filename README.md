# HSoMLSDP – Software Defect Prediction System

Django-based ML web application for college project submission.

## Quick Start

```bash
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000

Login: **admin / admin123**

## Features
- 4 ML Models: Random Forest, XGBoost, Logistic Regression, SVM
- Confusion Matrix, ROC Curve, Feature Importance plots
- Model comparison: bar charts, line graphs, radar charts, pie charts
- Prediction interface with probability and severity output
- Dataset analytics dashboard (8 chart types)

## Dataset
`HSoMLSDP_software_defect_dataset_5000.csv` — 5,000 software modules, 18 features, binary defect label.
