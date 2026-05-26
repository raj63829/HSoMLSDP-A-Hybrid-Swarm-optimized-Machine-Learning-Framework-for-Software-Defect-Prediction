import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import base64
from io import BytesIO

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from django.conf import settings


FEATURE_COLUMNS = [
    'Lines_of_Code', 'Cyclomatic_Complexity', 'Code_Churn',
    'Number_of_Functions', 'Inheritance_Depth', 'Coupling', 'Cohesion',
    'Comment_Density', 'Developer_Experience_Years', 'Prior_Bugs',
    'Test_Coverage_Percentage', 'Code_Review_Time_Hours',
    'Response_Time_Seconds', 'Memory_Usage_MB',
    'Programming_Language_enc', 'Module_Type_enc',
]
TARGET_COLUMN = 'Defect_Label'

LANG_ENCODER = LabelEncoder()
LANG_ENCODER.fit(['Java', 'C++', 'Python', 'JavaScript', 'C#'])
MODULE_ENCODER = LabelEncoder()
MODULE_ENCODER.fit(['UI', 'Backend', 'API', 'Security', 'Database', 'Analytics'])


def preprocess_dataframe(df):
    df = df.copy()
    # Filter rows to only keep supported Programming Languages and Module Types
    df = df[df['Programming_Language'].isin(LANG_ENCODER.classes_)]
    df = df[df['Module_Type'].isin(MODULE_ENCODER.classes_)]
    
    df['Defect_Severity'] = df['Defect_Severity'].fillna('None')
    df['Programming_Language_enc'] = LANG_ENCODER.transform(df['Programming_Language'])
    df['Module_Type_enc'] = MODULE_ENCODER.transform(df['Module_Type'])
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y.values, scaler


def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100, facecolor='#1a1a2e')
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_b64


def generate_confusion_matrix_plot(cm, model_name):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Non-Defective', 'Defective'],
        yticklabels=['Non-Defective', 'Defective'],
        ax=ax, linewidths=0.5, linecolor='#0f3460',
        annot_kws={"size": 14, "weight": "bold", "color": "white"}
    )
    ax.set_title(f'Confusion Matrix – {model_name}', color='#e94560', fontsize=14, pad=15)
    ax.set_xlabel('Predicted Label', color='#a8b2d8', fontsize=11)
    ax.set_ylabel('True Label', color='#a8b2d8', fontsize=11)
    ax.tick_params(colors='#a8b2d8')
    plt.setp(ax.get_xticklabels(), color='#a8b2d8')
    plt.setp(ax.get_yticklabels(), color='#a8b2d8')
    return fig_to_base64(fig)


def generate_roc_curve_plot(y_test, y_prob, model_name):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    ax.plot(fpr, tpr, color='#e94560', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='#a8b2d8', lw=1, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', color='#a8b2d8')
    ax.set_ylabel('True Positive Rate', color='#a8b2d8')
    ax.set_title(f'ROC Curve – {model_name}', color='#e94560', fontsize=14)
    ax.legend(loc='lower right', facecolor='#16213e', labelcolor='#a8b2d8')
    ax.tick_params(colors='#a8b2d8')
    ax.spines['bottom'].set_color('#a8b2d8')
    ax.spines['left'].set_color('#a8b2d8')
    ax.spines['top'].set_color('#16213e')
    ax.spines['right'].set_color('#16213e')
    return fig_to_base64(fig)


def generate_feature_importance_plot(importances, model_name):
    feat_names = [
        'Lines of Code', 'Cyclomatic Complexity', 'Code Churn',
        'Num Functions', 'Inheritance Depth', 'Coupling', 'Cohesion',
        'Comment Density', 'Dev Experience', 'Prior Bugs',
        'Test Coverage', 'Code Review Time',
        'Response Time', 'Memory Usage', 'Language', 'Module Type',
    ]
    indices = np.argsort(importances)[::-1]
    top_n = 10
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, top_n))
    bars = ax.barh(
        range(top_n),
        importances[indices[:top_n]][::-1],
        color=colors, edgecolor='none'
    )
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feat_names[i] for i in indices[:top_n]][::-1], color='#a8b2d8', fontsize=10)
    ax.set_xlabel('Importance Score', color='#a8b2d8')
    ax.set_title(f'Feature Importances – {model_name}', color='#e94560', fontsize=14)
    ax.tick_params(colors='#a8b2d8', axis='x')
    ax.spines['bottom'].set_color('#a8b2d8')
    ax.spines['left'].set_color('#a8b2d8')
    ax.spines['top'].set_color('#16213e')
    ax.spines['right'].set_color('#16213e')
    return fig_to_base64(fig)


def train_model(model_name, csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['Defect_Label'])
    
    # Filter rows to only keep supported Programming Languages and Module Types
    df = df[df['Programming_Language'].isin(LANG_ENCODER.classes_)]
    df = df[df['Module_Type'].isin(MODULE_ENCODER.classes_)]
    
    # Stratified downsampling specifically for SVM to prevent extremely long training times
    if model_name == 'svm' and len(df) > 5000:
        df, _ = train_test_split(
            df,
            train_size=5000,
            random_state=42,
            stratify=df['Defect_Label']
        )
        
    X, y, scaler = preprocess_dataframe(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model_map = {
        'random_forest': RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1),
        'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
        'svm': SVC(probability=True, kernel='rbf', C=1.0, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        model_map['xgboost'] = XGBClassifier(
            n_estimators=150, max_depth=6, learning_rate=0.1,
            random_state=42, eval_metric='logloss', verbosity=0
        )

    display_names = {
        'random_forest': 'Random Forest',
        'xgboost': 'XGBoost',
        'logistic_regression': 'Logistic Regression',
        'svm': 'Support Vector Machine',
    }

    if model_name not in model_map:
        return None, f"Model '{model_name}' not available."

    clf = model_map[model_name]
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Feature importances
    if hasattr(clf, 'feature_importances_'):
        importances = clf.feature_importances_
    elif hasattr(clf, 'coef_'):
        importances = np.abs(clf.coef_[0])
    else:
        importances = np.ones(len(FEATURE_COLUMNS)) / len(FEATURE_COLUMNS)

    feat_importance_dict = dict(zip(FEATURE_COLUMNS, importances.tolist()))

    # Save model + scaler
    models_dir = settings.TRAINED_MODELS_DIR
    os.makedirs(models_dir, exist_ok=True)
    model_file = os.path.join(models_dir, f'{model_name}.pkl')
    scaler_file = os.path.join(models_dir, f'{model_name}_scaler.pkl')
    joblib.dump(clf, model_file)
    joblib.dump(scaler, scaler_file)

    # Generate plots
    cm_plot = generate_confusion_matrix_plot(np.array(cm), display_names[model_name])
    roc_plot = generate_roc_curve_plot(y_test, y_prob, display_names[model_name])
    fi_plot = generate_feature_importance_plot(importances, display_names[model_name])

    return {
        'name': model_name,
        'display_name': display_names[model_name],
        'accuracy': round(acc * 100, 2),
        'precision': round(prec * 100, 2),
        'recall': round(rec * 100, 2),
        'f1_score': round(f1 * 100, 2),
        'confusion_matrix': cm,
        'feature_importances': feat_importance_dict,
        'model_file': model_file,
        'cm_plot': cm_plot,
        'roc_plot': roc_plot,
        'fi_plot': fi_plot,
    }, None


def predict_single(model_name, input_data):
    models_dir = settings.TRAINED_MODELS_DIR
    model_file = os.path.join(models_dir, f'{model_name}.pkl')
    scaler_file = os.path.join(models_dir, f'{model_name}_scaler.pkl')

    if not os.path.exists(model_file):
        return None, f"Model '{model_name}' not trained yet."

    clf = joblib.load(model_file)
    scaler = joblib.load(scaler_file)

    features = np.array([[
        input_data['lines_of_code'],
        input_data['cyclomatic_complexity'],
        input_data['code_churn'],
        input_data['number_of_functions'],
        input_data['inheritance_depth'],
        input_data['coupling'],
        input_data['cohesion'],
        input_data['comment_density'],
        input_data['developer_experience'],
        input_data['prior_bugs'],
        input_data['test_coverage'],
        input_data['code_review_time'],
        input_data['response_time'],
        input_data['memory_usage'],
        LANG_ENCODER.transform([input_data['programming_language']])[0],
        MODULE_ENCODER.transform([input_data['module_type']])[0],
    ]])

    features_scaled = scaler.transform(features)
    pred = clf.predict(features_scaled)[0]
    prob = clf.predict_proba(features_scaled)[0]

    prob_defective = prob[1] * 100
    label = 'Defective' if pred == 1 else 'Non-Defective'

    if pred == 1:
        if prob_defective >= 85:
            severity = 'Critical'
        elif prob_defective >= 70:
            severity = 'High'
        elif prob_defective >= 55:
            severity = 'Medium'
        else:
            severity = 'Low'
    else:
        severity = 'None'

    return {
        'result': int(pred),
        'label': label,
        'prob_defective': round(prob_defective, 2),
        'prob_clean': round(prob[0] * 100, 2),
        'severity': severity,
    }, None


TRAINING_PROGRESS = {}

def get_training_progress(task_id):
    return TRAINING_PROGRESS.get(task_id, {"status": "unknown", "progress": 0, "step": "", "error": None})

def update_training_progress(task_id, progress, status="training", step="", error=None, model_id=None):
    TRAINING_PROGRESS[task_id] = {
        "status": status,
        "progress": progress,
        "step": step,
        "error": error,
        "model_id": model_id
    }

def train_in_background(task_id, model_name, dataset_id, user_id):
    from django.db import close_old_connections
    from django.contrib.auth.models import User
    from .models import UploadedDataset, TrainedModel
    import time
    
    try:
        close_old_connections()
        dataset = UploadedDataset.objects.get(id=dataset_id)
        user = User.objects.get(id=user_id)
        
        # Step 1: Preprocessing (10%)
        update_training_progress(task_id, 10, "training", "Loading and preprocessing dataset...")
        df = pd.read_csv(dataset.uploaded_file.path)
        df = df.dropna(subset=['Defect_Label'])
        df = df[df['Programming_Language'].isin(LANG_ENCODER.classes_)]
        df = df[df['Module_Type'].isin(MODULE_ENCODER.classes_)]
        
        # Step 2: Downsampling for SVM (15%)
        if model_name == 'svm' and len(df) > 5000:
            update_training_progress(task_id, 15, "training", "Applying stratified downsampling for SVM...")
            df, _ = train_test_split(df, train_size=5000, random_state=42, stratify=df['Defect_Label'])
            
        X, y, scaler = preprocess_dataframe(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        
        # Step 3: Fitting model (20% to 75%)
        update_training_progress(task_id, 20, "training", f"Initializing {model_name}...")
        
        model_map = {
            'random_forest': RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1),
            'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
            'svm': SVC(probability=True, kernel='rbf', C=1.0, random_state=42),
        }
        if XGBOOST_AVAILABLE:
            model_map['xgboost'] = XGBClassifier(
                n_estimators=150, max_depth=6, learning_rate=0.1,
                random_state=42, eval_metric='logloss', verbosity=0
            )
            
        clf = model_map[model_name]
        
        # Fit with progress updates
        if model_name == 'random_forest':
            # RF warm start
            clf.warm_start = True
            for i in range(1, 6):
                clf.n_estimators = i * 30
                clf.fit(X_train, y_train)
                update_training_progress(task_id, 20 + i * 11, "training", f"Fitting Random Forest trees ({clf.n_estimators}/150)...")
        elif model_name == 'xgboost' and XGBOOST_AVAILABLE:
            # XGB warm start
            clf.warm_start = True
            for i in range(1, 6):
                clf.n_estimators = i * 30
                clf.fit(X_train, y_train)
                update_training_progress(task_id, 20 + i * 11, "training", f"Fitting XGBoost boosters ({clf.n_estimators}/150)...")
        else:
            # Standard fit with simulated steps for SVM / Logistic Regression
            update_training_progress(task_id, 35, "training", f"Fitting {model_name} model to training data (this may take a few seconds)...")
            clf.fit(X_train, y_train)
            update_training_progress(task_id, 75, "training", "Model fitting complete. Evaluating metrics...")
            
        # Step 4: Evaluation & Metrics (80%)
        update_training_progress(task_id, 80, "training", "Calculating predictions and metrics...")
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        if hasattr(clf, 'feature_importances_'):
            importances = clf.feature_importances_
        elif hasattr(clf, 'coef_'):
            importances = np.abs(clf.coef_[0])
        else:
            importances = np.ones(len(FEATURE_COLUMNS)) / len(FEATURE_COLUMNS)
            
        feat_importance_dict = dict(zip(FEATURE_COLUMNS, importances.tolist()))
        
        # Save model file
        update_training_progress(task_id, 85, "training", "Saving model and scaler to disk...")
        models_dir = settings.TRAINED_MODELS_DIR
        os.makedirs(models_dir, exist_ok=True)
        model_file = os.path.join(models_dir, f'{model_name}.pkl')
        scaler_file = os.path.join(models_dir, f'{model_name}_scaler.pkl')
        joblib.dump(clf, model_file)
        joblib.dump(scaler, scaler_file)
        
        # Step 5: Plot generation (90%)
        update_training_progress(task_id, 90, "training", "Generating visualization plots...")
        display_names = {
            'random_forest': 'Random Forest',
            'xgboost': 'XGBoost',
            'logistic_regression': 'Logistic Regression',
            'svm': 'Support Vector Machine',
        }
        cm_plot = generate_confusion_matrix_plot(np.array(cm), display_names[model_name])
        roc_plot = generate_roc_curve_plot(y_test, y_prob, display_names[model_name])
        fi_plot = generate_feature_importance_plot(importances, display_names[model_name])
        
        # Step 6: Save to DB (95%)
        update_training_progress(task_id, 95, "training", "Writing training metadata to database...")
        
        close_old_connections()
        tm, created = TrainedModel.objects.update_or_create(
            name=model_name,
            defaults={
                'display_name': display_names[model_name],
                'accuracy': round(acc * 100, 2),
                'precision': round(prec * 100, 2),
                'recall': round(rec * 100, 2),
                'f1_score': round(f1 * 100, 2),
                'model_file': model_file,
                'dataset': dataset,
                'confusion_matrix_data': cm,
                'feature_importances': feat_importance_dict,
            }
        )
        
        # Complete
        update_training_progress(
            task_id, 
            100, 
            "completed", 
            step="Training complete!", 
            model_id=tm.id
        )
        # Store plots in task progress dictionary
        TRAINING_PROGRESS[task_id]['cm_plot'] = cm_plot
        TRAINING_PROGRESS[task_id]['roc_plot'] = roc_plot
        TRAINING_PROGRESS[task_id]['fi_plot'] = fi_plot
        
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print("Training background error:", tb)
        update_training_progress(task_id, 0, "failed", step="Error occurred during training.", error=str(e))
    finally:
        close_old_connections()
