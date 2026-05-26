import os
import json
import pandas as pd
import numpy as np
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import login, logout, authenticate
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import JsonResponse
from django.views.decorators.http import require_POST
from django.conf import settings

from .models import UploadedDataset, TrainedModel, Prediction
from .forms import LoginForm, RegisterForm, DatasetUploadForm, PredictionForm
from .ml_engine import train_model, predict_single


def login_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    form = LoginForm(request, data=request.POST or None)
    if request.method == 'POST' and form.is_valid():
        user = form.get_user()
        login(request, user)
        return redirect('dashboard')
    return render(request, 'defect_app/login.html', {'form': form})


def register_view(request):
    form = RegisterForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        user = form.save()
        login(request, user)
        messages.success(request, 'Account created successfully!')
        return redirect('dashboard')
    return render(request, 'defect_app/register.html', {'form': form})


def logout_view(request):
    logout(request)
    return redirect('login')


@login_required
def dashboard_view(request):
    total_models = TrainedModel.objects.count()
    total_predictions = Prediction.objects.count()
    best_model = TrainedModel.objects.order_by('-accuracy').first()
    defective_count = Prediction.objects.filter(prediction_result=1).count()
    clean_count = Prediction.objects.filter(prediction_result=0).count()

    # Model comparison data for charts
    models = TrainedModel.objects.all().order_by('-accuracy')
    model_names = [m.display_name for m in models]
    model_accs = [m.accuracy for m in models]
    model_f1s = [m.f1_score for m in models]
    model_precs = [m.precision for m in models]
    model_recs = [m.recall for m in models]

    # Severity distribution from predictions
    from django.db.models import Count
    severity_data = Prediction.objects.values('severity').annotate(count=Count('id'))
    severity_labels = [s['severity'] for s in severity_data]
    severity_counts = [s['count'] for s in severity_data]

    recent_predictions = Prediction.objects.select_related('model_used').order_by('-predicted_at')[:10]

    ctx = {
        'total_models': total_models,
        'total_predictions': total_predictions,
        'best_model': best_model,
        'defective_count': defective_count,
        'clean_count': clean_count,
        'model_names_json': json.dumps(model_names),
        'model_accs_json': json.dumps(model_accs),
        'model_f1s_json': json.dumps(model_f1s),
        'model_precs_json': json.dumps(model_precs),
        'model_recs_json': json.dumps(model_recs),
        'severity_labels_json': json.dumps(severity_labels),
        'severity_counts_json': json.dumps(severity_counts),
        'recent_predictions': recent_predictions,
        'models': models,
    }
    return render(request, 'defect_app/dashboard.html', ctx)


@login_required
def upload_dataset_view(request):
    datasets = UploadedDataset.objects.filter(uploaded_by=request.user).order_by('-uploaded_at')
    if request.method == 'POST':
        form = DatasetUploadForm(request.POST, request.FILES)
        if form.is_valid():
            dataset = form.save(commit=False)
            dataset.uploaded_by = request.user
            dataset.file_name = request.FILES['uploaded_file'].name
            dataset.save()
            # Count records
            try:
                df = pd.read_csv(dataset.uploaded_file.path)
                dataset.record_count = len(df)
                dataset.feature_count = len(df.columns)
                dataset.save()
                messages.success(request, f'Dataset uploaded: {len(df)} records, {len(df.columns)} features.')
            except Exception as e:
                messages.error(request, f'File uploaded but could not read: {e}')
            return redirect('upload_dataset')
    else:
        form = DatasetUploadForm()
    return render(request, 'defect_app/upload_dataset.html', {'form': form, 'datasets': datasets})


@login_required
def train_model_view(request):
    datasets = UploadedDataset.objects.all().order_by('-uploaded_at')
    trained_models = TrainedModel.objects.all().order_by('-trained_at')

    available_models = [
        {'key': 'random_forest', 'name': 'Random Forest', 'desc': 'Ensemble of decision trees with bagging.'},
        {'key': 'xgboost', 'name': 'XGBoost', 'desc': 'Gradient boosting, high accuracy.'},
        {'key': 'logistic_regression', 'name': 'Logistic Regression', 'desc': 'Linear baseline classifier.'},
        {'key': 'svm', 'name': 'Support Vector Machine', 'desc': 'Kernel-based margin classifier.'},
    ]

    if request.method == 'POST':
        model_name = request.POST.get('model_name')
        dataset_id = request.POST.get('dataset_id')

        if not model_name or not dataset_id:
            return JsonResponse({'error': 'Please select both a model and a dataset.'}, status=400)

        try:
            dataset = UploadedDataset.objects.get(id=dataset_id)
        except UploadedDataset.DoesNotExist:
            return JsonResponse({'error': 'Dataset not found.'}, status=404)

        import uuid
        import threading
        from .ml_engine import train_in_background, update_training_progress

        task_id = uuid.uuid4().hex
        update_training_progress(task_id, 0, "pending", "Initializing training task...")

        # Start training in a background thread
        thread = threading.Thread(
            target=train_in_background,
            args=(task_id, model_name, dataset.id, request.user.id)
        )
        thread.daemon = True
        thread.start()

        return JsonResponse({'status': 'started', 'task_id': task_id})

    return render(request, 'defect_app/train_model.html', {
        'datasets': datasets,
        'trained_models': trained_models,
        'available_models': available_models,
    })


@login_required
def model_results_view(request, model_id):
    tm = get_object_or_404(TrainedModel, id=model_id)
    cm_plot = request.session.pop('cm_plot', None)
    roc_plot = request.session.pop('roc_plot', None)
    fi_plot = request.session.pop('fi_plot', None)

    # Check background training progress registry for cached plots
    if not cm_plot or not roc_plot or not fi_plot:
        from .ml_engine import TRAINING_PROGRESS
        for task in TRAINING_PROGRESS.values():
            if task.get('model_id') == tm.id:
                if not cm_plot:
                    cm_plot = task.get('cm_plot')
                if not roc_plot:
                    roc_plot = task.get('roc_plot')
                if not fi_plot:
                    fi_plot = task.get('fi_plot')
                break

    # If not in session (e.g. page refresh), regenerate
    if not cm_plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import seaborn as sns
        import numpy as np
        from .ml_engine import generate_confusion_matrix_plot, generate_feature_importance_plot
        cm = np.array(tm.confusion_matrix_data)
        cm_plot = generate_confusion_matrix_plot(cm, tm.display_name)
        importances = np.array(list(tm.feature_importances.values()))
        fi_plot = generate_feature_importance_plot(importances, tm.display_name)

    metrics = [
        ('Accuracy', tm.accuracy, '#64ffda', 'bi-speedometer2'),
        ('Precision', tm.precision, '#e94560', 'bi-bullseye'),
        ('Recall', tm.recall, '#ffd700', 'bi-arrow-repeat'),
        ('F1-Score', tm.f1_score, '#533483', 'bi-trophy'),
    ]
    return render(request, 'defect_app/model_results.html', {
        'model': tm,
        'cm_plot': cm_plot,
        'roc_plot': roc_plot,
        'fi_plot': fi_plot,
        'metrics': metrics,
    })


@login_required
def compare_models_view(request):
    models = TrainedModel.objects.all().order_by('-accuracy')
    model_names = [m.display_name for m in models]
    accs = [m.accuracy for m in models]
    precs = [m.precision for m in models]
    recs = [m.recall for m in models]
    f1s = [m.f1_score for m in models]

    return render(request, 'defect_app/compare_models.html', {
        'models': models,
        'model_names_json': json.dumps(model_names),
        'accs_json': json.dumps(accs),
        'precs_json': json.dumps(precs),
        'recs_json': json.dumps(recs),
        'f1s_json': json.dumps(f1s),
    })


@login_required
def predict_view(request):
    trained_models = TrainedModel.objects.all().order_by('-accuracy')
    form = PredictionForm(request.POST or None)
    result = None

    if request.method == 'POST' and form.is_valid():
        model_id = request.POST.get('model_id')
        if not model_id:
            messages.error(request, 'Please select a trained model.')
        else:
            try:
                tm = TrainedModel.objects.get(id=model_id)
            except TrainedModel.DoesNotExist:
                messages.error(request, 'Model not found.')
                return redirect('predict')

            input_data = {
                'lines_of_code': form.cleaned_data['lines_of_code'],
                'cyclomatic_complexity': form.cleaned_data['cyclomatic_complexity'],
                'code_churn': form.cleaned_data['code_churn'],
                'number_of_functions': form.cleaned_data['number_of_functions'],
                'inheritance_depth': form.cleaned_data['inheritance_depth'],
                'coupling': form.cleaned_data['coupling'],
                'cohesion': form.cleaned_data['cohesion'],
                'comment_density': form.cleaned_data['comment_density'],
                'developer_experience': form.cleaned_data['developer_experience'],
                'prior_bugs': form.cleaned_data['prior_bugs'],
                'test_coverage': form.cleaned_data['test_coverage'],
                'code_review_time': form.cleaned_data['code_review_time'],
                'response_time': form.cleaned_data['response_time'],
                'memory_usage': form.cleaned_data['memory_usage'],
                'programming_language': form.cleaned_data['programming_language'],
                'module_type': form.cleaned_data['module_type'],
            }

            pred_result, error = predict_single(tm.name, input_data)
            if error:
                messages.error(request, error)
            else:
                result = pred_result
                # Save prediction
                Prediction.objects.create(
                    module_name=form.cleaned_data.get('module_name') or 'Unnamed Module',
                    model_used=tm,
                    prediction_result=pred_result['result'],
                    prediction_label=pred_result['label'],
                    probability_defective=pred_result['prob_defective'],
                    severity=pred_result['severity'],
                    input_features=input_data,
                    predicted_by=request.user,
                )

    return render(request, 'defect_app/predict.html', {
        'form': form,
        'trained_models': trained_models,
        'result': result,
    })


@login_required
def predictions_history_view(request):
    predictions = Prediction.objects.select_related('model_used', 'predicted_by').order_by('-predicted_at')
    return render(request, 'defect_app/predictions_history.html', {'predictions': predictions})


@login_required
def dataset_analytics_view(request):
    # Load the default dataset for analytics
    default_csv = os.path.join(settings.MEDIA_ROOT, 'datasets', 'HSoMLSDP_software_defect_dataset_5000.csv')
    df = pd.read_csv(default_csv)

    # Stats
    total = len(df)
    defective = int(df['Defect_Label'].sum())
    clean = total - defective

    # Language distribution
    lang_counts = df['Programming_Language'].value_counts().to_dict()
    # Module type distribution
    module_counts = df['Module_Type'].value_counts().to_dict()
    # Severity distribution (exclude NaN)
    severity_counts = df['Defect_Severity'].dropna().value_counts().to_dict()

    # Avg metrics by language
    avg_by_lang = df.groupby('Programming_Language')['Defect_Label'].mean().mul(100).round(2).to_dict()

    # Complexity distribution buckets
    df['complexity_bucket'] = pd.cut(df['Cyclomatic_Complexity'], bins=[0,10,20,40,200], labels=['Low','Medium','High','Very High'])
    complexity_dist = df['complexity_bucket'].value_counts().to_dict()

    return render(request, 'defect_app/dataset_analytics.html', {
        'total': total,
        'defective': defective,
        'clean': clean,
        'lang_labels_json': json.dumps(list(lang_counts.keys())),
        'lang_counts_json': json.dumps(list(lang_counts.values())),
        'module_labels_json': json.dumps(list(module_counts.keys())),
        'module_counts_json': json.dumps(list(module_counts.values())),
        'severity_labels_json': json.dumps(list(severity_counts.keys())),
        'severity_counts_json': json.dumps(list(severity_counts.values())),
        'avg_by_lang_json': json.dumps(avg_by_lang),
        'complexity_labels_json': json.dumps(list(complexity_dist.keys())),
        'complexity_counts_json': json.dumps(list(complexity_dist.values())),
        'defect_ratio_json': json.dumps({'Defective': defective, 'Non-Defective': clean}),
    })


# Template tag: pass metrics list to model_results
from django.template import Library


@login_required
def train_status_view(request, task_id):
    from .ml_engine import get_training_progress
    progress_info = get_training_progress(task_id)
    return JsonResponse(progress_info)
