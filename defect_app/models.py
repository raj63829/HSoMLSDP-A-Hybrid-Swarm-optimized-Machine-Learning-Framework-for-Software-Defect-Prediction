from django.db import models
from django.contrib.auth.models import User


class UploadedDataset(models.Model):
    file_name = models.CharField(max_length=255)
    uploaded_file = models.FileField(upload_to='datasets/')
    uploaded_at = models.DateTimeField(auto_now_add=True)
    uploaded_by = models.ForeignKey(User, on_delete=models.CASCADE)
    record_count = models.IntegerField(default=0)
    feature_count = models.IntegerField(default=0)
    is_active = models.BooleanField(default=True)

    def __str__(self):
        return self.file_name

    class Meta:
        ordering = ['-uploaded_at']


class TrainedModel(models.Model):
    MODEL_CHOICES = [
        ('random_forest', 'Random Forest'),
        ('xgboost', 'XGBoost'),
        ('logistic_regression', 'Logistic Regression'),
        ('svm', 'Support Vector Machine'),
    ]
    name = models.CharField(max_length=100, choices=MODEL_CHOICES)
    display_name = models.CharField(max_length=100)
    accuracy = models.FloatField(default=0.0)
    precision = models.FloatField(default=0.0)
    recall = models.FloatField(default=0.0)
    f1_score = models.FloatField(default=0.0)
    trained_at = models.DateTimeField(auto_now_add=True)
    model_file = models.CharField(max_length=255, blank=True)
    dataset = models.ForeignKey(UploadedDataset, on_delete=models.SET_NULL, null=True, blank=True)
    hyperparams = models.JSONField(default=dict, blank=True)
    confusion_matrix_data = models.JSONField(default=list, blank=True)
    feature_importances = models.JSONField(default=dict, blank=True)
    is_best = models.BooleanField(default=False)

    def __str__(self):
        return f"{self.display_name} ({self.accuracy:.2%})"

    class Meta:
        ordering = ['-accuracy']


class Prediction(models.Model):
    module_name = models.CharField(max_length=200, blank=True)
    model_used = models.ForeignKey(TrainedModel, on_delete=models.SET_NULL, null=True)
    prediction_result = models.IntegerField()  # 0 or 1
    prediction_label = models.CharField(max_length=50)  # Defective / Non-Defective
    probability_defective = models.FloatField(default=0.0)
    severity = models.CharField(max_length=50, blank=True)
    input_features = models.JSONField(default=dict)
    predicted_at = models.DateTimeField(auto_now_add=True)
    predicted_by = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)

    def __str__(self):
        return f"{self.module_name} → {self.prediction_label}"

    class Meta:
        ordering = ['-predicted_at']
