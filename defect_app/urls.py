from django.urls import path
from . import views

urlpatterns = [
    path('login/', views.login_view, name='login'),
    path('register/', views.register_view, name='register'),
    path('logout/', views.logout_view, name='logout'),
    path('dashboard/', views.dashboard_view, name='dashboard'),
    path('upload/', views.upload_dataset_view, name='upload_dataset'),
    path('train/', views.train_model_view, name='train_model'),
    path('train/status/<str:task_id>/', views.train_status_view, name='train_status'),
    path('results/<int:model_id>/', views.model_results_view, name='model_results'),
    path('compare/', views.compare_models_view, name='compare_models'),
    path('predict/', views.predict_view, name='predict'),
    path('history/', views.predictions_history_view, name='predictions_history'),
    path('analytics/', views.dataset_analytics_view, name='dataset_analytics'),
]
