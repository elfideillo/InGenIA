from django.urls import path
from . import views

app_name = 'ml_pipeline'

urlpatterns = [
    path('train/', views.train_models, name='train'),
    path('batch-predict/', views.batch_predict, name='batch_predict'),
    path('batch-predict/count/', views.batch_predict_count, name='batch_predict_count'),
    path('batch-predict/chunk/', views.batch_predict_chunk, name='batch_predict_chunk'),
    path('metrics/', views.model_metrics, name='metrics'),
]
