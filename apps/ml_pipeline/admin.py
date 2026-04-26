from django.contrib import admin
from .models import ModelMetrics


@admin.register(ModelMetrics)
class ModelMetricsAdmin(admin.ModelAdmin):
    list_display = ['model_name', 'model_version', 'f1_score', 'auc_roc', 'is_active', 'training_date']
    list_filter = ['is_active', 'model_name']
