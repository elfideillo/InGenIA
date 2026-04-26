"""Modelos para ML pipeline."""
from django.db import models


class ModelMetrics(models.Model):
    """Métricas de los modelos ML."""

    model_name = models.CharField('Nombre del Modelo', max_length=100)
    model_version = models.CharField('Versión', max_length=50)

    # Métricas de rendimiento
    accuracy = models.FloatField('Accuracy', default=0)
    precision = models.FloatField('Precision', default=0)
    recall = models.FloatField('Recall', default=0)
    f1_score = models.FloatField('F1-Score', default=0)
    auc_roc = models.FloatField('AUC-ROC', default=0)

    # Información de entrenamiento
    training_samples = models.IntegerField('Muestras de Entrenamiento', default=0)
    training_date = models.DateTimeField('Fecha de Entrenamiento', auto_now_add=True)
    is_active = models.BooleanField('Activo', default=True)

    class Meta:
        verbose_name = 'Métrica de Modelo'
        verbose_name_plural = 'Métricas de Modelos'
        ordering = ['-training_date']

    def __str__(self):
        return f"{self.model_name} v{self.model_version} - F1: {self.f1_score:.2%}"
