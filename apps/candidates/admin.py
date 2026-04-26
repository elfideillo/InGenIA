from django.contrib import admin
from .models import Candidate, Prediction


@admin.register(Candidate)
class CandidateAdmin(admin.ModelAdmin):
    list_display = ['candidato_id', 'especialidad_tecnica', 'departamento', 'nivel_experiencia',
                    'status', 'ml_recommendation', 'ml_score', 'created_at']
    list_filter = ['status', 'ml_recommendation', 'nivel_educativo', 'pais', 'departamento', 'especialidad_tecnica']
    search_fields = ['candidato_id', 'universidad', 'habilidades_tecnicas']
    readonly_fields = ['ml_score', 'ml_recommendation', 'ml_processed']


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ['candidate', 'recommendation', 'stage2_score', 'confidence', 'created_at']
    list_filter = ['recommendation', 'model_version']
