"""Views para ML pipeline."""
from django.shortcuts import render, redirect
from django.contrib import messages
from django.http import JsonResponse
from django.views.decorators.http import require_POST

from apps.candidates.models import Candidate
from .services import get_pipeline
from .training import train_ml_models


def train_models(request):
    """Entrena los modelos ML con los datos disponibles."""
    if request.method == 'POST':
        try:
            metrics = train_ml_models()
            messages.success(
                request,
                f"Modelos entrenados exitosamente. "
                f"Random Forest F1-Score: {metrics['rf_f1']:.2%}"
            )
        except Exception as e:
            messages.error(request, f"Error entrenando modelos: {str(e)}")

        return redirect('dashboard:index')

    return render(request, 'ml_pipeline/train.html')


def _build_candidate_filter(params):
    """Construye filtro de candidatos a partir de parámetros GET/POST."""
    filters = {'ml_processed': False}
    if params.get('departamento'):
        filters['departamento'] = params['departamento']
    if params.get('especialidad'):
        filters['especialidad_tecnica'] = params['especialidad']
    if params.get('segmento'):
        filters['segmento_negocio'] = params['segmento']
    if params.get('nivel_experiencia'):
        filters['nivel_experiencia'] = params['nivel_experiencia']
    if params.get('pais'):
        filters['pais'] = params['pais']
    if params.get('nivel_educativo'):
        filters['nivel_educativo'] = params['nivel_educativo']
    return filters


def batch_predict(request):
    """Muestra la página de procesamiento ML con filtros y progreso en tiempo real."""
    pending_qs = Candidate.objects.filter(ml_processed=False)

    # Opciones para los filtros (solo valores que existen en candidatos pendientes)
    context = {
        'pending_count': pending_qs.count(),
        'departamentos': pending_qs.values_list('departamento', flat=True).distinct().order_by('departamento'),
        'especialidades': pending_qs.values_list('especialidad_tecnica', flat=True).distinct().order_by('especialidad_tecnica'),
        'segmentos': pending_qs.values_list('segmento_negocio', flat=True).distinct().order_by('segmento_negocio'),
        'niveles_experiencia': pending_qs.values_list('nivel_experiencia', flat=True).distinct().order_by('nivel_experiencia'),
        'paises': pending_qs.values_list('pais', flat=True).distinct().order_by('pais'),
        'niveles_educativos': pending_qs.values_list('nivel_educativo', flat=True).distinct().order_by('nivel_educativo'),
    }
    return render(request, 'ml_pipeline/batch_predict.html', context)


@require_POST
def batch_predict_count(request):
    """Retorna la cantidad de candidatos que coinciden con los filtros."""
    import json
    params = json.loads(request.body) if request.body else {}
    filters = _build_candidate_filter(params)
    count = Candidate.objects.filter(**filters).count()
    return JsonResponse({'count': count})


@require_POST
def batch_predict_chunk(request):
    """Procesa un lote pequeño de candidatos según filtros y retorna el progreso."""
    import json
    params = json.loads(request.body) if request.body else {}
    filters = _build_candidate_filter(params)

    batch_size = 100
    candidates = Candidate.objects.filter(**filters)[:batch_size]
    pipeline = get_pipeline()
    processed = 0
    errors = 0

    for candidate in candidates:
        try:
            result = pipeline.predict(candidate)
            candidate.ml_score = result['stage2_score'] * 100
            candidate.ml_recommendation = result['recommendation']
            candidate.ml_processed = True
            candidate.save()
            processed += 1
        except Exception:
            errors += 1

    remaining = Candidate.objects.filter(**filters).count()

    return JsonResponse({
        'processed': processed,
        'errors': errors,
        'remaining': remaining,
        'done': remaining == 0,
    })


def model_metrics(request):
    """Muestra métricas de los modelos."""
    # Métricas del estudio
    metrics = {
        'random_forest': {
            'name': 'Random Forest Balanceado',
            'f1_score': 0.4164,
            'recall': 0.6266,
            'precision': 0.6270,
            'auc_roc': 0.739,
            'accuracy': 0.913,
            'speed_ms': 30,
        },
        'logistic': {
            'name': 'Regresión Logística Balanceada',
            'f1_score': 0.3982,
            'recall': 0.7143,
            'precision': 0.3182,
            'auc_roc': 0.733,
            'accuracy': 0.742,
            'speed_ms': 9.9,
        },
        'ensemble': {
            'name': 'Ensemble',
            'f1_score': 0.4191,
            'recall': 0.6039,
            'precision': 0.6833,
            'auc_roc': 0.730,
            'accuracy': 0.918,
            'speed_ms': 48,
        },
        'xgboost': {
            'name': 'XGBoost',
            'f1_score': 0.3203,
            'recall': 0.5455,
            'precision': 0.2308,
            'auc_roc': 0.729,
            'accuracy': 0.756,
            'speed_ms': 25,
        }
    }

    return render(request, 'ml_pipeline/metrics.html', {'metrics': metrics})
