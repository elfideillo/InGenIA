"""Views del dashboard principal - Adaptado a dataset AMLATAM 12K."""
from django.shortcuts import render
from django.http import JsonResponse
from django.db.models import Count, Avg, Q
from django.db.models.functions import TruncMonth
from datetime import datetime, timedelta

from apps.candidates.models import Candidate, Prediction


def dashboard_index(request):
    """Vista principal del dashboard."""

    # Estadísticas generales
    total_candidates = Candidate.objects.count()
    processed = Candidate.objects.filter(ml_processed=True).count()
    pending = total_candidates - processed

    # Distribución por recomendación
    recommended = Candidate.objects.filter(ml_recommendation='RECOMENDADO').count()
    review = Candidate.objects.filter(ml_recommendation='REVISAR').count()
    rejected = Candidate.objects.filter(ml_recommendation='RECHAZADO').count()

    # Candidatos recientes
    recent_candidates = Candidate.objects.order_by('-created_at')[:10]

    # Top candidatos recomendados
    top_candidates = Candidate.objects.filter(
        ml_recommendation='RECOMENDADO'
    ).order_by('-ml_score')[:5]

    # Promedio de scores
    avg_scores = Candidate.objects.filter(ml_processed=True).aggregate(
        avg_ml_score=Avg('ml_score'),
        avg_technical=Avg('ajuste_tecnico'),
        avg_soft=Avg('soft_skills'),
    )

    # Por departamento
    by_department = Candidate.objects.values('departamento').annotate(
        count=Count('id'),
        recommended=Count('id', filter=Q(ml_recommendation='RECOMENDADO'))
    ).order_by('-count')[:6]

    # Por país
    by_country = Candidate.objects.values('pais').annotate(
        count=Count('id')
    ).order_by('-count')[:7]

    # Por nivel educativo
    by_education = Candidate.objects.values('nivel_educativo').annotate(
        count=Count('id')
    ).order_by('-count')

    # Por especialidad
    by_specialty = Candidate.objects.values('especialidad_tecnica').annotate(
        count=Count('id')
    ).order_by('-count')[:10]

    # Métricas del modelo (basadas en la tesis)
    model_metrics = {
        'f1_score': 41.64,
        'recall': 62.66,
        'precision': 62.70,
        'auc_roc': 73.9,
        'accuracy': 91.3,
    }

    context = {
        'total_candidates': total_candidates,
        'processed': processed,
        'pending': pending,
        'recommended': recommended,
        'review': review,
        'rejected': rejected,
        'recent_candidates': recent_candidates,
        'top_candidates': top_candidates,
        'avg_scores': avg_scores,
        'by_department': list(by_department),
        'by_country': list(by_country),
        'by_education': list(by_education),
        'by_specialty': list(by_specialty),
        'model_metrics': model_metrics,
    }

    return render(request, 'dashboard/index.html', context)


def api_stats(request):
    """API endpoint para estadísticas en tiempo real."""
    total = Candidate.objects.count()
    processed = Candidate.objects.filter(ml_processed=True).count()

    stats = {
        'total_candidates': total,
        'processed': processed,
        'pending': total - processed,
        'recommendations': {
            'recommended': Candidate.objects.filter(ml_recommendation='RECOMENDADO').count(),
            'review': Candidate.objects.filter(ml_recommendation='REVISAR').count(),
            'rejected': Candidate.objects.filter(ml_recommendation='RECHAZADO').count(),
        },
        'avg_score': Candidate.objects.filter(ml_processed=True).aggregate(
            avg=Avg('ml_score')
        )['avg'] or 0,
    }

    return JsonResponse(stats)


def api_chart_data(request):
    """API endpoint para datos de gráficos."""
    chart_type = request.GET.get('type', 'recommendations')

    if chart_type == 'recommendations':
        data = {
            'labels': ['Recomendados', 'Para Revisar', 'Rechazados'],
            'values': [
                Candidate.objects.filter(ml_recommendation='RECOMENDADO').count(),
                Candidate.objects.filter(ml_recommendation='REVISAR').count(),
                Candidate.objects.filter(ml_recommendation='RECHAZADO').count(),
            ],
            'colors': ['#28a745', '#ffc107', '#dc3545']
        }

    elif chart_type == 'education':
        by_edu = Candidate.objects.values('nivel_educativo').annotate(count=Count('id'))
        data = {
            'labels': [e['nivel_educativo'] for e in by_edu],
            'values': [e['count'] for e in by_edu],
        }

    elif chart_type == 'experience':
        # Distribución por años de experiencia
        ranges = [
            ('0-2 años', Q(años_experiencia__lte=2)),
            ('3-5 años', Q(años_experiencia__gte=3, años_experiencia__lte=5)),
            ('6-10 años', Q(años_experiencia__gte=6, años_experiencia__lte=10)),
            ('10+ años', Q(años_experiencia__gt=10)),
        ]
        data = {
            'labels': [r[0] for r in ranges],
            'values': [Candidate.objects.filter(r[1]).count() for r in ranges],
        }

    elif chart_type == 'scores':
        # Distribución de ML scores (en porcentaje 0-100)
        ranges = [
            ('0-20%', Q(ml_score__lt=20)),
            ('20-40%', Q(ml_score__gte=20, ml_score__lt=40)),
            ('40-60%', Q(ml_score__gte=40, ml_score__lt=60)),
            ('60-80%', Q(ml_score__gte=60, ml_score__lt=80)),
            ('80-100%', Q(ml_score__gte=80)),
        ]
        data = {
            'labels': [r[0] for r in ranges],
            'values': [Candidate.objects.filter(ml_processed=True).filter(r[1]).count() for r in ranges],
        }

    elif chart_type == 'monthly':
        # Candidatos por mes (últimos 6 meses)
        six_months_ago = datetime.now() - timedelta(days=180)
        monthly = Candidate.objects.filter(
            created_at__gte=six_months_ago
        ).annotate(
            month=TruncMonth('created_at')
        ).values('month').annotate(count=Count('id')).order_by('month')

        data = {
            'labels': [m['month'].strftime('%b %Y') for m in monthly],
            'values': [m['count'] for m in monthly],
        }

    elif chart_type == 'country':
        by_country = Candidate.objects.values('pais').annotate(
            count=Count('id')
        ).order_by('-count')[:7]
        data = {
            'labels': [c['pais'] for c in by_country],
            'values': [c['count'] for c in by_country],
        }

    elif chart_type == 'specialty':
        by_spec = Candidate.objects.values('especialidad_tecnica').annotate(
            count=Count('id')
        ).order_by('-count')[:10]
        data = {
            'labels': [s['especialidad_tecnica'] for s in by_spec],
            'values': [s['count'] for s in by_spec],
        }

    elif chart_type == 'department':
        by_dept = Candidate.objects.values('departamento').annotate(
            count=Count('id')
        ).order_by('-count')
        data = {
            'labels': [d['departamento'] for d in by_dept],
            'values': [d['count'] for d in by_dept],
        }

    else:
        data = {'labels': [], 'values': []}

    return JsonResponse(data)
