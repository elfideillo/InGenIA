"""Views para gestión de candidatos - Adaptado a dataset AMLATAM 12K."""
from django.shortcuts import render, redirect, get_object_or_404
from django.views.generic import ListView, DetailView, CreateView, UpdateView
from django.contrib import messages
from django.urls import reverse_lazy
from django.http import JsonResponse
from django.db.models import Q
import pandas as pd
import time

from .models import Candidate, Prediction
from .forms import CandidateForm, CSVUploadForm
from apps.ml_pipeline.services import get_pipeline


class CandidateListView(ListView):
    """Lista de todos los candidatos."""
    model = Candidate
    template_name = 'candidates/candidate_list.html'
    context_object_name = 'candidates'
    paginate_by = 20

    def get_queryset(self):
        queryset = super().get_queryset()

        # Filtros
        status = self.request.GET.get('status')
        recommendation = self.request.GET.get('recommendation')
        search = self.request.GET.get('search')
        departamento = self.request.GET.get('departamento')
        especialidad = self.request.GET.get('especialidad')

        if status:
            queryset = queryset.filter(status=status)
        if recommendation:
            queryset = queryset.filter(ml_recommendation=recommendation)
        if search:
            queryset = queryset.filter(
                Q(candidato_id__icontains=search) |
                Q(universidad__icontains=search) |
                Q(habilidades_tecnicas__icontains=search)
            )
        if departamento:
            queryset = queryset.filter(departamento=departamento)
        if especialidad:
            queryset = queryset.filter(especialidad_tecnica=especialidad)

        return queryset

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context['total_count'] = Candidate.objects.count()
        context['recommended_count'] = Candidate.objects.filter(ml_recommendation='RECOMENDADO').count()
        context['review_count'] = Candidate.objects.filter(ml_recommendation='REVISAR').count()
        context['rejected_count'] = Candidate.objects.filter(ml_recommendation='RECHAZADO').count()
        context['departamentos'] = Candidate.DEPARTMENT_CHOICES
        context['especialidades'] = Candidate.SPECIALTY_CHOICES
        return context


class CandidateDetailView(DetailView):
    """Detalle de un candidato."""
    model = Candidate
    template_name = 'candidates/candidate_detail.html'
    context_object_name = 'candidate'

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context['predictions'] = self.object.predictions.all()[:5]
        return context


class CandidateCreateView(CreateView):
    """Crear nuevo candidato."""
    model = Candidate
    form_class = CandidateForm
    template_name = 'candidates/candidate_form.html'
    success_url = reverse_lazy('candidates:list')

    def form_valid(self, form):
        messages.success(self.request, 'Candidato creado exitosamente.')
        return super().form_valid(form)


class CandidateUpdateView(UpdateView):
    """Actualizar candidato."""
    model = Candidate
    form_class = CandidateForm
    template_name = 'candidates/candidate_form.html'

    def get_success_url(self):
        return reverse_lazy('candidates:detail', kwargs={'pk': self.object.pk})

    def form_valid(self, form):
        messages.success(self.request, 'Candidato actualizado.')
        return super().form_valid(form)


def predict_candidate(request, pk):
    """Ejecuta predicción ML para un candidato."""
    candidate = get_object_or_404(Candidate, pk=pk)

    try:
        start_time = time.time()

        # Obtener pipeline singleton
        pipeline = get_pipeline()

        # Ejecutar predicción directamente con el objeto candidato
        result = pipeline.predict(candidate)

        processing_time = (time.time() - start_time) * 1000

        # Guardar predicción
        prediction = Prediction.objects.create(
            candidate=candidate,
            stage1_score=result['stage1_score'],
            stage2_score=result['stage2_score'],
            recommendation=result['recommendation'],
            confidence=result['confidence'],
            top_positive_factors=result.get('top_factors', {}),
            processing_time_ms=processing_time
        )

        # Actualizar candidato con score en porcentaje
        candidate.ml_score = result['stage2_score'] * 100
        candidate.ml_recommendation = result['recommendation']
        candidate.ml_processed = True
        candidate.save()

        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return JsonResponse({
                'success': True,
                'recommendation': result['recommendation'],
                'score': round(result['stage2_score'] * 100, 1),
                'confidence': round(result['confidence'] * 100, 1),
            })

        messages.success(request, f"Predicción completada: {result['recommendation']}")

    except Exception as e:
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return JsonResponse({'success': False, 'error': str(e)})
        messages.error(request, f"Error en predicción: {str(e)}")

    return redirect('candidates:detail', pk=pk)


def upload_csv(request):
    """Carga masiva de candidatos desde dataset AMLATAM."""
    if request.method == 'POST':
        form = CSVUploadForm(request.POST, request.FILES)
        if form.is_valid():
            csv_file = request.FILES['file']
            try:
                df = pd.read_csv(csv_file)
                created = 0
                errors = []

                for _, row in df.iterrows():
                    try:
                        # Mapeo de nivel educativo a código
                        nivel_edu_map = {
                            'Técnico': 1, 'Universitario': 2, 'Postgrado': 3,
                            'Maestría': 4, 'Doctorado': 5
                        }
                        seniority_map = {
                            'Junior': 1, 'Semi_Senior': 2, 'Senior': 3
                        }

                        nivel_edu = row.get('nivel_educativo', 'Universitario')
                        nivel_exp = row.get('nivel_experiencia', 'Junior')

                        Candidate.objects.create(
                            candidato_id=row.get('candidato_id', ''),
                            pais=row.get('país', row.get('pais', 'Bolivia')),
                            universidad=row.get('universidad', ''),
                            segmento_negocio=row.get('segmento_negocio', 'contratación_interna'),
                            departamento=row.get('departamento', 'Desarrollo'),
                            especialidad_tecnica=row.get('especialidad_tecnica', 'Backend'),
                            nivel_experiencia=nivel_exp,
                            años_experiencia=float(row.get('años_experiencia', 0)),
                            nivel_educativo=nivel_edu,
                            titulo_obtenido=row.get('título_obtenido', row.get('titulo_obtenido', '')),
                            certificaciones=int(row.get('certificaciones', 0)),
                            años_por_trabajo_prom=float(row.get('años_por_trabajo_prom', 1.0)),
                            cambios_trabajo_5años=int(row.get('cambios_trabajo_5años', 0)),
                            habilidades_tecnicas=row.get('habilidades_tecnicas', ''),
                            ajuste_tecnico=float(row.get('ajuste_tecnico', 50)),
                            soft_skills=float(row.get('soft_skills', 50)),
                            puntuacion_entrevista=float(row.get('puntuación_última_entrevista', row.get('puntuacion_entrevista', 50))),
                            idiomas=row.get('idiomas', ''),
                            contratado=bool(row.get('contratado', False)),
                            nivel_educativo_code=nivel_edu_map.get(nivel_edu, 2),
                            seniority_code=seniority_map.get(nivel_exp, 1),
                        )
                        created += 1
                    except Exception as e:
                        errors.append(f"Fila {_}: {str(e)}")

                messages.success(request, f'{created} candidatos importados exitosamente.')
                if errors:
                    messages.warning(request, f'{len(errors)} errores durante la importación.')

            except Exception as e:
                messages.error(request, f'Error al procesar CSV: {str(e)}')

            return redirect('candidates:list')
    else:
        form = CSVUploadForm()

    return render(request, 'candidates/upload_csv.html', {'form': form})
