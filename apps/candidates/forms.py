"""Forms para candidatos - Adaptado al dataset AMLATAM 12K."""
from django import forms
from .models import Candidate


class CandidateForm(forms.ModelForm):
    """Formulario para crear/editar candidatos."""

    class Meta:
        model = Candidate
        fields = [
            'pais', 'universidad',
            'segmento_negocio', 'departamento', 'especialidad_tecnica',
            'nivel_experiencia', 'años_experiencia',
            'nivel_educativo', 'titulo_obtenido', 'certificaciones',
            'años_por_trabajo_prom', 'cambios_trabajo_5años',
            'habilidades_tecnicas',
            'ajuste_tecnico', 'soft_skills', 'puntuacion_entrevista',
            'idiomas', 'status', 'notes'
        ]
        widgets = {
            'habilidades_tecnicas': forms.Textarea(attrs={
                'rows': 3,
                'placeholder': 'Ingeniería de Sistemas, Ciencias de la Computación, Estadística...'
            }),
            'notes': forms.Textarea(attrs={'rows': 3}),
            'años_experiencia': forms.NumberInput(attrs={'min': 0, 'max': 40, 'step': 0.5}),
            'ajuste_tecnico': forms.NumberInput(attrs={'min': 0, 'max': 100, 'step': 1}),
            'soft_skills': forms.NumberInput(attrs={'min': 0, 'max': 100, 'step': 1}),
            'puntuacion_entrevista': forms.NumberInput(attrs={'min': 0, 'max': 100, 'step': 1}),
        }


class CSVUploadForm(forms.Form):
    """Formulario para subir CSV del dataset AMLATAM."""
    file = forms.FileField(
        label='Archivo CSV',
        help_text='Dataset AMLATAM con columnas: candidato_id, país, universidad, departamento, especialidad_tecnica, etc.'
    )
