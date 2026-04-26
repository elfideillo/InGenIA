"""Modelos de candidatos para el sistema de reclutamiento - American Software Company."""
from django.db import models
from django.utils import timezone


class Candidate(models.Model):
    """Modelo principal de candidato - basado en dataset AMLATAM 12K."""

    EDUCATION_CHOICES = [
        ('Técnico', 'Técnico'),
        ('Universitario', 'Universitario'),
        ('Postgrado', 'Postgrado'),
        ('Maestría', 'Maestría'),
        ('Doctorado', 'Doctorado'),
    ]

    SENIORITY_CHOICES = [
        ('Junior', 'Junior'),
        ('Semi_Senior', 'Semi Senior'),
        ('Senior', 'Senior'),
    ]

    SEGMENT_CHOICES = [
        ('consultoría_externa', 'Consultoría Externa'),
        ('contratación_interna', 'Contratación Interna'),
    ]

    DEPARTMENT_CHOICES = [
        ('Desarrollo', 'Desarrollo'),
        ('QA_Testing', 'QA/Testing'),
        ('Operaciones_TI', 'Operaciones TI'),
        ('Análisis_Datos', 'Análisis de Datos'),
        ('Gerencia_Proyectos', 'Gerencia de Proyectos'),
        ('Administración_RRHH', 'Administración RRHH'),
    ]

    SPECIALTY_CHOICES = [
        ('Backend', 'Backend'),
        ('Frontend', 'Frontend'),
        ('Fullstack', 'Fullstack'),
        ('DevOps', 'DevOps'),
        ('QA', 'QA'),
        ('Data Analyst', 'Data Analyst'),
        ('IT Operations', 'IT Operations'),
        ('Project Manager', 'Project Manager'),
        ('HR Specialist', 'HR Specialist'),
        ('Security', 'Security'),
    ]

    STATUS_CHOICES = [
        ('new', 'Nuevo'),
        ('screening', 'En Screening'),
        ('interview', 'En Entrevista'),
        ('offer', 'Oferta Enviada'),
        ('hired', 'Contratado'),
        ('rejected', 'Rechazado'),
    ]

    # ID único del candidato
    candidato_id = models.CharField('ID Candidato', max_length=20, unique=True, blank=True)

    # Información demográfica
    pais = models.CharField('País', max_length=50, default='Bolivia')
    universidad = models.CharField('Universidad', max_length=100, blank=True)

    # Segmento y departamento
    segmento_negocio = models.CharField('Segmento', max_length=50, choices=SEGMENT_CHOICES, default='contratación_interna')
    departamento = models.CharField('Departamento', max_length=50, choices=DEPARTMENT_CHOICES, default='Desarrollo')
    especialidad_tecnica = models.CharField('Especialidad', max_length=50, choices=SPECIALTY_CHOICES, default='Backend')

    # Experiencia
    nivel_experiencia = models.CharField('Nivel', max_length=20, choices=SENIORITY_CHOICES, default='Junior')
    años_experiencia = models.FloatField('Años Experiencia', default=0)

    # Educación
    nivel_educativo = models.CharField('Nivel Educativo', max_length=50, choices=EDUCATION_CHOICES, default='Universitario')
    titulo_obtenido = models.CharField('Título', max_length=200, blank=True)
    certificaciones = models.IntegerField('Certificaciones', default=0)

    # Historial laboral
    años_por_trabajo_prom = models.FloatField('Años por Trabajo (Prom)', default=1.0)
    cambios_trabajo_5años = models.IntegerField('Cambios de Trabajo (5 años)', default=0)

    # Habilidades
    habilidades_tecnicas = models.TextField('Habilidades Técnicas', blank=True)

    # Scores
    ajuste_tecnico = models.FloatField('Ajuste Técnico', default=50.0)
    soft_skills = models.FloatField('Soft Skills', default=50.0)
    puntuacion_entrevista = models.FloatField('Puntuación Entrevista', null=True, blank=True)

    # Idiomas
    idiomas = models.CharField('Idiomas', max_length=200, blank=True)

    # Estado y ML
    status = models.CharField('Estado', max_length=20, choices=STATUS_CHOICES, default='new')
    contratado = models.BooleanField('Contratado (Real)', default=False)

    # Predicciones ML
    ml_score = models.FloatField('Score ML', null=True, blank=True)
    ml_recommendation = models.CharField('Recomendación ML', max_length=20, blank=True)
    ml_processed = models.BooleanField('Procesado por ML', default=False)

    # Metadata
    fecha_aplicacion = models.DateField('Fecha de Aplicación', default=timezone.now)
    created_at = models.DateTimeField('Creado', auto_now_add=True)
    updated_at = models.DateTimeField('Actualizado', auto_now=True)
    notes = models.TextField('Notas', blank=True)

    # Códigos numéricos para ML
    nivel_educativo_code = models.IntegerField('Nivel Educativo (Code)', default=2)
    seniority_code = models.IntegerField('Seniority (Code)', default=1)

    class Meta:
        verbose_name = 'Candidato'
        verbose_name_plural = 'Candidatos'
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.candidato_id} - {self.especialidad_tecnica}"

    def save(self, *args, **kwargs):
        if not self.candidato_id:
            # Generar ID si no existe
            last = Candidate.objects.order_by('-id').first()
            num = (last.id + 1) if last else 1
            self.candidato_id = f"CAND_{num:05d}"
        super().save(*args, **kwargs)

    @property
    def habilidades_list(self):
        """Retorna habilidades como lista."""
        if self.habilidades_tecnicas:
            return [s.strip() for s in self.habilidades_tecnicas.split(',')]
        return []

    @property
    def idiomas_list(self):
        """Retorna idiomas como lista."""
        if self.idiomas:
            return [s.strip() for s in self.idiomas.split(',')]
        return []

    def get_recommendation_class(self):
        """Retorna clase CSS según recomendación."""
        classes = {
            'RECOMENDADO': 'success',
            'REVISAR': 'warning',
            'RECHAZADO': 'danger',
        }
        return classes.get(self.ml_recommendation, 'secondary')

    def get_seniority_badge_class(self):
        """Retorna clase CSS según seniority."""
        classes = {
            'Junior': 'info',
            'Semi_Senior': 'primary',
            'Senior': 'success',
        }
        return classes.get(self.nivel_experiencia, 'secondary')


class Prediction(models.Model):
    """Historial de predicciones ML para un candidato."""

    candidate = models.ForeignKey(Candidate, on_delete=models.CASCADE, related_name='predictions')

    # Scores del pipeline de 2 etapas
    stage1_score = models.FloatField('Score Etapa 1 (Logistic)')
    stage2_score = models.FloatField('Score Etapa 2 (Random Forest)')

    # Resultado
    recommendation = models.CharField('Recomendación', max_length=20)
    confidence = models.FloatField('Confianza', default=0)

    # Feature importances (JSON)
    top_positive_factors = models.JSONField('Factores Positivos', default=dict)
    top_negative_factors = models.JSONField('Factores Negativos', default=dict)

    # Metadata
    model_version = models.CharField('Versión Modelo', max_length=50, default='rf_balanced_best')
    processing_time_ms = models.FloatField('Tiempo (ms)', default=0)
    created_at = models.DateTimeField('Fecha', auto_now_add=True)

    class Meta:
        verbose_name = 'Predicción'
        verbose_name_plural = 'Predicciones'
        ordering = ['-created_at']

    def __str__(self):
        return f"Predicción {self.candidate.candidato_id}: {self.recommendation}"
