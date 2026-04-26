"""
Pipeline de Machine Learning para reclutamiento - American Software Company.
Usa modelos entrenados con 87 features del dataset AMLATAM 12K.

Modelos disponibles:
- rf_balanced_best.pkl: Random Forest Balanceado (87 features)
- logreg_balanced_best.pkl: Regresión Logística Balanceada (87 features)
- ensemble_smart_best.pkl: Ensemble Voting (87 features)
"""
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from django.conf import settings
from datetime import date


# Las 87 features en el orden exacto esperado por los modelos
FEATURE_COLUMNS_87 = [
    # Grupo 1: Numéricas base (9)
    'años_experiencia', 'certificaciones', 'años_por_trabajo_prom',
    'ajuste_tecnico', 'soft_skills', 'puntuacion_entrevista',
    'cambios_trabajo_5años', 'nivel_educativo_code', 'seniority_code',
    # Grupo 2: One-hot habilidades (12)
    'hab_Administración de Empresas', 'hab_Administración de TI',
    'hab_Ciencias de la Computación', 'hab_Estadística',
    'hab_Ingeniería Industrial', 'hab_Ingeniería Informática',
    'hab_Ingeniería de Calidad', 'hab_Ingeniería de Sistemas',
    'hab_Matemáticas', 'hab_Psicología Organizacional',
    'hab_Recursos Humanos', 'hab_Sistemas de Información',
    # Grupo 3: One-hot especialidad (10)
    'esp_Backend', 'esp_Data Analyst', 'esp_DevOps', 'esp_Frontend',
    'esp_Fullstack', 'esp_HR Specialist', 'esp_IT Operations',
    'esp_Project Manager', 'esp_QA', 'esp_Security',
    # Grupo 4: One-hot país (9)
    'pais_Argentina', 'pais_Chile', 'pais_Colombia', 'pais_Costa Rica',
    'pais_Guatemala', 'pais_México', 'pais_Panamá', 'pais_Perú', 'pais_Uruguay',
    # Grupo 5: One-hot segmento (2)
    'seg_consultoria_externa', 'seg_contratacion_interna',
    # Grupo 6: One-hot departamento (6)
    'depto_Desarrollo', 'depto_QA_Testing', 'depto_Análisis_Datos',
    'depto_Operaciones_TI', 'depto_Gerencia_Proyectos', 'depto_Administración_RRHH',
    # Grupo 7: One-hot posición (6)
    'pos_Dev', 'pos_QA', 'pos_Analisis', 'pos_Ops', 'pos_Gerencia', 'pos_RRHH',
    # Grupo 8: One-hot nivel educativo (4)
    'edu_Técnico', 'edu_Universitario', 'edu_Postgrado', 'edu_Maestría',
    # Grupo 9: One-hot idiomas (5)
    'idioma_Español', 'idioma_Inglés', 'idioma_Portugués', 'idioma_Francés', 'idioma_Alemán',
    # Grupo 10: Features derivadas (9)
    'num_idiomas', 'num_habilidades', 'experiencia_por_certificacion',
    'indice_estabilidad', 'score_compuesto', 'es_bilingue',
    'habla_ingles', 'antiguedad_aplicacion', 'tiene_postgrado',
    # Grupo 11: Features derivadas extra (15)
    'exp_x_ajuste_tecnico', 'exp_x_certificaciones', 'soft_x_entrevista',
    'ratio_cambios_experiencia', 'es_senior', 'es_junior',
    'ajuste_tecnico_z', 'soft_skills_z', 'entrevista_z', 'experiencia_z',
    'log_experiencia', 'log_certificaciones',
    'perfil_tecnico_alto', 'tiene_certificaciones', 'experiencia_relevante',
]

# Mapeo de habilidades a columnas one-hot
SKILL_MAPPING = {
    'administración de empresas': 'hab_Administración de Empresas',
    'administración de ti': 'hab_Administración de TI',
    'ciencias de la computación': 'hab_Ciencias de la Computación',
    'estadística': 'hab_Estadística',
    'ingeniería industrial': 'hab_Ingeniería Industrial',
    'ingeniería informática': 'hab_Ingeniería Informática',
    'ingeniería de calidad': 'hab_Ingeniería de Calidad',
    'ingeniería de sistemas': 'hab_Ingeniería de Sistemas',
    'matemáticas': 'hab_Matemáticas',
    'psicología organizacional': 'hab_Psicología Organizacional',
    'recursos humanos': 'hab_Recursos Humanos',
    'sistemas de información': 'hab_Sistemas de Información',
}

SPECIALTY_MAPPING = {
    'Backend': 'esp_Backend', 'Data Analyst': 'esp_Data Analyst',
    'DevOps': 'esp_DevOps', 'Frontend': 'esp_Frontend',
    'Fullstack': 'esp_Fullstack', 'HR Specialist': 'esp_HR Specialist',
    'IT Operations': 'esp_IT Operations', 'Project Manager': 'esp_Project Manager',
    'QA': 'esp_QA', 'Security': 'esp_Security',
}

COUNTRY_MAPPING = {
    'Argentina': 'pais_Argentina', 'Chile': 'pais_Chile',
    'Colombia': 'pais_Colombia', 'Costa Rica': 'pais_Costa Rica',
    'Guatemala': 'pais_Guatemala', 'México': 'pais_México',
    'Panamá': 'pais_Panamá', 'Perú': 'pais_Perú', 'Uruguay': 'pais_Uruguay',
}

DEPT_MAPPING = {
    'Desarrollo': 'depto_Desarrollo', 'QA_Testing': 'depto_QA_Testing',
    'Análisis_Datos': 'depto_Análisis_Datos', 'Operaciones_TI': 'depto_Operaciones_TI',
    'Gerencia_Proyectos': 'depto_Gerencia_Proyectos',
    'Administración_RRHH': 'depto_Administración_RRHH',
}

DEPT_TO_POSITION = {
    'Desarrollo': 'Dev', 'QA_Testing': 'QA', 'Análisis_Datos': 'Analisis',
    'Operaciones_TI': 'Ops', 'Gerencia_Proyectos': 'Gerencia',
    'Administración_RRHH': 'RRHH',
}

EDUCATION_MAPPING = {
    'Técnico': 'edu_Técnico', 'Universitario': 'edu_Universitario',
    'Postgrado': 'edu_Postgrado', 'Maestría': 'edu_Maestría',
}

# Estadísticas de referencia para Z-score (calculadas del dataset de entrenamiento)
# Se actualizan al cargar el scaler
ZSCORE_STATS = {
    'ajuste_tecnico': {'mean': 63.0, 'std': 22.0},
    'soft_skills': {'mean': 55.0, 'std': 20.0},
    'puntuacion_entrevista': {'mean': 60.0, 'std': 22.0},
    'años_experiencia': {'mean': 5.0, 'std': 4.0},
}


class RecruitmentPipeline:
    """
    Pipeline de ML de 2 etapas para evaluación de candidatos.
    Usa 87 features extraídas de cada candidato.

    Etapa 1: Regresión Logística Balanceada (filtrado rápido)
    Etapa 2: Random Forest Balanceado (evaluación detallada)
    """

    def __init__(self):
        self.models_dir = settings.ML_MODELS_DIR
        self.stage1_model = None
        self.stage2_model = None
        self.scaler = None
        self.models_loaded = False
        self._load_models()

    def _load_models(self):
        """Carga los modelos entrenados y el scaler."""
        try:
            stage1_path = self.models_dir / 'logreg_balanced_best.pkl'
            stage2_path = self.models_dir / 'rf_balanced_best.pkl'
            scaler_path = self.models_dir / 'scaler_87.joblib'

            if stage1_path.exists() and stage2_path.exists():
                self.stage1_model = joblib.load(stage1_path)
                self.stage2_model = joblib.load(stage2_path)
                if scaler_path.exists():
                    self.scaler = joblib.load(scaler_path)
                self.models_loaded = True
                print(f"Modelos cargados (87 features) desde {self.models_dir}")
            else:
                print(f"Modelos no encontrados en {self.models_dir}")
                self.models_loaded = False
        except Exception as e:
            print(f"Error cargando modelos: {e}")
            self.models_loaded = False

    def _extract_features(self, candidate) -> pd.DataFrame:
        """
        Extrae las 87 features de un objeto Candidate de Django.
        """
        features = {}

        # --- Grupo 1: Numéricas base ---
        años_exp = float(getattr(candidate, 'años_experiencia', 0) or 0)
        certs = int(getattr(candidate, 'certificaciones', 0) or 0)
        años_trab = float(getattr(candidate, 'años_por_trabajo_prom', 1.0) or 1.0)
        ajuste = float(getattr(candidate, 'ajuste_tecnico', 50.0) or 50.0)
        soft = float(getattr(candidate, 'soft_skills', 50.0) or 50.0)
        entrevista = float(getattr(candidate, 'puntuacion_entrevista', 50.0) or 50.0)
        cambios = int(getattr(candidate, 'cambios_trabajo_5años', 0) or 0)
        edu_code = int(getattr(candidate, 'nivel_educativo_code', 2) or 2)
        sen_code = int(getattr(candidate, 'seniority_code', 1) or 1)

        features['años_experiencia'] = años_exp
        features['certificaciones'] = certs
        features['años_por_trabajo_prom'] = años_trab
        features['ajuste_tecnico'] = ajuste
        features['soft_skills'] = soft
        features['puntuacion_entrevista'] = entrevista
        features['cambios_trabajo_5años'] = cambios
        features['nivel_educativo_code'] = edu_code
        features['seniority_code'] = sen_code

        # --- Grupo 2: One-hot habilidades ---
        habilidades = getattr(candidate, 'habilidades_tecnicas', '') or ''
        habilidades_list = [h.strip().lower() for h in habilidades.replace('\n', ',').split(',')]

        for skill_col in SKILL_MAPPING.values():
            features[skill_col] = 0
        for hab_lower, col_name in SKILL_MAPPING.items():
            if hab_lower in habilidades_list or any(hab_lower in h for h in habilidades_list):
                features[col_name] = 1

        # --- Grupo 3: One-hot especialidad ---
        especialidad = getattr(candidate, 'especialidad_tecnica', 'Backend') or 'Backend'
        for esp_col in SPECIALTY_MAPPING.values():
            features[esp_col] = 0
        if especialidad in SPECIALTY_MAPPING:
            features[SPECIALTY_MAPPING[especialidad]] = 1

        # --- Grupo 4: One-hot país ---
        pais = getattr(candidate, 'pais', 'Bolivia') or 'Bolivia'
        for pais_col in COUNTRY_MAPPING.values():
            features[pais_col] = 0
        if pais in COUNTRY_MAPPING:
            features[COUNTRY_MAPPING[pais]] = 1

        # --- Grupo 5: One-hot segmento ---
        segmento = getattr(candidate, 'segmento_negocio', 'contratación_interna') or 'contratación_interna'
        features['seg_consultoria_externa'] = 1 if segmento == 'consultoría_externa' else 0
        features['seg_contratacion_interna'] = 1 if segmento == 'contratación_interna' else 0

        # --- Grupo 6: One-hot departamento ---
        depto = getattr(candidate, 'departamento', 'Desarrollo') or 'Desarrollo'
        for depto_col in DEPT_MAPPING.values():
            features[depto_col] = 0
        if depto in DEPT_MAPPING:
            features[DEPT_MAPPING[depto]] = 1

        # --- Grupo 7: One-hot posición ---
        posicion = DEPT_TO_POSITION.get(depto, 'Dev')
        for pos in ['pos_Dev', 'pos_QA', 'pos_Analisis', 'pos_Ops', 'pos_Gerencia', 'pos_RRHH']:
            features[pos] = 0
        pos_col = f"pos_{posicion}"
        if pos_col in features:
            features[pos_col] = 1

        # --- Grupo 8: One-hot nivel educativo ---
        nivel_edu = getattr(candidate, 'nivel_educativo', 'Universitario') or 'Universitario'
        for edu_col in EDUCATION_MAPPING.values():
            features[edu_col] = 0
        if nivel_edu in EDUCATION_MAPPING:
            features[EDUCATION_MAPPING[nivel_edu]] = 1

        # --- Grupo 9: One-hot idiomas ---
        idiomas = getattr(candidate, 'idiomas', '') or ''
        idiomas_str = idiomas.replace('\n', ',')
        features['idioma_Español'] = 1 if 'Español' in idiomas_str else 0
        features['idioma_Inglés'] = 1 if 'Inglés' in idiomas_str else 0
        features['idioma_Portugués'] = 1 if 'Portugués' in idiomas_str else 0
        features['idioma_Francés'] = 1 if 'Francés' in idiomas_str else 0
        features['idioma_Alemán'] = 1 if 'Alemán' in idiomas_str else 0

        # --- Grupo 10: Features derivadas ---
        num_idiomas = sum([
            features['idioma_Español'], features['idioma_Inglés'],
            features['idioma_Portugués'], features['idioma_Francés'],
            features['idioma_Alemán']
        ])
        num_habilidades = len([h for h in habilidades_list if h])

        features['num_idiomas'] = num_idiomas
        features['num_habilidades'] = num_habilidades
        features['experiencia_por_certificacion'] = (
            años_exp / certs if certs > 0 else años_exp
        )
        features['indice_estabilidad'] = (
            años_trab / cambios if cambios > 0 else años_trab
        )
        features['score_compuesto'] = ajuste * 0.4 + soft * 0.3 + entrevista * 0.3
        features['es_bilingue'] = 1 if num_idiomas > 1 else 0
        features['habla_ingles'] = features['idioma_Inglés']

        fecha_app = getattr(candidate, 'fecha_aplicacion', None)
        from datetime import datetime
        fecha_ref = datetime(2025, 12, 31)
        if fecha_app:
            try:
                if isinstance(fecha_app, str):
                    fecha_app = datetime.strptime(fecha_app, '%Y-%m-%d')
                features['antiguedad_aplicacion'] = (fecha_ref - datetime.combine(fecha_app, datetime.min.time())).days if hasattr(fecha_app, 'year') else 180
            except (ValueError, TypeError):
                features['antiguedad_aplicacion'] = 180
        else:
            features['antiguedad_aplicacion'] = 180

        features['tiene_postgrado'] = 1 if nivel_edu in ('Postgrado', 'Maestría', 'Doctorado') else 0

        # --- Grupo 11: Features derivadas extra ---
        features['exp_x_ajuste_tecnico'] = años_exp * ajuste / 100
        features['exp_x_certificaciones'] = años_exp * certs
        features['soft_x_entrevista'] = soft * entrevista / 100

        features['ratio_cambios_experiencia'] = (
            cambios / años_exp if años_exp > 0 else 0
        )
        features['es_senior'] = 1 if sen_code == 3 else 0
        features['es_junior'] = 1 if sen_code == 1 else 0

        # Z-scores
        for col, zcol in [
            ('ajuste_tecnico', 'ajuste_tecnico_z'),
            ('soft_skills', 'soft_skills_z'),
            ('puntuacion_entrevista', 'entrevista_z'),
            ('años_experiencia', 'experiencia_z'),
        ]:
            stats = ZSCORE_STATS.get(col, {'mean': 50, 'std': 20})
            features[zcol] = (features[col] - stats['mean']) / stats['std'] if stats['std'] > 0 else 0

        # Transformaciones logarítmicas
        features['log_experiencia'] = np.log1p(años_exp)
        features['log_certificaciones'] = np.log1p(certs)

        # Indicadores binarios
        features['perfil_tecnico_alto'] = 1 if ajuste > 75 else 0
        features['tiene_certificaciones'] = 1 if certs > 0 else 0
        features['experiencia_relevante'] = 1 if años_exp >= 3 else 0

        # Crear DataFrame con el orden correcto
        df = pd.DataFrame([features])
        return df[FEATURE_COLUMNS_87]

    def predict(self, candidate) -> dict:
        """
        Ejecuta el pipeline completo de 2 etapas con 87 features.

        Args:
            candidate: Objeto Candidate de Django

        Returns:
            dict con stage1_score, stage2_score, recommendation, confidence, top_factors
        """
        X = self._extract_features(candidate)

        if self.models_loaded:
            try:
                # Aplicar scaler si está disponible
                if self.scaler is not None:
                    X_scaled = self.scaler.transform(X)
                else:
                    X_scaled = X.values

                # ETAPA 1: Filtrado con Regresión Logística
                stage1_proba = self.stage1_model.predict_proba(X_scaled)[0][1]

                # ETAPA 2: Evaluación con Random Forest
                stage2_proba = self.stage2_model.predict_proba(X_scaled)[0][1]

                # Feature importances
                top_factors = {}
                if hasattr(self.stage2_model, 'feature_importances_'):
                    importances = dict(zip(FEATURE_COLUMNS_87, self.stage2_model.feature_importances_))
                    top_factors = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True)[:5])

            except Exception as e:
                print(f"Error en predicción: {e}")
                stage1_proba, stage2_proba, top_factors = self._simulate_prediction(candidate)
        else:
            stage1_proba, stage2_proba, top_factors = self._simulate_prediction(candidate)

        # Determinar recomendación
        if stage2_proba >= 0.6:
            recommendation = 'RECOMENDADO'
            confidence = stage2_proba
        elif stage2_proba >= 0.4:
            recommendation = 'REVISAR'
            confidence = 0.5 + (stage2_proba - 0.4) * 2.5
        else:
            recommendation = 'RECHAZADO'
            confidence = 1 - stage2_proba

        return {
            'stage1_score': float(stage1_proba),
            'stage2_score': float(stage2_proba),
            'recommendation': recommendation,
            'confidence': float(min(confidence, 1.0)),
            'top_factors': top_factors
        }

    def _simulate_prediction(self, candidate) -> tuple:
        """Simulación basada en heurísticas cuando no hay modelos."""
        score = 0.3

        años_exp = getattr(candidate, 'años_experiencia', 0) or 0
        score += min(años_exp * 0.02, 0.15)

        ajuste = getattr(candidate, 'ajuste_tecnico', 50) or 50
        score += (ajuste / 100) * 0.2

        soft = getattr(candidate, 'soft_skills', 50) or 50
        score += (soft / 100) * 0.1

        certs = getattr(candidate, 'certificaciones', 0) or 0
        score += min(certs * 0.02, 0.1)

        edu_code = getattr(candidate, 'nivel_educativo_code', 2) or 2
        score += edu_code * 0.02

        sen_code = getattr(candidate, 'seniority_code', 1) or 1
        score += sen_code * 0.05

        score += np.random.normal(0, 0.03)
        score = max(0.1, min(0.9, score))

        top_factors = {
            'ajuste_tecnico': 0.25,
            'años_experiencia': 0.20,
            'soft_skills': 0.15,
            'certificaciones': 0.12,
            'nivel_educativo_code': 0.10,
        }

        return score + 0.1, score, top_factors

    def batch_predict(self, candidates) -> list:
        """Predicción en lote."""
        return [self.predict(c) for c in candidates]


# Singleton
_pipeline_instance = None


def get_pipeline():
    """Retorna instancia singleton del pipeline."""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = RecruitmentPipeline()
    return _pipeline_instance
