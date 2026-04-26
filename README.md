# InGenIA - Sistema de Reclutamiento Inteligente

Sistema de seleccion de personal basado en Machine Learning, desarrollado como parte de la tesis de Maestria "Analisis Comparativo de Modelos de Machine Learning para la Captacion y Promocion Automatizada de Talentos" - Universidad Tecnologica Boliviana.

## Caracteristicas

- **Dashboard interactivo** con metricas y graficos en tiempo real
- **Pipeline ML de 2 etapas**:
  - Etapa 1: Regresion Logistica Balanceada (filtrado rapido)
  - Etapa 2: Random Forest Balanceado (evaluacion detallada)
- **Filtros de seleccion** por departamento, especialidad, segmento, nivel de experiencia, pais y nivel educativo
- **Balanceamiento SMOTE** para manejo de clases desbalanceadas
- **Procesamiento en lotes** con barra de progreso en tiempo real
- **Gestion completa de candidatos** (CRUD)
- **Importacion masiva desde CSV**
- **Visualizacion de metricas del modelo**

## Metricas del Modelo

| Metrica | Valor |
|---------|-------|
| F1-Score | 41.64% |
| Recall | 62.66% |
| Precision | 62.70% |
| AUC-ROC | 0.739 |
| Accuracy | 91.3% |

## Requisitos Previos

- Python 3.10 o superior
- pip (gestor de paquetes de Python)

## Instalacion

```bash
# 1. Clonar el repositorio
git clone git@github.com:elfideillo/InGenIA.git
cd InGenIA

# 2. Crear entorno virtual
python3 -m venv venv

# 3. Activar entorno virtual
# En macOS/Linux:
source venv/bin/activate
# En Windows:
venv\Scripts\activate

# 4. Instalar dependencias
pip install -r requirements.txt
```

## Ejecucion

```bash
# Activar entorno virtual (si no esta activo)
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows

# Iniciar el servidor
python manage.py runserver
```

Abrir el navegador en **http://localhost:8000**

## Uso

1. **Dashboard** - Vista general con estadisticas y graficos
2. **Candidatos** - Ver, crear y editar candidatos
3. **Importar CSV** - Carga masiva de candidatos
4. **Procesar ML** - Ejecutar predicciones con filtros de seleccion:
   - Departamento
   - Especialidad
   - Segmento de negocio
   - Nivel de experiencia
   - Pais
   - Nivel educativo
5. **Metricas Modelo** - Comparativa de modelos ML

## Pipeline ML

```
Candidato --> Etapa 1 (Logistic Regression) --> Etapa 2 (Random Forest) --> Recomendacion
                   |                                  |
              Si score < 0.3                    RECOMENDADO (>=60%)
                   |                            REVISAR (40-60%)
              RECHAZADO                         RECHAZADO (<40%)
```

## Estructura del Proyecto

```
InGenIA/
├── apps/
│   ├── candidates/      # Gestion de candidatos
│   ├── ml_pipeline/     # Pipeline de ML
│   └── dashboard/       # Dashboard y metricas
├── templates/           # Templates HTML
├── static/              # CSS, JS, imagenes
├── ml_models/           # Modelos entrenados (.pkl, .joblib)
├── data/                # Datasets
├── db.sqlite3           # Base de datos con 12,000 candidatos
├── requirements.txt     # Dependencias Python
└── manage.py            # Django management
```

## Tecnologias

- **Backend**: Django 4.2
- **ML**: scikit-learn, imbalanced-learn (SMOTE)
- **Frontend**: Bootstrap 5, Chart.js
- **Base de datos**: SQLite

## Notas Importantes

1. El **balanceamiento SMOTE es critico** - sin el, los modelos no funcionan correctamente
2. **Accuracy no es confiable** como metrica principal - usar F1-Score, Recall y AUC-ROC
3. **Paradigma Hombre-IA** - el modelo recomienda, el humano decide
4. La base de datos incluida (`db.sqlite3`) ya contiene 12,000 candidatos de prueba
5. Los modelos entrenados estan en `ml_models/` y no requieren re-entrenamiento

## Autor

Tesis de Maestria - Universidad Tecnologica Boliviana
