"""
Módulo de entrenamiento de modelos ML con 87 features.
Implementa SMOTE para balanceamiento de clases.
Basado en la metodología de la tesis (Cap. 4, pág 79-82).
"""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import classification_report, f1_score, roc_auc_score

from django.conf import settings

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False


# Las 87 features en el orden exacto del dataset expandido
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


def manual_oversample(X, y, target_ratio=1.0):
    """Oversampling manual cuando SMOTE no está disponible."""
    X_array = X.values if hasattr(X, 'values') else X
    y_array = y.values if hasattr(y, 'values') else y

    minority_mask = y_array == 1
    X_minority = X_array[minority_mask]
    y_minority = y_array[minority_mask]
    X_majority = X_array[~minority_mask]
    y_majority = y_array[~minority_mask]

    n_minority = len(X_minority)
    n_majority = len(X_majority)
    n_samples_needed = int(n_majority * target_ratio) - n_minority

    if n_samples_needed > 0:
        indices = np.random.choice(n_minority, n_samples_needed, replace=True)
        X_synthetic = X_minority[indices] + np.random.normal(0, 0.01, (n_samples_needed, X_minority.shape[1]))
        y_synthetic = np.ones(n_samples_needed)

        X_resampled = np.vstack([X_array, X_synthetic])
        y_resampled = np.concatenate([y_array, y_synthetic])
    else:
        X_resampled = X_array
        y_resampled = y_array

    return X_resampled, y_resampled


def train_ml_models(data_path: str = None) -> dict:
    """
    Entrena los modelos ML con 87 features y balanceamiento SMOTE.

    Args:
        data_path: Ruta al CSV expandido de 87 features.

    Returns:
        dict con métricas de los modelos entrenados
    """
    if data_path is None:
        data_path = settings.DATA_DIR / 'dataset_amlatam_87_features.csv'

    df = pd.read_csv(data_path)
    print(f"Dataset cargado: {len(df)} registros")

    # Seleccionar las 87 features
    available = [c for c in FEATURE_COLUMNS_87 if c in df.columns]
    missing = [c for c in FEATURE_COLUMNS_87 if c not in df.columns]
    if missing:
        print(f"ADVERTENCIA: Faltan {len(missing)} features: {missing}")

    X = df[available].fillna(0)
    y = df['contratado']

    print(f"Features: {len(available)}")
    print(f"Distribución original: {y.value_counts().to_dict()}")

    # Split estratificado 70/30
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    # Escalar features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Balanceamiento
    if SMOTE_AVAILABLE:
        print("Aplicando SMOTE...")
        smote = SMOTE(random_state=42)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
    else:
        print("SMOTE no disponible, usando oversampling manual...")
        X_train_balanced, y_train_balanced = manual_oversample(X_train_scaled, y_train)

    print(f"Después de balanceo: {pd.Series(y_train_balanced).value_counts().to_dict()}")

    # ===== MODELO 1: Regresión Logística (Etapa 1 - Filtrado) =====
    print("\nEntrenando Regresión Logística (87 features)...")
    lr_model = LogisticRegression(
        C=0.8,
        class_weight='balanced',
        solver='lbfgs',
        max_iter=1000,
        random_state=42
    )
    lr_model.fit(X_train_balanced, y_train_balanced)

    lr_pred = lr_model.predict(X_test_scaled)
    lr_proba = lr_model.predict_proba(X_test_scaled)[:, 1]
    lr_f1 = f1_score(y_test, lr_pred)
    lr_auc = roc_auc_score(y_test, lr_proba)

    print(f"Regresión Logística - F1: {lr_f1:.4f}, AUC: {lr_auc:.4f}")
    print(classification_report(y_test, lr_pred))

    # ===== MODELO 2: Random Forest (Etapa 2 - Evaluación) =====
    print("\nEntrenando Random Forest (87 features)...")
    rf_model = RandomForestClassifier(
        n_estimators=150,
        criterion='entropy',
        max_depth=None,
        min_samples_split=5,
        class_weight='balanced',
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train_balanced, y_train_balanced)

    rf_pred = rf_model.predict(X_test_scaled)
    rf_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
    rf_f1 = f1_score(y_test, rf_pred)
    rf_auc = roc_auc_score(y_test, rf_proba)

    print(f"Random Forest - F1: {rf_f1:.4f}, AUC: {rf_auc:.4f}")
    print(classification_report(y_test, rf_pred))

    # ===== MODELO 3: Ensemble (Voting) =====
    print("\nEntrenando Ensemble (87 features)...")
    ensemble_model = VotingClassifier(
        estimators=[('lr', lr_model), ('rf', rf_model)],
        voting='soft'
    )
    ensemble_model.fit(X_train_balanced, y_train_balanced)

    ens_pred = ensemble_model.predict(X_test_scaled)
    ens_proba = ensemble_model.predict_proba(X_test_scaled)[:, 1]
    ens_f1 = f1_score(y_test, ens_pred)
    ens_auc = roc_auc_score(y_test, ens_proba)

    print(f"Ensemble - F1: {ens_f1:.4f}, AUC: {ens_auc:.4f}")
    print(classification_report(y_test, ens_pred))

    # Feature importances del Random Forest
    importances = dict(zip(available, rf_model.feature_importances_))
    top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10]
    print("\nTop 10 Features más importantes:")
    for name, imp in top_features:
        print(f"  {name}: {imp:.4f}")

    # Guardar modelos
    models_dir = settings.ML_MODELS_DIR
    models_dir.mkdir(exist_ok=True)

    joblib.dump(scaler, models_dir / 'scaler_87.joblib')
    joblib.dump(lr_model, models_dir / 'logreg_balanced_best.pkl')
    joblib.dump(rf_model, models_dir / 'rf_balanced_best.pkl')
    joblib.dump(ensemble_model, models_dir / 'ensemble_smart_best.pkl')

    # Guardar nombres de features
    with open(models_dir / 'feature_names_87.txt', 'w') as f:
        f.write('\n'.join(available))

    print(f"\nModelos guardados en: {models_dir}")

    return {
        'lr_f1': lr_f1,
        'lr_auc': lr_auc,
        'rf_f1': rf_f1,
        'rf_auc': rf_auc,
        'ens_f1': ens_f1,
        'ens_auc': ens_auc,
        'features_count': len(available),
        'samples_train': len(X_train_balanced),
        'samples_test': len(X_test),
    }
