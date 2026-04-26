#!/usr/bin/env python
"""
Generador de datos sintéticos para el sistema de reclutamiento.
Basado en las características del estudio: 12,000 registros, 87 features.
Ratio de desbalance: 4.8:1 (17.1% contratados)
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

# Configuración
N_CANDIDATES = 2000  # Tamaño del dataset
HIRE_RATE = 0.171    # 17.1% tasa de contratación (desbalance real)

# Listas de referencia
SKILLS = [
    'Python', 'Java', 'JavaScript', 'TypeScript', 'C#', 'C++', 'Go', 'Rust',
    'SQL', 'NoSQL', 'PostgreSQL', 'MongoDB', 'Redis', 'MySQL',
    'AWS', 'Azure', 'GCP', 'Docker', 'Kubernetes', 'Terraform',
    'React', 'Angular', 'Vue.js', 'Node.js', 'Django', 'FastAPI', 'Spring',
    'Machine Learning', 'Deep Learning', 'NLP', 'Computer Vision',
    'Git', 'CI/CD', 'Agile', 'Scrum', 'DevOps', 'Linux'
]

EDUCATION_LEVELS = ['high_school', 'technical', 'bachelor', 'master', 'phd']
EDUCATION_WEIGHTS = [0.05, 0.15, 0.50, 0.25, 0.05]

POSITIONS = [
    'Software Developer', 'Frontend Developer', 'Backend Developer',
    'Full Stack Developer', 'Data Scientist', 'ML Engineer',
    'DevOps Engineer', 'QA Engineer', 'Tech Lead', 'Solutions Architect'
]

SOURCES = ['LinkedIn', 'Indeed', 'Referral', 'Website', 'University', 'Headhunter']

COUNTRIES = ['Colombia', 'Chile', 'Venezuela', 'Peru', 'Bolivia', 'Brasil', 'Argentina']
COUNTRY_WEIGHTS = [0.35, 0.35, 0.13, 0.10, 0.03, 0.02, 0.02]

FIRST_NAMES = [
    'Carlos', 'María', 'Juan', 'Ana', 'Luis', 'Laura', 'Pedro', 'Sofía',
    'Diego', 'Valentina', 'Andrés', 'Camila', 'Miguel', 'Isabella', 'José',
    'Daniela', 'Fernando', 'Paula', 'Ricardo', 'Gabriela', 'Roberto', 'Natalia'
]

LAST_NAMES = [
    'García', 'Rodríguez', 'Martínez', 'López', 'González', 'Hernández',
    'Pérez', 'Sánchez', 'Ramírez', 'Torres', 'Flores', 'Rivera', 'Gómez',
    'Díaz', 'Morales', 'Reyes', 'Cruz', 'Ortiz', 'Gutiérrez', 'Chávez'
]


def generate_candidate():
    """Genera un candidato sintético con características realistas."""

    # Datos básicos
    first_name = random.choice(FIRST_NAMES)
    last_name = random.choice(LAST_NAMES)
    name = f"{first_name} {last_name}"
    email = f"{first_name.lower()}.{last_name.lower()}{random.randint(1,999)}@email.com"

    # Educación
    education_level = np.random.choice(EDUCATION_LEVELS, p=EDUCATION_WEIGHTS)
    education_encoded = EDUCATION_LEVELS.index(education_level) + 1

    # Experiencia (correlacionada con educación)
    base_exp = {'high_school': 0, 'technical': 1, 'bachelor': 2, 'master': 4, 'phd': 6}
    years_experience = max(0, int(np.random.normal(base_exp[education_level] + 3, 3)))
    years_experience = min(years_experience, 25)  # Cap at 25 years

    # Skills (más skills = mejor candidato generalmente)
    num_skills = min(int(np.random.exponential(4)) + 2, 15)
    skills = random.sample(SKILLS, num_skills)

    # Skills específicos como features binarias
    skill_features = {f'skill_{s.lower().replace(" ", "_").replace(".", "")}':
                      1 if s in skills else 0 for s in SKILLS[:20]}

    # Certificaciones
    has_certifications = random.random() < 0.4
    certification_count = np.random.poisson(2) if has_certifications else 0

    # Historial laboral
    companies_count = max(1, min(int(np.random.exponential(2)) + 1, years_experience // 2 + 1))
    avg_tenure_months = max(6, int(np.random.normal(24, 12))) if companies_count > 0 else 0

    # Assessment scores (si aplica)
    technical_score = round(np.random.beta(5, 2) * 100, 1)  # Sesgado hacia arriba
    coding_score = round(np.random.beta(4, 2) * 100, 1)
    cultural_fit = round(np.random.beta(6, 2) * 100, 1)

    # Soft skills indicators
    leadership_score = round(np.random.beta(3, 3) * 10, 1)
    communication_score = round(np.random.beta(4, 2) * 10, 1)

    # Ubicación
    country = np.random.choice(COUNTRIES, p=COUNTRY_WEIGHTS)

    # Posición aplicada
    position = random.choice(POSITIONS)

    # Fuente
    source = random.choice(SOURCES)

    # Fecha de aplicación (últimos 2 años)
    days_ago = random.randint(0, 730)
    application_date = datetime.now() - timedelta(days=days_ago)

    # ======= CALCULAR PROBABILIDAD DE CONTRATACIÓN =======
    # Basado en factores correlacionados (simulando patrones reales)

    hire_score = 0

    # Educación (0-20 puntos)
    hire_score += education_encoded * 4

    # Experiencia (0-25 puntos, con disminución marginal)
    hire_score += min(years_experience * 2, 25)

    # Skills relevantes (0-20 puntos)
    relevant_skills = sum([
        1 for s in skills if s in ['Python', 'Java', 'JavaScript', 'AWS', 'Docker',
                                    'React', 'SQL', 'Git', 'Machine Learning']
    ])
    hire_score += relevant_skills * 2.5

    # Certificaciones (0-10 puntos)
    hire_score += min(certification_count * 3, 10)

    # Assessment scores (0-25 puntos)
    hire_score += (technical_score / 100) * 10
    hire_score += (coding_score / 100) * 10
    hire_score += (cultural_fit / 100) * 5

    # Estabilidad laboral (tenure alto = bueno)
    if avg_tenure_months > 24:
        hire_score += 5
    elif avg_tenure_months < 12:
        hire_score -= 3

    # Añadir ruido aleatorio
    hire_score += np.random.normal(0, 10)

    # Normalizar y determinar contratación con el ratio objetivo
    hire_probability = 1 / (1 + np.exp(-(hire_score - 55) / 10))

    # Ajustar para mantener ratio de 17.1%
    hired = 1 if random.random() < hire_probability * 0.35 else 0

    # Construir registro
    candidate = {
        'name': name,
        'email': email,
        'phone': f'+591 {random.randint(60000000, 79999999)}',
        'country': country,
        'position_applied': position,
        'source': source,
        'application_date': application_date.strftime('%Y-%m-%d'),

        # Features numéricas principales
        'years_experience': years_experience,
        'education_level': education_level,
        'education_encoded': education_encoded,
        'certification_count': certification_count,
        'companies_count': companies_count,
        'avg_tenure_months': avg_tenure_months,

        # Assessment scores
        'technical_score': technical_score,
        'coding_score': coding_score,
        'cultural_fit_score': cultural_fit,

        # Soft skills
        'leadership_score': leadership_score,
        'communication_score': communication_score,

        # Derived features
        'total_skills': num_skills,
        'has_certifications': 1 if has_certifications else 0,
        'experience_per_company': round(years_experience / companies_count, 2) if companies_count > 0 else 0,

        # Target variable
        'hired': hired,

        # Para display
        'skills_list': ','.join(skills),
    }

    # Añadir skill features binarias
    candidate.update(skill_features)

    return candidate


def generate_dataset(n_candidates=N_CANDIDATES):
    """Genera el dataset completo."""
    print(f"Generando {n_candidates} candidatos sintéticos...")

    candidates = [generate_candidate() for _ in range(n_candidates)]
    df = pd.DataFrame(candidates)

    # Ajustar hired para mantener exactamente el ratio deseado
    n_hired_target = int(n_candidates * HIRE_RATE)
    current_hired = df['hired'].sum()

    if current_hired > n_hired_target:
        # Reducir contratados
        hired_indices = df[df['hired'] == 1].index.tolist()
        to_change = random.sample(hired_indices, current_hired - n_hired_target)
        df.loc[to_change, 'hired'] = 0
    elif current_hired < n_hired_target:
        # Aumentar contratados (de los mejores no contratados)
        not_hired = df[df['hired'] == 0].sort_values('technical_score', ascending=False)
        to_change = not_hired.head(n_hired_target - current_hired).index.tolist()
        df.loc[to_change, 'hired'] = 1

    # Estadísticas
    print(f"\nDataset generado:")
    print(f"  Total candidatos: {len(df)}")
    print(f"  Contratados: {df['hired'].sum()} ({df['hired'].mean()*100:.1f}%)")
    print(f"  No contratados: {(df['hired'] == 0).sum()} ({(1-df['hired'].mean())*100:.1f}%)")
    print(f"  Ratio de desbalance: {(df['hired'] == 0).sum() / df['hired'].sum():.1f}:1")

    return df


if __name__ == '__main__':
    df = generate_dataset()

    # Guardar dataset
    output_path = 'candidates_dataset.csv'
    df.to_csv(output_path, index=False)
    print(f"\nDataset guardado en: {output_path}")

    # Mostrar muestra
    print("\nMuestra de datos:")
    print(df[['name', 'position_applied', 'years_experience', 'education_level',
              'technical_score', 'hired']].head(10))
