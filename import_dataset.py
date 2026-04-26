#!/usr/bin/env python
"""
Script para importar el dataset AMLATAM 12K al sistema de reclutamiento.
Ejecutar desde el directorio recruitment_system:
    python import_dataset.py
"""
import os
import sys
import django

# Configurar Django
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'recruitment_system.settings')
django.setup()

import pandas as pd
from apps.candidates.models import Candidate

# Ruta al dataset real
DATASET_PATH = "../3. Datos/dataset_amlatam_12k_operacionalizado.csv"


def import_candidates():
    """Importa candidatos desde el dataset AMLATAM."""

    print(f"Leyendo dataset desde: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset cargado: {len(df)} registros, {len(df.columns)} columnas")

    # Limpiar datos existentes
    existing = Candidate.objects.count()
    if existing > 0:
        print(f"Eliminando {existing} candidatos existentes...")
        Candidate.objects.all().delete()

    # Mapeos
    nivel_edu_map = {
        'Técnico': 1, 'Universitario': 2, 'Postgrado': 3,
        'Maestría': 4, 'Doctorado': 5
    }
    seniority_map = {
        'Junior': 1, 'Semi_Senior': 2, 'Senior': 3
    }

    # Preparar lista de candidatos para bulk_create
    candidates = []
    errors = []

    print("Procesando registros...")
    for idx, row in df.iterrows():
        try:
            nivel_edu = str(row.get('nivel_educativo', 'Universitario'))
            nivel_exp = str(row.get('nivel_experiencia', 'Junior'))

            # Obtener el valor de contratado
            contratado_val = row.get('contratado', 0)
            if pd.isna(contratado_val):
                contratado_val = False
            else:
                contratado_val = bool(int(contratado_val))

            candidate = Candidate(
                candidato_id=str(row.get('candidato_id', f'IMPORT_{idx:05d}')),
                pais=str(row.get('país', row.get('pais', 'Bolivia'))),
                universidad=str(row.get('universidad', '')),
                segmento_negocio=str(row.get('segmento_negocio', 'contratación_interna')),
                departamento=str(row.get('departamento', 'Desarrollo')),
                especialidad_tecnica=str(row.get('especialidad_tecnica', 'Backend')),
                nivel_experiencia=nivel_exp,
                años_experiencia=float(row.get('años_experiencia', 0) or 0),
                nivel_educativo=nivel_edu,
                titulo_obtenido=str(row.get('título_obtenido', row.get('titulo_obtenido', ''))),
                certificaciones=int(row.get('certificaciones', 0) or 0),
                años_por_trabajo_prom=float(row.get('años_por_trabajo_prom', 1.0) or 1.0),
                cambios_trabajo_5años=int(row.get('cambios_trabajo_5años', 0) or 0),
                habilidades_tecnicas=str(row.get('habilidades_tecnicas', '')),
                ajuste_tecnico=float(row.get('ajuste_tecnico', 50) or 50),
                soft_skills=float(row.get('soft_skills', 50) or 50),
                puntuacion_entrevista=float(row.get('puntuación_última_entrevista', 50) or 50),
                idiomas=str(row.get('idiomas', '')),
                contratado=contratado_val,
                nivel_educativo_code=int(row.get('nivel_educativo_code', nivel_edu_map.get(nivel_edu, 2)) or 2),
                seniority_code=int(row.get('seniority_code', seniority_map.get(nivel_exp, 1)) or 1),
                status='new',
            )
            candidates.append(candidate)

            # Bulk insert cada 1000 registros
            if len(candidates) >= 1000:
                Candidate.objects.bulk_create(candidates)
                print(f"  Importados {idx + 1} registros...")
                candidates = []

        except Exception as e:
            errors.append(f"Fila {idx}: {str(e)}")

    # Insertar los restantes
    if candidates:
        Candidate.objects.bulk_create(candidates)

    total = Candidate.objects.count()
    print(f"\n{'='*50}")
    print(f"IMPORTACION COMPLETADA")
    print(f"Total candidatos importados: {total}")

    if errors:
        print(f"\nErrores encontrados: {len(errors)}")
        for err in errors[:5]:
            print(f"  - {err}")
        if len(errors) > 5:
            print(f"  ... y {len(errors) - 5} errores más")

    # Mostrar estadísticas
    print(f"\nESTADISTICAS:")
    print(f"  - Por país:")
    for pais in Candidate.objects.values('pais').distinct()[:5]:
        count = Candidate.objects.filter(pais=pais['pais']).count()
        print(f"    {pais['pais']}: {count}")

    print(f"  - Por departamento:")
    for dept in Candidate.objects.values('departamento').distinct():
        count = Candidate.objects.filter(departamento=dept['departamento']).count()
        print(f"    {dept['departamento']}: {count}")

    print(f"  - Contratados (real): {Candidate.objects.filter(contratado=True).count()}")
    print(f"  - No contratados: {Candidate.objects.filter(contratado=False).count()}")

    return total


if __name__ == '__main__':
    import_candidates()
