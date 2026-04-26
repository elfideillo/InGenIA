#!/bin/bash
# Script de configuración inicial del sistema de reclutamiento ML

echo "🚀 Configurando Sistema de Reclutamiento con ML..."

# Crear entorno virtual
echo "📦 Creando entorno virtual..."
python3 -m venv venv
source venv/bin/activate

# Instalar dependencias
echo "📥 Instalando dependencias..."
pip install --upgrade pip
pip install -r requirements.txt

# Crear directorios necesarios
echo "📁 Creando directorios..."
mkdir -p ml_models
mkdir -p media/cvs
mkdir -p staticfiles

# Generar datos sintéticos
echo "🎲 Generando datos sintéticos de demostración..."
cd data
python generate_synthetic_data.py
cd ..

# Migraciones de Django
echo "🗄️ Configurando base de datos..."
python manage.py makemigrations candidates ml_pipeline dashboard
python manage.py migrate

# Importar datos de prueba
echo "📊 Importando candidatos de prueba..."
python manage.py shell << EOF
import pandas as pd
from apps.candidates.models import Candidate

df = pd.read_csv('data/candidates_dataset.csv')
created = 0

for _, row in df.head(500).iterrows():
    try:
        Candidate.objects.create(
            name=row.get('name', 'Sin nombre'),
            email=row.get('email'),
            position_applied=row.get('position_applied', 'General'),
            years_experience=int(row.get('years_experience', 0)),
            education_level=row.get('education_level', 'bachelor'),
            skills=row.get('skills_list', ''),
            certification_count=int(row.get('certification_count', 0)),
            companies_count=int(row.get('companies_count', 1)),
            avg_tenure_months=int(row.get('avg_tenure_months', 24)),
            technical_score=float(row.get('technical_score', 50)),
            coding_score=float(row.get('coding_score', 50)),
            cultural_fit_score=float(row.get('cultural_fit_score', 50)),
            leadership_score=float(row.get('leadership_score', 5)),
            communication_score=float(row.get('communication_score', 5)),
            country=row.get('country', 'Bolivia'),
        )
        created += 1
    except:
        pass

print(f'Importados {created} candidatos')
EOF

# Crear superusuario
echo "👤 Creando usuario administrador..."
python manage.py createsuperuser --username admin --email admin@example.com --noinput 2>/dev/null || true
python manage.py shell << EOF
from django.contrib.auth.models import User
try:
    user = User.objects.get(username='admin')
    user.set_password('admin123')
    user.save()
    print('Usuario admin creado. Password: admin123')
except:
    User.objects.create_superuser('admin', 'admin@example.com', 'admin123')
    print('Usuario admin creado. Password: admin123')
EOF

# Colectar archivos estáticos
echo "🎨 Preparando archivos estáticos..."
python manage.py collectstatic --noinput 2>/dev/null || true

echo ""
echo "✅ Configuración completada!"
echo ""
echo "📋 Instrucciones:"
echo "   1. Activar entorno: source venv/bin/activate"
echo "   2. Iniciar servidor: python manage.py runserver"
echo "   3. Abrir: http://localhost:8000"
echo "   4. Admin: http://localhost:8000/admin (admin/admin123)"
echo ""
echo "🤖 Para procesar candidatos con ML:"
echo "   - Ve a 'Procesar ML' en el menú"
echo "   - O procesa individualmente desde el detalle de cada candidato"
