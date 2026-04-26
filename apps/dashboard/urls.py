from django.urls import path
from . import views

app_name = 'dashboard'

urlpatterns = [
    path('', views.dashboard_index, name='index'),
    path('api/stats/', views.api_stats, name='api_stats'),
    path('api/chart-data/', views.api_chart_data, name='api_chart_data'),
]
