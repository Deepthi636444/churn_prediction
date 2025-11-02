from django.urls import path
from . import views

app_name = 'predictor'

urlpatterns = [
    path('', views.index, name='index'),
    path('predict/', views.predict_view, name='predict'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('api/stats/', views.api_stats, name='api_stats'),
    path('health/', views.health, name='health'),
    path('debug_predict/', views.debug_predict, name='debug_predict'),
]
