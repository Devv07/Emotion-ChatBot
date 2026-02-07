from django.urls import path
from . import views

app_name = 'predictor'

urlpatterns = [
    path('', views.index, name='index'),
    path('history/', views.history, name='history'),
    path('stats/', views.stats, name='stats'),
    path('api/predict/', views.api_predict, name='api_predict'),
]
