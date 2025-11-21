from django.urls import path
from myapp import views

urlpatterns = [
    # Home page
    path('', views.home, name='home'),

    # Upload image and display result
    path('upload/', views.upload_image, name='upload_image'),
]