from django.contrib import admin
from django.urls import path, include
from profiles import views

urlpatterns = [
    path("", views.express_need, name="express_need"),
    path("linkedin-login/", views.linkedin_login, name="linkedin_login"),
    path("linkedin-callback/", views.linkedin_callback, name="linkedin_callback"),
    path("match/", views.do_matching, name="do_matching"),

    # ✅ Corriger ici : changer <int:pk> en <str:pk>
    path("need/<str:pk>/update/", views.update_need, name="update_need"),


    path('admin/', admin.site.urls),
    path("match/<str:match_id>/detail/", views.match_detail, name="match_detail"),
    path("proxy-image/", views.proxy_image, name="proxy_image"),
    path('linkedin/force-login/', views.linkedin_force_login, name='linkedin_force_login'),


    #########################################
    path('accounts/', include('django.contrib.auth.urls')),  # routes standard /login/, /logout/, /password_change/ etc.
    path('accounts/signup/', views.signup, name='signup'),

]




# from django.contrib import admin
# from django.urls import path
# from profiles import views
#
# urlpatterns = [
#     path('admin/', admin.site.urls),
#     path('', views.profile_scraper, name='profile_scraper'),
# ]