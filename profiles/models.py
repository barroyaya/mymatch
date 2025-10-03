import uuid

from django.db import models
from django.conf import settings
from django.contrib.auth.models import User

class UserNeed(models.Model):
    # user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)

    id = models.CharField(primary_key=True, max_length=24, default=uuid.uuid4, editable=False)
    need_type = models.CharField(max_length=50, choices=[
        ('COFOUNDER', 'Co-founder'),
        ('PARTNER', 'Project Partner'),
        ('ADVISOR', 'Advisor'),
        ('OTHER', 'Other')
    ])
    description = models.TextField()
    industry = models.CharField(max_length=100, blank=True)
    skills_needed = models.JSONField(default=list)
    created_at = models.DateTimeField(auto_now_add=True)

class LinkedInProfile(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    profile_url = models.URLField()
    avatar_url = models.URLField(blank=True, null=True)

    name = models.CharField(max_length=200)
    headline = models.CharField(max_length=300, blank=True)
    about = models.TextField(blank=True)
    experience = models.JSONField(default=list)
    education = models.JSONField(default=list)
    skills = models.JSONField(default=list)
    projects = models.JSONField(default=list)
    summary = models.TextField(blank=True)
    raw_data = models.JSONField(default=dict)
    vector_embedding = models.JSONField(null=True, blank=True)  # Pour le matching sémantique

class Match(models.Model):
    id = models.CharField(primary_key=True, max_length=24, default=uuid.uuid4, editable=False)
    seeker = models.ForeignKey(settings.AUTH_USER_MODEL, related_name='matches_seeking', on_delete=models.CASCADE)
    profile = models.ForeignKey(LinkedInProfile, on_delete=models.CASCADE)
    score = models.FloatField()
    match_reasons = models.JSONField(default=list)
    fit_analysis = models.TextField(blank=True, null=True)  # Ajoutez ce champ
    # models.py
    alignment_scores = models.JSONField(
        default=dict)  # Exemple : {"Vision stratégique": 90, "Complémentarité des rôles": 85, ...}
    bubble_chart_url = models.TextField(blank=True, null=True)

    created_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(max_length=20, default='PENDING', choices=[
        ('PENDING', 'Pending'),
        ('ACCEPTED', 'Accepted'),
        ('REJECTED', 'Rejected')
    ])







# from django.db import models
# from django.conf import settings
#
# class LinkedInProfile(models.Model):
#     user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
#     profile_url = models.URLField()
#     name = models.CharField(max_length=200)
#     headline = models.CharField(max_length=300, blank=True)
#     about = models.TextField(blank=True)
#     experience = models.JSONField(default=list, blank=True)
#     education  = models.JSONField(default=list, blank=True)
#     skills     = models.JSONField(default=list, blank=True)
#     projects   = models.JSONField(default=list, blank=True)
#     summary    = models.TextField(blank=True)
#     raw_data   = models.JSONField(default=dict, blank=True)

