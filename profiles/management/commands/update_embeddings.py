# management/commands/update_embeddings.py
from django.core.management.base import BaseCommand
from profiles.matching import ProfileMatcher

class Command(BaseCommand):
    help = 'Update profile embeddings for matching'

    def handle(self, *args, **options):
        matcher = ProfileMatcher()
        matcher.batch_update_embeddings()
        self.stdout.write(self.style.SUCCESS('Successfully updated all profile embeddings'))