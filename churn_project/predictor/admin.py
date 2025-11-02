from django.contrib import admin
from .models import Prediction


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
	list_display = ('id', 'predicted_label', 'probability', 'created_at')
	list_filter = ('predicted_label', 'created_at')
	readonly_fields = ('created_at',)
	search_fields = ('input_data',)

