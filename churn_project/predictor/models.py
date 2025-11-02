from django.db import models


# Simple model to store prediction requests and results
class Prediction(models.Model):
    # input fields (store raw inputs as JSON)
    input_data = models.JSONField()
    probability = models.FloatField()
    predicted_label = models.BooleanField()
    reasons = models.JSONField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        label = 'Churn' if self.predicted_label else 'Stay'
        return f"Prediction {self.id} - {label} ({self.probability:.2f})"
