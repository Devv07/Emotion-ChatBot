from django.db import models


class EmotionPrediction(models.Model):
    EMOTION_CHOICES = [
        ('happy', 'Happy'),
        ('sad', 'Sad'),
        ('angry', 'Angry'),
        ('fear', 'Fear'),
        ('confident', 'Confident'),
    ]

    text = models.TextField("Input Text")
    prediction = models.CharField(
        "Predicted Emotion",
        max_length=20,
        choices=EMOTION_CHOICES
    )
    confidence = models.FloatField("Confidence Score")
    model_source = models.CharField(
        "Model Source",
        max_length=20,
        choices=[
            ('RULE', 'Rule Engine'),
            ('LOGISTIC', 'Logistic Regression'),
            ('KNN', 'K-Nearest Neighbors'),
        ]
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        verbose_name = "Emotion Prediction"
        verbose_name_plural = "Emotion Predictions"

    def __str__(self):
        return f"{self.text[:50]} -> {self.prediction} ({self.confidence:.2f})"
