from django import forms
from .models import EmotionPrediction


class TextInputForm(forms.Form):
    text = forms.CharField(
        label='Enter text to predict emotion',
        max_length=500,
        widget=forms.Textarea(attrs={
            'class': 'form-control',
            'rows': 4,
            'placeholder': 'Type something and I will predict the emotion...'
        })
    )
