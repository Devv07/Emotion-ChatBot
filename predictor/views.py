from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.views.decorators.http import require_http_methods
from django.views.decorators.csrf import csrf_exempt
import pickle
import json
from django.conf import settings
from .models import EmotionPrediction
from .forms import TextInputForm
from utils import vectorize, sigmoid, cosine
import math


# Load ML Model
try:
    with open(settings.ML_MODEL_PATH, "rb") as f:
        models, vocab, data = pickle.load(f)
except FileNotFoundError:
    models, vocab, data = None, None, None
    print("Warning: Model file not found!")


# Rule-based engine
RULES = {
    "fear": ["scared", "afraid", "terrified"],
    "angry": ["furious", "hate", "annoyed"],
    "sad": ["lonely", "empty", "tired"],
    "happy": ["excited", "laughing"],
}


def rule_engine(text):
    """Check if text matches any emotion rules."""
    text = text.lower()
    for emo, words in RULES.items():
        for w in words:
            if w in text:
                return emo
    return None


def logistic_predict(text):
    """Logistic regression prediction."""
    vec = vectorize(text, vocab)
    scores = {}
    for emo, (w, b) in models.items():
        z = sum(wi * vi for wi, vi in zip(w, vec)) + b
        scores[emo] = sigmoid(z)
    best = max(scores, key=scores.get)
    return best, scores[best]


def knn_predict(text, k=5):
    """KNN prediction."""
    vec = vectorize(text, vocab)
    sims = []
    for sent, label in data:
        v = vectorize(sent, vocab)
        sims.append((cosine(vec, v), label))
    sims.sort(reverse=True)
    top = sims[:k]

    count = {}
    for _, lab in top:
        count[lab] = count.get(lab, 0) + 1
    return max(count, key=count.get)


def predict_emotion(text):
    """Hybrid prediction: Rule -> Logistic -> KNN"""
    if not models or not vocab or not data:
        return None, None, None

    # Try rule engine first
    rule = rule_engine(text)
    if rule:
        return rule, 1.0, "RULE"

    # Try logistic regression
    lr_emotion, lr_conf = logistic_predict(text)

    # Use logistic regression if confident, otherwise KNN
    if lr_conf > 0.6:
        return lr_emotion, lr_conf, "LOGISTIC"
    else:
        knn_emotion = knn_predict(text)
        return knn_emotion, 0.5, "KNN"


def index(request):
    """Main prediction page with form and history."""
    form = TextInputForm()
    predictions = EmotionPrediction.objects.all()[:10]  # Last 10 predictions

    if request.method == 'POST':
        form = TextInputForm(request.POST)
        if form.is_valid():
            text = form.cleaned_data['text']
            emotion, confidence, source = predict_emotion(text)

            if emotion:
                # Save to database
                prediction = EmotionPrediction.objects.create(
                    text=text,
                    prediction=emotion,
                    confidence=confidence,
                    model_source=source
                )

                return render(request, 'predictor/index.html', {
                    'form': form,
                    'prediction': prediction,
                    'predictions': EmotionPrediction.objects.all()[:10],
                })

    return render(request, 'predictor/index.html', {
        'form': form,
        'predictions': predictions,
    })


def history(request):
    """View prediction history."""
    predictions = EmotionPrediction.objects.all()

    context = {
        'predictions': predictions,
        'total': predictions.count(),
    }

    return render(request, 'predictor/history.html', context)


@csrf_exempt
@require_http_methods(["POST"])
def api_predict(request):
    """API endpoint for emotion prediction."""
    try:
        data = json.loads(request.body)
        text = data.get('text', '')

        if not text:
            return JsonResponse({
                'error': 'Text field is required'
            }, status=400)

        emotion, confidence, source = predict_emotion(text)

        if emotion:
            # Save to database
            prediction = EmotionPrediction.objects.create(
                text=text,
                prediction=emotion,
                confidence=confidence,
                model_source=source
            )

            return JsonResponse({
                'text': text,
                'emotion': emotion,
                'confidence': round(confidence, 4),
                'source': source,
                'id': prediction.id,
            }, status=200)
        else:
            return JsonResponse({
                'error': 'Model not loaded'
            }, status=500)

    except json.JSONDecodeError:
        return JsonResponse({
            'error': 'Invalid JSON'
        }, status=400)
    except Exception as e:
        return JsonResponse({
            'error': str(e)
        }, status=500)


def stats(request):
    """Statistics about predictions."""
    from django.db.models import Count, Avg

    emotion_stats = (
        EmotionPrediction.objects
        .values('prediction')
        .annotate(count=Count('prediction'), avg_conf=Avg('confidence'))
        .order_by('-count')
    )

    source_stats = (
        EmotionPrediction.objects
        .values('model_source')
        .annotate(count=Count('model_source'))
        .order_by('-count')
    )

    context = {
        'emotion_stats': emotion_stats,
        'source_stats': source_stats,
        'total_predictions': EmotionPrediction.objects.count(),
    }

    return render(request, 'predictor/stats.html', context)
