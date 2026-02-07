import pickle
from utils import vectorize, sigmoid, cosine

# Load model
with open("models/model.pkl", "rb") as f:
    models, vocab, data = pickle.load(f)

# ---------- RULE ENGINE ----------
RULES = {
    "fear": ["scared", "afraid", "terrified"],
    "angry": ["furious", "hate", "annoyed"],
    "sad": ["lonely", "empty", "tired"],
    "happy": ["excited", "laughing"],
}

def rule_engine(text):
    text = text.lower()
    for emo, words in RULES.items():
        for w in words:
            if w in text:
                return emo
    return None

# ---------- LOGISTIC ----------
def logistic_predict(text):
    vec = vectorize(text, vocab)
    scores = {}
    for emo, (w,b) in models.items():
        z = sum(wi*vi for wi,vi in zip(w,vec)) + b
        scores[emo] = sigmoid(z)
    best = max(scores, key=scores.get)
    return best, scores[best]

# ---------- KNN ----------
def knn_predict(text, k=5):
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

# ---------- HYBRID ----------
def predict(text):
    rule = rule_engine(text)
    if rule:
        return rule, "RULE"

    lr_emotion, lr_conf = logistic_predict(text)
    knn_emotion = knn_predict(text)

    if lr_conf > 0.6:
        return lr_emotion, "LOGISTIC"
    else:
        return knn_emotion, "KNN"

# ---------- CLI ----------
while True:
    t = input("You: ")
    if not t:
        break
    emo, src = predict(t)
    print(f"Bot Emotion: {emo} ({src})")