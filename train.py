import pickle
from dataset.dataset import data
from utils import build_vocab, vectorize, sigmoid

vocab = build_vocab(data)
emotions = list(set(label for _, label in data))

def train_logistic(X, y, lr=0.1, epochs=300):
    w = [0]*len(X[0])
    b = 0

    for _ in range(epochs):
        for xi, yi in zip(X, y):
            z = sum(wi*xi_i for wi,xi_i in zip(w,xi)) + b
            pred = sigmoid(z)
            error = pred - yi
            for i in range(len(w)):
                w[i] -= lr * error * xi[i]
            b -= lr * error
    return w, b

models = {}

for emo in emotions:
    X, y = [], []
    for text, label in data:
        X.append(vectorize(text, vocab))
        y.append(1 if label == emo else 0)
    models[emo] = train_logistic(X, y)

with open("models/model.pkl", "wb") as f:
    pickle.dump((models, vocab, data), f)

print("✅ Training complete")
print("Samples:", len(data))