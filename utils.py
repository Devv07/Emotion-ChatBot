import math
import re

def clean(text):
    return re.sub(r"[^a-z\s]", "", text.lower()).split()

def build_vocab(data):
    vocab = set()
    for text, _ in data:
        vocab.update(clean(text))
    return list(vocab)

def vectorize(text, vocab):
    vec = [0]*len(vocab)
    words = clean(text)
    for w in words:
        if w in vocab:
            vec[vocab.index(w)] += 1
    return vec

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def cosine(a, b):
    dot = sum(x*y for x,y in zip(a,b))
    mag1 = math.sqrt(sum(x*x for x in a))
    mag2 = math.sqrt(sum(y*y for y in b))
    return dot / (mag1*mag2 + 1e-9)
