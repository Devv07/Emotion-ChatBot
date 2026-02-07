import random

BASE = {
    "happy": [
        "i am happy",
        "this makes me smile",
        "i feel joyful",
        "i am enjoying life"
    ],
    "sad": [
        "i am sad",
        "i feel empty",
        "i feel lonely",
        "nothing feels right"
    ],
    "angry": [
        "i am angry",
        "this makes me furious",
        "i hate this",
        "i am annoyed"
    ],
    "fear": [
        "i am scared",
        "i feel afraid",
        "this is frightening",
        "i am nervous"
    ],
    "confident": [
        "i believe in myself",
        "i can do this",
        "i feel confident",
        "i am strong"
    ]
}

BOOST = ["", "very", "really", "extremely"]
TIME = ["", "today", "right now", "these days"]

data = []

for emotion, sents in BASE.items():
    for _ in range(5000):  # 5 × 5000 = 25000
        s = random.choice(sents)
        sentence = f"{random.choice(BOOST)} {s} {random.choice(TIME)}"
        data.append((sentence.strip(), emotion))
