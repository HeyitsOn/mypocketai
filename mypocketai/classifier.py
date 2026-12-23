# MyPocketAI v0.2 - keyword-based classifier that learns from corrections
#
# Algorithm: every category has a list of keywords, plus any keywords
# learned from user corrections. We count how many words in the
# description appear in each list. The highest count wins.

from mypocketai.learning import learned_keywords
from mypocketai.text import tokenize

CATEGORIES = {
    "beauty": ["makeup", "lipstick", "eyeliner", "foundation", "mascara", "skincare"],
    "food": ["recipe", "pasta", "cooking", "dinner", "garlic", "baking"],
    "pets": ["cat", "dog", "puppy", "kitten", "pet", "vet"],
    "travel": ["beach", "airport", "hotel", "flight", "holiday", "mountain"],
}


# Below this confidence, the app should ask the user instead of trusting itself.
CONFIDENCE_THRESHOLD = 0.6


def score_categories(description):
    """Count keyword matches for every category, e.g. {"travel": 2, "pets": 1, ...}."""
    words = tokenize(description)

    # Start with the built-in keywords, then add what was learned.
    all_keywords = {}
    for category, keywords in CATEGORIES.items():
        all_keywords[category] = set(keywords)
    for category, keywords in learned_keywords().items():
        if category not in all_keywords:
            all_keywords[category] = set()
        all_keywords[category].update(keywords)

    scores = {}
    for category, keywords in all_keywords.items():
        score = 0
        for word in words:
            if word in keywords:
                score += 1
        scores[category] = score
    return scores


def classify_with_confidence(description):
    """Return (category, confidence), where confidence is between 0.0 and 1.0.

    Confidence is the winner's share of all keyword matches: if travel
    matched 2 words and pets matched 1, travel wins with 2 / 3 = 0.67.
    """
    scores = score_categories(description)
    total = sum(scores.values())
    if total == 0:
        return "uncategorised", 0.0

    best_score = max(scores.values())
    winners = [category for category, score in scores.items() if score == best_score]
    return " / ".join(winners), best_score / total


def classify(description):
    """Return just the best-matching category name for a text description."""
    category, _confidence = classify_with_confidence(description)
    return category


if __name__ == "__main__":
    examples = [
        "Video of someone applying lipstick",
        "My cat sleeping on the sofa",
        "Pasta recipe with garlic",
        "Makeup tutorial at the beach",
        "Makeup, tutorial!",
        "Sunset",
    ]
    for text in examples:
        print(f"{text!r:40} -> {classify(text)}")
