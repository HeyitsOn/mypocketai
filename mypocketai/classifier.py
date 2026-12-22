# MyPocketAI v0.1 - keyword-based classifier
#
# Algorithm: every category has a list of keywords. We count how many
# words in the description appear in each list. The highest count wins.

CATEGORIES = {
    "beauty": ["makeup", "lipstick", "eyeliner", "foundation", "mascara", "skincare"],
    "food": ["recipe", "pasta", "cooking", "dinner", "garlic", "baking"],
    "pets": ["cat", "dog", "puppy", "kitten", "pet", "vet"],
    "travel": ["beach", "airport", "hotel", "flight", "holiday", "mountain"],
}


def classify(description):
    """Return the best-matching category name for a text description."""
    words = description.lower().split()

    scores = {}
    for category, keywords in CATEGORIES.items():
        score = 0
        for word in words:
            word = word.strip(".,!?;:'\"")
            if word in keywords:
                score += 1
        scores[category] = score

    best_score = max(scores.values())
    if best_score == 0:
        return "uncategorised"

    winners = [category for category, score in scores.items() if score == best_score]
    return " / ".join(winners)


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
