# MyPocketAI v0.3 - semantic classifier (understands meaning, not just keywords)
#
# Algorithm: nearest neighbour.
#   1. Every category has a few example sentences.
#   2. Every saved user correction is an extra example for its category.
#   3. We embed the new description and compare it with every example.
#   4. The category of the most similar example wins.

from mypocketai.embeddings import embed
from mypocketai.learning import corrections
from mypocketai.similarity import cosine_similarity

CATEGORY_EXAMPLES = {
    "beauty": [
        "Makeup tutorial",
        "Applying lipstick and eyeliner",
        "My skincare routine",
        "Doing my nails",
    ],
    "food": [
        "Cooking pasta for dinner",
        "Baking a chocolate cake",
        "A plate of food at a restaurant",
        "Step-by-step recipe video",
    ],
    "pets": [
        "My dog playing fetch",
        "A cat sleeping on the couch",
        "Taking the puppy to the vet",
        "Feeding my pet",
    ],
    "travel": [
        "Sunset at the beach",
        "Boarding a flight at the airport",
        "Our hotel room on holiday",
        "Hiking in the mountains",
    ],
}

# If even the best example is less similar than this, we don't trust the match.
SIMILARITY_THRESHOLD = 0.3


def all_examples():
    """Built-in examples plus user corrections, as a list of (text, category) pairs."""
    examples = []
    for category, sentences in CATEGORY_EXAMPLES.items():
        for sentence in sentences:
            examples.append((sentence, category))
    for correction in corrections:
        examples.append((correction["description"], correction["category"]))
    return examples


def classify_semantic(description):
    """Return (category, similarity, closest_example) for a description."""
    query = embed(description)

    best_category = "uncategorised"
    best_similarity = -1.0
    best_example = None
    for text, category in all_examples():
        similarity = cosine_similarity(query, embed(text))
        if similarity > best_similarity:
            best_category, best_similarity, best_example = category, similarity, text

    if best_similarity < SIMILARITY_THRESHOLD:
        return "uncategorised", best_similarity, best_example
    return best_category, best_similarity, best_example
