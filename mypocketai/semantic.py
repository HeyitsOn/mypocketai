# MyPocketAI v0.3 - semantic classifier (understands meaning, not just keywords)
#
# Algorithm: nearest neighbour.
#   1. Every category has a few example sentences.
#   2. Every saved user correction is an extra example for its category.
#   3. We embed the new description and compare it with every example.
#   4. The category of the most similar example wins.

from dataclasses import dataclass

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

# If even the best example is less similar than this, nothing really matches.
SIMILARITY_THRESHOLD = 0.3

# If the top two categories are closer together than this, the AI is torn
# between them and should ask. Chosen by measuring real descriptions: the
# wrong answers had margins of 0.05 or less, confident right ones 0.28+.
MARGIN_THRESHOLD = 0.1


@dataclass
class Result:
    """Everything the semantic classifier worked out about one description."""
    category: str          # the winning category, or "uncategorised"
    similarity: float      # how similar the closest example is (-1.0 to 1.0)
    closest_example: str   # the example sentence that matched best
    runner_up: str         # the second-best category
    margin: float          # how far ahead the winner is of the runner-up

    @property
    def is_sure(self):
        return self.category != "uncategorised" and self.margin >= MARGIN_THRESHOLD


def all_examples():
    """Built-in examples plus user corrections, as a list of (text, category) pairs."""
    examples = []
    for category, sentences in CATEGORY_EXAMPLES.items():
        for sentence in sentences:
            examples.append((sentence, category))
    for correction in corrections:
        examples.append((correction["description"], correction["category"]))
    return examples


def best_match_per_category(description):
    """For each category, its most similar example: {category: (similarity, example)}.

    Sorted so the best category comes first.
    """
    query = embed(description)
    best = {}
    for text, category in all_examples():
        similarity = cosine_similarity(query, embed(text))
        if category not in best or similarity > best[category][0]:
            best[category] = (similarity, text)
    return dict(sorted(best.items(), key=lambda item: item[1][0], reverse=True))


def classify_semantic(description):
    """Classify a description by meaning. Returns a Result."""
    ranked = list(best_match_per_category(description).items())
    winner, (similarity, closest) = ranked[0]
    runner_up, (runner_up_similarity, _) = ranked[1]

    if similarity < SIMILARITY_THRESHOLD:
        winner = "uncategorised"
    return Result(winner, similarity, closest, runner_up, similarity - runner_up_similarity)
