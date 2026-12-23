# MyPocketAI - measuring how similar two vectors are
#
# An embedding turns text into a vector (a list of numbers). Texts with
# similar meanings get vectors that point in similar directions.
# Cosine similarity measures how closely two vectors point the same way:
#    1.0 = same direction (same meaning)
#    0.0 = unrelated
#   -1.0 = opposite directions

import math


def dot_product(a, b):
    """Multiply matching positions and add them up: [1, 2] . [3, 4] = 1*3 + 2*4 = 11."""
    total = 0.0
    for x, y in zip(a, b, strict=True):  # different lengths raise an error
        total += x * y
    return total


def magnitude(v):
    """The length of a vector (Pythagoras, in any number of dimensions)."""
    return math.sqrt(dot_product(v, v))


def cosine_similarity(a, b):
    """How closely vectors a and b point in the same direction, from -1.0 to 1.0."""
    if len(a) != len(b):
        raise ValueError(f"Vectors must be the same length ({len(a)} vs {len(b)})")
    lengths = magnitude(a) * magnitude(b)
    if lengths == 0:
        return 0.0  # an all-zero vector has no direction
    return dot_product(a, b) / lengths


if __name__ == "__main__":
    # Hand-made "embeddings" with 4 dimensions we invented ourselves:
    #            [beauty, food, animals, outdoors]
    examples = {
        "makeup tutorial":   [0.9, 0.0, 0.0, 0.1],
        "smoky eye look":    [0.8, 0.0, 0.0, 0.0],
        "pasta recipe":      [0.0, 0.9, 0.0, 0.0],
        "puppy at the park": [0.0, 0.0, 0.9, 0.6],
        "hiking trip":       [0.0, 0.0, 0.1, 0.9],
    }

    query = "smoky eye look"
    print(f"How similar is {query!r} to each example?\n")
    for text, vector in examples.items():
        if text != query:
            score = cosine_similarity(examples[query], vector)
            print(f"  {text:20} {score:.2f}")
