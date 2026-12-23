# Lesson 2: cosine similarity = the angle between two arrows

import math

from mypocketai.embeddings import embed
from mypocketai.similarity import cosine_similarity, dot_product, magnitude


def angle(a, b):
    """The angle between two arrows, in degrees."""
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine_similarity(a, b)))))


# --- Part 1: arrows you can picture (2 numbers: [animal, food]) ---
print("PART 1: hand-made 2D arrows  [animal, food]\n")
arrows = {
    "kitten":       [0.9, 0.1],
    "cat":          [0.8, 0.2],
    "BIG cat":      [1.6, 0.4],   # same direction as "cat", twice as long
    "cake":         [0.1, 0.9],
    "cat cake":     [0.5, 0.5],   # half animal, half food
}
for name in ["cat", "BIG cat", "cat cake", "cake"]:
    a, b = arrows["kitten"], arrows[name]
    print(f"  kitten vs {name:9} similarity {cosine_similarity(a, b):5.2f}   angle {angle(a, b):4.0f} degrees")

# --- Part 2: the calculation, step by step ---
print("\nPART 2: how 'kitten' vs 'cake' is calculated\n")
a, b = arrows["kitten"], arrows["cake"]
print(f"  1. dot product:  0.9*0.1 + 0.1*0.9 = {dot_product(a, b):.2f}")
print(f"  2. lengths:      kitten {magnitude(a):.2f}, cake {magnitude(b):.2f}")
print(f"  3. divide:       {dot_product(a, b):.2f} / ({magnitude(a):.2f} * {magnitude(b):.2f}) = {cosine_similarity(a, b):.2f}")

# --- Part 3: the real AI (384 numbers) - letters don't matter ---
print("\nPART 3: real AI embeddings (384 numbers each)\n")
pairs = [
    ("listen", "silent"),                   # same letters, different meaning
    ("A sleepy kitten", "My cat napping"),  # different letters, same meaning
    ("Sunset at the beach", "Golden evening by the sea"),
    ("Sunset at the beach", "Tax return spreadsheet"),
]
for x, y in pairs:
    print(f"  {x!r:24} vs {y!r:28} {cosine_similarity(embed(x), embed(y)):.2f}")
