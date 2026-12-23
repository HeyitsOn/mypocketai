# Lesson 3: margin = how far ahead the winner is

from mypocketai.compare import TEST_CASES
from mypocketai.semantic import best_match_per_category, classify_semantic


def bar(score):
    """Draw a similarity score as a bar of blocks."""
    return "#" * max(0, round(score * 40))


# --- Part 1: see the scores as bars ---
print("PART 1: how strongly each category matches\n")
for description in ["Smoky eye tutorial", "Grandma's lasagne", "My dog at the beach"]:
    print(f"  {description!r}")
    for category, (similarity, _example) in best_match_per_category(description).items():
        print(f"    {category:7} {similarity:5.2f} {bar(similarity)}")
    result = classify_semantic(description)
    verdict = "SURE" if result.is_sure else "ASK THE USER"
    print(f"    -> winner {result.category}, margin {result.margin:.2f} -> {verdict}\n")

# --- Part 2: what if we picked a different threshold? ---
print("PART 2: trying different margin thresholds on the 11 test descriptions\n")
results = [(classify_semantic(text), expected) for text, expected in TEST_CASES]

print("  threshold | questions asked | mistakes made WITHOUT asking")
for threshold in [0.0, 0.05, 0.1, 0.2, 0.3]:
    asked = 0
    silent_mistakes = 0
    for result, expected in results:
        sure = result.category != "uncategorised" and result.margin >= threshold
        if not sure:
            asked += 1
        elif result.category != expected:
            silent_mistakes += 1
    print(f"     {threshold:4.2f}   |       {asked:2}        |       {silent_mistakes}")
