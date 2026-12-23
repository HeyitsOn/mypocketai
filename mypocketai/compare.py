# MyPocketAI - compare the keyword classifier with the semantic classifier
#
# Run with:  python -m mypocketai.compare

from mypocketai.classifier import classify
from mypocketai.semantic import classify_semantic

# (description, the category a person would expect)
TEST_CASES = [
    ("Pasta recipe with garlic", "food"),
    ("Makeup, tutorial!", "beauty"),
    ("Smoky eye tutorial", "beauty"),
    ("Contouring my cheeks", "beauty"),
    ("Grandma's lasagne", "food"),
    ("Sushi night with friends", "food"),
    ("A sleepy kitten", "pets"),
    ("Walking the dog in the rain", "pets"),
    ("Passport and boarding pass", "travel"),
    ("Road trip through the desert", "travel"),
    ("Spreadsheet of my work taxes", "uncategorised"),
]


def main():
    keyword_right = 0
    semantic_right = 0

    print(f"{'Description':32} {'Expected':14} {'Keyword':16} {'Semantic (similarity)'}")
    print("-" * 90)
    for description, expected in TEST_CASES:
        keyword_answer = classify(description)
        semantic_answer, similarity, closest = classify_semantic(description)

        keyword_mark = "✅" if keyword_answer == expected else "❌"
        semantic_mark = "✅" if semantic_answer == expected else "❌"
        keyword_right += keyword_answer == expected
        semantic_right += semantic_answer == expected

        print(
            f"{description:32} {expected:14} {keyword_mark} {keyword_answer:13} "
            f"{semantic_mark} {semantic_answer} ({similarity:.2f}, closest: {closest!r})"
        )

    total = len(TEST_CASES)
    print("-" * 90)
    print(f"Keyword classifier:  {keyword_right}/{total} correct")
    print(f"Semantic classifier: {semantic_right}/{total} correct")


if __name__ == "__main__":
    main()
