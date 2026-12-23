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

    wrong_but_sure = 0

    print(f"{'Description':32} {'Expected':14} {'Keyword':16} {'Semantic':16} {'Would ask?'}")
    print("-" * 95)
    for description, expected in TEST_CASES:
        keyword_answer = classify(description)
        result = classify_semantic(description)

        keyword_mark = "✅" if keyword_answer == expected else "❌"
        semantic_mark = "✅" if result.category == expected else "❌"
        keyword_right += keyword_answer == expected
        semantic_right += result.category == expected
        if result.category != expected and result.is_sure:
            wrong_but_sure += 1

        ask = "no" if result.is_sure else f"yes (margin {result.margin:.2f})"
        print(
            f"{description:32} {expected:14} {keyword_mark} {keyword_answer:13} "
            f"{semantic_mark} {result.category:13} {ask}"
        )

    total = len(TEST_CASES)
    print("-" * 95)
    print(f"Keyword classifier:  {keyword_right}/{total} correct")
    print(f"Semantic classifier: {semantic_right}/{total} correct")
    print(f"Semantic mistakes made *without* asking first: {wrong_but_sure}")


if __name__ == "__main__":
    main()
