# MyPocketAI - learning from user corrections
#
# We keep a log of every correction exactly as the user gave it
# (the raw data). Anything the app learns is worked out from this log.

from mypocketai.text import tokenize

corrections = []


def add_correction(description, category):
    """Record that `description` should have been classified as `category`."""
    correction = {"description": description, "category": category}
    corrections.append(correction)


def learned_keywords():
    """Work out extra keywords for each category from the corrections log.

    Returns a dictionary like {"travel": {"sunset", "sea"}, ...}.
    """
    learned = {}
    for correction in corrections:
        category = correction["category"]
        if category not in learned:
            learned[category] = set()
        learned[category].update(tokenize(correction["description"]))
    return learned


if __name__ == "__main__":
    add_correction("Golden sunset over the sea", "travel")
    add_correction("A photo of the hotel pool", "travel")
    add_correction("My dog at the beach", "pets")
    print(learned_keywords())
