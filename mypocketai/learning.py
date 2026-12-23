# MyPocketAI - learning from user corrections
#
# We keep a log of every correction exactly as the user gave it
# (the raw data). Anything the app learns is worked out from this log.
# The log is saved as JSON so it survives after the program closes.

import json
from pathlib import Path

from mypocketai.text import tokenize

# data/ is listed in .gitignore: corrections describe the user's own
# photos, so they stay on this computer and never go to GitHub.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORRECTIONS_FILE = PROJECT_ROOT / "data" / "corrections.json"

corrections = []


def load_corrections():
    """Replace the in-memory log with the one saved on disk, if any."""
    corrections.clear()
    if CORRECTIONS_FILE.exists():
        with open(CORRECTIONS_FILE, encoding="utf-8") as file:
            corrections.extend(json.load(file))


def save_corrections():
    """Write the whole corrections log to disk."""
    CORRECTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CORRECTIONS_FILE, "w", encoding="utf-8") as file:
        json.dump(corrections, file, indent=2)


def add_correction(description, category):
    """Record that `description` should have been classified as `category`."""
    correction = {"description": description, "category": category}
    corrections.append(correction)
    save_corrections()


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
