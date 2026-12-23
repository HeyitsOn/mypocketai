# MyPocketAI - organising a photo gallery
#
# The gallery INDEX remembers, for every photo:
#   - which category it belongs to, and how sure the AI was
#   - whether the user corrected it (the user's choice always wins)
#   - its CLIP vector, so searching doesn't re-analyse every photo
#
# Photos themselves are never moved or changed (see PRIVACY.md):
# "organising" means building this index that points at them.
# The index lives in data/, which Git ignores, because it is derived
# from personal photos.
#
# Run with:
#   python -m mypocketai.gallery scan              analyse new or changed photos
#   python -m mypocketai.gallery list              show photos grouped by category
#   python -m mypocketai.gallery fix PHOTO CATEGORY   correct a photo's category
#   python -m mypocketai.gallery search "QUERY"    find photos by description

import argparse
import json
from pathlib import Path

from mypocketai import vision
from mypocketai.photos import PHOTOS_FOLDER, PROJECT_ROOT, find_photos, read_photo_info
from mypocketai.similarity import cosine_similarity

INDEX_FILE = PROJECT_ROOT / "data" / "index.json"


def load_index():
    if INDEX_FILE.exists():
        return json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    return {}


def save_index(index):
    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    INDEX_FILE.write_text(json.dumps(index, indent=2), encoding="utf-8")


def fingerprint(path):
    """A quick way to notice a file has changed: its size and last-modified time."""
    stat = path.stat()
    return f"{stat.st_size}-{int(stat.st_mtime)}"


def scan(folder=None):
    """Bring the index up to date with the photos in a folder.

    Only new or changed photos are analysed, so re-scanning a big gallery
    is fast. Returns (index, number_analysed, number_removed).
    """
    folder = Path(folder or PHOTOS_FOLDER)
    index = load_index()
    analysed = 0
    present = set()

    for path in find_photos(folder):
        key = path.relative_to(folder).as_posix()
        present.add(key)
        entry = index.get(key)
        if entry and entry["fingerprint"] == fingerprint(path):
            continue  # unchanged since last scan

        info = read_photo_info(path)
        category, confidence = vision.classify_photo(path)
        if entry and entry["corrected"]:
            category, confidence = entry["category"], 1.0  # the user's choice wins

        index[key] = {
            "fingerprint": fingerprint(path),
            "category": category,
            "confidence": round(confidence, 3),
            "corrected": bool(entry and entry["corrected"]),
            "taken": info.taken.isoformat() if info.taken else None,
            "embedding": vision.embed_image(path),
        }
        analysed += 1

    removed = [key for key in index if key not in present]
    for key in removed:
        del index[key]  # the photo was deleted from the folder

    save_index(index)
    return index, analysed, len(removed)


def correct(photo, category):
    """Record the user's category for a photo. Returns False if it isn't indexed."""
    index = load_index()
    if photo not in index:
        return False
    index[photo].update(category=category.lower(), confidence=1.0, corrected=True)
    save_index(index)
    return True


def by_category(index):
    """Group photo names by category: {"food": ["a.jpg", ...], ...}."""
    groups = {}
    for name, entry in sorted(index.items()):
        groups.setdefault(entry["category"], []).append(name)
    return dict(sorted(groups.items()))


def needs_review(index):
    """Photos the AI wasn't sure about and the user hasn't checked yet."""
    return [
        name for name, entry in sorted(index.items())
        if not entry["corrected"] and entry["confidence"] < vision.CONFIDENCE_THRESHOLD
    ]


def search(index, query, top=5):
    """Rank indexed photos by how well they match a description."""
    query_vector = vision.embed_text(query)
    scored = [
        (cosine_similarity(query_vector, entry["embedding"]), name)
        for name, entry in index.items()
    ]
    scored.sort(reverse=True)
    return scored[:top]


def main():
    parser = argparse.ArgumentParser(prog="python -m mypocketai.gallery")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("scan", help="analyse new or changed photos")
    commands.add_parser("list", help="show photos grouped by category")
    fix = commands.add_parser("fix", help="correct a photo's category")
    fix.add_argument("photo")
    fix.add_argument("category")
    find = commands.add_parser("search", help="find photos by description")
    find.add_argument("query")
    args = parser.parse_args()

    if args.command == "scan":
        print("Scanning (the first scan of each photo takes a moment)...")
        index, analysed, removed = scan()
        print(f"{len(index)} photos indexed: {analysed} analysed, {removed} removed.")
        unsure = needs_review(index)
        if unsure:
            print(f"Not sure about {len(unsure)}: {', '.join(unsure)}")
            print("Check them with 'list' and correct them with 'fix'.")

    elif args.command == "list":
        index = load_index()
        if not index:
            print("The index is empty. Run 'scan' first.")
        for category, names in by_category(index).items():
            print(f"\n{category} ({len(names)})")
            for name in names:
                entry = index[name]
                if entry["corrected"]:
                    note = "corrected by you"
                elif entry["confidence"] < vision.CONFIDENCE_THRESHOLD:
                    note = f"{entry['confidence']:.0%}, please check"
                else:
                    note = f"{entry['confidence']:.0%}"
                print(f"  {name:30} {note}")

    elif args.command == "fix":
        if correct(args.photo, args.category):
            print(f"Got it: {args.photo} is now '{args.category.lower()}'.")
        else:
            print(f"{args.photo} isn't in the index. Run 'list' to see photo names.")

    elif args.command == "search":
        index = load_index()
        if not index:
            print("The index is empty. Run 'scan' first.")
        for score, name in search(index, args.query):
            print(f"  {score:.2f}  {name}")


if __name__ == "__main__":
    main()
