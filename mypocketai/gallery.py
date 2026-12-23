# MyPocketAI - organising a gallery of photos and videos
#
# The gallery INDEX remembers, for every photo and video:
#   - which category it belongs to, and how sure the AI was
#   - whether the user corrected it (the user's choice always wins)
#   - its CLIP vectors (one per photo, one per sampled video frame),
#     so searching doesn't re-analyse anything
#   - for videos, what is said in them (speech-to-text), with timings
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

import av
from PIL import UnidentifiedImageError

from mypocketai import speech, vision
from mypocketai.embeddings import embed
from mypocketai.photos import PHOTOS_FOLDER, PROJECT_ROOT, find_photos, read_photo_info
from mypocketai.semantic import classify_semantic
from mypocketai.similarity import cosine_similarity
from mypocketai.videos import Frame, analyse_video, average, best_moment, find_videos, format_time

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


def user_categories(index):
    """Categories the user has created or confirmed by correcting a photo."""
    return sorted({entry["category"] for entry in index.values() if entry["corrected"]})


def image_vector(entry):
    """One CLIP vector for an index entry (videos: the average of their frames)."""
    if entry.get("kind") == "video":
        return average([frame["vector"] for frame in entry["frames"]])
    return entry["embedding"]


def is_sure(entry):
    """Can we trust this entry's category without asking the user?"""
    return (
        entry["corrected"]
        or entry.get("decided_by") == "speech"
        or entry["confidence"] >= vision.CONFIDENCE_THRESHOLD
    )


def decide_category(vector, spoken, extra_categories=()):
    """Choose a category from what's SEEN and, for videos, what's SAID.

    A simple, explainable rule on top of two AI models:
      1. The picture decides if CLIP is sure.
      2. Otherwise, if the speech clearly points to a category, it decides.
      3. Otherwise, keep CLIP's best guess and flag it for the user.

    Returns (category, confidence, decided_by). `confidence` is always
    CLIP's, so you can see how sure the picture alone was.
    """
    category, confidence = vision.classify_vector(vector, extra_categories)
    if confidence >= vision.CONFIDENCE_THRESHOLD or not spoken:
        return category, confidence, "picture"
    heard = classify_semantic(" ".join(segment["text"] for segment in spoken))
    if heard.is_sure:
        return heard.category, confidence, "speech"
    return category, confidence, "picture"


def analyse_photo(path, extra_categories=()):
    """Index details for one photo."""
    info = read_photo_info(path)
    category, confidence = vision.classify_photo(path, extra_categories)
    return {
        "kind": "photo",
        "category": category,
        "confidence": confidence,
        "decided_by": "picture",
        "taken": info.taken.isoformat() if info.taken else None,
        "embedding": vision.embed_image(path),
    }


def analyse_video_entry(path, extra_categories=()):
    """Index details for one video, including its sampled frames for search."""
    frames = analyse_video(path)
    if not frames:
        raise ValueError(f"No frames could be read from {path.name}")
    try:
        spoken = speech.transcribe(path)
    except (av.error.FFmpegError, ValueError, OSError):
        spoken = []  # unreadable soundtrack: keep the video, just without speech
    category, confidence, decided_by = decide_category(
        average([f.vector for f in frames]), spoken, extra_categories
    )
    return {
        "kind": "video",
        "category": category,
        "confidence": confidence,
        "decided_by": decided_by,
        "taken": None,
        "frames": [{"seconds": f.seconds, "vector": f.vector} for f in frames],
        "speech": spoken,
    }


def scan(folder=None):
    """Bring the index up to date with the photos and videos in a folder.

    Only new or changed files are analysed, so re-scanning a big gallery
    is fast. Unreadable files are skipped. Returns
    (index, number_analysed, number_removed).
    """
    folder = Path(folder or PHOTOS_FOLDER)
    index = load_index()
    extra = user_categories(index)
    analysed = 0
    present = set()

    media = [(p, analyse_photo) for p in find_photos(folder)]
    media += [(p, analyse_video_entry) for p in find_videos(folder)]

    for path, analyse in media:
        key = path.relative_to(folder).as_posix()
        present.add(key)
        entry = index.get(key)
        if entry and entry["fingerprint"] == fingerprint(path):
            continue  # unchanged since last scan

        try:
            new_entry = analyse(path, extra)
        except (UnidentifiedImageError, OSError, ValueError):
            print(f"  Skipped {path.name}: can't be read")
            present.discard(key)
            continue

        new_entry["fingerprint"] = fingerprint(path)
        new_entry["confidence"] = round(new_entry["confidence"], 3)
        new_entry["corrected"] = bool(entry and entry["corrected"])
        if new_entry["corrected"]:
            new_entry["category"], new_entry["confidence"] = entry["category"], 1.0  # the user's choice wins
        index[key] = new_entry
        analysed += 1

    removed = [key for key in index if key not in present]
    for key in removed:
        del index[key]  # the photo was deleted from the folder

    save_index(index)
    return index, analysed, len(removed)


def relearn(index):
    """Re-check every photo the user hasn't corrected, using all categories.

    Uses the saved vectors, so no photo needs to be opened again.
    Returns the names whose category changed.
    """
    extra = user_categories(index)
    moved = []
    for name, entry in sorted(index.items()):
        if entry["corrected"]:
            continue  # the user's choice wins
        category, confidence, decided_by = decide_category(
            image_vector(entry), entry.get("speech", []), extra
        )
        if category != entry["category"]:
            moved.append(name)
        entry.update(category=category, confidence=round(confidence, 3), decided_by=decided_by)
    return moved


def correct(photo, category):
    """Record the user's category for a photo, then learn from it.

    If the category is new, the other photos are re-checked in case they
    belong to it too. Returns the list of OTHER photos that moved, or
    None if `photo` isn't in the index.
    """
    index = load_index()
    if photo not in index:
        return None
    index[photo].update(category=category.lower(), confidence=1.0, corrected=True)
    moved = relearn(index)
    save_index(index)
    return moved


def by_category(index):
    """Group photo names by category: {"food": ["a.jpg", ...], ...}."""
    groups = {}
    for name, entry in sorted(index.items()):
        groups.setdefault(entry["category"], []).append(name)
    return dict(sorted(groups.items()))


def needs_review(index):
    """Photos the AI wasn't sure about and the user hasn't checked yet."""
    return [name for name, entry in sorted(index.items()) if not is_sure(entry)]


def search(index, query, top=5):
    """Rank indexed photos and videos by how well they match a description.

    Returns a list of (similarity, name, seconds). `seconds` is the best
    moment for a video, and None for a photo.
    """
    query_vector = vision.embed_text(query)
    scored = []
    for name, entry in index.items():
        if entry.get("kind", "photo") == "video":
            frames = [Frame(f["seconds"], f["vector"]) for f in entry["frames"]]
            similarity, seconds = best_moment(query_vector, frames)
        else:
            similarity, seconds = cosine_similarity(query_vector, entry["embedding"]), None
        scored.append((similarity, name, seconds))
    scored.sort(key=lambda result: result[0], reverse=True)
    return scored[:top]


def search_speech(index, query, top=5):
    """Find videos where something MEANING the search is said.

    Returns a list of (similarity, name, seconds, spoken_text), best first,
    including only matches above speech.SPEECH_THRESHOLD.

    Kept separate from search(): CLIP scores (what's seen) and text-model
    scores (what's said) come from different meaning-spaces, so they can't
    be compared or added together.
    """
    query_vector = embed(query)
    found = []
    for name, entry in index.items():
        match = speech.best_spoken_match(query_vector, entry.get("speech", []))
        if match and match[0] >= speech.SPEECH_THRESHOLD:
            similarity, segment = match
            found.append((similarity, name, segment["start"], segment["text"]))
    found.sort(key=lambda result: result[0], reverse=True)
    return found[:top]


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
        print("Scanning (new photos and videos take a moment each)...")
        index, analysed, removed = scan()
        print(f"{len(index)} photos and videos indexed: {analysed} analysed, {removed} removed.")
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
                elif entry.get("decided_by") == "speech":
                    note = "decided by what was said"
                elif not is_sure(entry):
                    note = f"{entry['confidence']:.0%}, please check"
                else:
                    note = f"{entry['confidence']:.0%}"
                kind = "video" if entry.get("kind") == "video" else "photo"
                print(f"  {name:30} {kind:6} {note}")

    elif args.command == "fix":
        moved = correct(args.photo, args.category)
        if moved is not None:
            print(f"Got it: {args.photo} is now '{args.category.lower()}'.")
            if moved:
                print(f"Learned from that, and re-sorted {len(moved)} other(s): {', '.join(moved)}")
        else:
            print(f"{args.photo} isn't in the index. Run 'list' to see photo names.")

    elif args.command == "search":
        index = load_index()
        if not index:
            print("The index is empty. Run 'scan' first.")
        print("Looks like:")
        for score, name, seconds in search(index, args.query):
            moment = f"  (best moment at {format_time(seconds)})" if seconds is not None else ""
            print(f"  {score:.2f}  {name}{moment}")
        heard = search_speech(index, args.query)
        if heard:
            print("\nHeard in videos:")
            for score, name, seconds, text in heard:
                print(f"  {score:.2f}  {name} at {format_time(seconds)}: \"{text}\"")


if __name__ == "__main__":
    main()
