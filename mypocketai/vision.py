# MyPocketAI - understanding photos with CLIP
#
# CLIP is an AI model trained on 400 million (image, caption) pairs.
# It turns BOTH images and text into vectors in the SAME meaning-space,
# so a photo of lasagne and the words "a photo of food" point in a
# similar direction. That lets us:
#   - search photos with plain language ("makeup tutorial")
#   - sort photos into categories
#
# Runs entirely on this computer, like the text model (see PRIVACY.md).
#
# Run with:  python -m mypocketai.vision "your search"          (searches data/photos)
#       or:  python -m mypocketai.vision "your search" FOLDER

import math
import sys
from pathlib import Path

from PIL import Image
from sentence_transformers import SentenceTransformer

from mypocketai.photos import PHOTOS_FOLDER, find_photos
from mypocketai.similarity import cosine_similarity

MODEL_NAME = "sentence-transformers/clip-ViT-B-32"

# How each category is described to CLIP. "a photo of ..." matches the
# style of the captions CLIP was trained on, which makes it more accurate.
CATEGORY_PROMPTS = {
    "beauty": "a photo of makeup, cosmetics or a beauty routine",
    "food": "a photo of food or a meal",
    "pets": "a photo of a pet such as a dog or a cat",
    "travel": "a photo of a travel destination, landscape or beach",
}

# CLIP's similarity scores are all squeezed close together (often 0.2 to
# 0.3), so we stretch them by this factor before softmax. 100 is the
# value CLIP itself was trained with.
SCALE = 100

# Ask the user when the best category's probability is below this.
CONFIDENCE_THRESHOLD = 0.6

_model = None
_image_cache = {}  # in memory only, never saved to disk


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_image(path):
    """Turn a photo into a CLIP vector (512 numbers)."""
    path = Path(path)
    # Include size and modified time in the key: if the file is replaced,
    # the key changes and we analyse the new picture instead of reusing
    # the old one's vector.
    stat = path.stat()
    key = (path, stat.st_size, stat.st_mtime_ns)
    if key not in _image_cache:
        with Image.open(path) as image:
            vector = get_model().encode(image.convert("RGB"))
        _image_cache[key] = vector.tolist()
    return _image_cache[key]


def embed_text(text):
    """Turn text into a CLIP vector, in the same space as embed_image.

    Note: this is NOT the same as embeddings.embed(). That model has its own,
    different meaning-space, and its vectors can't be compared with CLIP's.
    """
    if text not in _text_cache:
        _text_cache[text] = get_model().encode(text).tolist()
    return _text_cache[text]


_text_cache = {}  # category prompts are re-used for every photo


def softmax(scores):
    """Turn any list of scores into probabilities that add up to 1."""
    biggest = max(scores)
    exps = [math.exp(s - biggest) for s in scores]  # subtracting avoids huge numbers
    total = sum(exps)
    return [e / total for e in exps]


def category_prompts(extra_categories=()):
    """The built-in category descriptions, plus any categories the user created.

    A user's category is described as "a photo of <category>". CLIP can
    recognise it from that description alone, with no training examples:
    this is called zero-shot learning.
    """
    prompts = dict(CATEGORY_PROMPTS)
    for category in extra_categories:
        prompts.setdefault(category, f"a photo of {category}")
    return prompts


def classify_photo(path, extra_categories=()):
    """Return (category, probability) for one photo."""
    return classify_vector(embed_image(path), extra_categories)


def classify_vector(image_vector, extra_categories=()):
    """Return (category, probability) for any CLIP image vector.

    Shared by photos and videos: a video is turned into one vector first.
    """
    prompts = category_prompts(extra_categories)
    categories = list(prompts)
    similarities = [
        cosine_similarity(image_vector, embed_text(prompts[c])) for c in categories
    ]
    probabilities = softmax([s * SCALE for s in similarities])
    best = max(range(len(categories)), key=lambda i: probabilities[i])
    return categories[best], probabilities[best]


def search_photos(query, paths, top=5):
    """Rank photos by how well they match a plain-language search."""
    query_vector = embed_text(query)
    scored = [(cosine_similarity(query_vector, embed_image(p)), Path(p)) for p in paths]
    scored.sort(reverse=True)
    return scored[:top]


def main():
    if len(sys.argv) < 2:
        print('Usage: python -m mypocketai.vision "your search" [FOLDER]')
        return
    query = sys.argv[1]
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else PHOTOS_FOLDER
    paths = find_photos(folder) if folder.exists() else []
    if not paths:
        print(f"No photos found in {folder}")
        return

    print("Loading CLIP (first time downloads about 600 MB)...")
    get_model()

    print(f"\nEvery photo, sorted into a category:\n")
    for path in paths:
        category, probability = classify_photo(path)
        note = "" if probability >= CONFIDENCE_THRESHOLD else "   <- not sure, would ask"
        print(f"  {path.name:30} {category:7} {probability:4.0%}{note}")

    print(f"\nBest matches for {query!r}:\n")
    for score, path in search_photos(query, paths):
        print(f"  {score:.2f}  {path.name}")


if __name__ == "__main__":
    main()
