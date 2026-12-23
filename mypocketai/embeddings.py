# MyPocketAI - turning text into meaning-vectors (embeddings)
#
# Uses a small pre-trained model, all-MiniLM-L6-v2, which turns any
# sentence into 384 numbers. It runs entirely on this computer: the model
# is downloaded once (about 90 MB), and after that no text is sent anywhere.

from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Loading the model takes a few seconds, so we do it once, the first time
# it is needed, and then reuse it. This is called "lazy loading".
_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


# Remember embeddings we've already worked out, so the same text is never
# sent through the model twice. Kept in memory only: it is never written
# to disk, because these texts describe the user's personal photos.
_cache = {}


def embed(text):
    """Turn one piece of text into a list of 384 numbers."""
    if text not in _cache:
        vector = get_model().encode(text)
        _cache[text] = vector.tolist()  # numpy array -> plain Python list
    return _cache[text]


if __name__ == "__main__":
    from mypocketai.similarity import cosine_similarity

    query = "Smoky eye tutorial"
    examples = [
        "Makeup tutorial",
        "Applying lipstick",
        "Pasta recipe with garlic",
        "My puppy playing in the park",
        "Hiking up a mountain",
    ]

    query_vector = embed(query)
    print(f"{query!r} became {len(query_vector)} numbers. The first five:")
    print("  ", [round(n, 3) for n in query_vector[:5]])
    print(f"\nHow similar is {query!r} to each example?\n")
    for text in examples:
        score = cosine_similarity(query_vector, embed(text))
        print(f"  {text:32} {score:.2f}")
