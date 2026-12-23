# These tests load the real AI model, so they take a few seconds.

from mypocketai.embeddings import embed
from mypocketai.similarity import cosine_similarity


def test_embedding_has_384_numbers():
    assert len(embed("Makeup tutorial")) == 384


def test_same_text_gives_same_embedding():
    assert cosine_similarity(embed("Pasta recipe"), embed("Pasta recipe")) > 0.99


def test_similar_meaning_scores_higher_than_unrelated():
    query = embed("Smoky eye tutorial")
    related = cosine_similarity(query, embed("Makeup tutorial"))
    unrelated = cosine_similarity(query, embed("Pasta recipe with garlic"))
    assert related > unrelated


def test_meaning_matches_without_shared_words():
    # The two pet sentences share no words at all, but mean similar things
    query = embed("A sleepy kitten")
    pet = cosine_similarity(query, embed("My cat napping"))
    travel = cosine_similarity(query, embed("Boarding a flight at the airport"))
    assert pet > travel
