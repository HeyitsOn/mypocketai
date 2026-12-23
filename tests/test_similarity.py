import pytest

from mypocketai.similarity import cosine_similarity, dot_product, magnitude


def test_dot_product():
    assert dot_product([1, 2], [3, 4]) == 11


def test_magnitude():
    assert magnitude([3, 4]) == 5  # the classic 3-4-5 triangle


def test_identical_vectors_are_fully_similar():
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_length_does_not_matter_only_direction():
    assert cosine_similarity([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)


def test_unrelated_vectors_score_zero():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_opposite_vectors_score_minus_one():
    assert cosine_similarity([1, 2], [-1, -2]) == pytest.approx(-1.0)


def test_zero_vector_scores_zero():
    assert cosine_similarity([0, 0], [1, 1]) == 0.0


def test_different_lengths_are_rejected():
    with pytest.raises(ValueError):
        cosine_similarity([1, 2], [1, 2, 3])
