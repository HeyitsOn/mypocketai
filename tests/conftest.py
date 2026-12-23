import pytest

from mypocketai import learning


@pytest.fixture(autouse=True)
def isolated_corrections(tmp_path, monkeypatch):
    """Run every test with an empty corrections log and a throwaway file.

    This stops tests from affecting each other, and stops them from
    reading or overwriting the user's real data/corrections.json.
    """
    monkeypatch.setattr(learning, "CORRECTIONS_FILE", tmp_path / "corrections.json")
    learning.corrections.clear()
    yield
    learning.corrections.clear()
