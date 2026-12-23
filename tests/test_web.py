# Tests for the web interface, using Flask's built-in test client:
# it sends pretend requests straight to the app, no browser needed.

import pytest
from PIL import Image, ImageDraw, ImageFont

from mypocketai import gallery
from mypocketai.web import app
from tests.test_speech import make_video_with_speech
from tests.test_videos import make_video


def word_image(path, word):
    image = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(image).text((20, 110), word, fill="black", font=ImageFont.load_default(size=60))
    image.save(path)


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A test client with a temporary photo folder and index."""
    folder = tmp_path / "photos"
    folder.mkdir()
    word_image(folder / "pizza.png", "PIZZA")
    word_image(folder / "dog.png", "DOG")
    make_video(folder / "makeup.mp4", ["LIPSTICK"] * 4)
    (tmp_path / "secret.txt").write_text("not part of the gallery")
    monkeypatch.setattr(gallery, "PHOTOS_FOLDER", folder)
    monkeypatch.setattr(gallery, "INDEX_FILE", tmp_path / "index.json")
    return app.test_client()


def scan(client):
    return client.post("/api/scan", json={})


def test_home_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"MyPocketAI" in response.data


def test_scan_then_gallery_groups_by_category(client):
    assert scan(client).get_json()["analysed"] == 3
    groups = client.get("/api/gallery").get_json()
    assert [item["name"] for item in groups["food"]] == ["pizza.png"]
    assert groups["beauty"][0]["kind"] == "video"


def test_gallery_does_not_send_vectors(client):
    scan(client)
    item = client.get("/api/gallery").get_json()["pets"][0]
    assert "embedding" not in item and "frames" not in item


def test_search(client):
    scan(client)
    results = client.get("/api/search?q=a puppy").get_json()
    assert results[0]["name"] == "dog.png"


def test_search_reports_video_moment(client):
    scan(client)
    results = client.get("/api/search?q=lipstick").get_json()
    assert results[0]["name"] == "makeup.mp4"
    assert results[0]["moment"] is not None


def test_heard_finds_spoken_words(client, tmp_path):
    make_video_with_speech(gallery.PHOTOS_FOLDER / "tutorial.mp4")
    scan(client)
    results = client.get("/api/heard?q=how to put on eye makeup").get_json()
    assert results[0]["name"] == "tutorial.mp4"
    assert "eyeliner" in results[0]["text"].lower()
    assert results[0]["moment"] is not None


def test_heard_with_empty_query(client):
    assert client.get("/api/heard?q=").get_json() == []


def test_fix_changes_category(client):
    scan(client)
    response = client.post("/api/fix", json={"name": "dog.png", "category": "Family"})
    assert response.status_code == 200
    assert isinstance(response.get_json()["moved"], list)
    groups = client.get("/api/gallery").get_json()
    assert groups["family"][0]["corrected"] is True


def test_fix_unknown_photo_is_404(client):
    scan(client)
    response = client.post("/api/fix", json={"name": "nope.png", "category": "food"})
    assert response.status_code == 404


def test_changes_must_be_json(client):
    # A form post (what another website could send) is refused
    scan(client)
    response = client.post("/api/fix", data={"name": "dog.png", "category": "food"})
    assert response.status_code == 415


def test_thumbnails_for_photo_and_video(client):
    scan(client)
    for name in ["pizza.png", "makeup.mp4"]:
        response = client.get(f"/thumb/{name}")
        assert response.status_code == 200
        assert response.mimetype == "image/jpeg"


def test_only_indexed_files_are_served(client):
    scan(client)
    assert client.get("/media/pizza.png").status_code == 200
    assert client.get("/media/../secret.txt").status_code == 404
    assert client.get("/media/..%2Fsecret.txt").status_code == 404
    assert client.get("/media/..%2Findex.json").status_code == 404
