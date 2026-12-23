# Tests for the web interface, using Flask's built-in test client:
# it sends pretend requests straight to the app, no browser needed.

import pytest
from PIL import Image, ImageDraw, ImageFont

from mypocketai import auth, gallery
from mypocketai.web import app, configure
from tests.test_speech import make_video_with_speech
from tests.test_videos import make_video

PASSWORD = "correct horse battery"


def word_image(path, word):
    image = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(image).text((20, 110), word, fill="black", font=ImageFont.load_default(size=60))
    image.save(path)


@pytest.fixture
def anonymous(tmp_path, monkeypatch):
    """A test client that has NOT logged in, with temporary photos, index and password."""
    folder = tmp_path / "photos"
    folder.mkdir()
    word_image(folder / "pizza.png", "PIZZA")
    word_image(folder / "dog.png", "DOG")
    make_video(folder / "makeup.mp4", ["LIPSTICK"] * 4)
    (tmp_path / "secret.txt").write_text("not part of the gallery")
    monkeypatch.setattr(gallery, "PHOTOS_FOLDER", folder)
    monkeypatch.setattr(gallery, "INDEX_FILE", tmp_path / "index.json")
    monkeypatch.setattr(auth, "AUTH_FILE", tmp_path / "auth.json")
    auth.reset_lockout()
    auth.set_password(PASSWORD)
    configure()
    yield app.test_client()
    auth.reset_lockout()


@pytest.fixture
def client(anonymous):
    """A test client that has logged in."""
    anonymous.post("/login", data={"password": PASSWORD})
    return anonymous


def scan(client):
    return client.post("/api/scan", json={})


# --- login ---

def test_page_redirects_to_login_when_logged_out(anonymous):
    response = anonymous.get("/")
    assert response.status_code == 302  # 302 = "go somewhere else"
    assert response.headers["Location"].endswith("/login")


def test_api_and_files_refuse_when_logged_out(anonymous):
    assert anonymous.get("/api/gallery").status_code == 401
    assert anonymous.post("/api/scan", json={}).status_code == 401
    assert anonymous.get("/media/pizza.png").status_code == 302
    assert anonymous.get("/thumb/pizza.png").status_code == 302


def test_login_page_is_public(anonymous):
    assert anonymous.get("/login").status_code == 200


def test_wrong_password_is_refused(anonymous):
    response = anonymous.post("/login", data={"password": "nope"})
    assert response.status_code == 401
    assert b"Wrong password" in response.data
    assert anonymous.get("/api/gallery").status_code == 401


def test_right_password_logs_in(anonymous):
    response = anonymous.post("/login", data={"password": PASSWORD})
    assert response.status_code == 302
    assert anonymous.get("/api/gallery").status_code == 200


def test_logout(client):
    assert client.post("/logout", json={}).status_code == 200
    assert client.get("/api/gallery").status_code == 401


def test_lockout_after_too_many_wrong_passwords(anonymous):
    for _ in range(auth.MAX_FAILURES):
        anonymous.post("/login", data={"password": "guess"})
    # Now even the right password is refused for a while
    response = anonymous.post("/login", data={"password": PASSWORD})
    assert response.status_code == 401
    assert b"Too many wrong attempts" in response.data


def test_password_is_stored_as_a_hash_not_plain_text(anonymous):
    saved = auth.AUTH_FILE.read_text(encoding="utf-8")
    assert PASSWORD not in saved
    assert "scrypt" in saved


def test_short_password_is_rejected(anonymous):
    with pytest.raises(ValueError):
        auth.set_password("short")


def test_changing_password_logs_out_other_devices(client):
    auth.set_password("a brand new password")
    configure()  # the server reloads the new secret
    assert client.get("/api/gallery").status_code == 401


# --- the gallery page and API (logged in) ---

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
