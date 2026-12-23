# MyPocketAI - local web interface
#
# Two halves, like most apps:
#   BACKEND  (this file): a small web server with an API. The page asks it
#            for data, and it answers in JSON.
#   FRONTEND (templates/index.html): the page you see in your browser.
#
# Privacy and safety (see PRIVACY.md):
#   - The server only listens on 127.0.0.1 ("this computer"), so nothing
#     else on your network, and nothing on the internet, can reach it.
#   - It only serves files that are in the gallery index, so it can't be
#     tricked into handing out any other file on the computer.
#   - Changes (scan, fix) only accept JSON requests. Browsers won't let
#     another website send JSON to this server, so a malicious page you
#     happen to visit can't change your gallery behind your back.
#   - Every page, API call and file needs a password login (see auth.py).
#   - It runs on Waitress, a proper web server, rather than Flask's
#     built-in one, which is only meant for development.
#
# Run with:
#   python -m mypocketai.web set-password   (once, to choose a password)
#   python -m mypocketai.web                then open http://127.0.0.1:5000

import argparse
import getpass
import io
import webbrowser

from flask import (
    Flask, abort, jsonify, redirect, render_template, request, send_file, session, url_for,
)
from PIL import Image

from mypocketai import auth, gallery
from mypocketai.videos import format_time, sample_frames

HOST = "127.0.0.1"
PORT = 5000
THUMBNAIL_SIZE = (320, 320)

app = Flask(__name__)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,   # page scripts can't read the login cookie
    SESSION_COOKIE_SAMESITE="Lax",  # other websites can't send it along
)


def configure():
    """Load the secret that signs login cookies. Call before serving."""
    app.secret_key = auth.secret_key()


# ---------- login ----------

PUBLIC_ENDPOINTS = {"login"}


@app.before_request
def require_login():
    """Runs before every request: anyone not logged in is stopped here."""
    if request.endpoint in PUBLIC_ENDPOINTS or session.get("logged_in"):
        return None
    if request.path.startswith("/api/"):
        return jsonify({"error": "login required"}), 401  # 401 = "Unauthorized"
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        if auth.check_password(request.form.get("password", "")):
            session.clear()
            session["logged_in"] = True
            return redirect(url_for("home"))
        locked = auth.seconds_locked()
        error = (
            f"Too many wrong attempts. Try again in {locked // 60 + 1} minutes."
            if locked else "Wrong password."
        )
    return render_template("login.html", error=error), (401 if error else 200)


@app.post("/logout")
def logout():
    require_json()
    session.clear()
    return jsonify({"logged_out": True})


# ---------- helpers ----------

def indexed_path(name):
    """The real file for an indexed photo/video, or a 404 if it isn't indexed."""
    if name not in gallery.load_index():
        abort(404)
    path = (gallery.PHOTOS_FOLDER / name).resolve()
    if not path.is_relative_to(gallery.PHOTOS_FOLDER.resolve()) or not path.is_file():
        abort(404)
    return path


def require_json():
    """Reject changes that don't come as JSON (see the safety note above)."""
    if not request.is_json:
        abort(415)  # 415 = "Unsupported Media Type"
    return request.get_json()


def describe(name, entry):
    """The parts of an index entry the page needs (not the big vectors)."""
    return {
        "name": name,
        "kind": entry.get("kind", "photo"),
        "category": entry["category"],
        "confidence": entry["confidence"],
        "corrected": entry["corrected"],
        "unsure": not gallery.is_sure(entry),
        "decided_by": entry.get("decided_by", "picture"),
    }


# ---------- the page ----------

@app.get("/")
def home():
    return render_template("index.html")


# ---------- the API (JSON in, JSON out) ----------

@app.get("/api/gallery")
def api_gallery():
    index = gallery.load_index()
    groups = gallery.by_category(index)
    return jsonify({
        category: [describe(name, index[name]) for name in names]
        for category, names in groups.items()
    })


@app.post("/api/scan")
def api_scan():
    require_json()
    index, analysed, removed = gallery.scan()
    return jsonify({"total": len(index), "analysed": analysed, "removed": removed})


@app.get("/api/search")
def api_search():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify([])
    index = gallery.load_index()
    results = []
    for score, name, seconds in gallery.search(index, query, top=12):
        item = describe(name, index[name])
        item["score"] = round(score, 3)
        item["seconds"] = seconds
        item["moment"] = format_time(seconds) if seconds is not None else None
        results.append(item)
    return jsonify(results)


@app.get("/api/heard")
def api_heard():
    """Videos where something matching the search is SAID."""
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify([])
    index = gallery.load_index()
    return jsonify([
        {
            "name": name,
            "score": round(score, 3),
            "seconds": seconds,
            "moment": format_time(seconds),
            "text": text,
        }
        for score, name, seconds, text in gallery.search_speech(index, query)
    ])


@app.post("/api/fix")
def api_fix():
    data = require_json()
    name = data.get("name", "")
    category = data.get("category", "").strip()
    if not category:
        abort(400)  # 400 = "Bad Request"
    moved = gallery.correct(name, category)
    if moved is None:
        abort(404)  # 404 = "Not Found"
    return jsonify({"name": name, "category": category.lower(), "moved": moved})


# ---------- files ----------

@app.get("/media/<path:name>")
def media(name):
    """The original photo or video, full size (read-only)."""
    return send_file(indexed_path(name))


@app.get("/thumb/<path:name>")
def thumbnail(name):
    """A small preview, made in memory and never saved to disk."""
    path = indexed_path(name)
    if gallery.load_index()[name].get("kind") == "video":
        image = sample_frames(path, count=1)[0][1]
    else:
        with Image.open(path) as original:
            image = original.convert("RGB")
    image.thumbnail(THUMBNAIL_SIZE)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80)
    buffer.seek(0)
    return send_file(buffer, mimetype="image/jpeg")


def choose_password():
    """Ask for a new password twice, without showing it on screen."""
    print(f"Choose a password for MyPocketAI (at least {auth.MIN_PASSWORD_LENGTH} characters).")
    print("Nothing appears while you type: that's normal.")
    while True:
        first = getpass.getpass("New password: ")
        if first != getpass.getpass("Type it again: "):
            print("They didn't match. Try again.\n")
            continue
        try:
            auth.set_password(first)
        except ValueError as error:
            print(f"{error} Try again.\n")
            continue
        print("Password saved. Any devices that were logged in will need to log in again.")
        return


def serve():
    if not auth.is_configured():
        print("No password set yet. Run this first:")
        print("    python -m mypocketai.web set-password")
        return
    from waitress import serve as waitress_serve  # the proper web server

    configure()
    url = f"http://{HOST}:{PORT}"
    print(f"MyPocketAI is running at {url}  (press Ctrl+C to stop)")
    webbrowser.open(url)
    waitress_serve(app, host=HOST, port=PORT)


def main():
    parser = argparse.ArgumentParser(prog="python -m mypocketai.web")
    parser.add_argument("command", nargs="?", choices=["serve", "set-password"], default="serve")
    if parser.parse_args().command == "set-password":
        choose_password()
    else:
        serve()


if __name__ == "__main__":
    main()
