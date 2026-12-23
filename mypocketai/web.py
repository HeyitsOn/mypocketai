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
#
# Run with:  python -m mypocketai.web     then open http://127.0.0.1:5000

import io
import webbrowser

from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image

from mypocketai import gallery, vision
from mypocketai.videos import format_time, sample_frames

HOST = "127.0.0.1"
PORT = 5000
THUMBNAIL_SIZE = (320, 320)

app = Flask(__name__)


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
        "unsure": not entry["corrected"] and entry["confidence"] < vision.CONFIDENCE_THRESHOLD,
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


def main():
    url = f"http://{HOST}:{PORT}"
    print(f"MyPocketAI is running at {url}  (press Ctrl+C to stop)")
    webbrowser.open(url)
    app.run(host=HOST, port=PORT, debug=False)


if __name__ == "__main__":
    main()
