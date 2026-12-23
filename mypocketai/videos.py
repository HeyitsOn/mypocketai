# MyPocketAI - understanding videos
#
# A video is just a long series of photos (frames), often 30 per second.
# Analysing every frame would be very slow, so we SAMPLE a few frames
# spread evenly through the video and analyse those with CLIP.
#
#   - To CATEGORISE a video, we average its frames' vectors into one
#     vector that represents the whole video.
#   - To SEARCH, we compare the search with every sampled frame and keep
#     the best one, which also tells us WHEN in the video the match is.
#
# Limitation: we only look at pictures. We don't hear what is said, so
# "someone EXPLAINS how to apply makeup" is judged on what is shown.
#
# Run with:  python -m mypocketai.videos "your search"          (searches data/photos)
#       or:  python -m mypocketai.videos "your search" FOLDER

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
from PIL import Image

from mypocketai import vision
from mypocketai.photos import PHOTOS_FOLDER
from mypocketai.similarity import cosine_similarity

VIDEO_EXTENSIONS = {".mp4", ".mov", ".3gp", ".mkv", ".avi"}
FRAMES_PER_VIDEO = 8


@dataclass
class Frame:
    seconds: float      # where in the video this frame is
    vector: list        # its CLIP vector


def find_videos(folder):
    """Every video file in a folder and its subfolders, sorted by name."""
    return sorted(
        path for path in Path(folder).rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def sample_frames(path, count=FRAMES_PER_VIDEO):
    """Take `count` frames spread evenly through a video.

    Returns a list of (seconds, PIL image).
    """
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError(f"Can't open video: {Path(path).name}")
    try:
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv2.CAP_PROP_FPS) or 30
        frames = []
        for i in range(count):
            # The middle of each of `count` equal slices: avoids the very
            # first and last frames, which are often black or blurry.
            position = int(total * (i + 0.5) / count)
            video.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, pixels = video.read()
            if not ok:
                continue
            # OpenCV stores colours as Blue-Green-Red; everything else
            # (Pillow, CLIP) expects Red-Green-Blue, so we swap them.
            rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
            frames.append((position / fps, Image.fromarray(rgb)))
        return frames
    finally:
        video.release()


def analyse_video(path):
    """CLIP vectors for a video's sampled frames."""
    model = vision.get_model()
    return [
        Frame(seconds, model.encode(image).tolist())
        for seconds, image in sample_frames(path)
    ]


def average(vectors):
    """The average of several vectors: one vector that represents them all."""
    # strict=True: vectors of different lengths are a bug, so fail loudly
    return [sum(values) / len(vectors) for values in zip(*vectors, strict=True)]


def classify_video(frames, extra_categories=()):
    """Return (category, probability) for a video, from its analysed frames."""
    return vision.classify_vector(average([f.vector for f in frames]), extra_categories)


def best_moment(query_vector, frames):
    """The frame that best matches a search: returns (similarity, seconds)."""
    return max((cosine_similarity(query_vector, f.vector), f.seconds) for f in frames)


def format_time(seconds):
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def main():
    if len(sys.argv) < 2:
        print('Usage: python -m mypocketai.videos "your search" [FOLDER]')
        return
    query = sys.argv[1]
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else PHOTOS_FOLDER
    paths = find_videos(folder) if folder.exists() else []
    if not paths:
        print(f"No videos found in {folder}")
        return

    print(f"Analysing {len(paths)} videos ({FRAMES_PER_VIDEO} frames each)...\n")
    analysed = {}
    for path in paths:
        try:
            analysed[path] = analyse_video(path)
        except ValueError as error:
            print(f"  Skipped: {error}")

    print("Every video, sorted into a category:\n")
    for path, frames in analysed.items():
        category, probability = classify_video(frames)
        print(f"  {path.name:30} {category:7} {probability:4.0%}")

    print(f"\nBest matches for {query!r}:\n")
    query_vector = vision.embed_text(query)
    results = sorted(
        ((*best_moment(query_vector, frames), path) for path, frames in analysed.items()),
        reverse=True,
    )
    for similarity, seconds, path in results[:5]:
        print(f"  {similarity:.2f}  {path.name}  (best moment at {format_time(seconds)})")


if __name__ == "__main__":
    main()
