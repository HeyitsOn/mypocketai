# These tests generate small fake videos (big words on a white
# background), so no real personal videos are ever needed.

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from mypocketai import vision
from mypocketai.videos import (
    analyse_video, average, best_moment, classify_video, find_videos, format_time, sample_frames,
)

FPS = 10


def word_frame(word):
    """One video frame showing a word, as OpenCV expects it (BGR colours)."""
    image = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(image).text((20, 110), word, fill="black", font=ImageFont.load_default(size=60))
    return np.array(image)[:, :, ::-1]  # RGB -> BGR


def make_video(path, words_per_second):
    """A video showing each word for one second, e.g. ["PIZZA", "DOG"] = 2 seconds."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (400, 300))
    for word in words_per_second:
        frame = word_frame(word)
        for _ in range(FPS):
            writer.write(frame)
    writer.release()
    return path


def test_finds_videos_and_ignores_photos(tmp_path):
    make_video(tmp_path / "clip.mp4", ["DOG"])
    Image.new("RGB", (10, 10)).save(tmp_path / "photo.jpg")
    assert [p.name for p in find_videos(tmp_path)] == ["clip.mp4"]


def test_samples_frames_spread_through_video(tmp_path):
    path = make_video(tmp_path / "v.mp4", ["DOG"] * 8)  # 8 seconds
    frames = sample_frames(path, count=4)
    assert [round(seconds) for seconds, _image in frames] == [1, 3, 5, 7]


def test_frames_have_correct_colours(tmp_path):
    # A pure red video must come out red, not blue (the BGR/RGB swap)
    path = tmp_path / "red.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 64))
    red_in_bgr = np.zeros((64, 64, 3), dtype=np.uint8)
    red_in_bgr[:, :] = (0, 0, 255)
    for _ in range(FPS):
        writer.write(red_in_bgr)
    writer.release()

    _seconds, image = sample_frames(path, count=1)[0]
    red, green, blue = image.getpixel((32, 32))
    assert red > 200 and blue < 50


def test_unreadable_video_raises_clear_error(tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_text("not a video")
    with pytest.raises(ValueError):
        sample_frames(broken)


def test_average_of_vectors():
    assert average([[1.0, 2.0], [3.0, 6.0]]) == [2.0, 4.0]


def test_format_time():
    assert format_time(75.4) == "1:15"


def test_classifies_video(tmp_path):
    frames = analyse_video(make_video(tmp_path / "v.mp4", ["LIPSTICK"] * 4))
    category, _probability = classify_video(frames)
    assert category == "beauty"


def test_search_finds_the_right_moment(tmp_path):
    # 4 seconds of pizza, then 4 seconds of a dog
    frames = analyse_video(make_video(tmp_path / "v.mp4", ["PIZZA"] * 4 + ["DOG"] * 4))
    _similarity, seconds = best_moment(vision.embed_text("a puppy"), frames)
    assert seconds >= 4  # the dog part
