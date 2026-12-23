# Shared helpers that build FAKE test media, so tests never need real
# personal photos, videos or recordings.
#
#   word_image   - a picture showing a word in big letters (CLIP can read it)
#   make_video   - a video showing a sequence of words, one per second
#   make_video_with_speech - a white video with a synthetic voice talking
#   make_silent_video      - a short black video with no soundtrack

import wave
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 10

# Made with the Windows built-in text-to-speech voice: synthetic, not
# anyone's real recording. It says: "Hello everyone. Today I will show you
# how to apply eyeliner. First, start at the inner corner of your eye."
SPEECH_WAV = Path(__file__).parent / "fixtures" / "eyeliner_speech.wav"


def _draw_word(word):
    image = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(image).text((20, 110), word, fill="black", font=ImageFont.load_default(size=60))
    return image


def word_image(path, word):
    """Save a picture showing `word` in big black letters."""
    _draw_word(word).save(path)
    return path


def make_video(path, words_per_second):
    """A video showing each word for one second, e.g. ["PIZZA", "DOG"] = 2 seconds."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (400, 300))
    for word in words_per_second:
        frame = np.array(_draw_word(word))[:, :, ::-1]  # RGB -> BGR, as OpenCV expects
        for _ in range(FPS):
            writer.write(frame)
    writer.release()
    return path


def make_video_with_speech(path, wav=SPEECH_WAV):
    """A plain white video with the test speech clip as its soundtrack."""
    with wave.open(str(wav)) as clip:
        rate = clip.getframerate()
        samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype=np.int16)

    with av.open(str(path), "w") as out:
        video = out.add_stream("mpeg4", rate=FPS)
        video.codec_context.width, video.codec_context.height = 320, 240
        video.codec_context.pix_fmt = "yuv420p"
        audio = out.add_stream("aac", rate=rate)
        audio.codec_context.layout = "mono"

        white = np.full((240, 320, 3), 255, np.uint8)
        for _ in range(int(len(samples) / rate * FPS)):
            for packet in video.encode(av.VideoFrame.from_ndarray(white, format="rgb24")):
                out.mux(packet)
        for start in range(0, len(samples), 1024):
            frame = av.AudioFrame.from_ndarray(
                samples[start:start + 1024].reshape(1, -1), format="s16", layout="mono"
            )
            frame.sample_rate = rate
            for packet in audio.encode(frame):
                out.mux(packet)
        for stream in (video, audio):
            for packet in stream.encode():
                out.mux(packet)
    return path


def make_silent_video(path):
    """A one-second black video with no soundtrack at all."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 64))
    for _ in range(FPS):
        writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()
    return path
