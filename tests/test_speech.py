# These tests use Whisper, so the first run is slow (it loads the model).
#
# The speech clip in tests/fixtures was made with the Windows built-in
# text-to-speech voice: it is synthetic, not anyone's real recording.

import wave
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from mypocketai.embeddings import embed
from mypocketai.speech import SPEECH_THRESHOLD, best_spoken_match, load_audio, transcribe

SPEECH_WAV = Path(__file__).parent / "fixtures" / "eyeliner_speech.wav"
# The clip says: "Hello everyone. Today I will show you how to apply
# eyeliner. First, start at the inner corner of your eye."


def make_video_with_speech(path, wav=SPEECH_WAV):
    """A plain white video with the test speech clip as its soundtrack."""
    with wave.open(str(wav)) as clip:
        rate = clip.getframerate()
        samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype=np.int16)

    with av.open(str(path), "w") as out:
        video = out.add_stream("mpeg4", rate=10)
        video.codec_context.width, video.codec_context.height = 320, 240
        video.codec_context.pix_fmt = "yuv420p"
        audio = out.add_stream("aac", rate=rate)
        audio.codec_context.layout = "mono"

        white = np.full((240, 320, 3), 255, np.uint8)
        for _ in range(int(len(samples) / rate * 10)):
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
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(10):
        writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()
    return path


@pytest.fixture(scope="module")
def segments(tmp_path_factory):
    """Transcribe the test video once and share it between tests (it's slow)."""
    video = make_video_with_speech(tmp_path_factory.mktemp("speech") / "talk.mp4")
    return transcribe(video)


def test_audio_is_read_at_16khz(tmp_path):
    audio = load_audio(make_video_with_speech(tmp_path / "talk.mp4"))
    assert 8.0 < len(audio) / 16000 < 9.5  # the clip is about 8.7 seconds


def test_silent_video_has_no_audio_and_no_speech(tmp_path):
    video = make_silent_video(tmp_path / "silent.mp4")
    assert load_audio(video) is None
    assert transcribe(video) == []


def test_transcribes_what_is_said(segments):
    text = " ".join(s["text"] for s in segments).lower()
    assert "eyeliner" in text
    assert "corner of your eye" in text


def test_segments_have_increasing_timestamps(segments):
    starts = [s["start"] for s in segments]
    assert len(starts) >= 2
    assert starts == sorted(starts)


def test_finds_spoken_meaning_without_exact_words(segments):
    # "eye makeup" is never said, but "apply eyeliner" means something similar
    similarity, segment = best_spoken_match(embed("a tutorial on eye makeup"), segments)
    assert similarity >= SPEECH_THRESHOLD
    assert "eyeliner" in segment["text"].lower()


def test_unrelated_search_does_not_match(segments):
    similarity, _segment = best_spoken_match(embed("renewing my car insurance"), segments)
    assert similarity < SPEECH_THRESHOLD


def test_no_segments_means_no_match():
    assert best_spoken_match(embed("anything"), []) is None
