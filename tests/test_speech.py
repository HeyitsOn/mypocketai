# These tests use Whisper, so the first run is slow (it loads the model).
# The test voice is synthetic: see SPEECH_WAV in helpers.py.

import pytest

from mypocketai.embeddings import embed
from mypocketai.speech import SPEECH_THRESHOLD, best_spoken_match, load_audio, transcribe
from tests.helpers import make_silent_video, make_video_with_speech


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
