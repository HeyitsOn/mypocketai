# MyPocketAI - hearing what is said in videos (speech-to-text)
#
# Uses Whisper (by OpenAI), a speech recognition model, running locally
# through the `transformers` library. Like our other models, it is
# downloaded once (about 290 MB) and then runs offline: recordings never
# leave this computer (see PRIVACY.md).
#
# Steps:
#   1. PyAV pulls the soundtrack out of the video and converts it to the
#      format Whisper expects: 16,000 samples per second, mono.
#   2. Whisper turns the sound into text, in short timed segments.
#   3. To search, we compare the search's MEANING with each segment's
#      meaning, using the text model from Phase 3 (embeddings.embed).
#
# Run with:  python -m mypocketai.speech VIDEO_FILE

import hashlib
import sys

import av
import numpy as np

from mypocketai.embeddings import embed
from mypocketai.similarity import cosine_similarity

MODEL_NAME = "openai/whisper-base"
SAMPLE_RATE = 16000  # what Whisper was trained on

# A spoken segment must be at least this similar in meaning to a search
# to count as a match (same scale as the Phase 3 text classifier).
SPEECH_THRESHOLD = 0.35

_pipeline = None
_transcript_cache = {}  # audio fingerprint -> segments (in memory only)


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from transformers import pipeline  # imported here: it's slow to load
        _pipeline = pipeline("automatic-speech-recognition", model=MODEL_NAME)
    return _pipeline


def load_audio(path):
    """A video's soundtrack as 16 kHz mono numbers, or None if it has no sound."""
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        pieces = []
        for frame in container.decode(audio=0):
            for converted in resampler.resample(frame):
                pieces.append(converted.to_ndarray().reshape(-1))
        for converted in resampler.resample(None):  # flush what's left
            pieces.append(converted.to_ndarray().reshape(-1))
    if not pieces:
        return None
    return np.concatenate(pieces)


def transcribe(path):
    """What is said in a video, as timed segments.

    Returns a list like [{"start": 2.0, "end": 5.0, "text": "..."}],
    or an empty list if the video has no sound or nobody speaks.
    """
    audio = load_audio(path)
    if audio is None or len(audio) == 0:
        return []

    # Transcribing is slow, so remember results by a fingerprint of the
    # SOUND itself: the same audio (in a copied, renamed or re-saved video)
    # is never transcribed twice. Kept in memory only, never on disk.
    key = hashlib.sha256(audio.tobytes()).hexdigest()
    if key not in _transcript_cache:
        _transcript_cache[key] = _run_whisper(audio)
    return [dict(segment) for segment in _transcript_cache[key]]  # copies, so callers can't change the cache


def _run_whisper(audio):
    """Send 16 kHz audio through Whisper and tidy up the timed segments."""
    result = get_pipeline()(
        {"raw": audio, "sampling_rate": SAMPLE_RATE},
        return_timestamps=True,
        chunk_length_s=30,  # long videos are handled 30 seconds at a time
        generate_kwargs={"task": "transcribe"},
    )
    segments = []
    for chunk in result.get("chunks", []):
        start, end = chunk["timestamp"]
        text = chunk["text"].strip()
        if text:
            segments.append({"start": start or 0.0, "end": end, "text": text})
    return segments


def best_spoken_match(query_vector, segments):
    """The segment whose meaning best matches a search: (similarity, segment), or None."""
    if not segments:
        return None
    return max(
        ((cosine_similarity(query_vector, embed(s["text"])), s) for s in segments),
        key=lambda pair: pair[0],
    )


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m mypocketai.speech VIDEO_FILE")
        return
    print("Listening (the first run downloads Whisper, about 290 MB)...")
    segments = transcribe(sys.argv[1])
    if not segments:
        print("No speech found.")
    for s in segments:
        print(f"  [{s['start']:5.1f}s] {s['text']}")


if __name__ == "__main__":
    main()
