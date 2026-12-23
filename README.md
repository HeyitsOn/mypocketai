# MyPocketAI

An adaptive, privacy-first AI assistant that organises phone galleries using natural-language prompts.

## Status
Version 0.3: classifies descriptions by meaning using a local AI model (Phase 3),
learns from user corrections, and asks when it is unsure.

## Getting started
```
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m mypocketai.web set-password   # once: choose the web page password
python -m mypocketai.web      # open the gallery in your browser
python -m mypocketai          # text-only app (describe and classify)
python -m pytest              # run the tests
python -m mypocketai.compare  # keyword vs AI classifier
```

## Privacy
All processing happens on this computer. The AI model is downloaded once and
then runs offline. User corrections are saved in `data/`, which Git ignores.

## Project layout
- `mypocketai/`: application code (the Python package)
- `tests/`: automated tests
