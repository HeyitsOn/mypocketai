# MyPocketAI privacy rules

Photos and videos are some of the most personal data a person has. They can
show faces, children, homes, documents, and, through GPS metadata, exactly
where someone lives. These rules apply to every feature, on every platform.

## 1. Everything stays on the device
- All AI processing (classification, embeddings, image recognition) runs on
  the user's own device.
- No photo, video, description or correction is sent to any server or
  external AI service unless the user explicitly agrees, each time, and is
  told exactly what will be sent and where.
- AI models are downloaded once; after that the app works offline.

## 2. Never touch the originals
- The app only **reads** photos and videos. It never edits, moves, renames
  or deletes the user's original files.
- "Organising" means building the app's own index and categories that point
  at the originals.

## 3. Ask for as little access as possible
- Request only the permissions a feature needs (on Android: read access to
  images and videos, nothing else).
- If the user grants access to only some photos, respect that choice and
  work with those photos alone.
- Explain why access is needed before asking for it.

## 4. Treat location as extra sensitive
- GPS coordinates in photo metadata reveal where someone lives and goes.
- Location is not stored or shown unless the user turns it on.

## 5. No face recognition
- The app does not identify who is in a photo. Recognising people is a
  separate, much more sensitive feature that needs its own decision.

## 6. The user stays in control of their data
- Everything the app learns (corrections, index) is stored in the app's
  private storage, and the user can see and delete it at any time.
- Logs and error messages never include photo contents, descriptions or
  file paths.

## 7. Development rules
- Test photos live in `data/`, which Git ignores. Photos are never committed.
- Test with copies of a few non-sensitive photos (no faces, documents or
  screenshots), never with a whole personal gallery.
- Check `git status` before every commit; if a photo or `data/` file ever
  appears, stop and fix `.gitignore` first.
