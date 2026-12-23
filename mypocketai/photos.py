# MyPocketAI - finding photos and reading their metadata
#
# Every photo file carries hidden information called EXIF metadata:
# when it was taken, which camera took it, and often WHERE it was taken.
#
# Privacy (see PRIVACY.md):
#   - Photos are only ever opened for reading. Nothing is changed or moved.
#   - We check WHETHER a photo has a location, but never read the
#     coordinates themselves.
#
# Run with:  python -m mypocketai.photos            (scans data/photos)
#       or:  python -m mypocketai.photos SOME_FOLDER

import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import ExifTags, Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHOTOS_FOLDER = PROJECT_ROOT / "data" / "photos"  # inside data/, so Git ignores it

PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass
class PhotoInfo:
    path: Path
    width: int
    height: int
    taken: datetime | None   # None if the photo doesn't say (e.g. screenshots)
    camera: str | None
    has_location: bool       # True/False only: the coordinates are never read


def find_photos(folder):
    """Every photo file in a folder and its subfolders, sorted by name."""
    return sorted(
        path for path in Path(folder).rglob("*")
        if path.is_file() and path.suffix.lower() in PHOTO_EXTENSIONS
    )


def _parse_exif_date(value):
    """EXIF dates look like '2026:12:20 18:45:00'. Returns a datetime or None."""
    if not value:
        return None
    try:
        return datetime.strptime(value.strip("\x00 "), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def read_photo_info(path):
    """Open one photo (read-only) and pull out its size and metadata."""
    with Image.open(path) as image:
        width, height = image.size
        exif = image.getexif()
        details = exif.get_ifd(ExifTags.IFD.Exif)
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)

        taken = _parse_exif_date(
            details.get(ExifTags.Base.DateTimeOriginal) or exif.get(ExifTags.Base.DateTime)
        )
        parts = [exif.get(ExifTags.Base.Make), exif.get(ExifTags.Base.Model)]
        camera = " ".join(p.strip("\x00 ") for p in parts if p) or None
        has_location = len(gps) > 0

    return PhotoInfo(path, width, height, taken, camera, has_location)


def scan_folder(folder):
    """Read every photo in a folder, skipping files that can't be opened."""
    photos = []
    for path in find_photos(folder):
        try:
            photos.append(read_photo_info(path))
        except (UnidentifiedImageError, OSError):
            print(f"  Skipped {path.name}: not a readable image")
    return photos


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else PHOTOS_FOLDER
    if not folder.exists() or not find_photos(folder):
        print(f"No photos found in {folder}")
        print("Copy a few non-sensitive photos there (see PRIVACY.md) and run again.")
        return

    photos = scan_folder(folder)
    print(f"{'Photo':28} {'Size':>11}  {'Taken':16}  {'Camera':20} Location?")
    print("-" * 88)
    for photo in photos:
        taken = photo.taken.strftime("%Y-%m-%d %H:%M") if photo.taken else "unknown"
        size = f"{photo.width}x{photo.height}"
        location = "yes (hidden)" if photo.has_location else "no"
        print(f"{photo.path.name:28} {size:>11}  {taken:16}  {photo.camera or 'unknown':20} {location}")
    print(f"\n{len(photos)} photos scanned.")


if __name__ == "__main__":
    main()
