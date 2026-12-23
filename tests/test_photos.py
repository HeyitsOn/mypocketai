# These tests create small fake photos in a temporary folder,
# so no real personal photos are ever needed.

from datetime import datetime

from PIL import ExifTags, Image

from mypocketai.photos import find_photos, read_photo_info, scan_folder


def make_photo(path, size=(64, 48), taken=None, make=None, model=None, location=False):
    """Create a small fake photo with whatever metadata we ask for."""
    exif = Image.Exif()
    if make:
        exif[ExifTags.Base.Make] = make
    if model:
        exif[ExifTags.Base.Model] = model
    if taken:
        exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = taken
    if location:
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        gps[ExifTags.GPS.GPSLatitudeRef] = "S"
        gps[ExifTags.GPS.GPSLatitude] = (33.0, 55.0, 0.0)
    Image.new("RGB", size, "orange").save(path, exif=exif)
    return path


def test_finds_photos_and_ignores_other_files(tmp_path):
    make_photo(tmp_path / "a.jpg")
    make_photo(tmp_path / "b.PNG")
    (tmp_path / "notes.txt").write_text("not a photo")
    assert [p.name for p in find_photos(tmp_path)] == ["a.jpg", "b.PNG"]


def test_finds_photos_in_subfolders(tmp_path):
    (tmp_path / "holiday").mkdir()
    make_photo(tmp_path / "holiday" / "beach.jpg")
    assert [p.name for p in find_photos(tmp_path)] == ["beach.jpg"]


def test_reads_size(tmp_path):
    info = read_photo_info(make_photo(tmp_path / "a.jpg", size=(640, 480)))
    assert (info.width, info.height) == (640, 480)


def test_reads_date_taken(tmp_path):
    info = read_photo_info(make_photo(tmp_path / "a.jpg", taken="2026:12:20 18:45:00"))
    assert info.taken == datetime(2026, 12, 20, 18, 45)


def test_reads_camera(tmp_path):
    info = read_photo_info(make_photo(tmp_path / "a.jpg", make="HUAWEI", model="NAM-LX9"))
    assert info.camera == "HUAWEI NAM-LX9"


def test_detects_location_without_reading_coordinates(tmp_path):
    info = read_photo_info(make_photo(tmp_path / "a.jpg", location=True))
    assert info.has_location is True
    # Privacy: PhotoInfo has nowhere to store coordinates
    assert not hasattr(info, "latitude")
    assert not hasattr(info, "longitude")


def test_photo_without_metadata(tmp_path):
    info = read_photo_info(make_photo(tmp_path / "screenshot.png"))
    assert info.taken is None
    assert info.camera is None
    assert info.has_location is False


def test_scan_skips_broken_files(tmp_path):
    make_photo(tmp_path / "good.jpg")
    (tmp_path / "broken.jpg").write_text("this is not really an image")
    photos = scan_folder(tmp_path)
    assert [p.path.name for p in photos] == ["good.jpg"]


def test_reading_does_not_change_the_photo(tmp_path):
    path = make_photo(tmp_path / "a.jpg", taken="2026:12:20 18:45:00", location=True)
    before = path.read_bytes()
    read_photo_info(path)
    assert path.read_bytes() == before
