"""Create downloadable bundles from the shipped example without model inference."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def ensure_downloads(packet):
    packet = Path(packet)
    if not (packet / "project.payload.json").is_file():
        return
    for name, extensions in [
        ("All player Word reports.zip", {".docx"}),
        ("Data and reports.zip", {".docx", ".csv", ".json", ".md"}),
    ]:
        target = packet / name
        if target.exists():
            continue
        temporary = packet / (name + ".tmp")
        with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
            for path in sorted(packet.iterdir()):
                if path.is_file() and (
                    path.suffix in extensions
                    or path.name == "word_reports_manifest.json"
                ):
                    archive.write(path, path.name)
        temporary.replace(target)
