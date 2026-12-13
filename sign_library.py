
from pathlib import Path
import json
import re

BASE = Path(__file__).resolve().parent.parent

ARCHIVE = BASE / "archive"
INCLUDE = BASE / "include_extracted"
ISL_WORDS = BASE / "isl_words"

OUTPUT = Path(__file__).resolve().parent / "data" / "sign_library.json"

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}

library = {
    "alphabets": {},
    "words": {}
}


def normalize(name):
    name = re.sub(r"^\d+\s*[.)_-]\s*", "", name)
    name = name.lower().strip()
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


# Archive: alphabets and numbers

for path in sorted(ARCHIVE.rglob("*")):

    if not path.is_file():
        continue

    if path.suffix.lower() not in IMAGE_EXT:
        continue

    label = path.parent.name.upper().strip()

    if re.fullmatch(r"[A-Z1-9]", label):

        library["alphabets"].setdefault(
            label, []
        ).append(str(path))


# INCLUDE: word videos

for path in sorted(INCLUDE.rglob("*")):

    if not path.is_file():
        continue

    if path.suffix.lower() not in VIDEO_EXT:
        continue

    folder = path.parent.name

    if not re.match(r"^\d+\s*[.)_-]", folder):
        continue

    label = normalize(folder)

    if label:
        library["words"].setdefault(
            label, []
        ).append(str(path))


# Additional ISL word videos

for path in sorted(ISL_WORDS.rglob("*")):

    if not path.is_file():
        continue

    if path.suffix.lower() not in VIDEO_EXT:
        continue

    relative = path.relative_to(ISL_WORDS)

    if len(relative.parts) < 2:
        continue

    label = normalize(relative.parts[0])

    if label:
        library["words"].setdefault(
            label, []
        ).append(str(path))


# Save media index

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(library, f, indent=2)


print("\n===== SIGN LIBRARY =====")

print("Alphabet and number classes:",
      len(library["alphabets"]))

print("Word classes:",
      len(library["words"]))

print("Total images:",
      sum(map(len, library["alphabets"].values())))

print("Total videos:",
      sum(map(len, library["words"].values())))

print("\nAvailable alphabets and numbers:")
print(sorted(library["alphabets"]))

print("\nAvailable words:")
print(sorted(library["words"]))

print("\nLibrary saved at:", OUTPUT)
