import json
import shutil
import cv2
from pathlib import Path

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "data" / "sign_library.json"
MEDIA = BASE / "media"
OUTPUT = BASE / "data" / "portable_sign_library.json"

with open(SOURCE, encoding="utf-8") as f:
    library = json.load(f)

portable = {
    "alphabets": {},
    "words": {}
}

missing = []


def is_readable(path, kind):
    if kind == "alphabets":
        image = cv2.imread(str(path))
        return image is not None

    cap = cv2.VideoCapture(str(path))

    try:
        success, frame = cap.read()
        return success and frame is not None
    finally:
        cap.release()


for kind in ["alphabets", "words"]:

    print(f"\nPreparing {kind}...")

    for label, paths in sorted(library[kind].items()):

        destination = MEDIA / kind / label
        destination.mkdir(parents=True, exist_ok=True)

        found = False

        candidates = [
            Path(p) for p in paths
            if Path(p).is_file()
        ]

        # Prefer smaller files to reduce storage.
        candidates.sort(key=lambda p: p.stat().st_size)

        for source in candidates:

            if not is_readable(source, kind):
                continue

            target = destination / (
                "sign" + source.suffix.lower()
            )

            shutil.copy2(source, target)

            portable[kind][label] = [
                target.relative_to(BASE).as_posix()
            ]

            print(f"[OK] {label}")
            found = True
            break

        if not found:
            missing.append(f"{kind}: {label}")
            print(f"[MISSING] {label}")


with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(portable, f, indent=2)

total_size = sum(
    p.stat().st_size
    for p in MEDIA.rglob("*")
    if p.is_file()
)

print("\n===== PORTABLE LIBRARY =====")

print("Alphabet classes:", len(portable["alphabets"]))
print("Word classes:", len(portable["words"]))
print("Missing classes:", len(missing))
print("Total size:", round(total_size / (1024**2), 2), "MB")

print("Missing signs:", missing)
print("Index saved at:", OUTPUT)
print("\nCompleted!")