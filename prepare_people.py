"""Rebuild eye-region crops from original R2PPE frames and the pilot manifest."""
import json
from pathlib import Path

from PIL import Image

DATA = Path(__file__).resolve().parent / "images" / "R2PPE" / "pilot200"


def main():
    rows = json.loads((DATA / "plan.json").read_text())
    for row in rows:
        source = DATA.parent / "frames" / row["file"]
        dest = DATA / "eyes" / row["split"] / row["label"] / row["file"]
        dest.parent.mkdir(exist_ok=True, parents=True)
        x, y, w, h = row["eye"]
        margin = round(0.1 * max(w, h))
        with Image.open(source) as im:
            bounds = (max(0, x-margin), max(0, y-margin),
                      min(im.width, x+w+margin), min(im.height, y+h+margin))
            im.crop(bounds).save(dest)
    print(f"Prepared {len(rows)} eye regions.")


if __name__ == "__main__":
    main()
