"""Build the glyph raster dataset into ./data."""

from __future__ import annotations

import argparse
from pathlib import Path

import belshazzar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"), help="output directory")
    parser.add_argument("--size", type=int, default=128, help="patch size in pixels")
    parser.add_argument(
        "--font",
        nargs=2,
        action="append",
        metavar=("FAMILY", "WEIGHT"),
        help="render an extra (family, weight); repeatable; defaults to DEFAULT_FONTS",
    )
    args = parser.parse_args()

    fonts = [tuple(f) for f in args.font] if args.font else belshazzar.DEFAULT_FONTS
    manifest = belshazzar.render_dataset(fonts, belshazzar.DEFAULT_GLYPHS, args.out, size=args.size)
    print(f"wrote {len(manifest)} fonts x {manifest[0]['n_glyphs']} glyphs to {args.out}")
    for entry in manifest:
        print(f"  {entry['font_id']:28} {entry['license']:12} glyphs={entry['n_glyphs']}")


if __name__ == "__main__":
    main()
