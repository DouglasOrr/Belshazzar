"""Build the glyph raster dataset into ./data."""

import argparse
from pathlib import Path

import belshazzar as B


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
        help="dataset root (patches written to <data>/<size>)",
    )
    parser.add_argument("--size", type=int, default=128, help="patch size in pixels")
    parser.add_argument(
        "--font",
        nargs=2,
        action="append",
        metavar=("FAMILY", "WEIGHT"),
        help="render an extra (family, weight); repeatable; defaults to DEFAULT_FONTS",
    )
    args = parser.parse_args()

    fonts = [tuple(f) for f in args.font] if args.font else B.data.DEFAULT_FONTS
    out = args.data / str(args.size)
    manifest = B.data.render_dataset(fonts, B.data.DEFAULT_GLYPHS, out, size=args.size)
    print(f"wrote {len(manifest)} fonts x {manifest[0]['n_glyphs']} glyphs to {out}")
    for entry in manifest:
        print(f"  {entry['font_id']:28} {entry['license']:12} glyphs={entry['n_glyphs']}")


if __name__ == "__main__":
    main()
