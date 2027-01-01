"""Download open-licensed Google Fonts and render a (font, glyph) raster dataset."""

import hashlib
import io
import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

# google/fonts is organized by license directory; ofl/apache/ufl are all open.
_LICENSES = ("ofl", "apache", "ufl")
_LIC_NAMES = {"ofl": "OFL", "apache": "Apache-2.0", "ufl": "UFL"}
_LIC_DIR = {"OFL": "ofl", "Apache-2.0": "apache", "UFL": "ufl"}
_RAW = "https://raw.githubusercontent.com/google/fonts/main/{lic}/{slug}"
_WEIGHTS = {
    "thin": 100,
    "extralight": 200,
    "light": 300,
    "regular": 400,
    "medium": 500,
    "semibold": 600,
    "bold": 700,
    "extrabold": 800,
    "black": 900,
}

DEFAULT_FONTS = [
    # Handwriting
    ("Handlee", "Regular"),
    ("Patrick Hand", "Regular"),
    ("Caveat", "Regular"),
    ("Shadows Into Light", "Regular"),
    ("Homemade Apple", "Regular"),
    # Heavy
    ("Permanent Marker", "Regular"),
    # Basic
    ("Merriweather", "Regular"),
    ("Jost", "Regular"),
]
DEFAULT_GLYPHS = "".join(chr(c) for c in range(32, 127))
# repo-root data/, one subdir per patch size, resolved relative to this file.
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "belshazzar/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def download(family: str, weight: str = "Regular") -> bytes:
    """Fetch a TTF for `family` from google/fonts (OFL, Apache-2.0 or UFL).

    Raises ValueError if the family or a matching file can't be found.
    """
    # google/fonts directory slugs drop every non-alphanumeric character.
    slug = re.sub(r"[^a-z0-9]", "", family.lower())
    for lic in _LICENSES:
        try:
            metadata = _fetch(_RAW.format(lic=lic, slug=slug) + "/METADATA.pb").decode()
            break
        except urllib.error.HTTPError:
            continue
    else:
        raise ValueError(f"family {family!r} not found under ofl/, apache/ or ufl/")

    filename = _pick_filename(metadata, family, weight)
    data = _fetch(_RAW.format(lic=lic, slug=slug) + f"/{filename}")
    return _instance_weight(data, weight)


def _pick_filename(metadata: str, family: str, weight: str) -> str:
    entries = []
    for block in re.findall(r"fonts \{(.*?)\}", metadata, re.DOTALL):
        name = re.search(r'name:\s*"([^"]*)"', block)
        w = re.search(r"weight:\s*(\d+)", block)
        file_ = re.search(r'filename:\s*"([^"]*)"', block)
        if name and w and file_:
            entries.append((name.group(1).lower(), int(w.group(1)), file_.group(1)))
    if not entries:
        raise ValueError(f"no filename entries in METADATA.pb for {family}")

    weight_num = _WEIGHTS[weight.lower()]
    for fam, w, file_ in entries:
        if fam == family.lower() and w == weight_num:
            return file_
    return entries[0][2]


def _instance_weight(data: bytes, weight: str) -> bytes:
    """If `data` is a variable font, pin it to `weight`; otherwise return as-is."""
    font = TTFont(io.BytesIO(data))
    if "fvar" not in font:
        return data
    axis = next((a for a in font["fvar"].axes if a.axisTag == "wght"), None)
    if axis is None:
        return data
    target = _WEIGHTS[weight.lower()]
    if round(axis.defaultValue) == target:
        return data
    from fontTools.varLib.instancer import instantiateVariableFont

    out = io.BytesIO()
    instantiateVariableFont(font, {"wght": target}, static=True).save(out)
    return out.getvalue()


def font_license(family: str) -> str:
    """License of `family` on google/fonts: OFL, Apache-2.0 or UFL."""
    slug = re.sub(r"[^a-z0-9]", "", family.lower())
    for lic in _LICENSES:
        try:
            _fetch(_RAW.format(lic=lic, slug=slug) + "/METADATA.pb")
            return _LIC_NAMES[lic]
        except urllib.error.HTTPError:
            continue
    raise ValueError(f"family {family!r} not found under ofl/, apache/ or ufl/")


def render_dataset(
    fonts: Sequence[tuple[str, str]],
    glyphs: Sequence[str],
    out_dir: str | Path,
    *,
    size: int = 128,
    supersample: int = 2,
    margin: float = 0.06,
) -> list[dict]:
    """Render every (family, weight) x glyph to `out_dir` as one npz per font.

    Patches are ink-normalized: each glyph cropped to its ink, centered in a
    square `size`x`size` frame. Returns manifest entries, also written to
    `out_dir/manifest.json`.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = [
        _render_font(family, weight, glyphs, out, size, supersample, margin)
        for family, weight in fonts
    ]
    _write_manifest(out, manifest, size, supersample, margin)
    return manifest


def _render_font(
    family: str,
    weight: str,
    glyphs: Sequence[str],
    out: Path,
    size: int,
    supersample: int,
    margin: float,
) -> dict:
    ttf = download(family, weight)
    font = TTFont(io.BytesIO(ttf))
    cmap = font.getBestCmap()
    glyph_set = font.getGlyphSet()
    upem = font["head"].unitsPerEm
    font_obj = ImageFont.truetype(io.BytesIO(ttf), size * supersample)
    px_per_em = size * supersample
    ascent_em = font_obj.getmetrics()[0] / px_per_em

    patches, cps, advances, bboxes = [], [], [], []
    for ch in glyphs:
        name = cmap.get(ord(ch))
        if name is None:
            continue  # glyph not in font
        rendered = _render_glyph(font_obj, ch, size, margin)
        if rendered is None:
            continue  # no ink (e.g. space)
        patch, b = rendered
        patches.append(patch)
        cps.append(ord(ch))
        advances.append(glyph_set[name].width / upem)
        # getbbox is anchored at the left-ascender, y-down; convert to font
        # convention (y-up, baseline origin, em units).
        bboxes.append(
            np.array(
                (
                    b[0] / px_per_em,
                    ascent_em - b[3] / px_per_em,
                    b[2] / px_per_em,
                    ascent_em - b[1] / px_per_em,
                ),
                dtype=np.float32,
            )
        )
    if not patches:
        raise ValueError(f"no renderable glyphs for {family} {weight}")

    font_id = _font_id(family, weight)
    np.savez_compressed(
        out / f"{font_id}.npz",
        patches=np.stack(patches),
        glyphs=np.asarray(cps, dtype=np.int32),
        advance=np.asarray(advances, dtype=np.float32),
        bbox=np.stack(bboxes),
    )
    lic = font_license(family)
    slug = re.sub(r"[^a-z0-9]", "", family.lower())
    return {
        "font_id": font_id,
        "family": family,
        "weight": weight,
        "license": lic,
        "upem": upem,
        "ttf_sha256": hashlib.sha256(ttf).hexdigest()[:16],
        "source_url": f"https://github.com/google/fonts/tree/main/{_LIC_DIR[lic]}/{slug}",
        "n_glyphs": len(cps),
        "glyphs": "".join(chr(c) for c in cps),
    }


def _render_glyph(
    font_obj: ImageFont.ImageFont,
    ch: str,
    size: int,
    margin: float,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Return (patch, px_bbox) for `ch`, or None if it has no ink."""
    b = font_obj.getbbox(ch)
    if b[2] <= b[0] or b[3] <= b[1]:
        return None
    img = Image.new("L", (b[2] - b[0], b[3] - b[1]), 0)
    ImageDraw.Draw(img).text((-b[0], -b[1]), ch, font=font_obj, fill=255)
    side = round(max(img.size) * (1 + 2 * margin))
    canvas = Image.new("L", (side, side), 0)
    canvas.paste(img, ((side - img.size[0]) // 2, (side - img.size[1]) // 2))
    patch = np.asarray(canvas.resize((size, size), Image.LANCZOS))
    return patch.astype(np.uint8), b


def _write_manifest(
    out: Path, entries: list[dict], size: int, supersample: int, margin: float
) -> None:
    manifest = {
        "size": size,
        "supersample": supersample,
        "margin": margin,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "fonts": entries,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


def _font_id(family: str, weight: str) -> str:
    slug = re.sub(r"[^a-z0-9]", "", family.lower())
    return f"{slug}-{weight.lower()}"


def _resolve_data_dir(data_dir: Path | None = None) -> Path:
    """Precedence: explicit `data_dir`, then $BELSHAZZAR_DATA, then repo-relative default."""
    if data_dir is not None:
        return Path(data_dir)
    if env := os.environ.get("BELSHAZZAR_DATA"):
        return Path(env)
    return DEFAULT_DATA_DIR


def load_manifest(data_dir: Path | None = None, size: int = 128) -> dict:
    return json.loads(
        (_resolve_data_dir(data_dir) / str(size) / "manifest.json").read_text()
    )


def load_font(
    font_id: str, data_dir: Path | None = None, size: int = 128
) -> dict[str, np.ndarray]:
    with np.load(_resolve_data_dir(data_dir) / str(size) / f"{font_id}.npz") as data:
        return {k: data[k] for k in data.files}


def iter_dataset(data_dir: Path | None = None, size: int = 128):
    """Yield (font_id, char, patch) across all fonts in the manifest."""
    for entry in load_manifest(data_dir, size)["fonts"]:
        data = load_font(entry["font_id"], data_dir, size)
        for i, cp in enumerate(data["glyphs"]):
            yield entry["font_id"], chr(int(cp)), data["patches"][i]
