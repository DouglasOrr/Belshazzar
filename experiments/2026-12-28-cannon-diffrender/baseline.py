"""Greedy baseline: hard pixel mismatch per (font, glyph, n_shots).

Solves each glyph once for MAX_SHOTS and records every prefix length in SHOTS,
since greedy is deterministic (the first n shots match a run capped at n).
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import belshazzar as B

OUT = Path(__file__).parent / "out"
FONTS = ("handlee-regular", "permanentmarker-regular", "merriweather-regular")
SHOTS = (32, 64, 128)
MAX_SHOTS = max(SHOTS)
BETA = 2.0


def _run(job: tuple) -> dict:
    target, cp, font = job
    shots = B.cannon.greedy(target, MAX_SHOTS, beta=BETA)
    return {
        "font": font,
        "char": chr(int(cp)),
        "mismatch": {
            n: float(B.cannon.pixel_mismatch(target, shots[:n])) for n in SHOTS
        },
    }


def main(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for font in FONTS:
        data = B.data.load_font(font)
        for i, cp in enumerate(data["glyphs"]):
            target = (data["patches"][i] > 127).astype("float32")
            jobs.append((target, int(cp), font))

    per_font: dict[str, dict[int, dict[str, float]]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run, j): k for k, j in enumerate(jobs)}
        for done, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            per_font.setdefault(res["font"], {})
            for n, m in res["mismatch"].items():
                per_font[res["font"]].setdefault(n, {})[res["char"]] = m
            if done % 50 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} glyphs", flush=True)

    rows = [
        {
            "method": "greedy",
            "font": font,
            "beta": BETA,
            "n_shots": n,
            "mismatch": chars,
        }
        for font, by_n in per_font.items()
        for n, chars in by_n.items()
    ]
    with open(OUT / "baseline.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"wrote {len(rows)} rows to {OUT / 'baseline.jsonl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    main(parser.parse_args().workers)
