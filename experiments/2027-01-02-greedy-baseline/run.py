"""Greedy (+4-pass joint refine) baseline sweep across fonts, beta, resolution and shots."""

import functools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import belshazzar as B

OUT = Path(__file__).parent / "out"
FONTS = ("handlee-regular", "permanentmarker-regular", "merriweather-regular")
BETAS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
RES_SHOTS: dict[int, tuple[int, ...]] = {32: (16,), 64: (32, 128), 128: (32, 128)}
PASSES = 4
WORKERS = 4
PIXEL_BUDGET = 1_000_000


@functools.cache
def _load(font: str, size: int) -> dict:
    return B.data.load_font(font, size=size)


def _greedy_batch(targets: np.ndarray, n_shots: int, beta: float, size: int) -> np.ndarray:
    """Greedy shots per glyph; fill any budget shortfall to ``n_shots``.

    ``pad_shots`` adds radius-0 dots on uncovered ink (spread out); if a glyph
    is still short (fully inked), its own shots are cycled so the union render
    gains no pixels.
    """
    radii = tuple(range(size // 2 + 1))
    padded = []
    for t in targets:
        s = np.asarray(
            B.cannon.greedy(t, n_shots, beta=beta, radii=radii, pad_shots=True),
            dtype=np.float32,
        )
        if len(s) < n_shots:
            s = np.resize(s, (n_shots, 3))
        padded.append(s[:n_shots])
    return np.stack(padded)


def _count(targets: np.ndarray, shots: np.ndarray) -> np.ndarray:
    """Integer per-glyph mismatch count between the rendered canvas and targets."""
    canvas = np.asarray(B.cannon.render(targets, shots))
    return (canvas != targets).sum(axis=(1, 2))


def _refine_chunked(targets: np.ndarray, shots: np.ndarray, size: int) -> np.ndarray:
    """4-pass joint refine over glyph chunks to bound per-call GPU memory."""
    chunk = max(1, PIXEL_BUDGET // (size * size))
    out = [
        B.cannon.refine(
            targets[i : i + chunk],
            shots[i : i + chunk],
            mode="joint",
            passes=PASSES,
            r_max=size // 2,
        )
        for i in range(0, len(targets), chunk)
    ]
    return np.concatenate(out, axis=0)


def _run(job: tuple) -> list[dict]:
    font, beta, size = job
    data = _load(font, size)
    cps = [int(c) for c in data["glyphs"]]
    targets = np.stack((data["patches"] > 127).astype(np.float32))
    full = _greedy_batch(targets, max(RES_SHOTS[size]), beta, size)
    rows = []
    for n in RES_SHOTS[size]:
        pre = full[:, :n]
        before = _count(targets, pre)
        after = _count(targets, _refine_chunked(targets, pre, size))
        for steps, errors in ((0, before), (PASSES, after)):
            rows.append(
                {
                    "method": "greedy",
                    "font": font,
                    "beta": beta,
                    "res": size,
                    "n_shots": n,
                    "refine_steps": steps,
                    "mismatch": {chr(cp): int(e) for cp, e in zip(cps, errors)},
                }
            )
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(f, b, s) for f in FONTS for b in BETAS for s in RES_SHOTS]
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(_run, j): j for j in jobs}
        for done, fut in enumerate(as_completed(futs), 1):
            rows.extend(fut.result())
            if done % 5 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} jobs", flush=True)
    rows.sort(key=lambda r: (r["font"], r["res"], r["beta"], r["n_shots"], r["refine_steps"]))
    with open(OUT / "baseline.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"wrote {len(rows)} rows to {OUT / 'baseline.jsonl'}")


if __name__ == "__main__":
    main()