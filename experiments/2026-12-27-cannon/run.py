"""Sweep the cannon greedy solver over every Handlee glyph.

Each (glyph, beta) is solved once for MAX_SHOTS and results saved for every
prefix length in SHOTS, since greedy is deterministic (the first n shots match
a run capped at n). beta spans {1, 2, 4, 8, 16}.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import belshazzar

OUT = Path(__file__).parent / "out"
BETAS = (1.0, 2.0, 4.0, 8.0, 16.0)
SHOTS = (8, 16, 32, 64)
MAX_SHOTS = max(SHOTS)


def _run(job: tuple) -> list[dict]:
    target, cp, beta = job
    shots = belshazzar.cannon.greedy(target, MAX_SHOTS, beta=beta)
    rows = []
    for n in SHOTS:
        prefix = shots[:n]
        mismatch, tour = belshazzar.cannon.cost(target, prefix)
        rows.append(
            {
                "method": "greedy",
                "font": "handlee-regular",
                "char": chr(int(cp)),
                "beta": beta,
                "n_shots": len(prefix),
                "mismatch": float(mismatch),
                "tour": float(tour),
            }
        )
    return rows


def main(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = belshazzar.data.load_font("handlee-regular")
    patches = [(data["patches"][i] > 127).astype("float32") for i in range(len(data["glyphs"]))]
    jobs = [(patches[i], int(cp), beta) for i, cp in enumerate(data["glyphs"]) for beta in BETAS]
    total = len(jobs) * len(SHOTS)

    results = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run, j): k for k, j in enumerate(jobs)}
        done = 0
        for done, fut in enumerate(as_completed(futs), 1):
            results[futs[fut]] = fut.result()
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} glyphs, {done * len(SHOTS)}/{total} rows", flush=True)

    with open(OUT / "greedy.jsonl", "w") as f:
        for rows in results:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"wrote {total} rows to {OUT / 'greedy.jsonl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    main(parser.parse_args().workers)