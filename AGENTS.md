# AGENTS.md for Belshazzar

- `experiments/` holds dated one-off studies (e.g. `experiments/2026-12-27-cannon/`). Each typically has `<runscript>.py` (writes `out/*.jsonl`) and `analysis.ipynb`.
- Keep `ruff check` clean before handing off. Run it on `src/`, `scripts/` and experiment run scripts, but do not run it on notebooks unless asked.
- For GPU offers e.g. 5060/5070, see the README.
- For remote experiments or Jupyter server setup, see the README.

Preferences:

- Don't git add, commit or push unless asked explicitly to do so.
- Don't add descriptive top-of-file comments. Just a one-liner explaining what the file _is_.
- Don't add comments that state what is already obvious from the code. Reserve them for subtleties and helping structure long blocks of code.
- Don't run long validations unprompted, during development (e.g. train-to-convergence), when I'm asking for code / prototypes.
- Prefer a concise local coding style; low-comment; typed functions.
- Prefer qualified access (`import belshazzar as B`, use `B.data.method()`).
- Keep docstrings focused on contract not implementation; for example a module should talk about interface not internal architecture.
- Avoid default args most of the time, I prefer being explicit.
- Avoid creating large numbers of files - I prefer fewer decent-sized components with tight interfaces between them.
- Avoid creating CLI args for running experiments - prefer hardcoded scripts.
- Files should end with a trailing newline; notebook cells should not.
