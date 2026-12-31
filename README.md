# Belshazzar

A little play-around with "handwriting" models. We extract paths from open fonts, and train an ML model to control a pen to draw the glyph. The pen has a simple dynamics model.

## Cannon task

Our preliminary task is to paint a glyph by firing a sequence of circular shots at a canvas. The objective is to minimise pixel mismatch for a given number of shots. A secondary objective is to minimise the tour length when aiming the cannon.

## Development

Two local virtual environments, split by workload:

- `.venv` — dev tools, no CUDA: `uv sync --group dev`
- `.venv-cuda` — CUDA (JAX on GPU), no dev tools: `UV_PROJECT_ENVIRONMENT=.venv-cuda uv sync --no-dev --extra cuda`

`uv run` uses `.venv` by default; select the CUDA environment with the `UV_PROJECT_ENVIRONMENT` variable (or `source .venv-cuda/bin/activate`):

```sh
uv run python scripts/build_dataset.py                                    # dev env
UV_PROJECT_ENVIRONMENT=.venv-cuda uv run --no-dev --extra cuda python run.py  # cuda env
```

(The `--no-dev --extra cuda` flags stop `uv run` from re-syncing the dev group into `.venv-cuda`.)

### Dataset generation

In either environment above, per `pyproject.toml`:

```sh
python scripts/build_dataset.py
```

### GPU (Vast.ai)

Find an offer:

```sh
vastai search offers 'reliability>=0.98 duration>=2 inet_down_cost<=0.01 num_gpus=1 gpu_frac=1 gpu_name=RTX_5060'
```

Check before booking (quote $/hr and country). Then when confirmed, launch:

```sh
vastai create instance <offerid> --image python:3.14-slim --disk 16 --ssh --onstart scripts/setup.sh
```

Add the instance as `belshazzar-gpu` to `~/.ssh/config`. Then sync the dataset (the `.npz`/`manifest.json` under `data/`) and tell the instance where it lives:

```sh
rsync -av data/ belshazzar-gpu:~/data/
ssh belshazzar-gpu "echo 'export BELSHAZZAR_DATA=\$HOME/data' >> ~/.bashrc"
```

### Launching an experiment

On the host, build the wheel and export dependency version pins from the lock.

```sh
UV_PROJECT_ENVIRONMENT=.venv-cuda uv sync --frozen --no-dev --extra cuda
uv build
uv pip freeze --python .venv-cuda | grep -v '^-e ' > <experiment>/requirements.txt
```

Copy `{requirements.txt, belshazzar-<tag>.whl, run.py}` (and any other experiment-specific files) to the instance, then run with the pinned versions:

```sh
uv run --no-project --with-requirements requirements.txt --with './belshazzar-<tag>.whl[cuda]' python run.py
```

Refresh requirements.txt if the lock file is updated. Refresh the whl if `src/` is updated.
