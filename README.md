# Belshazzar

A little play-around with "handwriting" models. We extract paths from open fonts, and train an ML model to control a pen to draw the glyph. The pen has a simple dynamics model.

## Cannon task

Our preliminary task is to paint a glyph by firing a sequence of circular shots at a canvas. The objective is to minimise pixel mismatch for a given number of shots. A secondary objective is to minimise the tour length when aiming the cannon.

## Development

Local dev environment, no CUDA: `uv sync --group dev`

`uv run` uses `.venv` by default:

```sh
uv run python scripts/build_dataset.py
```

### Dataset generation

```sh
python scripts/build_dataset.py              # 128px → data/128/
python scripts/build_dataset.py --size 64     # → data/64/
python scripts/build_dataset.py --size 32     # → data/32/
```

### GPU (Vast.ai)

Find an offer:

```sh
vastai search offers 'reliability>=0.98 duration>=2 inet_down_cost<=0.01 num_gpus=1 gpu_frac=1 gpu_name=RTX_5060'
```

Check before booking (quote $/hr and country). Then when confirmed, launch:

```sh
vastai create instance <offerid> --image python:3.14-slim --disk 32 --ssh --onstart scripts/setup.sh
```

Add the instance as `belshazzar-gpu` to `~/.ssh/config`, including `SetEnv LANG=C.UTF-8 LC_ALL=C.UTF-8` to avoid the `setlocale: LC_ALL: cannot change locale` warning (the slim image lacks `en_US.UTF-8`). Then sync the dataset (folders with `.npz`/`manifest.json` under `data/<size>`) and tell the instance where it lives:

```sh
rsync -av data/ belshazzar-gpu:~/data/
ssh belshazzar-gpu "echo 'export BELSHAZZAR_DATA=\$HOME/data' >> ~/.bashrc"
```

### Launching an experiment

On the host, build the wheel and export cuda dependency pins from the lock.

```sh
uv build
uv export --locked --no-emit-project --no-dev --extra cuda -o dist/requirements.txt
```

Copy `{requirements.txt, belshazzar-<tag>.whl, <runscript>.py}` (and any other experiment-specific files) to the instance, then run with the pinned versions:

```sh
uv run --no-project --with-requirements requirements.txt --with './belshazzar-<tag>.whl[cuda]' python <runscript>.py
```

Refresh requirements.txt if the lock file is updated. Refresh the whl if `src/` is updated. Long/background experiments should be run under `tmux`.

### Remote (GPU) Jupyter server

`jupyterlab` is part of the dev group, so it lands in the venv with the other pins. From the host, export the runtime + dev pins and copy the wheel, then build a project venv on the instance:

```sh
uv export --locked --no-emit-project --group dev --extra cuda -o dist/jupyter-requirements.txt
rsync -av "dist/jupyter-requirements.txt" "dist/belshazzar-<tag>.whl" belshazzar-gpu:~/
ssh belshazzar-gpu "uv venv ~/jupyter-venv && uv pip install --python ~/jupyter-venv -r jupyter-requirements.txt belshazzar-<tag>.whl && ~/jupyter-venv/bin/python -m ipykernel install --user --name belshazzar-cuda --display-name 'Python 3.14 (belshazzar-cuda)'"
```

Then start the server with a token (tmux keeps it alive across disconnects), and tunnel to it from the laptop:

```sh
# on the box (one-off): generate a token
~/jupyter-venv/bin/python -c "import secrets; print(secrets.token_urlsafe(24))" > ~/.jupyter_token
tmux new-session -d -s jupyter "BELSHAZZAR_DATA=\$HOME/data exec ~/jupyter-venv/bin/jupyter-lab --no-browser --allow-root --ServerApp.ip=127.0.0.1 --ServerApp.port=8888 --IdentityProvider.token=\$(cat \$HOME/.jupyter_token) --ServerApp.root_dir=\$HOME"

# on the laptop (leave running)
ssh -N -L 8888:127.0.0.1:8888 belshazzar-gpu
```

In VSCode, _Jupyter: Specify local or remote Jupyter server for connections_ → `http://127.0.0.1:8888/?token=<token from ~/.jupyter_token>`, and pick the `belshazzar-cuda` kernel.
