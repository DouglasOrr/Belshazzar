# Belshazzar

A little play-around with "handwriting" models. We extract paths from open fonts, and train an ML model to control a pen to draw the glyph. The pen has a simple dynamics model.

## Training

In a python environment according to `pyproject.toml`:

```sh
python scripts/build_dataset.py
```
