# Belshazzar

A little play-around with "handwriting" models. We extract paths from open fonts, and train an ML model to control a pen to draw the glyph. The pen has a simple dynamics model.

## Training

In a python environment according to `pyproject.toml`:

```sh
python scripts/build_dataset.py
```

## Cannon task

Our preliminary task is to paint a glyph by firing a sequence of circular shots at a canvas. The objective is to minimise pixel mismatch for a given number of shots; a secondary trade-off objective is to minimise the tour length when aiming the cannon.
