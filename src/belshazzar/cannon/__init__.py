"""Cannon functions that fire disks of paint to reproduce a raster target."""

from . import policy
from .diffr import diffr
from .discrete import greedy, refine
from .task import pixel_mismatch, quantise, render, tour_length
from .tour import greedy_route, optimise_route, two_opt

__all__ = [
    "diffr",
    "greedy",
    "greedy_route",
    "optimise_route",
    "pixel_mismatch",
    "policy",
    "quantise",
    "refine",
    "render",
    "tour_length",
    "two_opt",
]
