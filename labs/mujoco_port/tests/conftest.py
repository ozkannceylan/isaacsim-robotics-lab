"""Pytest markers for the MuJoCo port labs."""

from __future__ import annotations


def pytest_configure(config) -> None:
    """Register the CUDA marker used by Lab 3/4 device checks."""
    config.addinivalue_line("markers", "cuda: requires Warp CUDA")
