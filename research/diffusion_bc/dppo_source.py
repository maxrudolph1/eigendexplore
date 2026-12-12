"""Locate the DPPO models for BC without importing simulator dependencies."""

from pathlib import Path


DEFAULT_DPPO = Path(__file__).resolve().parents[1] / "dppo"


def dppo_source(path):
    root = Path(path).resolve()
    if not (root / "model" / "diffusion" / "sampling.py").is_file():
        raise FileNotFoundError(
            f"DPPO models missing at {root}. From the EigenDExplore root run "
            "git submodule update --init --recursive research/dppo "
            "or pass --dppo with a DPPO checkout."
        )
    return root
