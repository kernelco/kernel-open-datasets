"""Loader for Kernel's open TD-fNIRS datasets."""

from kernel_open_datasets.dataset import Recording, Recordings, load_recordings
from kernel_open_datasets.snirf import MOMENTS, WAVELENGTHS, Signals
from kernel_open_datasets.windows import Windows

__all__ = [
    "MOMENTS",
    "WAVELENGTHS",
    "Recording",
    "Recordings",
    "Signals",
    "Windows",
    "load_recordings",
]
