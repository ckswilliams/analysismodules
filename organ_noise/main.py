"""
CT organ noise: segment organs with TotalSegmentator and report the noise in each, plus the
'global noise' over the soft tissue window, for one CT series.

Settings (environment variables of the container):

- ``ORGAN_NOISE_FAST``: 1 (default) for TotalSegmentator's 3 mm model, 0 for full resolution (1.5 mm).
- ``ORGAN_NOISE_KERNEL_MM``: side of the square noise kernel in mm (default 6).
- ``TOTALSEG_DEVICE``: 'cpu' (default), 'gpu' or 'gpu:N'.
"""
import logging
import os

import numpy as np
import pydicom

from organ_noise.medphunc_candidates import calculate_mask_noise
from organ_noise import segmentation

logger = logging.getLogger(__name__)

# Reported organ -> TotalSegmentator 'total' classes that make it up. Add a row to report another.
ORGANS = {
    'liver': ['liver'],
    'spleen': ['spleen'],
    'kidneys': ['kidney_left', 'kidney_right'],
    'pancreas': ['pancreas'],
    'aorta': ['aorta'],
    'muscle': ['gluteus_maximus_left', 'gluteus_maximus_right',
               'gluteus_medius_left', 'gluteus_medius_right',
               'gluteus_minimus_left', 'gluteus_minimus_right',
               'iliopsoas_left', 'iliopsoas_right',
               'autochthon_left', 'autochthon_right'],
    'brain': ['brain'],
}

GLOBAL_NOISE_WINDOW = (0, 100)


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ('0', 'false', 'no', 'off', '')


def ct_organ_noise(im: np.ndarray, d: pydicom.Dataset, meta=None) -> dict:
    """
    Organ and global noise of a CT series.

    Parameters
    ----------
    im : np.ndarray
        CT volume in HU, shape (z, y, x), as loaded by medphunc.
    d : pydicom.Dataset
        A slice of the series, for its geometry tags.
    meta : tuple
        ``(start_point, end_point)`` slice positions from medphunc's CT loader.

    Returns
    -------
    dict
        Flat dict: ``global_noise`` (mode of the noise over voxels from 0 to 100 HU in the whole
        volume), then ``<organ>_noise``, ``<organ>_HU`` and ``<organ>_voxels`` per organ in
        ``ORGANS`` (noise and HU are None when the organ is not in the scan), plus the settings used.
    """
    fast = _env_flag('ORGAN_NOISE_FAST', True)
    kernel_mm = float(os.environ.get('ORGAN_NOISE_KERNEL_MM', 6))

    affine = segmentation.volume_affine(im, d, meta)
    structures = sorted({s for parts in ORGANS.values() for s in parts})
    masks = segmentation.segment(im, affine, structures, fast=fast)
    organ_masks = {organ: np.logical_or.reduce([masks[s] for s in parts]) for organ, parts in ORGANS.items()}

    noise = calculate_mask_noise(im, organ_masks, d.PixelSpacing, kernel_mm=kernel_mm,
                                 global_window=GLOBAL_NOISE_WINDOW)

    result = {'global_noise': noise['global_noise'], 'global_voxels': noise['global_voxels']}
    for organ, values in noise['regions'].items():
        result[f'{organ}_noise'] = values['noise']
        result[f'{organ}_HU'] = values['HU']
        result[f'{organ}_voxels'] = values['voxels']
    result.update({'kernel_mm': kernel_mm, 'kernel_pixels': noise['kernel_pixels'],
                   'erosion_pixels': noise['erosion_pixels'], 'fast_segmentation': fast})
    return result
