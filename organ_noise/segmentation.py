"""
Run TotalSegmentator on a CT volume held in memory.

TotalSegmentator (and PyTorch) are only installed in the ``modules-totalseg`` image, so they are
imported when a segmentation is first requested, not when this module is imported.
"""
import logging
import os
import threading

import nibabel as nib
import numpy as np
import pydicom

logger = logging.getLogger(__name__)

# One segmentation at a time: each run can use most of the container's RAM and all its cores, and
# TotalSegmentator changes torch's global thread settings while it runs.
_lock = threading.Lock()

LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0])


def volume_affine(im: np.ndarray, d: pydicom.Dataset, meta) -> np.ndarray:
    """
    Build the RAS NIfTI affine of a (z, y, x) volume from medphunc's CT loader output.

    Parameters
    ----------
    im : np.ndarray
        Volume, shape (slices, rows, columns), in the order medphunc loaded it.
    d : pydicom.Dataset
        Any slice of the series (for ImageOrientationPatient and PixelSpacing).
    meta : tuple
        ``(start_point, end_point)`` from ``medphunc.image_io.ct.load_ct_dicoms``:
        ImagePositionPatient of the first and last slice, reversed to (z, y, x).

    Returns
    -------
    np.ndarray
        4x4 affine mapping voxel (column, row, slice) to RAS mm.
    """
    if im.ndim != 3 or im.shape[0] < 2:
        raise ValueError(f'Need a CT volume with at least 2 slices, got shape {im.shape}')
    if not meta or len(meta) != 2:
        raise ValueError('Slice positions (start and end point) are needed to build the volume geometry')
    start = np.asarray(meta[0], dtype=float)[::-1]
    end = np.asarray(meta[1], dtype=float)[::-1]
    slice_step = (end - start) / (im.shape[0] - 1)
    if np.linalg.norm(slice_step) == 0:
        raise ValueError('First and last slice are at the same position')

    iop = np.asarray(d.ImageOrientationPatient, dtype=float)
    row_dir, col_dir = iop[:3], iop[3:]
    row_spacing, col_spacing = (float(s) for s in d.PixelSpacing)

    lps = np.eye(4)
    # voxel axis 0 = column index (moves along the row direction), 1 = row index, 2 = slice
    lps[:3, 0] = row_dir * col_spacing
    lps[:3, 1] = col_dir * row_spacing
    lps[:3, 2] = slice_step
    lps[:3, 3] = start
    ras = np.eye(4)
    ras[:3] = LPS_TO_RAS @ lps[:3]
    return ras


def to_nifti(im: np.ndarray, affine: np.ndarray) -> nib.Nifti1Image:
    """Wrap a (z, y, x) volume as a NIfTI image with voxel axes (x, y, z)."""
    return nib.Nifti1Image(np.ascontiguousarray(im.transpose(2, 1, 0), dtype=np.float32), affine)


def segment(im: np.ndarray, affine: np.ndarray, structures: list, fast: bool = True,
            device: str | None = None) -> dict:
    """
    Segment the named TotalSegmentator ``total`` structures in a CT volume.

    Parameters
    ----------
    im : np.ndarray
        CT volume in HU, shape (z, y, x).
    affine : np.ndarray
        RAS affine from ``volume_affine``.
    structures : list of str
        TotalSegmentator class names (e.g. 'liver', 'kidney_left'), passed as ``roi_subset``.
    fast : bool, optional
        Use the 3 mm model. The default is True.
    device : str, optional
        'cpu', 'gpu' or 'gpu:N'. Defaults to the TOTALSEG_DEVICE env var, else 'cpu'.

    Returns
    -------
    dict of str to np.ndarray
        Boolean (z, y, x) mask per requested structure (all False if not found).
    """
    try:
        from totalsegmentator.python_api import totalsegmentator
        from totalsegmentator.map_to_binary import class_map
    except ImportError as e:
        raise RuntimeError('TotalSegmentator is not installed here. Run this analysis on the modules-totalseg '
                           'service (Dockerfile.totalseg), not modules-core.') from e

    label_of = {name: label for label, name in class_map['total'].items()}
    unknown = [s for s in structures if s not in label_of]
    if unknown:
        raise ValueError(f'Not TotalSegmentator "total" classes: {unknown}')

    device = device or os.environ.get('TOTALSEG_DEVICE', 'cpu')
    with _lock:
        logger.info('Running TotalSegmentator (fast=%s, device=%s) on volume %s', fast, device, im.shape)
        seg_img = totalsegmentator(to_nifti(im, affine), None, ml=True, fast=fast, roi_subset=list(structures),
                                   device=device, quiet=True, nr_thr_saving=1)
    seg = np.asarray(seg_img.dataobj).transpose(2, 1, 0)
    if seg.shape != im.shape:
        raise RuntimeError(f'Segmentation shape {seg.shape} does not match the image {im.shape}')
    return {name: seg == label_of[name] for name in structures}
