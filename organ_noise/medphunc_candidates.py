"""
Generic organ noise helpers, written as candidates for ``medphunc.image_analysis.segment_noise``.

Nothing here depends on TotalSegmentator or on this service, so these can be moved into medphunc
as they are. Until then the module imports them from here. They build on medphunc's ``Segmenter``
(``window_std`` noise maps and the histogram mode of the noise inside each mask) rather than
reimplementing that calculation.
"""
import logging

import numpy as np
from scipy.ndimage import binary_erosion, generate_binary_structure

from medphunc.image_analysis.segment_noise import Segmenter

logger = logging.getLogger(__name__)


def kernel_size_in_pixels(pixel_spacing, kernel_mm: float = 6) -> int:
    """
    Convert a square kernel size in mm into an odd number of pixels for ``window_std``.

    Parameters
    ----------
    pixel_spacing : sequence of float
        DICOM PixelSpacing (row spacing, column spacing) in mm.
    kernel_mm : float, optional
        Side length of the square kernel in mm. The default is 6.

    Returns
    -------
    int
        Kernel side in pixels, rounded to the nearest odd number (at least 3) so it is centred on
        each pixel.
    """
    px = kernel_mm / float(np.mean([float(s) for s in pixel_spacing]))
    n = int(round(px))
    if n % 2 == 0:
        n = n + 1 if px >= n else n - 1
    return max(n, 3)


def erode_mask_in_plane(mask: np.ndarray, iterations: int) -> np.ndarray:
    """
    Erode a 3D (z, y, x) mask slice by slice, so organ edges don't fall inside the noise kernel.

    Parameters
    ----------
    mask : np.ndarray
        Boolean mask, shape (z, y, x).
    iterations : int
        Pixels to remove from each in-plane edge. 0 returns the mask unchanged.

    Returns
    -------
    np.ndarray
        Eroded boolean mask.
    """
    if iterations <= 0:
        return mask.astype(bool)
    structure = np.zeros((3, 3, 3), dtype=bool)
    structure[1] = generate_binary_structure(2, 1)  # in-plane only: no erosion along z
    return binary_erosion(mask, structure=structure, iterations=iterations)


class MaskNoise(Segmenter):
    """
    Noise (mode of the local standard deviation) and HU inside arbitrary masks of a CT volume.

    ``Segmenter`` with the masks supplied by the caller instead of thresholds. The local standard
    deviation is ``window_std`` over a square ``window_diameter`` kernel, per axial slice, and the
    noise of a region is the histogram mode of those values inside its mask (``calculate_noise``).

    Parameters
    ----------
    im : np.ndarray
        CT volume in HU, shape (z, y, x).
    masks : dict of str to np.ndarray
        Boolean mask per region, each the same shape as ``im``. Empty masks are skipped and
        reported with ``noise`` and ``HU`` of None.
    window_diameter : int
        Kernel side in pixels, see ``kernel_size_in_pixels``.
    """

    def __init__(self, im: np.ndarray, masks: dict, window_diameter: int):
        if im.ndim != 3:
            raise ValueError(f'Expected a 3D volume, got shape {im.shape}')
        self.im = im
        self.z = np.arange(im.shape[0])
        self.window_diameter = window_diameter
        self.voxels = {name: int(np.count_nonzero(m)) for name, m in masks.items()}
        # Instance attribute: Segmenter.data is a class attribute shared by every instance
        self.data = {name: {'mask': m.astype(bool)} for name, m in masks.items() if self.voxels[name] > 0}
        for name, count in self.voxels.items():
            if count == 0:
                logger.info('Mask %s is empty; no noise reported for it', name)

    def calculate_results(self) -> dict:
        """
        Return ``{region: {'noise': float|None, 'HU': float|None, 'voxels': int}}``.
        """
        results = {name: {'noise': None, 'HU': None, 'voxels': count} for name, count in self.voxels.items()}
        if self.data:
            self.generate_std_map()
            self.calculate_noise()
            self.calculate_signal()
            for name, region in self.data.items():
                results[name]['noise'] = float(region['noise'])
                results[name]['HU'] = float(region['HU'])
        return results


def calculate_mask_noise(im: np.ndarray, masks: dict, pixel_spacing, kernel_mm: float = 6,
                         erode_mm: float | None = None, global_window: tuple | None = (0, 100)) -> dict:
    """
    Noise per region of a CT volume, plus 'global noise' over a HU window.

    Parameters
    ----------
    im : np.ndarray
        CT volume in HU, shape (z, y, x).
    masks : dict of str to np.ndarray
        Boolean mask per region (e.g. per organ), each the same shape as ``im``.
    pixel_spacing : sequence of float
        DICOM PixelSpacing in mm.
    kernel_mm : float, optional
        Side of the square noise kernel in mm. The default is 6.
    erode_mm : float or None, optional
        In-plane erosion applied to each region mask, in mm. None (default) erodes by half the
        kernel, so the kernel stays inside the region. 0 disables erosion.
    global_window : tuple of (low, high) or None, optional
        HU range (inclusive) for global noise, calculated over the whole volume. The default is
        the soft tissue window (0, 100). None skips it.

    Returns
    -------
    dict
        ``{'regions': {name: {'noise', 'HU', 'voxels'}}, 'global_noise': float|None,
        'global_voxels': int, 'kernel_pixels': int}``.
    """
    kernel_px = kernel_size_in_pixels(pixel_spacing, kernel_mm)
    if erode_mm is None:
        erode_px = kernel_px // 2
    else:
        erode_px = int(round(erode_mm / float(np.mean([float(s) for s in pixel_spacing]))))

    region_masks = {name: erode_mask_in_plane(m, erode_px) for name, m in masks.items()}
    if global_window is not None:
        low, high = global_window
        region_masks['__global__'] = (im >= low) & (im <= high)

    results = MaskNoise(im, region_masks, kernel_px).calculate_results()
    out = {'kernel_pixels': kernel_px, 'erosion_pixels': erode_px}
    if global_window is not None:
        g = results.pop('__global__')
        out['global_noise'] = g['noise']
        out['global_voxels'] = g['voxels']
    out['regions'] = results
    return out
