import importlib.util
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from medphunc.image_analysis.segment_noise import Segmenter
from organ_noise import main, segmentation
from organ_noise.medphunc_candidates import (MaskNoise, calculate_mask_noise, erode_mask_in_plane,
                                             kernel_size_in_pixels)


@pytest.mark.parametrize('spacing, expected', [(0.8, 7), (0.7, 9), (0.5, 13), (3.0, 3)])
def test_kernel_size_is_odd_and_close_to_6mm(spacing, expected):
    assert kernel_size_in_pixels([spacing, spacing], 6) == expected


def test_erosion_is_in_plane_only():
    mask = np.zeros((3, 20, 20), bool)
    mask[:, 5:15, 5:15] = True
    eroded = erode_mask_in_plane(mask, 2)
    assert eroded[:, 7:13, 7:13].all()          # all three slices keep their middle
    assert eroded.sum() == 3 * 6 * 6
    assert erode_mask_in_plane(mask, 0).sum() == mask.sum()


def phantom(seed=0):
    """Background at 50 HU with noise SD 10, an 'organ' at 200 HU with noise SD 20."""
    rng = np.random.default_rng(seed)
    im = 50 + rng.normal(0, 10, (4, 160, 160))
    organ = np.zeros(im.shape, bool)
    organ[:, 40:120, 40:120] = True
    im[organ] = 200 + rng.normal(0, 20, organ.sum())
    return np.round(im), organ  # CT values are whole HU


def test_organ_and_global_noise_on_phantom():
    im, organ = phantom()
    out = calculate_mask_noise(im, {'organ': organ, 'missing': np.zeros(im.shape, bool)}, [0.8, 0.8])
    assert out['kernel_pixels'] == 7 and out['erosion_pixels'] == 3
    assert out['regions']['organ']['noise'] == pytest.approx(20, rel=0.1)
    assert out['regions']['organ']['HU'] == pytest.approx(200, abs=20)
    assert out['regions']['missing'] == {'noise': None, 'HU': None, 'voxels': 0}
    # 0-100 HU is essentially the background only
    assert out['global_noise'] == pytest.approx(10, rel=0.1)


def test_mask_noise_does_not_share_state_between_instances():
    im, organ = phantom()
    MaskNoise(im, {'organ': organ}, 7).calculate_results()
    other = MaskNoise(im, {'other': organ}, 7)
    assert set(other.data) == {'other'}
    assert 'organ' not in Segmenter.data


def test_volume_affine_maps_dicom_positions_to_ras():
    d = SimpleNamespace(ImageOrientationPatient=[1, 0, 0, 0, 1, 0], PixelSpacing=[0.5, 0.8])
    im = np.zeros((11, 4, 4))
    first, last = np.array([-100.0, -50.0, 20.0]), np.array([-100.0, -50.0, -30.0])  # x, y, z (LPS)
    affine = segmentation.volume_affine(im, d, (first[::-1], last[::-1]))
    # voxel (column 2, row 3, slice 10) -> LPS (-100 + 2*0.8, -50 + 3*0.5, -30) -> RAS flips x and y
    np.testing.assert_allclose(affine @ [2, 3, 10, 1], [100 - 1.6, 50 - 1.5, -30, 1])


def test_volume_affine_needs_slice_positions():
    d = SimpleNamespace(ImageOrientationPatient=[1, 0, 0, 0, 1, 0], PixelSpacing=[0.5, 0.5])
    with pytest.raises(ValueError):
        segmentation.volume_affine(np.zeros((5, 4, 4)), d, {})


def test_ct_organ_noise_returns_flat_results(monkeypatch):
    im, organ = phantom()
    d = SimpleNamespace(ImageOrientationPatient=[1, 0, 0, 0, 1, 0], PixelSpacing=[0.8, 0.8])
    meta = (np.array([0.0, 0, 0]), np.array([15.0, 0, 0]))

    def fake_segment(im_, affine, structures, fast):
        assert fast is False
        masks = {s: np.zeros(im_.shape, bool) for s in structures}
        masks['liver'] = organ
        return masks
    monkeypatch.setenv('ORGAN_NOISE_FAST', '0')
    with patch.object(segmentation, 'segment', side_effect=fake_segment):
        result = main.ct_organ_noise(im, d, meta)
    assert result['liver_noise'] == pytest.approx(20, rel=0.1)
    assert result['spleen_noise'] is None and result['spleen_voxels'] == 0
    assert result['global_noise'] == pytest.approx(10, rel=0.1)
    assert result['fast_segmentation'] is False
    assert all(not isinstance(v, dict) for v in result.values())


def test_organ_classes_exist_in_totalsegmentator():
    if importlib.util.find_spec('totalsegmentator') is None:
        pytest.skip('TotalSegmentator not installed')
    from totalsegmentator.map_to_binary import class_map
    names = set(class_map['total'].values())
    assert {s for parts in main.ORGANS.values() for s in parts} <= names


def test_segment_without_totalsegmentator_gives_a_clear_error():
    if importlib.util.find_spec('totalsegmentator') is not None:
        pytest.skip('TotalSegmentator is installed')
    with pytest.raises(RuntimeError, match='modules-totalseg'):
        segmentation.segment(np.zeros((2, 2, 2)), np.eye(4), ['liver'])
