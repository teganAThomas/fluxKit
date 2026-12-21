import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
import matplotlib.pyplot as plt
from matplotlib.image import AxesImage
from bap import Image

from bap.plotting_utils import blackbody, fit_blackbody, plot_spectra, plot_image, colorbar
example_image_path = './example_data/exampleFile.npz'


def test_fit_blackbody_recovers_temperature():
    temperature = 2500.0
    freqs = np.logspace(13, 15, 8)
    luminosities = blackbody(freqs, temperature)

    fitted_temperature = fit_blackbody(freqs, luminosities)
    assert fitted_temperature == pytest.approx(temperature, rel=1e-3)

def test_fit_blackbody_recovers_temperature_from_real_image(example_image_path):
    img = Image(str(example_image_path))

    luminosities = img.get_luminosity()
    freqs = img.frequencies

    fitted_temperature = fit_blackbody(freqs, luminosities)
    assert fitted_temperature == pytest.approx(1e5, rel=1e-1)

def test_plot_spectra_with_real_image(example_image_path):
    img = Image(str(example_image_path))
    fig, ax = plt.subplots()
    plot_spectra(img, ax=ax, labels=['example'])

    assert len(ax.lines) == 1
    assert ax.lines[0].get_label() == 'example'


def test_plot_image_with_real_image(example_image_path):
    img = Image(str(example_image_path))
    fig, ax = plt.subplots()

    im = plot_image(img, 'I', ax=ax)
    assert hasattr(im, 'get_array')
    assert im.get_array().ndim == 2
    assert ax.get_xlabel() != ''
    assert ax.get_ylabel() != ''


def _write_adaptive_npz(path, root_value=1.0, level_values=(2.0, 3.0)):
    '''Synthetic 2-level adaptive Blacklight file: 4x4 root blocks of 4x4 pixels, root block
    (row 1, col 2) refined to level 1, and that block's last child refined to level 2.'''
    bs, nbl, nf = 4, 4, 2
    locs1 = np.array([[2 + a, 4 + b] for a in (0, 1) for b in (0, 1)])
    locs2 = np.array([[2 * locs1[3, 0] + a, 2 * locs1[3, 1] + b] for a in (0, 1) for b in (0, 1)])
    np.savez(path, frequency=np.array([1e15, 2e15]), mass_msun=[10.0], width=[40.0],
             distance=[1e8], adaptive_num_levels=[2], adaptive_num_blocks=[nbl * nbl, 4, 4],
             adaptive_block_locs_1=locs1, adaptive_block_locs_2=locs2,
             I_nu=np.full((nf, nbl * bs, nbl * bs), root_value),
             adaptive_I_nu_1=np.full((nf, 4, bs, bs), level_values[0]),
             adaptive_I_nu_2=np.full((nf, 4, bs, bs), level_values[1]))
    return locs1, locs2


@pytest.mark.parametrize('logc', [False, True])
def test_plot_image_adaptive_blocks(tmp_path, logc):
    path = tmp_path / 'adaptive.npz'
    _, locs2 = _write_adaptive_npz(path)
    img = Image(str(path))
    fig, ax = plt.subplots()

    im = plot_image(img, 'I', ax=ax, level=2, freq=1, axes='rg', logc=logc)
    images = ax.get_images()
    assert len(images) == 1 + 4 + 4

    # Every block shares one color scale spanning all levels
    for block_im in images:
        assert block_im.get_cmap().name == 'inferno'
        assert block_im.norm.vmin == pytest.approx(1.0)
        assert block_im.norm.vmax == pytest.approx(3.0)

    # Level-2 blocks: 16 blocks across a 40 rg image -> 2.5 rg each, from the bottom-left corner
    for block_im, (row, col) in zip(images[5:], locs2):
        x0, x1, y0, y1 = block_im.get_extent()
        assert (x0, x1) == pytest.approx((-20 + 2.5 * col, -20 + 2.5 * (col + 1)))
        assert (y0, y1) == pytest.approx((-20 + 2.5 * row, -20 + 2.5 * (row + 1)))
        assert np.all(block_im.get_array() == 3.0)

    assert ax.get_xlim() == pytest.approx((-20, 20))
    assert im.get_array().shape == (16, 16)
    plt.close(fig)


@pytest.mark.parametrize('level', [0, 1, 2])
def test_plot_image_adaptive_bounds(tmp_path, level):
    path = tmp_path / 'adaptive.npz'
    _write_adaptive_npz(path)
    img = Image(str(path))
    fig, ax = plt.subplots()
    plot_image(img, 'I', ax=ax, level=level, adaptiveBounds=True)

    # Outlines are drawn for every level in the file, whichever level is plotted.
    # Level 1 covers root block (row 1, col 2): x in [0, 10], y in [-10, 0];
    # level 2 covers that block's top-right quarter: x in [5, 10], y in [-5, 0].
    expected = {'level 1': ((0, 10, -10, 0), 40.0), 'level 2': ((5, 10, -5, 0), 20.0)}
    collections = {c.get_label(): c for c in ax.collections}
    assert set(collections) == set(expected)
    for label, (bbox, perimeter) in expected.items():
        segs = np.array(collections[label].get_segments())
        assert (segs[..., 0].min(), segs[..., 0].max(), segs[..., 1].min(), segs[..., 1].max()) == pytest.approx(bbox)
        # Only the outer edge is drawn: interior edges between neighbouring blocks are skipped
        assert np.sum(np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)) == pytest.approx(perimeter)
    assert ax.get_xlim() == pytest.approx((-20, 20))
    plt.close(fig)


test_fit_blackbody_recovers_temperature()
test_fit_blackbody_recovers_temperature_from_real_image(example_image_path)
test_plot_spectra_with_real_image(example_image_path)
test_plot_image_with_real_image(example_image_path)
test_plot_image_with_real_image(example_image_path)