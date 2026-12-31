import sys
from pathlib import Path
import nibabel as nib
import numpy as np
import pytest
from scipy.spatial import ConvexHull

sys.path.append(str(Path(__file__).resolve().parents[1]))
from eigenstrapping import SurfaceEigenstrapping, VolumetricEigenstrapping, geometry, rotations, stats

RADIUS = 50.0
DEGREES = 6


@pytest.fixture(scope='module')
def sphere(tmp_path_factory):
    """sphere mesh, with polynomials orthogonalized degree by degree as its modes"""
    n = 600
    z = 1 - (2 * np.arange(n) + 1) / n
    phi = np.pi * (1 + 5**.5) * np.arange(n)
    r = np.sqrt(1 - z**2)
    xyz = np.c_[r * np.cos(phi), r * np.sin(phi), z]
    faces = ConvexHull(xyz).simplices

    basis = np.ones((n, 1)) / np.sqrt(n)
    for d in range(1, DEGREES + 1):
        poly = np.stack([xyz[:, 0]**i * xyz[:, 1]**j * xyz[:, 2]**(d - i - j)
                         for i in range(d + 1) for j in range(d + 1 - i)], axis=1)
        poly = poly - basis @ (basis.T @ poly)
        u = np.linalg.svd(poly, full_matrices=False)[0][:, :2 * d + 1]
        basis = np.c_[basis, u - basis @ (basis.T @ u)]
    degree = np.concatenate([[d] * (2 * d + 1) for d in range(1, DEGREES + 1)])
    # distinct eigenvalues within each group, as on a cortical surface
    evals = degree * (degree + 1) / RADIUS**2 * np.linspace(0.97, 1.03, len(degree))

    fname = str(tmp_path_factory.mktemp('surf') / 'sphere.surf.gii')
    nib.save(nib.GiftiImage(darrays=[
        nib.gifti.GiftiDataArray((RADIUS * xyz).astype('float32'), intent='NIFTI_INTENT_POINTSET'),
        nib.gifti.GiftiDataArray(faces.astype('int32'), intent='NIFTI_INTENT_TRIANGLE')]), fname)
    return dict(surface=fname, evals=evals, emodes=basis[:, 1:]), xyz, degree


def make_map(emodes, degree, rng):
    return emodes @ (rng.standard_normal(len(degree)) / degree)


def test_seed_controls_surrogates(sphere):
    kwargs, _, degree = sphere
    data = make_map(kwargs['emodes'], degree, np.random.default_rng(0))
    a, b, c = [SurfaceEigenstrapping(data, seed=s, **kwargs)(n=3) for s in (1, 1, 2)]
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_single_mode_rotation_is_a_sign():
    draws = np.array([rotations.indirect_method(1, seed=s)[0, 0] for s in range(50)])
    assert set(draws) == {-1., 1.}


def test_nearest_neighbour_rotations_are_independent_between_groups(sphere, monkeypatch):
    kwargs, _, _ = sphere
    states = []
    original = rotations.indirect_method

    def spy(n, seed=None):
        states.append(seed.get_state()[1:3])
        return original(n, seed=seed)

    monkeypatch.setattr(geometry, 'indirect_method', spy)
    geometry.gen_eigensamples(kwargs['emodes'], kwargs['evals'], mask=np.ones(600, bool), n_rotate=1, seed=0)
    first, second = states[:2]
    assert first[1] != second[1] or not np.array_equal(first[0], second[0])


@pytest.mark.parametrize('n', [1, 3])
def test_nearest_neighbour_surrogates_follow_seed(sphere, n):
    kwargs, _, degree = sphere
    data = make_map(kwargs['emodes'], degree, np.random.default_rng(0))
    a, b, c = [SurfaceEigenstrapping(data, seed=s, use_nn=True, **kwargs)(n=n) for s in (1, 1, 2)]
    assert a.reshape(n, -1).shape == (n, 600)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_find_wavelength_is_twice_fwhm(monkeypatch):
    calls = []
    monkeypatch.setattr(geometry.subprocess, 'check_output', lambda cmd, **k: calls.append(cmd) or b'FWHM: 10.5\n')
    assert geometry.find_wavelength('a surface.gii', np.ones(5), roi=np.ones(5)) == 21.0
    assert '-roi' in calls[0] and calls[0][2] == 'a surface.gii'


def test_find_wavelength_uses_the_chosen_column(tmp_path, monkeypatch):
    columns = np.arange(15, dtype='float32').reshape(3, 5)
    fname = str(tmp_path / 'data.func.gii')
    nib.save(nib.GiftiImage(darrays=[nib.gifti.GiftiDataArray(c) for c in columns]), fname)
    used = []

    def fake_wb(cmd, **kwargs):
        used.append(nib.load(cmd[3]).darrays[int(cmd[cmd.index('-column') + 1]) - 1].data)
        return b'FWHM: 10.5\n'

    monkeypatch.setattr(geometry.subprocess, 'check_output', fake_wb)
    geometry.find_wavelength('surface.gii', fname, column=2)
    geometry.find_wavelength('surface.gii', columns.T, column=3)
    assert np.array_equal(used, columns[1:])


@pytest.mark.parametrize('degrees_kept', [1, 3, 5])
def test_truncate_modes(sphere, monkeypatch, degrees_kept):
    kwargs, _, degree = sphere
    data = make_map(kwargs['emodes'], degree, np.random.default_rng(0))
    # a wavelength between those of the last group kept and the first one dropped
    w = np.mean([2 * np.pi * RADIUS / np.sqrt(d * (d + 1)) for d in (degrees_kept, degrees_kept + 1)])
    monkeypatch.setattr(geometry, 'find_wavelength', lambda *a, **k: w)
    eig = SurfaceEigenstrapping(data, truncate_modes=True, **kwargs)
    n = np.sum(degree <= degrees_kept)
    assert eig.fwhm == w and eig.num_modes == n
    assert np.array_equal(eig.evals, kwargs['evals'][:n]) and eig.emodes.shape == (600, n)
    assert eig(n=2).shape == (2, 600)


def test_truncate_modes_needs_enough_modes(sphere, monkeypatch):
    kwargs, _, degree = sphere
    data = make_map(kwargs['emodes'], degree, np.random.default_rng(0))
    monkeypatch.setattr(geometry, 'find_wavelength', lambda *a, **k: 1.0)
    with pytest.raises(RuntimeError, match='more modes'):
        SurfaceEigenstrapping(data, truncate_modes=True, **kwargs)


@pytest.mark.parametrize('s', [0.0, 1.0, 2.5])
def test_rescale_exponent_conserves_matching_energy(sphere, s):
    kwargs, _, degree = sphere
    data = make_map(kwargs['emodes'], degree, np.random.default_rng(0))
    eig = SurfaceEigenstrapping(data, seed=0, rescale_exponent=s, **kwargs)
    new = eig.emodes.T @ (eig.generate(output_modes=True) @ eig.coeffs)
    for d in range(1, DEGREES + 1):
        g = degree == d
        energy = [np.sum(eig.evals[g]**s * b[g]**2) for b in (eig.coeffs, new)]
        assert np.isclose(*energy)
        assert not np.allclose(eig.coeffs[g], new[g])


def rescale(x, target):
    return target.min() + (x - x.min()) * np.ptp(target) / np.ptp(x)


@pytest.mark.parametrize('options', [{}, {'rescale_exponent': 2.5}, {'normalize': False}])
def test_rotated_coefficients_match_rotated_modes(sphere, options):
    kwargs, _, degree = sphere
    data = make_map(kwargs['emodes'], degree, np.random.default_rng(0))
    modes, surrogate = [SurfaceEigenstrapping(data, seed=5, resample=False, **options, **kwargs).generate(output_modes=m)
                        for m in (True, False)]
    eig = SurfaceEigenstrapping(data, **kwargs)
    assert np.allclose(surrogate, rescale(modes @ eig.coeffs, data))
    assert not np.allclose(surrogate, data)


def test_rotated_coefficients_match_rotated_modes_volume(sphere):
    kwargs, _, degree = sphere
    rng = np.random.default_rng(0)
    # interpolation to voxels leaves the modes neither orthogonal nor of unit length
    emodes = kwargs['emodes'] * rng.uniform(0.5, 2, len(degree)) + 0.01 * rng.standard_normal(kwargs['emodes'].shape)
    eig = VolumetricEigenstrapping.__new__(VolumetricEigenstrapping)
    vars(eig).update(_emodes=emodes, _gram=emodes.T @ emodes, evals=kwargs['evals'], coeffs=rng.standard_normal(len(degree)), data_mean=3.0,
                     groups=[np.flatnonzero(degree == d) for d in range(1, DEGREES + 1)],
                     randomize=False, resample=False, permute=False)
    eig._rs = np.random.RandomState(5)
    modes = eig.generate(output_modes=True)
    eig._rs = np.random.RandomState(5)
    assert np.allclose(np.linalg.norm(modes, axis=0), 1)
    assert np.allclose(eig.generate(), modes @ eig.coeffs + 3)


@pytest.mark.parametrize('options', [{}, {'resample': False}])
def test_residuals_are_those_of_the_decomposition(sphere, options):
    kwargs, _, degree = sphere
    rng = np.random.default_rng(0)
    noise = 0.02 * rng.standard_normal(len(kwargs['emodes']))
    data = make_map(kwargs['emodes'], degree, rng) + noise
    plain, permuted, added = [SurfaceEigenstrapping(data, seed=5, **more, **options, **kwargs)(n=3)
                              for more in ({}, {'permute': True}, {'add_res': True})]
    modes = np.c_[np.ones(len(data)), kwargs['emodes']]
    residuals = data - modes @ np.linalg.lstsq(modes, data, rcond=None)[0]
    assert np.allclose(added - plain, residuals)
    assert np.allclose(np.sort(permuted - plain), np.sort(residuals))
    assert not np.allclose(permuted - plain, residuals)


def test_homogeneity_test(sphere):
    kwargs, xyz, degree = sphere
    rng = np.random.default_rng(3)
    labels = 1 + (xyz[:, 0] > 0) + 2 * (xyz[:, 1] > 0)

    def pvalue(gain):
        eig = SurfaceEigenstrapping(make_map(kwargs['emodes'], degree, rng) * gain, seed=0, **kwargs)
        p, z = eig.homogeneity_test(labels, n=39)
        assert z.shape == (2, 4)
        return p

    # 60 homogeneous maps at a nominal 10%: more than 14 rejections has probability < .001
    assert np.sum([pvalue(1.0) <= .1 for _ in range(60)]) <= 14
    assert np.sum([pvalue(np.exp(1.5 * xyz[:, 0])) <= .1 for _ in range(10)]) >= 9


def test_compare_maps_both_reports_larger_p(monkeypatch):
    monkeypatch.setattr(stats, 'compare_maps', lambda src, trg, nulls: (0.3, {'a': 0.01, 'b': 0.2}[nulls]))
    assert stats.compare_maps_both('x', 'y', 'a', 'b') == (0.3, 0.2, (0.01, 0.2))


@pytest.fixture(scope='module')
def uneven_surface(sphere, tmp_path_factory):
    """ellipsoid with a hole and unequal vertex areas, with modes calculated by the toolbox"""
    kwargs, xyz, _ = sphere
    img = nib.load(kwargs['surface'])
    img.darrays[0].data = (RADIUS * xyz * [1, 1, 3]).astype('float32')
    fname = str(tmp_path_factory.mktemp('surf') / 'ellipsoid.surf.gii')
    nib.save(img, fname)
    mask = (xyz[:, 0] < 0.8).astype(int)
    evals, emodes = geometry.calc_surface_eigenmodes(fname, mask, num_modes=35)
    return dict(surface=fname, medial=mask), evals, emodes


def test_mass_coefficients_ignore_other_modes(uneven_surface):
    kwargs, evals, emodes = uneven_surface
    beta = np.random.default_rng(0).standard_normal(24)
    data = emodes[:, :24] @ beta + 3 * emodes[:, 30]
    kwargs = dict(kwargs, evals=evals[:24], emodes=emodes[:, :24])

    eig = SurfaceEigenstrapping(data, decomp_method='mass', **kwargs)
    assert np.allclose(eig._emodes.T @ eig.mass @ eig._emodes, np.eye(24), atol=1e-4)
    assert np.allclose(eig.coeffs, beta, atol=1e-3)
    assert np.sum(np.isfinite(eig(n=2)), axis=1).tolist() == [kwargs['medial'].sum()] * 2
    # least squares does not separate them
    assert not np.allclose(SurfaceEigenstrapping(data, **kwargs).coeffs, beta, atol=0.1)


@pytest.mark.parametrize('options', [{}, {'resample': False}, {'decomp_method': 'mass'}])
def test_surrogates_follow_mean_of_map(uneven_surface, options):
    kwargs, evals, emodes = uneven_surface
    data = emodes @ np.random.default_rng(0).standard_normal(35)

    def surrogates(data, **more):
        return SurfaceEigenstrapping(data, evals=evals, emodes=emodes, seed=0, **kwargs, **options, **more)(n=3)

    shift = 20 * data.std()
    assert np.allclose(surrogates(data + shift), surrogates(data) + shift, equal_nan=True)
    if not options:
        # least squares fits part of the mean with the modes
        assert not np.allclose(surrogates(data + shift, demean=False), surrogates(data, demean=False) + shift,
                               atol=data.std() / 10, equal_nan=True)


def test_power_for_truncation_ignores_mean(uneven_surface):
    kwargs, evals, emodes = uneven_surface
    data = emodes[:, :8] @ np.ones(8)
    args = kwargs['surface'], data + 20 * data.std(), emodes, evals, kwargs['medial'].astype(bool)
    options = dict(per_spectrum=0.95, find_group_only=True)
    assert geometry.truncate_emodes(*args, **options) == 2
    assert geometry.truncate_emodes(*args, **options, demean=False) > 2


def test_mass_needs_a_surface(uneven_surface):
    kwargs, evals, emodes = uneven_surface
    with pytest.raises(ValueError, match='`surface` must be given'):
        SurfaceEigenstrapping(emodes[:, 0], evals=evals, emodes=emodes, medial=kwargs['medial'], decomp_method='mass')
    with pytest.raises(ValueError, match='only available for surfaces'):
        VolumetricEigenstrapping(None, 'volume.nii.gz', decomp_method='mass')
