import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from eigenstrapping import SurfaceEigenstrapping, auto, compare_maps_auto, stats


@pytest.fixture(scope='module')
def ellipsoid():
    """surface, and a function that makes maps on it from its modes"""
    n = 1500
    z = 1 - (2 * np.arange(n) + 1) / n
    phi = np.pi * (1 + 5**.5) * np.arange(n)
    r = np.sqrt(1 - z**2)
    sphere = np.c_[r * np.cos(phi), r * np.sin(phi), z]
    surface = sphere * [45, 80, 50], ConvexHull(sphere).simplices
    evals, emodes, area = auto.surface_modes(*surface)

    def make(seed, k=1, slope=1.5):
        return (emodes @ (np.random.default_rng(seed).standard_normal((len(evals), k)) * evals[:, None]**(-slope / 2))).T
    return surface, make, (evals, emodes, area), z


def test_fsaverage5_without_its_medial_wall_gets_960_modes():
    # 9,354 vertices on the left and 9,361 on the right, and room for a few hundred more without data
    assert [auto._complete_groups(n) for n in (9361, 9354, 8900)] == [30, 30, 30]


def test_modes_solve_the_generalised_eigenproblem(ellipsoid):
    surface, _, (evals, emodes, area), _ = ellipsoid
    stiffness, _ = auto._stiffness_and_mass(*surface)
    assert np.allclose(emodes.T @ (area[:, None] * emodes), np.eye(len(evals)), atol=1e-10)
    assert np.allclose(stiffness @ emodes, area[:, None] * emodes * evals, atol=1e-8)


def test_surrogates_agree_with_the_toolbox(ellipsoid, monkeypatch):
    surface, make, (evals, emodes, _), _ = ellipsoid
    a, b = make(0, 2)
    b = b + 0.5 * a
    # the exponent of 1 in the toolbox, in place of the curve fitted to the spectrum
    monkeypatch.setattr(auto, '_spectrum', lambda a, surface: (np.exp(-surface.log_evals / 2)[:, None], 1.0))
    result = compare_maps_auto(a, b, surface, n=4000)
    for x, y, p in zip((a, b), (b, a), result.pvalues):
        null = SurfaceEigenstrapping(x, evals=evals, emodes=emodes, num_modes=len(evals), resample=False, seed=1)(n=4000)
        assert abs(p - (np.abs(stats.pearsonr(null, y)) >= abs(result.r)).mean()) < 0.04
    assert result.r == pytest.approx(np.corrcoef(a, b)[0, 1])
    assert result.pvalue >= max(result.pvalues)


@pytest.mark.parametrize('power, tolerance', [(lambda x: x**-1.0, 0.1), (lambda x: x**-3.0, 0.1),
                                              (lambda x: np.exp(-x / 6), 0.2), (lambda x: x**-2.5 + 1e-3, 0.1)])
def test_spectrum_is_estimated_from_the_map(ellipsoid, power, tolerance):
    (vertices, faces), _, modes, _ = ellipsoid
    surface = auto._prepare(vertices, faces, *modes)
    relative = modes[0] / modes[0][0]
    true = np.sqrt(power(relative))
    rng = np.random.default_rng(0)
    for g in surface.groups[:3]:                          # these hold most of the variance
        ratio = [auto._spectrum(rng.standard_normal(len(true)) * true, surface)[0][g, 0] for _ in range(40)]
        ratio = np.exp(np.log(ratio).mean(axis=0) - np.log(true[g]) + np.log(true[g]).mean())
        assert np.allclose(ratio, 1, atol=tolerance)


def test_fine_detail_outside_the_modes_does_not_hide_an_association(ellipsoid):
    surface, make, _, _ = ellipsoid
    a, b = make(8, 2, slope=2.5)
    b = a + 0.3 * b
    noise = np.random.default_rng(0).standard_normal((2, len(a))) * a.std()
    clean = compare_maps_auto(a, b, surface, n=199)
    noisy = compare_maps_auto(a + noise[0], b + noise[1], surface, n=199)
    assert noisy.r < 0.7 * clean.r and noisy.r_modes > 0.8 * clean.r
    assert clean.pvalue <= 0.05 and noisy.pvalue <= 0.05
    assert max(noisy.explained) < 0.8 and any('Finer detail' in note for note in noisy.notes)


def test_order_sign_and_units_do_not_matter(ellipsoid):
    surface, make, _, _ = ellipsoid
    a, b = make(1, 2)
    first = compare_maps_auto(a, b, surface, n=99)
    for other in (compare_maps_auto(b, a, surface, n=99), compare_maps_auto(1e6 * a + 1e5, -1e-6 * b, surface, n=99)):
        assert other.pvalue == first.pvalue
        assert abs(other.r) == pytest.approx(abs(first.r))


def test_missing_data_is_found(ellipsoid):
    surface, make, _, z = ellipsoid
    a, b = make(2, 2)
    wall = z > 0.8
    results = []
    for value in (np.nan, 0.0, -7.0):
        x = a.copy()
        x[wall] = value
        results.append(compare_maps_auto(x, b, surface, n=99))
    assert {r.n_vertices for r in results} == {(~wall).sum()}
    assert len({r.pvalue for r in results}) == 1


def test_strict_rule_unless_one_map_is_clearly_even(ellipsoid):
    surface, make, _, z = ellipsoid
    a, b = make(4, 2)
    sd = np.exp(1.5 * z)
    one = compare_maps_auto(a * sd, b, surface, n=199)
    both = compare_maps_auto(a * sd, b * sd, surface, n=199)
    assert one.homogeneity[0] <= 0.05 and one.homogeneity[1] > 0.3
    assert not one.both_uneven and one.pvalue == max(one.pvalues)
    assert both.both_uneven and both.pvalue == max(both.pvalues + both.studentised)


def test_shared_variance_pattern_is_not_reported_as_an_association(ellipsoid):
    surface, make, _, z = ellipsoid
    sd = np.exp(2.5 * z)
    results = [compare_maps_auto(*(make(100 + s, 2, slope=2.0) * sd), surface, n=99) for s in range(60)]
    naive = np.mean([r.pvalues[0] <= 0.05 for r in results])
    assert naive > 0.15
    assert np.mean([r.pvalue <= 0.05 for r in results]) <= 0.1


def test_summary_of_a_correlation_that_does_not_hold_evenly(ellipsoid):
    surface, make, _, _ = ellipsoid
    result = compare_maps_auto(*make(4, 2), surface, n=19)
    result.pvalues, result.studentised, result.pvalue, result.both_uneven = (0.01, 0.02), (0.3, 0.2), 0.3, True
    assert 'inconclusive' in str(result) and 'no evidence' not in str(result)
    result.pvalues = (0.01, 0.2)
    assert 'inconclusive' not in str(result) and 'no evidence' in str(result)


def test_eta_is_the_margin_of_a_significant_result(ellipsoid):
    surface, make, _, _ = ellipsoid
    a, b = make(4, 2)
    strong = compare_maps_auto(a, a + 0.2 * b, surface, n=99)
    assert strong.pvalue == 0.01 and strong.eta > 1
    assert 'eta' not in str(strong)
    none = compare_maps_auto(a, b, surface, n=99)
    assert none.pvalue > 0.05 and none.eta == 0


def test_summary_reports_the_heterogeneity_check(ellipsoid):
    surface, make, _, _ = ellipsoid
    result = compare_maps_auto(*make(4, 2), surface, n=19)
    result.homogeneity, result.both_uneven = (0.1, 0.6), False
    assert 'Map A: not passed' in str(result) and 'Map B: passed' in str(result)
    assert 'studentised' not in str(result)
    result.homogeneity, result.both_uneven = (0.1, 0.2), True
    result.pvalues, result.pvalue = (0.01, 0.02), 0.02
    assert 'studentised T). It did.' in str(result)
    result.pvalue = 0.3
    assert 'studentised T). It did not.' in str(result)
    result.pvalues = (0.01, 0.2)
    assert str(result).split('studentised T).')[1].startswith('\n')


@pytest.mark.parametrize('case, message', [
    ('both hemispheres', 'one at a time'), ('wrong length', 'vertices'), ('parcellated', 'parcellated'),
    ('thresholded', 'threshold'), ('constant', 'flat|same value|finite|data on only')])
def test_unsuitable_maps_are_refused(ellipsoid, case, message):
    surface, make, _, _ = ellipsoid
    a, b = make(5, 2)
    label = auto._regions(surface[0], 50)
    bad = {'both hemispheres': np.r_[a, a], 'wrong length': a[:-1],
           'parcellated': np.array([a[label == i].mean() for i in range(50)])[label],
           'thresholded': np.where(a > a.std(), a, 0), 'constant': np.ones_like(a)}[case]
    with pytest.raises(ValueError, match=message):
        compare_maps_auto(bad, b, surface, n=19)


def test_saved_modes_are_used_only_for_their_surface(ellipsoid, tmp_path, monkeypatch):
    surface, make, _, z = ellipsoid
    a, b = make(6, 2)
    file = tmp_path / 'modes.npz'
    calls = []
    calculate = auto.surface_modes
    monkeypatch.setattr(auto, 'surface_modes', lambda *args: calls.append(1) or calculate(*args))
    first = compare_maps_auto(a, b, surface, file, n=99)
    again = compare_maps_auto(a, b, surface, file, n=99)
    assert len(calls) == 1 and again.pvalue == first.pvalue
    compare_maps_auto(np.where(z > 0.8, np.nan, a), b, surface, file, n=99)
    assert len(calls) == 2

    file.write_text('something else')
    with pytest.raises(ValueError, match='left as it is'):
        compare_maps_auto(a, b, surface, file, n=99)
    assert file.read_text() == 'something else'


def test_command_runs_from_a_copy_without_the_toolbox(ellipsoid, tmp_path):
    (vertices, faces), make, _, _ = ellipsoid
    a, b = make(7, 2).astype('float32')
    array = nib.gifti.GiftiDataArray
    nib.save(nib.GiftiImage(darrays=[array(vertices.astype('float32'), intent='NIFTI_INTENT_POINTSET'),
                                     array(faces.astype('int32'), intent='NIFTI_INTENT_TRIANGLE')]),
             str(tmp_path / 's.surf.gii'))
    nib.save(nib.GiftiImage(darrays=[array(a)]), str(tmp_path / 'a.func.gii'))
    np.savetxt(tmp_path / 'b.txt', b)
    # packages that only the rest of the toolbox needs are made impossible to import
    (tmp_path / 'sitecustomize.py').write_text(
        'import sys\nfor name in ("lapy", "neuromaps", "brainspace", "nilearn", "sklearn", "matplotlib", "pandas"):\n'
        '    sys.modules[name] = None\n')
    command = [sys.executable, str(ROOT / 'compare_maps.py'), 'a.func.gii', 'b.txt', 's.surf.gii', '-n', '99']
    done = subprocess.run(command + ['--json', 'out.json'], cwd=str(tmp_path), env={'PYTHONPATH': str(tmp_path)},
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert done.returncode == 0, done.stderr
    saved = json.loads((tmp_path / 'out.json').read_text())
    expected = compare_maps_auto(str(tmp_path / 'a.func.gii'), str(tmp_path / 'b.txt'), str(tmp_path / 's.surf.gii'), n=99)
    assert saved['pvalue'] == expected.pvalue
    assert f'r = {expected.r:.3f}' in done.stdout

    wrong = subprocess.run(command[:2] + ['s.surf.gii', 'b.txt', 'a.func.gii'], cwd=str(tmp_path),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert wrong.returncode == 1 and wrong.stderr.startswith('Error:') and 'Traceback' not in wrong.stderr
