import shlex
import subprocess
import sys
from itertools import permutations
from pathlib import Path
import matplotlib
import nibabel as nib
import numpy as np
import pytest
from nibabel.freesurfer.mghformat import MGHHeader

sys.path.append(str(Path(__file__).resolve().parents[1]))
from eigenstrapping import VolumetricEigenstrapping, base, geometry

matplotlib.use('Agg')
AFFINE = np.array([[-2., 0, 0, 30], [0, 2, 0, -40], [0, 0, 2, 10], [0, 0, 0, 1]])


def write_tetra(volume, label=None, **_):
    """Stand-in for FreeSurfer and Gmsh: a mesh with its vertices at the centres of the voxels"""
    img = nib.load(volume)
    voxels = np.argwhere(np.isin(img.get_fdata(), label))
    number = {tuple(v): i for i, v in enumerate(voxels)}
    tetra = []
    for corner in voxels:
        for order in permutations(range(3)):
            path = corner + np.vstack([np.zeros(3, int), np.cumsum(np.eye(3, dtype=int)[list(order)], axis=0)])
            if all(tuple(v) in number for v in path):
                tetra.append([number[tuple(v)] for v in path])
    header = MGHHeader()
    header.set_data_shape(img.shape)
    header.set_zooms(img.header.get_zooms())
    points = nib.affines.apply_affine(header.get_vox2ras_tkr(), voxels)
    fname = volume + '.tetra.vtk'
    with open(fname, 'w') as f:
        f.write(f'# vtk DataFile Version 2.0\ntest\nASCII\nDATASET POLYDATA\nPOINTS {len(points)} float\n')
        np.savetxt(f, points, fmt='%g')
        f.write(f'POLYGONS {len(tetra)} {5 * len(tetra)}\n')
        np.savetxt(f, np.insert(tetra, 0, 4, axis=1), fmt='%d')
    return fname


@pytest.fixture
def volume(tmp_path, monkeypatch):
    """image with two touching structures, and a rough map on one of them"""
    monkeypatch.setattr(base, 'make_tetra', write_tetra)
    roi = np.zeros((12, 13, 14), dtype='int16')
    roi[2:8, 3:8, 4:11] = 17
    roi[8:10, 3:8, 4:11] = 53
    fname = str(tmp_path / 'roi.nii.gz')
    nib.save(nib.Nifti1Image(roi, AFFINE), fname)
    x, y, z = np.argwhere(roi == 17).T
    data = np.sin(x) + np.cos(0.8 * y) * z / 5 + 0.3 * np.random.default_rng(0).standard_normal(len(x))
    return fname, roi, data


def test_modes_can_be_given(volume):
    fname, _, data = volume
    eig = VolumetricEigenstrapping(data, fname, label=17, num_modes=30, seed=0)
    args = dict(label=17, seed=0, evals=eig.evals, emodes=eig.emodes)
    assert np.array_equal(VolumetricEigenstrapping(data, fname, **args)(n=2), eig(n=2))
    assert len(VolumetricEigenstrapping(data, fname, num_modes=10, **args).coeffs) == 10

    with pytest.raises(ValueError, match='row for each'):
        VolumetricEigenstrapping(data, fname, **dict(args, emodes=eig.emodes[1:]))
    with pytest.raises(ValueError, match='constant mode'):
        VolumetricEigenstrapping(data, fname, **dict(args, evals=eig.evals - eig.evals[0]))


def test_data_formats(volume, tmp_path):
    fname, roi, data = volume
    array = np.zeros(roi.shape)
    array[roi == 17] = data
    image = nib.Nifti1Image(array, AFFINE)
    nib.save(image, str(tmp_path / 'data.nii.gz'))
    np.savetxt(str(tmp_path / 'data.txt'), data)
    for form in (data, array, image, str(tmp_path / 'data.nii.gz'), str(tmp_path / 'data.txt')):
        assert np.allclose(VolumetricEigenstrapping(form, fname, label=17, num_modes=10).masked_data, data)

    moved = AFFINE.copy()
    moved[0, 3] += 2
    with pytest.raises(ValueError, match='same shape and affine'):
        VolumetricEigenstrapping(nib.Nifti1Image(array, moved), fname, label=17)
    with pytest.raises(ValueError, match='one value for each'):
        VolumetricEigenstrapping(data[1:], fname, label=17)


@pytest.mark.parametrize('normalization, size', [('number', 210), ('volume', 1680), ('constant', 500), ('area', None)])
def test_normalization_only_rescales_eigenvalues(volume, normalization, size):
    fname, _, data = volume
    eig = VolumetricEigenstrapping(data, fname, label=17, num_modes=20)
    norm = VolumetricEigenstrapping(data, fname, label=17, num_modes=20, normalization=normalization, normalization_factor=500)
    # a box of 10 x 8 x 12 mm between the centres of the outer voxels
    squared_length = size**(2 / 3) if size else 2 * (10 * 8 + 10 * 12 + 8 * 12)
    assert np.allclose(norm.evals, eig.evals * squared_length, rtol=1e-3)
    assert np.allclose(norm.reconstructed_data, eig.reconstructed_data, atol=1e-3)


def test_labels_are_combined(volume):
    fname, roi, _ = volume
    data = np.random.default_rng(0).standard_normal((roi > 0).sum())
    eig = VolumetricEigenstrapping(data, fname, label=[17, 53], aseg=True, num_modes=10)
    assert np.array_equal(eig.mask, roi > 0)
    assert eig(n=2).shape == (2, len(data))


def test_mesh_commands(tmp_path, monkeypatch):
    commands = []

    def run(cmd, **_):
        commands.append(shlex.split(cmd))
        if commands[-1][0] in ('mri_mc', 'gmsh'):
            Path('tmp_surface.vtk' if commands[-1][0] == 'mri_mc' else 'aseg.nii.gz.tetra.vtk').touch()
        elif commands[-1][0] != 'mri_binarize':
            subprocess.run(cmd, shell=True, check=True)

    monkeypatch.setattr(geometry, '_suppress', run)
    (tmp_path / 'my data').mkdir()
    monkeypatch.chdir(tmp_path / 'my data')
    stdout = sys.stdout
    assert geometry.make_tetra('aseg.nii.gz', label=[17, 53], aseg=True, verbose=False) == 'aseg.nii.gz.tetra.vtk'
    assert commands[0][1:6] == ['--i', 'aseg.nii.gz', '--match', '17', '53']
    assert commands[1][-1] == str(Path.cwd() / 'tmp_surface.vtk')
    assert sys.stdout is stdout


def test_maps_move_between_voxels_and_mesh(volume):
    fname, roi, data = volume
    eig = VolumetricEigenstrapping(data, fname, label=17, num_modes=10)
    on_mesh = eig.project_to_tetra(eig.tetra, data)
    assert np.allclose(on_mesh, eig.project_to_tetra(eig.tetra, eig.data_array))
    one = eig.resample_data(on_mesh, method='nearest')
    assert np.allclose(one[roi == 17], data) and not one[roi != 17].any()
    two = eig.resample_data(np.c_[on_mesh, -on_mesh], method='nearest')
    assert np.allclose(two[..., 0], one) and np.allclose(two[..., 1], -one)


def test_plots(volume):
    fname, _, data = volume
    eig = VolumetricEigenstrapping(data, fname, label=17, num_modes=10)
    power = eig.eigen_spectrum(show=False)[1].lines[0].get_ydata()
    assert np.allclose(power, eig.coeffs**2 / np.sum(eig.coeffs**2))
    eig.surfplot(data)


def test_amplitude_adjustment_and_residuals(volume):
    fname, _, data = volume
    eig = VolumetricEigenstrapping(data, fname, label=17, num_modes=20, seed=0)
    adjusted = eig(n=2)
    assert np.allclose(np.sort(adjusted), np.sort(data))
    permuted = VolumetricEigenstrapping(data, fname, label=17, evals=eig.evals, emodes=eig.emodes, seed=0, permute=True)(n=2)
    assert np.allclose(np.sort(permuted - adjusted), np.sort(data - eig.reconstructed_data))


def test_matrix_separate_accepts_one_map(volume):
    fname, _, data = volume
    eig = VolumetricEigenstrapping(data, fname, label=17, num_modes=20)
    other = VolumetricEigenstrapping(data, fname, label=17, evals=eig.evals, emodes=eig.emodes, decomp_method='matrix_separate')
    assert np.allclose(other.coeffs, eig.coeffs)
