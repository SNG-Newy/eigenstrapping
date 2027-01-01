# Changelog

## Unreleased

### Added

- `compare_maps_auto`: tests whether two maps are associated, with no settings to choose. It randomises each map in turn and reports the larger p-value, estimates the spectrum from the maps in place of `rescale_exponent`, finds missing data, and tests both maps for homogeneity. Unless at least one map clearly passes, the association also has to hold evenly over 24 regions of the surface.
- `compare_maps.py`: the same test as a command that runs from a copy of the repository, without installing the toolbox. It needs only NumPy, SciPy and NiBabel. After installation the command is `eigenstrapping-compare`.

## 0.2 (1 January 2027)

### Changed

- The licence is CC BY-NC 4.0 for the whole repository. Before, `LICENSE` had the text of GPLv3, `README.rst` named CC BY-NC-SA 4.0 and `pyproject.toml` named BSD. `NOTICE.md` lists the code that comes from other projects.
- Surrogates are made by rotating the coefficients of the map instead of the modes. The same rotations give the same surrogate, and generating a surrogate is 7 to 29 times faster (9,354 vertices, 99 to 2,499 modes).
- `SurfaceEigenstrapping` and `VolumetricEigenstrapping` subtract the mean of the map before they calculate its coefficients, and the surrogates keep the mean. The modes leave out the constant mode, so least squares had fitted part of the mean with the other modes. Results for maps with a mean of zero are the same. In simulations with a mean of 5 SD, the false positive rate at a nominal 0.05 was 0.38 before and 0.07 now. `demean=False` gives the earlier behaviour.
- `geometry.find_wavelength` returns 2 × FWHM, the rule in the published supplement. It had returned 2π × FWHM since November 2024, which keeps fewer modes. This affects results that used `truncate_modes=True`, `truncate_emodes` or `find_wavelength`.
- `seed` now also controls the rotations in `SurfaceEigenstrapping` and `VolumetricEigenstrapping`. Before, it did not, so surrogates from a given seed will differ from earlier versions.
- `geometry.gen_eigensamples` respects `seed` and uses a separate random stream for each surrogate.
- `netneurotools` and `parspin` are no longer needed. Current versions of `netneurotools` do not have a module that both used, so `eigenstrapping` could not be imported after a new installation. `spatial.make_correlated_xy` gives the same vectors for the same seed, and warns if it cannot reach the requested correlation.
- `neuromaps` 0.0.7 or later is needed, since earlier versions do not work with current versions of SciPy.
- Amplitude adjustment in `VolumetricEigenstrapping` gives surrogates the values of the original map, as in the published method and `SurfaceEigenstrapping`. Before, they had the values of the map reconstructed from the modes, which has a lower variance. This changes surrogates made with the default options ([#15](https://github.com/SNG-Newy/eigenstrapping/issues/15)).
- `permute` and `add_res` in `SurfaceEigenstrapping` add the residuals of the decomposition, as in the published method and `VolumetricEigenstrapping`. Since November 2024 they had added the difference between the map and the surrogate, so `add_res=True` returned the original map. Surrogates made without these options are the same ([#15](https://github.com/SNG-Newy/eigenstrapping/issues/15)).

### Added

- `SurfaceEigenstrapping.homogeneity_test`: tests whether the variance and smoothness of a map differ between regions by more than the surrogates allow.
- `stats.compare_maps_both`: the larger of the two p-values from randomising each map in turn. It is valid if either map is modelled correctly.
- `rescale_exponent` in `SurfaceEigenstrapping`. The default of 1 is the published method.
- `decomp_method='mass'` in `SurfaceEigenstrapping`, and `geometry.surface_mass_matrix`: calculates the coefficients with the mass matrix of the surface, in which the modes are orthonormal. The coefficients then do not depend on which other modes are used. The default is still ordinary least squares, as in the published method.
- `rotations.rotate_coefficients`: rotates coefficients within each eigengroup.

### Fixed

- `truncate_modes=True` in `SurfaceEigenstrapping` runs.
- `find_wavelength` accepts `roi`, `column` and file paths that contain spaces.
- `use_nn=True` and `eigen_perms` in `SurfaceEigenstrapping` run, and follow `seed`.
- `truncate_emodes` uses `mask` and raises the intended error.
- Eigengroups with one mode are multiplied by a random sign.
- `stats.pearsonr` accepts inputs with different numbers of maps, and leaves out NaNs separately for each pair of maps. Before, one NaN made the correlations of that map NaN.
- `datasets.txt2memmap` accepts `maskfile`.
- `datasets.fetch_data` accepts 'all' for `den` and `res`, and the example loaders use `data_dir`.
- `utils.get_schaefer` returns the 17-network atlas for `networks='17'`. Before, it always returned the 7-network atlas.
- `datasets.txt2memmap` writes files that can be read with current versions of NumPy.
- `fit.surface_fit` accepts the name of a file as `surrs`.
- `VolumetricEigenstrapping`:
  - `evals` and `emodes` can be given, `data` can be a `nibabel` image or an array, and `eigen_spectrum` and `surfplot` run.
  - `label` can have more than one digit, or be a list if `aseg=True`.
  - The four options for `normalization` rescale the eigenvalues and give the same surrogates. Before, 'number' and 'volume' put the modes on the wrong voxels, 'constant' did nothing and 'area' did not run.
  - Data on a different grid from the ROI raises an error. Before, it printed a message and continued.
  - `resample_data` accepts one map and keeps several maps separate, and `project_to_tetra` uses the coordinates of the mesh.
  - `verbose=False` no longer turns off all later printing.
  - `use_cholmod` can be set.
- `geometry.make_tetra` accepts paths that contain spaces and files in the current folder.
- `decomp_method='matrix_separate'` accepts one map. Before, all of its coefficients were zero.

### Rewritten

- `dataio`, `datasets` and `fit`, and the correlation functions in `stats`, have new code. Their names, arguments and results are the same, apart from the fixes above and the look of the plots from `fit`.
