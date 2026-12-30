"""
Checking surrogate maps against the original map. Use :func:`surface_fit` or
:func:`volumetric_fit` to find how many modes are needed to capture its variogram.
"""

from brainspace.null_models.variogram import SampledSurrogateMaps
import matplotlib.pyplot as plt
from netneurotools.stats import efficient_pearsonr
import numpy as np

from . import SurfaceEigenstrapping, VolumetricEigenstrapping
from .dataio import dataio

eigen_args = ['surface', 'evals', 'emodes',
               'num_modes', 'save_surface',
               'seed', 'decomp_method', 'medial',
               'randomize', 'find_optimal', 'resample',
               'step', 'n_jobs', 'use_cholmod', 'permute',
               'distribution', 'shuffle', 'gen_rotations',
               'add_res']

var_args = ['ns', 'pv', 'nh', 'knn']

# variograms are slow to compute, and the average over this many is stable
MAX_VARIOGRAMS = 50

SURROGATE_COLOR = '#377eb8'

def _split_params(params):
    """ Separate the arguments for making surrogates from those for variograms """
    return [{name: params[name] for name in names if name in params}
            for names in (eigen_args, var_args)]

def _variograms(x, surrs, D, index, **params):
    """
    Variograms of a map and its surrogates. Each surrogate is paired with the map
    at the same random sample of vertices.

    Returns
    -------
    distance : np.ndarray of shape (nh,)
        Distances at which the variograms are evaluated
    empirical, surrogate : np.ndarray of shape (n_variograms, nh)
        Variograms of the map and of the surrogates

    """
    model = SampledSurrogateMaps(**params).fit(D, index)
    curves = []
    for surr in surrs[:MAX_VARIOGRAMS]:
        rows = model.sample(len(x))
        distance = model._dist[rows]
        near = distance < np.percentile(distance, model.pv)
        for brain_map in (x, surr):
            v = model.compute_variogram(model._check_map(brain_map), rows)
            curves.append(model.smooth_variogram(distance[near], v[near]))
    
    return model.h, np.array(curves[::2]), np.array(curves[1::2])

def _plot_fit(x, surrs, D, index, **params):
    """ Plot variograms, correlations with `x` and residuals of the surrogates """
    fig, (left, middle, right) = plt.subplots(ncols=3, figsize=(15, 5), tight_layout=True)
    
    distance, empirical, surrogate = _variograms(x, surrs, D, index, **params)
    mean, sd = surrogate.mean(axis=0), surrogate.std(axis=0)
    left.fill_between(distance, mean - sd, mean + sd, color=SURROGATE_COLOR, alpha=0.3, lw=0)
    left.plot(distance, mean, color=SURROGATE_COLOR, label='Surrogates (mean, SD)')
    left.plot(distance, empirical.mean(axis=0), 'ko', mfc='none', ms=5, label='Original map')
    left.set(title='Variogram', xlabel='Distance', ylabel='Semivariance')
    left.legend(frameon=False)
    
    correlations = efficient_pearsonr(x, surrs.T, nan_policy='omit')[0]
    middle.hist(correlations, bins=np.linspace(-1, 1, max(11, len(surrs) // 10)),
                color=SURROGATE_COLOR, alpha=0.7)
    middle.axvline(correlations.mean(), color='r', ls='--', label='Mean')
    middle.set(title='Correlation with original map', xlabel='Correlation', ylabel='Surrogates')
    middle.legend(frameon=False)
    
    for surr in surrs:
        right.hist(x - surr, bins=50, histtype='stepfilled', alpha=0.5)
    right.set(title='Residuals', xlabel='Original map - surrogate', ylabel='Vertices')
    
    for ax in (left, middle, right):
        ax.spines[['top', 'right']].set_visible(False)
    
    plt.show()

def surface_fit(x, D=None, index=None, nsurrs=10, num_modes=100, return_data=False, 
                extra_diags=False, surrs=None, **params):
    """
    Generate surrogates of a surface map with :class:`eigenstrapping.SurfaceEigenstrapping`
    and plot how well they match it. This shows whether `num_modes` is large
    enough. From left to right, the panels show:
        1. the variograms of the map and the surrogates
        2. the correlations of the surrogates with the map
        3. the differences between the map and each surrogate

    Parameters
    ----------
    x : np.ndarray of shape (N,)
        Original map
    D, index : np.ndarray or np.memmap of shape (N, N)
        Distances from each vertex in increasing order, and the vertices that
        they belong to. See :func:`eigenstrapping.datasets.txt2memmap`
    nsurrs : int, optional
        Number of surrogates. Default 10
    num_modes : int, optional
        Number of modes used to make the surrogates. Default 100
    return_data : bool, optional
        Return the surrogates. Default False
    extra_diags : bool, optional
        Not used
    surrs : np.ndarray of shape (nsurrs, N) or str, optional
        Array or file with surrogates to plot, instead of generating new ones
    **params
        Any other arguments of :class:`eigenstrapping.SurfaceEigenstrapping`,
        which needs either `surface`, or `emodes` and `evals`, and the arguments
        `ns`, `pv`, `nh` and `knn` of
        :class:`brainspace.null_models.variogram.SampledSurrogateMaps`

    Returns
    -------
    np.ndarray of shape (nsurrs, N)
        The surrogates, if `return_data` is True

    """
    eigen_params, var_params = _split_params(params)
    if surrs is None:
        surrs = SurfaceEigenstrapping(x, num_modes=num_modes, **eigen_params)(n=nsurrs)
    surrs = np.atleast_2d(dataio(surrs))
    
    print('Surrogates computed, computing stats...')
    _plot_fit(x, surrs, D, index, **var_params)
    
    if return_data:
        return surrs

def volumetric_fit(x, volume, nsurrs=10, num_modes=100, 
                   return_data=False, extra_diags=False, **params):
    """
    Generate surrogates of a map in a volume with
    :class:`eigenstrapping.VolumetricEigenstrapping` and plot how well they
    match it. The panels are those of :func:`surface_fit`.

    Parameters
    ----------
    x : str
        File with the original map
    volume : str
        File with the mask of the region, which is 1 inside it and 0 elsewhere
    nsurrs : int, optional
        Number of surrogates. Default 10
    num_modes : int, optional
        Number of modes used to make the surrogates. Default 100
    return_data : bool, optional
        Return the surrogates. Default False
    extra_diags : bool, optional
        Not used
    **params
        Any other arguments of :class:`eigenstrapping.VolumetricEigenstrapping`,
        and the arguments `ns`, `pv`, `nh` and `knn` of
        :class:`brainspace.null_models.variogram.SampledSurrogateMaps`

    Returns
    -------
    np.ndarray of shape (nsurrs, N)
        The surrogates, if `return_data` is True

    """
    eigen_params, var_params = _split_params(params)
    eigen = VolumetricEigenstrapping(data=x, volume=volume, num_modes=num_modes, **eigen_params)
    surrs = np.atleast_2d(eigen(n=nsurrs))
    
    masked_data, D, index = eigen.calculate_distance_matrix(return_data=True)
    _plot_fit(masked_data, surrs, D, index, **var_params)
    
    if return_data:
        return surrs
