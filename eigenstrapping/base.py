#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Eigenmode resampling on the cortex
"""

from .utils import (
    _get_eigengroups,
    eigen_decomposition,
    normalize_data,
    )

import os

from .geometry import (calc_surface_eigenmodes, 
                       get_tkrvox2ras,
                       make_tetra,
                       spin_single,
                       gen_eigensamples,
                       truncate_emodes,
                       surface_mass_matrix)

import copy
from contextlib import nullcontext, redirect_stdout
from io import StringIO

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from nilearn import plotting
from .dataio import is_string_like, dataio, load_surface
import tempfile
from joblib import Parallel, delayed
from sklearn.utils.validation import check_random_state
from scipy.stats import normaltest
import nibabel as nib
from lapy import TetMesh, Solver
from scipy.interpolate import griddata
from scipy.spatial.distance import cdist
from sklearn.linear_model import LinearRegression
from .rotations import rotate_matrix, rotate_coefficients

cmap = plt.get_cmap('viridis')

norm_types = ['volume', 'constant', 'area', 'number']

global methods
methods = [
    'matrix',
    'regression',
    'mass',
    ]

def eigengroup_wavelength(mode, radius=60.0, group=False):
    """
    Returns the approximate wavelength of a mode given a radius of the surface
    (radii are approximated for non-spherical surfaces, default 60mm). Radius is 
    specified in mm. Based on the degenerate solution of the Laplace-Beltrami
    operator on a sphere in [1]:
        
                        2 * pi * radius
        wavelength ~= ---------------------
                      [ l ( l + 1 ) ] ^ 1/2

    Parameters
    ----------
    mode : int
        Mode at which to return the (approximate) wavelength.
    radius : float, default 60.0
        The (approximate) radius of the surface, measured in millimeters.
    group : bool, default False
        Return the group membership of `mode`.

    Returns
    -------
    float
        Approximate wavelength of `mode` in mm.
    if group is True: int
        Group membership of `mode`

    """
    if mode < 0 or type(mode) != int:
        raise ValueError('Input mode must be an integer zero or greater')
    if mode == 0:
        l = 0
        print('Wavelength of zeroth mode is infinity.')
        if group:
            return l
    
    total = 0
    l = 0
    while total < mode:
        l += 1
        total += 2 * l + 1
    
    wavelength = 2 * np.pi * radius / np.sqrt(l * (l + 1))  
    if group:
        return l, wavelength
    
    return wavelength

def compute_psd(data, emodes):
    """Compute normalized power spectral density using emodes."""
    mask = np.isnan(data)
    coeffs = eigen_decomposition(data[~mask], emodes[~mask])
    power = np.abs(coeffs)**2
    normalized_power = power/np.sum(power)
    return normalized_power

def gram_schmidt_randomized(A, rs=None):
    """
    Orthogonalize a set of vectors stored as the columns of matrix A.
    Randomize the order of orthonormalization to explore different parameter
    spaces.
    """
    # get the number of vectors
    n = A.shape[1]
    
    # Randomize the column order
    if rs is None:
        rs = check_random_state(rs)
    random_order = rs.permutation(n)
    
    B = copy.deepcopy(A)
    B = B[:, random_order]
    
    for j in range(n):
        # To orthogonalize the vector in column j with respect to the
        # previous vectors, subtract from it its projection onto
        # each of the previous vectors
        for k in range(j):
            B[:, j] -= np.dot(B[:, k], B[:, j]) *B[:, k]
        
        B[:, j] = B[:, j] / np.linalg.norm(B[:, j])
        
    # reverse the randomization to original order
    reverse_order = np.argsort(random_order)
    A = B[:, reverse_order]
        
    return A

def is_gaussian_distribution(data, significance_level=0.05):
    """
    Check if the given data matches a Gaussian distribution using a normality test.

    Parameters:
        data (array-like): The data to be tested.
        significance_level (float, optional): The significance level for the test. Default is 0.05.

    Returns:
        bool: True if the data is consistent with a Gaussian distribution, False otherwise.
    """
    
    data = normalize_data(data)
    _, p_value = normaltest(data)
    if p_value >= significance_level:
        return True

    return False

class SurfaceEigenstrapping:
    """
    Compute the eigenmodes and eigenvalues of the surface in `surface` and 
    resample the hypersphere bounded by the eigengroups contained within `emodes`,
    to reconstruct the data using coefficients conditioned on the original data
    Based on the degenerate solutions of solving the Laplace-Beltrami operator 
    on the cortex. The power spectrum is perfectly retained (the square of the 
    eigenvalues). If evals and emodes are given (i.e., precomputed) then 
    eigenmodes are not computed. Performs amplitude adjustment by default (see
    `resample`)
    
    @author: Nikitas C. Koussis, School of Psychological Sciences,
             University of Newcastle & Systems Neuroscience Group Newcastle
             
             Michael Breakspear, School of Psychological Sciences,
             University of Newcastle & Systems Neuroscience Group Newcastle
    
    Process
    -------
        - the orthonormal eigenvectors n within eigengroup l give the surface 
            of the hyperellipse of dimensions l-1
            NOTE: for eigengroup 0 with the zeroth mode, we ignore it,
            and for eigengroup 1, this is resampling the surface of the 
            2-sphere
        - the axes of the hyperellipse are given by the sqrt of the eigenvalues 
            corresponding to eigenvectors n
        - linear transform the eigenvectors N to the hypersphere by dividing 
            by the ellipsoid axes
        - finds the set of points `p` on the hypersphere given by the basis 
            modes (the eigenmodes) by normalizing them to unit length
        - rotate the set of points `p` by cos(angle) for 
            even dimensions and sin(angle) for odd dims (resampling step)
        - find the unit vectors of the points `p` by dividing by the 
            Euclidean norm (equivalent to the eigenmodes)
        - make the new unit vectors orthonormal using Gram-Schmidt process
        - return the new eigenmodes of that eigengroup until all eigengroups
            are computed
        - reconstruct the null data by multiplying the original coefficients
            by the new eigenmodes
            NOTE: the same map is obtained by applying the rotations to the
            coefficients and keeping the original eigenmodes. This is how it
            is computed, as it is much faster. The new eigenmodes themselves
            are given by `generate(output_modes=True)`
        - replaces the values of the null data with those of the original data
            in the same rank order (amplitude adjustment)
            * True is default behavior. If you wish to turn off, pass `resample=False`
        - adds the residuals of the decomposition, if `add_res=True`, or in
            random order, if `permute=True`
    
    References
    ----------
        1. Robinson, P. A. et al., (2016), Eigenmodes of brain activity: Neural field 
        theory predictions and comparison with experiment. NeuroImage 142, 79-98.
        <https://dx.doi.org/10.1016/j.neuroimage.2016.04.050>
        
        2. Jorgensen, M., (2014), Volumes of n-dimensional spheres and ellipsoids. 
        <https://www.whitman.edu/documents/Academics/Mathematics/2014/jorgenmd.pdf>
        
        3. <https://math.stackexchange.com/questions/3316373/ellipsoid-in-n-dimension>
        
        4. Blumenson, L. E. (1960). A derivation of n-dimensional spherical 
        coordinates. The American Mathematical Monthly, 67(1), 63-66.
        <https://www.jstor.org/stable/2308932>
        
        5. Trefethen, Lloyd N., Bau, David III, (1997). Numerical linear algebra. 
        Philadelphia, PA: Society for Industrial and Applied Mathematics. 
        ISBN 978-0-898713-61-9.
        
        6. https://en.wikipedia.org/wiki/QR_decomposition
        
        7. Chen, Y. C. et al., (2022). The individuality of shape asymmetries 
        of the human cerebral cortex. Elife, 11, e75056. 
        <https://doi.org/10.7554/eLife.75056>
        

    Parameters
    ----------
    surface : str of path to file or array_like
        Filename of surface to resample of surface.darrays[0].data of shape (n_vertices, 3)
        and surface.darrays[1].data of shape (n_faces, 3). Must be a single
        hemisphere or bounded surface.
        
    data : str of path to file or np.ndarray of (n_vertices,)
        Filename of empirical data to resample
        
    evals : np.ndarray of shape (n,), optional
        Eigenvalues corresponding to the number of eigenmodes n in `emodes`
        
    emodes : np.ndarray of shape (n_vertices, n), optional
        Eigenmodes that are the solution to the generalized eigenvalue problem
        or Helmholtz equation in the Laplace-Beltrami operator of the cortex
        
    num_modes : int, optional
        If `evals` and `emodes` are not given, then they are computed on the
        surface given in `surface`. This variable controls how many modes
        to compute. Cannot exceed the number of vertices in `surface`.
        Default is 200.
    
    medial : np.logical_array or str of path to file, default None
        Medial wall mask for the input surface `surface`. Suitable only if
        surface is cortical hemisphere. Will use the labels for the medial 
        wall to mask out of the surrogates. If None, uses the naive 
        implementation of finding the medial wall by finding 0.0 values
        in `data` - prone to errors if `data` has zero values outside of the
        medial wall. Can also pass `False` to not attempt masking of medial wall
        at all. 
        
        WARNING: If passing `False` to medial and `True` to resample,
        resulting surrogates may have strange distributions since the 
        rank-ordering step may assign medial-wall values outside of the 
        medial wall. USE AT YOUR OWN RISK.
        
    save_surface : bool, optional
        As above, if `evals` and `emodes` are computed and medial wall mask
        is given, then cortical surface with cuts is saved. Default False.
    
    seed : None or int or np.random.RandomState instance
        Specify the seed for random angle generation (or random state instance)
        default None.
        
    decomp_method : str, optional
        method of calculation of coefficients: 'matrix', 'regression' or
        'mass'. 'matrix' and 'regression' are two ways of doing ordinary least
        squares, as in the published method. 'mass' weights the fit with the
        mass matrix of the surface, in which the modes are orthonormal. The
        coefficients then do not depend on which other modes are used, or on
        the mean of `data`. Requires `surface`.
        
        The default is 'matrix'.
        
    resample : bool, optional
        Set whether to resample surrogate map from original map to preserve
        values, default True
        
    randomize : bool, optional
        Set whether to shuffle coefficients calculated from minimizing
        least-squares error to reconstruct surrogates. Results in better
        randomization of surrogates at the cost of poorer replication of
        empirical spatial autocorrelation.
        
    permute : bool, optional
        Set whether to add the residuals of the decomposition (`data` minus its
        reconstruction from the modes) to the surrogates in random order, after
        amplitude adjustment. Default False
        
    add_res : bool, optional
        As `permute`, but with the residuals in their original places, so that
        surrogates correlate with `data` and each other. Ignored if `permute`
        is True. Default False
    
    find_optimal : bool, optional
        Overrides `evals` and `emodes` if "True". Computes a large amount
        of modes (20% of all possible modes of surface) and finds the optimal
        number of modes to make residual error between least-squares error
        estimation of coefficients and empirical data "white" (Gaussian),
        then generates new residuals with the same variance structure.
        Can increase computation time significantly but results in best balance
        of empirical variogram and randomization of values.
    
    n_jobs : int, optional
        Number of workers to use for parallelization. Default 1.
        
    use_cholmod : bool, optional
        Specify whether or not to use sksparse subroutines - requires 
        ``scikit-sparse`` and ``libsuitesparse-dev`` to be installed. See 
        https://github.com/scikit-sparse/scikit-sparse for more information.
        
    truncate_modes : bool, optional
        Whether to keep only the eigengroups with wavelengths of at least
        2*FWHM of `data`. See :func:`eigenstrapping.geometry.truncate_emodes`.
        Requires `surface` and ``wb_command``. The estimated 2*FWHM is stored
        in ``self.fwhm``. Default False.
        
    truncate_args : dict, optional
        Further arguments to :func:`eigenstrapping.geometry.truncate_emodes`,
        e.g. ``{'per_spectrum': 0.9}``. Default None.
        
    rescale_exponent : float, optional
        Exponent `s` of the eigenvalue rescaling. Modes are divided by
        ``evals**(s/2)`` before rotation and multiplied by it afterwards.
        The default of 1 is the published method. If modal power falls as
        ``evals**(-s)``, that value of `s` gives every rescaled coefficient in
        a group the same variance, which the rotations assume.
        
    demean : bool, optional
        Whether to subtract the mean of `data` before the coefficients are
        calculated. The modes leave out the constant mode, so otherwise least
        squares fits part of the mean with the other modes. The surrogates keep
        the mean of `data` either way. Default True. False is the behaviour of
        earlier versions.
        
    Raises
    ------
    ValueError : Inappropriate inputs

    """
    def __init__(self, data, surface=None, evals=None, emodes=None, num_modes=200,
                 save_surface=False, seed=None, decomp_method='matrix',
                 medial=None, randomize=False, resample=True, n_jobs=1, 
                 use_cholmod=False, permute=False, add_res=False,
                 truncate_modes=False, ret_fwhm=False, truncate_args=None, 
                 save_rotations=False, parcellation=None, 
                 normalize=True, use_nn=False, nn_method='original', 
                 eigen_perms=None, rescale_exponent=1.0, demean=True):
        
        # initialization of variables
        self.surface_file = self.surface = None
        if surface is None:
            print("No surface given, expecting precomputed eigenvalues and eigenmodes")
            if evals is None or emodes is None:
                raise ValueError("Class must have a `surface` input, or eigenvalues `evals` and eigenmodes `emodes`")        
        
        if surface is not None:
            if not is_string_like(surface):
                raise ValueError("Input surface must be a filename")
            self.surface_file = surface
            self.surface = load_surface(self.surface_file)
        
        self.data = copy.deepcopy(dataio(data))
        self.n_vertices = self.data.shape[0]
        
        if emodes is not None and evals is not None:
            self.evals = evals[:num_modes]
            self.emodes = emodes[:, :num_modes]
        else:
            self.evals = self.emodes = None
        
        self.num_modes = num_modes
        self.save_surface = save_surface
        self._rs = check_random_state(seed)
        self.decomp_method = decomp_method
        self.medial = medial
        self.resample = resample
        self.randomize = randomize
        self.n_jobs = n_jobs
        self.cholmod = use_cholmod
        self.permute = permute
        self.save_rotations = save_rotations
        self.parcellation = parcellation
        self.normalize = normalize
        self.demean = demean
        self.truncate_modes = truncate_modes
        self.use_nn = use_nn
        self.nn_method = nn_method
        self.eigen_perms = eigen_perms
        self.truncate_args = truncate_args
        self.rescale_exponent = rescale_exponent
        self.fwhm = None
        
        self._lm = LinearRegression(fit_intercept=True)
        self.add_res = add_res
        if self.permute is True and self.add_res is True:
            self.add_res = False
            print('Permuting of residuals passed, `add_res` not passed')
        
        if self.decomp_method is not None:
            if self.decomp_method in methods:
                self.method = self.decomp_method
            else:
                raise ValueError("Eigenmode decomposition method must be 'matrix', 'regression' or 'mass'")
            if self.method == 'mass' and self.surface is None:
                raise ValueError("`surface` must be given if `decomp_method` is 'mass'")
        
        # mask out medial wall
        if self.medial is None:
            # get index of medial wall hopefully
            self.medial_wall = np.logical_and(~np.isnan(self.data), ~np.isclose(self.data, 0.0, rtol=1e-9, atol=1e-9)).astype(int)
            
        elif self.medial is False:
            if self.resample is True:
                raise RuntimeWarning("Resampling without masking out the medial wall "
                                     "may result in erroneous surrogate distributions. "
                                     "The authors of this code do not take responsibility for "
                                     "improper usage.\n"
                                     "USE AT YOUR OWN RISK.")
                
                self.medial_wall = np.zeros_like(self.data)
            
        else: # if given medial array
            if is_string_like(self.medial) == True:
                try:
                    self.medial = dataio(self.medial)
                except:
                    raise RuntimeError("Could not load medial wall file, please check")
            
            if isinstance(self.medial, np.ndarray) == True:
                if self.medial.ndim != 1:
                    raise ValueError("Medial wall array must be a vector")
                if self.medial.shape[0] != self.n_vertices:
                    # try transpose
                    if self.medial.shape[1] != self.n_vertices:
                        raise ValueError("Medial wall array must have the same number of vertices as the brain map")
                    else:
                        self.medial_wall = self.medial.T
                if not np.array_equal(self.medial, self.medial.astype(int)):
                    raise RuntimeError("Medial wall array must be 1 for the ROI (medial wall) and 0 elsewhere")
                else:    
                    self.medial_wall = self.medial
            else:
                raise ValueError("Could not use provided medial wall array or "
                                 "file, please check")
        
        # checks
        if self.evals is None and self.emodes is None:
            print(f'Computing eigenmodes on surface using N={num_modes} modes')
            if self.num_modes >= self.n_vertices:
                raise ValueError('Number of modes must not exceed the number of vertices in input surface')
                
            self.evals, self.emodes = calc_surface_eigenmodes(self.surface_file, self.medial_wall, save_cut=True, num_modes=self.num_modes, use_cholmod=self.cholmod)
        
        else:
            # perform checks
            if self.evals.ndim != 1:
                raise ValueError("Eigenvalue array must be 1-dimensional")
            if self.emodes.shape[1] != self.evals.shape[0]:
                # try transpose
                self.emodes = self.emodes.T
                if self.emodes.shape[1] != self.evals.shape[0]:
                    raise ValueError("There must be as many eigenmodes as there are eigenvalues")
        
        # actually the indices that AREN'T medial wall
        self.medial_wall = self.medial_wall.astype(np.bool_)
        # actually ARE the indices of medial wall
        self.medial_mask = np.logical_not(self.medial_wall)

        self.n_vertices = self.emodes.shape[0]

        self.data_no_mwall = self.data # deepcopy original data so it's not modified
        self.data_no_mwall = self.data[self.medial_wall]

        self.mass = None
        if self.method == 'mass':
            self.mass = surface_mass_matrix(*self.surface, mask=self.medial_wall)

        # truncate eigenmodes at nearest eigengroup
        if self.truncate_modes:
            if self.surface is None:
                raise ValueError('in order to estimate the FWHM of data re:\n'
                                 'number of modes (groups) to use, surface geometry must be given.')
            truncated = truncate_emodes(self.surface_file, self.data, self.emodes, self.evals, mask=self.medial_wall, ret_fwhm=True, mass=self.mass, **{'demean': self.demean, **(self.truncate_args or {})})
            # `fwhm` is not returned when truncating by `per_spectrum`
            if len(truncated) == 3:
                self.fwhm = truncated[0]
            self.evals, self.emodes = truncated[-2:]
            self.num_modes = len(self.evals)

        self._emodes = copy.deepcopy(self.emodes)
        self._emodes = self._emodes[self.medial_wall]
        
        # try initial modes given
        self.data_mean = self.data_no_mwall.mean() if self.demean else 0.0
        self.coeffs = self.eigen_decomposition(method=self.method)
        self.reconstructed_data = self.coeffs @ self._emodes.T + self.data_mean
        self.reconstructed_data = self.reconstructed_data.squeeze()
        self.residuals = self.data_no_mwall - self.reconstructed_data
        
        # compute original modal PSD
        #self.psd = compute_psd(self.data_no_mwall, self._emodes)
        
        # find eigengroups
        self.groups = _get_eigengroups(self._emodes)
        
    def __call__(self, n=1):
        """
        Generate new surrogate map(s).

        Parameters
        ----------
        n : int, default 1
            Number of surrogate maps to generate

        Returns
        -------
        (n,N) np.ndarray
            Generated map(s) resampled from eigenspace of surface map
            
        Notes
        -----
        Surrogates are returned with nans in place of the mask given by
        ``self.medial_wall``.

        """
        seeds = self._rs.randint(np.iinfo(np.int32).max, size=n)
        if self.use_nn is True or self.eigen_perms is not None:
            if self.eigen_perms is None:
                self.eigen_perms = gen_eigensamples(self.emodes, self.evals, mask=self.medial_wall, num_modes=self.num_modes,
                                                n_rotate=n, method=self.nn_method, seed=self._rs,
                                                n_jobs=self.n_jobs)
        jobs = [delayed(self._call_method)(rs=seed) for seed in seeds]
        return np.vstack(Parallel(n_jobs=self.n_jobs)(jobs)).squeeze()
    
    def _call_method(self, rs=None):
        """ Subfunction """
        
        # reset randomstate
        self._rs = check_random_state(rs)
        
        surrogate = self.generate()
        
        return surrogate.squeeze()
    
    def generate(self, output_modes=False):
        """
        Generate eigensphere resampled surrogate.

        Parameters
        ----------
        output_modes : bool, optional
            Return the rotated modes instead of a surrogate. From the same
            random state, these modes and the original coefficients give the
            surrogate before amplitude adjustment (if `randomize` is False).
            Default False

        Returns
        -------
        surrogate_data : np.ndarray
            Eigensphere resampled surrogate

        """
        # initialize data
        data = self.data_no_mwall
        emodes = self._emodes
        groups = self.groups
        mask = self.medial_wall
        coeffs = copy.deepcopy(self.coeffs)
        
        if self.eigen_perms is not None:
            emodes = spin_single(
                self.emodes, 
                self.evals, 
                mask=mask, 
                eigen_spins=self.eigen_perms[self._rs.randint(0, len(self.eigen_perms))],
                num_modes=self.num_modes,
                return_masked=True,
                )
        elif output_modes:
            return self._rotated_modes()
        
        if self.randomize:
            for i in range(len(groups)):
                coeffs[groups[i]] = self._rs.permutation(coeffs[groups[i]])
        
        if self.eigen_perms is None:
            coeffs = rotate_coefficients(coeffs, groups, self._mode_scale(), seed=self._rs)
        
        surrogate = np.zeros_like(self.data)*np.nan # original data
        surrogate[mask] = emodes @ coeffs
            
        # Mask the data and surrogate_data excluding the medial wall
        surr_no_mwall = copy.deepcopy(surrogate)
        surr_no_mwall = surr_no_mwall[mask]
            
        # if self.resample:
        #     # Get the rank ordered indices
        #     data_ranks = data.argsort()[::-1]
        #     surr_ranks = surr_no_mwall.argsort()[::-1]
            
        #     # Resample surr_no_mwall according to the rank ordering of data_no_mwall
        #     surr_no_mwall[surr_ranks] = data[data_ranks]
        
        if self.resample:  # resample values from empirical map
            surr_no_mwall[surr_no_mwall.argsort()] = np.sort(data)
        else: # force match the minimum and maximum
            sf = (np.nanmax(data) - np.nanmin(data)) / (np.nanmax(surr_no_mwall) - np.nanmin(surr_no_mwall))
            shift = np.nanmin(data) - sf * np.nanmin(surr_no_mwall)
            surr_no_mwall = surr_no_mwall * sf + shift
        
        # now add the residuals of the decomposition
        if self.permute:
            surr_no_mwall += self._rs.permutation(self.residuals)
            
        if self.add_res:
            surr_no_mwall += self.residuals

        # else: # force match the minima
        #     indices = np.nonzero(surr_no_mwall)[0]  # Indices where s is non-zero

        #     # Compute the normalization
        #     data_selected = data[indices]
        #     surr_selected = surr_no_mwall[indices]
            
        #     surr_no_mwall[indices] = (surr_selected - surr_selected.min()) * (data_selected.max() - data_selected.min()) / (surr_selected.max() - surr_selected.min()) + data_selected.min()

        output_surr = np.zeros_like(surrogate)*np.nan
        output_surr[mask] = surr_no_mwall
        
        return output_surr.squeeze()
    
    def _mode_scale(self):
        """ Scale of each mode in the eigenvalue rescaling """
        if self.normalize:
            return self.evals**(self.rescale_exponent / 2)
        
        return np.ones_like(self.evals)
    
    def _rotated_modes(self):
        """ Rotate the modes of each group between the two rescaling steps """
        scale = self._mode_scale()
        new_modes = np.zeros_like(self._emodes)
        for g in self.groups:
            new_modes[:, g] = self.rotate_modes(self._emodes[:, g] / scale[g]) * scale[g]
        
        return new_modes
    
    def eigen_decomposition(self, method='matrix'):
        """
        Decompose data using eigenmodes and calculate the coefficient of 
        contribution of each vector.
        
        Parameters:
        -----------
        method : string
            method of calculation of coefficients: 'matrix', 'matrix_separate', 
            'regression' or 'mass'
        
        Returns:
        -------
        coeffs : numpy array of shape (N, 3)
         coefficient values
        
        """
        data = self.data_no_mwall - self.data_mean
        if self.parcellation and method != 'mass':
            return eigen_decomposition(data, self._emodes, method='regression')
        
        return eigen_decomposition(data, self._emodes, method=method, mass=self.mass).squeeze()
    
    def shuffle_modes(self, emodes):
        return self._rs.permutation(emodes)
    
    def rotate_modes(self, emodes, gen=True):
        """
        Rotate modes using random rotations.

        Parameters
        ----------
        vectors : np.ndarray of (n_vertices, mu)
            Orthogonal vectors of n_vertices and mu modes
        
        Returns
        -------
        rotated_vectors : np.ndarray of (n_vertices, mu)
            Array containing rotated vectors for each pair.

        """
        if gen is True:
            return rotate_matrix(emodes, seed=self._rs)
        
        mu = emodes.shape[1]
        if mu % 2 == 0 or mu == 1:
            return rotate_matrix(emodes, seed=self._rs)
        
        l = (mu - 1) // 2
        return np.dot(emodes, self._loader.get_random_rotation(l))
    
    def homogeneity_test(self, labels, n=1000):
        """
        Test the assumption behind the surrogates: that the statistics of the
        map are the same everywhere on the surface, so that rotated versions of
        the map are as likely as the map itself.
        
        The log variance of the map in each region of `labels` and, if a surface
        was given, its log mean squared gradient along mesh edges are compared
        with the same quantities in `n` surrogates. A small p-value means that
        the variance or smoothness of the map differs between regions by more
        than the surrogates allow, in which case p-values from the surrogates
        may be too small. A large p-value does not prove homogeneity.
        
        Uses the map as reconstructed by the modes, before amplitude
        adjustment or addition of residuals.
        
        Parameters
        ----------
        labels : np.ndarray of shape (n_vertices,)
            Region of each vertex, for the whole surface. Vertices with label 0
            and in the medial wall are ignored.
        n : int, optional
            Number of surrogates. Default 1000
        
        Returns
        -------
        pvalue : float
            P-value of the test
        zscores : np.ndarray of shape (n_regions,) or (2, n_regions)
            Variance (first row) and roughness (second row, if a surface was
            given) of the map in each region, relative to the surrogates
        
        """
        labels = np.asarray(labels).squeeze()
        if labels.shape != self.medial_wall.shape:
            raise ValueError('`labels` must have one value per vertex of the surface')
        labels = labels[self.medial_wall]
        regions = np.unique(labels[labels != 0])
        if len(regions) < 2:
            raise ValueError('`labels` must contain at least two regions')
        
        def averager(lab):
            member = (regions[:, None] == lab).astype(float)
            count = member.sum(axis=1, keepdims=True)
            if np.any(count < 2):
                raise ValueError('every region must contain at least two vertices and mesh edges')
            return member / count
        
        vertex_mean = averager(labels)
        if self.surface is not None:
            xyz, faces = self.surface
            edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]])
            edges = np.unique(np.sort(edges, axis=1), axis=0)
            edges = edges[self.medial_wall[edges].all(axis=1)]
            length = np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1)
            i, j = (np.cumsum(self.medial_wall) - 1)[edges].T
            edge_mean = averager(np.where(labels[i] == labels[j], labels[i], 0))
        
        def features(coeffs):
            y = self._emodes @ coeffs
            out = [np.log(vertex_mean @ (y - y.mean())**2)]
            if self.surface is not None:
                out.append(np.log(edge_mean @ ((y[i] - y[j]) / length)**2))
            return np.array(out)
        
        coeffs = np.asarray(self.coeffs).squeeze()
        scale = self._mode_scale()
        samples = [features(coeffs)]
        for _ in range(n):
            samples.append(features(rotate_coefficients(coeffs, self.groups, scale, seed=self._rs)))
        
        # standardizing over the map and its surrogates together keeps them exchangeable
        samples = np.array(samples)
        zscores = (samples - samples.mean(axis=0)) / samples.std(axis=0)
        stat = (zscores**2).sum(axis=(1, 2))
        pvalue = (1 + np.sum(stat[1:] >= stat[0] * (1 - 1e-9))) / (n + 1)
        
        return pvalue, zscores[0].squeeze()
        
    def resample_eigenspace(self, emodes, distribution='normal'):
        """
        Resample across the eigenspace through linear weighted sums of real
        modes iteratively. Each iteration returns new orthogonal modes that 
        are reweighted combinations of previous modes. NOTE: should only be
        applied to modes that have the same eigenvalue, i.e., on the 
        eigensphere.
        
        Parameters
        ----------
        modes : np.ndarray of (n_vertices, mu)
            Orthogonal vectors of n_vertices and mu modes
        
        Returns
        -------
        new_modes : np.ndarray of (n_vertices, mu)
            Array containing resampled vectors for each pair.
        """
        
        mu = emodes.shape[1]
        new_modes = np.zeros(emodes.shape)
        
        # Derive coefficients
        for i in range(mu):
            if distribution == 'uniform':
                coefficients = self._rs.uniform(low=-1., high=1., size=mu)
            elif distribution == 'normal':
                coefficients = self._rs.normal(size=mu)
            elif distribution == 'none':
                coefficients = np.ones((mu,))
            else:
                raise ValueError("Unsupported distribution {}".format(str(distribution)))
        
            # now combine with new coefficients
            new_mode = np.dot(emodes, coefficients)
            new_modes[:, i] = new_mode
                
        return new_modes

    def plot_data(self, surface, data, hemi='left', view='lateral', cmap='gray', show=True):
        """
        Plots a data map using nilearn.plotting, returns fig and ax handles
        from matplotlib.pyplot for further use. Can also plot values on the
        surface by input to `data`.
    
        Parameters
        ----------
        surface : nib.GiftiImage class or np.ndarray of shape (n_vertices, 3)
            A single surface to plot.
        data : np.ndarray of shape (n_vertices,)
            Data to plot on the surface
        hemi : str, optional
            Which hemisphere to plot. The default is 'left'.
        view : str, optional
            Which view to look at the surface. 
            The default is 'lateral'. Accepted strings are detailed in
            the docs for nilearn.plotting
        cmap : str or matplotlib.cm class
            Which colormap to plot the surface with, default is 'viridis'
        show : bool, optional
            Flag whether to show the plot, default is True
    
        Returns
        -------
        fig : figure handle    
        ax : axes handle
    
        """
        # make figure
        fig = plt.figure(figsize=(15,9), constrained_layout=False)
        mesh = (surface.darrays[0].data, surface.darrays[1].data)
        
        # get colormap
        cmap = plt.get_cmap(cmap)
        vmin = np.min(data)
        vmax = np.max(data)
            
        # plot surface
        ax = fig.add_subplot(projection='3d')
        plotting.plot_surf(mesh, surf_map=data, hemi=hemi, view=view, 
                           vmin=vmin, vmax=vmax, colorbar=False, 
                           cmap=cmap, axes=ax)
        ax.dist = 7
        
        # show figure check
        if show is True:
            plt.show()
        
        return fig, ax
        
    
    def eigen_spectrum(self, data, show=True):
        """
        Plot the modal decomposition power spectrum reconstruction using original
        modes. See ``eigen_decomposition()``. Returns fig and ax handles from 
        matplotlib.pyplot for further use.

        Parameters
        ----------
        data : np.ndarray of shape (n_vertices,)
            Data to decompose and reconstruct for eigen spectrum.
        show : bool, optional
            Flag whether to show plot, default True

        Returns
        -------
        fig : matplotlib.pyplot class
            Figure handle
        ax : matplotlib.pyplot class
            Axes handle

        """
        
        # compute power spectrum = eval^2
        if self.demean:
            data = data - np.mean(data)
        coeffs = eigen_decomposition(data, self._emodes, method=self.method, mass=self.mass)
        power = np.abs(coeffs)**2
        normalized_power = power/np.sum(power)
        
        # now do figure
        fig = plt.figure(figsize=(12, 12), constrained_layout=False)
        
        ax = fig.add_subplot()
        
        ax.semilogy(np.arange(1,len(coeffs)+1), normalized_power)
        #ax.set_ylim((0.00000, 0.1))
        ax.set_xlim((0, len(coeffs)+1))
        plt.xticks(fontsize=30)
        plt.yticks(fontsize=30)
        
        plt.xlabel(r'Mode', fontdict={'fontsize':30})
        plt.ylabel(r'Normalized power (log scale)', fontdict={'fontsize':30})
        
        # show figure check
        if show is True:
            plt.show()
        
        return fig, ax
    
class VolumetricEigenstrapping:
    """
    Compute the eigenmodes and eigenvalues of the volume in `volume` and 
    resample the hypersphere bounded by the eigengroups contained within `emodes`,
    to reconstruct the data using coefficients conditioned on the original data
    Based on the degenerate solutions of solving the Laplace-Beltrami operator 
    on the cortex. The power spectrum is perfectly retained (the square of the 
    eigenvalues). If evals and emodes are given (i.e., precomputed) then 
    eigenmodes are not computed. Performs amplitude adjustment by default (see
    `resample`)
    
    @author: Nikitas C. Koussis, School of Psychological Sciences,
             University of Newcastle & Systems Neuroscience Group Newcastle
             
             Michael Breakspear, School of Psychological Sciences,
             University of Newcastle & Systems Neuroscience Group Newcastle
             
    IMPORTANT
    ---------
        Several software packages must be installed apart from python dependencies
        to use this class:
            - FreeSurfer >5
            - Gmsh
            - fsl >5 (if ``aseg`` not passed)
    
    Process
    -------
        - the orthonormal eigenvectors n within eigengroup l give the surface 
            of the hyperellipse of dimensions l-1
            NOTE: for eigengroup 0 with the zeroth mode, we ignore it,
            and for eigengroup 1, this is resampling the surface of the 
            2-sphere
        - the axes of the hyperellipse are given by the sqrt of the eigenvalues 
            corresponding to eigenvectors n
        - linear transform the eigenvectors N to the hypersphere by dividing 
            by the ellipsoid axes
        - finds the set of points `p` on the hypersphere given by the basis 
            modes (the eigenmodes) by normalizing them to unit length
        - rotate the set of points `p` by cos(angle) for 
            even dimensions and sin(angle) for odd dims (resampling step)
        - find the unit vectors of the points `p` by dividing by the 
            Euclidean norm (equivalent to the eigenmodes)
        - make the new unit vectors orthonormal using Gram-Schmidt process
        - return the new eigenmodes of that eigengroup until all eigengroups
            are computed
        - reconstruct the null data by multiplying the original coefficients
            by the new eigenmodes
            NOTE: the same map is obtained by applying the rotations to the
            coefficients and keeping the original eigenmodes. This is how it
            is computed, as it is much faster. The new eigenmodes themselves
            are given by `generate(output_modes=True)`
        - replaces the values of the null data with those of the original data
            in the same rank order (amplitude adjustment)
            * Default behavior. Set `resample=False` to not do it.
        - adds the residuals of the decomposition in random order, if 
            `permute=True`
    
    References
    ----------
        1. Robinson, P. A. et al., (2016), Eigenmodes of brain activity: Neural field 
        theory predictions and comparison with experiment. NeuroImage 142, 79-98.
        <https://dx.doi.org/10.1016/j.neuroimage.2016.04.050>
        
        2. Jorgensen, M., (2014), Volumes of n-dimensional spheres and ellipsoids. 
        <https://www.whitman.edu/documents/Academics/Mathematics/2014/jorgenmd.pdf>
        
        3. <https://math.stackexchange.com/questions/3316373/ellipsoid-in-n-dimension>
        
        4. Blumenson, L. E. (1960). A derivation of n-dimensional spherical 
        coordinates. The American Mathematical Monthly, 67(1), 63-66.
        <https://www.jstor.org/stable/2308932>
        
        5. Trefethen, Lloyd N., Bau, David III, (1997). Numerical linear algebra. 
        Philadelphia, PA: Society for Industrial and Applied Mathematics. 
        ISBN 978-0-898713-61-9.
        
        6. https://en.wikipedia.org/wiki/QR_decomposition
        
        7. Chen, Y. C. et al., (2022). The individuality of shape asymmetries 
        of the human cerebral cortex. Elife, 11, e75056. 
        <https://doi.org/10.7554/eLife.75056>
        

    Parameters
    ----------
    volume : str to image
        Filename of volume ROI with integer intensity values. Must be in the same
        space (i.e. registered) to the volume file in `data`. Extensions
        are those commonly accepted by nibabel (see nibabel file types). Volume
        is extracted using FreeSurfer or fslmaths if ``aseg`` is not passed.
        
    data : str, np.ndarray or nibabel image
        Empirical data to resample. An image, or the filename of one, must have
        the same grid and affine as `volume`. A vector, or a text file with
        one, must have one value for each voxel of the ROI.
        
    label : int or list of ints or array of ints, optional
        Label of value in ``volume`` for ROI extraction. If default None, volume
        is considered to be a mask - i.e., all values equal to 1 are extracted
        and transformed to tetrahedral space, and those equal to 0 or otherwise 
        are left out. Default is None
        
    aseg : bool, optional
        Specify whether file in ``volume`` is FreeSurfer preprocessed "aseg.mgz"
        file. Extra steps need to be performed for computation, though labels
        can be combined into structures (e.g., ``label=[11, 12, 26]`` with 
        ``aseg=True`` would combine the left caudate, left putamen, and left NA
        to make the left striatum. See the FreeSurferColorLUT.txt for more
        details about labeling). Default is False
        
    norm_file : str, optional
        Filename of the FreeSurfer "norm.mgz" file, used to correct the topology
        of the ROI if `aseg` is True. Default is None
        
    normalization : str, optional
        Rescale the tetrahedral mesh before the eigenmodes are computed, so that
        its size is 1 in the units chosen: 'number' (of voxels), 'volume',
        'area' (of its outer surface) or 'constant' (a volume of
        `normalization_factor`). This changes the eigenvalues, but not the
        surrogates. Default is None
        
    normalization_factor : float, optional
        Volume used if `normalization` is 'constant'. Default is None
        
    evals : np.ndarray of shape (n,), optional
        Eigenvalues corresponding to the number of eigenmodes n in `emodes`.
        Default is None
        
    emodes : np.ndarray of shape (n_vertices, n), optional
        Eigenmodes that are the solution to the generalized eigenvalue problem
        or Helmholtz equation in the Laplace-Beltrami operator of the volume.
        They must be on the vertices of the tetrahedral mesh of `volume` (see
        :func:`eigenstrapping.geometry.make_tetra`), without the constant mode,
        as in the attributes ``evals`` and ``emodes`` of this class.
        Default is None
        
    num_modes : int, optional
        Number of modes to compute, including the constant mode, which is then
        removed. If `evals` and `emodes` are given, the first `num_modes` of
        them are used. Cannot exceed the number of vertices after tetrahedral
        resampling of ``volume``.
        Default is 200.
    
    seed : None or int or np.random.RandomState instance
        Specify the seed for random angle generation (or random state instance)
        default None.
        
    decomp_method : str, optional
        method of calculation of coefficients: 'matrix', 'matrix_separate', 
        'regression'. 'mass' is only for surfaces, since voxels have equal
        volumes.
        
        The default is 'matrix'.
        
    resample : bool, optional
        Set whether to resample surrogate map from original map to preserve
        values, default True
        
    randomize : bool, optional
        Set whether to shuffle coefficients calculated from minimizing
        least-squares error to reconstruct surrogates. Results in better
        randomization of surrogates at the cost of poorer replication of
        empirical spatial autocorrelation.
    
    permute : bool, optional
        Set whether to add the residuals of the decomposition to the surrogates
        in random order. Default False
    
    n_jobs : int, optional
        Number of workers to use for parallelization. Default 1.
        
    use_cholmod : bool, optional
        Specify whether or not to use sksparse subroutines - requires 
        ``scikit-sparse`` and ``libsuitesparse-dev`` to be installed. See 
        https://github.com/scikit-sparse/scikit-sparse for more information.
        
    demean : bool, optional
        Whether to subtract the mean of `data` before the coefficients are
        calculated, and add it back to the surrogates. See
        :class:`SurfaceEigenstrapping`. Default True. False is the behaviour of
        earlier versions.
        
    verbose : bool, optional
        Print the output of the external programs. Default True
        
    Raises
    ------
    ValueError : Inappropriate inputs

    """
    
    def __init__(self, data, volume, label=None, aseg=False, norm_file=None,
                 normalization=None, normalization_factor=None, evals=None,
                 emodes=None, num_modes=200, seed=None, decomp_method='matrix', 
                 randomize=False, resample=True, n_jobs=1, permute=False,
                 verbose=True, demean=True, use_cholmod=False):
        
        # checks
        if not is_string_like(volume):
            raise ValueError('Input volume must be filename')
        if decomp_method == 'mass':
            raise ValueError("`decomp_method='mass'` is only available for surfaces")
        if (evals is None) != (emodes is None):
            raise ValueError('`evals` and `emodes` must be given together')
        if normalization is not None:
            if normalization not in norm_types:
                raise ValueError('Normalization type must be "area", "constant", "volume", or "number"')
            if normalization == 'constant' and normalization_factor is None:
                raise ValueError('Normalization type of "constant" but no factor given')
        self.voldir, self.nifti_input_tail = os.path.split(volume)
        self.nifti_input_main, self.nifti_input_ext = os.path.splitext(self.nifti_input_tail)
       
        self.volume = volume
        self.ROI = nib.load(volume)
        self.roi = self.ROI.get_fdata()
        self.affine = self.ROI.affine
        self.label = 1 if label is None else label
        self.aseg = aseg
        self.norm = norm_file
        self.mask = np.isin(self.roi, self.label)
        if not self.mask.any():
            raise ValueError(f'No voxels of the input volume are labelled {self.label}')
        self.inds_all = np.where(self.mask)
        self.xx, self.yy, self.zz = self.inds_all
        self.xyz = nib.affines.apply_affine(self.affine, np.column_stack(self.inds_all))
        
        self.data_array = self._load_data(data)
        self.data = nib.Nifti1Image(self.data_array, self.affine)
        self.masked_data = self.data_array[self.mask]
        
        self.method = decomp_method
        self._rs = check_random_state(seed)
        self.randomize = randomize
        self.resample = resample
        self.permute = permute
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.use_cholmod = use_cholmod
        self.norm_type = normalization
        self.norm_factor = normalization_factor
        self.num_modes = num_modes
        
        # transform from voxels to the space of the tetrahedral mesh
        self.T = get_tkrvox2ras(self.ROI.shape, self.ROI.header.get_zooms())
        self.points = np.column_stack(self.inds_all + (np.ones(len(self.xx)),))
        self.points_trans = np.matmul(self.T, np.transpose(self.points))
        
        # calculate number and volume
        self.roi_number, self.roi_volume = self.calc_volume()
        
        with nullcontext() if verbose else redirect_stdout(StringIO()):
            self.tetra_file = self.make_tetra(self.volume, label=self.label, aseg=self.aseg, verbose=self.verbose)
            self.tetra = TetMesh.read_vtk(self.tetra_file)
            self.tetra_norm = self.normalize_vtk(self.tetra, self.norm_type, self.norm_factor)
            
            if emodes is None:
                self.evals, self.emodes = self.calc_volume_eigenmodes(self.tetra_norm, 
                                            self.num_modes, self.use_cholmod)
                # remove zeroth mode
                self.evals = self.evals[1:]
                self.emodes = self.emodes[:, 1:]
            else:
                self.evals, self.emodes = self._check_modes(evals, emodes)
            
            # find eigengroups
            self.groups = _get_eigengroups(self.emodes)
    
        # modes at the voxels
        self._emodes = self.resample_data(self.emodes, method='nearest', vector=True)
        self.data_mean = self.masked_data.mean() if demean else 0.0
        self.coeffs = eigen_decomposition(self.masked_data - self.data_mean, self._emodes, method=self.method)
        self.reconstructed_data = self.coeffs @ self._emodes.T + self.data_mean
        self.reconstructed_data = self.reconstructed_data.squeeze()
        self.residuals = self.masked_data - self.reconstructed_data
        
        self.psd = compute_psd(self.masked_data - self.data_mean, self._emodes)
        # inner products of the modes, used to rotate the coefficients
        self._gram = self._emodes.T @ self._emodes
        self._lm = LinearRegression(fit_intercept=True)
        
    def _load_data(self, data):
        """ Read `data` onto the grid of the volume """
        if is_string_like(data):
            data = np.loadtxt(data) if data.endswith('.txt') else nib.load(data)
            
        if isinstance(data, nib.spatialimages.SpatialImage):
            if data.shape[:3] != self.roi.shape or not np.allclose(data.affine, self.affine, atol=1e-4):
                raise ValueError('Input volume and input data must have the same shape and affine transformation (i.e., be in the same space)')
            data_array = data.get_fdata()
            return data_array[..., 0] if data_array.ndim > 3 else data_array
        
        data = np.squeeze(data)
        if data.shape == self.roi.shape:
            return data
        if data.shape != self.xx.shape:
            raise ValueError(f'Input data must have one value for each of the {len(self.xx)} voxels in the ROI, but its shape is {data.shape}')
        data_array = np.zeros(self.roi.shape)
        data_array[self.mask] = data
        
        return data_array
    
    def _check_modes(self, evals, emodes):
        """ Check the given modes against the mesh and keep the first `num_modes` """
        evals, emodes = np.asarray(evals), np.asarray(emodes)
        if evals.ndim != 1 or emodes.shape != (len(self.tetra.v), len(evals)):
            raise ValueError(f'`emodes` must have a row for each of the {len(self.tetra.v)} vertices of the tetrahedral mesh '
                             f'and a column for each eigenvalue, but its shape is {emodes.shape} for {evals.size} eigenvalues')
        if evals.min() <= 1e-8 * evals.max():
            raise ValueError('`evals` and `emodes` must not include the constant mode, which has an eigenvalue of zero')
        
        return evals[:self.num_modes], emodes[:, :self.num_modes]
        
    def __call__(self, n=1):
        """
        Generate new surrogate map(s).

        Parameters
        ----------
        n : int, optional
            Number of surrogates to generate. The default is 1.

        Returns
        -------
        (n,N) np.ndarray
            Generated map(s), with one value for each of the N voxels of the ROI
            
        Notes
        -----
        Voxels are in the order of ``masked_data``. To put a surrogate back into
        the volume, assign it to ``volume[eigen.mask]``, where ``volume`` is an
        array with the shape of the ROI image.

        """
        
        seeds = self._rs.randint(np.iinfo(np.int32).max, size=n)
        jobs = [delayed(self._call_method)(rs=seed) for seed in seeds]
        return np.vstack(Parallel(n_jobs=self.n_jobs)(jobs)).squeeze()
    
    def _call_method(self, rs=None):
        # reset randomstate
        self._rs = check_random_state(rs)
        
        surrogate = self.generate()
        
        return surrogate.squeeze()
    
    def rotate_modes(self, emodes):
        """
        Rotate modes using random rotations.

        Parameters
        ----------
        vectors : np.ndarray of (n_vertices, mu)
            Orthogonal vectors of n_vertices and mu modes
        
        Returns
        -------
        rotated_vectors : np.ndarray of (n_vertices, mu)
            Array containing rotated vectors for each pair.

        """
        return rotate_matrix(emodes, seed=self._rs)
    
    def generate(self, output_modes=False):
        """
        Generate eigensphere resampled surrogate.

        Parameters
        ----------
        output_modes : bool, optional
            Output resampled modes for debugging. The default is False

        Returns
        -------
        (n,) : np.ndarray
            Surrogate data, with one value for each voxel of the ROI

        """
        
        if output_modes:
            return self._rotated_modes()
        
        coeffs = copy.deepcopy(self.coeffs)
        if self.randomize:
            for g in self.groups:
                coeffs[g] = self._rs.permutation(coeffs[g])
                
        surrogate = self._emodes @ self._rotate_coeffs(coeffs) + self.data_mean
        
        if self.resample:
            surrogate[surrogate.argsort()] = np.sort(self.masked_data)
            
        if self.permute:
            surrogate = surrogate + self._rs.permutation(self.residuals)
            
        return surrogate.squeeze()
    
    def _rotated_modes(self):
        """ Rotate the modes of each group and scale the new modes to unit length """
        new_modes = np.zeros_like(self._emodes)
        for g in self.groups:
            scale = np.sqrt(self.evals[g])
            modes = self._emodes[:, g]
            modes = self.rotate_modes(modes / (scale * np.linalg.norm(modes, axis=0))) * scale
            new_modes[:, g] = modes / np.linalg.norm(modes, axis=0)
        
        return new_modes
    
    def _rotate_coeffs(self, coeffs):
        """
        Coefficients that give, with the original modes, the map that `coeffs`
        gives with the modes from ``_rotated_modes``. The lengths of the new
        modes come from the inner products of the original modes.
        """
        rotated = np.zeros_like(coeffs)
        for g in self.groups:
            scale = np.sqrt(self.evals[g])
            gram = self._gram[np.ix_(g, g)]
            weights = self.rotate_modes(np.diag(1 / (scale * np.sqrt(np.diag(gram))))) * scale
            length = np.sqrt(np.sum(weights * (gram @ weights), axis=0))
            rotated[g] = weights @ (coeffs[g] / length)
        
        return rotated
    
    def resample_data(self, data, method='linear', vector=False):
        """
        Resample data on tetrahedral surface to volumetric space.

        Parameters
        ----------
        data : np.ndarray of shape (n_tetra_points,) or (n_tetra_points, N)
            Data to resample
        method : str, optional
            Interpolation method for ``scipy.interpolate.griddata``. 
            The default is 'linear'.
        vector : bool, optional
            Resample data to masked vector (values inside ROI only). Default False

        Returns
        -------
        resampled_data : np.ndarray of shape (A,B,C) or (A,B,C,N)
            Data in volumetric space, or of shape (n_voxels,) or (n_voxels, N)
            if `vector` is True.

        """
        data_vec = griddata(self.tetra.v, data, self.points_trans[:3].T, method=method)
        if vector is True:
            return data_vec
        
        new_data = np.zeros(self.roi.shape + data_vec.shape[1:])
        new_data[self.mask] = data_vec
        
        return new_data
        
    def project_to_tetra(self, tetra, data):
        """
        Project data in volumetric space onto tetrahedral surface.

        Parameters
        ----------
        tetra : lapy compatible object
            Loaded object corresponding to tetrahedral surface.
        data : np.ndarray of shape (n_voxels,) or (xx, yy, zz)
            Data to project to tetrahedral surface, as the values inside the ROI
            or a whole volume.

        Returns
        -------
        tetra_data : np.ndarray of shape (number of tetra points,)
            Resampled data, from the nearest voxel in the ROI

        """
        if data.shape == self.roi.shape:
            data = data[self.mask]
        
        return griddata(self.points_trans[:3].T, data, tetra.v, method='nearest')
    
    def make_tetra(self, volume, label=None, aseg=False, verbose=True):
        """
        Generate tetrahedral version of the ROI in the nifti file. Can
        specify label value.

        Parameters
        ----------
        volume : str
            Filename of input volume where the relevant ROI has voxel 
            values = 1 or ``label``
        label : int or list of ints, optional
            Label value(s) of input volume. Extracts surface from voxels that have
            this(ese) intensity value(s). If None, defaults to 1
        aseg : bool, optional
            Specify whether input volume and label is from FreeSurfer
            aseg.nii.gz (post-FS preprocessing).

        Returns
        -------
        tetra_file : str
            Filename of output tetrahedral vtk file
            
        Raises
        ------
        RuntimeError
            Multiple labels given but aseg not passed.

        """
        
        return make_tetra(volume, label=label, aseg=aseg, norm=self.norm, verbose=verbose)
    
    
    def calc_volume_eigenmodes(self, tetra, num_modes=200, use_cholmod=False):
        """
        Calculate the eigenvalues and eigenmodes of the ROI volume.

        Parameters
        ----------
        tetra : lapy compatible object
            Loaded lapy object corresponding to tetrahedral surface of ROI in vtk format
        num_modes : int, optional
            Number of eigenmodes to compute. The default is 200
        use_cholmod : bool, optional
            Specify whether to use ``scikit-sparse`` libraries to compute eigenmodes.
            Much faster but requires libraries to be installed.

        Returns
        -------
        evals : np.ndarray of shape (num_modes,)
            Eigenvalues
        emodes : np.ndarray of shape (number of tetra points, num_modes)
            Eigenmodes

        """
        
        # calc eigenmodes and eigenvalues
        fem = Solver(tetra, use_cholmod=use_cholmod)
        evals, emodes = fem.eigs(k=num_modes)
        
        return evals, emodes
    
    def calc_volume(self, nifti_volume=None, label=None):
        """
        Calculate the physical volume of the ROI in the nifti file

        Parameters
        ----------
        nifti_volume : str, optional
            Filename of input volume in nifti format
        label : int or list of ints, optional
            Label value(s) for input ROI in ``nifti_volume``. Default is the label
            of this instance

        Returns
        -------
        ROI_number : int
            Total number of non-zero voxels
        ROI_volume : float
            Total volume of non-zero voxels in physical dimensions

        """
        if nifti_volume is not None:
            roi = nib.load(nifti_volume)
            roi_data = roi.get_fdata()
        else:
            roi = self.ROI
            roi_data = self.roi
        
        if label is None:
            label = self.label
        
        # get voxel dimensions in mm
        voxel_dims = (roi.header["pixdim"])[1:4]
        voxel_vol = np.prod(voxel_dims)
        
        # compute volume
        ROI_number = np.count_nonzero(np.isin(roi_data, label))
        ROI_volume = ROI_number * voxel_vol        
        
        return ROI_number, ROI_volume
    
    def normalize_vtk(self, tetra, normalization_type=None, normalization_factor=None):
        """
        Normalize tetrahedral surface

        Parameters
        ----------
        tetra : lapy compatible object
            Loaded vtk object corresponding to a surface tetrahedral mesh
        normalization_type : str or None, optional
            Type of normalization. See :class:`VolumetricEigenstrapping`.
            The default is None.
        normalization_factor : float or None, optional
            Factor to be used in "constant" normalization. The default is None.

        Returns
        -------
        tetra_norm : lapy compatible object
            New object corresponding to normalized tetrahedral surface

        """
        if normalization_type == 'number':
            scale = self.roi_number**(1/3)
        elif normalization_type == 'volume':
            scale = self.roi_volume**(1/3)
        elif normalization_type == 'constant':
            scale = normalization_factor**(1/3)
        elif normalization_type == 'area':
            scale = tetra.boundary_tria().area()**(1/2)
        else:
            return tetra
        tetra_norm = TetMesh(tetra.v / scale, tetra.t)
        
        if normalization_type in norm_types:
            surface_output_fname = os.path.join(self.voldir, self.nifti_input_main + '_norm=' + normalization_type + '.tetra.vtk')
    
            f = open(surface_output_fname, 'w')
            f.write('# vtk DataFile Version 2.0\n')
            f.write(self.nifti_input_tail + '\n')
            f.write('ASCII\n')
            f.write('DATASET POLYDATA\n')
            f.write('POINTS ' + str(np.shape(tetra.v)[0]) + ' float\n')
            for i in range(np.shape(tetra.v)[0]):
                f.write(' '.join(map(str, tetra_norm.v[i, :])))
                f.write('\n')
            f.write('\n')
            f.write('POLYGONS ' + str(np.shape(tetra.t)[0]) + ' ' + str(5 * np.shape(tetra.t)[0]) + '\n')
            for i in range(np.shape(tetra.t)[0]):
                f.write(' '.join(map(str, np.append(4, tetra.t[i, :]))))
                f.write('\n')
            f.close()
        
        return tetra_norm
    
    def eigen_spectrum(self, show=True):
        """
        Plot the modal decomposition power spectrum. See ``geometry.eigen_decomposition()``
        Returns fig and ax handles from matplotlib.pyplot for further use.

        Parameters
        ----------
        show : bool, optional
            Flag whether to show plot, default True

        Returns
        -------
        fig : matplotlib.pyplot class
            Figure handle
        ax : matplotlib.pyplot class
            Axes handle

        """
        
        # compute power spectrum = coeffs^2
        coeffs = np.squeeze(self.coeffs)
        power = np.abs(coeffs)**2
        normalized_power = power/np.sum(power)
        
        # now do figure
        fig = plt.figure(figsize=(12, 12), constrained_layout=False)
        
        ax = fig.add_subplot()
        
        ax.semilogy(np.arange(1,len(coeffs)+1), normalized_power)
        #ax.set_ylim((0.00000, 0.1))
        ax.set_xlim((0, len(coeffs)+1))
        plt.xticks(fontsize=30)
        plt.yticks(fontsize=30)
        
        plt.xlabel(r'Mode', fontdict={'fontsize':30})
        plt.ylabel(r'Normalized power (log scale)', fontdict={'fontsize':30})
        
        # show figure check
        if show is True:
            plt.show()
        
        return fig, ax
    
    def calculate_distance_matrix(self, return_data=False):
        """
        Calculates the Euclidean distances between all voxels of the ROI.

        Parameters
        ----------
        return_data : bool, optional
            Also return the data in the ROI. Default False

        Returns
        -------
        masked_data : np.ndarray of shape (N,)
            Data in the ROI, if `return_data` is True
        dist : np.memmap of shape (N, N)
            Distances from each voxel, in increasing order
        index : np.memmap of shape (N, N)
            Voxels that the distances in `dist` belong to

        """
        mask = self.mask
        xyz = self.xyz
        n_voxels = len(xyz)
        dist, index = (
            np.memmap(tempfile.NamedTemporaryFile(suffix='.mmap'), mode='w+',
                      dtype=dtype, shape=(n_voxels, n_voxels))
            for dtype in ('float32', 'int32'))
        
        for i in range(n_voxels):
            distances = cdist(xyz[i:i + 1], xyz)[0].astype('float32')
            index[i] = distances.argsort()
            dist[i] = distances[index[i]]
        
        masked_data = self.data_array[mask]
        
        if return_data:
            return masked_data, dist, index
            
        return dist, index
    
    def surfplot(self, data, view='dorsal', cmap='viridis', vrange=[-4, 4]):
        """
        Plotting helper function for volumetric data to triangular
        surfaces.

        Parameters
        ----------
        data : np.ndarray of shape (n_voxels,) or (xx, yy, zz)
            Data to plot on the outer surface of the ROI, such as
            ``masked_data`` or a surrogate.
        view : str or pair of float, optional
            Specify which direction to place camera and view from. See 
            ``nilearn.plotting.plot_surf()`` for accepted strings. If pair of
            float, must be a list or tuple of (elevation, azimuthal) of angles
            in degrees. The default is 'dorsal'.
        cmap : str, optional
            Colormap for values in ``data``. Must be in matplotlib colormaps.
            The default is 'viridis'
        vrange : tuple of two floats, optional
            Range to truncate minimum and maximum values. The default is [-4, 4].
        annotations : bool, optional
            Specify whether to add annotation labels for direction etc

        Returns
        -------
        fig : matplotlib.pyplot.Figure handle
        ax : matplotlib.pyplot.Axes handle

        """
        # define mesh, in the space of the image so that `view` is anatomical
        with redirect_stdout(StringIO()):
            tria = self.tetra.boundary_tria()
        to_image = self.affine @ np.linalg.inv(self.T)
        mesh = (nib.affines.apply_affine(to_image, tria.v), tria.t)
        tria_data = self.project_to_tetra(self.tetra, data)
        
        # get colormap
        cmap = plt.get_cmap(cmap)
        vmin, vmax = vrange
        
        # define figure
        fig = plt.figure(figsize=(8, 6), constrained_layout=False)
        ax = fig.add_axes([0.0, 0.2, 0.97, 0.7], projection='3d')
        plotting.plot_surf(mesh, tria_data, view=view, vmin=vmin, vmax=vmax,
                           alpha=1, colorbar=False, cmap=cmap, axes=ax)
        
        cax = plt.axes([0.8, 0.3, 0.03, 0.4])
        cbar = fig.colorbar(cm.ScalarMappable(norm=None, cmap=cmap), cax=cax)
        cbar.set_ticks([])
        cbar.ax.set_title(f'{vmax:.2f}', fontdict={'fontsize':20}, pad=20)
        cbar.ax.set_xlabel(f'{vmin:.2f}', fontdict={'fontsize':20}, labelpad=20)
            
        plt.show()
                
        return fig, ax
        
