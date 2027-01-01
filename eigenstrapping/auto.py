"""
Test the association between two brain maps, with no settings to choose.

This file needs only NumPy, SciPy and NiBabel, and imports nothing else from
``eigenstrapping``. It can therefore run as a command from a copy of the
repository, without installing the toolbox: ::

    python compare_maps.py map_a.func.gii map_b.func.gii surface.surf.gii
"""
import argparse
import hashlib
import json
import logging
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import nibabel as nib
import numpy as np
import scipy.sparse as sp
from scipy.cluster.vq import kmeans2
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.special import digamma, logsumexp, polygamma

__all__ = ['compare_maps_auto', 'surface_modes', 'AutoResult']

logger = logging.getLogger(__name__)

# Fixed by the method, not meant to be tuned. See the notes of `compare_maps_auto`.
ALPHA = 0.05            # level of the wording, and of the quantile in eta*
MAX_GROUPS = 30         # eigengroups, 960 modes
N_REGIONS = 24          # regions of the homogeneity test and the studentised statistic
CLEAR_PASS = 0.3        # a map counts as homogeneous only if its homogeneity test has a larger p-value
MIN_VERTICES = 800
FLAT_PATCH = 0.01       # share of the surface above which a patch of equal values is missing data


@dataclass
class AutoResult:
    """
    Result of :func:`compare_maps_auto`. Printing it gives a summary in words.

    Attributes
    ----------
    r : float
        Pearson correlation of the two maps
    r_modes : float
        The same for the part of both maps that the modes describe. The test is
        about this value, which is close to `r` unless a map has much fine detail
    pvalue : float
        P-value of the test, two-sided
    pvalues : tuple of float
        P-values of `r` with the first and with the second map randomised
    homogeneity : tuple of float
        P-value of the homogeneity test of each map
    studentised : tuple of float
        P-values of the studentised correlation with each map randomised. They
        count towards `pvalue` only if `both_uneven` is True
    both_uneven : bool
        Neither map clearly passed the homogeneity test (both p-values are at
        most 0.3), so the association also had to hold evenly over the surface
    eta : float
        How strong heterogeneity shared by the maps would have to be to explain
        the correlation without any association: the variance of correlations
        between unrelated maps would be ``1 + eta`` times that in the
        surrogates. It is not an estimate of what the maps share. Zero if the
        correlation is not significant
    slope : tuple of float
        Slope of the power spectrum of each map, estimated from the map
    explained : tuple of float
        Share of the variance of each map that the modes describe
    n_modes : int
        Number of modes of the surface. Fewer than 960 only if the mesh is coarse
    n_vertices, n_total : int
        Number of vertices used, and of the whole surface
    n_surrogates, seed : int
        Number of surrogates of each map, and the seed
    notes : list of str
        Remarks about the data
    """
    r: float
    r_modes: float
    pvalue: float
    pvalues: Tuple[float, float]
    homogeneity: Tuple[float, float]
    studentised: Tuple[float, float]
    both_uneven: bool
    eta: float
    slope: Tuple[float, float]
    explained: Tuple[float, float]
    n_modes: int
    n_vertices: int
    n_total: int
    n_surrogates: int
    seed: int
    notes: List[str] = field(default_factory=list)

    def to_dict(self):
        """Result as a dictionary of plain Python numbers, for example to save as JSON"""
        return asdict(self)

    def __str__(self):
        significant = self.pvalue <= ALPHA
        lines = [f'r = {self.r:.3f}, p = {self.pvalue:.2g}', '']
        if significant:
            lines += ['The maps are more strongly correlated than expected from independent maps that',
                      'are as smooth as these.', '', *self._explain_eta()]
        else:
            if max(self.pvalues) <= ALPHA:
                lines += ['The result is inconclusive. The correlation is stronger than expected from even maps,',
                          'but these maps are uneven and it does not hold evenly over the surface. A pattern',
                          'of variance or smoothness that both maps share could explain it.']
            else:
                lines += ['There is no evidence that the maps are associated. Independent maps that are as',
                          'smooth as these often have a correlation of this size.']
            lines += ['No eta* is given, because the result is not significant.']

        lines += ['', 'Checks']
        for name, p, slope in zip('AB', self.homogeneity, self.slope):
            verdict = ('differ between regions' if p <= ALPHA else 'may differ between regions' if p <= CLEAR_PASS
                       else 'show no sign of differing between regions')
            lines += [f'  Map {name}: variance and smoothness {verdict} (p = {p:.2g}).',
                      f'         Spectral slope {slope:.2f}.']
        lines += ['  p-value with map A randomised {:.2g}, with map B randomised {:.2g}. The larger counts.'.format(
            *self.pvalues)]
        if self.both_uneven:
            lines += ['  Neither map is clearly even, so the association also had to hold evenly over',
                      '  the surface: p = {:.2g} and {:.2g}. The largest p-value is reported.'.format(
                          *self.studentised)]
        elif min(self.homogeneity) <= CLEAR_PASS:
            lines += ['  One map is enough: the test is valid if the other one does not differ.']
        lines += [f'  Used {self.n_vertices:,} of {self.n_total:,} vertices, {self.n_modes} modes, and '
                  f'{self.n_surrogates:,} surrogates of each map.']
        lines += [f'  Note: {note}' for note in self.notes]
        return '\n'.join(lines)

    def _explain_eta(self):
        """What eta says about a significant result, in words"""
        if self.both_uneven:
            against = ['  Neither map clearly passed the check for heterogeneity (see Checks), but the',
                       '  association also holds evenly over the surface. That counts against 2, but does',
                       '  not rule it out.']
        else:
            against = ['  2 needs both maps to be heterogeneous. At least one shows no clear sign of it',
                       '  (see Checks). That counts against 2, but does not rule it out.']
        return ['Two things can give a correlation like this',
                '  1. The maps are truly associated.',
                '  2. The maps are unrelated, but share heterogeneity: variance or smoothness that',
                '     differs from place to place in the same way in both. The surrogates do not keep',
                '     it, so they would understate how large chance correlations are.',
                *against, '',
                f'eta* = {self.eta:.2f}: how strong 2 would have to be',
                f'  Correlations between unrelated maps would have to be {(1 + self.eta)**0.5:.2f} times as large as in',
                f'  the surrogates (this number squared is 1 + eta*). The larger eta*, the harder your',
                '  result is to explain in this way.',
                '  eta* is not a measurement of what your maps share or of how strong a true',
                '  association is, and it is not a correlation. One pair of maps cannot decide between',
                '  1 and 2. Replicate maps or data from single subjects are needed for that.']


# ------------------------------------------------------------------ input


def read_map(x):
    """
    Get one brain map as a vector.

    Parameters
    ----------
    x : array_like or str or os.PathLike
        Values, or the name of a GIFTI, FreeSurfer (``.mgh``, ``.mgz`` or
        morphometry such as ``lh.thickness``), ``.npy``, ``.txt`` or ``.csv`` file

    Returns
    -------
    np.ndarray of shape (n_vertices,)
    """
    name = 'the map'
    if isinstance(x, (str, Path)):
        name, path = str(x), _existing(x)
        ending = path.suffix.lower()
        if ending == '.npy':
            x = np.load(path)
        elif ending in ('.txt', '.csv', '.tsv', '.1d'):
            x = np.genfromtxt(path, delimiter={'.csv': ',', '.tsv': '\t'}.get(ending))
        elif path.name.lower().endswith(('.dscalar.nii', '.dtseries.nii', '.dlabel.nii', '.pscalar.nii')):
            raise ValueError(f'{name} is a CIFTI file. Extract one hemisphere first, for example: '
                             f'wb_command -cifti-separate {path.name} COLUMN -metric CORTEX_LEFT left.func.gii')
        elif ending == '.gii':
            arrays = [array.data for array in nib.load(str(path)).darrays]
            if not arrays or any(np.squeeze(array).ndim != 1 for array in arrays):
                raise ValueError(f'{name} is not a brain map. Give the two maps first and the surface last')
            x = np.stack([np.squeeze(array) for array in arrays], axis=-1)
        elif ending in ('.mgh', '.mgz', '.nii') or path.name.lower().endswith('.nii.gz'):
            image = nib.load(str(path))
            if sum(size > 1 for size in image.shape[:3]) > 1:
                raise ValueError(f'{name} is a volume. Project it onto the surface first')
            x = np.asarray(image.dataobj)
        else:
            try:
                x = nib.freesurfer.read_morph_data(str(path))
            except Exception as error:
                raise ValueError(f'cannot read a brain map from {name}') from error

    x = np.squeeze(np.asarray(x, dtype=float))
    if x.ndim != 1:
        raise ValueError(f'{name} must hold one map, but its shape is {x.shape}. Save the map to be tested on its own')
    return x


def read_surface(x):
    """
    Get the vertices and triangles of a surface.

    Parameters
    ----------
    x : tuple of array_like or str or os.PathLike
        Vertices and faces, or the name of a GIFTI or FreeSurfer surface file

    Returns
    -------
    vertices : np.ndarray of shape (n_vertices, 3)
    faces : np.ndarray of shape (n_faces, 3)
    """
    if isinstance(x, (str, Path)):
        path = _existing(x)
        try:
            if path.suffix.lower() == '.gii':
                image = nib.load(str(path))
                x = [image.agg_data(kind) for kind in ('pointset', 'triangle')]
                if any(len(part) == 0 for part in x):
                    raise ValueError('no vertices or triangles')
            else:
                x = nib.freesurfer.read_geometry(str(path))[:2]
        except Exception as error:
            raise ValueError(f'cannot read a surface from {path}. Maps and surfaces are separate files: give the '
                             'surface last') from error
    vertices, faces = x
    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError('the surface must have vertices and faces with three columns each')
    return vertices, faces


def _existing(name):
    path = Path(name).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'no such file: {name}')
    return path


def _edges(faces):
    """Each edge of the mesh once"""
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0)


def _components(edges, n):
    graph = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _has_data(x, edges, area, name):
    """
    Vertices where the map has data. Values that are not finite are missing, and
    so are large patches where the map is flat, such as a medial wall set to zero.
    """
    finite = np.isfinite(x)
    if finite.sum() < MIN_VERTICES:
        raise ValueError(f'map {name} has only {finite.sum()} finite values')
    tied = finite[edges].all(axis=1) & (x[edges[:, 0]] == x[edges[:, 1]])
    patch = _components(edges[tied], len(x))
    share = np.bincount(patch, np.where(finite, area, 0)) / area[finite].sum()
    size = np.bincount(patch)

    # a parcellated map is flat almost everywhere, not only in its largest patch
    others = np.delete(share, share.argmax())
    flat = others[(np.delete(size, share.argmax()) >= 5) & (others > 5e-4)]
    if others.sum() > 0 and flat.sum() > 0.5 * others.sum() and len(flat) > 1:
        raise ValueError(f'map {name} has the same value over whole regions, so it looks parcellated. '
                         'This test needs the map before parcellation')
    return finite & (share[patch] < FLAT_PATCH)


# ------------------------------------------------------------------ surface


def _stiffness_and_mass(vertices, faces):
    """Linear finite elements: stiffness matrix, and the area that belongs to each vertex"""
    edge = [vertices[faces[:, (i + 2) % 3]] - vertices[faces[:, (i + 1) % 3]] for i in range(3)]
    area = 0.5 * np.linalg.norm(np.cross(edge[1], edge[2]), axis=1)
    proper = area > 1e-12 * area.max()
    edge, area, faces = [e[proper] for e in edge], area[proper], faces[proper]
    rows, columns, values = [], [], []
    for i in range(3):
        for j in range(3):
            rows.append(faces[:, i])
            columns.append(faces[:, j])
            values.append((edge[i] * edge[j]).sum(axis=1) / (4 * area))
    shape = (len(vertices), len(vertices))
    stiffness = sp.csc_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape)
    return stiffness, np.bincount(faces.ravel(), np.repeat(area / 3, 3), minlength=len(vertices))


def _complete_groups(n_vertices):
    """Number of eigengroups that a mesh of this size can represent well"""
    return min(MAX_GROUPS, int(np.sqrt(n_vertices / 10 + 1)) - 1)


def surface_modes(vertices, faces, n_groups=None):
    """
    Calculate the geometric eigenmodes of a surface.

    Parameters
    ----------
    vertices : np.ndarray of shape (n_vertices, 3)
    faces : np.ndarray of shape (n_faces, 3)
    n_groups : int, optional
        Number of eigengroups. Group l has 2l + 1 modes. Default is 30 groups
        (960 modes), or fewer if the mesh is too coarse for them

    Returns
    -------
    evals : np.ndarray of shape (n_modes,)
        Eigenvalues, without the constant mode
    emodes : np.ndarray of shape (n_vertices, n_modes)
        Modes, orthonormal when weighted by vertex area
    area : np.ndarray of shape (n_vertices,)
        Area that belongs to each vertex
    """
    n_groups = n_groups or _complete_groups(len(vertices))
    n_modes = (n_groups + 1) ** 2 - 1
    stiffness, area = _stiffness_and_mass(vertices, faces)
    if not (area > 0).all():
        raise ValueError('every vertex must belong to a triangle with an area')
    root = np.sqrt(area)
    scale = sp.diags(1 / root)
    matrix = (scale @ stiffness @ scale).tocsc()
    # the shift makes the matrix invertible, and the fixed start makes the result repeatable
    evals, emodes = eigsh((matrix + matrix.T) / 2, n_modes + 1, sigma=-4 * np.pi / area.sum(),
                          v0=np.random.default_rng(0).standard_normal(len(area)))
    order = np.argsort(evals)[1:]
    return evals[order], emodes[:, order] / root[:, None], area


def _regions(vertices, n_regions):
    """Divide the surface into compact regions, the same ones every time"""
    centres = [int(((vertices - vertices.mean(axis=0))**2).sum(axis=1).argmax())]
    distance = np.full(len(vertices), np.inf)
    for _ in range(n_regions - 1):
        distance = np.minimum(distance, ((vertices - vertices[centres[-1]])**2).sum(axis=1))
        centres.append(int(distance.argmax()))
    return kmeans2(vertices, vertices[centres], minit='matrix', iter=50)[1]


def _totals(labels, n):
    """Sparse matrix that adds up values within each region"""
    return sp.csr_matrix((np.ones(len(labels), 'float32'), (labels, np.arange(len(labels)))), (n, len(labels)))


def _prepare(vertices, faces, evals, emodes, area):
    """Everything about the surface that the test needs"""
    edges = _edges(faces)
    length = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    region = _regions(vertices, N_REGIONS)
    within = (region[edges[:, 0]] == region[edges[:, 1]]) & (length > 0)
    groups = [np.arange(d**2 - 1, (d + 1)**2 - 1) for d in range(1, int(np.sqrt(len(evals) + 1)))]
    return SimpleNamespace(
        area=area, emodes=emodes.astype('float32'), groups=groups,
        log_evals=np.log(evals / evals[0]), group_evals=np.array([np.log(evals[g] / evals[0]).mean() for g in groups]),
        by_region=_totals(region, N_REGIONS),
        inner_edges=edges[within], inner_length=length[within].astype('float32')[:, None],
        edges_by_region=_totals(region[edges[within, 0]], N_REGIONS))


# ------------------------------------------------------------------ test


def _coefficients(x, surface):
    """Coefficients of a map, and the share of its variance that the modes describe"""
    x = x - np.average(x, weights=surface.area)
    coeffs = surface.emodes.T @ (surface.area * x).astype('float32')
    return coeffs, min(1.0, float((coeffs**2).sum() / (surface.area * x**2).sum()))


def _spectrum(coeffs, surface):
    """
    Relative SD of the coefficients within each eigengroup, from a smooth curve
    through the power of the groups, and the slope of that curve. The curve is a
    parabola on logarithmic axes, so a power law is a special case. Each group
    counts by its share of the variance.
    """
    size = np.array([len(g) for g in surface.groups])
    power = np.array([(coeffs[g]**2).mean() for g in surface.groups])
    usable = np.flatnonzero(power > 1e-10 * power.max())
    x, centre = surface.log_evals, surface.group_evals
    curve = np.array([0.0, -1.0, 0.0])
    if len(usable) > 3:
        half = size[usable] / 2
        # mean and variance of the logarithm of a mean of squares of normal variables
        y = np.log(power[usable]) - digamma(half) + np.log(half)
        weight = np.sqrt(half * power[usable] / polygamma(1, half))
        curvature = 0.0
        for _ in range(3):
            curve = np.polyfit(centre[usable], y - curvature, 2, w=weight / weight.max())
            # the power of a group is the mean of the curve over the group, not its value at the centre
            curvature = np.array([
                logsumexp(np.polyval(curve, x[surface.groups[k]]) - np.polyval(curve, centre[k]), b=1 / size[k])
                for k in usable])
    log_sd = np.polyval(curve, x) / 2
    sd = np.empty_like(x)
    for g in surface.groups:
        sd[g] = np.exp(np.clip(log_sd[g] - log_sd[g].mean(), -10, 10))
    slope = -np.average(np.polyval(np.polyder(curve), centre), weights=size * power)
    return sd.astype('float32')[:, None], float(slope)


def _standardise(X):
    """Columns with mean zero and length one"""
    X = X - X.mean(axis=0)
    return X / np.sqrt((X**2).sum(axis=0))


def _statistics(X, z, surface):
    """|r| of each column of `X` with `z`, and the same divided by its spread over regions"""
    parts = surface.by_region @ (_standardise(X) * z[:, None])
    r = np.abs(parts.sum(axis=0))
    return np.array([r, r / np.sqrt((parts**2).sum(axis=0))])


def _unevenness(X, surface):
    """Log variance and log squared gradient of each column of `X` in each region"""
    X = X - X.mean(axis=0)
    i, j = surface.inner_edges.T
    gradient = surface.edges_by_region @ (((X[i] - X[j]) / surface.inner_length)**2)
    return np.log(np.vstack([surface.by_region @ X**2, gradient]))


def _randomise(a, b, surface, n, rng):
    """
    Compare two maps, given by their coefficients, by randomising the first one,
    and test whether the first one is homogeneous
    """
    sd, slope = _spectrum(a, surface)
    length = [np.linalg.norm(a[g] / sd[g, 0]) for g in surface.groups]

    x = surface.emodes @ a[:, None]
    z = _standardise(surface.emodes @ b)
    observed = _statistics(x, z, surface)
    surrogates, features = [], [_unevenness(x, surface)]
    for start in range(0, n, 100):
        # a uniform rotation of a vector is its length times a random direction
        B = rng.standard_normal((len(a), min(100, n - start)), dtype='float32')
        for g, size in zip(surface.groups, length):
            B[g] *= size / np.linalg.norm(B[g], axis=0)
        Y = surface.emodes @ (B * sd)
        surrogates.append(_statistics(Y, z, surface))
        features.append(_unevenness(Y, surface))

    surrogates, features = np.hstack(surrogates), np.hstack(features)
    pvalues = (1 + (surrogates >= observed * (1 - 1e-6)).sum(axis=1)) / (n + 1)
    # standardising over the map and its surrogates together keeps them exchangeable
    features = (features - features.mean(axis=1, keepdims=True)) / features.std(axis=1, keepdims=True)
    unevenness = (features**2).sum(axis=0)
    homogeneity = (1 + (unevenness[1:] >= unevenness[0] * (1 - 1e-9)).sum()) / (n + 1)
    return SimpleNamespace(r=float(pvalues[0]), studentised=float(pvalues[1]), homogeneity=float(homogeneity),
                           quantile=float(np.quantile(surrogates[0], 1 - ALPHA)), slope=slope)


def _checksum(*arrays):
    digest = hashlib.sha1()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _load_modes(path, checksum):
    """Modes from a file written by `_save_modes`, or None if they belong to another surface or mask"""
    try:
        with np.load(path) as saved:
            if str(saved['checksum']) != checksum:
                return None
            return saved['evals'], saved['emodes'], saved['area']
    except (KeyError, ValueError, OSError, zipfile.BadZipFile) as error:
        raise ValueError(f'{path} was not written by this command, so it has been left as it is. '
                         'Choose another name for the file of modes') from error


def compare_maps_auto(map_a, map_b, surface, modes_file=None, n=1000, seed=0):
    """
    Test whether two brain maps are associated, without any settings to choose.

    Everything that could be tuned is either set by a rule or estimated from the
    maps, and the checks that the test depends on are part of it. The result
    does not depend on which map is given first.

    Parameters
    ----------
    map_a, map_b : array_like or str
        One value per vertex of the surface, or the name of a file (GIFTI,
        FreeSurfer, ``.npy``, ``.txt`` or ``.csv``). One hemisphere at a time
    surface : str or tuple of (vertices, faces)
        The surface that the maps are on, such as the pial or midthickness
        surface, as a GIFTI or FreeSurfer file or as two arrays
    modes_file : str, optional
        File (``.npz``) in which to keep the modes of the surface. They are read
        from it if they fit the surface and the missing vertices, and otherwise
        calculated and saved. This saves time when many maps are compared
    n : int, optional
        Number of surrogates of each map. More make the p-value more precise,
        and do not change what it means. Default 1000
    seed : int, optional
        Seed of the random numbers. Default 0, which gives the same result
        every time

    Returns
    -------
    AutoResult
        Print it for a summary in words

    Notes
    -----
    The steps are:

    1. Leave out vertices without data: values that are not finite, and flat
       patches of more than 1% of the surface, such as a medial wall set to
       zero. Keep the largest connected piece.
    2. Calculate 960 modes (30 eigengroups) of that piece.
    3. Describe both maps by these modes, and fit a smooth curve to the power
       spectrum of each map. The curve sets the scale of the modes within each
       eigengroup, in place of the exponent of 1 in the published method.
    4. Randomise each map in turn and take the larger p-value for r.
    5. Test each map for homogeneity with the same surrogates.
    6. Unless at least one map clearly passes (p > 0.3), also divide r by its
       spread over 24 regions, and report the largest of the four p-values. The
       level is high because a test that does not reject is weak evidence that a
       map is homogeneous.

    If either map is homogeneous and the maps are independent, the false
    positive rate is at most the nominal level, up to the error in fitting the
    curve. Step 6 cannot change that, because it only makes the p-value
    larger. It allows for variance that is uneven in the same way in both maps,
    and assumes that the regions are larger than the distance over which the
    maps are correlated. This part was checked by simulation, not proved. It
    also lowers the power, so a large p-value from two uneven maps is weak
    evidence that they are not associated.

    No test of one pair of maps can rule out every kind of shared heterogeneity.
    `eta` is how strong it would have to be to explain the result.
    """
    vertices, faces = read_surface(surface)
    if len(vertices) < MIN_VERTICES:
        raise ValueError(f'the surface has only {len(vertices)} vertices, and at least {MIN_VERTICES} are needed')
    maps = [read_map(x) for x in (map_a, map_b)]
    for name, x in zip('AB', maps):
        if len(x) != len(vertices):
            hint = '. It seems to hold both hemispheres: test them one at a time' if len(x) == 2 * len(vertices) else ''
            raise ValueError(f'map {name} has {len(x):,} values but the surface has {len(vertices):,} vertices{hint}')
    if int(n) != n or n < 19:
        raise ValueError('`n` must be a whole number of at least 19')
    n = int(n)

    _, area = _stiffness_and_mass(vertices, faces)
    edges = _edges(faces)
    valid = (area > 0) & np.all([_has_data(x, edges, area, name) for name, x in zip('AB', maps)], axis=0)
    inside = faces[valid[faces].all(axis=1)]
    used = np.zeros(len(vertices), bool)
    used[inside] = True
    piece = _components(_edges(inside), len(vertices)) if len(inside) else np.zeros(len(vertices), int)
    keep = used & (piece == np.bincount(piece, np.where(used, area, 0)).argmax())
    share = area[keep].sum() / area.sum()
    if share < 0.5 or keep.sum() < MIN_VERTICES:
        raise ValueError(f'both maps have data on only {100 * share:.0f}% of the surface ({keep.sum():,} vertices). '
                         f'At least half of it and {MIN_VERTICES} vertices are needed. Use maps without a threshold')
    notes = []
    if share < 0.8:
        notes.append(f'{100 * (1 - share):.0f}% of the surface has no data in one of the maps. The result is about '
                     'the rest.')

    index = np.cumsum(keep) - 1
    vertices, faces = vertices[keep], index[faces[keep[faces].all(axis=1)]]
    a, b = (x[keep] for x in maps)
    if min(a.std(), b.std()) == 0:
        raise ValueError('a map has the same value everywhere')

    checksum = _checksum(vertices.astype('float32'), faces.astype('int64'))
    modes_path = Path(modes_file).expanduser() if modes_file else None
    modes = _load_modes(modes_path, checksum) if modes_path and modes_path.exists() else None
    if modes is None:
        logger.info('Calculating the modes of a surface with %s vertices. This takes seconds to minutes.',
                    f'{len(vertices):,}')
        modes = surface_modes(vertices, faces)
        if modes_path:
            with open(modes_path, 'wb') as file:
                np.savez(file, checksum=checksum, evals=modes[0], emodes=modes[1].astype('float32'), area=modes[2])
    surface = _prepare(vertices, faces, *modes)

    # both use the same random numbers, so that the order of the maps does not matter
    (ca, share_a), (cb, share_b) = (_coefficients(x, surface) for x in (a, b))
    first, second = (_randomise(x, z, surface, n, np.random.default_rng(seed)) for x, z in ((ca, cb), (cb, ca)))
    r = float(_standardise(a) @ _standardise(b))
    r_modes = float(_standardise(surface.emodes @ ca) @ _standardise(surface.emodes @ cb))
    if min(share_a, share_b) < 0.8:
        notes.append(f'the modes describe {100 * share_a:.0f}% of the variance of map A and {100 * share_b:.0f}% of '
                     f'map B. Finer detail is not tested. Without it, r = {r_modes:.3f}.')
    both_uneven = max(first.homogeneity, second.homogeneity) <= CLEAR_PASS
    pvalue = max(first.r, second.r)
    if both_uneven:
        pvalue = max(pvalue, first.studentised, second.studentised)
    eta = max(0.0, (abs(r_modes) / max(first.quantile, second.quantile))**2 - 1) if pvalue <= ALPHA else 0.0

    def pair(name):
        return getattr(first, name), getattr(second, name)

    return AutoResult(
        r=r, r_modes=r_modes, pvalue=pvalue, pvalues=pair('r'), homogeneity=pair('homogeneity'),
        studentised=pair('studentised'), both_uneven=both_uneven, eta=eta, slope=pair('slope'),
        explained=(share_a, share_b), n_modes=len(ca), n_vertices=int(keep.sum()), n_total=len(keep),
        n_surrogates=n, seed=seed, notes=notes)


# ------------------------------------------------------------------ command


def _demo():
    """Results for simulated maps on an ellipsoid: an independent pair and an associated pair"""
    from scipy.spatial import ConvexHull

    n = 3000
    z = 1 - (2 * np.arange(n) + 1) / n
    angle = np.pi * (1 + 5**0.5) * np.arange(n)
    points = np.c_[np.sqrt(1 - z**2) * np.cos(angle), np.sqrt(1 - z**2) * np.sin(angle), z]
    faces, vertices = ConvexHull(points).simplices, points * [45, 80, 50]
    evals, emodes, _ = surface_modes(vertices, faces)
    coeffs = np.random.default_rng(1).standard_normal((len(evals), 2)) / np.sqrt(evals)[:, None]
    a, b = (emodes @ coeffs).T
    for title, second in (('two independent maps', b), ('two associated maps', a + b)):
        print(f'\n=== Simulated example: {title} ===\n')
        print(compare_maps_auto(a, second, (vertices, faces)))


def main(argv=None):
    """Command line: compare two brain maps on a surface"""
    parser = argparse.ArgumentParser(
        description='Test whether two brain maps are associated. There is nothing to tune: everything is fixed or '
                    'estimated from the maps, and the assumptions of the test are checked.',
        epilog='Give one hemisphere at a time, with one value per vertex. Vertices without data can be NaN or zero.')
    parser.add_argument('map_a', nargs='?', help='first map (.gii, .mgh, .mgz, FreeSurfer morphometry, .npy, .txt or '
                                                  '.csv)')
    parser.add_argument('map_b', nargs='?', help='second map')
    parser.add_argument('surface', nargs='?', help='surface that the maps are on (.surf.gii or FreeSurfer, for example '
                                                    'lh.pial)')
    parser.add_argument('--modes', metavar='FILE', help='keep the modes of the surface in this .npz file, to save time '
                                                        'when many maps are compared')
    parser.add_argument('--json', metavar='FILE', help='also save the result in this file')
    parser.add_argument('-n', type=int, default=1000, help='surrogates of each map (default %(default)s)')
    parser.add_argument('--seed', type=int, default=0, help='seed of the random numbers (default %(default)s)')
    parser.add_argument('--demo', action='store_true', help='run on simulated maps, to check that everything works')
    args = parser.parse_args(argv)

    if args.demo:
        _demo()
        return 0
    if args.surface is None:
        parser.error('give two maps and a surface, or --demo to try it on simulated maps')
    logging.basicConfig(format='%(message)s', level=logging.INFO)
    try:
        result = compare_maps_auto(args.map_a, args.map_b, args.surface, args.modes, args.n, args.seed)
    except (ValueError, OSError) as error:
        print(f'Error: {error}.', file=sys.stderr)
        return 1
    print(result)
    if args.json:
        Path(args.json).write_text(json.dumps(result.to_dict(), indent=2) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
