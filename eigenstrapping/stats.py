from scipy import special, stats as sstats
from sklearn.neighbors import KernelDensity
import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import correlation
from netneurotools import stats
from neuromaps.stats import compare_images

def compare_maps(src, trg, metric='pearsonr', ignore_zero=True, nulls=None,
                   nan_policy='omit', return_nulls=False):
    """
    Correlates two brain maps and, given surrogates of the first, tests the
    correlation against them. Calls :func:`neuromaps.stats.compare_images` with
    `nulls` transposed, so that surrogates from this package can be passed as
    they are.

    Parameters
    ----------
    src, trg : array-like or image or filename, or tuple of these
        The two maps. A tuple holds the left and right hemispheres, which are
        analysed together.
    metric : str or callable, optional
        'pearsonr', 'spearmanr', or a function of two maps that returns one
        number. Default 'pearsonr'
    ignore_zero : bool, optional
        Leave out the vertices where either map is zero, such as those of the
        medial wall. Default True
    nulls : np.ndarray of shape (n_surrogates, n_vertices)
        Surrogates of `src`
    nan_policy : str, optional
        What to do with vertices where either map is NaN: leave them out
        ('omit'), raise an error ('raise') or use them ('propagate').
        Default 'omit'
    return_nulls : bool, optional
        Also return the correlations of the surrogates. Default False

    Returns
    -------
    similarity : float
        Value of `metric` for the two maps
    pvalue : float
        P-value from the surrogates
    nulls : np.ndarray of shape (n_surrogates,)
        Value of `metric` for each surrogate, if `return_nulls` is True
    """
    
    return compare_images(src, trg, metric=metric, ignore_zero=ignore_zero, 
                    nulls=nulls.T, nan_policy=nan_policy, return_nulls=return_nulls)

def compare_maps_both(src, trg, src_nulls, trg_nulls, **kwargs):
    """
    Compares images `src` and `trg` using surrogates of each, and reports the
    larger of the two p-values.

    If the maps are independent, the larger p-value controls the false positive
    rate when the surrogates of *either* map are valid; it is not necessary to
    know which. The surrogates of `src` and `trg` may come from different null
    models. It gives no protection if both sets of surrogates are invalid.

    Parameters
    ----------
    src, trg : tuple or str or os.PathLike or img_like or array-like
        Images or parcellated data to be compared
    src_nulls, trg_nulls : array_like
        Null data for `src` and for `trg`
    kwargs
        Passed to :func:`compare_maps`, except `nulls` and `return_nulls`

    Returns
    -------
    similarity : float
        Value of `metric` for the two maps
    pvalue : float
        The larger of the two p-values
    pvalues : tuple of float
        P-values from `src_nulls` and from `trg_nulls`
    """
    similarity, p_src = compare_maps(src, trg, nulls=src_nulls, **kwargs)
    _, p_trg = compare_maps(trg, src, nulls=trg_nulls, **kwargs)

    return similarity, max(p_src, p_trg), (p_src, p_trg)

def gpd_inference(perms, stat=0.15, per=0.10):
    """
    Report the tail-estimated p-value for faster inference using a
    Generalized Pareto distribution.

    Parameters
    ----------
    perms : np.ndarray of shape (N,)
        Statistical values with target brain map (e.g., Pearson correlation)
    stat : float, optional
        Empirical stat (e.g. Pearson correlation) of original brain map
        and target brain map. Default is 0.15.
    per : float, optional
        Fraction of highest correlation values to keep (0 < per <= 1).
        Default is 0.10.

    Returns
    -------
    float
        Estimated p-value

    """
    if per <= 0.0 or per > 1:
        raise ValueError("Percentage of correlation values to keep from null distribution must be between 0 and 1")
    
    # Extract the tail values above the (1 - per) quantile threshold
    threshold = np.quantile(perms, 1 - per)
    tail_values = perms[perms > threshold]
    
    # Fit the Generalized Pareto Distribution to the tail values
    params = sstats.genpareto.fit(tail_values)
    
    # Calculate the p-value using the CDF of the fitted GPD
    return 1 - sstats.genpareto.cdf(stat, *params)
    

def msle(y_true, y_pred):
    """Compute the Mean Squared Logarithmic Error."""
    return np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)

def fdr_bh(pvals):
    """Compute the Benjamini-Hochberg procedure for false discovery rate correction"""
    ranked_pvals = sstats.rankdata(pvals)
    fdr = pvals * len(pvals) / ranked_pvals
    fdr[fdr > 1] = 1
    return fdr


def joint_differential_entropy(x, y, b=0.5):
    """ Compute the joint differential entropy of x and y """
    data = np.vstack([x, y]).T
    
    # estimate using KDE
    kde = KernelDensity(kernel="gaussian", bandwidth=b).fit(data)
    
    # evaluate density at data
    log_density = kde.score_samples(data)
    
    # compute the joint differential entropy
    return -np.mean(log_density)

def conditional_entropy(x, array, flatten=True, n_jobs=1, **kwargs):
    """ Calculates conditional entropy of an empirical array given a set of surrogates """
    ent_x = sstats.differential_entropy(x)
    conds = np.row_stack(
        Parallel(n_jobs=n_jobs)(
            delayed(_cent)(x, ent_x, array[i]) for i in range(array.shape[0])
        )
    )
    if flatten:
        return conds.squeeze().flatten()
    
    return conds.squeeze()
    
def _cent(x, ent_x, y):
    joint_ent = joint_differential_entropy(x, y)
    cond = joint_ent - ent_x
    
    return cond
        
def kl(x, array, b=0.5, kernel='gaussian', flatten=True, n_jobs=1):
    """ Computes KL divergence of surrs to empirical array """
    # estimate using KDE
    pdf_x = _kde(x.reshape(-1, 1), kernel, b)
    
    pdfs = np.row_stack(
        Parallel(n_jobs=n_jobs)(
            delayed(_kde)(array[j].reshape(-1, 1), kernel=kernel, b=b) for j in range(array.shape[0])
        )
    )
    ks = []
    for j in range(pdfs.shape[0]):
        pdf_y = pdfs[j]
        k = sstats.entropy(pdf_x, pdf_y)
        ks.append(k)
    
    if flatten:
        np.asarray(ks).flatten()
    
    return np.asarray(ks)

def _kde(x, kernel, b):
    # Avoid division by zero and log(0)
    epsilon = 1e-10
    
    # estimate using KDE
    kde_x = KernelDensity(kernel=kernel, bandwidth=b).fit(x)
    pdf_x = np.exp(kde_x.score_samples(x))
    pdf_x += epsilon
    return pdf_x

def normalize(x):
    """
    Normalize a vector to [0, 1] range.
    """
    min_val = np.min(x)
    max_val = np.max(x)
    return (x - min_val) / (max_val - min_val)

def distance_correlation(x, nulls, bins=100, flatten=True):
    """ 
    Distance correlation between empirical and nulls.
    """
    # main loop over nulls
    Is = []
    for j in range(nulls.shape[0]):
        y = nulls[j]
        I = correlation(x, y)
        # rescale to be between -1 and 1
        I -= 1
        I *= -1
        Is.append(I)
    
    if flatten:
        return np.asarray(Is).flatten()
    
    return np.asarray(Is)
        
def ks(x, nulls, flatten=True):
    """
    Measures difference in underlying distribution (or non-Gaussianity) of a 
    surrogate dataset using the Kolmogorov-Smirnov test
    """
    ks_nulls = []
    for j in range(nulls.shape[0]):
        y = nulls[j]
        ks = -np.log10(sstats.kstest(x, y)[1]+1e-3)
        ks_nulls.append(ks)
    
    if flatten:
        return np.asarray(ks_nulls).flatten()
    
    return np.asarray(ks_nulls)

def _as_rows(X, Y):
    """ Make both inputs 2-D and check that their rows have the same length """
    if not (isinstance(X, np.ndarray) and isinstance(Y, np.ndarray)):
        raise TypeError('both inputs must be numpy arrays')
    X, Y = np.atleast_2d(X), np.atleast_2d(Y)
    if X.shape[1] != Y.shape[1]:
        raise ValueError(f'rows of the inputs differ in length: {X.shape[1]} and {Y.shape[1]}')
    
    return X, Y

def pearsonr(X, Y, ddof=1, nan_policy='omit'):
    """
    Pearson correlation of every map in `X` with every map in `Y`.

    Parameters
    ----------
    X, Y : np.ndarray of shape (n_vertices,) or (n_maps, n_vertices)
        Maps to correlate, one per row
    ddof : int, optional
        Has no effect, since it cancels in a correlation
    nan_policy : {'omit', 'raise', 'propagate'}, optional
        For each pair of maps, leave out the vertices where either is NaN,
        raise an error, or return NaN. Default 'omit'

    Returns
    -------
    np.ndarray of shape (n_maps in `X`, n_maps in `Y`)
        Correlation coefficients

    """
    X, Y = _as_rows(X, Y)
    if nan_policy not in ('omit', 'raise', 'propagate'):
        raise ValueError(f"`nan_policy` must be 'omit', 'raise' or 'propagate', not {nan_policy!r}")
    
    missing = np.isnan(X).any() or np.isnan(Y).any()
    if missing and nan_policy == 'raise':
        raise ValueError('the maps contain NaNs')
    
    if missing and nan_policy == 'omit':
        use_x, use_y = (~np.isnan(X)).astype(float), (~np.isnan(Y)).astype(float)
        # centring first limits rounding error in the sums below
        X = np.nan_to_num(X - np.nanmean(X, axis=1, keepdims=True))
        Y = np.nan_to_num(Y - np.nanmean(Y, axis=1, keepdims=True))
        # each sum is over the vertices that a pair of maps has in common
        size, sum_x, sum_y = use_x @ use_y.T, X @ use_y.T, use_x @ Y.T
        cov = X @ Y.T - sum_x * sum_y / size
        var_x = X**2 @ use_y.T - sum_x**2 / size
        var_y = use_x @ (Y**2).T - sum_y**2 / size
        return cov / np.sqrt(var_x * var_y)
    
    X = X - X.mean(axis=1, keepdims=True)
    Y = Y - Y.mean(axis=1, keepdims=True)
    
    return (X @ Y.T) / np.outer(np.linalg.norm(X, axis=1), np.linalg.norm(Y, axis=1))

def spearmanr(X, Y):
    """
    Spearman rank correlation of every map in `X` with every map in `Y`.

    Parameters
    ----------
    X, Y : np.ndarray of shape (n_vertices,) or (n_maps, n_vertices)
        Maps to correlate, one per row

    Returns
    -------
    np.ndarray of shape (n_maps in `X`, n_maps in `Y`)
        Correlation coefficients

    """
    X, Y = _as_rows(X, Y)
    
    return pearsonr(sstats.rankdata(X, axis=1), sstats.rankdata(Y, axis=1))

def pairwise_r(X, flatten=False, nan_policy='omit'):
    """
    Pearson correlation between all maps in `X`.

    Parameters
    ----------
    X : np.ndarray of shape (n_maps, n_vertices) or (n,)
        Maps to correlate, one per row. If `X` has one dimension, element
        (i, j) of the output is instead the correlation of `X` with itself
        shifted circularly by j - i.
    flatten : bool, optional
        Return the elements above the diagonal as a vector. Applies only to
        2-D input. Default False
    nan_policy : str, optional
        See :func:`pearsonr`. Default 'omit'

    Returns
    -------
    np.ndarray of shape (n_maps, n_maps) or (n_maps * (n_maps - 1) / 2,)
        Correlation coefficients

    """
    if X.ndim == 1:
        n = len(X)
        if n < 2:
            return np.zeros((n, n))
        index = np.arange(n)
        shifted = X[(index - index[:, None]) % n]
        by_shift = pearsonr(X, shifted, nan_policy=nan_policy)[0]
        return by_shift[(index - index[:, None]) % n]
    
    corr = pearsonr(X, X, nan_policy=nan_policy)
    if flatten:
        return corr[np.triu_indices(len(X), k=1)]
    
    return corr

def nonparp(stat, dist):
    """
    Two-sided p-value of `stat`, as the proportion of the null distribution
    `dist` that is further from zero.

    Parameters
    ----------
    stat : float
        Observed statistic
    dist : np.ndarray of shape (n_surrogates,)
        Statistic of each surrogate

    Returns
    -------
    float
        P-value. This is zero if no surrogate exceeds `stat`

    """
    return np.mean(np.abs(dist) > np.abs(stat))
