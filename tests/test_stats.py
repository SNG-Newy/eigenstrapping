import sys
from pathlib import Path
import numpy as np
from scipy import stats as sstats

sys.path.append(str(Path(__file__).resolve().parents[1]))
from eigenstrapping import stats


def test_gpd_inference_tail_selection():
    perms = np.linspace(0, 1, 100)
    stat = 0.95
    per = 0.1

    threshold = np.quantile(perms, 1 - per)
    tail_values = perms[perms > threshold]
    params = sstats.genpareto.fit(tail_values)
    expected = 1 - sstats.genpareto.cdf(stat, *params)

    result = stats.gpd_inference(perms, stat=stat, per=per)
    assert np.isclose(result, expected)


def test_pearsonr_leaves_out_nans_for_each_pair():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(4, 50)), rng.normal(size=(2, 50))
    X[1, 3] = Y[0, 7] = np.nan

    expected = np.empty((4, 2))
    for i, x in enumerate(X):
        for j, y in enumerate(Y):
            ok = ~np.isnan(x + y)
            expected[i, j] = sstats.pearsonr(x[ok], y[ok])[0]

    np.testing.assert_allclose(stats.pearsonr(X, Y), expected, atol=1e-12)
