import numpy as np
from sklearn.metrics import f1_score
from gnn_extensions.asep_experiment import threshold_from_rows


def test_vectorized_threshold_matches_macro_sklearn_reference():
    rng=np.random.default_rng(38)
    rows=[dict(y=rng.integers(2,size=n).tolist(),p=rng.random(n).tolist()) for n in [11,25,87,143]]
    rows.append(dict(y=[0]*9,p=[.2]*9))
    grid=np.linspace(.01,.8,80)
    expected=grid[np.argmax([np.mean([f1_score(r['y'],np.asarray(r['p'])>=t,zero_division=0) for r in rows]) for t in grid])]
    assert threshold_from_rows(rows)==expected
