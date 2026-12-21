"""Failure is positive. Keep both models paired across folds and resamples."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def comparisons(y, score):
    y, score = np.asarray(y, bool), np.asarray(score, float)
    if not np.isfinite(score).all() or y.all() or not y.any():
        raise ValueError("AUROC needs finite scores and both classes")
    diff = score[y, None] - score[~y]
    return (diff > 0) + 0.5 * (diff == 0)


def auc(y, score):
    return float(comparisons(y, score).mean())


def interval(y, groups, scores, seed, draws=4000):
    # Each positive/negative pair occurs m_pos * m_neg times in a
    # bootstrap sample, where m is the multiplicity of its repository.
    _, index = np.unique(groups, return_inverse=True)
    n = index.max() + 1
    samples = np.random.default_rng(seed).integers(n, size=(draws, n))
    counts = np.array([np.bincount(row, minlength=n) for row in samples])
    pos, neg = counts[:, index[y]], counts[:, index[~y]]
    denominator = pos.sum(1) * neg.sum(1)
    valid = denominator > 0
    pairs = comparisons(y, scores[-1])
    if len(scores) == 2:
        pairs -= comparisons(y, scores[0])
    totals = np.einsum("bi,ij,bj->b", pos, pairs, neg)
    return np.percentile(totals[valid] / denominator[valid], [2.5, 97.5]).tolist()


def panel(rows):
    # The ECDF reference is the original training split, before cross-validation.
    keys = sorted(rows[0]["audit_scores"])
    x = np.array([[r["audit_scores"][k] for k in keys] for r in rows])
    train = x[[r["split"] == "train" for r in rows]]
    if len(keys) != 4 or not len(train) or not np.isfinite(x).all():
        raise ValueError("Invalid four-critic panel")
    ranks = (train[:, None, :] <= x).mean(axis=0)
    return ranks.std(axis=1, ddof=1)


def predict(x, y, test, fixed=False):
    train = x[~test]
    sd = train.std(axis=0)
    z = (x - train.mean(axis=0)) / np.where(sd < 1e-12, 1, sd)
    if fixed:
        return z[test].sum(axis=1)
    design = np.column_stack((np.ones(len(y)), z))
    a, b = design[~test], y[~test]

    def objective(w):
        logits = a @ w
        loss = np.logaddexp(0, logits).sum() - b @ logits + 0.005 * (w @ w)
        return loss, a.T @ (expit(logits) - b) + 0.01 * w

    fit = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-7},
    )
    if np.max(np.abs(fit.jac)) > 1e-5:
        raise RuntimeError(fit.message)
    return expit(design[test] @ fit.x)


def endpoint(rows):
    y = np.array([r["g"] == 0 for r in rows])
    groups = np.array([r["group"] for r in rows])
    ids = np.unique(groups)
    c = np.array([r["c"] for r in rows])
    u = np.array([r["u"] for r in rows])
    result = {
        "selector": auc(y, -c),
        "panel": auc(y, u),
        "panel_ci": interval(y, groups, [u], 0),
    }
    within = []
    for method in ("loro", "five_fold", "fixed"):
        fixed = method == "fixed"
        splits = [[g] for g in ids]
        if method == "five_fold":
            shuffled = np.random.default_rng(0).permutation(ids)
            splits = [shuffled[j::5] for j in range(5)]
        x = np.column_stack((-c if fixed else c, u))
        predictions = np.full((2, len(y)), np.nan)
        for fold in splits:
            test = np.isin(groups, fold)
            for j in range(2):
                predictions[j, test] = predict(x[:, : j + 1], y, test, fixed)
            if method == "loro" and y[test].any() and (~y[test]).any():
                base, both = [auc(y[test], p[test]) for p in predictions]
                within.append((int(test.sum()), both - base))
        base, both = [auc(y, p) for p in predictions]
        result[method] = {
            "base": base,
            "both": both,
            "delta": both - base,
            "ci": interval(y, groups, predictions, 12 if fixed else 11),
        }
    covered = sum(n for n, _ in within)
    result["within_repo"] = {
        "rows": covered,
        "groups": len(within),
        "delta": sum(n * d for n, d in within) / covered,
    }
    return result


def judge_increments(rows):
    y = np.array([r["g"] == 0 for r in rows])
    groups = np.array([r["group"] for r in rows])
    selector = np.array([-r["c"] for r in rows])
    judge = np.array([-r["judges"]["gpt-6-sol"] for r in rows])
    u = np.array([r["u"] for r in rows])
    results = {}
    for key, base, feature, fixed in [
        ("judge_added", selector, judge, True),
        ("panel_added", judge, u, True),
        ("panel_added_logistic", judge, u, False),
    ]:
        scores = np.empty(len(y))
        for group in np.unique(groups):
            test = groups == group
            scores[test] = predict(np.column_stack((base, feature)), y, test, fixed)
        results[key] = {
            "delta": auc(y, scores) - auc(y, base),
            "ci": interval(y, groups, [base, scores], 0, 2000),
        }
    return results
