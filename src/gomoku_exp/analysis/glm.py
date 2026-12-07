"""Small GLM toolkit: logistic and Poisson regression with cluster-robust
(sandwich) standard errors, joint Wald tests and the Holm correction.

A GLM with cluster-robust errors is the same estimator as GEE with an
independence working correlation, which is what the proposal's tests use.
Implemented with numpy/scipy so no extra statistics package is needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class GLMResult:
    names: list
    beta: np.ndarray
    cov: np.ndarray
    family: str
    n: int
    n_clusters: int
    converged: bool
    dispersion: float          # Pearson chi2 / df (overdispersion check for Poisson)
    problem: str | None = None  # why the estimates cannot be trusted, if they cannot
    note: str | None = None     # how the standard errors were computed, when not the default

    @property
    def estimable(self) -> bool:
        return self.problem is None

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov), 0, None))

    def table(self) -> pd.DataFrame:
        z = self.beta / np.where(self.se > 0, self.se, np.nan)
        p = 2 * stats.norm.sf(np.abs(z))
        lo, hi = self.beta - 1.96 * self.se, self.beta + 1.96 * self.se
        df = pd.DataFrame({"term": self.names, "coef": self.beta, "se": self.se, "z": z, "p": p,
                           "ci_low": lo, "ci_high": hi})
        if self.family in ("logit", "poisson"):
            label = "odds_ratio" if self.family == "logit" else "rate_ratio"
            df[label] = np.exp(self.beta)
        return df

    def wald(self, terms: list[str]) -> dict:
        """Joint Wald chi-square test that all listed coefficients are zero."""
        idx = [self.names.index(t) for t in terms if t in self.names]
        if not idx:
            return {"terms": terms, "chi2": np.nan, "df": 0, "p": np.nan}
        b = self.beta[idx]
        v = self.cov[np.ix_(idx, idx)]
        try:
            chi2 = float(b @ np.linalg.pinv(v) @ b)
        except np.linalg.LinAlgError:
            chi2 = np.nan
        return {"terms": terms, "chi2": chi2, "df": len(idx), "p": float(stats.chi2.sf(chi2, len(idx)))}


def fit_glm(X: np.ndarray, y: np.ndarray, groups, family: str, names: list[str],
            offset: np.ndarray | None = None, ridge: float = 1e-6,
            max_iter: int = 200, tol: float = 1e-9) -> GLMResult:
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    off = np.zeros(n) if offset is None else np.asarray(offset, float)
    beta = np.zeros(k)
    if family == "poisson":
        beta[0] = np.log(max(y.mean(), 1e-6)) - off.mean()
    converged = False
    for _ in range(max_iter):
        eta = X @ beta + off
        mu, var = _mean_var(eta, family)
        grad = X.T @ (y - mu) - ridge * beta
        hess = X.T @ (var[:, None] * X) + ridge * np.eye(k)
        step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    eta = X @ beta + off
    mu, var = _mean_var(eta, family)
    hess = X.T @ (var[:, None] * X) + ridge * np.eye(k)
    bread = np.linalg.pinv(hess)
    resid = (y - mu)[:, None] * X
    groups = pd.Series(np.asarray(groups)).astype(str).to_numpy()
    uniq = np.unique(groups)
    meat = np.zeros((k, k))
    for g in uniq:
        s = resid[groups == g].sum(axis=0)
        meat += np.outer(s, s)
    G = len(uniq)
    dispersion = float(np.sum((y - mu) ** 2 / np.clip(var, 1e-12, None)) / max(n - k, 1))
    note = None
    if G > k:
        corr = (G / (G - 1)) * ((n - 1) / max(n - k, 1))   # small-sample (CR1) factor
        cov = corr * bread @ meat @ bread
    else:
        # Too few runs for cluster-robust errors (they collapse towards zero). Fall back to
        # model-based errors, inflated for overdispersion; these ignore within-run correlation.
        cov = bread * max(dispersion, 1.0)
        note = (f"only {G} runs for {k} coefficients, so run-clustered errors are impossible; "
                "model-based errors scaled by the dispersion are used instead, which ignore "
                "correlation within runs (treat p-values as optimistic)")
    problem = None
    if family == "logit" and (y.min() == y.max()):
        problem = "the outcome has no variation (every observation is the same)"
    elif family == "poisson" and y.sum() == 0:
        problem = "the count is zero for every observation"
    elif not converged:
        problem = "the fit did not converge"
    elif np.max(np.abs(beta[1:])) > 12 if k > 1 else False:
        problem = "(quasi-)complete separation: some coefficient is unboundedly large"
    return GLMResult(names=names, beta=beta, cov=cov, family=family, n=n, n_clusters=G,
                     converged=converged, dispersion=dispersion, problem=problem, note=note)


def _mean_var(eta, family):
    if family == "logit":
        eta = np.clip(eta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        return mu, np.clip(mu * (1 - mu), 1e-10, None)
    if family == "poisson":
        mu = np.exp(np.clip(eta, -30, 30))
        return mu, np.clip(mu, 1e-10, None)
    raise ValueError(family)


def design(df: pd.DataFrame, numeric: list[str] = (), factors: dict | None = None,
           interactions: list[tuple[str, str]] = ()) -> tuple[np.ndarray, list[str]]:
    """Intercept + numeric columns + treatment-coded factors (dict name -> reference
    level) + numeric x factor interactions."""
    factors = factors or {}
    cols, names = [np.ones(len(df))], ["Intercept"]
    for c in numeric:
        cols.append(df[c].to_numpy(float))
        names.append(c)
    dummies = {}
    for f, ref in factors.items():
        present = sorted(df[f].dropna().unique(), key=str)
        if len(present) < 2:          # a factor with one level cannot be estimated: leave it out
            continue
        if ref not in present:        # requested reference level absent: use the first level present
            ref = present[0]
        levels = [lv for lv in present if lv != ref]
        for lv in levels:
            col = (df[f] == lv).to_numpy(float)
            name = f"{f}[{lv}]"
            dummies.setdefault(f, []).append((name, col))
            cols.append(col)
            names.append(name)
    for num, f in interactions:
        for name, col in dummies.get(f, []):
            cols.append(col * df[num].to_numpy(float))
            names.append(f"{num}:{name}")
    return np.column_stack(cols), names


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (NaN entries are left out)."""
    items = sorted(((p, k) for k, p in pvalues.items() if p == p), key=lambda t: t[0])
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[k] = running
    for k, p in pvalues.items():
        adjusted.setdefault(k, float("nan"))
    return adjusted
