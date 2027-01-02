"""Flag depths, or whole wells, whose logs look unlike the training wells."""

import numpy as np
import pandas as pd

CURVES = ["GR", "ILD_log10", "DeltaPHI", "PHIND"]


class DomainCheck:
    """Mahalanobis distance to the training logs, cut at their 99th percentile."""

    def fit(self, df: pd.DataFrame) -> "DomainCheck":
        x = df[CURVES].to_numpy()
        self.center = np.median(x, axis=0)
        core = x[(np.abs(x - self.center) <= 5 * x.std(axis=0)).all(axis=1)]
        self.precision = np.linalg.inv(np.cov(core.T))
        self.limit = np.quantile(self.distance(df), 0.99)
        self.well_medians = df.groupby("Well")[CURVES].median()
        return self

    def shifted_curves(self, df: pd.DataFrame) -> list[str]:
        """Curves whose typical value in this well is well outside that of every training well.

        A miscalibrated tool moves a whole curve while each sample still looks plausible, which
        the sample-by-sample check misses.
        """
        low, high = self.well_medians.min(), self.well_medians.max()
        margin = 0.25 * (high - low)
        median = df[CURVES].median()
        return [c for c in CURVES if not low[c] - margin[c] <= median[c] <= high[c] + margin[c]]

    def distance(self, df: pd.DataFrame) -> np.ndarray:
        delta = df[CURVES].to_numpy() - self.center
        return np.sqrt(np.einsum("ij,jk,ik->i", delta, self.precision, delta))

    def in_domain(self, df: pd.DataFrame) -> np.ndarray:
        return self.distance(df) <= self.limit
