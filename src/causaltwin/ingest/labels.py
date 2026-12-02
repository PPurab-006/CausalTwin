"""Observable future-failure labeling over TwinFrame grids."""

from __future__ import annotations

import numpy as np

from causaltwin.ingest.grid import TwinFrame


def failure_within(
    frame: TwinFrame,
    H: int = 60,
    post_reset_mask: int = 0,
) -> np.ndarray:
    """Compute binary failure-within-horizon labels from observable failure events.

    Causal semantics:
    - `label[t] = 1.0` if an observable `failure_event` occurs in `(t, t + H]`,
      `0.0` otherwise.
    - The final `H` steps `[T - H, T)` are masked as `NaN` because the full future
      window is unobserved.
    - If `post_reset_mask > 0`, steps `[t_fail, t_fail + post_reset_mask)` are
      masked as `NaN`; by default `post_reset_mask=0` because `SCMPlant` resets
      latent stress/wear cleanly at `t_fail`, starting a valid post-reset trajectory.
    """
    if H <= 0:
        raise ValueError("H must be positive")
    n_steps = frame.values.shape[0]
    labels = np.full(n_steps, np.nan, dtype=np.float64)
    if "failure_event" not in frame.columns or n_steps <= H:
        return labels

    fail_col = frame.values[:, frame.col_index("failure_event")]
    fail_bool = np.nan_to_num(fail_col, nan=0.0) > 0.5
    # Prefix sum of failure occurrences for O(T) window evaluation.
    csum = np.concatenate([[0], np.cumsum(fail_bool.astype(np.int64))])
    valid_end = n_steps - H
    future_counts = csum[1 + H : valid_end + 1 + H] - csum[1 : valid_end + 1]
    labels[:valid_end] = (future_counts > 0).astype(np.float64)

    if post_reset_mask > 0:
        fail_indices = np.flatnonzero(fail_bool)
        for fi in fail_indices:
            hi = min(n_steps, fi + post_reset_mask)
            labels[fi:hi] = np.nan
    return labels
