"""tails.py measures how long the upper tails of the scale parameters are in the reference posteriors
of MixedBench's suite 1.1.

In the simulations of experiments/pit-distance, the PIT distance (based on the probability integral
transform) detects a shift more often than the Wasserstein-1 distance (W1) if a marginal has a long
upper tail. The tails measured here show whether the posteriors of the forms experiment reach that
range.

Run from the repo root (`--workers` changes the time, but not the numbers):

    uv run --group experiments python experiments/forms/tails.py --workers 8 \\
        --problems <mixedbench>/suite/1.1/problems.csv --references <mixedbench>/references/1.1
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from forms import classify_parameter, read_chains

TAILS = Path(__file__).parent / 'tails.csv'


def read_tails(problems: Path, references: Path, workers: int) -> pd.DataFrame:
    """Reads the tails of every scale parameter σ of the suite, one row per parameter:
    - log_sd: the SD of log σ, which is also large for a σ that piles up near 0 without a long
      upper tail.
    - upper_log_sd: the same for the upper half alone, from the distance between the median and the
      97.5% quantile of log σ. It is twice as large for σ².
    - cv_log_sd, cv_log_sd_square: the log_sd of a lognormal with the coefficient of variation of σ
      or of σ². It also reads the draws beyond the 97.5% quantile, which make W1 noisy.

    All of them agree if σ is lognormal.
    """
    read = partial(_read_problem_tails, references)
    with ProcessPoolExecutor(workers) as pool:
        rows = pool.map(read, pd.read_csv(problems)['id'])
        return pd.DataFrame([row for problem_rows in rows for row in problem_rows])


def _read_problem_tails(references: Path, problem: str) -> list[dict[str, str | float]]:
    """Reads the tails of every scale parameter of one problem."""
    chains, parameters = read_chains(references, problem)  # (4, s, p)
    draws = chains.reshape(-1, len(parameters))  # (4s, p)
    rows = []
    for column, parameter in enumerate(parameters):
        if classify_parameter(parameter) != 'sd':
            continue
        scale = draws[:, column]  # (4s,)
        median, upper = np.quantile(np.log(scale), [0.5, 0.975])
        rows.append(
            {
                'problem': problem,
                'parameter': parameter,
                'log_sd': np.log(scale).std(ddof=1),
                'upper_log_sd': (upper - median) / norm.ppf(0.975),
                'cv_log_sd': _match_lognormal(scale),
                'cv_log_sd_square': _match_lognormal(scale**2),
            }
        )
    return rows


def _match_lognormal(
    draws: np.ndarray,  # (s,)
) -> float:
    """Computes the log_sd of the lognormal with the coefficient of variation of the draws."""
    variation = draws.std(ddof=1) / draws.mean()
    return float(np.sqrt(np.log1p(variation**2)))


if __name__ == '__main__':
    # fmt: off
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--problems', type=Path, required=True, help='problems.csv of the suite')
    parser.add_argument('--references', type=Path, required=True, help='directory of its reference draws')
    parser.add_argument('--workers', type=int, default=1, help='processes to read the problems with')
    # fmt: on
    arguments = parser.parse_args()
    table = read_tails(arguments.problems, arguments.references, arguments.workers)
    table.to_csv(TAILS, index=False)
    print(table.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_string())
