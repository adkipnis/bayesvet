"""The seams of prediction's plots: what each `_from_scores` variant plots on the Axes it is given,
read back from its lines and point sets.
Each plot visualizes the panel's scores of the draws through its `_from_scores` variant, weighted
or not, and an absent value as if it were left out. The predictive density has no such variant, so
its lines, bands, steps and violins are read back from the plot itself.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.colors import same_color
from scipy import stats

from bayesvet import correctness, plotting, prediction, summaries, utils
from bayesvet.plotting import look


def _build_replications() -> tuple[np.ndarray, np.ndarray]:
    """40 replications of 15 outcomes in 20 datasets, and the outcomes, drawn wider."""
    rng = np.random.default_rng(30)
    replications = rng.normal(size=(20, 40, 15))  # (b, s, n)
    outcomes = rng.normal(0.0, 1.5, size=(20, 15))  # (b, n)
    return replications, outcomes


WEIGHTS = [
    pytest.param(None, id='unweighted'),
    pytest.param(np.random.default_rng(31).exponential(size=(20, 40)), id='weighted'),
]


# =====================================================================================
# probability integral transform
# =====================================================================================


def _read_lines(ax: Axes) -> dict[str, np.ndarray]:
    """The (x, y) points of each labeled line, by its label; the diagonal has none."""
    lines = {}
    for line in ax.get_lines():
        label = line.get_label()
        if not label.startswith('_'):
            lines[label] = line.get_xydata()
    return lines


def _step(x: np.ndarray, jumps: list[float]) -> np.ndarray:
    """The ECDF of the values `jumps` at x, worked by hand: it rises by an equal share at each."""
    return np.sum(x[:, None] >= np.array(jumps), axis=1) / len(jumps)


DELTA = [
    pytest.param(True, id='the difference from the uniform'),
    pytest.param(False, id='the ECDF'),
]


@pytest.mark.parametrize('delta', DELTA)
def test_predictive_pit_from_scores_plots_the_ecdf_of_each_dataset(ax: Axes, delta: bool) -> None:
    pit = np.array([[0.25, 0.75, 0.5], [0.9, 0.1, 0.5]])  # (b, n)
    plotting.predictive_pit_from_scores(ax, pit, delta=delta)
    lines = _read_lines(ax)
    assert list(lines) == ['0', '1']
    for points, jumps in zip(lines.values(), [[0.25, 0.5, 0.75], [0.1, 0.5, 0.9]]):
        x = points[:, 0]
        shift = x if delta else 0
        np.testing.assert_allclose(points[:, 1], _step(x, jumps) - shift)


def test_predictive_pit_from_scores_leaves_out_an_absent_outcome_and_a_dataset_without_outcomes(
    ax: Axes,
) -> None:
    """A padded batch marks an absent outcome by a NaN PIT, so dataset 0 still reaches 1 over its
    two outcomes and dataset 1, which holds none, has no line.
    """
    pit = np.array([[0.25, np.nan, 0.75], [np.nan, np.nan, np.nan]])  # (b, n)
    plotting.predictive_pit_from_scores(ax, pit, delta=False)
    lines = _read_lines(ax)
    assert list(lines) == ['0']
    points = lines['0']
    np.testing.assert_allclose(points[:, 1], _step(points[:, 0], [0.25, 0.75]))


def test_predictive_pit_from_scores_plots_no_band(ax: Axes) -> None:
    """The PITs of one dataset share one posterior and are dependent, so no band can claim a
    simultaneous level for them.
    """
    plotting.predictive_pit_from_scores(ax, np.random.default_rng(0).random((2, 30)))
    assert not ax.collections


@pytest.mark.parametrize('weights', WEIGHTS)
def test_predictive_pit_plots_its_scores_through_predictive_pit_from_scores(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    weights: np.ndarray | None,
) -> None:
    replications, outcomes = _build_replications()
    plotting.predictive_pit(ax, replications, outcomes, np.random.default_rng(33), weights)
    rng = np.random.default_rng(33)
    pooled = prediction.pit(replications, outcomes, rng, weights).reshape(1, -1)  # (1, b · n)
    plotting.predictive_pit_from_scores(expected_ax, pooled, ['Pooled'])
    assert_same_plot(ax, expected_ax)


@pytest.mark.parametrize('weights', WEIGHTS)
def test_predictive_coverage_plots_its_scores_through_coverage_from_scores(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    weights: np.ndarray | None,
) -> None:
    replications, outcomes = _build_replications()
    plotting.predictive_coverage(ax, replications, outcomes, np.random.default_rng(32), weights)
    rng = np.random.default_rng(32)
    pooled = prediction.pit(replications, outcomes, rng, weights).reshape(1, -1)  # (1, b · n)
    annotations = {
        'ECE': float(prediction.coverage_error(pooled)[0]),
        'EACE': float(prediction.absolute_coverage_error(pooled)[0]),
    }
    levels = correctness.REPORTED_LEVELS  # (levels,)
    shares = prediction.coverage(pooled, levels)  # (1, levels)
    plotting.coverage_from_scores(
        expected_ax, shares.T, levels, ['Pooled'], annotations=annotations
    )
    assert_same_plot(ax, expected_ax)


# =====================================================================================
# predictive checks
# =====================================================================================


def _read_intervals(ax: Axes) -> np.ndarray:
    """The (x, lower, upper) of each interval plotted as a vertical segment."""
    (segments,) = [artist for artist in ax.collections if isinstance(artist, LineCollection)]
    return np.array([[start[0], start[1], end[1]] for start, end in segments.get_segments()])


def _read_points(ax: Axes) -> dict[str, np.ndarray]:
    """The (x, y) points of each point set, by its label."""
    sets = [artist for artist in ax.collections if isinstance(artist, PathCollection)]
    return {points.get_label(): np.asarray(points.get_offsets()) for points in sets}


def _read_observed(ax: Axes) -> np.ndarray:
    """The (x, y) points of every observed value, whether inside or outside, ordered by x."""
    points = np.concatenate(list(_read_points(ax).values()))
    return points[np.argsort(points[:, 0])]


def _build_check() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Four datasets' observed statistics and intervals. Dataset 2 falls below its interval, and
    dataset 3 lies on its upper edge.
    """
    observed = np.array([3.0, 1.0, 2.0, 5.0])  # (b,)
    lower = np.array([2.5, 0.0, 2.5, 4.0])  # (b,)
    upper = np.array([4.0, 2.0, 3.5, 5.0])  # (b,)
    return observed, lower, upper


def test_predictive_check_from_scores_plots_each_interval_and_observed_value_sorted_and_marked(
    ax: Axes,
) -> None:
    """Sorted by the observed value, the datasets come in the order 1, 2, 0, 3. A value on its
    interval's edge counts as inside, as in prediction's coverage.
    """
    plotting.predictive_check_from_scores(ax, *_build_check())
    expected = [[0, 0.0, 2.0], [1, 2.5, 3.5], [2, 2.5, 4.0], [3, 4.0, 5.0]]
    np.testing.assert_array_equal(_read_intervals(ax), expected)
    points = _read_points(ax)
    np.testing.assert_array_equal(points['Inside'], [[0, 1.0], [2, 3.0], [3, 5.0]])
    np.testing.assert_array_equal(points['Outside'], [[1, 2.0]])


def test_predictive_check_from_scores_leaves_out_a_dataset_with_a_nan(ax: Axes) -> None:
    """`predictive_p_value` gives an absent observed statistic NaN, and `measure_intervals` an
    absent one's interval, so either NaN leaves its dataset out.
    """
    observed, lower, upper = _build_check()
    observed[0] = np.nan
    upper[3] = np.nan
    plotting.predictive_check_from_scores(ax, observed, lower, upper)
    np.testing.assert_array_equal(_read_intervals(ax), [[0, 0.0, 2.0], [1, 2.5, 3.5]])
    np.testing.assert_array_equal(_read_observed(ax), [[0, 1.0], [1, 2.0]])


def test_predictive_check_from_scores_names_its_statistic_on_the_y_axis(ax: Axes) -> None:
    """One call plots one statistic, so its name labels the axis instead of a legend entry."""
    plotting.predictive_check_from_scores(ax, *_build_check(), statistic='Within-Group SD')
    assert ax.get_ylabel() == 'Within-Group SD'


@pytest.mark.parametrize('weights', WEIGHTS)
def test_predictive_check_plots_its_scores_through_predictive_check_from_scores(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    weights: np.ndarray | None,
) -> None:
    """The interval at 90%, which a plot that ignored its level would plot at 95%."""
    replications, outcomes = _build_replications()
    replicated = replications.std(axis=2, ddof=1)  # (b, s)
    observed = outcomes.std(axis=1, ddof=1)  # (b,)
    plotting.predictive_check(ax, replicated, observed, weights, statistic='Outcome SD', level=0.9)
    lower, upper = summaries.measure_intervals(replicated[..., None], 0.9, weights)  # (b, 1) each
    outside = (observed < lower[:, 0]) | (observed > upper[:, 0])  # (b,)
    p_values = prediction.predictive_p_value(replicated[..., None], observed[:, None], weights)
    annotations = {'outside': float(outside.mean()), 'p-value': float(p_values.mean())}
    plotting.predictive_check_from_scores(
        expected_ax,
        observed,
        lower[:, 0],
        upper[:, 0],
        statistic='Outcome SD',
        annotations=annotations,
    )
    assert_same_plot(ax, expected_ax)


def test_predictive_check_plots_a_dataset_without_its_statistic_as_if_it_were_left_out(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
) -> None:
    """A padded batch marks a dataset without outcomes by a NaN statistic, which the plot
    leaves out, and so do the share outside and the mean p-value.
    """
    replications, outcomes = _build_replications()
    replicated = replications.std(axis=2, ddof=1)  # (b, s)
    observed = outcomes.std(axis=1, ddof=1)  # (b,)
    padded_replicated = np.concatenate([replicated, np.full((1, 40), np.nan)])  # (b + 1, s)
    padded_observed = np.append(observed, np.nan)  # (b + 1,)
    plotting.predictive_check(ax, padded_replicated, padded_observed)
    plotting.predictive_check(expected_ax, replicated, observed)
    assert_same_plot(ax, expected_ax)


# =====================================================================================
# predictive density
# =====================================================================================


def _build_density() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One dataset's 40 replications of 30 outcomes, the outcomes, drawn wider, and 40 prior
    replications, wider still.
    """
    rng = np.random.default_rng(40)
    replications = rng.normal(size=(40, 30))  # (s, n)
    outcomes = rng.normal(0.0, 1.5, size=30)  # (n,)
    prior_replications = rng.normal(0.0, 3.0, size=(40, 30))  # (s, n)
    return replications, outcomes, prior_replications


def _build_counts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The counts of `_build_density`: 40 replications of 30 outcomes, the outcomes, drawn
    larger, and 40 prior replications, larger still.
    """
    rng = np.random.default_rng(43)
    replications = rng.poisson(3.0, size=(40, 30)).astype(float)  # (s, n)
    outcomes = rng.poisson(4.0, size=30).astype(float)  # (n,)
    prior_replications = rng.poisson(6.0, size=(40, 30)).astype(float)  # (s, n)
    return replications, outcomes, prior_replications


def _build_binary() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Whether each count of `_build_counts` exceeds 3."""
    replications, outcomes, prior_replications = _build_counts()
    return (
        (replications > 3).astype(float),
        (outcomes > 3).astype(float),
        (prior_replications > 3).astype(float),
    )


KINDS = [
    pytest.param(_build_density, id='continuous'),
    pytest.param(_build_counts, id='counts'),
    pytest.param(_build_binary, id='binary'),
]


def test_predictive_density_plots_the_outcomes_kde_in_black_over_the_replications_in_dark_green(
    ax: Axes,
) -> None:
    """The replications keep the posterior's dark green, and both lines are labeled for `legend`."""
    replications, outcomes, _ = _build_density()
    plotting.predictive_density(ax, replications, outcomes)
    lines = {line.get_label(): line for line in ax.get_lines()}
    observed = lines['Outcomes'].get_xydata()
    np.testing.assert_allclose(observed[:, 1], utils.compute_kde(outcomes, observed[:, 0]))
    assert same_color(lines['Outcomes'].get_color(), 'black')
    assert same_color(lines['Posterior predictive'].get_color(), 'darkgreen')


def test_predictive_density_plots_identical_replications_as_an_envelope_of_zero_width_at_their_kde(
    ax: Axes,
) -> None:
    """Every replication has the same KDE, so its median and both edges of its interval are it."""
    _, outcomes, _ = _build_density()
    replication = np.random.default_rng(41).normal(size=30)  # (n,)
    replications = np.tile(replication, (5, 1))  # (s, n)
    plotting.predictive_density(ax, replications, outcomes)
    median = _read_lines(ax)['Posterior predictive']
    np.testing.assert_allclose(median[:, 1], utils.compute_kde(replication, median[:, 0]))
    (band,) = ax.collections
    edges = band.get_paths()[0].vertices
    np.testing.assert_allclose(edges[:, 1], utils.compute_kde(replication, edges[:, 0]))


def test_predictive_density_plots_integer_weights_as_the_replications_repeated_that_often(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
) -> None:
    """The weights act across the replications, not within one. Their cumulative sums over 9
    never meet the median or the edges at 95%, so no tie breaks differently. A violin of
    whole-number outcomes reads its weights as a weighted KDE, whose bandwidth counts the weights,
    not the repeated replications.
    """
    replications, outcomes, _ = _build_density()
    replications = replications[:5]  # (s, n)
    counts = [1, 2, 3, 1, 2]
    plotting.predictive_density(ax, replications, outcomes, np.array(counts, dtype=float))
    plotting.predictive_density(expected_ax, np.repeat(replications, counts, axis=0), outcomes)
    assert_same_plot(ax, expected_ax)


def test_predictive_density_shades_the_interval_of_the_replications_kdes_at_its_level(
    ax: Axes, expected_ax: Axes
) -> None:
    replications, outcomes, _ = _build_density()
    plotting.predictive_density(ax, replications, outcomes, level=0.5)
    grid = _read_lines(ax)['Posterior predictive'][:, 0]  # (g,)
    densities = np.stack([utils.compute_kde(values, grid) for values in replications])  # (s, g)
    expected = expected_ax.fill_between(grid, *summaries.measure_intervals(densities, 0.5))
    (band,) = ax.collections
    np.testing.assert_allclose(band.get_paths()[0].vertices, expected.get_paths()[0].vertices)


@pytest.mark.parametrize('shift', [-10.0, 10.0])
def test_predictive_density_spans_the_outcomes_and_the_replications(ax: Axes, shift: float) -> None:
    """A poor fit puts the outcomes beside the replications, and the plot shows both in full."""
    replications, outcomes, _ = _build_density()
    outcomes = outcomes + shift
    plotting.predictive_density(ax, replications, outcomes)
    grid = _read_lines(ax)['Outcomes'][:, 0]  # (g,)
    values = np.append(outcomes, replications)
    assert (grid[0], grid[-1]) == (values.min(), values.max())


@pytest.mark.parametrize(
    ('build_replications', 'build_outcomes'),
    [
        pytest.param(_build_density, _build_counts, id='only the outcomes are whole'),
        pytest.param(_build_counts, _build_density, id='only the replications are whole'),
    ],
)
def test_predictive_density_plots_densities_unless_outcomes_and_replications_are_whole(
    ax: Axes, build_replications: Callable, build_outcomes: Callable
) -> None:
    """A continuous outcome recorded in whole units (e.g. a height in cm) has continuous
    replications, whose proportions of each whole number would all be 0.
    """
    replications, _, _ = build_replications()
    _, outcomes, _ = build_outcomes()
    plotting.predictive_density(ax, replications, outcomes)
    assert list(_read_lines(ax)) == ['Posterior predictive', 'Outcomes']


def _read_prior(ax: Axes) -> list[np.ndarray]:
    """The points of each line, band and violin in the prior's color."""
    points = []
    for line in ax.get_lines():
        if same_color(line.get_color(), look.PRIOR_COLOR):
            points += [line.get_xydata()]
    for artist in ax.collections:
        # the outcomes' lines have no face
        lines = isinstance(artist, LineCollection)
        colors = artist.get_edgecolor() if lines else artist.get_facecolor()
        if not same_color(colors[0][:3], look.PRIOR_COLOR):
            continue
        points += [path.vertices for path in artist.get_paths()]
    return points


@pytest.mark.parametrize('build', KINDS)
def test_predictive_density_leaves_the_prior_replications_unweighted(
    ax: Axes,
    expected_ax: Axes,
    build: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """The importance weights belong to the posterior's replications, also where the prior has as
    many.
    """
    replications, outcomes, prior_replications = build()
    weights = np.random.default_rng(45).exponential(size=40)  # (s,)
    plotting.predictive_density(ax, replications, outcomes, weights, prior_replications)
    plotting.predictive_density(expected_ax, replications, outcomes, None, prior_replications)
    actual = _read_prior(ax)
    expected = _read_prior(expected_ax)
    assert len(actual) == len(expected) > 0
    for points, expected_points in zip(actual, expected):
        np.testing.assert_allclose(points, expected_points)


@pytest.mark.parametrize('build', KINDS)
def test_predictive_density_leaves_out_an_absent_outcome_with_its_replications(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
    build: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """A padded dataset marks an absent outcome by a NaN, whose replications, the prior's among
    them, may hold anything.
    """
    replications, outcomes, prior_replications = build()
    padded_replications = np.column_stack([replications, np.full(40, 100.0)])  # (s, n + 1)
    padded_prior = np.column_stack([prior_replications, np.full(40, 3.0)])  # (s, n + 1)
    padded_outcomes = np.append(outcomes, np.nan)  # (n + 1,)
    plotting.predictive_density(
        ax, padded_replications, padded_outcomes, prior_replications=padded_prior
    )
    plotting.predictive_density(
        expected_ax, replications, outcomes, prior_replications=prior_replications
    )
    assert_same_plot(ax, expected_ax)


def test_predictive_density_plots_nothing_for_a_dataset_without_outcomes(ax: Axes) -> None:
    """A padded batch may hold such a dataset, whose cell stays empty."""
    plotting.predictive_density(ax, np.zeros((40, 3)), np.full(3, np.nan))
    assert not ax.get_lines()
    assert all(not len(proportions.get_paths()) for proportions in ax.collections)


def test_predictive_density_plots_the_prior_replications_in_gray_on_the_same_grid_if_given(
    ax: Axes,
    expected_ax: Axes,
) -> None:
    """A vague prior's replications reach far beyond the outcomes, so their envelope is cut to the
    grid of the outcomes and the posterior's replications instead of squeezing both.
    """
    replications, outcomes, _ = _build_density()
    prior_replications = np.random.default_rng(42).normal(0.0, 30.0, size=(40, 30))  # (s, n)
    plotting.predictive_density(ax, replications, outcomes, prior_replications=prior_replications)
    plotting.predictive_density(expected_ax, replications, outcomes)
    lines = {line.get_label(): line for line in ax.get_lines()}
    assert same_color(lines['Prior predictive'].get_color(), 'darkgray')
    grid = lines['Posterior predictive'].get_xdata()
    np.testing.assert_array_equal(lines['Prior predictive'].get_xdata(), grid)
    assert len(ax.collections) == 2
    assert 'Prior predictive' not in _read_lines(expected_ax)
    assert len(expected_ax.collections) == 1


# -------------------------------------------------------------------------------------
# counts
# -------------------------------------------------------------------------------------


def _find_regions(ax: Axes, label: str = 'Posterior predictive') -> list[PolyCollection]:
    return [region for region in ax.collections if region.get_label() == label]


def _assert_steps(
    region: PolyCollection,
    expected_ax: Axes,
    counts: np.ndarray,  # (k,)
    lower: np.ndarray,  # (k,)
    upper: np.ndarray,  # (k,)
) -> None:
    """The region is one connected step per count, from its lower to its upper proportion."""
    edges = np.column_stack([counts - 0.5, counts + 0.5]).ravel()  # (2k,)
    expected = expected_ax.fill_between(edges, np.repeat(lower, 2), np.repeat(upper, 2))
    (path,) = region.get_paths()
    np.testing.assert_allclose(path.vertices, expected.get_paths()[0].vertices)


def _find_proportions(ax: Axes, label: str = 'Outcomes') -> LineCollection:
    (lines,) = [lines for lines in ax.collections if lines.get_label() == label]
    return lines


def _read_proportions(ax: Axes, label: str = 'Outcomes') -> np.ndarray:
    """The (value, proportion) of each of the outcomes' lines."""
    segments = _find_proportions(ax, label).get_segments()
    return np.array([[segment[:, 0].mean(), segment[0, 1]] for segment in segments])


def test_predictive_density_plots_counts_as_a_rootogram(ax: Axes, expected_ax: Axes) -> None:
    """Three replications of four outcomes, whose proportions of 0, 1 and 2 are worked by hand. Both
    intervals of three equally weighted proportions span them all. That of 2 has no height, so only
    its edge shows it. The outcomes' lines of neighboring counts don't touch.
    """
    outcomes = np.array([0.0, 1.0, 1.0, 2.0])  # (n,)
    replications = np.array([[0, 0, 1, 2], [0, 1, 1, 2], [1, 1, 1, 2]], dtype=float)  # (s, n)
    plotting.predictive_density(ax, replications, outcomes)
    np.testing.assert_allclose(_read_proportions(ax), [[0, 0.25], [1, 0.5], [2, 0.25]])
    regions = _find_regions(ax)
    assert len(regions) == 2
    for region in regions:
        _assert_steps(region, expected_ax, np.arange(3), [0, 0.25, 0.25], [0.5, 0.75, 0.25])
        assert region.get_linewidths()[0] > 0
    lines = np.array(_find_proportions(ax).get_segments())  # (k, 2, 2)
    assert np.all(lines[:-1, 1, 0] < lines[1:, 0, 0])
    assert not _read_points(ax)


def test_predictive_density_drops_the_steps_to_0_between_distant_counts(
    ax: Axes, expected_ax: Axes
) -> None:
    """No outcome and no replication takes the counts from 1 to 6, so no step may bridge them, and
    none of them gets a line of the outcomes.
    """
    outcomes = np.array([0.0, 7.0])  # (n,)
    plotting.predictive_density(ax, np.tile(outcomes, (3, 1)), outcomes)
    proportions = [0.5, 0, 0, 0.5]
    _assert_steps(
        _find_regions(ax)[0], expected_ax, np.array([0, 1, 6, 7]), proportions, proportions
    )
    np.testing.assert_allclose(_read_proportions(ax), [[0, 0.5], [7, 0.5]])


def test_predictive_density_marks_the_proportions_outside_their_interval_in_red(ax: Axes) -> None:
    """The replications all hold one 0, two 1s and one 3. The outcomes match them at 0 and 1, but
    only the outcomes take 2, and only the replications take 3. A count that never occurs has a
    proportion of 0.
    """
    outcomes = np.array([0.0, 1.0, 1.0, 2.0])  # (n,)
    replications = np.tile([0.0, 1.0, 1.0, 3.0], (3, 1))  # (s, n)
    plotting.predictive_density(ax, replications, outcomes)
    np.testing.assert_allclose(_read_proportions(ax), [[0, 0.25], [1, 0.5]])
    np.testing.assert_allclose(_read_proportions(ax, 'Outside'), [[2, 0.25], [3, 0]])
    assert same_color(_find_proportions(ax, 'Outside').get_edgecolor()[0, :3], 'crimson')


def _measure_proportions(
    sample: np.ndarray,  # (s, n)
    outcomes: np.ndarray,  # (n,)
    replications: np.ndarray,  # (s, n)
) -> tuple[np.ndarray, np.ndarray]:
    """Every count from the smallest to the largest of the outcomes and the posterior's
    replications, and its proportion in each of the sample's replications.
    """
    values = np.append(outcomes, replications)
    counts = np.arange(values.min(), values.max() + 1)  # (k,)
    return counts, np.mean(sample[..., None] == counts, axis=1)  # (k,), (s, k)


@pytest.mark.parametrize('weights', [None, np.random.default_rng(46).exponential(size=40)])
def test_predictive_density_shades_the_weighted_intervals_of_each_counts_proportion(
    ax: Axes, expected_ax: Axes, weights: np.ndarray | None
) -> None:
    """The light region spans the interval at the `level`, and the dark one that at 50%."""
    replications, outcomes, _ = _build_counts()
    plotting.predictive_density(ax, replications, outcomes, weights, level=0.8)
    counts, proportions = _measure_proportions(replications, outcomes, replications)
    for region, level in zip(_find_regions(ax), [0.5, 0.8], strict=True):
        intervals = summaries.measure_intervals(proportions, level, weights)  # (k,) each
        _assert_steps(region, expected_ax, counts, *intervals)


def test_predictive_density_shades_the_counts_as_posterior_pairs_shades_its_regions(
    ax: Axes,
) -> None:
    """Both plots show 95% light and 50% dark. The dark region lies on the light one, so the
    opacity that shows is that of both.
    """
    plotting.predictive_density(ax, *_build_counts()[:2])
    dark, light = [region.get_facecolor()[0, 3] for region in _find_regions(ax)]
    assert light == pytest.approx(look.OUTER_ALPHA)
    assert 1 - (1 - light) * (1 - dark) == pytest.approx(look.INNER_ALPHA)


def test_predictive_density_plots_the_prior_of_each_count_behind_the_posterior_if_given(
    ax: Axes, expected_ax: Axes
) -> None:
    """The prior shows its interval at the `level` alone, since its 50% interval would blend with
    the posterior's regions into a third shade. It is as light as the posterior's at the `level`.
    """
    replications, outcomes, prior_replications = _build_counts()
    plotting.predictive_density(ax, replications, outcomes, prior_replications=prior_replications)
    counts, proportions = _measure_proportions(prior_replications, outcomes, replications)
    (prior,) = _find_regions(ax, 'Prior predictive')
    _assert_steps(prior, expected_ax, counts, *summaries.measure_intervals(proportions, 0.95))
    assert prior.get_facecolor()[0, 3] == pytest.approx(look.OUTER_ALPHA)
    assert ax.collections[0] is prior
    assert all(region.get_zorder() == prior.get_zorder() for region in _find_regions(ax))


def test_predictive_density_plots_the_proportions_of_counts_on_a_square_root_axis(
    ax: Axes,
) -> None:
    """Proportions of 0, 0.25 and 1 lie at equal distances on screen, so that the rare counts in the
    tail stay visible. The scale runs on below 0, where the axis has its margin.
    """
    replications, outcomes, _ = _build_counts()
    plotting.predictive_density(ax, replications, outcomes)
    proportions = np.array([-0.25, 0, 0.25, 1])
    heights = ax.transData.transform(np.column_stack([np.zeros(4), proportions]))[:, 1]
    np.testing.assert_allclose(np.diff(heights), heights[1] - heights[0])


def test_predictive_density_ticks_the_proportions_of_rare_counts(ax: Axes) -> None:
    """Ticks at a round step would leave the lower half of a square-root axis without any, which
    holds the proportions of most counts.
    """
    replications, outcomes, _ = _build_counts()
    plotting.predictive_density(ax, replications, outcomes)
    ax.set_ylim(0, 0.45)
    ax.figure.draw_without_rendering()
    np.testing.assert_allclose(_read_ticks_in_view(ax), [0, 0.01, 0.05, 0.1, 0.2, 0.4])
    labels = [label.get_text() for label in ax.get_yticklabels()]
    assert labels[:6] == ['0', '0.01', '0.05', '0.1', '0.2', '0.4']


@pytest.mark.parametrize(
    ('largest', 'kind'),
    [
        pytest.param(30, 'Proportion', id='up to 30 as a rootogram'),
        pytest.param(31, 'Density', id='above 30 as densities'),
    ],
)
def test_predictive_density_plots_large_counts_as_densities(
    ax: Axes, expected_ax: Axes, largest: int, kind: str
) -> None:
    """The intervals of many counts would run together. The outcomes alone decide, so that a method
    with a larger replication gets the same plot as the others of its column.
    """
    replications, outcomes, _ = _build_counts()
    outcomes[0] = largest
    plotting.predictive_density(ax, replications, outcomes)
    replications[0, 0] = 100.0
    plotting.predictive_density(expected_ax, replications, outcomes)
    assert ax.get_ylabel() == expected_ax.get_ylabel() == kind


def test_predictive_density_plots_whole_numbers_below_0_as_densities(ax: Axes) -> None:
    """Differences of counts aren't counts."""
    replications, outcomes, _ = _build_counts()
    plotting.predictive_density(ax, replications - 3, outcomes - 3)
    assert ax.get_ylabel() == 'Density'


@pytest.mark.parametrize(
    'outcomes',
    [
        pytest.param(np.full(20, 40.0), id='large counts'),
        pytest.param(np.full(20, -1.0), id='whole numbers below 0'),
        pytest.param(np.array([40.0]), id='a single outcome'),
    ],
)
def test_predictive_density_plots_equal_whole_outcomes_as_a_rootogram(
    ax: Axes, outcomes: np.ndarray
) -> None:
    """Equal outcomes have no spread to set the bandwidth of the densities."""
    noise = np.random.default_rng(47).integers(-3, 4, size=(40, outcomes.size))  # (s, n)
    plotting.predictive_density(ax, outcomes + noise, outcomes)
    proportions = np.concatenate(
        [_read_proportions(ax), _read_proportions(ax, 'Outside').reshape(-1, 2)]
    )  # (k, 2)
    np.testing.assert_allclose(proportions[proportions[:, 1] > 0], [[outcomes[0], 1]])


@pytest.mark.parametrize(
    'shift', [pytest.param(0, id='large counts'), pytest.param(-60, id='whole numbers below 0')]
)
def test_predictive_density_smooths_whole_numbers_with_the_bandwidth_of_the_outcomes(
    ax: Axes, shift: int
) -> None:
    """A replication of equal counts (e.g. only zeros under a vague prior) has no spread to set a
    bandwidth, and one of nearly equal counts would spike. The outcomes' bandwidth by Scott's rule
    is their SD times n^(-1/5). Here, a replication is a single kernel at 50, reflected at the ends
    of the plot (40 and 60).
    """
    outcomes = np.array([40.0, 45.0, 50.0, 55.0, 60.0]) + shift  # (n,)
    replications = np.full((3, 5), 50.0) + shift  # (s, n)
    plotting.predictive_density(ax, replications, outcomes, prior_replications=replications)
    kernel = stats.norm(50, np.std(outcomes, ddof=1) * 5 ** (-1 / 5))
    for label in ['Prior predictive', 'Posterior predictive']:
        line = _read_lines(ax)[label]
        x = line[:, 0] - shift  # (g,)
        expected = kernel.pdf(x) + kernel.pdf(80 - x) + kernel.pdf(120 - x)  # (g,)
        np.testing.assert_allclose(line[:, 1], expected)


# -------------------------------------------------------------------------------------
# binary outcomes
# -------------------------------------------------------------------------------------


def _read_violins(ax: Axes) -> dict[str, np.ndarray]:
    """The left and right edge and the lowest and highest proportion of each violin, by label."""
    violins = {}
    for body in ax.collections:
        if not isinstance(body, PolyCollection):
            continue
        corners = body.get_paths()[0].vertices
        left, lowest = corners.min(axis=0)
        right, highest = corners.max(axis=0)
        extent = [left, right, lowest, highest]
        violins[body.get_label()] = violins.get(body.get_label(), []) + [extent]
    return {label: np.array(extents) for label, extents in violins.items()}


def test_predictive_density_plots_each_proportion_over_violins_of_the_replications_proportions(
    ax: Axes,
) -> None:
    """A KDE would smooth 0/1 outcomes into a false density. The outcomes' proportions of 0 and 1
    are 0.25 and 0.75. The replications' proportions of 0 are 0.5, 0.25 and 0, and those of 1 are
    0.5, 0.75 and 1, which each violin spans.
    """
    outcomes = np.array([0.0, 1.0, 1.0, 1.0])  # (n,)
    replications = np.array([[0, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]], dtype=float)  # (s, n)
    plotting.predictive_density(ax, replications, outcomes)
    violins = _read_violins(ax)['Posterior predictive']
    np.testing.assert_allclose(violins[:, :2].mean(axis=1), [0, 1], atol=1e-12)
    np.testing.assert_allclose(violins[:, 2:], [[0, 0.5], [0.5, 1]])
    np.testing.assert_allclose(_read_proportions(ax), [[0, 0.25], [1, 0.75]])
    assert not ax.get_lines()
    assert ax.get_ylabel() == 'Proportion'


def test_predictive_density_plots_a_proportion_every_replication_holds_alike_as_a_flat_violin(
    ax: Axes,
) -> None:
    """A KDE of equal values has no spread to smooth. A value that only the outcomes take (here 0)
    has a violin at a proportion of 0.
    """
    outcomes = np.array([0.0, 1.0, 1.0, 1.0])  # (n,)
    replications = np.ones((3, 4))  # (s, n)
    plotting.predictive_density(ax, replications, outcomes)
    violins = _read_violins(ax)['Posterior predictive']
    np.testing.assert_allclose(violins[:, 2:], [[0, 0], [1, 1]])
    np.testing.assert_allclose(_read_proportions(ax), [[0, 0.25], [1, 0.75]])


def test_predictive_density_plots_outcomes_of_0_and_1_as_violins_whatever_count_is_replicated(
    ax: Axes, expected_ax: Axes
) -> None:
    """Rare counts may all be 0 or 1. The outcomes alone decide, so that a method that replicates a
    2 gets the same plot as the others of its column, with which it shares the y-axis.
    """
    replications, outcomes, _ = _build_binary()
    plotting.predictive_density(expected_ax, replications, outcomes)
    replications[0, 0] = 2.0
    plotting.predictive_density(ax, replications, outcomes)
    assert len(_read_violins(expected_ax)['Posterior predictive']) == 2
    assert len(_read_violins(ax)['Posterior predictive']) == 3
    assert ax.get_yscale() == expected_ax.get_yscale() == 'linear'


@pytest.mark.parametrize('weights', [None, np.array([3.0, 1.0, 1.0, 2.0, 1.0, 2.0])])
def test_predictive_density_shapes_each_violin_by_the_weighted_kde_of_its_proportions(
    ax: Axes, weights: np.ndarray | None
) -> None:
    """An importance-weighted predictive is plotted as it scores, so a violin's half-width at each
    proportion follows the weighted KDE of the replications' proportions of its value.
    """
    outcomes = np.array([0.0, 1.0, 1.0, 1.0])  # (n,)
    replications = np.array(
        [[0, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 1], [0, 1, 1, 1], [1, 1, 1, 1]],
        dtype=float,
    )  # (s, n)
    plotting.predictive_density(ax, replications, outcomes, weights)
    (body, _) = [body for body in ax.collections if isinstance(body, PolyCollection)]
    corners = body.get_paths()[0].vertices
    right = corners[corners[:, 0] > 0]
    right = right[np.argsort(right[:, 1])]
    proportions = np.mean(replications == 0, axis=1)  # (s,)
    densities = utils.compute_kde(proportions, right[:, 1], weights)  # (g,)
    np.testing.assert_allclose(right[:, 0] / right[:, 0].max(), densities / densities.max())


def test_predictive_density_shapes_each_violin_without_the_replications_of_weight_0(
    ax: Axes,
    expected_ax: Axes,
    assert_same_plot: Callable[[Axes, Axes], None],
) -> None:
    """Importance weights can underflow to 0. If the other replications share one value alike, they
    leave the KDE no spread to smooth, although the replication of weight 0 differs from them.
    """
    outcomes = np.array([0.0, 1.0, 1.0, 1.0])  # (n,)
    replications = np.array([[0, 1, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1]], dtype=float)  # (s, n)
    weights = np.array([1.0, 2.0, 0.0])  # (s,)
    plotting.predictive_density(ax, replications, outcomes, weights)
    plotting.predictive_density(expected_ax, replications[:2], outcomes, weights[:2])
    assert_same_plot(ax, expected_ax)


def test_predictive_density_plots_the_outcomes_proportions_as_heavy_as_its_densities(
    ax: Axes,
) -> None:
    """A figure shows both forms side by side (e.g. an outcome and whether it is positive)."""
    replications, outcomes, _ = _build_binary()
    plotting.predictive_density(ax, replications, outcomes)
    widths = _find_proportions(ax).get_linewidths()
    assert {float(width) for width in widths} == {look.LINE['linewidth']}


@pytest.mark.parametrize(
    ('low', 'high'),
    [
        pytest.param(0.0, 1.0, id='both binary values, which a wide cell would also tick at 0.5'),
        pytest.param(0.0, 0.0, id='zeros alone, so that only one whole number is in view'),
        pytest.param(2.0, 3.0, id='two counts, which the rootogram would also tick at 2.5'),
    ],
)
def test_predictive_density_ticks_whole_number_outcomes_at_whole_numbers(
    ax: Axes, low: float, high: float
) -> None:
    """No outcome takes a value between them."""
    outcomes = np.array([low, high, high, high])  # (n,)
    replications = np.where([[0, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]], high, low)  # (s, n)
    plotting.predictive_density(ax, replications, outcomes)
    ticks = ax.get_xticks()
    np.testing.assert_array_equal(ticks, np.round(ticks))


def _read_ticks_in_view(ax: Axes) -> np.ndarray:
    ax.figure.draw_without_rendering()
    low, high = ax.get_ylim()
    ticks = ax.get_yticks()
    return ticks[(ticks >= low) & (ticks <= high)]


def test_predictive_density_ticks_proportions_from_0_to_1_every_0_2(ax: Axes) -> None:
    """The two values of 0/1 outcomes lie far apart, so a y-axis that forms squares with the x-axis
    would only tick at 0, 0.5 and 1.
    """
    outcomes = np.array([0.0, 1.0, 1.0, 1.0])  # (n,)
    replications = np.array([[0, 0, 0, 0], [0, 1, 1, 1], [1, 1, 1, 1]], dtype=float)  # (s, n)
    plotting.predictive_density(ax, replications, outcomes)
    np.testing.assert_allclose(_read_ticks_in_view(ax), np.arange(6) / 5, atol=1e-12)


def test_predictive_density_plots_the_prior_proportions_in_gray_beside_the_posteriors_if_given(
    ax: Axes,
    expected_ax: Axes,
) -> None:
    """At one value, the two violins would hide each other, so they sit apart on either side of
    it, and the outcomes' line crosses both. The prior's are read at the values of the outcomes
    and the posterior's replications.
    """
    replications, outcomes, prior_replications = _build_binary()
    plotting.predictive_density(ax, replications, outcomes, prior_replications=prior_replications)
    plotting.predictive_density(expected_ax, replications, outcomes)
    violins = _read_violins(ax)
    expected = _read_violins(expected_ax)
    assert list(expected) == ['Posterior predictive']
    values = expected['Posterior predictive'][:, :2].mean(axis=1)  # (k,)
    posterior = violins['Posterior predictive']
    prior = violins['Prior predictive']
    np.testing.assert_allclose(posterior[:, 2:], expected['Posterior predictive'][:, 2:])
    assert np.all(posterior[:, 1] < prior[:, 0])
    np.testing.assert_allclose(posterior[:, 0] + prior[:, 1], 2 * values, atol=1e-12)
    lines = np.array(_find_proportions(ax).get_segments())  # (k, 2, 2)
    assert np.all(lines[:, 0, 0] < posterior[:, 0])
    assert np.all(lines[:, 1, 0] > prior[:, 1])
    bodies = [body for body in ax.collections if body.get_label() == 'Prior predictive']
    assert all(same_color(body.get_facecolor()[0][:3], 'darkgray') for body in bodies)


def _spoil(array: np.ndarray, value: float) -> np.ndarray:
    """A copy of the array with its first value, one of the first outcome, replaced."""
    spoiled = array.copy()
    spoiled.flat[0] = value
    return spoiled


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        pytest.param('outcomes', np.inf, id='an infinite outcome'),
        pytest.param('replications', np.nan, id='a NaN replication of a present outcome'),
        pytest.param('prior_replications', np.inf, id='an infinite prior replication'),
    ],
)
def test_predictive_density_refuses_an_outcome_or_replication_that_is_not_finite(
    ax: Axes, field: str, value: float
) -> None:
    """The scores refuse these inputs, which the KDE would otherwise refuse in scipy's words."""
    inputs = dict(zip(['replications', 'outcomes', 'prior_replications'], _build_density()))
    inputs[field] = _spoil(inputs[field], value)
    with pytest.raises(ValueError, match='infinite|not finite'):
        plotting.predictive_density(ax, **inputs)


@pytest.mark.parametrize('build', KINDS)
def test_predictive_density_refuses_weights_that_rest_on_one_replication(
    ax: Axes, build: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray]]
) -> None:
    """A violin without the replications of weight 0 would show such weights as a flat line."""
    replications, outcomes, _ = build()
    weights = np.zeros(40)  # (s,)
    weights[0] = 1.0
    with pytest.raises(ValueError, match='fewer than 2 draws'):
        plotting.predictive_density(ax, replications, outcomes, weights)
