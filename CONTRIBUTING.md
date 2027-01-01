# Contributing to BayesVet

Thank you for your interest. BayesVet is early stage and help is welcome.

## Ways to help

- **A bug in a metric or a null:** an issue with the smallest arrays that show it, or a pull
  request with a failing test and the fix.
- **A metric your study needs:** an issue naming the metric, what it scores the draws against and
  the paper that defines it.

For anything bigger than a small fix, open an issue before writing code, so we can agree on
the approach first.

## Set up

You need [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/adkipnis/bayesvet
cd bayesvet
uv sync
uv run pytest
```

## Find your way

```
src/bayesvet/   the package; each module's docstring says what it defines and how
tests/          mirrors src/, fixtures beside the tests
docs/adr/       the design decisions and why they were taken
docs/           the conventions
```

[`GLOSSARY.md`](GLOSSARY.md) defines the words (draws, reference, ground truth, panel, null).

## Pull requests

- Branch off `main`, one change per pull request, linked to its issue.
- Add a test with each change.
- Run `uv run ruff format .` and `uv run pytest`. CI runs both.
- Please follow the style [conventions](docs/conventions.md).
- No AI slop allowed. If you use AI to assist you in coding (which you are welcome to), always
  make sure that you have read, reviewed, and understood your code.

Three rules keep the scores trustworthy:

- **Stable numbers:** from 0.1.0 on, the numbers a released function returns change only in a minor
  release (0.1 to 0.2), after an issue, since benchmarks freeze their nulls on them.
- **Written from scratch:** sbi, BayesFlow and metabeta's `evaluation` are read for ideas and never
  copied, and a function they inspired says so in a comment.
- **Arrays in, numbers out, and plots of them:** `src/` knows no model, likelihood, prior or pass
  mark. Plotting functions come in two variants: The standard variant (e.g. `posterior_coverage`) takes the draws, computes the scores and calls its `_from_scores` variant. The latter does all the visualization work and can be used on its own to avoid computing the same scores multiple times.

## License

By contributing, you agree that your changes are released under [Apache-2.0](LICENSE).
