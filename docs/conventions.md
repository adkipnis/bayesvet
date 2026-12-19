<!-- shared conventions: generated, do not edit by hand; propose a change in an issue -->
# Conventions

The rules a change is reviewed against: the shared ones first, this repository's own under the
last heading. The [ADRs](adr) give the reasons behind the larger ones.

## Tooling

- **uv:** for all Python; `uv run` everything from the repository root, without `cd`.
- **CI:** `ruff format` (100 columns, single quotes) and `pytest`, the slow tests included.
- **argparse:** blocks wrapped in `# fmt: off` / `# fmt: on`.
- **Dependencies:** an issue before adding a heavyweight one.
- **Language bar:** `.gitattributes` sets `*.ipynb linguist-detectable=false` where notebooks
  exist, since their outputs outweigh the code in GitHub's language bar.

## Design

After Ousterhout, *A Philosophy of Software Design*.

- **Deep modules:** a small interface over much functionality; an interface as complex as its
  implementation folds into its caller or callee.
- **Information hiding:** each module owns one design decision (a file format, a tensor layout,
  a prior's parameterization) no other module depends on. Split code by what it knows, not by
  when it runs.
- **One home per fact:** in code and docs, linked from everywhere else. A rule written twice (a
  truncation, an order, a loop's initial state) becomes one function, one named value or a call
  to the module that owns it.
- **Shared helpers:** a helper two modules need lives in `utils`.
- **No pass-throughs:** call the target directly, not through a method that forwards its
  arguments unchanged.
- **Pull complexity down:** the module absorbs the awkward case so callers stay simple; a fixed
  sensible behavior beats a new config parameter.
- **Define errors out of existence:** shape the interface so the invalid case cannot arise
  (accept the empty set, validate once at construction). The rest fails loudly: no fallbacks,
  defensive `try`/`except` or speculative generality.
- **Observed cases only:** branch only for a case seen on real inputs; add the next when use
  hits it.
- **Design it twice:** for a non-trivial interface, name two designs and why one wins before
  coding.
- **Obvious over clever:** the simplest form a reader guesses right on first read. If 200 lines
  could be 50, rewrite them.

## Changing code

- **Smallest change:** solves the problem and meets the design bar, no unrequested extras;
  adjacent code, comments and formatting stay untouched.
- **Scripts:** a `.py` or `.sh` script for a task that repeats or is error-prone by hand.
- **Borrowed code:** cites its source in the docstring; copied verbatim or imported and wrapped.
  A simplified rewrite gets a test that it matches the original up to numeric noise.

## Commits and issues

- **Pull requests:** the only way to `main`, squash-merged into one commit that names the change
  and closes its issue. The branch keeps the steps: failing test, code, fixes.
- **Issues:** every change to behavior or an interface starts as one. An issue holds only what a
  contributor needs, in a few lines: the problem, the decision, the check that closes it, the
  blocking issues.
- **Planning:** who works an issue, with which tool, model or budget, stays out of the tracker.
- **Closing a spec:** a spec of several tickets ends with two more: an automated simplification
  and code-review pass over the branch (the debloat), then a guided manual review, one file per
  session, with small refactors. Only then is the branch merged.
- **Deferred review:** a spec whose seams stay provisional until a later spec runs end to end
  merges after its last ticket, and the later spec's debloat and review cover both.
- **Releases:** a `vX.Y.Z` tag on `main` with release notes.

## Names

- **Spelling:** American (`standardized`, `behavior`, `catalog`) in names and prose; a released
  name spelled otherwise is renamed in the next release. Only a name an outside standard fixes
  (R's, a library's) keeps its spelling.
- **Project names:** lowercase in package, repository, paths and code (`metabeta`); capitalized
  in all prose (MetaBeta). A release keeps the package name (metabeta 0.6.0); a quote keeps its
  source's spelling.
- **Modules:** one lowercase word.
- **Case:** as in PEP 8, `PascalCase` for classes and `Literal` aliases, `snake_case` for
  functions, methods, variables, fields and `Literal` values (`'grouping_factor'`),
  `UPPER_SNAKE_CASE` for constants. A released name in camelCase is renamed in the next release.
- **Functions:** named for what they do, verb and object (`_resolve_column`), not what they
  return (`_column`). A test helper, read inside an assert, may name what it returns
  (`_density`).
- **Scopes:** one thing keeps one name at every scope: its methods share a verb and each names
  its scope (`resolve_dataset` for every field drawn once per dataset, `resolve_field` for one); a
  counted quantity keeps its noun.
- **Counts:** a config field that counts is a plural noun (`rows`, `latent_nodes`), no `n_`
  prefix.
- **Directories:** `dir`, not `folder`.
- **DataFrames:** `table` and `tables`, never `df` or `frame`.
- **Rows:** a row is one observation of a dataset, never one dataset of a batch.
- **Leading underscore:** a pipeline step, or anything no other module imports.

## Code

### Imports and types

- **Absolute imports:** `from <package>.<module> import name`, never relative.
- **Library names:** imported directly when unmistakable (`BaseModel`), renamed when they shadow
  the standard library (`dataclass as pydantic_dataclass`); a module aliased only by its
  community's convention (`np`, `pd`).
- **Whole modules:** a module that names nothing by its caller (`likelihood.draw`) is imported
  whole, `from <package> import <module>`, so each call says whose it is.
- **Packages:** `__init__.py` holds no code and at most a one-line docstring: it imports the
  public names from their modules and lists them in `__all__`.
- **Modern typing:** `X | Y`, built-in generics, `from __future__ import annotations`.
- **Fixed options:** `Literal[...]`, a type alias once it repeats.
- **Config models:** Pydantic, rejecting unknown fields (`extra='forbid'`).
  A check a type can state is a constraint (`PositiveFloat`, `Field(ge=3)`);
  `__post_init__` or a model validator holds only the checks across fields.

### Control flow

- **Statements:** one per line; f-strings.
- **Readable over compact:** unless runtime efficiency pays, one operation per line, each long
  expression or meaningful intermediate named on the line before, a loop where a comprehension
  would nest.
- **Method order:** steps in the order you would describe them; a step with its own `if` ladder
  or loop becomes a method.
- **Searches:** a plain loop with an explicit check after it, not `for`/`else`, `while True` or
  `next()` on a generator.
- **One loop:** fills its result as it goes; a second loop that only repackages the first one's
  output folds into it.
- **Growing lists:** several items join a list in one `+=` of a list literal, not an `append`
  each.
- **Conditional expressions:** `a if c else b` only on a short line.
- **Lookup tables:** literal dicts or `if` chains, not built by comprehension, `dict.fromkeys`
  or `|`.
- **Dispatch:** cases that read different arguments are a `match` over their `Literal`, not a
  dict of wrappers with one signature.
- **Conditions:** tested once: one `if`/`else` sets every value it decides, not a conditional
  expression per value or a second `if` on the same test. A flag naming the test (`bounded`) may
  be read again on the next line.

### Classes

- **Concepts:** one class per concept a reader should hold apart (a format family, a
  distribution).
- **Methods:** take `self` if they call another method of the class or read instance state,
  unless they run before an instance exists (a validator); otherwise class or static, as use
  needs.
- **Helpers:** a helper or constant used by one class lives on it; module functions are for what
  spans classes.
- **Pipelines:** a class if it holds state (a cache, a run directory), else module functions.
- **Data classes:** hold their fields and the checks across them; their builder is a module
  function beside them, unless it is an alternate constructor from an outside format
  (`from_pandas`), which is a classmethod.
- **Base classes:** hold a skeleton their subclasses inherit: fields, methods or checks. Classes
  grouped only by an `isinstance` check are a union alias, not an empty base.

### Arrays and tensors

- **Shapes:** commented inline on the line that returns them (`# (b, n, d)` for b datasets of n
  rows and d columns), never in a docstring, and left out where the line spells them out
  (`np.full((b, n), np.nan)`).
- **Reshaping:** `einops` where the package depends on it; never mutate a reused array in place.
- **Vectorization:** broadcasting and advanced indexing, not loops; batch over datasets.
- **Shape letters:** one lowercase letter per counted quantity, in shape comments and count
  variables: `b` datasets (the batch), `n` rows, `m` groups, `s` draws, `d` columns or fixed
  effects, `q` random effects, `p` model parameters, `k` a categorical column's levels. No
  letter counts two quantities; a repository lists its own letters in its part. A name a file
  format or outside convention fixes (Stan's `N` and `J`, a file's `K` column) keeps its
  spelling.
- **Randomness:** every draw takes an explicit generator or key; nothing reads global random
  state.
- **Scalars:** a scalar a config holds or an array computation reads is a Python `int` or
  `float` with `math` arithmetic, since a numpy float64 scalar promotes a float32 array to
  float64.

## File layout

```python
"""prior.py defines the prior over a GLMM's parameters and how it is sampled.

contents:
---------
Hyperparameters   the prior's scales per family
Prior             draws fixed effects and variance components
"""

# =====================================================================================
# default hyperparameters
# =====================================================================================
# the scales every prior falls back to when the specification names none.
```

- **Module docstring:** one sentence on what the module defines, optionally a short paragraph on
  how, then a table of contents in file order, one line per public class or function with its role,
  none for a module with only one. A module whose steps run in sequence lists them instead as a
  pipeline in run order, one `-> result` line per step with its function on the right. A module
  whose why is not obvious replaces the paragraph with a short pyramid for a newcomer to the
  repository: what it offers and why, then how. Who imports it is the [map](#modules)'s.
- **Banners:** `# ====` for globals, classes and main, `# ----` for subsections, named in plain
  words, plus one comment line on why the section exists if neither the name nor a class
  docstring below says it.
- **Order:** the constants, aliases and data classes several steps use come first, each after any
  function it is built from, but a data class that one function returns sits just before it.
  Then the classes and public functions bottom up, each after the ones it uses, and each followed
  by the steps it calls in run order, under a `# ----` banner naming the pipeline or its stage
  (`url -> archive -> tree`). A step two public functions call follows its first caller, or, in a
  module without a pipeline, joins the other shared steps under their own banner after the public
  functions.
- **Scripts:** `__main__` reads as the run's table of contents; for a pipeline class it creates
  the class and calls its steps (`puller = Puller(); puller.get_survset(); ...; puller.flush()`).

## Comments and docstrings

- **Sentences:** short and plain, one idea each, with a subject and a verb. Comments start in
  lower case; docstrings are capitalized.
- **Line breaks:** a sentence that continues the previous one runs on in its line, and a new idea
  starts a new line. A line breaks between phrases, within the column limit.
- **Docstrings:** only where behavior or design is not obvious: one or two plain sentences that
  start with what the function does or returns and leave out what the code shows, never a chain
  of `;` clauses. Detail goes into inline comments that say why.
- **Sources:** cited in a comment: a paper link, or the authors, year and equation number for a
  formula in APA style (`(Salimans & Kingma, 2016)`, `(Durkan et al., 2019, eq. 4)`); a link
  for code or a method it follows.
- **Config docstrings:** a config or data class's docstring introduces the concepts its fields
  name, a short bullet each. A field's detail goes into a short trailing comment, required where
  its name does not say what it is.
- **Checks:** a block of checks opens with one plain sentence on what it checks, unless its error
  messages say it at a glance.
- **No history:** comments explain the code, not its history: the case behind a rule goes to the
  test that pins it, a definition to `CONTEXT.md`, how it was decided to an ADR. Code states its
  rules without citing an ADR.
- **Embedded scripts** (an R snippet): a one-sentence comment above, one statement per line.

## Tests

- **Test first:** the failing test, then the minimal code.
- **Property tests:** `hypothesis`.
- **Layout:** mirrors the source: one `test_<module>.py` per module, each test named as a
  sentence (`test_<what_holds>`), fixtures in a `fixtures/` beside them.
- **Purpose:** a sentence or two on why each test exists, unless obvious.
- **Body:** bind the object under test, then call it; small named helpers, not lambdas or
  repeated comprehensions.
- **No self-checks:** assert nothing the object checks itself: no shape its data class
  validates, no control that rebuilds what the call just built.
- **Tables:** cases of one check are one parametrized table, each case's reason in its id.
- **Cross-checks:** names listed in two modules (a `Literal`, a catalog, a table's columns) are
  checked against each other by a test, never at import.
- **Slow tests:** a test of a second or more is marked `slow`, which a plain `pytest` deselects
  (`addopts = "-m 'not slow'"`) and CI runs with `-m slow`. A test that needs the cluster's data
  or compute is marked `cluster` instead, deselected alike, and runs there.
- **Coverage:** no gate.

## Docs

Markdown meets the same bar as code: simple, read top to bottom.

- **Bullets:** short, essentials first, detail in an appendix or a linked file.
- **Living rules:** next to the method they govern.
- **Counts:** in generated files (a `SUMMARY.md`), never in prose.
- **README:** for users, one screen. Its links are absolute to `main`, so they render off GitHub
  too (on PyPI).
- **ADRs:** readable, without bloat. Edited in place until a release carries them, then changed
  only by a dated amendment.

## Data

- **Raw data:** never overwritten.
- **Witnesses:** a default, an edge or a share is read off the data collections and surveys at
  hand (a registry, a practice survey) before it is guessed, and cites its witness. Where none
  exists and one pays off, gather the data first.
- **Large data:** streamed or lazily loaded if it would not fit in memory.
- **Figures:** PDF, never PNG or JPG. Existing vector files convert to SVG; a PDF is never
  rasterized.

## Lab notes and experiments

- **Lab notes:** `lab/YYYY-MM-DD-slug/`, one small design choice: its notebook with outputs and
  any PDFs, indexed in `lab/README.md` with the decision. Private: `lab/` is in `.gitignore` and
  nothing imports from it.
- **Experiments:** `experiments/`, rerunnable scripted studies, tracked and public, rerun with
  flags, never one-off. A lab note moves here once something public rests on it: a released
  behavior, an ADR's reason or a paper's number.
- **Setup first:** the evaluation setup (data, splits, metric, seeds, planned runs) is listed with
  each choice's source (a paper, a default, the issue's decision) and fixed before the first
  result.
- **Setup lock:** the code records the setup at the first run and refuses a run that differs, so
  a changed setup starts a new study.
- **Baseline:** the first run is the plain method or the published configuration, and every
  result is reported against it.
- **Comparability key:** each record carries a hash of the data content, splits and metric, and
  results are ranked against each other only under one key.
- **Planned runs:** every planned run runs and is reported; none is dropped or stopped early for
  its result.
- **No snooping:** a choice read off the scored data (a feature, a threshold, a ranking against
  the target) is fit inside the training split or tried as a run of its own.
- **Records:** every run, failures included, appends one line with its config, commit and scores
  to a JSONL file; tables and leaderboards are generated from it, never edited.
- **Exact reuse:** a later study builds on a run by loading its recorded config, never by
  rebuilding it from a description.
- **Estimate labels:** a score names the data it comes from: cross-validation on the training
  data, a held-out set or fresh simulations.
- **Optimism:** a step tuned on the data it is scored on (a threshold, a calibration) is labeled
  as reading high next to its score.

## Notebooks

- **Reader:** knows the field but not the repository: no project vocabulary, every abbreviation
  spelled out at first use.
- **Scope:** only what the figures and the decision need; implementation details, fixed bugs and
  caveats that leave the result unchanged belong in the code or the issue.
- **Sentences:** short and plain, one per line, `<br>` between them in a paragraph.
- **Bullets:** a bold label and one fact; a second fact is a second bullet, never a `<br>`.
- **Summaries:** a result's verdict and its reason, without the numbers its table or figure
  shows, which the conclusion's table carries.
<!-- end of shared conventions -->

## In bayesvet

The words are [`CONTEXT.md`](../CONTEXT.md)'s.

### Modules

The modules form layers: each arrow points to a module that imports it, and no import points back.

```
utils -> agreement.joint
utils -> agreement.marginals -> nulls
utils -> correctness.calibration -> prediction.draws
utils -> correctness.recovery
utils -> prediction.likelihood
utils -> prediction.means
```

| module | owns | imported by |
|---|---|---|
| `agreement.joint` | how draws are compared with a reference as a whole: C2ST's pooled ranks, one classifier per dataset whose seed and folds' seed it draws in turn, an absent parameter's column left out, and each candidate draw counted by its weight over their mean in the fit and in each fold's AUC, equal weights counted as none | `agreement`'s `__init__` |
| `agreement.marginals` | how draws are compared with a reference one parameter at a time: the SD unit (ddof=1), an absent parameter's NaN score, whatever the candidate's draws hold, and W1 on chunks of pairs of a dataset and a parameter, as the area between the quantile functions, or under weights between the distribution functions over the pooled sorted draws, with the candidate refused by its sorted ends | `nulls`, `agreement`'s `__init__` |
| `correctness.calibration` | how posteriors are scored by the ranks of their ground truth: the ranks with a tie counted half, counted in one byte per draw on chunks of datasets, the bands on the ranks' lattice with γ from 2,000 simulations, coverage read off the ranks with an edge counted inside and NaN where no dataset holds the parameter, and the coverage errors' fixed levels | `correctness`'s `__init__`, `prediction.draws` |
| `correctness.recovery` | how posteriors are scored by their means and SDs against the ground truth: the NRMSE over the ground truth's SD (ddof=1), and the contraction over the caller's prior variance per dataset, unclipped, with the refusal of a present parameter's prior variance that is not positive and finite | `correctness`'s `__init__` |
| `prediction.likelihood` | how a pointwise log-likelihood is scored: an absent outcome as NaN in every draw, the refusal of NaN in only some draws or of +inf, the log-sum-exp after PyTorch's steps and PSIS after arviz-stats' steps on chunks of outcomes, r_eff = 1, a k̂ it cannot fit as inf, and the refusal in `loo` of fewer than 30 draws or of -inf in a draw of positive weight | `prediction`'s `__init__` |
| `prediction.draws` | how replications are scored: the empirical CRPS through arviz-stats' `loo_score`, the PIT after `loo_pit`'s steps on chunks of outcomes with ties broken by the caller's generator, coverage read off the PIT by `correctness.calibration`, and the predictive p-value as one minus the fractional rank | `prediction`'s `__init__` |
| `prediction.means` | how the predictive mean is scored: the weighted mean of the draws, a point prediction as one draw, the RMSE, R² and AUC through scikit-learn per dataset with its NaN for one class or one outcome, R² against the mean of the scored outcomes, and the refusal of a binary outcome other than 0 or 1 | `prediction`'s `__init__` |
| `nulls` | a score's floor on a batch: the three chain splits with chain 0 in the candidate half, the three random splits with the first ⌊s'/2⌋ draws of a permutation shared by every dataset in the candidate half, the splits' average, every null's fold of the mean difference by its absolute size and of the sigma ratio by its absolute logarithm, the shuffles of the pooled draws at the samples' sizes shared by every dataset, with the candidate's draws at an absent parameter set to NaN before pooling, and `Comparison` with its p-value (k + 1)/(N + 1), NaN where the statistic and the whole null are NaN together, and its refusal of any other NaN | the package's `__init__` |
| `utils` | the helpers the panels share: the draws on axis -2 and their weights on axis -1, the weights divided by their sum (a weight of 0 dropping its draw) and their refusal on fewer than 2 draws, the mean and SD in one pass over chunks of datasets, each mean over Σw (s without weights, so that a share's mean is an exact k/s) and the SD over Σw - Σw²/Σw (s - 1 without weights), Pearson's r over the datasets where neither value is NaN, an absent parameter or outcome as a NaN that scores NaN, a parameter absent where all its draws are NaN, read in full only where the first one is, each dataset's sum and mean over its present outcomes, the refusal of an infinite ground truth or outcome or of a non-finite draw of a present one, read off the draws' sum or mean, the refusal of a candidate and a reference of different datasets or parameters, and the chunks of 2^20 values that bound a score's memory | `agreement.joint`, `agreement.marginals`, `correctness`, `nulls`, `prediction.draws`, `prediction.likelihood`, `prediction.means` |

### Changing code

- **Library first:** a computation a dependency already offers (ranks, a distance) calls it, not
  a hand-written version. A version of our own replaces it only if it runs much faster or takes
  much less memory, at no more cost in the other (one chunk's fixed memory aside), with a test that
  it matches the library up to numeric noise.
- **Moved code:** code moved from one of our own repositories cites nothing, since the commit that
  moves it names the source.

### Names

- **Roles:** two arguments of one kind are named by their role (`candidate`, `reference`), not by
  their kind (`draws`).
- **Intermediates:** named for what they hold (`starts`, `heights`, `features`), not for their
  place in a formula (`upper`, `lower`).

### Arrays and tensors

- **Shape letters:** `c` counts a reference's chains and `s'` its draws, `g` the points of the bands'
  grid, `l` the levels of the intervals, `u` the levels at which W1's quantile functions step, `r`
  the simulations and `t` the statistics of a predictive check (the test quantities T(y) of
  Gelman et al., 2013), beside the shared letters.
- **Input shapes:** commented on each array parameter's line of a public function, one parameter
  per line.

### File layout

- **Modules without a pipeline:** the docstring lists the public functions in file order, each
  with a few words on what it captures.

### Comments and docstrings

- **Docstring content:** the idea in the field's words and what its extreme values mean, then its
  formula as a paragraph of its own (`R² = 1 - Σ(y_i - m_i)²/Σ(y_i - ȳ)²`).
- **Formulas:** written term by term in symbols a docstring introduces (`(b - c)|b - c|`), not
  through an extra symbol (`G(x) = x|x|`), a mean as `1/n Σ_i` and a product as `·`
  (`1/(n_1 · n_0)`), not `*`.
- **Abbreviations:** a field's abbreviation spelled out at its first use in a module.
