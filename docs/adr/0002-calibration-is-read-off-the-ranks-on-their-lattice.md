---
status: accepted
date: 2026-12-10
---

# 0002 - Calibration is read off the ranks on their lattice

Correctness scores a posterior's calibration by the rank of its ground truth among its draws.
Simultaneous bands test the ranks' whole distribution, and the coverage errors score the
intervals a paper reports.
Both read the same ranks, so a methods table reports both.

## Decisions

1. A rank is the weighted share of draws below the ground truth, a tie counted half, so the
   ranks from s draws lie on the lattice k/s.
2. The bands follow the simulation method of
   [Säilynoja, Bürkner and Vehtari (2022)](https://doi.org/10.1007/s11222-022-10090-6):
   - they are read on the inner points j/(s + 1) of the lattice, every m-th one with the
     smallest m that keeps at most 999.
   - γ is the (1 - level) quantile, over 2,000 uniform samples, of each sample's smallest
     two-sided binomial tail on the grid, drawn from the caller's generator.
   - each count of datasets gets its own simulation, in ascending order of counts.
   - `Bands` holds γ beside the grid, the ECDF and the edges.
   - weighted ranks leave the lattice, so their bands are approximate.
3. Coverage is read off the ranks: a ground truth lies inside the central interval at a level
   when its rank lies within level/2 of 1/2, and a rank on an edge counts inside.
4. The coverage errors average coverage minus level over the fixed levels 0.50, 0.51, ..., 0.99,
   once signed and once absolute.

## Considered options

| question | chosen | rejected |
|---|---|---|
| ranks | the share below, k/s | mid-ranks, (k + 1/2)/(s + 1) |
| the bands' grid | the lattice j/(s + 1) | a grid for continuous values |
| γ | simulated | bayesplot's optimization |
| coverage | read off the ranks | quantiles of the draws |
| the levels of the coverage errors | fixed, 0.50 to 0.99 | chosen by the caller |

1. **Ranks:**
   - A blind review compared both and kept k/s.
   - At s >= 1,000 the bias of k/s in the coverage errors is at most 0.00075 in size.
   - Both keep the bands exact on the lattice j/(s + 1).
2. **The bands' grid:**
   - A calibrated method puts the ground truth below all its draws in 1/(s + 1) of datasets.
   - A band for continuous values expects almost none of them at a point just above 0, so it
     flags a calibrated method.
   - On the lattice j/(s + 1), a calibrated rank falls below each point as often as a uniform
     value does.
   - bayesplot's `ppc_pit_ecdf` also keeps at most 1,000 intervals.
3. **γ:**
   - bayesplot's optimization is exact for one ECDF, but its cost grows with the count.
   - On 999 grid points, the simulation took 0.27 s at b = 1,000 and 0.80 s at b = 4,000, and
     bayesplot's optimization took 3.3 s and 11.6 s in R.
   - The simulated γ spreads over seeds, but the bands' level moves little, since it rests on the
     quantile of 2,000 simulations.
   - On 12 cases, the simulated γ lay between 0.203 below and 0.208 above bayesplot's exact γ,
     relative to it.
   - Over 400 seeds, calibrated ranks left the bands in 0.045 of seeds at level 0.95, both at
     b = 50 with s = 99 and at b = 1,000 with s = 19.
   - `Bands` holds γ so that a test compares it with bayesplot's.
4. **Coverage:**
   - It equals the share of ground truths inside the draws' central intervals by inverted-CDF
     quantiles, when the intervals' ends fall between draws.
   - The ranks k/s land on the edges of some levels, where floating-point roundoff would decide
     them: at s = 1,000 the signed error reads +0.00025 with the edges inside and -0.00006 by
     roundoff.
5. **The levels of the coverage errors:**
   - They span the intervals practitioners report.
   - Fixed levels make the errors compare across the papers that use BayesVet.
   - The absolute error's floor grows as b shrinks, so methods compare at equal b.

## Amendment 2027-01-01: the probabilistic calibration error

- **Decision:**
  - `correctness.probabilistic_calibration_error` (PCE) takes the ranks and returns the area between
    their ECDF and the diagonal for each parameter. It shares the code for this area with
    `agreement.pit_distance`.
  - `plotting.posterior_pit` shows it in a score box, averaged over the present parameters.
    `show_scores=False` leaves out the box.
- **Why:**
  - The bands test whether the ranks are uniform, but they don't say how far off the ranks are.
  - The coverage errors ignore on which side of the posterior the ground truth falls. A posterior
    shifted by half an SD has a coverage error of -0.049, but a PCE of 0.138.
  - It doesn't replace the coverage errors, as it has no sign and reacts less to a wrong width. A
    posterior that is 0.7 times as wide as it should be has a coverage error of -0.152, but a PCE
    of 0.056.
  - [Dheur & Ben Taieb (2023)](https://arxiv.org/abs/2306.02738) use the name PCE for this area,
    there for the PITs of outcomes. They average the gap over a grid of levels, but we calculate
    the exact area.
  - The PIT distance of agreement is the same area for other PITs, i.e. those of a candidate's draws
    in the reference posterior of one dataset. The PCE uses the PITs of the ground truths across
    datasets. Each keeps a name of its own, so that a table can report both.
  - We calculate the area on [0, 1] and not on the lattice of the bands, so that it needs only the
    ranks. This adds at most 1/(3s) to the score of a calibrated method with s draws: its ranks
    take each value k/s equally often, and the area between their distribution function and the
    diagonal is (2s + 1)/(6s(s + 1)).
  - Even a calibrated method scores about 0.31/√b on b datasets. The constant is √(2π)/8, the
    expected area under the absolute Brownian bridge
    ([Shepp, 1982](https://doi.org/10.1214/aop/1176993926)). Thus, methods compare at equal b
    and s.
