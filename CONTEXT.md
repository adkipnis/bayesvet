# BayesVet

BayesVet scores the draws of a Bayesian method against a reference posterior, the ground truth or observed outcomes.

## Language

**Draws**:
A method's samples from a posterior or a posterior predictive distribution. The samples of a prior are its prior draws.

**Reference**:
The unweighted draws of a trusted sampler on the same model and data, which a method's draws are scored against.
_Avoid_: gold standard

**Candidate**:
The method whose draws are scored against a reference.
_Avoid_: model

**Ground Truth**:
The parameter values a simulated dataset was drawn from.
_Avoid_: truth

**Contraction**:
How much narrower a posterior is than its prior, as the share of the prior variance that the data removed. It needs no ground truth. Thus, it also summarizes the posterior of a real dataset.
_Avoid_: shrinkage

**Panel**:
A collection of metrics for scoring draws, named by what they are scored against: agreement (against a reference), correctness (against ground truth) or prediction (against observed outcomes).
_Avoid_: track

**Agreement**:
How closely a method's draws match a reference.

**Correctness**:
How well posteriors recover the ground truth over many simulated datasets, by their calibration and their recovery.
_Avoid_: calibration (for the whole panel), recovery (for the whole panel)

**Calibration**:
Whether a posterior's uncertainty can be trusted, so that the ground truth falls inside its intervals as often as their levels say.

**Recovery**:
How far a posterior's point estimate lies from the ground truth.

**Bias**:
The signed distance of a posterior mean from what it is scored against. Recovery measures it from the ground truth, averaged over the datasets in the parameter's units, and agreement from the reference's mean, per dataset in reference SDs.
_Avoid_: mean difference

**Absent parameter**:
A parameter some datasets do not hold (e.g. a random effect of a model with fewer groups), marked by a NaN ground truth or by a reference that is NaN in every draw, and left out of every statistic across datasets.
_Avoid_: missing parameter, masked parameter

**Prediction**:
How well predictive draws or a pointwise log-likelihood match observed outcomes.

**Outcome**:
An observed value of a dataset's response, which predictive draws or a pointwise log-likelihood are scored against.
_Avoid_: target, label

**Replication**:
A draw of a dataset's outcomes from the posterior predictive (one per posterior draw) or from the prior predictive (one per prior draw).

**Absent outcome**:
An outcome some datasets do not hold (e.g. a padded row of a smaller dataset), marked by a NaN outcome or a log-likelihood that is NaN in every draw, and left out of every score.
_Avoid_: missing outcome, masked outcome

**Null**:
A score's floor: the score a metric takes when both samples come from one distribution, below which a difference is noise.

**Chain-split null**:
The score of two of a reference's four chains against the other two, averaged over the three splits.

**Random-split null**:
The score of a random half of a reference's independent draws against the other half, averaged over three splits.

**Permutation null**:
The scores of a metric on shuffled sample labels.
