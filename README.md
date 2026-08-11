# Learning the Susceptible-Infected-Removed Model

Recovering the governing differential equations of the SIR epidemic model from purely
stochastic simulation data, without telling the method what the equations look like.

The pipeline is: Gillespie stochastic simulation → neural surrogate → autodiff derivatives
→ sparse regression (SINDy) → symbolic equations.

---

## Abstract

Epidemic models like the Susceptible-Infected-Removed (SIR) system are the foundation of
public-health forecasting, but in practice, disease spread is a stochastic process. This
project asks a fundamental question: can the deterministic governing equations of the SIR
model be *learned* from purely stochastic observations, without any prior knowledge of the
equations themselves?

The answer is yes. A Gillespie stochastic simulator generates synthetic epidemic
trajectories, three neural network surrogate architectures learn the mean population
dynamics, automatic differentiation extracts continuous time-derivatives from those
surrogates, and Sparse Identification of Nonlinear Dynamics (SINDy) recovers explicit
symbolic equations. Running this pipeline across 500 parameter configurations and five
ensemble sizes (N = 20–200) produced 195 candidate equations, all of which integrated
successfully under four out-of-distribution stress tests. A counter-intuitive *smoothness
trap* was identified: heavier ensemble averaging harms equation quality because it removes
the stochastic variance that acts as a natural regularizer against surrogate overfitting.

---

## Technical Details

### The SIR Model and the Discovery Challenge

The SIR model partitions a population of size $N$ into three compartments:

$$\dot{S} = -\frac{\beta}{N} S I$$

$$\dot{I} = \frac{\beta}{N} S I - \gamma I$$

$$\dot{R} = \gamma I$$

where $\beta$ is the transmission rate and $\gamma$ is the recovery rate. With $N = 1000$
fixed, the target coefficients become $\beta/N = 0.001$ and $\gamma = 1.0$.

In practice, individual infection and recovery events are discrete and random. Simulating
this directly via the **Gillespie algorithm** produces stochastic trajectories that fluctuate
around the deterministic solution. Recovering the three equations above from such noisy data,
without being told the functional form in advance, is a nontrivial inverse problem.

The solution strategy used here is a three-stage pipeline:

1. **Surrogate modeling:** A neural network is trained to predict ensemble-averaged
   $S(t)$, $I(t)$, $R(t)$ given parameters $(\beta, \gamma, t)$.
2. **Derivative extraction:** The surrogate's automatic differentiation graph provides exact
   time-derivatives $\dot{S}$, $\dot{I}$, $\dot{R}$ at any point in state-space, bypassing
   noisy finite differences.
3. **Sparse regression:** SINDy fits a sparse linear combination of candidate library terms
   to those derivatives, yielding symbolic equations.

### Architecture and Experiment Design

#### Data Generation

A custom Gillespie simulator generates 500 independent $(\beta, \gamma)$ scenarios with
$\beta \in [0.5, 1.0]$, $\gamma \in [0.1, 0.3]$, $N = 1000$, initial infected $I_0 = 5$, and
$T_{\max} = 50$. Each scenario is repeated $N_e$ times and the trajectories are
ensemble-averaged onto a fixed 100-point grid. Five datasets were produced at
$N_e \in \{20, 50, 100, 150, 200\}$, yielding 50,000 rows each.

Scenarios are split into train/validation/test sets (375/75/50) with stratification by
$R_0 = \beta/\gamma$ to ensure balanced epidemic dynamics across all splits.

#### Three Neural Network Architectures

| Architecture | Input | Params | Key Design Principle |
|---|---|---|---|
| SharedMLP | $(t, \beta, \gamma)$ | 50,435 | Shared trunk enforces coupled compartment dynamics |
| SeparateNNs | $(t, \beta, \gamma)$ | 150,531 | Three independent branches, one per compartment |
| ScenarioNet | $t$ only | 149,763 | 500 separate networks; $\beta, \gamma$ excluded from input |

All architectures use 4 hidden layers with SiLU activations, Adam optimizer with
$\eta = 5 \times 10^{-4}$, and ReduceLROnPlateau scheduling (patience = 40). Training
proceeds in two phases: Phase 1 with a held-out test set for MAE evaluation; Phase 2 on the
full 500 scenarios for derivative extraction.

#### Phase 1 MAE Results on the Test Set

Both global architectures were evaluated on 50 held-out scenarios. Errors are in population
counts out of 1000.

| $N_e$ | Architecture | MAE$_S$ | MAE$_I$ | MAE$_R$ |
|---|---|---|---|---|
| 20 | SharedMLP | 7.56 | 4.08 | 6.99 |
| 20 | SeparateNNs | 7.88 | 4.08 | 7.02 |
| 50 | SharedMLP | 7.64 | 3.65 | 7.30 |
| 50 | SeparateNNs | 7.66 | 3.02 | 7.01 |
| 100 | SharedMLP | 4.71 | 1.94 | 4.30 |
| 100 | SeparateNNs | 4.73 | 1.97 | 4.40 |
| 150 | SharedMLP | 3.15 | 1.35 | 2.73 |
| 150 | SeparateNNs | 3.09 | 1.36 | 2.90 |
| 200 | SharedMLP | 3.73 | 1.35 | 3.31 |
| 200 | SeparateNNs | 3.72 | 1.32 | 3.34 |

SharedMLP and SeparateNNs perform near-identically, and both improve monotonically from
$N_e = 20$ to $N_e = 150$. ScenarioNet is evaluated differently: its per-scenario Phase 2 MSE
reaches $1.24 \times 10^{-6}$ at $N_e = 200$, confirming successful fit of individual
epidemic curves.

#### Physics Validation via Autodiff

Before proceeding to symbolic regression, an explicit sanity check verified that the
surrogates learned physics, not memorization. Autodiff-computed derivatives $\partial S /
\partial t$ were compared against numerical baselines from `np.gradient` on the raw averaged
data. Across all 15 models (3 architectures × 5 ensemble sizes), autodiff derivatives
perfectly overlaid numerical baselines. At $N_e = 20$, the neural derivative is visibly
smoother than the jagged numerical baseline — a useful denoising effect. At $N_e \ge 100$,
both are smooth and in agreement.

### Equation Discovery Results

#### SINDy Configuration

SINDy was run with a degree-3 polynomial library over state variables $(S, I, \beta, \gamma)$
and iterative hard thresholding across 13 threshold values in $[400, 1000]$. Rows with
$I \le 5$ were excluded (unstable near-zero dynamics). A hard physics filter discards any
equation missing the core SIR mass-action terms. **195 candidate equations** survived this
filter across all architecture/ensemble/threshold combinations.

#### Finding 1: The Smoothness Trap

A spurious score was defined as the sum of absolute coefficients of all non-SIR terms. The
195 equations were ranked and divided into tertiles.

| Tertile | $N = 20$ | $N = 50$ | $N = 100$ | $N = 150$ | $N = 200$ |
|---|---|---|---|---|---|
| Top 33% (cleanest) | 36.9% | 38.5% | 0.0% | 20.0% | 4.6% |
| Middle 33% | 1.5% | 15.4% | 18.5% | 50.8% | 13.8% |
| Bottom 33% (worst) | 21.5% | 6.2% | 41.5% | 4.6% | 26.2% |

$N \in \{20, 50\}$ account for **75.4%** of the structurally cleanest equations.
$N \in \{100, 200\}$ account for **67.7%** of the most contaminated. This is the **smoothness
trap**: perfectly averaging away stochastic noise enables the surrogate to memorize subtle
activation-function curvature, which SINDy then encodes as spurious polynomial terms
($I\gamma^2$, $S\beta^2$, etc.).

#### Finding 2: Architecture Coupling Matters

Architecture distribution across spurious score and OOD performance tertiles:

| Architecture | Spurious: Top | Mid | Bot | OOD: Top | Mid | Bot |
|---|---|---|---|---|---|---|
| ScenarioNet | **56.9%** | 23.1% | 20.0% | **55.4%** | 30.8% | 13.8% |
| SharedMLP | 26.2% | 47.7% | 26.2% | 40.0% | 29.2% | 30.8% |
| SeparateNNs | 16.9% | 29.2% | **53.8%** | 4.6% | 40.0% | **55.4%** |

ScenarioNet dominates both clean-equation and strong-OOD tiers. By excluding $\beta$ and
$\gamma$ from its inputs, each scenario network sees only temporal dynamics; its autodiff
derivatives carry no parameter-induced curvature. SeparateNNs is worst on both axes:
independent branches learn inconsistent derivative shapes across compartments, and SINDy
compensates with corrective polynomial terms.

#### Finding 3: Out-of-Distribution (OOD) Evaluation

Every equation was tested under four parameter regimes intentionally excluded from training.

| Regime | Parameter Range | Best Equation | MAE |
|---|---|---|---|
| OOD 1: Explosive spread | $\beta \in [1.1, 1.5]$, $\gamma \in [0.01, 0.09]$ | ScenarioNet, $N = 200$ | 6.06 |
| OOD 2: Fast die-out | $\beta \in [0.1, 0.4]$, $\gamma \in [0.4, 0.7]$ | SeparateNNs, $N = 200$ | 0.23 |
| OOD 3: High turnover | $\beta \in [1.5, 2.0]$, $\gamma \in [0.5, 0.9]$ | SharedMLP, $N = 20$ | 9.13 |
| OOD 4: Slow burn | $\beta \in [0.1, 0.3]$, $\gamma \in [0.01, 0.05]$ | ScenarioNet, $N = 50$ | 3.25 |
| **Best overall (mean across all 4)** | | **SharedMLP, $N = 20$, Thr = 450** | **7.51** |

**All 195 equations integrated without numerical failure.** OOD 2 appears easy because $I(t)$
decays rapidly, suppressing all spurious terms proportional to $I$. OOD 3 and OOD 4 are the
genuine stress tests. A hard empirical bound was confirmed: **no equation with spurious score
$\le 0.15$ fell into the worst OOD tertile**, establishing structural purity as a reliable
proxy for generalization.

---

## Repository Structure

Everything runs from the repository root. `main.py` executes the whole pipeline end to end;
the other modules are importable and can be used on their own.

```
.
├── main.py            # orchestrates the 11 pipeline steps, start to finish
├── config.py          # every constant in one place
├── simulation.py      # Gillespie stochastic simulator, dataset generation
├── data.py            # train/val/test splits, scaling, leakage check
├── models.py          # the three surrogate architectures + device/vmap setup
├── training.py        # Phase 1 and Phase 2 training loops, MAE evaluation
├── derivatives.py     # autodiff extraction of dS/dt, dI/dt, dR/dt
├── discovery.py       # SINDy sweep over sparsity thresholds
├── analysis.py        # spurious-term scoring, OOD evaluation, all plots
├── SIR_1.ipynb        # the original exploratory notebook the modules came from
└── results/           # committed outputs of a full run
```

### What each module does

**`config.py`** — All fixed settings: the five ensemble sizes `[20, 50, 100, 150, 200]` and
their random seeds, population `N = 1000`, `T_max = 50`, 100 time points per trajectory,
500 parameter sets, the sampling ranges for β and γ, and the output directory names. Nothing
else in the codebase hardcodes these.

**`simulation.py`** — The Gillespie algorithm. `gillespie_step` draws one exponentially
distributed waiting time and picks either an infection or a recovery event.
`run_single_simulation` chains those steps into one stochastic trajectory.
`generate_dataset` samples 500 (β, γ) pairs, runs each one `N_e` times, interpolates every
run onto a shared 100-point time grid, and averages — that averaging step is where ensemble
size starts to matter. `run_data_generation` loops this over all five ensemble sizes and
writes one CSV per size. `run_gillespie_ensemble` is a separate, more finely sampled version
used to make ground truth for the out-of-distribution tests.

**`data.py`** — `prepare_splits_and_scalers` splits the 500 scenarios 375/75/50 into
train/validation/test, stratified by R₀ = β/γ so no split ends up with only mild or only
explosive epidemics. It fits two sets of MinMax scalers: one on the training split (for
Phase 1) and one on the full dataset (for Phase 2). It then asserts that no (β, γ) pair
appears in more than one split, and prints PASS or FAIL.

**`models.py`** — The three architectures, all 4 hidden layers wide with SiLU activations.
`SharedMLP` maps (t, β, γ) → (S, I, R) through a single trunk. `SeparateNNs` gives each
compartment its own independent branch. `ScenarioNet` takes only `t` as input and is trained
once per scenario, so β and γ can't leak into its time derivative at all. Also here:
`setup_device` and `setup_vmap`, which builds the `vmap` + `functional_call` machinery that
trains all 500 ScenarioNets as a single batched forward pass.

**`training.py`** — Two phases. `run_phase1_training` trains on the train split with early
stopping (patience 40) and validation-based checkpointing, so `evaluate_mae` can report
honest held-out error on the 50 test scenarios. `run_phase2_training` retrains from scratch
on all 500 scenarios — those are the models used for derivative extraction, since there is no
generalization claim to protect at that point. ScenarioNet is trained separately in both
phases: 3000 epochs, all networks in parallel, StepLR decay.

**`derivatives.py`** — `extract_derivatives` runs `torch.autograd.grad` on the Phase 2
models with respect to the time input, then undoes the MinMax scaling by hand (multiplying by
the ratio of output range to time range) so the derivatives come back in real units of
population per unit time. ScenarioNet's derivatives are taken through the batched `vmap`
call. Output is one `discovery_*.csv` per architecture per ensemble size, holding
(S, I, R, β, γ, dS/dt, dI/dt, dR/dt) at every point.

**`discovery.py`** — `run_sindy_discovery` feeds those CSVs to PySINDy with a degree-3
polynomial library over (S, I, β, γ) and sweeps 13 sparsity thresholds from 400 to 1000.
Rows with I ≤ 5 are dropped, since near-zero infection counts give unstable dynamics. Each
run writes a human-readable `.txt` of equations and a machine-readable `equations.csv` of raw
coefficients, then validates that both are complete before cleaning up stale files.

**`analysis.py`** — Three things. `run_spurious_analysis` defines the *spurious score* as the
sum of absolute coefficients on every term that is not a real SIR term, ranks all surviving
equations by it, and draws the tertile breakdown charts. `run_ood_evaluation` takes each
discovered equation, integrates it with `scipy.odeint` across four parameter regimes never
seen in training, and scores it against fresh Gillespie ground truth. `run_ood_visualization`
turns those rankings into the extrapolation charts.

### `results/`

Committed output from a complete run, so every number above can be checked without rerunning
anything:

```
results/
├── equations/ne{20,50,100,150,200}/
│   ├── SharedMLP.txt, SeparateNNs.txt, ScenarioNet.txt   # readable equations per threshold
│   └── equations.csv                                     # raw SINDy coefficients
├── spurious_analysis/
│   ├── spurious_rankings.csv                             # all equations ranked, cleanest first
│   └── charts.png
└── ood_final_test/
    ├── explosive_spread/, fast_die_out/, high_turnover/, slow_burn/
    │   └── rankings.csv                                  # per-regime MAE rankings
    └── overall/
        ├── rankings.csv
        ├── extrapolation_tertile_charts.png
        └── plots/rank01..rank20_*.png                    # top 20 equations, integrated vs. truth
```

### Running it

```bash
pip install torch numpy pandas scipy scikit-learn pysindy matplotlib joblib tqdm
python main.py
```

The full run regenerates everything: datasets, trained models, derivative CSVs, discovered
equations, and all analysis. Model weights and the intermediate Gillespie datasets are
written to `checkpoints/`, which is deliberately not committed — it comes to about 2.7 GB.
A full run needs a GPU; on CPU the 500-network ScenarioNet training is the bottleneck.

---

## Possible Extensions

The work above established the pipeline, identified the smoothness trap, and characterized
its failure modes. These are the open questions it left behind.

### A. Activation Function Ablation

The smoothness trap hypothesis attributes spurious terms to *activation-function curvature*:
SiLU, Tanh, and Softplus all have non-zero higher-order derivatives that SINDy can capture as
polynomial terms. ReLU, being piecewise-linear, produces zero curvature in all but
measure-zero regions.

The ablation would hold all other hyperparameters fixed and systematically replace SiLU with
Tanh, Softplus, and ReLU across all three architectures at $N_e \in \{20, 50, 100\}$,
covering the two sides of the smoothness threshold. The output is a table showing which
activation function produces the lowest spurious scores and OOD MAE, and whether the
smoothness trap is eliminated or only shifted by switching activations.

A related question is whether network *depth* and *width* produce a similar effect. The
current pipeline fixes all architectures at 4 hidden layers and 128 units, but deeper or
wider networks have more composable nonlinearity — which might amplify the smoothness trap
the same way smooth activations do. A depth sweep over $\{2, 3, 4, 6\}$ layers and a width
sweep over $\{64, 128, 256\}$ units, restricted to SharedMLP at $N_e \in \{20, 50\}$, would
test this. The practical risk is combinatorial cost — the full grid adds 24 training runs on
top of the activation ablation — so this is a secondary analysis rather than a primary one,
and worth pruning if the activation results are already conclusive.

### B. Fine-Grained Ensemble Sweep

The current results show a sharp performance cliff between $N_e = 50$ and $N_e = 100$.
Whether this is a genuine phase transition or an artifact of the coarse sweep is unknown. A
sweep over $N_e \in \{10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 100\}$ would map out the
full spurious-score vs. $N_e$ curve. The inflection point identifies the minimum ensemble
size that avoids the smoothness trap — a practically useful finding for any future
application of this pipeline.

### C. Time-Varying Parameters and the SEIR Model

The current pipeline assumes fixed $\beta$ and $\gamma$ throughout each trajectory. Real
epidemics involve interventions (lockdowns, vaccination campaigns) that alter $\beta(t)$
mid-trajectory. This extension introduces a time-modulated transmission:

$$\beta(t) = \beta_0 \cdot (1 - \alpha \cdot \mathbf{1}_{[t_1, t_2]}(t))$$

where $\alpha \in [0, 1]$ is intervention strength and $[t_1, t_2]$ is the intervention
window. If the pipeline recovers a $\beta(t)$-dependent structure, it demonstrates the
approach is not limited to constant-parameter systems.

The SEIR extension adds an Exposed compartment $E$ with incubation rate $\sigma$:

$$\dot{S} = -\frac{\beta}{N}SI, \quad \dot{E} = \frac{\beta}{N}SI - \sigma E, \quad \dot{I} = \sigma E - \gamma I, \quad \dot{R} = \gamma I$$

The SINDy library would be extended with $E$ as an additional state variable. This tests
whether the smoothness-trap and coupling insights generalize beyond the minimal SIR
structure.

### D. Weak SINDy for Noisy Derivative Data

Standard SINDy is sensitive to derivative noise. Weak SINDy (WSINDy) [4] reformulates the
regression by integrating both sides against test functions, effectively eliminating the need
for pointwise derivative estimates. Integrating WSINDy into the pipeline replaces the current
hard threshold with a more principled noise-robust variant, potentially allowing smaller
ensembles (even $N_e < 20$) to yield clean equations.

### E. Non-Neural Surrogates

All extensions above assume the surrogate is a neural network. A different question is
whether the derivative-quality problem changes if we use a surrogate whose derivatives are
available analytically rather than through autodiff.

Gaussian Process (GP) regression is the natural candidate [11]. A GP fit to
ensemble-averaged trajectories provides time-derivatives that are themselves GPs, obtained by
differentiating the kernel function directly — no backpropagation required. This removes
activation-function curvature as a source of spurious terms, since GP smoothness is
controlled by kernel hyperparameters (lengthscale, output variance) rather than learned
weights. The practical concern is scaling: standard GP inference is $O(n^3)$, making it
expensive for 50,000 training points without sparse approximations. The risk on the other
side is that a misspecified kernel imposes its own smoothness bias on the derivatives, which
SINDy might pick up just as readily as neural curvature. Whether GP-derived derivatives are
cleaner than neural autodiff derivatives for SINDy in this setting is an open empirical
question.

A simpler non-neural baseline is polynomial or spline regression: fit a degree-$k$ polynomial
in $(t, \beta, \gamma)$ by least squares and differentiate analytically. Derivatives are exact
and computationally trivial, but expressiveness is limited — fitting epidemic curves with
sufficient accuracy may require high degree, potentially reintroducing polynomial terms that
SINDy would misidentify as physical.

### F. Koopman Operator and EDMD

A more mathematically different framing is the Koopman operator approach. Rather than fitting
a surrogate and differentiating, Extended Dynamic Mode Decomposition (EDMD) [12] lifts the
state $(S, I, R)$ into a higher-dimensional space of observable functions and fits a linear
operator in that lifted space. For polynomial dynamical systems — which the SIR model is —
the Koopman lifting is exact in finite dimensions, so EDMD is a theoretically grounded
alternative that uses only linear algebra. There are no activation functions, no training
instability, and no autodiff.

The practical challenge is that the Gillespie trajectories are stochastic realizations, not
deterministic orbits. The Koopman operator for stochastic systems acts on expectations, and
the right observable library for ensemble-averaged epidemic data is not obvious. This makes
EDMD more of an exploratory direction than a guaranteed deliverable, and one where the
mathematical details would need to be worked out carefully before implementation.

Of the directions listed above, the two most interesting to think about are the GP surrogate
approach and the Koopman framing — partly because they sit closer to the mathematical
foundations of the problem, and partly because they address the question that kept coming
back throughout this work: how much of what SINDy recovers is genuinely physics, and how much
is an artifact of how the neural network represents the data?

---

## References

1. S. L. Brunton, J. L. Proctor, and J. N. Kutz. "Discovering governing equations from data by sparse identification of nonlinear dynamical systems." *PNAS*, 113(15):3932–3937, 2016.
2. D. T. Gillespie. "Exact stochastic simulation of coupled chemical reactions." *J. Phys. Chem.*, 81(25):2340–2361, 1977.
3. W. E. Kermack and A. G. McKendrick. "A contribution to the mathematical theory of epidemics." *Proc. R. Soc. A*, 115(772):700–721, 1927.
4. D. A. Messenger and D. M. Bortz. "Weak SINDy for partial differential equations." *J. Comput. Phys.*, 443:110525, 2021.
5. K. Champion, B. Lusch, J. N. Kutz, and S. L. Brunton. "Data-driven discovery of coordinates and governing equations." *PNAS*, 116(45):22445–22451, 2019.
6. M. Raissi, P. Perdikaris, and G. E. Karniadakis. "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations." *J. Comput. Phys.*, 378:686–707, 2019.
7. R. T. Q. Chen, Y. Rubanova, J. Bettencourt, and D. Duvenaud. "Neural ordinary differential equations." *NeurIPS*, 31, 2018.
8. C. Rackauckas et al. "Universal differential equations for scientific machine learning." *arXiv:2001.04385*, 2020.
9. S. H. Rudy, S. L. Brunton, J. L. Proctor, and J. N. Kutz. "Data-driven discovery of partial differential equations." *Science Advances*, 3(4):e1602614, 2017.
10. G.-J. Both, S. Choudhury, P. Sens, and R. Kusters. "DeepMoD: Deep learning for model discovery in noisy data." *J. Comput. Phys.*, 428:109985, 2021.
11. C. E. Rasmussen and C. K. I. Williams. *Gaussian Processes for Machine Learning*. MIT Press, 2006.
12. M. O. Williams, I. G. Kevrekidis, and C. W. Rowley. "A data-driven approximation of the Koopman operator: Extending dynamic mode decomposition." *J. Nonlinear Sci.*, 25(6):1307–1346, 2015.
