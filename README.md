# Energy-Aware Adaptive Uncertainty Quantification for Resource-Constrained Edge Devices

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Framework-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Arduino](https://img.shields.io/badge/Arduino-Uno%20R3-00878F?logo=arduino&logoColor=white)](https://www.arduino.cc/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A research framework for **adaptive, resource-constrained uncertainty estimation**
using Monte Carlo (MC) dropout, anytime-valid confidence sequences and
input-dependent stopping. The aim is to avoid unnecessary stochastic inference
while retaining a statistically interpretable estimate of predictive disagreement.

The repository combines a mathematical stopping criterion, controlled comparisons
on three datasets, a compact INT8 implementation on an Arduino Uno R3, physical
latency measurements and conditional energy sensitivity analysis.

## Highlights

- **Adaptive uncertainty estimation:** terminate MC dropout when the uncertainty
  estimate reaches a prescribed precision, or when the resource budget is
  exhausted. Uncertified outputs are explicitly retained.
- **Statistical guarantee:** a beta-binomial mixture confidence sequence controls
  estimation error under repeated monitoring and data-dependent stopping.
- **Resource awareness:** cache the deterministic prefix and execute only the
  stochastic suffix repeatedly, with input-specific caps and optional
  validation-defined risk tolerances.
- **Fair evaluation:** compare with fixed-pass MC dropout, legacy and heuristic
  stopping, Deep Ensembles, deterministic confidence scores, Temperature Scaling
  and retrospective controls with exactly the same aggregate MAC count.
- **Embedded deployment:** a distilled, quantized UCI HAR model and native C
  implementation on the ATmega328P, without a deep learning runtime on the board.

> **Measurement scope:** reductions in multiply–accumulate operations (MACs) are
> analytical computational savings. Arduino latency was measured physically.
> Energy savings are conditional estimates, not direct power or current measurements.

## Problem formulation

Conventional MC dropout uses a predefined number of stochastic forward passes
for every input. On constrained hardware, this spends the same computational
budget regardless of whether an uncertainty estimate has stabilized.

We seek an input-dependent stopping time that avoids unnecessary inference,
subject to a requested estimation tolerance and a maximum resource budget.
The statistical target is **hard predicted-class disagreement**, rather than an
unobservable ground-truth measure of model uncertainty.

## Proposed method

```mermaid
flowchart TD
    A["Input and resource budget"] --> B["Compute and cache deterministic prefix"]
    B --> C["Draw a block of independent dropout predictions"]
    C --> D["Update disjoint-pair disagreement and mean probabilities"]
    D --> E["Look up confidence sequence and error radius"]
    E --> F{"Radius within tolerance?"}
    F -- Yes --> G["Return certified estimate"]
    F -- No --> H{"Budget exhausted?"}
    H -- Yes --> I["Return uncertified estimate"]
    H -- No --> C
```

The diagram assumes that at least one stochastic block is affordable. The
standalone Python API also supports a zero-pass budget by returning a skipped result.

### 1. Disagreement estimand

For a fixed input $x$ and fixed trained parameters $\theta$, let $p_j(x)$ denote
the class-probability vector from stochastic dropout pass $j$, and define

$$
Y_j(x)=\operatorname*{arg\,max}_{c} p_{j,c}(x).
$$

Form non-overlapping pairs of stochastic predictions:

$$
Z_i(x)=\mathbb{1}\{Y_{2i-1}(x)\ne Y_{2i}(x)\}.
$$

Under independent, identically distributed dropout draws conditional on $x$
and $\theta$, the $Z_i$ are Bernoulli variables with mean

$$
q(x)=\Pr[Y_1(x)\ne Y_2(x)\mid x,\theta]
    =1-\sum_{c=1}^{C}\pi_c(x)^2,
$$

where $\pi_c(x)=\Pr[Y_j(x)=c\mid x,\theta]$. After $T=2n$ forward passes,

$$
S_n=\sum_{i=1}^{n}Z_i,\qquad \widehat q_n=\frac{S_n}{n}.
$$

Disjoint pairing avoids the dependence introduced by treating overlapping
pairs as independent observations. A small disagreement estimate means
dropout samples tend to predict the same label; that label need not be correct.

### 2. Anytime-valid beta-binomial confidence sequence

Repeatedly inspecting an ordinary fixed-sample confidence interval does not,
in general, preserve its nominal coverage. We use a beta-binomial mixture
likelihood ratio. For a candidate Bernoulli mean $q$,

$$
M_n(q)=
\frac{\mathrm{B}(S_n+\tfrac12,\,n-S_n+\tfrac12)}
{\mathrm{B}(\tfrac12,\tfrac12)\,q^{S_n}(1-q)^{n-S_n}},
$$

where $\mathrm{B}$ is the beta function. This likelihood ratio integrates
the alternative Bernoulli parameter against a $\operatorname{Beta}(\tfrac12,\tfrac12)$
distribution.

For an interior true parameter, the nonnegative likelihood-ratio mixture is a
martingale starting at one; at the boundary the corresponding process is a
nonnegative supermartingale. Ville's inequality implies

$$
\Pr_q\!\left(\sup_{n\ge 1}M_n(q)\ge 1/\alpha\right)\le\alpha.
$$

Inverting this e-process gives a confidence sequence

$$
\mathcal{C}_n=
\{q\in[0,1]:M_n(q)\le 1/\alpha\}
=[L_n,U_n],
$$

with simultaneous coverage of at least $1-\alpha$ under the stated assumptions.
The implementation evaluates the mixture in log space and numerically inverts
it by bisection, retaining outward endpoints. Since $n$ and $S_n$ are integers,
intervals can be precomputed as a lookup table.

Define the estimation radius

$$
R_n=\max\{\widehat q_n-L_n,\ U_n-\widehat q_n\}.
$$

### 3. Adaptive stopping and certification

For an even block size $b$ and a positive, block-aligned cap $T_{\max}(x)$,
the algorithm stops when $R_{T/2}\le\varepsilon(x)$ or reaches its cap:

$$
\tau(x)=\min\left(
T_{\max}(x),\
\inf\{T\in\{b,2b,\ldots\}:R_{T/2}\le\varepsilon(x)\}
\right).
$$

The infimum of an empty set is infinity. Return $\widehat q_{\tau/2}$,
its confidence interval, the actual pass count and a certification indicator

$$
I_{\mathrm{cert}}(x)=\mathbb{1}\{R_{\tau/2}\le\varepsilon(x)\}.
$$

On the simultaneous-coverage event, every certified estimate satisfies

$$
|\widehat q_{\tau/2}-q(x)|\le\varepsilon(x).
$$

This is a per-input bound under the independent-draw model, not a simultaneous
guarantee across all dataset inputs, a guarantee of classification accuracy,
or proof that a PRNG or MCU produces ideal independent draws. Budget-exhausted
uncertified estimates are reported rather than discarded.

The main comparisons use $b=8$, $\alpha=0.05$, $\varepsilon=0.12$ and a maximum
of 256 stochastic passes. Earlier experiments consider additional tolerances
and caps. A validation-defined risk variant optionally tightens the tolerance
for low first-block prediction margins and relaxes it otherwise.

### 4. Budget-aware computational cost

Let $C_p$ denote the cost of the deterministic network prefix and $C_s$ the
cost of one stochastic suffix. For available budget $B(x)$ in the same
additive cost units, with a block-aligned global maximum,

$$
T_{\max}(x)=
\max\left\{0,\,
\min\left(T_{\mathrm{global}},
b\left\lfloor\frac{B(x)-C_p}{b C_s}\right\rfloor\right)
\right\}.
$$

The analytical cost of a completed positive-pass inference is

$$
C(x)=C_p+\tau(x)C_s.
$$

Relative savings are computed from aggregate or mean costs:

$$
\mathrm{Saving}_{\mathrm{MAC}}
=1-\frac{\overline C_{\mathrm{adaptive}}}
{\overline C_{\mathrm{fixed}}}.
$$

The floating-point notebooks predict the class with the highest average
probability across the selected passes. The embedded INT8 student uses
majority voting instead, while retaining the same disjoint-pair disagreement
estimator and confidence-sequence stopping rule.

## Experiments

### Datasets and evaluation

| Dataset | Task | Classes |
| --- | --- | ---: |
| CIFAR-10 | Image classification | 10 |
| Mini Speech Commands (Speech8) | Keyword recognition | 8 |
| UCI HAR | Human activity recognition | 6 |

The pipeline uses seed-specific splits, training-only normalization,
validation-only calibration and separate tests. Speech speakers and HAR subjects
are separated where required by the protocol. V9 reuses the saved V6 indices
and normalization, rather than regenerating splits.

The robustness extension considers six scenarios: clean, mild, moderate,
severe, Gaussian-only and mask-only. The ordered levels combine increasing
Gaussian perturbations and nested masks in normalized input space. Severe
reproduces the V6 combined recipe. These synthetic shifts are not the official
CIFAR-10-C benchmark.

Uncertainty-estimation MAE is computed relative to an independently sampled
high-pass MC disagreement reference (2,048 passes in FULL V6/V9), which has
Monte Carlo error and is not ground truth. Other metrics include accuracy,
negative log-likelihood (NLL), Brier score, expected calibration error (ECE),
error and shift-detection AUROC, risk–coverage, certification and MAC count.

### Compared methods

| Baseline / control | Experiments | Purpose |
| --- | --- | --- |
| Deterministic single-pass inference | V4, V6, V9 | Low-cost prediction reference |
| Fixed-pass MC Dropout | V4–V6, V9 | Same model, predefined pass count |
| Deep Ensembles (5 members) | V4; reanalyzed in V5 | Independently trained models |
| Stability heuristic | V4, V6 | Empirical stopping without the proposed confidence sequence |
| Legacy bounded stopping | V4, V6, V9 | Earlier concentration-bound rule |
| Validation-matched fixed passes | V4, V6 | Fixed cost selected on validation |
| Fixed mixed-budget controls | V4, V6 | Resource-budget comparison |
| Shuffled exact-cost allocation | V6, V9 | Retrospective control preserving pass histogram and aggregate MACs |
| MSP and predictive entropy | V9 | Lightweight single-pass confidence scores |
| Temperature Scaling + MSP/entropy | V9 | Validation-calibrated single-pass confidence scores |

Temperature Scaling and single-pass confidence scores are compared on common
classification, calibration and detection metrics; they are not estimators of
the dropout disagreement mean. Shuffled allocations are retrospective controls,
not deployable online algorithms. Early-Exit networks were not included.

### Experimental roadmap

| Stage | Notebook | Scope |
| --- | --- | --- |
| V4 | [Main experiments](notebooks/V4_Main_Experiments.ipynb) | Seeds 42–44; fixed and adaptive policies, ensembles |
| V5 | [Statistical analysis](notebooks/V5_Statistical_Analysis.ipynb) | Paired comparisons and detailed analysis of V4 |
| V6 | [Confirmatory experiments](notebooks/V6_Confirmatory_Experiments.ipynb) | Seven new seeds, 45–51; exact aggregate-cost controls |
| V7 | [Model compression](notebooks/V7_Model_Compression.ipynb) | Distilled INT8 HAR student, native C and Arduino firmware |
| V8 | [Hardware validation](notebooks/V8_Hardware_Validation.ipynb) | Stratified physical latency measurements and conditional energy model |
| V9 | [Robustness analysis](notebooks/V9_Robustness_Analysis.ipynb) | Progressive corruption and lightweight baselines, using V6 models |

V4 trained or recovered five members for each of three seeds and tasks, yielding
45 model exports. V6 added 21 single-member models (seven seeds across three
tasks). Common single-model comparisons span ten seeds, but full Deep Ensembles
are available only for the three V4 seeds. V9 reuses V6 weights; its analyses
are not an independent training replication.

V4 recovered some V3 training checkpoints. The recovered training history and
change of GPU execution strategy must be retained when reporting the protocol;
a homogeneous fresh rerun would be a separate experiment.

## Selected results

The numerical evidence is in the versioned CSV tables under [results/](results/).
Scientific figures are in [figures/](figures/). The tables below summarize
completed FULL runs rather than PILOT runs.

### Computational efficiency under progressive corruption (V9)

Mean MAC reduction against fixed 256-pass MC dropout, across seven seeds:

| Dataset | Clean | Mild | Moderate | Severe |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 | 46.02% | 30.50% | 22.87% | 17.22% |
| Speech8 | 41.20% | 29.33% | 30.33% | 33.18% |
| UCI HAR | 62.19% | 61.04% | 59.41% | 56.29% |

V9 completed 126 task–seed–scenario units and evaluated 236,154 input–scenario
records (not that many statistically independent inputs). Across these records,
no individual classification prediction changed between adaptive and fixed MC
dropout at matched caps of 64, 128 and 256. The adaptive disagreement MAE was
slightly higher than fixed maximum-budget inference in most settings: a
cost–precision trade-off.

### Disagreement estimation at exactly equal aggregate cost (V9)

The primary V9 diagnostic averages paired seed-level differences across mild,
moderate and severe corruptions at cap 256. Shuffling the adaptive pass counts
preserves exact aggregate MAC cost and the pass-count histogram.

| Dataset | Shuffled MAE | Adaptive MAE | Relative MAE reduction | Holm-adjusted p |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 | 0.027515 | 0.023718 | 13.80% | 0.046875 |
| Speech8 | 0.024020 | 0.020037 | 16.58% | 0.046875 |
| UCI HAR | 0.005973 | 0.004171 | 30.18% | 0.046875 |

All 21 dataset–seed mean effects and all 63 dataset–seed–severity effects
favored adaptive allocation for this diagnostic. Exact two-sided sign-flip
tests use seven seed-level effects per dataset and Holm correction across the
three datasets, under the symmetric-null assumption. The permutations are
controls within a seed, not extra independent replicates. V6 separately reports
clean-domain confirmatory comparisons on the seven new seeds.

Result files: [V9 primary tests](results/V9/primary_robustness_tests.csv),
[V9 matched-cap effects](results/V9/matched_cap_effects.csv),
[V6 confirmatory tests](results/V6/primary_confirmatory_tests.csv).

### Embedded validation (V7–V8)

The Arduino Uno R3 deployment uses a distilled INT8 UCI HAR student with
144 features, 24 hidden units and six output classes. Features are preprocessed
on the host and transmitted over serial; the MCU executes compact inference
and adaptive stopping.

| Resource | Reported occupancy |
| --- | ---: |
| Program flash | 8,482 / 32,256 bytes (26.3%) |
| Static/global SRAM | 342 / 2,048 bytes (16.7%) |
| Confidence-sequence stopping table | 544 bytes |

Static/global SRAM is not a measurement of peak stack or total runtime memory.

The V8 FULL hardware panel contains 300 original test windows (50 per class),
each evaluated as clean and corrupted input: 600 domain-specific entries,
three caps, two methods and three timing repeats, totaling **10,800 physical
inferences**. Every device output matched the host C reference for pass count,
disagreement count, certification and predicted class.

Frame-weighted results at cap 256:

| Metric | Clean | Corrupted |
| --- | ---: | ---: |
| Fixed latency | 299.83 ms | 299.86 ms |
| Adaptive latency | 202.94 ms | 226.23 ms |
| Latency reduction | **32.31%** | **24.56%** |
| Paired bootstrap 95% interval | [29.71%, 34.91%] | [22.10%, 27.06%] |
| Mean adaptive passes | 168.63 | 189.60 |
| MAC reduction | 31.20% | 23.71% |
| Certification rate | 65.53% | 51.89% |
| Fixed and adaptive accuracy | 86.83% | 79.80% |

Timing repeats are averaged within a window before paired window-level
bootstrap with class stratification. Intervals do not account for subject-level
dependence. At cap 64, no inputs were certified and there was no meaningful
latency saving; cap 128 yielded smaller gains.

Result file: [V8 hardware summary](results/V8/hardware_paired_summary.csv).

### Conditional energy estimation (V8)

For illustrative mean active powers $P_f$ and $P_a$ during measured inference,
let $r=P_a/P_f$. Then

$$
E_f=P_f t_f,\qquad E_a=rP_f t_a,\qquad
\mathrm{Saving}_E=1-r\frac{t_a}{t_f}.
$$

Equal mean active powers would yield conditional B256 savings of 32.31%
(clean) and 24.56% (corrupted). Even assuming 25% higher adaptive active power,
the point estimates remain 15.39% and 5.69%, respectively. This is sensitivity
analysis, **not a physical energy measurement** or an end-to-end battery-life
claim. No current sensor or power profiler was used.

Result file: [V8 energy scenarios](results/V8/conditional_energy_scenarios.csv).

## Installation and quick start

Install project dependencies and run the standalone demonstration:

```bash
pip install -r requirements.txt
python proposed_method.py
```

The demonstration uses synthetic traces to check confidence-sequence stopping,
including stable, variable and zero-budget cases. It does not reproduce
dataset results. The core requires NumPy and SciPy; PyTorch is needed only
for actual neural-network inference.

### Replay a trace or run online inference

```python
import numpy as np
from proposed_method import AdaptiveDisagreementUQ, budget_to_cap

policy = AdaptiveDisagreementUQ(max_passes=256, block=8, alpha=0.05)

# Synthetic probabilities; replace with independent MC-dropout draws (N, T, C).
trace = np.zeros((3, 256, 2))
trace[:, :, 0] = 1.0
trace[1, 1::4, :] = (0.0, 1.0)

caps = np.array([256, 128, 64])
result = policy.from_trace(trace, caps=caps, epsilon=0.12)
print(result.passes, result.uncertainty, result.certified)

# Example conversion in arbitrary consistent additive cost units.
print(budget_to_cap(100, prefix_cost=20, suffix_cost=2))  # 40
```

Trace replay is for controlled evaluation; it does not avoid generating the
original trace. For actual early stopping, use
`AdaptiveDisagreementUQ.infer(draw, n_inputs, n_classes, caps, epsilon)`,
where `draw(active_ids, block)` returns fresh class probabilities only for active
inputs.

For trained TinyNet models exposing `prefix()` and
`tail(z, stochastic=True)`, the module also provides
`infer_torch_model(model, inputs, n_classes, caps=..., epsilon=...)`.
Supply correctly normalized inputs in small batches. The adapter caches prefix
features and removes stopped inputs from later stochastic draws. The embedded
INT8 firmware is a separate fixed-point implementation.

### Reproduce the notebook experiments

1. Retrieve the original datasets and FULL archives from the associated
   research artifacts (for example, repository Releases once attached).
   Keep the unmodified source archives and manifests; flattened summary tables
   alone cannot reproduce every downstream notebook.
2. On Kaggle, attach the appropriate input artifacts and adjust each notebook's
   input/cache paths to your mounted directories. Enable Internet for automatic
   dataset downloads.
3. Run notebooks in dependency order. Use `MODE='PILOT'` for a quick pipeline
   check, then `MODE='FULL'` for the full experiment.
4. Use a GPU for V4, V6, V7 and V9 (the original workflow used Kaggle T4 ×2;
   isolated workers may run sequentially on alternating GPUs). V5 and V8
   analysis are CPU-based. V7 also needs a host C compiler for its integer
   reference; Arduino IDE or Arduino CLI is needed for physical firmware.
5. Preserve the output ZIP, manifest, settings, tables and predictions.

| Notebook | Required source artifacts |
| --- | --- |
| V4 | Datasets; V3 recovery archive to reproduce the original recovered run, or a fresh run with recovery disabled |
| V5 | Completed V4 results, including intact compressed prediction payloads |
| V6 | V4 historical results and datasets for the additional seeds |
| V7 | V6 FULL model, seed-46 HAR split and normalization; HAR data |
| V8 | V7 FULL output including host inputs/predictions, original Arduino B64/B128/B256 CSVs and new stratified device CSVs for FINAL |
| V9 | V6 FULL trained weights, splits, normalization, confidence-sequence table and datasets |

For V8, `STAGE='PREPARE'` exports the device bundle and sampling protocol.
Run it on a PC connected to Arduino, attach the resulting CSVs to Kaggle,
then run `STAGE='FINAL'` in the same mode.

### Arduino deployment

1. Open [firmware/V7_Arduino/V7_Arduino.ino](firmware/V7_Arduino/V7_Arduino.ino)
   in Arduino IDE. Select **Arduino Uno** and the appropriate serial port.
   The firmware must include the AVR-compatible `read_le16` and `read_le32`
   helper names (not the conflicting `u16` and `u32` identifiers).
2. Verify, upload and close Serial Monitor to free the port.
3. From the repository root, run this example with the correct port and a new
   output name to avoid overwriting the archived measurements.

```bash
python scripts/serial_benchmark.py --port COM6 --inputs hardware/host_inputs_V8_FULL.csv --cap 256 --limit 0 --repeats 3 --output arduino_reproduction_B256.csv
python scripts/analyze_arduino.py --device arduino_reproduction_B256.csv --host hardware/host_predictions.csv
```

Repeat for caps 64 and 128 to reproduce the budget sweep. On Linux, replace
`COM6` with the actual serial device. The original bundle's `run_benchmarks.ps1`
assumes a colocated script and input CSV; use it from the extracted bundle or
adapt its paths for the repository layout.

## Repository structure

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── proposed_method.py
├── notebooks/          # V4–V9 experimental and analysis notebooks
├── firmware/           # Native C and Arduino Uno R3 sketch
├── scripts/            # Serial benchmark and conformance analysis
├── models/             # Pretrained weights and compact INT8 student
├── results/            # Versioned metrics and statistical tables
├── hardware/           # Measured device CSVs, test panel and C reference
├── metadata/           # Protocols and reproducibility metadata, if included
└── figures/            # Scientific PNG/PDF figures
```

Large datasets, full per-input prediction payloads and original experimental
archives are intended for separate artifact distribution (for example GitHub
Releases), not ordinary Git history.

## Limitations

- The confidence sequence estimates a dropout-disagreement probability; it
  does not certify prediction correctness or capture every definition of
  epistemic or aleatoric uncertainty.
- Under severe synthetic corruption, especially for Speech8, calibration and
  shift detection can degrade even when disagreement is certified.
  Temperature Scaling and other lightweight scores may outperform adaptive
  MC inference on some predictive metrics.
- Hardware validation uses one compressed UCI HAR student on one MCU platform.
  Host preprocessing and communication are excluded from inference latency.
- The independent reference has Monte Carlo error. Seed-level tests have
  limited resolution, and V9 uses existing V6 weights.
- Direct physical energy and peak stack usage were not measured. Energy
  savings are conditional on mean-power assumptions.

## Related work

1. Gal, Y., & Ghahramani, Z. (2016).
   *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.*
   ICML. [Paper](https://proceedings.mlr.press/v48/gal16.html).
2. Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017).
   *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.*
   NeurIPS. [Paper](https://papers.neurips.cc/paper_files/paper/2017/file/9ef2ed4b7fd2c810847ffa5fa85bce38-Paper.pdf).
3. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).
   *On Calibration of Modern Neural Networks.* ICML.
   [Paper](https://proceedings.mlr.press/v70/guo17a.html).
4. Howard, S. R., Ramdas, A., McAuliffe, J., & Sekhon, J. (2021).
   *Time-uniform, nonparametric, nonasymptotic confidence sequences.*
   Annals of Statistics, 49(2), 1055–1080.
   [DOI: 10.1214/20-AOS1991](https://doi.org/10.1214/20-AOS1991).

## Citation

If you use the software or reproduce its experiments, please cite the project
using [CITATION.cff](CITATION.cff). A publication citation or DOI may be added
once available.

## License

The repository's original code is distributed under the [MIT License](LICENSE).
Third-party datasets remain subject to their respective distribution terms.

## Author

**Abdennour Alouach**\
Ph.D. Student in Mathematics & Computer Science\
Cadi Ayyad University, Morocco\
GitHub: [@Alouach-07](https://github.com/Alouach-07)
