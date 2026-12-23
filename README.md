<p align="center">
  <img src="assets/moonlab_learndrive_banner.png" alt="MoonLab-LearnDrive banner with the project title and an illustrative NASA Apollo 15 Lunar Roving Vehicle photograph" width="100%">
</p>

*Illustrative banner: adapted NASA/Marshall Space Flight Center Apollo 15 Lunar Roving Vehicle photograph, NASA Image Library ID `7022585`. It does not depict this project's simulator or physical hardware. See [image credits and usage notes](assets/IMAGE_CREDITS.md).*

# MoonLab-LearnDrive

### Learning-Based Adaptive Mobility Control for Lunar Rovers

<p align="center">
  <img alt="Python 3.13.17" src="https://img.shields.io/badge/Python-3.13.17-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.16.0 CPU" src="https://img.shields.io/badge/PyTorch-2.16.0%2Bcpu-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Gymnasium 1.4.0" src="https://img.shields.io/badge/Gymnasium-1.4.0-4C6B8A">
  <img alt="PPO with domain randomization" src="https://img.shields.io/badge/PPO-Domain%20Randomization-1F4E79">
  <img alt="MIT License" src="https://img.shields.io/badge/License-MIT-2E7D32">
</p>

<p align="center">
  <a href="#project-overview">Overview</a> |
  <a href="#research-highlights">Research highlights</a> |
  <a href="#system-architecture">Architecture</a> |
  <a href="#key-experimental-results">Results</a> |
  <a href="#failure-mechanism-and-speed-intervention">Failure analysis</a> |
  <a href="#quick-start">Quick start</a> |
  <a href="#scientific-report-and-artifacts">Report</a>
</p>

## Project Overview

MoonLab-LearnDrive is a completed comparative study of continuous rover waypoint tracking under nominal, reduced, and degraded mobility response. It compares classical proportional feedback with fixed-condition PPO and domain-randomized PPO, then uses kinematic diagnosis to explain why learned performance collapses under severe turning degradation.

The final study combines a continuous planar environment, 102,400 training timesteps per PPO model, deterministic inference, 3,000 held-out episodes, paired PPO outcomes, representative step traces, and a controlled speed intervention. All experiments use a simplified two-dimensional kinematic model.

> **Scope note.** "Adaptive mobility control" is the project's research positioning. This release does not implement online gain estimation or autonomous adaptation. The Domain Randomization evaluation is a specific empirical test, not a general claim about randomization methods.

### Research questions

1. How do fixed and domain-randomized PPO compare with classical feedback in completion, arrival efficiency, and reliability?
2. Does the tested Domain Randomization configuration improve performance under mobility-response degradation?
3. Which kinematic and geometric mechanisms explain learned-policy sensitivity to turning degradation?
4. Can a mechanism-guided forward-speed adjustment mitigate failures without retraining?

## Research Highlights

| Measure | Verified result |
|---|---:|
| Controllers | **3**: Classical feedback, Fixed PPO, Randomized PPO |
| Mobility scenarios | **10** fixed gain-response conditions |
| Final held-out evaluation | **3,000 episodes** over task seeds 20000 to 20099 |
| Paired PPO comparison | **1,000** Fixed/Randomized tasks |
| Regression coverage | **187 passing tests** |
| Nominal successful-episode time | **23.4% lower** for Fixed PPO than Classical feedback |
| Severe Turning speed intervention | **100% completion** for both PPO policies at scale 0.25 |

The held-out task seeds were not used for training or the training-period evaluation set. There is one training run per PPO configuration, so the task-seed count is not a count of independent training replications.

## System Architecture

```mermaid
flowchart LR
    subgraph ENV["Simulation environment"]
        MODEL["2D unicycle kinematics<br/>(x, y, theta) and (v, omega)"]
        GAINS["Mobility response<br/>k_v, k_omega"]
        MODEL --> GAINS
    end

    subgraph CTRL["Controllers and learning"]
        CLASSICAL["Classical proportional<br/>feedback"]
        FIXED["Fixed PPO<br/>Stable-Baselines3 / CPU"]
        RANDOM["Randomized PPO<br/>Uniform gains in [0.5, 1.0]"]
    end

    subgraph EVAL["Held-out evaluation"]
        SEEDS["100 task seeds x 10 scenarios"]
        METRICS["Success, time, error, path,<br/>reward and paired outcomes"]
    end

    subgraph DIAG["Mechanism diagnosis"]
        GEOMETRY["Initial geometry and<br/>heading-error dynamics"]
        TRACES["Representative<br/>step traces"]
        INTERVENTION["Forward-speed<br/>transformation"]
    end

    GAINS -->|"observation and reward"| CLASSICAL
    GAINS -->|"observation and reward"| FIXED
    GAINS -->|"observation and reward"| RANDOM
    CLASSICAL -->|"continuous action"| MODEL
    FIXED -->|"continuous action"| MODEL
    RANDOM -->|"continuous action"| MODEL
    CLASSICAL -->|"deterministic inference"| SEEDS
    FIXED -->|"accepted checkpoint"| SEEDS
    RANDOM -->|"accepted checkpoint"| SEEDS
    SEEDS --> METRICS
    METRICS --> GEOMETRY
    METRICS --> TRACES
    GEOMETRY --> INTERVENTION
    INTERVENTION -.->|"same policies and tasks"| SEEDS
```

The physical command mapping is

```text
u_v = (a_v + 1) / 2
v_cmd = u_v * v_max
omega_cmd = a_omega * omega_max
v_actual = k_v * v_cmd
omega_actual = k_omega * omega_cmd
```

The model uses explicit Euler integration with the old heading, a 0.1 s step, a 0.15 m goal tolerance, and a 300-step horizon. The policy observes normalized goal distance and the sine and cosine of heading error; it does not receive the response gains directly.

## Key Experimental Results

![Overall held-out success for Classical feedback, Fixed PPO, and Randomized PPO](assets/portfolio_success_overview.png)

*Figure 1. Overall success across all ten final mobility scenarios. Each controller is evaluated on 1,000 held-out episodes. Values are read directly from `results/P2.08A_summary.csv`.*

| Controller | Overall success | Ideal success | Ideal mean successful time |
|---|---:|---:|---:|
| Classical feedback | **80.1%** | 100/100 | 4.539 s |
| Fixed PPO | **72.4%** | 100/100 | 3.476 s |
| Randomized PPO | **70.6%** | 100/100 | 3.501 s |

Fixed PPO reduced nominal successful-episode time by approximately 23.4%. Both PPO policies completed all 100 ideal tasks. Classical feedback retained higher aggregate reliability because it achieved 100% success in both reduced and severe turning conditions.

### Domain Randomization result

The tested domain-randomization configuration did not improve paired success:

| Pair outcome | Tasks |
|---|---:|
| Both success | 706 |
| Both failure | 276 |
| Fixed PPO only | 18 |
| Randomized PPO only | 0 |

This negative result is limited to the implemented uniform support `[0.5, 1.0]^2`, the 102,400-step budget, the selected PPO configuration, and one training seed per policy. It should not be generalized to all Domain Randomization designs.

### Severe Turning

Severe Turning was the principal bottleneck among non-extreme mobility scenarios. Classical feedback achieved **100%**, Fixed PPO **23%**, and Randomized PPO **21%** success. All learned-policy successes in this scenario occurred with initial absolute heading error below 60 degrees. Severe Drive and Severe Both remained at 100% success for all controllers.

<details>
<summary><strong>Full eight-panel held-out validation figure</strong></summary>

![Final held-out validation figure](results/P2.08A_final_validation.png)

*The panels show scenario success with Wilson 95% intervals, pooled descriptive domain success, conditional successful time, mean final error over all episodes, paired time and path differences, paired outcome counts, and historical versus held-out success. Successful time excludes failed tasks. Domain pools share task seeds.*

</details>

Complete scenario tables, confidence intervals, and paired metrics are in the [final scientific report](docs/P2.08_final_scientific_analysis.md).

## Failure Mechanism and Speed Intervention

For local continuous geometry with positive goal distance, the heading error `alpha` satisfies

$$
\dot\alpha=\frac{v_{\mathrm{actual}}}{d}\sin\alpha-\omega_{\mathrm{actual}},
$$

away from the `[-pi, pi)` branch discontinuity. The expression is a continuous-time diagnostic, not an exact finite difference for the discrete Euler simulator. Large heading error together with limited turning response can therefore increase heading-error magnitude while forward motion continues.

For fixed nonzero commands and nonzero actual motion, the proportional turning-radius relation is

$$
R\propto\frac{k_v}{k_\omega}\left|\frac{v_{\mathrm{cmd}}}{\omega_{\mathrm{cmd}}}\right|.
$$

The ratio is evaluated under the same commands and mathematical conditions. It is not a unique failure predictor: policy commands, initial geometry, task duration, and state-dependent feedback also matter.

### Controlled forward-speed mapping

The intervention scales the normalized non-negative speed, not the raw `a_v` value directly:

$$
u_v=\frac{a_v+1}{2},\qquad
u_v'=s u_v,\qquad
a_v'=s a_v+s-1.
$$

The angular-action component is passed through without scaling at that evaluation, `a_omega' = a_omega`. This preserves the pointwise angular-action mapping. Network weights and the deterministic inference rule remain unchanged, but scaling forward motion changes later states, so later angular-action values and the complete angular-command sequence may differ across scales.

![Severe Turning success under the controlled forward-speed intervention](assets/portfolio_speed_intervention.png)

*Figure 2. Success on the same 100 held-out Severe Turning tasks for scales 1.0, 0.5, and 0.25. Fixed PPO rises from 23% to 87% to 100%; Randomized PPO rises from 21% to 84% to 100%. Values are aggregated directly from `results/P2.08B_intervention.csv`.*

At scale 0.25, the effective forward response becomes `0.25 k_v`, producing `(k_v, k_omega)=(0.25, 0.25)`, equivalent to Severe Both under the linear gain model. This experiment is a fixed diagnostic transformation on tasks already used in final evaluation. It does not establish online adaptation, gain estimation, retraining, or independent generalization of a new policy.

<details>
<summary><strong>Full eight-panel failure and physical-boundary analysis</strong></summary>

![Failure mechanism and physical-boundary diagnostics](results/P2.08B_failure_analysis.png)

*The panels show failure outcomes, finite positive response ratios, initial-heading bins, representative trajectories, time-domain commands, heading-error diagnostics, speed-intervention outcomes, and the geometrically reachable No Turning case at seed 20002. The finite-ratio panel omits zero and infinite endpoints.*

</details>

## Quick Start

The validated runtime is Windows AMD64 with CPython 3.13.17, CPU-only PyTorch 2.16.0, and the pinned packages in `requirements.txt`. The repository does not depend on the parent MoonLab workspace. A fresh project-local `.venv` and dependency resolution were exercised during final review; the complete public-index download was not completed because external network throughput was insufficient. The exact scope is recorded in the engineering acceptance report.

Clone the public repository and create a project-local environment:

```powershell
git clone https://github.com/zhenzhanghe/moonlab-rover-learndrive.git
cd moonlab-rover-learndrive

py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Run the complete regression suite and a lightweight CPU demo:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_*.py" -v

$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe -B demo_ppo_core.py
Remove-Item Env:MPLBACKEND
```

The quick demo prints the clipped PPO Actor Loss and GAE example and regenerates `results/P2.05_ppo_core_demo.png`.

## Reproducibility

The accepted checkpoints reproduce final evaluation without retraining:

```powershell
$env:MPLBACKEND = "Agg"

.\.venv\Scripts\python.exe -B evaluate_final_validation.py
.\.venv\Scripts\python.exe -B demo_final_validation.py
.\.venv\Scripts\python.exe -B analyze_failures.py
.\.venv\Scripts\python.exe -B demo_failure_analysis.py

Remove-Item Env:MPLBACKEND
```

Generate the two README figures from the accepted CSV files:

```powershell
.\.venv\Scripts\python.exe -B visualize_portfolio.py
```

Evaluation and visualization scripts overwrite generated outputs in `results/` or `assets/`. Run them in a copied repository when the archived evidence must remain unchanged. Full training is much longer and replaces checkpoint files; it is not required for accepted evaluation.

The final regression suite contains **187 tests**. The complete test command, environment versions, isolated reproduction results, checkpoint hashes, and fresh-environment installation audit are recorded in the [engineering acceptance report](docs/P2_ENGINEERING_ACCEPTANCE_REPORT.md).

## Scientific Report and Artifacts

The complete methodology, equations, results, limitations, and reproducibility record are available in:

- [Final Scientific Analysis](docs/P2.08_final_scientific_analysis.md)
- [Engineering Acceptance Report](docs/P2_ENGINEERING_ACCEPTANCE_REPORT.md)
- [Image Credits and Usage Notes](assets/IMAGE_CREDITS.md)

Core accepted artifacts:

| Artifact | Content |
|---|---|
| [P2.08A_episodes.csv](results/P2.08A_episodes.csv) | 3,000 final held-out episode records |
| [P2.08A_summary.csv](results/P2.08A_summary.csv) | Scenario and controller summaries |
| [P2.08A_paired.csv](results/P2.08A_paired.csv) | 1,000 Fixed/Randomized pairs |
| [P2.08B_failure_summary.csv](results/P2.08B_failure_summary.csv) | Failure and boundary outcomes |
| [P2.08B_step_diagnostics.csv](results/P2.08B_step_diagnostics.csv) | 1,899 representative step records |
| [P2.08B_intervention.csv](results/P2.08B_intervention.csv) | 600 controlled speed-intervention episodes |
| [checkpoints/](checkpoints/) | Two accepted Stable-Baselines3 PPO artifacts |

<details>
<summary><strong>Repository map</strong></summary>

```text
.
|-- LICENSE             MIT License
|-- assets/             Banner, image credits, and CSV-derived portfolio figures
|-- checkpoints/        Two accepted PPO model artifacts
|-- docs/               Scientific report and engineering audits
|-- results/            Accepted CSV records and scientific figures
|-- tests/              187-test regression suite
|-- kinematics.py       Planar state transitions
|-- controller.py       Classical feedback control
|-- rover_env.py        Gymnasium rover environment
|-- randomized_env.py   Mobility-response wrapper
|-- train_ppo.py        Fixed PPO training workflow
|-- train_randomized_ppo.py
|-- evaluate_*.py       Robustness and final validation
|-- analyze_failures.py Failure mechanism and intervention
|-- compose_portfolio_banner.py  Publication banner composition
`-- visualize_portfolio.py README figure generation
```

</details>

## Research Scope and Future Directions

The results apply to one simplified two-dimensional kinematic simulator with ten configured mobility scenarios. They do not establish cross-training-seed stability across the continuous gain space, autonomous gain estimation, wheel-soil dynamics, localization uncertainty, or physical lunar performance.

Constructive next studies include multi-seed PPO training, continuous gain-space evaluation, risk-sensitive randomization objectives, online mobility-response estimation, adaptive speed regulation, hybrid feedback and learned control, and higher-fidelity dynamics after the planar benchmark is stable.

## MoonLab Series

| Project | Research focus |
|---|---|
| [MoonLab Rover 101](https://github.com/zhenzhanghe/moonlab-rover-101) | Python, grid motion, obstacle and boundary validation, trajectory visualization |
| [MoonLab Lunar Rover SafeRoute](https://github.com/zhenzhanghe/moonlab-rover-saferoute) | BFS, Dijkstra, A*, synthetic risk maps, benchmark statistics |
| **MoonLab-LearnDrive** | Continuous control, PPO, Domain Randomization, held-out evaluation, failure diagnosis, intervention |

## Author

Created by **Zhenzhang (Forrest) He** as part of the MoonLab robotics research portfolio.

## License

This project is licensed under the [MIT License](LICENSE). The illustrative NASA source photograph remains subject to the usage notes in [assets/IMAGE_CREDITS.md](assets/IMAGE_CREDITS.md).
