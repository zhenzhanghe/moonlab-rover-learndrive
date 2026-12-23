<p align="center">
  <img src="assets/moonlab_learndrive_banner.png" alt="MoonLab-LearnDrive banner with the project title and an illustrative NASA Apollo 15 Lunar Roving Vehicle photograph" width="100%">
</p>

# MoonLab-LearnDrive

### Learning-Based Adaptive Mobility Control for Lunar Rovers

<p align="center">
  <img alt="Python 3.13.17" src="https://img.shields.io/badge/Python-3.13.17-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch 2.16.0 CPU" src="https://img.shields.io/badge/PyTorch-2.16.0%2Bcpu-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="Gymnasium 1.4.0" src="https://img.shields.io/static/v1?label=Gymnasium&amp;message=1.4.0&amp;color=4C6B8A">
  <img alt="PPO with domain randomization" src="https://img.shields.io/badge/PPO-Domain%20Randomization-1F4E79">
  <img alt="MIT License" src="https://img.shields.io/badge/License-MIT-2E7D32">
</p>

<p align="center">
  <a href="#project-overview">Overview</a> |
  <a href="#research-highlights">Research highlights</a> |
  <a href="#system-architecture">Architecture</a> |
  <a href="#results-four-research-questions">Results</a> |
  <a href="#quick-start">Quick start</a> |
  <a href="#reproducibility">Reproducibility</a> |
  <a href="#moonlab-research-journey">Research journey</a> |
  <a href="#long-term-research-vision">Research vision</a> |
  <a href="#scientific-report-and-artifacts">Report</a>
</p>

## Project Overview

MoonLab-LearnDrive investigates rover mobility robustness through classical feedback control, reinforcement learning, domain randomization, and controlled kinematic interventions in a two-dimensional simulation environment.

The study compares classical proportional feedback with fixed-condition PPO and domain-randomized PPO across nominal, reduced, severe, and boundary mobility responses. It combines a 3,000-episode held-out benchmark, paired policy outcomes, heading-error dynamics, representative step diagnostics, and a controlled forward-speed intervention.

The central result is a measured trade-off between efficiency and reliability. Fixed PPO reached the nominal goal faster than classical feedback, while classical feedback retained higher aggregate success under turning degradation. The tested Domain Randomization configuration did not improve paired success, and kinematic analysis identified turning-authority imbalance as a principal bottleneck together with a concrete intervention that recovered completion on the evaluated tasks.

### Research Questions

1. Which controller is more reliable under mobility degradation?
2. Why do learned controllers fail under severe turning degradation?
3. Can a controlled speed intervention mitigate the failure?
4. Did domain randomization improve robustness in this experiment?

## Research Highlights

| Measure | Verified result |
|---|---:|
| Controllers | **3**: Classical feedback, Fixed PPO, Randomized PPO |
| Mobility scenarios | **10** fixed gain-response conditions |
| Training budget | **102,400** CPU timesteps per PPO model |
| Final held-out evaluation | **3,000 episodes** over task seeds 20000 to 20099 |
| Paired PPO comparison | **1,000** Fixed/Randomized tasks |
| Regression coverage | **187 passing tests** |
| Nominal successful-episode time | **23.4% lower** for Fixed PPO than Classical feedback |
| Severe Turning speed intervention | **100% completion** for both PPO policies at scale 0.25 |

## System Architecture

```mermaid
flowchart LR
    MODEL["Environment: 2D unicycle<br/>(x, y, theta) and (v, omega)"]
    GAINS["Environment: mobility response<br/>k_v, k_omega"]
    CLASSICAL["Controller: classical proportional feedback"]
    FIXED["Learning policy: fixed PPO<br/>Stable-Baselines3 / CPU"]
    RANDOM["Learning policy: randomized PPO<br/>Uniform gains in [0.5, 1.0]"]
    SEEDS["Evaluation: 100 task seeds x 10 scenarios"]
    METRICS["Evaluation: success, time, error, path,<br/>reward and paired outcomes"]
    GEOMETRY["Diagnosis: initial geometry and<br/>heading-error dynamics"]
    TRACES["Diagnosis: representative step traces"]
    INTERVENTION["Diagnosis: inference-time speed scaling"]

    MODEL --> GAINS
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

The physical command mapping is:

```text
u_v = (a_v + 1) / 2
v_cmd = u_v * v_max
omega_cmd = a_omega * omega_max
v_actual = k_v * v_cmd
omega_actual = k_omega * omega_cmd
```

The environment uses explicit Euler integration with the old heading, a 0.1 s step, a 0.15 m goal tolerance, and a 300-step horizon. The policy observes normalized goal distance and the sine and cosine of heading error; mobility gains are applied only through the environment.

## Results: Four Research Questions

### 1. Which controller is more reliable under mobility degradation?

![Robustness benchmark for Classical feedback, Fixed PPO, and Randomized PPO](assets/portfolio_robustness_benchmark.png)

*Figure 1. Robustness benchmark derived from `results/P2.08A_summary.csv`. Overall rates aggregate ten scenarios and 100 task seeds per scenario, giving 1,000 episodes per controller. Turning-focused scenario bars use 100 tasks per condition and show Wilson 95% intervals.*

| Controller | Overall success | Ideal success | Ideal mean successful time |
|---|---:|---:|---:|
| Classical feedback | **80.1%** | 100/100 | 4.539 s |
| Fixed PPO | **72.4%** | 100/100 | 3.476 s |
| Randomized PPO | **70.6%** | 100/100 | 3.501 s |

Fixed PPO reduced nominal successful time by approximately 23.4%. Classical feedback achieved the highest aggregate success because it completed every final Reduced Turning and Severe Turning task. The turning-focused panel separates a nominal computational cost for the learned policy from a reliability advantage for immediate heading-error feedback under limited turning response.

### 2. Why do learned controllers fail under severe turning degradation?

![Severe Turning trajectory, heading error, and control commands for representative seed 20000](assets/portfolio_failure_mechanism.png)

*Figure 2. Representative Severe Turning diagnostics for held-out seed 20000, derived from `results/P2.08B_step_diagnostics.csv`. Classical feedback succeeds, Fixed PPO times out, and Randomized PPO leaves the workspace. The four panels align trajectory, absolute heading error, forward command, and turning command for the same pre-step transitions. This seed illustrates the diagnosed mechanism and is not a universal failure trace.*

For local continuous geometry with positive goal distance, heading error follows

$$
\dot\alpha=
\frac{v_{\mathrm{actual}}}{d}\sin\alpha-\omega_{\mathrm{actual}},
$$

away from the angle-wrap discontinuity. Under fixed nonzero commands and nonzero actual motion, turning radius scales as

$$
R\propto
\frac{k_v}{k_\omega}
\left|\frac{v_{\mathrm{cmd}}}{\omega_{\mathrm{cmd}}}\right|.
$$

Severe Turning preserves full forward response while reducing turning response to 0.25, expanding the commanded turning radius and limiting the policy's ability to reduce large heading errors. Across the final tasks, all learned-policy successes in Severe Turning occurred with initial absolute heading error below 60 degrees. The response ratio is an explanatory factor together with initial geometry, policy commands, task duration, and state-dependent feedback.

### 3. Can a controlled speed intervention mitigate the failure?

![Severe Turning success under inference-time forward-speed scaling](assets/portfolio_speed_intervention.png)

*Figure 3. Inference-time forward-speed scaling on the same 100 held-out Severe Turning tasks, aggregated from `results/P2.08B_intervention.csv`. Fixed PPO rises from 23% to 87% to 100%; Randomized PPO rises from 21% to 84% to 100%. Network weights and training data remain unchanged.*

The intervention scales the normalized non-negative speed, not the raw action value:

$$
u_v=\frac{a_v+1}{2},\qquad
u_v'=s u_v,\qquad
a_v'=s a_v+s-1.
$$

At each policy evaluation, the angular-action component is passed through unchanged, `a_omega' = a_omega`. Because scaled forward motion changes later states, later angular actions and the complete angular-command sequence can differ. At scale 0.25, the effective responses become `(0.25 k_v, k_omega) = (0.25, 0.25)`, equivalent to Severe Both under the linear gain model. The experiment demonstrates a diagnostic control mechanism on the evaluated task set; it does not retrain the policy or implement autonomous adaptation.

### 4. Did domain randomization improve robustness in this experiment?

![Paired Fixed and Randomized PPO outcome matrix](assets/portfolio_paired_evaluation.png)

*Figure 4. Mutually exclusive outcomes for 1,000 paired final evaluation tasks, derived from `results/P2.08A_paired.csv`: 706 both-success, 18 Fixed-only success, 0 Randomized-only success, and 276 both-failure tasks.*

The tested Domain Randomization configuration produced no paired success-rate improvement. Fixed PPO succeeded alone in 18 tasks, while Randomized PPO produced no task that Fixed PPO failed. Its overall rate was 70.6% compared with 72.4% for Fixed PPO. This negative result applies to the implemented uniform training support `[0.5, 1.0]^2`, the 102,400-step budget, the selected PPO configuration, and one training seed per policy.

### Full Scientific Figures

<details>
<summary><strong>Held-out validation: complete eight-panel analysis</strong></summary>

![Final held-out validation figure](results/P2.08A_final_validation.png)

*Scenario and domain success, conditional successful time, final error over all episodes, paired time and path differences, paired outcomes, and historical versus held-out comparison. Successful time excludes failed tasks; domain pools share task seeds.*

</details>

<details>
<summary><strong>Failure diagnosis: complete eight-panel analysis</strong></summary>

![Failure mechanism and physical-boundary diagnostics](results/P2.08B_failure_analysis.png)

*Failure outcomes, finite positive response ratios, initial-heading bins, representative trajectories, commands, heading-error diagnostics, speed-intervention outcomes, and the geometrically reachable No Turning case at seed 20002.*

</details>

## Quick Start

The validated runtime is Windows AMD64 with CPython 3.13.17, CPU-only PyTorch 2.16.0, and the pinned packages in `requirements.txt`. The repository operates independently of the parent MoonLab workspace. A fresh project-local `.venv` and dependency resolution were exercised during acceptance; the complete public-index download was limited by external network throughput. Scope details are recorded in the engineering acceptance report.

```powershell
git clone https://github.com/zhenzhanghe/moonlab-rover-learndrive.git
cd moonlab-rover-learndrive

py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check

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

Generate the four focused README figures from accepted CSV records:

```powershell
.\.venv\Scripts\python.exe -B visualize_portfolio.py
```

Evaluation and visualization scripts overwrite generated outputs in `results/` or `assets/`. Run them in a copied repository when the archived evidence must remain unchanged. Full training is longer and replaces checkpoint files; it is not required for accepted evaluation.

The final regression suite contains **187 tests**. Environment versions, standalone reproduction, checkpoint hashes, and the fresh-environment audit are recorded in the [engineering acceptance report](docs/P2_ENGINEERING_ACCEPTANCE_REPORT.md).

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
|-- docs/               Scientific report and engineering acceptance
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
|-- compose_research_vision.py   Research vision graphic generation
`-- visualize_portfolio.py README figure generation
```

</details>

## Research Scope and Future Directions

The benchmark uses a simplified two-dimensional kinematic simulator with ten configured mobility scenarios. The 100 held-out evaluation seeds measure new task geometries; each PPO configuration has one training seed, so the study does not estimate training-seed variance. Wilson intervals condition on the evaluated policy, domain pools share task seeds, and successful time is conditional on success.

The speed intervention is a controlled inference-time transformation on tasks already used in final evaluation. It is not online gain estimation, autonomous adaptation, or independent generalization of a new policy. The simulator does not model wheel-soil dynamics, localization uncertainty, actuator delay, or physical lunar hardware.

The benchmark provides a controlled setting for studying interactions among feedback, learned control, mobility-response shifts, and mechanism-guided regulation. Useful extensions include multi-seed PPO training, continuous gain-space evaluation, risk-sensitive randomization objectives, online mobility-response estimation, adaptive velocity regulation, hybrid feedback and learned control, and higher-fidelity dynamics once the planar benchmark is established.

## MoonLab Research Journey

**From foundational robotics to robot learning and robust control**

![MoonLab Research Journey roadmap connecting foundational grid simulation, risk-aware autonomous navigation, and robot learning for robust rover control](assets/moonlab_research_journey.png)

*Completed research progression built from the accepted P0 grid result, P1 path-planning comparison, and P2 robustness benchmark.*

MoonLab developed as a progressive research sequence. **P0: MoonLab Rover 101** established grid-based motion modeling, simulation, obstacle and boundary validation, and trajectory visualization. **P1: MoonLab Lunar Rover SafeRoute** extended these foundations to autonomous graph search with BFS, Dijkstra, and A*, risk-aware route costs, and comparative multi-map evaluation. **P2: MoonLab-LearnDrive** moves to continuous rover control, comparing classical feedback with fixed and domain-randomized PPO, evaluating robustness through held-out experiments, diagnosing severe turning degradation, and testing a controlled inference-time speed intervention.

The three repositories remain independent studies. Each records a distinct completed layer of motion modeling, navigation planning, and learning-enabled control. Together they provide methodological foundations for the long-term research vision described below.

**Completed projects**

- [P0: MoonLab Rover 101](https://github.com/zhenzhanghe/moonlab-rover-101): deterministic grid simulation, motion validation, and trajectory visualization.
- [P1: MoonLab Lunar Rover SafeRoute](https://github.com/zhenzhanghe/moonlab-rover-saferoute): risk-aware graph planning and comparative navigation benchmarks.
- [P2: MoonLab-LearnDrive](https://github.com/zhenzhanghe/moonlab-rover-learndrive): learning-based continuous control, robustness evaluation, failure diagnosis, and controlled intervention.

## Long-Term Research Vision

**Reliable Autonomous Robotics for Lunar Infrastructure and Space Exploration**

![MoonLab Research Vision framework connecting completed research foundations, reliable autonomous robotic systems, future research directions, and long-term lunar infrastructure and space exploration goals](assets/moonlab_research_vision.png)

*Conceptual research framework. Completed P0-P2 foundations support the unifying objective of Reliable Autonomous Robotic Systems. Space exploration robotics, autonomous construction, and multi-robot coordination are future research directions rather than existing validated systems.*

MoonLab's long-term research vision is to advance reliable autonomous robotic systems for lunar infrastructure development and space exploration. Building on completed foundations in motion modeling, autonomous navigation, robot learning, reinforcement learning, and robust control, this direction extends toward space exploration robotics, autonomous construction robotics, and swarm intelligence and multi-robot coordination.

The broader scientific ambition is to investigate how learning, planning, feedback control, robustness evaluation, systematic failure analysis, and collective intelligence can support reliable robotic operations in challenging extraterrestrial environments. This research direction aims to provide foundations for autonomous lunar construction, infrastructure development, and sustained space exploration. These themes describe future research aspirations rather than systems already developed or experimentally validated.

## Image Credits

The banner uses an adapted NASA/Marshall Space Flight Center Apollo 15 Lunar Roving Vehicle photograph, NASA Image Library ID `7022585`. Source, attribution, usage conditions, and modifications are documented in [IMAGE_CREDITS.md](assets/IMAGE_CREDITS.md).

## Author

Created by **Zhenzhang (Forrest) He** as part of the MoonLab robotics research portfolio.

## License

This project is licensed under the [MIT License](LICENSE). The NASA source photograph remains subject to the usage notes in [assets/IMAGE_CREDITS.md](assets/IMAGE_CREDITS.md).
