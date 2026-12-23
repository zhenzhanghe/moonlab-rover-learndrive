# MoonLab-LearnDrive: Engineering Acceptance Report

> Project: MoonLab-LearnDrive  
> Release target: v1.0.0  
> Engineering status: **PASS WITH NOTES**

## 1. Scope and Acceptance Summary

This report records the final engineering verification of the completed MoonLab-LearnDrive simulation study. Acceptance covers the rover environment, controllers, PPO training artifacts, evaluation pipeline, scientific CSV records, figures, tests, standalone execution, and publication assets.

The final verification established:

- 187 of 187 regression tests passing.
- Dependency consistency verified with `pip check`.
- Both accepted checkpoints load and retain their recorded hashes.
- Final held-out evaluation, failure analysis, and figures can be regenerated without retraining.
- Regenerated accepted CSV and scientific PNG files match the archived artifacts byte for byte.
- The source tree operates independently of the parent MoonLab workspace.
- A complete dependency download in a brand-new virtual environment remains unverified because observed public-index throughput was approximately 25.5 kB/s.

No blocking engineering defect was found. The incomplete fresh-environment download is retained as a non-blocking verification note.

## 2. Validated Runtime

| Component | Verified state |
|---|---|
| Operating system | Windows 11 AMD64 |
| Python | 3.13.17 |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| Matplotlib | 3.11.2 |
| PyTorch | 2.16.0+cpu |
| Gymnasium | 1.4.0 |
| Stable-Baselines3 | 2.9.2 |
| CUDA | Not installed; CPU-only workflow |
| `pip check` | `No broken requirements found.` |

The dependency versions are pinned in `requirements.txt`. The validated configuration is Windows with CPython 3.13. macOS, Linux, CUDA, and other Python versions were not executed as part of project acceptance.

## 3. Regression Tests

Final command:

```powershell
python -B -m unittest discover -s tests -p "test_*.py" -q
```

Final result:

```text
Ran 187 tests in 7.609s

OK
P2_TEST_EXIT=0
```

The test session includes one Gymnasium warning recommending that wrapper behavior be checked through the unwrapped environment. The warning is expected and does not indicate a failed assertion. The wrapper tests intentionally cover reset, seed, and option forwarding.

## 4. Reproducibility Verification

The project was copied to an isolated temporary directory and executed after changing into that copy. The following commands completed with exit code 0:

```powershell
python -B -m unittest discover -s tests -p "test_*.py" -q
python -B demo_ppo_core.py
python -B evaluate_final_validation.py
python -B demo_final_validation.py
python -B analyze_failures.py
python -B demo_failure_analysis.py
```

`MPLBACKEND=Agg` prevented GUI blocking. The quick demo and failure plot emit the expected non-interactive Matplotlib warning from `plt.show()` after saving their files.

The regenerated P2.05 PNG, all eight P2.08 CSV files, and both P2.08 PNG files matched the accepted originals byte for byte.

The code resolves data and model paths relative to `__file__`. Runtime execution does not depend on the parent MoonLab workspace.

## 5. Fresh Virtual-Environment Attempt

A temporary project copy was used to create a new project-local environment:

```powershell
py -3.13 -m venv .venv
```

The environment was created successfully with CPython 3.13.17 and pip 26.2.2. Pip resolved the pinned requirements from PyPI and the official PyTorch CPU index. The complete download did not finish because observed network throughput was approximately 25.5 kB/s. The 12.6 MB NumPy wheel alone required approximately 7 minutes 48 seconds.

Because installation did not complete:

- fresh-environment `pip check` was not available;
- fresh-environment tests and demos were not run;
- no claim is made that installation from scratch has been fully verified.

The dependency resolver reported no version conflict before the download was stopped. The limitation is external download performance rather than a demonstrated incompatibility.

## 6. Checkpoints and Scientific Artifact Integrity

### Accepted checkpoints

| Checkpoint | Training timesteps | SHA-256 |
|---|---:|---|
| `checkpoints/P2.06_ppo_fixed` | 102,400 | `51A174D5B60EDE7F98A05F3E4FE975434E5CD4077459C5BF3D2D9AAEAA4D5B7A` |
| `checkpoints/P2.07B_ppo_randomized.zip` | 102,400 | `08BB49414D6844BCAAD805868E25E0361A5D62837093E98322FED68E3AA714B3` |

### Accepted scientific artifacts

```text
P2.08A_episodes.csv
2C636AABC5F71BD33971D6C86EA24C9DFB01408B75F976F79CF260C2D2DB8446

P2.08A_summary.csv
309FD8B1D29CF5FB283BBBAE4EFC27620F60C8184B65C55AFE3BF941B8B3950E

P2.08A_paired.csv
02D31F37B0E3DDAEF9CC06121F003B26D19BBE2510C303F12D688002205020F5

P2.08A_domain_summary.csv
66FA1B256D3383BB86C03F29C376A33B29DBD9B924EDAC24B38BF44EB7961174

P2.08A_final_validation.png
F7F80FC34BF0A7FD27A0FF9B7B8E49A80CC6FD7853F2B8599CC18B89085518A9

P2.08B_failure_summary.csv
CA10C2104F35F75778D75A82BD8733B52AAE674D7C6ECAE91CA3AD364175E586

P2.08B_initial_geometry.csv
07A2DD0DDBCCEE292D6AF6C515A9D41C94FA62F9F29025FE9AE1BF14E0C9CE20

P2.08B_step_diagnostics.csv
B37140F6306B13105A63E2134950ED85A54DEAE61B9A26A38DD910B6415FFEB9

P2.08B_intervention.csv
4EE70600715945FC980D54CDA02CB80772A0510BFC4CD2A02C1E004CE0A3EE88

P2.08B_failure_analysis.png
30AE1BF1177F864BDB962C3FFAD8A072845E2A3F01266264B1199A6FD8933A9D
```

The accepted P2.05 core demo PNG is:

```text
3D8225391B8F869B0FE441A15A35D5E4F8B3F1BD429807E7969982A53A7483BB
```

## 7. Scientific and Presentation Consistency

The final documentation retains these verified conditions:

- one training seed for each PPO configuration;
- 100 held-out task seeds, not 100 independent training runs;
- successful-episode time is conditional on success;
- domain pools share task seeds and remain descriptive;
- Wilson intervals condition on the fixed evaluated policy;
- Domain Randomization did not improve paired success in the tested configuration;
- Severe Turning is the principal bottleneck among non-extreme mobility conditions;
- the controlled speed transformation scales normalized non-negative forward speed, not raw `a_v` directly;
- the intervention preserves the pointwise angular-action mapping, not the complete angular-command sequence;
- the speed intervention is not online estimation, retraining, or autonomous adaptation;
- the simulator is a simplified two-dimensional kinematic model and is not a physical lunar validation.

The image-credit record distinguishes the illustrative NASA Apollo 15 background photograph from project results and from the project's MIT-licensed original work.

## 8. Final Status

MoonLab-LearnDrive is scientifically completed and satisfies the engineering acceptance requirements for release v1.0.0.

- Scientific study: **COMPLETED**
- Engineering acceptance: **PASS WITH NOTES**
- Remaining verification note: complete dependency download in a brand-new environment was not observed under the available network connection.
