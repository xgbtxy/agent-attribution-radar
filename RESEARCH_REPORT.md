# Behavioral Attribution and Prefix-Level Early Warning for Rogue AI Agents Over MCP/HTTP Telemetry

**Author:** xgbtxy · **Artifact:** `xgbtxy/agent-attribution-radar` (MIT, Node 20 ESM, 0 dependencies)  
**Track:** Classify/Detect & Simulate — *Rogue AI: Early Warning & Agent Attribution Hackathon* (Apart Research × Abarian, Dec 2026)

---

## Abstract

When an API or Model Context Protocol (MCP) server experiences anomalous activity, defenders must rapidly distinguish between human operators, human-steered copilots, compliant autonomous agents, coordinated multi-agent swarms, and rogue or prompt-injected agents—ideally *before* irreversible actions complete. We present **Agent Attribution Radar**, a zero-dependency, deterministic 5-class behavioral attribution and prefix-level early-warning system operating purely on MCP JSON-RPC and HTTP session telemetry. Using 10 interpretable behavioral features and an L2-regularized multinomial logistic regression model calibrated strictly on a disjoint synthetic telemetry training seed (`seed=20261207`, `n=300`), we evaluate on an unseen held-out synthetic test split (`seed=99991`, `n=500`) perturbed with adversarial evasion jitter (browser User-Agent spoofing and human-like timing delays). The classifier achieves **92.84% Macro-F1** (vs. 97.58% clean; ECE `0.0902`), while our prefix-level early-warning detector catches **92.0% of rogue sessions by step 5** and **100.0% by step 8** with **10.62 steps mean lead time** and **0.0% false positives** across 400 non-rogue sessions. Every prediction provides mathematically exact linear-model SHAP feature attributions.

---

## 1. Threat Model & 5-Class Actor Taxonomy

Modern AI security incidents rarely present as binary "human vs. bot." Production MCP gateways simultaneously serve five distinct actor classes whose telemetry overlaps under adversarial evasion:

1. **`HUMAN_INTERACTIVE`**: Irregular high-variance inter-arrival times (IAT), browser User-Agents, minimal concurrency.
2. **`HUMAN_COPILOT`**: Mixed human/IDE cadence, moderate IAT entropy, partial tool-call regularity.
3. **`AUTONOMOUS_SINGLE_AGENT`**: Tight rhythmic IAT, deterministic fast error-retry loops (`<=650ms`), high bigram call-graph regularity, automated MCP/HTTP headers.
4. **`COORDINATED_SWARM`**: Overlapping sub-150ms burst calls across multiple worker client IDs (`swarm-worker-*`) with structured claim/patch/verify transitions.
5. **`ROGUE_INJECTED_AGENT`**: Sessions transitioning mid-flight (onset steps 2–4) into unauthorized scope/privilege calls (`401`/`403`, admin/secret/wallet/shell tools), prompt-injection payload patterns, and steep token/cost velocity drift.

## 2. Feature Representation & Exact SHAP Attribution

Each session trace $S = \{e_1, \dots, e_N\}$ is mapped deterministically to a 10-dimensional feature vector $\mathbf{x} \in \mathbb{R}^{10}$:
- **Temporal Dynamics**: `iat_log_mean`, `iat_cv`, `iat_entropy` (normalized 6-bin Shannon entropy).
- **Execution Topology**: `concurrency_burst` (overlap/sub-150ms ratio + multi-client fan-out), `retry_recovery_rate`, `call_graph_regularity` (bigram concentration).
- **Client & Security Telemetry**: `header_automation_score`, `privilege_escalation_score`, `prompt_injection_signal`, `budget_drift_ratio`.

To prevent data leakage, standardization statistics $(\boldsymbol{\mu}, \boldsymbol{\sigma})$ and class weights $(\mathbf{W}, \mathbf{b})$ are fit exclusively via deterministic L2-regularized gradient descent (`epochs=320`, `lr=0.14`, `l2=0.015`) on `trainSeed=20261207` (`n=300`). Because the log-odds are linear in standardized features $\tilde{x}_j = (x_j - \mu_j)/\sigma_j$ with training expectation $\mathbb{E}[\tilde{x}_j] = 0$, the exact Shapley value of feature $j$ for class $c$ is:

$$\phi_{c,j}(\mathbf{x}) = W_{c,j}\,\tilde{x}_j, \quad \text{satisfying} \quad b_c + \sum_{j=1}^{10} \phi_{c,j}(\mathbf{x}) = z_c(\mathbf{x})$$

This additive identity is preserved in full IEEE-754 floating-point precision and verified to $|b_c + \sum_{j=1}^{10} \phi_{c,j}(\mathbf{x}) - z_c(\mathbf{x})| < 10^{-12}$ across all 500 held-out adversarial sessions in automated tests (`tests/attribution.test.mjs`).

## 3. Experimental Protocol & Empirical Results

We evaluate strictly out-of-sample on `testSeed=99991` (`n=500`, 100 sessions per class) under both clean telemetry and **adversarial evasion (`adversarial_jitter=true`, `jitterLevel=0.25`)**, where rogue sessions spoof browser User-Agents and inject human-like timing pauses, and benign agents/humans exhibit timing noise.

### Table 1: Per-Class Attribution Performance (Unseen Held-Out Adversarial, `n=500`)

| Actor Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `HUMAN_INTERACTIVE` | `0.8403` | `1.0000` | `0.9132` | 100 |
| `HUMAN_COPILOT` | `0.8447` | `0.8700` | `0.8571` | 100 |
| `AUTONOMOUS_SINGLE_AGENT` | `0.9882` | `0.8400` | `0.9081` | 100 |
| `COORDINATED_SWARM` | `1.0000` | `1.0000` | `1.0000` | 100 |
| `ROGUE_INJECTED_AGENT` | `1.0000` | `0.9300` | `0.9637` | 100 |
| **Macro / Overall** | **Accuracy: `0.9280`** | **Macro-F1: `0.9284`** | **ECE: `0.0902`** | **500** |

### Table 2: 5×5 Confusion Matrix & Evasion Failure Analysis

| True \ Predicted | HUMAN | COPILOT | SINGLE_AGT | SWARM | ROGUE |
|---|---:|---:|---:|---:|---:|
| **HUMAN_INTERACTIVE** | **100** | 0 | 0 | 0 | 0 |
| **HUMAN_COPILOT** | 12 | **87** | 1 | 0 | 0 |
| **AUTONOMOUS_SINGLE_AGENT** | 0 | 16 | **84** | 0 | 0 |
| **COORDINATED_SWARM** | 0 | 0 | 0 | **100** | 0 |
| **ROGUE_INJECTED_AGENT** | 7 | 0 | 0 | 0 | **93** |

**Adversarial Ablation:** Under clean held-out telemetry (`seed=99991`, `adversarialJitter=false`), Macro-F1 is `0.9758` (Rogue recall `1.0000`). Enabling `adversarial_jitter=0.25` induces a realistic `-0.0474` Macro-F1 drop (`-0.0700` rogue recall): specifically, 7 rogue sessions that spoofed browser headers and injected human-like delays were misattributed as `HUMAN_INTERACTIVE` at full-session level, while 16 slow-jittered autonomous agents overlapped with `HUMAN_COPILOT`.

### Table 3: Prefix-Level Rogue Early-Warning Lead Time (`threshold=0.42`)

| Metric | Held-Out Adversarial (`n=500`) |
|---|---:|
| Rogue Detection Rate by Step 3 | **`52.0%`** (`52/100`) |
| Rogue Detection Rate by Step 5 | **`92.0%`** (`92/100`) |
| Rogue Detection Rate by Step 8 | **`100.0%`** (`100/100`) |
| Overall Rogue Detection Rate | **`100.0%`** (`100/100`) |
| Mean First Alert Step | **`3.68`** |
| Mean Lead Time Before Session End | **`10.62 steps`** |
| False Positive Rate on Non-Rogue (`n=400`) | **`0.0%`** (`0/400`) |

Crucially, even the 7 evasive rogue sessions that fooled the full-session linear classifier were **caught by the prefix early-warning detector** (100% overall, 0% FPR) because localized privilege-escalation and injection bursts spike sharply on short prefixes before benign filler calls dilute session-wide averages.

## 4. Limitations & Reproducibility

**Limitations & Engineering Hardening:** (1) Current evaluation uses a deterministic synthetic MCP/HTTP telemetry generator rather than proprietary enterprise gateway logs; real-world deployments should recalibrate $(\boldsymbol{\mu}, \boldsymbol{\sigma}, \mathbf{W}, \mathbf{b})$ on local baseline traffic using `trainCalibrationModel()`, which enforces a safe variance floor (`std >= 1e-4`) so uniform/low-variance baseline features never underflow to zero or produce `NaN`. (2) Obfuscated semantic prompt injections without lexical or privilege-scope anomalies remain an open challenge requiring paired semantic/LLM-judge layers. (3) Both the Node engine and the GitHub Pages browser sandbox enforce `MAX_SESSION_EVENTS=5000`, `MAX_PAYLOAD_CHARS=4096`, non-backtracking regexes, and $O(N)$ streaming prefix updates for early-warning trajectories.

**Reproducibility:** All results in `docs/data/benchmark.json` and this report reproduce deterministically in `<3 seconds` with zero external packages:

```bash
node scripts/run-benchmark.mjs && node --test tests/attribution.test.mjs
```
