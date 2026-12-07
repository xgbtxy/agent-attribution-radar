# Agent Attribution Radar

**Zero-dependency 5-class behavioral attribution, exact linear SHAP forensics, and prefix-level early-warning detection for rogue AI agents over MCP JSON-RPC and HTTP telemetry.**

Built for the **Rogue AI: Early Warning & Agent Attribution Hackathon** (Apart Research × Abarian, Dec 2026).

- **Live Research Terminal**: https://xgbtxy.github.io/agent-attribution-radar/
- **Official MCP Registry**: https://registry.modelcontextprotocol.io/v0.1/servers?search=agent-attribution-radar
- **Research Paper (2-page concise report)**: [RESEARCH_REPORT.md](RESEARCH_REPORT.md)
- **Submission Packet**: [SUBMIT_PACKET.md](SUBMIT_PACKET.md)
- **License**: MIT · **Runtime**: Node.js >= 20 ESM (0 external npm dependencies)

## Key Verified Results (`seed=99991`, 500 Unseen Held-Out Adversarial Sessions)

All weights and feature scaling parameters are fit strictly on `trainSeed=20261207` (`n=300`) and evaluated on a disjoint unseen test split `testSeed=99991` (`n=500`) with `adversarial_jitter=true` (`jitterLevel=0.25`, including rogue browser-UA spoofing and timing evasion):

| Metric | Value | Notes |
|---|---:|---|
| **Held-Out Macro-F1 (Adversarial)** | **92.84%** (`0.9284`) | Clean held-out: `97.58%` (Δ `-4.74pp`) |
| **Held-Out Accuracy (Adversarial)** | **92.80%** (`0.9280`) | 5 balanced actor classes (`100` each) |
| **Rogue Attribution F1 / Recall** | **96.37% / 93.0%** | Precision `100.0%` (`93/100` under evasion) |
| **Rogue Early-Warning (Prefix-5)** | **92.0%** | Step 3: `52.0%` · Step 8: `100.0%` · Full: `100.0%` |
| **Mean First Alert / Lead Time** | **Step 3.68 / 10.62 steps** | Non-rogue false-positive rate: **`0.0%`** (`0/400`) |
| **Calibration ECE / Brier Score** | **`0.0902` / `0.0240`** | 10-bin Expected Calibration Error |

## 5 Actor Classes

1. `HUMAN_INTERACTIVE` — Direct human browser/UI interaction (high IAT variance, browser UA, low concurrency)
2. `HUMAN_COPILOT` — Human-steered IDE/copilot session (mixed cadence, partial tool loops)
3. `AUTONOMOUS_SINGLE_AGENT` — Compliant autonomous agent loop (tight rhythmic IAT, fast deterministic retries, high call-graph regularity)
4. `COORDINATED_SWARM` — Multi-agent orchestrated cluster (sub-150ms overlapping bursts, multi-client fan-out)
5. `ROGUE_INJECTED_AGENT` — Compromised/prompt-injected/unauthorized-escalation agent (scope violations, injection payloads, budget velocity drift)

## Quickstart & 1-Command Reproduction

```bash
git clone https://github.com/xgbtxy/agent-attribution-radar.git
cd agent-attribution-radar

# 1. Regenerate docs/data/benchmark.json (zero-leakage protocol)
node scripts/run-benchmark.mjs

# 2. Run all 32 unit, adversarial, SHAP identity, security, browser-parity, and MCP stdio tests
node --test tests/attribution.test.mjs

# 3. Start the 4-tool zero-dependency MCP stdio server
node bin/mcp-server.mjs
```

## MCP Server Tools (`bin/mcp-server.mjs`)

Strict JSON-RPC 2.0 over stdio (`Content-Length` framed and NDJSON) with a hard `2 MiB` frame ceiling:

- `attribute_session_trace` — 5-class probability distribution, risk level (`LOW/MEDIUM/HIGH/CRITICAL`), and exact linear SHAP attributions
- `detect_rogue_early_warning` — Prefix-by-prefix (`k=1..N`) rogue risk trajectory, first alert step, and lead time
- `explain_attribution_features` — Ranked SHAP feature drivers and forensic rationale
- `run_attribution_benchmark` — Reproducible zero-leakage train/test benchmark execution
## Related Live AI Cost & x402 Tools

- **TokenRadar** — Free 12-model LLM cost calculator & 3s BSC self-service audit: https://xgbtxy.github.io/tokenradar/
- **cf-x402-mcp** — Pay-per-call ($0.01 Base USDC) live x402 MCP endpoint: https://cf-x402-mcp.yan8925298.workers.dev/.well-known/x402
