# Submission Packet — Rogue AI: Early Warning & Agent Attribution Hackathon (Apart Research × Abarian)

## Project Title
**Agent Attribution Radar: Zero-Dependency 5-Class Behavioral Attribution, Exact SHAP Forensics & Prefix-Level Rogue Early Warning**

## Track
- Primary: **Classify / Detect** (Forensic attribution & early-warning pipeline)
- Secondary: **Simulate** (Deterministic adversarial evasion telemetry benchmark)

## Links
- **GitHub Repository (MIT):** https://github.com/xgbtxy/agent-attribution-radar
- **Live Interactive Research Terminal (GitHub Pages):** https://xgbtxy.github.io/agent-attribution-radar/
- **Official MCP Registry (Live JSON):** https://registry.modelcontextprotocol.io/v0.1/servers?search=agent-attribution-radar
- **2-Page Research Report:** https://github.com/xgbtxy/agent-attribution-radar/blob/main/RESEARCH_REPORT.md
- **Benchmark Artifact (JSON):** https://xgbtxy.github.io/agent-attribution-radar/data/benchmark.json

## Concise Summary (Ready to Paste)
Agent Attribution Radar is a zero-dependency Node.js 20 ESM attribution and early-warning engine that classifies MCP JSON-RPC and HTTP API session traces into 5 actor classes (`HUMAN_INTERACTIVE`, `HUMAN_COPILOT`, `AUTONOMOUS_SINGLE_AGENT`, `COORDINATED_SWARM`, `ROGUE_INJECTED_AGENT`). It trains an L2-regularized multinomial logistic regression model strictly on a dedicated calibration seed (`seed=20261207`, `n=300`) and evaluates zero-leakage on an unseen held-out test split (`seed=99991`, `n=500`) perturbed with adversarial evasion jitter (browser User-Agent spoofing and timing delays).

**Verified Held-Out Results (`docs/data/benchmark.json`):**
- **Held-Out Adversarial Macro-F1:** `92.84%` (`0.9284`, vs. `97.58%` clean; Δ `-4.74pp`)
- **Rogue Attribution:** Precision `100.0%`, Recall `93.0%`, F1 `96.37%`
- **Prefix-Level Rogue Early Warning:** `52.0%` caught by step 3, **`92.0%` by step 5**, **`100.0%` by step 8** (`10.62` steps mean lead time; `0.0%` FPR across 400 non-rogue sessions)
- **Calibration:** 10-bin ECE `0.0902`, Brier score `0.0240`
- **Explainability:** Mathematically exact linear-model SHAP feature attributions (`|bias + sum(SHAP) - logit| < 1e-12` in IEEE-754 arithmetic, verified across all 500 held-out sessions by unit tests)
- **Deployment Ready:** Ships with a 4-tool zero-dependency stdio MCP server (`bin/mcp-server.mjs`, 2MB frame ceiling, strict numeric input validation), an $O(N)$ streaming early-warning engine (`MAX_SESSION_EVENTS=5000`, `MAX_PAYLOAD_CHARS=4096`, ReDoS-hardened), an interactive dark research terminal on GitHub Pages with full client-side parity, and `32/32` automated tests (`node --test`).

## 1-Command Verification
```bash
git clone https://github.com/xgbtxy/agent-attribution-radar.git && cd agent-attribution-radar && node scripts/run-benchmark.mjs && node --test tests/attribution.test.mjs
```
