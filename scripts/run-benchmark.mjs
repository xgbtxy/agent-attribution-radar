#!/usr/bin/env node
/**
 * Reproducible Benchmark Runner for Agent Attribution Radar.
 * Trains strictly on seed=20261207 (300 sessions) and evaluates on unseen held-out
 * seed=99991 (500 sessions + adversarial_jitter), writing docs/data/benchmark.json
 * with anti-empty overwrite protection.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { evaluateBenchmark } from '../src/attribution.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const outPath = path.join(repoRoot, 'docs', 'data', 'benchmark.json');

const result = evaluateBenchmark({
  trainSeed: 20261207,
  trainCount: 300,
  testSeed: 99991,
  testCount: 500,
  adversarialJitter: true,
  jitterLevel: 0.25
});

// Anti-empty overwrite guard
if (
  !result ||
  !result.held_out_adversarial ||
  result.held_out_adversarial.sample_count !== 500 ||
  !Number.isFinite(result.held_out_adversarial.macro_f1) ||
  result.held_out_adversarial.macro_f1 <= 0
) {
  console.error('Benchmark sanity guard failed: refusing to overwrite docs/data/benchmark.json');
  process.exit(1);
}

const payload = JSON.stringify(result, null, 2) + '\n';
if (payload.length < 1000) {
  console.error('Benchmark payload unexpectedly small; aborting write.');
  process.exit(1);
}

fs.mkdirSync(path.dirname(outPath), { recursive: true });
const tmpPath = `${outPath}.tmp`;
fs.writeFileSync(tmpPath, payload, 'utf8');
fs.renameSync(tmpPath, outPath);

const adv = result.held_out_adversarial;
const ew = adv.rogue_early_warning;
console.log(
  JSON.stringify(
    {
      written: path.relative(repoRoot, outPath),
      train_seed: result.protocol.train_seed,
      test_seed: result.protocol.test_seed,
      held_out_macro_f1: adv.macro_f1,
      held_out_accuracy: adv.accuracy,
      clean_macro_f1: result.held_out_clean.macro_f1,
      rogue_recall: adv.per_class.ROGUE_INJECTED_AGENT.recall,
      rogue_prefix_5_rate: ew.detection_rate_prefix_5,
      rogue_mean_lead_time_steps: ew.mean_lead_time_steps,
      ece: adv.calibration.ece
    },
    null,
    2
  )
);
