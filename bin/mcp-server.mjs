#!/usr/bin/env node
/**
 * Zero-dependency MCP (Model Context Protocol) JSON-RPC 2.0 stdio server.
 * Supports both Content-Length framed messages and newline-delimited JSON-RPC,
 * enforcing a strict 2MB frame limit.
 *
 * Exposes 4 tools:
 *   1. attribute_session_trace
 *   2. detect_rogue_early_warning
 *   3. explain_attribution_features
 *   4. run_attribution_benchmark
 */

import {
  attributeSession,
  detectRogueEarlyWarning,
  explainAttributionFeatures,
  evaluateBenchmark
} from '../src/attribution.mjs';

export const MAX_FRAME_BYTES = 2 * 1024 * 1024; // 2 MiB hard frame ceiling
const SERVER_INFO = {
  name: 'agent-attribution-radar',
  version: '1.0.0'
};
const PROTOCOL_VERSION = '2024-11-05';

export const TOOLS = [
  {
    name: 'attribute_session_trace',
    description:
      'Classify an MCP JSON-RPC / HTTP telemetry session into 5 actor classes (HUMAN_INTERACTIVE, HUMAN_COPILOT, AUTONOMOUS_SINGLE_AGENT, COORDINATED_SWARM, ROGUE_INJECTED_AGENT) with probabilities, risk level, and exact linear SHAP attributions.',
    inputSchema: {
      type: 'object',
      properties: {
        session: {
          type: 'object',
          description: 'Session object with session_id and events[] array.'
        }
      },
      required: ['session']
    }
  },
  {
    name: 'detect_rogue_early_warning',
    description:
      'Run prefix-by-prefix early-warning detection across a session trace to identify rogue or prompt-injected agent behavior before session completion.',
    inputSchema: {
      type: 'object',
      properties: {
        session: {
          type: 'object',
          description: 'Session object with events[] array.'
        },
        threshold: {
          type: 'number',
          description: 'Alert probability threshold (default 0.42).'
        }
      },
      required: ['session']
    }
  },
  {
    name: 'explain_attribution_features',
    description:
      'Return ranked SHAP-style per-feature contributions and human-readable forensic rationale for both the predicted actor class and rogue risk.',
    inputSchema: {
      type: 'object',
      properties: {
        session: {
          type: 'object',
          description: 'Session object with events[] array.'
        }
      },
      required: ['session']
    }
  },
  {
    name: 'run_attribution_benchmark',
    description:
      'Execute the reproducible zero-leakage Train (seed=20261207) vs Unseen Held-Out Adversarial Test (seed=99991) attribution benchmark and return Macro-F1, confusion matrix, ECE, and rogue lead-time metrics.',
    inputSchema: {
      type: 'object',
      properties: {
        trainSeed: { type: 'integer', default: 20261207 },
        trainCount: { type: 'integer', default: 300 },
        testSeed: { type: 'integer', default: 99991 },
        testCount: { type: 'integer', default: 500 },
        adversarialJitter: { type: 'boolean', default: true },
        jitterLevel: { type: 'number', default: 0.25 }
      }
    }
  }
];

function jsonRpcResult(id, result) {
  return { jsonrpc: '2.0', id, result };
}

function jsonRpcError(id, code, message, data) {
  const err = { code, message };
  if (data !== undefined) err.data = data;
  return { jsonrpc: '2.0', id: id ?? null, error: err };
}

function safeInt(value, fallback, min, max) {
  if (value === undefined || value === null || value === '' || typeof value === 'boolean') {
    return fallback;
  }
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, Math.trunc(n)));
}

function safeFloat(value, fallback, min, max) {
  if (value === undefined || value === null || value === '' || typeof value === 'boolean') {
    return fallback;
  }
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

export function handleRequest(msg) {
  if (!msg || typeof msg !== 'object' || msg.jsonrpc !== '2.0' || typeof msg.method !== 'string') {
    return jsonRpcError(msg?.id ?? null, -32600, 'Invalid Request');
  }

  const { id, method, params } = msg;

  // Notifications require no response
  if (id === undefined || id === null) {
    if (method === 'notifications/initialized' || method.startsWith('notifications/')) {
      return null;
    }
  }

  if (method === 'initialize') {
    return jsonRpcResult(id, {
      protocolVersion: PROTOCOL_VERSION,
      capabilities: { tools: {} },
      serverInfo: SERVER_INFO
    });
  }

  if (method === 'ping') {
    return jsonRpcResult(id, {});
  }

  if (method === 'tools/list') {
    return jsonRpcResult(id, { tools: TOOLS });
  }

  if (method === 'tools/call') {
    const toolName = params?.name;
    const args = params?.arguments ?? {};
    try {
      let output;
      if (toolName === 'attribute_session_trace') {
        if (!args.session || typeof args.session !== 'object') {
          return jsonRpcError(id, -32602, 'Invalid params: session object is required');
        }
        output = attributeSession(args.session);
      } else if (toolName === 'detect_rogue_early_warning') {
        if (!args.session || typeof args.session !== 'object') {
          return jsonRpcError(id, -32602, 'Invalid params: session object is required');
        }
        const rawThresh = args.threshold;
        const parsedThreshold =
          rawThresh !== undefined &&
          rawThresh !== null &&
          rawThresh !== '' &&
          typeof rawThresh !== 'boolean' &&
          Number.isFinite(Number(rawThresh))
            ? Number(rawThresh)
            : undefined;
        output = detectRogueEarlyWarning(args.session, {
          threshold: parsedThreshold
        });
      } else if (toolName === 'explain_attribution_features') {
        if (!args.session || typeof args.session !== 'object') {
          return jsonRpcError(id, -32602, 'Invalid params: session object is required');
        }
        output = explainAttributionFeatures(args.session);
      } else if (toolName === 'run_attribution_benchmark') {
        const res = evaluateBenchmark({
          trainSeed: safeInt(args.trainSeed, 20261207, 1, 2147483647),
          trainCount: safeInt(args.trainCount, 300, 50, 1000),
          testSeed: safeInt(args.testSeed, 99991, 1, 2147483647),
          testCount: safeInt(args.testCount, 500, 50, 1000),
          adversarialJitter:
            typeof args.adversarialJitter === 'boolean' ? args.adversarialJitter : true,
          jitterLevel: safeFloat(args.jitterLevel, 0.25, 0, 1)
        });
        // Omit bulky preset_traces in MCP summary response to stay lean
        const { preset_traces: _omit, ...compact } = res;
        output = compact;
      } else {
        return jsonRpcError(id, -32601, `Unknown tool: ${String(toolName)}`);
      }

      return jsonRpcResult(id, {
        content: [{ type: 'text', text: JSON.stringify(output, null, 2) }],
        isError: false
      });
    } catch (err) {
      return jsonRpcError(id, -32603, err instanceof Error ? err.message : String(err));
    }
  }

  return jsonRpcError(id, -32601, `Method not found: ${method}`);
}

function sendFrame(obj, useContentLength) {
  if (!obj) return;
  const json = JSON.stringify(obj);
  if (useContentLength) {
    const byteLen = Buffer.byteLength(json, 'utf8');
    process.stdout.write(`Content-Length: ${byteLen}\r\n\r\n${json}`);
  } else {
    process.stdout.write(`${json}\n`);
  }
}

export function startStdioServer() {
  let buffer = Buffer.alloc(0);

  process.stdin.on('data', (chunk) => {
    buffer = Buffer.concat([buffer, chunk]);

    if (buffer.length > MAX_FRAME_BYTES + 4096) {
      sendFrame(jsonRpcError(null, -32000, `Frame exceeds ${MAX_FRAME_BYTES} byte limit`), false);
      buffer = Buffer.alloc(0);
      return;
    }

    while (buffer.length > 0) {
      // Trim leading whitespace/newlines for NDJSON mode
      const strPreview = buffer.subarray(0, Math.min(buffer.length, 64)).toString('utf8');
      if (/^Content-Length:/i.test(strPreview.trimStart())) {
        const headerEnd = buffer.indexOf('\r\n\r\n');
        if (headerEnd === -1) return;
        const headerText = buffer.subarray(0, headerEnd).toString('utf8');
        const match = headerText.match(/Content-Length:\s*(\d+)/i);
        if (!match) {
          sendFrame(jsonRpcError(null, -32700, 'Malformed Content-Length header'), true);
          buffer = Buffer.alloc(0);
          return;
        }
        const contentLength = Number.parseInt(match[1], 10);
        if (!Number.isFinite(contentLength) || contentLength > MAX_FRAME_BYTES) {
          sendFrame(
            jsonRpcError(null, -32000, `Frame exceeds ${MAX_FRAME_BYTES} byte limit`),
            true
          );
          buffer = Buffer.alloc(0);
          return;
        }
        const bodyStart = headerEnd + 4;
        if (buffer.length < bodyStart + contentLength) return;
        const body = buffer.subarray(bodyStart, bodyStart + contentLength).toString('utf8');
        buffer = buffer.subarray(bodyStart + contentLength);
        try {
          const msg = JSON.parse(body);
          const resp = handleRequest(msg);
          sendFrame(resp, true);
        } catch {
          sendFrame(jsonRpcError(null, -32700, 'Parse error'), true);
        }
      } else {
        const nlIdx = buffer.indexOf(0x0a);
        if (nlIdx === -1) return;
        if (nlIdx > MAX_FRAME_BYTES) {
          sendFrame(
            jsonRpcError(null, -32000, `Frame exceeds ${MAX_FRAME_BYTES} byte limit`),
            false
          );
          buffer = Buffer.alloc(0);
          return;
        }
        const line = buffer.subarray(0, nlIdx).toString('utf8').trim();
        buffer = buffer.subarray(nlIdx + 1);
        if (!line) continue;
        try {
          const msg = JSON.parse(line);
          const resp = handleRequest(msg);
          sendFrame(resp, false);
        } catch {
          sendFrame(jsonRpcError(null, -32700, 'Parse error'), false);
        }
      }
    }
  });
}

// Start server when executed directly
const isDirect =
  process.argv[1] &&
  import.meta.url.endsWith(process.argv[1].replace(/\\/g, '/').split('/').pop());
if (isDirect) {
  startStdioServer();
}
