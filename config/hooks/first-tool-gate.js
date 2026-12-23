/**
 * First-tool gate: pauses the first tool call of every agent run for human
 * approval. Subsequent tool calls in the same run pass through (the static
 * policy's `mode: bypass` auto-approves them).
 *
 * Loaded via `endpoints.agents.toolApproval.hooks` in librechat.yaml.
 * The default export is a builder: (options) => ToolApprovalHookFactory.
 *
 * State is a process-local Set of runIds. It does not survive restarts —
 * acceptable because the gate is per-run (each chat message = one run) and
 * a restart mid-run would lose the run anyway.
 *
 * Safety valve: when the Set exceeds MAX_TRACKED_RUNS entries it is cleared.
 * RunIds from cleared entries would be re-gated on their next tool call —
 * a false positive, never a false negative (the gate fails closed).
 */

const MAX_TRACKED_RUNS = 10000;
const gatedRuns = new Set();

module.exports = (options) => {
  const reason =
    (options && typeof options.reason === 'string' && options.reason) ||
    'Review and approve before the agent uses tools.';

  return (_context) => {
    return async (input) => {
      const { runId } = input;
      if (!runId) return {};

      if (gatedRuns.has(runId)) {
        return {}; // Already gated this run — abstain, fall through to static policy.
      }

      if (gatedRuns.size >= MAX_TRACKED_RUNS) {
        gatedRuns.clear();
      }
      gatedRuns.add(runId);

      return {
        decision: 'ask',
        reason,
        allowedDecisions: ['approve', 'reject'],
      };
    };
  };
};
