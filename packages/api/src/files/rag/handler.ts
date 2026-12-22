import type { logger } from '@librechat/data-schemas';
import type { FileSearchResult, SearchOptions } from './search';
import { executeFileSearchQuery } from './search';

/**
 * File-search tool handler: stamps every call with its content-order turn ordinal so
 * citation anchors the model copies verbatim bind to the right attachment on the
 * frontend (which assigns attachment turns in message content order).
 *
 * Invocation order within one request equals the tool-call order in the message
 * content. The ordinal is keyed by toolCallId when the runtime provides it, so a
 * re-executed call (retry/resume) keeps its original ordinal instead of shifting
 * every later call's anchors.
 */

export interface FileSearchTurnTracker {
  next(toolCallId?: string): number;
}

export function createFileSearchTurnTracker(startAt = 0): FileSearchTurnTracker {
  const ordinalsByCallId = new Map<string, number>();
  let counter = startAt;
  return {
    next(toolCallId?: string): number {
      if (toolCallId != null) {
        const existing = ordinalsByCallId.get(toolCallId);
        if (existing !== undefined) {
          return existing;
        }
      }
      const ordinal = counter++;
      if (toolCallId != null) {
        ordinalsByCallId.set(toolCallId, ordinal);
      }
      return ordinal;
    },
  };
}

export interface ToolCallConfig {
  toolCall?: { id?: string };
}

/**
 * Reads the query and toolCallId from the shapes LangChain tools are invoked with:
 * the parsed structured input (`{ query }`) or the raw ToolCall object
 * (`{ id, name, args: { query } }`), with the id also read from the runnable config.
 */
export function parseFileSearchInvocation(
  input: unknown,
  config?: ToolCallConfig,
): { query: unknown; toolCallId?: string } {
  const configCallId = config?.toolCall?.id;
  if (input != null && typeof input === 'object' && !Array.isArray(input)) {
    const record = input as Record<string, unknown>;
    const args = record.args;
    if (typeof record.id === 'string' && args != null && typeof args === 'object') {
      return {
        query: (args as Record<string, unknown>).query,
        toolCallId: configCallId ?? record.id,
      };
    }
    return { query: record.query, toolCallId: configCallId };
  }
  return { query: undefined, toolCallId: configCallId };
}

export type FileSearchHandlerDeps = Omit<SearchOptions, 'query' | 'turnIndex'> & {
  /**
   * Ordinal the first call of this request starts at: the number of file_search
   * calls already persisted in the conversation, so anchors stay unique
   * conversation-wide and follow-up messages can resolve earlier turns' citations.
   * Ignored when a shared `tracker` is provided.
   */
  turnOffset?: number;
  /**
   * Shared per-request tracker. loadTools can run more than once per request
   * (graph construction + event-driven execution), and each run would otherwise
   * build a handler with its own counter — parallel calls then receive duplicate
   * ordinals (observed live: two distinct calls both anchored turn2). Callers
   * that can share state across instances must pass one tracker per request.
   */
  tracker?: FileSearchTurnTracker;
};

/**
 * Resolves the turn ordinal offset for one request. New conversations (missing or
 * 'new' conversationId) start at 0; follow-ups continue after the calls already
 * persisted in the thread. The count arrives injected so this module never reaches
 * for the database itself; a failed count propagates rather than silently restarting
 * ordinals at 0 (which would collide with earlier turns' anchors).
 */
export async function resolveFileSearchTurnOffset(options: {
  conversationId?: string;
  countPriorCalls: (conversationId: string) => Promise<number>;
}): Promise<number> {
  const id = options.conversationId;
  if (id == null || id === '' || id === 'new') {
    return 0;
  }
  return options.countPriorCalls(id);
}

/**
 * Builds the tool callback for one request. The returned function matches the
 * LangChain tool signature `(input, runManager?, config?)`; query validation stays
 * inside executeFileSearchQuery, which rejects non-string/empty queries.
 */
export function createFileSearchHandler(
  deps: FileSearchHandlerDeps,
): (input: unknown, runManager?: unknown, config?: ToolCallConfig) => Promise<FileSearchResult> {
  const { turnOffset, tracker: sharedTracker, ...searchDeps } = deps;
  const tracker = sharedTracker ?? createFileSearchTurnTracker(turnOffset ?? 0);
  return async (input: unknown, _runManager?: unknown, config?: ToolCallConfig) => {
    const { query, toolCallId } = parseFileSearchInvocation(input, config);
    return executeFileSearchQuery({
      ...searchDeps,
      // executeFileSearchQuery validates the query shape at runtime.
      query: query as string | undefined,
      turnIndex: tracker.next(toolCallId),
    });
  };
}
