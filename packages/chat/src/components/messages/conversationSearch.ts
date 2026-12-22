import { Tools } from 'librechat-data-provider';
import type { SearchResultData, TMessage } from 'librechat-data-provider';
import type { CitationLocalize } from './useSearchResultsByTurn';
import {
  assignFileSearchTurns,
  fileSearchAttachmentToSearchData,
  stampedFileSearchTurn,
} from './useSearchResultsByTurn';

/**
 * Builds the conversation-wide turn → search-results map that lets citation markers
 * in a follow-up message resolve earlier messages' file_search calls (cross-turn
 * citations, which per-message resolution silently dropped).
 *
 * Attachments persisted after the cross-turn fix carry the server-stamped
 * conversation-unique ordinal (artifact `turnIndex`), which keys the map directly —
 * the frontend never recounts call order for them, so it cannot diverge from the
 * anchors the model copied. Legacy attachments without a stamp fall back to
 * cumulative content-order counting across the walked messages, which mirrors the
 * server's prior-call count at the deploy boundary.
 *
 * Known limitation: in a legacy conversation where several messages each made
 * file_search calls, a cross-turn marker copied from a non-first message can bind
 * to the wrong call (per-message ordinals restarted each message before the fix).
 * Such conversations render in-message citations correctly via the local map.
 */
export function buildConversationSearchResults(
  messages: readonly TMessage[],
  localize: CitationLocalize,
): { [key: string]: SearchResultData } {
  const map: { [key: string]: SearchResultData } = {};
  let legacyBase = 0;
  for (const message of messages) {
    const attachments = (message.attachments ?? []).filter(
      (attachment) => attachment?.type === Tools.file_search && attachment[Tools.file_search],
    );
    if (attachments.length === 0) {
      continue;
    }
    const localTurns = assignFileSearchTurns(attachments, message.content);
    const anyStamped = attachments.some((attachment) => stampedFileSearchTurn(attachment) != null);
    attachments.forEach((attachment, index) => {
      const turn = stampedFileSearchTurn(attachment) ?? legacyBase + (localTurns[index] ?? index);
      map[turn.toString()] = fileSearchAttachmentToSearchData(attachment, turn, localize);
    });
    if (!anyStamped && localTurns.length > 0) {
      legacyBase += Math.max(...localTurns) + 1;
    }
  }
  return map;
}
