import { useMemo } from 'react';
import { Tools } from 'librechat-data-provider';
import { useLocalize } from '@librechat/client';
import type { TAttachment, SearchResultData, ResultReference } from 'librechat-data-provider';
import type { useLocalize as useLocalizeType } from '@librechat/client';

interface FileSource {
  fileId: string;
  fileName: string;
  pages?: number[];
  relevance?: number;
  pageRelevance?: Record<string, number>;
  metadata?: unknown;
}

/** A file reference carries the file's own fields next to the link fields a citation reads. */
type FileReference = ResultReference & {
  snippet: string;
  fileId: string;
  fileName: string;
  pages: number[];
  pageRelevance: Record<string, number>;
  metadata?: unknown;
};

/**
 * The `file_search` attachment is typed as {@link SearchResultData} in the
 * shared schema, but at runtime the agent file-search tool emits a
 * `{ sources: FileSource[] }` payload. Read the sources defensively.
 */
type FileSearchAttachmentData = SearchResultData & { sources?: FileSource[] };

function getFileSearchSources(data: FileSearchAttachmentData): FileSource[] {
  return Array.isArray(data.sources) ? data.sources : [];
}

/** Localize signature shared by the per-message hook and the conversation map builder. */
export type CitationLocalize = ReturnType<typeof useLocalizeType>;

/**
 * The conversation-unique turn ordinal the server stamped into the tool artifact
 * (packages/api search.ts). Present on attachments persisted/emitted after the
 * cross-turn citation fix; absent on legacy attachments.
 */
export function stampedFileSearchTurn(attachment: TAttachment): number | undefined {
  const data = attachment?.[Tools.file_search] as { turnIndex?: unknown } | undefined;
  return typeof data?.turnIndex === 'number' ? data.turnIndex : undefined;
}

/** Converts one file_search attachment to SearchResultData keyed by its turn ordinal. */
export function fileSearchAttachmentToSearchData(
  attachment: TAttachment,
  turn: number,
  localize: CitationLocalize,
): SearchResultData {
  const sources = getFileSearchSources(attachment[Tools.file_search] as FileSearchAttachmentData);
  return {
    turn,
    organic: [],
    topStories: [],
    images: [],
    references: sources.map(
      (source): FileReference => ({
        title: source.fileName || localize('com_file_unknown'),
        link: `#file-${source.fileId}`,
        attribution: source.fileName || localize('com_file_unknown'),
        snippet:
          source.pages && source.pages.length > 0
            ? localize('com_file_pages', { pages: source.pages.join(', ') })
            : '',
        type: 'file',
        fileId: source.fileId,
        fileName: source.fileName,
        pages: source.pages || [],
        pageRelevance: source.pageRelevance || {},
        metadata: source.metadata,
      }),
    ),
  };
}

/**
 * Assigns each file_search attachment its citation turn ordinal, aligned by index
 * with the file_search attachments in `attachments`.
 *
 * Turns follow the tool-call order in the message content, matched via toolCallId:
 * the server stamps each call's anchors with that same content-order ordinal
 * (packages/api/src/files/rag/search.ts), and persisted attachment order can differ
 * from call order (parallel calls persist in completion order). Attachments without
 * a matching content part (legacy messages, share views) fall back to array order
 * after the content ordinals.
 */
export function assignFileSearchTurns(
  attachments: readonly TAttachment[],
  contentParts?: readonly unknown[],
): number[] {
  const ordinalByCallId = new Map<string, number>();
  if (contentParts != null) {
    let ordinal = 0;
    for (const part of contentParts) {
      const record = part as { type?: string; tool_call?: { id?: string; name?: string } } | null;
      const toolCall = record?.tool_call;
      if (
        record?.type === 'tool_call' &&
        toolCall?.name === Tools.file_search &&
        typeof toolCall.id === 'string' &&
        !ordinalByCallId.has(toolCall.id)
      ) {
        ordinalByCallId.set(toolCall.id, ordinal++);
      }
    }
  }

  const turns: number[] = [];
  let fallbackTurn = ordinalByCallId.size;
  for (const attachment of attachments) {
    if (attachment?.type !== Tools.file_search || !attachment[Tools.file_search]) {
      continue;
    }
    const toolCallId = (attachment as { toolCallId?: string }).toolCallId;
    const ordinal = toolCallId != null ? ordinalByCallId.get(toolCallId) : undefined;
    turns.push(ordinal ?? fallbackTurn++);
  }
  return turns;
}

/**
 * Hook that creates a map of turn numbers to SearchResultData from web search and agent file search attachments
 * @param attachments Array of attachment metadata
 * @returns A map of turn numbers to their corresponding search result data
 */
export function useSearchResultsByTurn(
  attachments?: TAttachment[],
  contentParts?: readonly unknown[],
): {
  [key: string]: SearchResultData;
} {
  const localize = useLocalize();
  const searchResultsByTurn = useMemo(() => {
    const turnMap: { [key: string]: SearchResultData } = {};
    const fileTurns = assignFileSearchTurns(attachments ?? [], contentParts);
    let fileTurnIndex = 0;

    attachments?.forEach((attachment) => {
      // Handle web search attachments (existing functionality)
      if (attachment.type === Tools.web_search && attachment[Tools.web_search]) {
        const searchData = attachment[Tools.web_search];
        if (searchData && typeof searchData.turn === 'number') {
          turnMap[searchData.turn.toString()] = searchData;
        }
      }

      // Handle agent file search attachments (following web search pattern)
      if (attachment.type === Tools.file_search && attachment[Tools.file_search]) {
        const localTurn = fileTurns[fileTurnIndex++] ?? 0;
        // The server-stamped conversation-unique ordinal wins; message content-order
        // assignment remains the fallback for legacy attachments without a stamp.
        const turn = stampedFileSearchTurn(attachment) ?? localTurn;
        turnMap[turn.toString()] = fileSearchAttachmentToSearchData(attachment, turn, localize);
      }
    });

    return turnMap;
  }, [attachments, contentParts, localize]);

  return searchResultsByTurn;
}
