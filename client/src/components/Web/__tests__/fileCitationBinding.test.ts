import { Tools } from 'librechat-data-provider';
import { assignFileSearchTurns } from '@librechat/chat/components';
import type { TAttachment } from 'librechat-data-provider';
import { STANDALONE_PATTERN } from '~/utils/citations';

/**
 * End-to-end answer-to-source binding regression for native file citations.
 *
 * Chains the real pieces: server-emitted anchor text (fixed contract:
 * packages/api/src/files/rag/search.ts emits `turn<callOrdinal>file<index>`),
 * the real renderer pattern (client/src/utils/citations.ts), the real turn
 * assignment (packages/chat assignFileSearchTurns), and the real resolution
 * lookup (client/src/components/Web/Context.tsx: searchResults[turn].references[index]).
 *
 * The scenario mirrors the Assignment H capture: two file_search calls in one
 * answer whose attachments persisted in REVERSED order (parallel calls persist in
 * completion order). Pre-fix, a verbatim-copied marker from the first call bound
 * to the second call's attachment — a wrong-source citation.
 *
 * `BS` is one literal backslash (String.fromCharCode avoids escape ambiguity);
 * the literal marker form is `\ue202turnNfileM` (backslash + "ue202"), which the
 * tool instructions tell the model to copy verbatim.
 */
const BS = String.fromCharCode(92);
const marker = (anchor: string) => `${BS}ue202${anchor}`;

const fileAttachment = (toolCallId: string, sources: Array<{ fileId: string; fileName: string }>) =>
  ({
    type: Tools.file_search,
    toolCallId,
    [Tools.file_search]: {
      sources: sources.map((s) => ({
        fileId: s.fileId,
        fileName: s.fileName,
        content: 'clause text',
        relevance: 0.6,
        pages: [],
        pageRelevance: {},
      })),
    },
  }) as unknown as TAttachment;

const toolCallPart = (id: string) =>
  ({ type: 'tool_call', tool_call: { id, name: Tools.file_search, args: '{}' } }) as unknown;

/** Mirrors client/src/components/Web/Context.tsx useCitation resolution for files. */
function resolveFileCitation(
  searchResults: Record<string, { references: Array<{ fileId: string }> }>,
  markerText: string,
): string | undefined {
  STANDALONE_PATTERN.lastIndex = 0;
  const match = STANDALONE_PATTERN.exec(markerText);
  if (!match) return undefined;
  const turn = Number(match[1]);
  const refType = match[2] === 'file' ? 'references' : match[2]; // Context.tsx refTypeMap
  const index = Number(match[3]);
  return searchResults[turn]?.[refType]?.[index]?.fileId;
}

describe('native file citation answer-to-source binding', () => {
  const PDF = { fileId: 'file-pdf-4320f9be', fileName: 'invoice.pdf' };
  const DOCX = { fileId: 'file-docx-039645f9', fileName: 'terms.docx' };

  const buildSearchResults = () => {
    // Content order: call A (invoice query) first, call B (termination query) second.
    const contentParts = [toolCallPart('call-a'), toolCallPart('call-b')];
    // Persisted attachments REVERSED (H capture): call B's attachment first.
    const attachments = [
      fileAttachment('call-b', [DOCX, PDF]), // call B sources: DOCX then PDF
      fileAttachment('call-a', [PDF]), // call A sources: PDF
    ];
    const turns = assignFileSearchTurns(attachments, contentParts);
    const searchResults: Record<string, { references: Array<{ fileId: string }> }> = {};
    let i = 0;
    for (const attachment of attachments) {
      if (attachment.type !== Tools.file_search) continue;
      const turn = turns[i++];
      const sources = (attachment[Tools.file_search] as { sources: Array<{ fileId: string }> })
        .sources;
      searchResults[turn.toString()] = { references: sources };
    }
    return searchResults;
  };

  it('binds verbatim-copied markers to the source each anchor was emitted for', () => {
    const searchResults = buildSearchResults();
    // Fixed server contract: call A (ordinal 0) anchored its PDF as turn0file0;
    // call B (ordinal 1) anchored its DOCX as turn1file0 and PDF as turn1file1.
    const answer =
      `Invoice deadline per ${PDF.fileName}. ${marker('turn0file0')}\n` +
      `Notice period per ${DOCX.fileName}. ${marker('turn1file0')}`;

    // The invoice marker was emitted by call A FOR the PDF:
    expect(resolveFileCitation(searchResults, marker('turn0file0'))).toBe(PDF.fileId);
    // The termination marker was emitted by call B FOR the DOCX:
    expect(resolveFileCitation(searchResults, marker('turn1file0'))).toBe(DOCX.fileId);
    // Call B's second anchor (the PDF) also resolves to the PDF:
    expect(resolveFileCitation(searchResults, marker('turn1file1'))).toBe(PDF.fileId);
    // Sanity: the answer text itself parses into exactly two markers.
    const found = answer.match(new RegExp(STANDALONE_PATTERN.source, 'g')) ?? [];
    expect(found).toHaveLength(2);
  });

  it('preserves single-call binding (one call, one attachment, turn0)', () => {
    const contentParts = [toolCallPart('call-a')];
    const attachments = [fileAttachment('call-a', [PDF])];
    const turns = assignFileSearchTurns(attachments, contentParts);
    const searchResults = {
      [turns[0].toString()]: {
        references: (attachments[0][Tools.file_search] as { sources: Array<{ fileId: string }> })
          .sources,
      },
    };
    expect(resolveFileCitation(searchResults, marker('turn0file0'))).toBe(PDF.fileId);
  });

  it('does not resolve markers whose turn has no attachment', () => {
    const searchResults = buildSearchResults();
    expect(resolveFileCitation(searchResults, marker('turn7file0'))).toBeUndefined();
  });
});
