/**
 * @jest-environment jsdom
 */
import { Tools } from 'librechat-data-provider';
import { renderHook } from '@testing-library/react';
import type { TAttachment } from 'librechat-data-provider';
import { assignFileSearchTurns, useSearchResultsByTurn } from './useSearchResultsByTurn';

jest.mock('@librechat/client', () => ({
  useLocalize: () => (key: string) => key,
}));

/**
 * Turn-assignment contract for file_search attachments.
 *
 * The server stamps each call's anchors with its content-order ordinal
 * (packages/api/src/files/rag/search.ts), so the frontend must assign attachment
 * turns in message content order — matched via toolCallId — not in persisted
 * attachment array order (parallel calls can persist in completion order; the
 * Assignment H capture shows exactly that reversal).
 */

const fileAttachment = (toolCallId: string, fileId: string): TAttachment =>
  ({
    type: Tools.file_search,
    toolCallId,
    [Tools.file_search]: {
      sources: [{ fileId, fileName: `${fileId}.pdf`, content: 'x', relevance: 0.6, pages: [] }],
    },
  }) as unknown as TAttachment;

const toolCallPart = (id: string, name = Tools.file_search) =>
  ({ type: 'tool_call', tool_call: { id, name, args: '{}' } }) as unknown;

describe('assignFileSearchTurns', () => {
  it('keeps array order when no content parts are provided (legacy fallback)', () => {
    const attachments = [fileAttachment('call-b', 'docx'), fileAttachment('call-a', 'pdf')];
    expect(assignFileSearchTurns(attachments)).toEqual([0, 1]);
  });

  it('assigns turns in message content order, matched via toolCallId', () => {
    // H-capture shape: content order is [call-a (invoice), call-b (termination)],
    // but attachments persisted reversed: [call-b, call-a].
    const contentParts = [toolCallPart('call-a'), toolCallPart('call-b')];
    const attachments = [fileAttachment('call-b', 'docx'), fileAttachment('call-a', 'pdf')];
    // call-b's attachment is the SECOND call in content -> turn 1; call-a's -> turn 0.
    expect(assignFileSearchTurns(attachments, contentParts)).toEqual([1, 0]);
  });

  it('falls back after the content ordinals for attachments without a matching call', () => {
    const contentParts = [toolCallPart('call-a')];
    const attachments = [fileAttachment('call-a', 'pdf'), fileAttachment('call-orphan', 'docx')];
    expect(assignFileSearchTurns(attachments, contentParts)).toEqual([0, 1]);
  });

  it('ignores non-file-search attachments and non-file tool calls', () => {
    const webAttachment = {
      type: Tools.web_search,
      [Tools.web_search]: { turn: 3, organic: [] },
    } as unknown as TAttachment;
    const contentParts = [toolCallPart('call-web', Tools.web_search), toolCallPart('call-a')];
    const attachments = [webAttachment, fileAttachment('call-a', 'pdf')];
    expect(assignFileSearchTurns(attachments, contentParts)).toEqual([0]);
  });

  it('deduplicates repeated content parts with the same call id', () => {
    const contentParts = [toolCallPart('call-a'), toolCallPart('call-a'), toolCallPart('call-b')];
    const attachments = [fileAttachment('call-b', 'docx'), fileAttachment('call-a', 'pdf')];
    expect(assignFileSearchTurns(attachments, contentParts)).toEqual([1, 0]);
  });
});


describe('useSearchResultsByTurn stamped ordinals', () => {
  const stampedAttachment = (toolCallId: string, fileId: string, turnIndex: number): TAttachment =>
    ({
      type: Tools.file_search,
      toolCallId,
      [Tools.file_search]: {
        sources: [{ fileId, fileName: `${fileId}.pdf`, content: 'x', relevance: 0.6, pages: [] }],
        turnIndex,
      },
    }) as unknown as TAttachment;

  it('keys entries by the server-stamped turnIndex, falling back to content order unstamped', () => {
    const attachments = [
      fileAttachment('call-a', 'pdf'),
      stampedAttachment('call-b', 'docx', 7),
    ];
    const contentParts = [toolCallPart('call-a'), toolCallPart('call-b')];
    const { result } = renderHook(() => useSearchResultsByTurn(attachments, contentParts));
    expect(Object.keys(result.current).sort()).toEqual(['0', '7']);
    expect(result.current['0']?.references?.[0]).toMatchObject({ fileId: 'pdf' });
    expect(result.current['7']?.references?.[0]).toMatchObject({ fileId: 'docx' });
  });
});

describe('fileSearchAttachmentToSearchData snippet contract', () => {
  it('maps snippet from the cited content, never a duplicate of the pages row', async () => {
    const { fileSearchAttachmentToSearchData } = await import('./useSearchResultsByTurn');
    const localize = (key: string) => key;
    const attachment = {
      type: Tools.file_search,
      [Tools.file_search]: {
        sources: [
          {
            fileId: 'f1',
            fileName: 'contract.pdf',
            content: 'Section 4.7: pay within thirty-seven (37) days.',
            relevance: 0.9,
            pages: [2],
            pageRelevance: { 2: 0.9 },
          },
        ],
      },
    } as unknown as TAttachment;

    const data = fileSearchAttachmentToSearchData(attachment, 0, localize as never);
    const ref = data.references?.[0] as unknown as { snippet: string; pages: number[] };

    // The hovercard renders a dedicated pages row AND the snippet paragraph;
    // snippet must be the cited passage, not a second "Pages: 2" string.
    expect(ref.snippet).toBe('Section 4.7: pay within thirty-seven (37) days.');
    expect(ref.snippet).not.toContain('com_file_pages');
    expect(ref.pages).toEqual([2]);
  });

  it('yields an empty snippet when the source carries no content (legacy payload)', async () => {
    const { fileSearchAttachmentToSearchData } = await import('./useSearchResultsByTurn');
    const localize = (key: string) => key;
    const attachment = {
      type: Tools.file_search,
      [Tools.file_search]: {
        sources: [{ fileId: 'f2', fileName: 'legacy.pdf', pages: [1] }],
      },
    } as unknown as TAttachment;

    const data = fileSearchAttachmentToSearchData(attachment, 0, localize as never);
    const ref = data.references?.[0] as unknown as { snippet: string; pages: number[] };
    expect(ref.snippet).toBe('');
    expect(ref.pages).toEqual([1]);
  });
});
