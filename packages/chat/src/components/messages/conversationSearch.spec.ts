import { Tools } from 'librechat-data-provider';
import type { TAttachment, TMessage } from 'librechat-data-provider';
import { buildConversationSearchResults } from './conversationSearch';

/**
 * Conversation-wide citation map contract (Option B cross-turn resolution).
 * Stamped ordinals key the map directly; legacy attachments fall back to
 * cumulative content-order counting that mirrors the server's prior-call count.
 */

const localize = (key: string) => key;

const fileAttachment = (toolCallId: string, fileId: string, turnIndex?: number): TAttachment =>
  ({
    type: Tools.file_search,
    toolCallId,
    [Tools.file_search]: {
      sources: [{ fileId, fileName: `${fileId}.pdf`, content: 'x', relevance: 0.6, pages: [] }],
      ...(turnIndex != null ? { turnIndex } : {}),
    },
  }) as unknown as TAttachment;

const toolCallPart = (id: string) =>
  ({ type: 'tool_call', tool_call: { id, name: Tools.file_search, args: '{}' } }) as unknown;

const message = (messageId: string, attachments: TAttachment[], content?: unknown[]): TMessage =>
  ({ messageId, attachments, content }) as unknown as TMessage;

describe('buildConversationSearchResults', () => {
  it('returns an empty map without messages', () => {
    expect(buildConversationSearchResults([], localize)).toEqual({});
  });

  it('keys entries by server-stamped ordinals and resolves cross-turn references', () => {
    const messages = [
      message(
        'm1',
        [fileAttachment('call-a', 'file-a', 0), fileAttachment('call-b', 'file-b', 1)],
        [toolCallPart('call-a'), toolCallPart('call-b')],
      ),
      message('m2', [fileAttachment('call-c', 'file-c', 2)], [toolCallPart('call-c')]),
    ];
    const map = buildConversationSearchResults(messages, localize);
    expect(Object.keys(map).sort()).toEqual(['0', '1', '2']);
    // a marker in m2 citing turn0file0 (copied from m1's anchors) resolves to m1's call
    expect(map['0']?.references?.[0]).toMatchObject({ fileId: 'file-a' });
    expect(map['2']?.references?.[0]).toMatchObject({ fileId: 'file-c' });
  });

  it('accumulates legacy unstamped messages cumulatively in content order', () => {
    const messages = [
      // attachments persisted reversed vs content order; content order must win
      message(
        'm1',
        [fileAttachment('call-b', 'file-b'), fileAttachment('call-a', 'file-a')],
        [toolCallPart('call-a'), toolCallPart('call-b')],
      ),
      message('m2', [fileAttachment('call-c', 'file-c')], [toolCallPart('call-c')]),
    ];
    const map = buildConversationSearchResults(messages, localize);
    expect(Object.keys(map).sort()).toEqual(['0', '1', '2']);
    expect(map['0']?.references?.[0]).toMatchObject({ fileId: 'file-a' });
    expect(map['1']?.references?.[0]).toMatchObject({ fileId: 'file-b' });
    expect(map['2']?.references?.[0]).toMatchObject({ fileId: 'file-c' });
  });

  it('stays consistent across the deploy boundary (legacy prefix + stamped suffix)', () => {
    const messages = [
      message(
        'm1',
        [fileAttachment('call-a', 'file-a'), fileAttachment('call-b', 'file-b')],
        [toolCallPart('call-a'), toolCallPart('call-b')],
      ),
      // server counted the 2 prior calls, so the new call is stamped turnIndex 2
      message('m2', [fileAttachment('call-c', 'file-c', 2)], [toolCallPart('call-c')]),
    ];
    const map = buildConversationSearchResults(messages, localize);
    expect(Object.keys(map).sort()).toEqual(['0', '1', '2']);
    expect(map['2']?.references?.[0]).toMatchObject({ fileId: 'file-c' });
  });
});
