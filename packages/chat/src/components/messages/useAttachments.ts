import { useMemo } from 'react';
import type { SearchResultData } from 'librechat-data-provider';
import type { TAttachment } from 'librechat-data-provider';
import { useConversationSearchResults } from '../../react/messages/conversationSearchContext';
import { useSearchResultsByTurn } from './useSearchResultsByTurn';
import { useMessagesHost } from '../../react/messages/host';
import { mergeAttachments } from '../../core/attachments';

export default function useAttachments({
  messageId,
  attachments,
  content,
}: {
  messageId?: string;
  attachments?: TAttachment[];
  /** Message content parts; file_search citation turns follow tool-call content order. */
  content?: readonly unknown[];
}): { attachments: TAttachment[]; searchResults: { [key: string]: SearchResultData } } {
  const streamed = useMessagesHost().useStreamedAttachments(messageId ?? '');
  const messageAttachments = useMemo<TAttachment[]>(
    () => mergeAttachments(attachments, streamed),
    [attachments, streamed],
  );

  const localSearchResults = useSearchResultsByTurn(messageAttachments, content);
  const conversationSearchResults = useConversationSearchResults();
  const searchResults = useMemo(() => {
    if (conversationSearchResults == null) {
      return localSearchResults;
    }
    // Local entries win: they cover in-flight streamed attachments and preserve
    // legacy per-message ordinals for the message being rendered; the conversation
    // map contributes earlier messages' calls for cross-turn markers.
    return { ...conversationSearchResults, ...localSearchResults };
  }, [conversationSearchResults, localSearchResults]);

  return {
    attachments: messageAttachments,
    searchResults,
  };
}
