import { createContext, useContext } from 'react';
import type { SearchResultData } from 'librechat-data-provider';
import type { Context } from 'react';

/**
 * Conversation-wide citation resolution map (turn ordinal → search results), provided
 * by MessagesView so markers in a follow-up message can resolve earlier messages'
 * file_search calls. Null outside a conversation view (share, search result) — those
 * surfaces keep per-message resolution only.
 */
export const ConversationSearchContext: Context<{ [key: string]: SearchResultData } | null> =
  createContext<{ [key: string]: SearchResultData } | null>(null);

export function useConversationSearchResults(): { [key: string]: SearchResultData } | null {
  return useContext(ConversationSearchContext);
}
