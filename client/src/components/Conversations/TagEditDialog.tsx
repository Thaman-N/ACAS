import { useState, useMemo, useRef, useCallback } from 'react';
import { X, Plus, Tag } from 'lucide-react';
import {
  OGDialog,
  OGDialogContent,
  OGDialogHeader,
  OGDialogTitle,
  Button,
  Input,
  Spinner,
} from '@librechat/client';
import type { TConversation } from 'librechat-data-provider';
import { useTagConversationMutation, useConversationTagMutation } from '~/data-provider/mutations';
import { useGetConversationTags } from '~/data-provider/tags';
import { useLocalize } from '~/hooks';
import { cn } from '~/utils';

type TagEditDialogProps = {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  conversation: TConversation;
  triggerRef?: React.RefObject<HTMLElement | null>;
};

export default function TagEditDialog({
  open,
  onOpenChange,
  conversation,
  triggerRef,
}: TagEditDialogProps) {
  const localize = useLocalize();
  const conversationId = conversation.conversationId ?? '';
  const currentTags = useMemo(() => conversation.tags ?? [], [conversation.tags]);

  const { data: allTags, isLoading: tagsLoading } = useGetConversationTags({
    enabled: open,
  });

  const tagConversation = useTagConversationMutation(conversationId);
  const createTag = useConversationTagMutation({ context: 'tag-edit-dialog' });

  const [newTagName, setNewTagName] = useState('');
  const [isCreating, setIsCreating] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const savingRef = useRef(false);

  const isBusy = () => savingRef.current || tagConversation.isLoading || createTag.isLoading;

  const availableTags = useMemo(() => {
    if (!allTags) return [];
    return allTags.map((t) => t.tag);
  }, [allTags]);

  const handleToggleTag = useCallback(
    (tag: string) => {
      if (isBusy()) return;
      savingRef.current = true;
      const nextTags = currentTags.includes(tag)
        ? currentTags.filter((t) => t !== tag)
        : [...currentTags, tag];
      tagConversation.mutate(
        { tags: nextTags, tag },
        {
          onSettled: () => {
            savingRef.current = false;
          },
        },
      );
    },
    [currentTags, tagConversation, isBusy],
  );

  const handleCreateTag = useCallback(() => {
    const name = newTagName.trim();
    if (!name || isBusy()) return;
    if (availableTags.includes(name)) {
      // Tag already exists — just toggle it on
      if (!currentTags.includes(name)) {
        handleToggleTag(name);
      }
      setNewTagName('');
      return;
    }
    setIsCreating(true);
    savingRef.current = true;
    createTag.mutate(
      { tag: name },
      {
        onSuccess: () => {
          // Auto-assign the newly created tag to this conversation
          const nextTags = [...currentTags, name];
          tagConversation.mutate(
            { tags: nextTags, tag: name },
            {
              onSettled: () => {
                savingRef.current = false;
                setIsCreating(false);
                setNewTagName('');
              },
            },
          );
        },
        onError: () => {
          savingRef.current = false;
          setIsCreating(false);
        },
      },
    );
  }, [newTagName, availableTags, currentTags, createTag, tagConversation, handleToggleTag, isBusy]);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        handleCreateTag();
      }
    },
    [handleCreateTag],
  );

  return (
    <OGDialog
      open={open}
      onOpenChange={(next) => {
        if (next || !isBusy()) {
          onOpenChange(next);
        }
      }}
      triggerRef={triggerRef}
    >
      <OGDialogContent
        className="w-11/12 max-w-md"
        showCloseButton={!isBusy()}
        onEscapeKeyDown={(e) => {
          if (isBusy()) e.preventDefault();
        }}
        onInteractOutside={(e) => {
          if (isBusy()) e.preventDefault();
        }}
      >
        <OGDialogHeader>
          <OGDialogTitle className="flex items-center gap-2">
            <Tag className="size-4" aria-hidden="true" />
            {localize('com_ui_tags')}
          </OGDialogTitle>
        </OGDialogHeader>

        <div className="flex flex-col gap-4 py-2">
          {/* Current tags on this conversation */}
          {currentTags.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {currentTags.map((tag) => (
                <span
                  key={tag}
                  className="bg-surface-secondary text-text-primary flex items-center gap-1 rounded-full px-2.5 py-1 text-xs"
                >
                  <span>{tag}</span>
                  <button
                    type="button"
                    onClick={() => handleToggleTag(tag)}
                    disabled={isBusy()}
                    className="hover:bg-surface-hover rounded-full p-0.5 transition-colors"
                    aria-label={`${localize('com_ui_remove')} ${tag}`}
                  >
                    <X className="size-3" aria-hidden="true" />
                  </button>
                </span>
              ))}
            </div>
          )}

          {/* Available tags to toggle */}
          <div className="flex flex-col gap-1">
            <span className="text-text-secondary text-xs font-medium">
              {localize('com_ui_available_tags')}
            </span>
            {tagsLoading ? (
              <div className="flex items-center justify-center py-4">
                <Spinner className="size-4" />
              </div>
            ) : availableTags.length === 0 ? (
              <p className="text-text-secondary py-2 text-sm">
                {localize('com_ui_no_tags')}
              </p>
            ) : (
              <div className="max-h-48 overflow-y-auto">
                {availableTags.map((tag) => {
                  const isActive = currentTags.includes(tag);
                  return (
                    <button
                      key={tag}
                      type="button"
                      onClick={() => handleToggleTag(tag)}
                      disabled={isBusy()}
                      className={cn(
                        'hover:bg-surface-hover flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-sm transition-colors',
                        isActive && 'bg-surface-active',
                      )}
                    >
                      <span className={cn(isActive && 'font-medium')}>{tag}</span>
                      {isActive && (
                        <span className="text-text-secondary text-xs">
                          {localize('com_ui_added')}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Create new tag */}
          <div className="border-border-light flex items-center gap-2 border-t pt-3">
            <Input
              ref={inputRef}
              value={newTagName}
              onChange={(e) => setNewTagName(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={localize('com_ui_new_tag_placeholder')}
              disabled={isBusy()}
              className="flex-1"
            />
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={handleCreateTag}
              disabled={!newTagName.trim() || isBusy()}
            >
              {isCreating ? (
                <Spinner className="size-3" />
              ) : (
                <Plus className="size-3" aria-hidden="true" />
              )}
              {localize('com_ui_create')}
            </Button>
          </div>
        </div>
      </OGDialogContent>
    </OGDialog>
  );
}
