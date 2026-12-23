import { useState, useEffect, useCallback, useMemo } from 'react';
import copy from 'copy-to-clipboard';
import { CopyButton } from '@librechat/chat/components';
import { Download, FileText, Check, X, ChevronLeft } from 'lucide-react';
import {
  Button,
  Shimmer,
  OGDialog,
  OGDialogContent,
  OGDialogTitle,
  OGDialogDescription,
} from '@librechat/client';
import {
  getFileExtension,
  getPreviewKind,
  isRenderableOfficeFile,
  isExtractedTextPreviewLoading,
  shouldUseExtractedTextPreview,
  shouldUseSharedFileDownload,
} from '@librechat/chat';
import type { TFile, TRevisionInfo } from 'librechat-data-provider';
import {
  useFilePreview,
  useFilePreviewBlob,
  useFileRenderBlob,
  useFileDownload,
  useSharedFileDownload,
  useFileRevisions,
  useResolveRevisions,
} from '~/data-provider';
import { getDownloadFilename, logger, sortPagesByRelevance, triggerDownload } from '~/utils';
import { useMessagePartsHost } from '~/Providers/MessagePartsHostContext';
import { useShareContext } from '~/Providers';
import { useLocalize } from '~/hooks';

interface FilePreviewDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  fileName: string;
  fileId?: string;
  filePath?: string;
  relevance?: number;
  pages?: number[];
  pageRelevance?: Record<number, number>;
  fileType?: string;
  fileSource?: string;
  fileSize?: number;
  deliveryPath?: TFile['llmDeliveryPath'];
  /** Where focus returns on close when the dialog is opened without a trigger. */
  triggerRef?: React.RefObject<HTMLElement | null>;
}

/** Formats bytes with unit suffix (differs from ~/utils/formatBytes which returns a raw number). */
export function formatBytes(bytes: number): string {
  if (bytes >= 1048576) {
    return `${(bytes / 1048576).toFixed(1)} MB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${bytes} B`;
}

/** A file's kind for display: acronyms and extensions as they are, words
 *  through the locale. */
export function getDisplayType(
  localize: ReturnType<typeof useLocalize>,
  fileType?: string,
  fileName?: string,
): string {
  if (fileType) {
    if (fileType.includes('pdf')) {
      return 'PDF';
    }
    if (fileType.includes('word') || fileType.includes('document')) {
      return localize('com_ui_file_type_document');
    }
    if (fileType.includes('spreadsheet') || fileType.includes('excel')) {
      return localize('com_ui_file_type_spreadsheet');
    }
    if (fileType.includes('presentation') || fileType.includes('powerpoint')) {
      return localize('com_ui_file_type_presentation');
    }
    if (fileType.includes('image')) {
      return localize('com_ui_file_type_image');
    }
    if (fileType.startsWith('text/')) {
      return fileType.split('/')[1]?.toUpperCase() || localize('com_ui_file_type_text');
    }
    if (fileType.includes('json')) {
      return 'JSON';
    }
    if (fileType.includes('xml')) {
      return 'XML';
    }
  }
  const ext = fileName ? getFileExtension(fileName) : '';
  return ext ? ext.toUpperCase() : localize('com_ui_file');
}

export default function FilePreviewDialog({
  open,
  onOpenChange,
  fileName,
  fileId,
  relevance,
  pages,
  pageRelevance,
  fileType,
  fileSource,
  fileSize,
  deliveryPath,
  triggerRef,
}: FilePreviewDialogProps) {
  const localize = useLocalize();
  const { useUser, useFileMap } = useMessagePartsHost();
  const user = useUser();
  const { shareId } = useShareContext();
  const fileMap = useFileMap();
  const showExtractedText = shouldUseExtractedTextPreview(
    deliveryPath ?? (!shareId && fileId ? fileMap?.[fileId]?.llmDeliveryPath : undefined),
  );
  const {
    data: extractedPreview,
    isInitialLoading: extractedTextLoading,
    isFetching: extractedTextFetching,
    isError: extractedTextError,
    refetch: refetchExtractedPreview,
  } = useFilePreview(
    fileId,
    {
      enabled: open && showExtractedText && !!fileId,
    },
    shareId,
  );
  // Downloads own URLs; previews share bytes and create only their display URL.
  const { refetch: downloadOwned } = useFileDownload(user?.id ?? '', fileId, { direct: false });
  const { refetch: downloadShared } = useSharedFileDownload(shareId, fileId);
  const { refetch: previewFile } = useFilePreviewBlob(user?.id, fileId, shareId);
  const { refetch: renderFile } = useFileRenderBlob(fileId);
  // A shared viewer must stay inside the share-scoped authorization boundary;
  // citation and retrieval previews do not carry a rewritten filepath signal.
  const useShared = shouldUseSharedFileDownload(shareId, fileId);
  const downloadFile = useShared ? downloadShared : downloadOwned;

  const [fileContent, setFileContent] = useState<string | null>(null);
  const [fileBlobUrl, setFileBlobUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [previewError, setPreviewError] = useState(false);
  const [isCopied, setIsCopied] = useState(false);
  const [showRevisions, setShowRevisions] = useState(false);
  const [resolvedFile, setResolvedFile] = useState<{ file_id: string; filename: string } | null>(null);

  const isDocx = fileName?.toLowerCase().endsWith('.docx') ?? false;
  const {
    data: revisionsData,
    isFetching: revisionsLoading,
    isError: revisionsError,
    refetch: refetchRevisions,
  } = useFileRevisions(showRevisions && isDocx ? fileId : undefined);
  const resolveRevisions = useResolveRevisions();

  const revisions = revisionsData?.revisions ?? [];
  const supportedRevisions = revisions.filter((r) => r.supported);

  const previewKind = showExtractedText ? false : getPreviewKind(fileName, fileType, fileSource);
  /* Office files without a native preview kind are rendered to PDF server-side
   * (same renderer as the render_document tool) and shown in the PDF iframe. */
  const canRender =
    !previewKind && !showExtractedText && !!fileId && isRenderableOfficeFile(fileName, fileType);
  const downloadFilename = getDownloadFilename(fileName, fileId, fileSource);
  const displayedText = showExtractedText ? (extractedPreview?.text ?? null) : fileContent;
  const isLoading =
    (!showExtractedText && loading) ||
    (showExtractedText &&
      isExtractedTextPreviewLoading(
        extractedPreview?.status,
        extractedTextLoading,
        extractedTextError,
      ));
  const hasPreviewError =
    (!showExtractedText && previewError) ||
    (showExtractedText &&
      (extractedTextError ||
        extractedPreview?.status === 'failed' ||
        (extractedPreview?.status === 'ready' && extractedPreview.text == null)));

  useEffect(() => {
    let cancelled = false;
    let objectUrl: string | undefined;
    setFileContent(null);
    setFileBlobUrl(null);
    setPreviewError(false);
    setLoading(false);
    if (!open || !fileId || (!previewKind && !canRender)) {
      return;
    }

    setLoading(true);
    const load = async () => {
      try {
        const { data: blob } = canRender ? await renderFile() : await previewFile();
        if (!blob) {
          throw new Error('Preview download unavailable');
        }
        if (cancelled) {
          return;
        }
        if (previewKind === 'text') {
          const text = await blob.text();
          if (!cancelled) {
            setFileContent(text);
          }
        } else {
          objectUrl = URL.createObjectURL(new Blob([blob], { type: 'application/pdf' }));
          setFileBlobUrl(objectUrl);
        }
      } catch {
        if (!cancelled) {
          setPreviewError(true);
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    };
    void load();
    return () => {
      cancelled = true;
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
    };
  }, [open, fileId, previewKind, canRender, previewFile, renderFile, shareId, user?.id]);

  const handleDownload = useCallback(async () => {
    if (!fileId) {
      return;
    }
    try {
      const result = await downloadFile();
      if (!result.data) {
        return;
      }
      triggerDownload(result.data, downloadFilename);
    } catch (err) {
      logger.error('[FilePreviewDialog] Download failed:', err);
    }
  }, [downloadFile, downloadFilename, fileId]);

  useEffect(() => {
    if (!open) {
      setIsCopied(false);
      setShowRevisions(false);
      setResolvedFile(null);
    }
  }, [open]);

  useEffect(() => {
    if (showRevisions && isDocx && fileId) {
      void refetchRevisions();
    }
  }, [showRevisions, isDocx, fileId, refetchRevisions]);

  const handleResolve = useCallback(
    async (action: 'accept' | 'reject', ids?: string[]) => {
      if (!fileId) {
        return;
      }
      try {
        const result = await resolveRevisions.mutateAsync({ fileId, action, ids });
        setResolvedFile({ file_id: result.file.file_id, filename: result.file.filename });
        await refetchRevisions();
      } catch (err) {
        logger.error('[FilePreviewDialog] Resolve revisions failed:', err);
      }
    },
    [fileId, resolveRevisions, refetchRevisions],
  );

  const handleResolveAll = useCallback(
    (action: 'accept' | 'reject') => {
      const ids = supportedRevisions.map((r) => r.id);
      void handleResolve(action, ids);
    },
    [supportedRevisions, handleResolve],
  );

  const handleCopy = useCallback(() => {
    if (!displayedText) {
      return;
    }
    copy(displayedText, { format: 'text/plain' });
    setIsCopied(true);
    setTimeout(() => setIsCopied(false), 3000);
  }, [displayedText]);

  const displayType = useMemo(
    () => getDisplayType(localize, fileType, fileName),
    [localize, fileType, fileName],
  );
  const sortedPages = useMemo(
    () => (pages && pageRelevance ? sortPagesByRelevance(pages, pageRelevance) : pages),
    [pages, pageRelevance],
  );

  const metaParts: string[] = [displayType];
  if (relevance != null && relevance > 0) {
    metaParts.push(`${localize('com_ui_relevance')}: ${Math.round(relevance * 100)}%`);
  }
  if (fileSize != null && fileSize > 0) {
    metaParts.push(formatBytes(fileSize));
  }
  if (sortedPages && sortedPages.length > 0) {
    metaParts.push(localize('com_file_pages', { pages: sortedPages.join(', ') }));
  }

  return (
    <OGDialog open={open} onOpenChange={onOpenChange} triggerRef={triggerRef}>
      <OGDialogContent
        className="flex w-full max-w-4xl flex-col !overflow-hidden p-0"
        showCloseButton={true}
      >
        <div className="shrink-0 px-6 pe-12 pt-6">
          <OGDialogTitle className="truncate text-base">{fileName}</OGDialogTitle>
          <div className="mt-0.5 flex items-center gap-3">
            <OGDialogDescription className="min-w-0 truncate">
              {metaParts.join(' · ')}
            </OGDialogDescription>
            {fileId && (
              <button
                type="button"
                onClick={handleDownload}
                className="text-text-secondary hover:text-text-primary focus-visible:ring-focus-subtle inline-flex shrink-0 items-center gap-1 text-xs transition-colors focus-visible:ring-2 focus-visible:outline-hidden"
                aria-label={`${localize('com_ui_download')} ${fileName}`}
              >
                <Download className="size-3" aria-hidden="true" />
                {localize('com_ui_download')}
              </button>
            )}
            {isDocx && fileId && !shareId && (
              <button
                type="button"
                onClick={() => setShowRevisions((prev) => !prev)}
                className={`focus-visible:ring-focus-subtle inline-flex shrink-0 items-center gap-1 text-xs transition-colors focus-visible:ring-2 focus-visible:outline-hidden ${
                  showRevisions
                    ? 'text-text-primary font-medium'
                    : 'text-text-secondary hover:text-text-primary'
                }`}
                aria-label={localize('com_ui_tracked_changes')}
              >
                <FileText className="size-3" aria-hidden="true" />
                {localize('com_ui_tracked_changes')}
              </button>
            )}
          </div>
        </div>

        <div className="relative min-h-0 flex-1 overflow-y-auto px-6 pt-4 pb-6">
          {showRevisions && isDocx && (
            <div className="flex flex-col gap-4">
              <div className="flex items-center justify-between">
                <button
                  type="button"
                  onClick={() => setShowRevisions(false)}
                  className="text-text-secondary hover:text-text-primary focus-visible:ring-focus-subtle inline-flex items-center gap-1 text-sm transition-colors focus-visible:ring-2 focus-visible:outline-hidden"
                >
                  <ChevronLeft className="size-4" aria-hidden="true" />
                  {localize('com_ui_back')}
                </button>
                {supportedRevisions.length > 0 && !resolvedFile && (
                  <div className="flex items-center gap-2">
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      disabled={resolveRevisions.isLoading}
                      onClick={() => handleResolveAll('accept')}
                    >
                      <Check className="mr-1 size-3" aria-hidden="true" />
                      {localize('com_ui_revision_accept_all')}
                    </Button>
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      disabled={resolveRevisions.isLoading}
                      onClick={() => handleResolveAll('reject')}
                    >
                      <X className="mr-1 size-3" aria-hidden="true" />
                      {localize('com_ui_revision_reject_all')}
                    </Button>
                  </div>
                )}
              </div>

              {resolvedFile && (
                <div className="border-border-light bg-surface-secondary flex flex-col items-center gap-3 rounded-lg border p-6">
                  <span className="text-text-primary text-sm font-medium">
                    {localize('com_ui_revision_saved_as')}: {resolvedFile.filename}
                  </span>
                  <span className="text-text-secondary text-xs">
                    {localize('com_ui_revision_original_untouched')}
                  </span>
                  <a
                    href={`/api/files/download/${user?.id}/${resolvedFile.file_id}`}
                    download={resolvedFile.filename}
                    className="bg-primary text-primary-foreground hover:bg-primary/90 inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition-colors"
                  >
                    <Download className="size-4" aria-hidden="true" />
                    {localize('com_ui_revision_download')}
                  </a>
                </div>
              )}

              {revisionsLoading && (
                <div className="bg-surface-secondary text-text-secondary flex h-32 items-center justify-center rounded-lg">
                  <Shimmer className="text-sm">{localize('com_ui_loading')}</Shimmer>
                </div>
              )}

              {revisionsError && !revisionsLoading && (
                <div className="bg-surface-secondary flex h-32 flex-col items-center justify-center gap-2 rounded-lg">
                  <span className="text-text-secondary text-sm">
                    {localize('com_ui_revision_error')}
                  </span>
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => void refetchRevisions()}
                  >
                    {localize('com_ui_retry')}
                  </Button>
                </div>
              )}

              {!revisionsLoading && !revisionsError && !resolvedFile && revisions.length === 0 && (
                <div className="bg-surface-secondary flex h-32 items-center justify-center rounded-lg">
                  <span className="text-text-secondary text-sm">
                    {localize('com_ui_revision_none')}
                  </span>
                </div>
              )}

              {!revisionsLoading && !revisionsError && !resolvedFile && revisions.length > 0 && (
                <div className="flex flex-col gap-2">
                  {revisions.map((rev: TRevisionInfo) => (
                    <div
                      key={rev.id}
                      className="border-border-light bg-surface-secondary flex items-start justify-between gap-4 rounded-lg border p-3"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span
                            className={`inline-flex items-center rounded px-1.5 py-0.5 text-xs font-medium ${
                              rev.type === 'insertion'
                                ? 'bg-green-500/10 text-green-600 dark:text-green-400'
                                : 'bg-red-500/10 text-red-600 dark:text-red-400'
                            }`}
                          >
                            {rev.type === 'insertion'
                              ? localize('com_ui_revision_insertion')
                              : localize('com_ui_revision_deletion')}
                          </span>
                          <span className="text-text-secondary text-xs">
                            {localize('com_ui_revision_by')} {rev.author}
                          </span>
                        </div>
                        <p className="text-text-primary mt-1.5 text-sm break-words">{rev.text}</p>
                      </div>
                      {rev.supported && (
                        <div className="flex shrink-0 items-center gap-1">
                          <Button
                            type="button"
                            variant="ghost"
                            size="sm"
                            disabled={resolveRevisions.isLoading}
                            onClick={() => void handleResolve('accept', [rev.id])}
                            aria-label={`${localize('com_ui_revision_accept')} ${rev.id}`}
                            className="text-green-600 hover:text-green-700 dark:text-green-400"
                          >
                            <Check className="size-4" aria-hidden="true" />
                          </Button>
                          <Button
                            type="button"
                            variant="ghost"
                            size="sm"
                            disabled={resolveRevisions.isLoading}
                            onClick={() => void handleResolve('reject', [rev.id])}
                            aria-label={`${localize('com_ui_revision_reject')} ${rev.id}`}
                            className="text-red-600 hover:text-red-700 dark:text-red-400"
                          >
                            <X className="size-4" aria-hidden="true" />
                          </Button>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}

              {resolveRevisions.isError && (
                <div className="bg-red-500/10 text-red-600 dark:text-red-400 rounded-lg p-3 text-sm">
                  {localize('com_ui_revision_resolve_error')}
                </div>
              )}
            </div>
          )}

          {!showRevisions && (
            <>
          {isLoading && (
            <div className="bg-surface-secondary text-text-secondary flex h-60 items-center justify-center rounded-lg">
              <Shimmer className="text-sm">{localize('com_ui_loading')}</Shimmer>
            </div>
          )}
          {hasPreviewError && !isLoading && (
            <div className="bg-surface-secondary flex h-32 flex-col items-center justify-center gap-2 rounded-lg">
              <span className="text-text-secondary text-sm">
                {localize('com_ui_preview_unavailable')}
              </span>
              {showExtractedText && (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={extractedTextFetching}
                  onClick={() => void refetchExtractedPreview()}
                >
                  {localize('com_ui_retry')}
                </Button>
              )}
            </div>
          )}
          {fileBlobUrl && !showExtractedText && (
            <iframe
              src={fileBlobUrl}
              title={`${localize('com_ui_preview')}: ${fileName}`}
              className="border-border-light h-[70vh] w-full rounded-lg border"
            />
          )}
          {displayedText !== null && !isLoading && !hasPreviewError && (
            <>
              <div className="pointer-events-none sticky top-0 z-10 flex justify-end pe-1">
                <CopyButton
                  isCopied={isCopied}
                  onClick={handleCopy}
                  iconOnly
                  label={localize('com_ui_copy')}
                  className="bg-surface-secondary pointer-events-auto rounded-lg"
                />
              </div>
              <div className="bg-surface-secondary -mt-8 rounded-lg p-4">
                <pre className="text-text-primary pe-8 font-mono text-sm leading-6 break-words whitespace-pre-wrap">
                  {displayedText}
                </pre>
              </div>
            </>
          )}
          {!previewKind && !canRender && !showExtractedText && !isLoading && (
            <div className="bg-surface-secondary flex h-32 items-center justify-center rounded-lg">
              <span className="text-text-secondary text-sm">
                {localize('com_ui_preview_unavailable')}
              </span>
            </div>
          )}
            </>
          )}
        </div>
      </OGDialogContent>
    </OGDialog>
  );
}
