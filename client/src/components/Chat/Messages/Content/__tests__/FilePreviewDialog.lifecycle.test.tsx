import React from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { TFilePreview } from 'librechat-data-provider';
import FilePreviewDialog from '../FilePreviewDialog';

let mockFileMap: Record<string, { llmDeliveryPath: 'text' }> = {};
let mockShareId: string | undefined;
let mockPreview: TFilePreview | undefined;
let mockPreviewError = false;
const mockOwnedPreview = jest.fn();
const mockSharedPreview = jest.fn();
const mockDownload = jest.fn();
const mockRetry = jest.fn();
const mockRevoke = jest.fn();
const mockTriggerDownload = jest.fn();
const mockUseFilePreview = jest.fn();
const mockRenderBlob = jest.fn();
const mockRefetchRevisions = jest.fn();
const mockResolveMutateAsync = jest.fn();
let mockRevisionsData: { file_id: string; revisions: unknown[] } | undefined;
let mockRevisionsError = false;
let mockRevisionsLoading = false;
let mockResolveLoading = false;
let mockResolveError = false;

jest.mock('@librechat/chat/components', () => ({
  ...jest.requireActual('@librechat/chat/components'),
  CopyButton: () => null,
}));

jest.mock('recoil', () => ({ useRecoilValue: () => ({ id: 'owner' }) }));
jest.mock('~/store', () => ({ user: {} }));
jest.mock('~/Providers', () => ({
  useShareContext: () => ({ shareId: mockShareId }),
  useFileMapContext: () => mockFileMap,
}));
jest.mock('~/hooks', () => ({ useLocalize: () => (key: string) => key }));
jest.mock('~/utils', () => ({
  getDownloadFilename: (name: string) => name,
  logger: { error: jest.fn() },
  sortPagesByRelevance: () => [],
  triggerDownload: (...args: unknown[]) => mockTriggerDownload(...args),
}));
jest.mock('~/data-provider', () => ({
  useFilePreview: (...args: unknown[]) => {
    mockUseFilePreview(...args);
    return {
      data: mockPreview,
      isInitialLoading: !mockPreview && !mockPreviewError,
      isFetching: false,
      isError: mockPreviewError,
      refetch: mockRetry,
    };
  },
  useFileDownload: (_user: string, _file: string, options: { purpose?: string }) => ({
    refetch: options.purpose === 'preview' ? mockOwnedPreview : mockDownload,
  }),
  useFilePreviewBlob: (_user: string, _file: string, shareId?: string) => ({
    refetch: shareId ? mockSharedPreview : mockOwnedPreview,
  }),
  useFileRenderBlob: (_file: string) => ({
    refetch: mockRenderBlob,
  }),
  useSharedFileDownload: (_share: string, _file: string, purpose?: string) => ({
    refetch: purpose === 'preview' ? mockSharedPreview : mockDownload,
  }),
  useFileRevisions: (_fileId?: string) => ({
    data: mockRevisionsData,
    isFetching: mockRevisionsLoading,
    isError: mockRevisionsError,
    refetch: mockRefetchRevisions,
  }),
  useResolveRevisions: () => ({
    mutateAsync: mockResolveMutateAsync,
    isLoading: mockResolveLoading,
    isError: mockResolveError,
  }),
  revokeDownloadURL: (url: string) => mockRevoke(url),
}));
jest.mock('@librechat/client', () => ({
  OGDialog: ({ open, children }: React.PropsWithChildren<{ open: boolean }>) =>
    open ? <div>{children}</div> : null,
  OGDialogContent: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  OGDialogTitle: ({ children }: React.PropsWithChildren) => <h2>{children}</h2>,
  OGDialogDescription: ({ children }: React.PropsWithChildren) => <p>{children}</p>,
  Button: ({ children, ...props }: React.PropsWithChildren<Record<string, unknown>>) => (
    <button {...props}>{children}</button>
  ),
  Shimmer: jest.requireActual('@librechat/client').Shimmer,
}));

const props = {
  open: true,
  onOpenChange: jest.fn(),
  fileId: 'f1',
  fileName: 'report.pdf',
  fileType: 'application/pdf',
};

describe('FilePreviewDialog lifecycle', () => {
  it('renders an ordinary PDF and revokes its display URL on close', async () => {
    const originalCreate = URL.createObjectURL;
    const originalRevoke = URL.revokeObjectURL;
    const revoke = jest.fn();
    URL.createObjectURL = jest.fn(() => 'blob:display');
    URL.revokeObjectURL = revoke;
    try {
      mockOwnedPreview.mockResolvedValue({ data: new Blob(['pdf']) });
      const view = render(<FilePreviewDialog {...props} />);
      await waitFor(() =>
        expect(screen.getByTitle('com_ui_preview: report.pdf')).toHaveAttribute(
          'src',
          'blob:display',
        ),
      );
      view.unmount();
      expect(revoke).toHaveBeenCalledWith('blob:display');
    } finally {
      URL.createObjectURL = originalCreate;
      URL.revokeObjectURL = originalRevoke;
    }
  });

  beforeEach(() => {
    jest.clearAllMocks();
    mockFileMap = {};
    mockShareId = undefined;
    mockPreview = { file_id: 'f1', status: 'ready', text: 'extracted document' };
    mockPreviewError = false;
    mockOwnedPreview.mockResolvedValue({});
    mockSharedPreview.mockResolvedValue({});
    mockRenderBlob.mockResolvedValue({});
    mockDownload.mockResolvedValue({ data: 'blob:original' });
    mockRevisionsData = undefined;
    mockRevisionsError = false;
    mockRevisionsLoading = false;
    mockResolveLoading = false;
    mockResolveError = false;
    mockRefetchRevisions.mockResolvedValue({});
    mockResolveMutateAsync.mockResolvedValue({
      file: { file_id: 'new-file-id', filename: 'contract_resolved.docx' },
      resolved: ['1'],
    });
  });

  it('renders extracted text and downloads the original object', async () => {
    render(<FilePreviewDialog {...props} deliveryPath="text" />);
    expect(screen.getByText('extracted document')).toBeInTheDocument();
    expect(mockOwnedPreview).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'com_ui_download report.pdf' }));
    await waitFor(() =>
      expect(mockTriggerDownload).toHaveBeenCalledWith('blob:original', 'report.pdf'),
    );
  });

  it('handles pending, polling failure, retry, and empty success', () => {
    mockPreview = { file_id: 'f1', status: 'pending' };
    const view = render(<FilePreviewDialog {...props} deliveryPath="text" />);
    expect(screen.getByText('com_ui_loading')).toBeInTheDocument();
    mockPreviewError = true;
    view.rerender(<FilePreviewDialog {...props} deliveryPath="text" />);
    expect(screen.queryByText('com_ui_loading')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'com_ui_retry' }));
    expect(mockRetry).toHaveBeenCalledTimes(1);
    mockPreviewError = false;
    mockPreview = { file_id: 'f1', status: 'ready', text: '' };
    view.rerender(<FilePreviewDialog {...props} deliveryPath="text" />);
    expect(screen.queryByText('com_ui_preview_unavailable')).toBeNull();
  });

  it('recovers late metadata while open and discards the obsolete binary response', async () => {
    let resolve!: (value: { data: Blob }) => void;
    mockOwnedPreview.mockReturnValue(
      new Promise((done) => {
        resolve = done;
      }),
    );
    const view = render(<FilePreviewDialog {...props} />);
    mockFileMap = { f1: { llmDeliveryPath: 'text' } };
    view.rerender(<FilePreviewDialog {...props} />);
    expect(screen.getByText('extracted document')).toBeInTheDocument();
    await act(async () => {
      resolve({ data: new Blob(['obsolete']) });
    });
    expect(screen.queryByTitle('com_ui_preview: report.pdf')).toBeNull();
  });

  it('handles a deduplicated response after closing and reopening', async () => {
    let resolve!: (value: { data: Blob }) => void;
    mockOwnedPreview.mockReturnValue(
      new Promise((done) => {
        resolve = done;
      }),
    );
    const textProps = { ...props, fileName: 'notes.txt', fileType: 'text/plain' };
    const view = render(<FilePreviewDialog {...textProps} />);
    view.rerender(<FilePreviewDialog {...textProps} open={false} />);
    view.rerender(<FilePreviewDialog {...textProps} />);
    expect(mockOwnedPreview).toHaveBeenCalledTimes(2);
    await act(async () => {
      resolve({ data: { text: async () => 'shared bytes' } as Blob });
    });
    expect(screen.getByText('shared bytes')).toBeInTheDocument();
    expect(screen.queryByText('com_ui_preview_unavailable')).toBeNull();
  });

  it('uses only shared metadata and the shared authorization scope', async () => {
    mockShareId = 'public-share';
    mockFileMap = { f1: { llmDeliveryPath: 'text' } };
    const view = render(<FilePreviewDialog {...props} />);
    await waitFor(() => expect(mockSharedPreview).toHaveBeenCalledTimes(1));
    expect(mockOwnedPreview).not.toHaveBeenCalled();
    expect(screen.queryByText('extracted document')).toBeNull();
    view.rerender(<FilePreviewDialog {...props} deliveryPath="text" />);
    expect(mockUseFilePreview).toHaveBeenLastCalledWith('f1', { enabled: true }, 'public-share');
    expect(screen.getByText('extracted document')).toBeInTheDocument();
  });

  it('renders a docx through the document renderer and shows the PDF iframe', async () => {
    const originalCreate = URL.createObjectURL;
    const originalRevoke = URL.revokeObjectURL;
    URL.createObjectURL = jest.fn(() => 'blob:rendered');
    URL.revokeObjectURL = jest.fn();
    try {
      mockRenderBlob.mockResolvedValue({ data: new Blob(['%PDF-1.4']) });
      const docxProps = {
        ...props,
        fileName: 'contract.docx',
        fileType: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
      };
      const view = render(<FilePreviewDialog {...docxProps} />);
      await waitFor(() =>
        expect(screen.getByTitle('com_ui_preview: contract.docx')).toHaveAttribute(
          'src',
          'blob:rendered',
        ),
      );
      expect(mockRenderBlob).toHaveBeenCalledTimes(1);
      expect(mockOwnedPreview).not.toHaveBeenCalled();
      expect(screen.queryByText('com_ui_preview_unavailable')).toBeNull();
      view.unmount();
    } finally {
      URL.createObjectURL = originalCreate;
      URL.revokeObjectURL = originalRevoke;
    }
  });

  it('keeps the unavailable fallback for office types the renderer does not support', async () => {
    const xlsxProps = {
      ...props,
      fileName: 'sheet.xlsx',
      fileType: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    };
    render(<FilePreviewDialog {...xlsxProps} />);
    await waitFor(() => expect(screen.getByText('com_ui_preview_unavailable')).toBeInTheDocument());
    expect(mockRenderBlob).not.toHaveBeenCalled();
    expect(mockOwnedPreview).not.toHaveBeenCalled();
  });

  describe('tracked changes review', () => {
    const docxProps = {
      ...props,
      fileName: 'contract.docx',
      fileType: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    };

    const sampleRevisions = {
      file_id: 'f1',
      revisions: [
        { id: '1', type: 'insertion', author: 'Alice', date: '2026-01-01', text: 'Added clause', supported: true },
        { id: '2', type: 'deletion', author: 'Bob', date: '2026-01-02', text: 'Removed paragraph', supported: true },
        { id: '3', type: 'format', author: 'Alice', date: '2026-01-03', text: 'Bold formatting', supported: false },
      ],
    };

    it('does not show the Tracked Changes button for non-docx files', () => {
      render(<FilePreviewDialog {...props} />);
      expect(screen.queryByRole('button', { name: 'com_ui_tracked_changes' })).toBeNull();
    });

    it('does not show the Tracked Changes button in share context', () => {
      mockShareId = 'public-share';
      render(<FilePreviewDialog {...docxProps} />);
      expect(screen.queryByRole('button', { name: 'com_ui_tracked_changes' })).toBeNull();
    });

    it('shows the Tracked Changes button for docx files', () => {
      render(<FilePreviewDialog {...docxProps} />);
      expect(screen.getByRole('button', { name: 'com_ui_tracked_changes' })).toBeInTheDocument();
    });

    it('fetches and lists revisions when the button is clicked', async () => {
      mockRevisionsData = sampleRevisions;
      render(<FilePreviewDialog {...docxProps} />);
      fireEvent.click(screen.getByRole('button', { name: 'com_ui_tracked_changes' }));
      await waitFor(() => expect(mockRefetchRevisions).toHaveBeenCalled());
      expect(screen.getByText('Added clause')).toBeInTheDocument();
      expect(screen.getByText('Removed paragraph')).toBeInTheDocument();
      expect(screen.getByText('Bold formatting')).toBeInTheDocument();
    });

    it('shows empty state when no revisions exist', async () => {
      mockRevisionsData = { file_id: 'f1', revisions: [] };
      render(<FilePreviewDialog {...docxProps} />);
      fireEvent.click(screen.getByRole('button', { name: 'com_ui_tracked_changes' }));
      await waitFor(() =>
        expect(screen.getByText('com_ui_revision_none')).toBeInTheDocument(),
      );
    });

    it('shows error state with retry on fetch failure', async () => {
      mockRevisionsError = true;
      render(<FilePreviewDialog {...docxProps} />);
      fireEvent.click(screen.getByRole('button', { name: 'com_ui_tracked_changes' }));
      await waitFor(() =>
        expect(screen.getByText('com_ui_revision_error')).toBeInTheDocument(),
      );
      fireEvent.click(screen.getByRole('button', { name: 'com_ui_retry' }));
      expect(mockRefetchRevisions).toHaveBeenCalled();
    });

    it('resolves a single revision and shows the saved-as-new panel', async () => {
      mockRevisionsData = sampleRevisions;
      render(<FilePreviewDialog {...docxProps} />);
      fireEvent.click(screen.getByRole('button', { name: 'com_ui_tracked_changes' }));
      await waitFor(() => expect(screen.getByText('Added clause')).toBeInTheDocument());

      fireEvent.click(screen.getByRole('button', { name: 'com_ui_revision_accept 1' }));
      await waitFor(() =>
        expect(mockResolveMutateAsync).toHaveBeenCalledWith({
          fileId: 'f1',
          action: 'accept',
          ids: ['1'],
        }),
      );
      await waitFor(() =>
        expect(screen.getByText(/com_ui_revision_saved_as/)).toBeInTheDocument(),
      );
      expect(screen.getByText(/contract_resolved.docx/)).toBeInTheDocument();
    });

    it('resolves all supported revisions with Accept All', async () => {
      mockRevisionsData = sampleRevisions;
      render(<FilePreviewDialog {...docxProps} />);
      fireEvent.click(screen.getByRole('button', { name: 'com_ui_tracked_changes' }));
      await waitFor(() => expect(screen.getByText('Added clause')).toBeInTheDocument());

      fireEvent.click(screen.getByRole('button', { name: /com_ui_revision_accept_all/ }));
      await waitFor(() =>
        expect(mockResolveMutateAsync).toHaveBeenCalledWith({
          fileId: 'f1',
          action: 'accept',
          ids: ['1', '2'],
        }),
      );
    });

    it('hides per-row buttons for unsupported revision types', async () => {
      mockRevisionsData = sampleRevisions;
      render(<FilePreviewDialog {...docxProps} />);
      fireEvent.click(screen.getByRole('button', { name: 'com_ui_tracked_changes' }));
      await waitFor(() => expect(screen.getByText('Bold formatting')).toBeInTheDocument());
      expect(screen.queryByRole('button', { name: 'com_ui_revision_accept 3' })).toBeNull();
      expect(screen.queryByRole('button', { name: 'com_ui_revision_reject 3' })).toBeNull();
    });

    it('returns to preview when Back is clicked', async () => {
      mockRevisionsData = sampleRevisions;
      render(<FilePreviewDialog {...docxProps} />);
      fireEvent.click(screen.getByRole('button', { name: 'com_ui_tracked_changes' }));
      await waitFor(() => expect(screen.getByText('Added clause')).toBeInTheDocument());
      fireEvent.click(screen.getByRole('button', { name: /com_ui_back/ }));
      expect(screen.queryByText('Added clause')).toBeNull();
    });

    it('shows resolve error message on mutation failure', async () => {
      mockRevisionsData = sampleRevisions;
      mockResolveError = true;
      mockResolveMutateAsync.mockRejectedValue(new Error('engine failed'));
      render(<FilePreviewDialog {...docxProps} />);
      fireEvent.click(screen.getByRole('button', { name: 'com_ui_tracked_changes' }));
      await waitFor(() => expect(screen.getByText('Added clause')).toBeInTheDocument());

      fireEvent.click(screen.getByRole('button', { name: 'com_ui_revision_accept 1' }));
      await waitFor(() =>
        expect(screen.getByText('com_ui_revision_resolve_error')).toBeInTheDocument(),
      );
    });
  });
});
