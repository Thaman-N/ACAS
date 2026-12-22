import path from 'node:path';
import { Readable } from 'node:stream';
import { randomUUID } from 'node:crypto';
import { buffer } from 'node:stream/consumers';
import { pipeline } from 'node:stream/promises';
import { tool } from '@librechat/agents/langchain/tools';
import { FileSources, Tools, checkOpenAIStorage } from 'librechat-data-provider';
import type { DynamicStructuredTool, LCToolRegistry } from '@librechat/agents';
import type { StoredFileAccessParams, AgentFileAccessDeps } from '~/files/access';
import { documentRenderArguments, DocumentRenderToolDefinition } from './renderSchema';
import { createRemoteFileByteLimitTransform } from '~/storage/url';
import { HOST_FILE_AUTHORING_ARTIFACT_KEY } from '~/agents/tools';
import { canAccessFile } from '~/files/access';

export interface DocumentRenderConfig {
  baseUrl: string;
  timeoutMs: number;
  maxFileBytes: number;
}

export type DocumentRenderFailure =
  | 'not_configured'
  | 'invalid_input'
  | 'conversion_failed'
  | 'cancelled'
  | 'timeout';

export type DocumentRenderResult =
  | { ok: true; pdf: Buffer }
  | { ok: false; error: DocumentRenderFailure };

export type RenderableStoredFile = StoredFileAccessParams['file'] & {
  source: string;
  filepath: string;
  filename: string;
  type: string;
  storageKey?: string;
  storageRegion?: string;
};

/** Opens original bytes only after the same authorization decision used by file downloads. */
export async function openAuthorizedRenderFile({
  fileId,
  user,
  getFile,
  accessDeps,
  openStream,
  signal,
}: {
  fileId: string;
  user: Pick<StoredFileAccessParams, 'userId' | 'role' | 'tenantId'>;
  getFile: (fileId: string) => Promise<RenderableStoredFile | null>;
  accessDeps: AgentFileAccessDeps;
  openStream: (file: RenderableStoredFile) => Promise<Readable | null>;
  signal?: AbortSignal;
}): Promise<{ input: Readable; filename: string; mimeType: string } | null> {
  signal?.throwIfAborted();
  if (!user.userId) return null;
  const file = await getFile(fileId);
  if (!file || !(await canAccessFile({ ...user, file }, accessDeps))) return null;
  if (file.source === FileSources.text || checkOpenAIStorage(file.source)) return null;
  const filename = path.posix.basename(file.filename.replace(/\\/g, '/'));
  const mimeType = file.type.split(';', 1)[0].trim().toLowerCase();
  if (!isOfficeDocument(filename, mimeType)) return null;
  signal?.throwIfAborted();
  const input = await openStream(file);
  return input ? { input, filename, mimeType } : null;
}

interface RenderedCodeFile {
  id: string;
  name: string;
  storage_session_id?: string;
}

export interface DocumentRenderWriteResult {
  session_id?: string;
  files?: RenderedCodeFile[];
  artifact_delivery?: unknown;
}

export interface DocumentRenderSessionContext {
  session_id?: string;
  files?: unknown[];
  runtime_session_hint?: string;
}

export interface DocumentRenderWriterInput extends DocumentRenderSessionContext {
  file_path: string;
  content: Buffer;
  signal?: AbortSignal;
}

export interface DocumentRenderArtifact {
  [HOST_FILE_AUTHORING_ARTIFACT_KEY]: true;
  path: string;
  created: true;
  bytes_written: number;
  session_id: string;
  files: RenderedCodeFile[];
}

export type PublishedDocumentRenderResult =
  | { ok: true; path: string; artifact: DocumentRenderArtifact }
  | { ok: false; error: DocumentRenderFailure | 'file_unavailable' | 'publication_failed' };

/** Keep raw document bytes on the server; normal host-file callbacks publish genuine CodeAPI refs. */
export async function renderPublishedDocument({
  fileId,
  config,
  fetch,
  openFile,
  writeFile,
  signal,
  session,
}: {
  fileId: string;
  config: DocumentRenderConfig;
  fetch: (url: string, init: RequestInit) => Promise<Response>;
  openFile: (
    fileId: string,
    signal?: AbortSignal,
  ) => Promise<{
    input: Readable;
    filename: string;
    mimeType: string;
  } | null>;
  writeFile: (input: DocumentRenderWriterInput) => Promise<DocumentRenderWriteResult | null>;
  signal?: AbortSignal;
  session?: DocumentRenderSessionContext;
}): Promise<PublishedDocumentRenderResult> {
  let failure: 'file_unavailable' | 'publication_failed' = 'file_unavailable';
  try {
    signal?.throwIfAborted();
    const file = await openFile(fileId, signal);
    if (!file) return { ok: false, error: failure };
    const converted = await convertOfficeDocument({ ...file, config, fetch, signal });
    if (!converted.ok) return converted;
    failure = 'publication_failed';
    signal?.throwIfAborted();
    const name = `rendered-${randomUUID()}.pdf`;
    const path = `/mnt/data/${name}`;
    const stored = await writeFile({
      file_path: path,
      content: converted.pdf,
      signal,
      ...(session?.session_id ? { session_id: session.session_id } : {}),
      ...(session?.files?.length ? { files: session.files } : {}),
      ...(session?.runtime_session_hint
        ? { runtime_session_hint: session.runtime_session_hint }
        : {}),
    });
    signal?.throwIfAborted();
    if (
      !stored?.session_id ||
      stored.artifact_delivery != null ||
      !stored.files?.some((file) => file.name === name && !!file.id)
    ) {
      return { ok: false, error: failure };
    }
    return {
      ok: true,
      path,
      artifact: {
        [HOST_FILE_AUTHORING_ARTIFACT_KEY]: true,
        path,
        created: true,
        bytes_written: converted.pdf.length,
        session_id: stored.session_id,
        files: stored.files,
      },
    };
  } catch {
    // The writer may have run before cancellation/failure; callers must not retry automatically.
    return { ok: false, error: signal?.aborted ? 'cancelled' : failure };
  }
}

export interface RenderableFileCandidate {
  file_id?: unknown;
  filename?: unknown;
  type?: unknown;
  source?: unknown;
}

/** Lists only authorized DOCX/PPTX file IDs already selected by the server for this turn. */
export function buildDocumentRenderContext(
  files: readonly (RenderableFileCandidate | null | undefined)[],
): string {
  const seen = new Set<string>();
  const lines: string[] = [];
  for (const file of files) {
    if (!file || typeof file.file_id !== 'string' || !/^[A-Za-z0-9_-]{1,256}$/.test(file.file_id)) {
      continue;
    }
    if (
      seen.has(file.file_id) ||
      typeof file.filename !== 'string' ||
      typeof file.type !== 'string'
    ) {
      continue;
    }
    if (
      typeof file.source === 'string' &&
      (file.source === FileSources.text || checkOpenAIStorage(file.source))
    ) {
      continue;
    }
    const filename = path.posix.basename(file.filename.replace(/\\/g, '/'));
    const mimeType = file.type.split(';', 1)[0].trim().toLowerCase();
    if (!isOfficeDocument(filename, mimeType)) {
      continue;
    }
    seen.add(file.file_id);
    const safeName = filename.slice(0, 240);
    lines.push(`- ${file.file_id} (${safeName})`);
  }
  if (lines.length === 0) {
    return '';
  }
  return `Published DOCX/PPTX files available to ${Tools.render_document} (use the file_id, not a path or URL):\n${lines.join('\n')}`;
}

export interface DocumentRenderToolOptions {
  config?: (DocumentRenderConfig & { enabled?: boolean }) | null;
  toolRegistry?: LCToolRegistry;
  /** Trusted result of the existing capability, role and code-environment admission. */
  codeExecutionAvailable?: boolean;
  selectedTools?: readonly string[];
  user: { userId?: string | null; role?: string; tenantId?: string | null };
  availableFiles?: readonly (RenderableFileCandidate | null | undefined)[];
  dynamicToolContextMap?: Record<string, unknown>;
  getFile: (fileId: string) => Promise<RenderableStoredFile | null>;
  accessDeps: AgentFileAccessDeps;
  openStream: (file: RenderableStoredFile) => Promise<Readable | null>;
  fetch: (url: string, init: RequestInit) => Promise<Response>;
  writeFile: (input: DocumentRenderWriterInput) => Promise<DocumentRenderWriteResult | null>;
}

function readDocumentRenderSession(runConfig: unknown): DocumentRenderSessionContext {
  const toolCall = (runConfig as { toolCall?: unknown } | undefined)?.toolCall;
  if (!toolCall || typeof toolCall !== 'object') {
    return {};
  }
  const record = toolCall as Record<string, unknown>;
  const session: DocumentRenderSessionContext = {};
  if (typeof record.session_id === 'string' && record.session_id.length > 0) {
    session.session_id = record.session_id;
  }
  if (Array.isArray(record._injected_files)) {
    session.files = record._injected_files.filter(
      (file): file is Record<string, unknown> => file != null && typeof file === 'object',
    );
  }
  if (typeof record._runtime_session_hint === 'string' && record._runtime_session_hint.length > 0) {
    session.runtime_session_hint = record._runtime_session_hint;
  }
  return session;
}

function renderFailureMessage(
  error: DocumentRenderFailure | 'file_unavailable' | 'publication_failed',
): string {
  switch (error) {
    case 'not_configured':
      return 'Document rendering is not configured.';
    case 'invalid_input':
      return 'The requested file is not a supported DOCX or PPTX document, or it is malformed or too large.';
    case 'conversion_failed':
      return 'The document could not be converted to PDF. Do not retry automatically.';
    case 'cancelled':
      return 'Document rendering was cancelled.';
    case 'timeout':
      return 'Document rendering timed out. Do not retry automatically.';
    case 'publication_failed':
      return 'The PDF was created but could not be saved for download. Do not retry automatically.';
    case 'file_unavailable':
    default:
      return 'The requested published file is unavailable or you do not have access to it. Check the file_id from an authorized attachment; do not retry automatically.';
  }
}

/** Builds a request-scoped tool only when the deployment enables it and the catalog registered it. */
export function createDocumentRenderTool({
  config,
  toolRegistry,
  codeExecutionAvailable,
  selectedTools,
  user,
  availableFiles,
  dynamicToolContextMap,
  getFile,
  accessDeps,
  openStream,
  fetch,
  writeFile,
}: DocumentRenderToolOptions): DynamicStructuredTool | null {
  if (
    config?.enabled !== true ||
    codeExecutionAvailable !== true ||
    selectedTools?.includes(Tools.render_document) !== true ||
    toolRegistry?.has(Tools.render_document) !== true
  ) {
    return null;
  }
  if (!user.userId) {
    return null;
  }
  if (dynamicToolContextMap) {
    const context = buildDocumentRenderContext(availableFiles ?? []);
    if (context) {
      dynamicToolContextMap[Tools.render_document] = context;
    }
  }
  const trustedUser = {
    userId: user.userId,
    role: user.role,
    tenantId: user.tenantId,
  };
  return tool(
    async (
      input: unknown,
      runConfig?: { signal?: AbortSignal; toolCall?: unknown },
    ): Promise<[string, DocumentRenderArtifact | undefined]> => {
      const parsed = documentRenderArguments.safeParse(input);
      if (!parsed.success) {
        return [renderFailureMessage('invalid_input'), undefined];
      }
      const session = readDocumentRenderSession(runConfig);
      const result = await renderPublishedDocument({
        fileId: parsed.data.file_id,
        config: config as DocumentRenderConfig,
        fetch,
        signal: runConfig?.signal,
        session,
        openFile: (fileId, signal) =>
          openAuthorizedRenderFile({
            fileId,
            user: trustedUser,
            getFile,
            accessDeps,
            openStream,
            signal,
          }),
        writeFile,
      });
      if (!result.ok) {
        return [renderFailureMessage(result.error), undefined];
      }
      return [
        `Created the PDF in the code sandbox at ${result.path}. Queued for attachment publication; a download is available only after publication completes.`,
        result.artifact,
      ];
    },
    {
      name: DocumentRenderToolDefinition.name,
      description: DocumentRenderToolDefinition.description,
      schema: documentRenderArguments,
      responseFormat: 'content_and_artifact',
    },
  );
}

const officeTypes: Readonly<Record<string, string>> = {
  docx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  pptx: 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
};

function isOfficeDocument(filename: string, mimeType: string): boolean {
  // eslint-disable-next-line no-control-regex -- C0/DEL are forbidden in multipart Office filenames.
  const match = /^[^/\\\x00-\x1f\x7f]{1,240}\.(docx|pptx)$/i.exec(filename);
  return !!match && officeTypes[match[1].toLowerCase()] === mimeType;
}

async function readBounded(
  source: Readable,
  maxBytes: number,
  signal: AbortSignal,
): Promise<Buffer> {
  return pipeline(source, createRemoteFileByteLimitTransform(maxBytes), buffer, { signal });
}

/** Receives an already-authorized stream. Identity, source storage and publication stay server-side. */
export async function convertOfficeDocument({
  config,
  input,
  filename,
  mimeType,
  fetch,
  signal,
}: {
  config: DocumentRenderConfig;
  input: Readable;
  filename: string;
  mimeType: string;
  fetch: (url: string, init: RequestInit) => Promise<Response>;
  signal?: AbortSignal;
}): Promise<DocumentRenderResult> {
  let failure: DocumentRenderFailure = 'not_configured';
  let deadline: AbortSignal | undefined;
  let response: Response | undefined;
  try {
    const origin = new URL(config.baseUrl);
    if (
      !['http:', 'https:'].includes(origin.protocol) ||
      origin.username ||
      origin.password ||
      origin.pathname !== '/' ||
      origin.search ||
      origin.hash ||
      !Number.isSafeInteger(config.timeoutMs) ||
      config.timeoutMs <= 0 ||
      config.timeoutMs > 300_000 ||
      !Number.isSafeInteger(config.maxFileBytes) ||
      config.maxFileBytes <= 0 ||
      config.maxFileBytes > 20 * 1024 * 1024
    ) {
      return { ok: false, error: failure };
    }
    failure = 'invalid_input';
    if (!isOfficeDocument(filename, mimeType)) {
      return { ok: false, error: failure };
    }
    deadline = AbortSignal.timeout(config.timeoutMs);
    const budget = signal ? AbortSignal.any([signal, deadline]) : deadline;
    budget.throwIfAborted();
    const bytes = await readBounded(input, config.maxFileBytes, budget);
    if (bytes.length < 4 || !bytes.subarray(0, 4).equals(Buffer.from('PK\x03\x04'))) {
      return { ok: false, error: failure };
    }
    const body = new FormData();
    body.append('files', new Blob([new Uint8Array(bytes)], { type: mimeType }), filename);
    failure = 'conversion_failed';
    response = await fetch(new URL('/forms/libreoffice/convert', origin).href, {
      method: 'POST',
      body,
      redirect: 'error',
      signal: budget,
    });
    if (
      !response.ok ||
      response.headers.get('content-type')?.split(';', 1)[0].trim().toLowerCase() !==
        'application/pdf' ||
      !response.body
    ) {
      return { ok: false, error: failure };
    }
    const pdf = await readBounded(
      Readable.fromWeb(response.body as unknown as Parameters<typeof Readable.fromWeb>[0]),
      config.maxFileBytes,
      budget,
    );
    if (
      !pdf.subarray(0, 5).equals(Buffer.from('%PDF-')) ||
      !/%%EOF\s*$/.test(pdf.subarray(-1024).toString('latin1'))
    ) {
      return { ok: false, error: failure };
    }
    return { ok: true, pdf };
  } catch {
    if (signal?.aborted) return { ok: false, error: 'cancelled' };
    return { ok: false, error: deadline?.aborted ? 'timeout' : failure };
  } finally {
    input.destroy();
    if (response?.body && !response.body.locked) {
      await response.body.cancel().catch(() => undefined);
    }
  }
}

export type RenderStoredFileResult =
  | { ok: true; pdf: Buffer }
  | { ok: false; status: number; error: string };

/**
 * Renders an already-authorized stored Office file (docx/pptx) to PDF via the
 * configured renderer. Used by the files render route, whose fileAccess
 * middleware has already made the ACL decision identical to download; this
 * helper only validates configuration/input and maps renderer failures to safe
 * HTTP statuses. Diagnostics stay server-side; callers receive generic messages.
 */
export async function renderStoredFileToPdf({
  file,
  config,
  openStream,
  fetch,
  signal,
}: {
  file: { filename: string; type?: string };
  config?: (DocumentRenderConfig & { enabled?: boolean }) | null;
  openStream: () => Promise<Readable | null>;
  fetch: (url: string, init: RequestInit) => Promise<Response>;
  signal?: AbortSignal;
}): Promise<RenderStoredFileResult> {
  if (!config || config.enabled === false) {
    return { ok: false, status: 503, error: 'Document rendering is not configured' };
  }
  const mimeType = (file.type ?? '').split(';', 1)[0].trim().toLowerCase();
  if (!isOfficeDocument(file.filename, mimeType)) {
    return { ok: false, status: 415, error: 'File type is not renderable' };
  }
  const input = await openStream();
  if (!input) {
    return { ok: false, status: 404, error: 'File content is unavailable' };
  }
  const result = await convertOfficeDocument({
    config,
    input,
    filename: file.filename,
    mimeType,
    fetch,
    signal,
  });
  if (!result.ok) {
    const status =
      result.error === 'not_configured'
        ? 503
        : result.error === 'invalid_input'
          ? 400
          : result.error === 'timeout'
            ? 504
            : result.error === 'cancelled'
              ? 499
              : 502;
    return { ok: false, status, error: 'Document rendering failed' };
  }
  return { ok: true, pdf: result.pdf };
}
