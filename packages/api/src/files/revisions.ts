/**
 * Tracked-changes revision engine bridge.
 *
 * Runs the docx skill's revisions.py (pure stdlib) as a subprocess against a
 * stored file on disk. The script is baked into the API image at
 * /app/scripts/revisions.py (see Dockerfile); tests pass the repo path.
 *
 * Failure contract (per AGENTS.md): typed discriminated results for expected
 * failures (bad input, engine rejection, timeout); stderr is logged, never
 * returned to callers — engine output can echo document content.
 */
import * as os from 'node:os';
import * as path from 'node:path';
import { promises as fs } from 'node:fs';
import { randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import { logger } from '@librechat/data-schemas';
import { FileContext, FileSources } from 'librechat-data-provider';
import type { TFile } from 'librechat-data-provider';
import { resolveLocalFile, writeLocalFile } from '~/storage/local';
import { toLocalUrlPath } from '~/storage/path';

export interface RevisionInfo {
  id: string;
  type: string;
  author: string;
  date: string;
  text: string;
  supported: boolean;
}

export type RevisionsFailureCode =
  | 'invalid_input'
  | 'engine_unavailable'
  | 'engine_failed'
  | 'timeout';

export type RevisionsResult<T> =
  | { ok: true; value: T }
  | { ok: false; code: RevisionsFailureCode; status: number; error: string };

const DEFAULT_SCRIPT_PATH = '/app/scripts/revisions.py';
const DEFAULT_TIMEOUT_MS = 30_000;
const MAX_IDS = 500;
const ID_PATTERN = /^[A-Za-z0-9_-]{1,64}$/;

const FAILURE_STATUS: Record<RevisionsFailureCode, number> = {
  invalid_input: 400,
  engine_unavailable: 503,
  engine_failed: 422,
  timeout: 504,
};

function failure(code: RevisionsFailureCode, error: string): RevisionsResult<never> {
  return { ok: false, code, status: FAILURE_STATUS[code], error };
}

interface RunOutput {
  code: number | null;
  stdout: string;
  stderr: string;
  timedOut: boolean;
  spawnError?: Error;
}

function runPython(args: string[], timeoutMs: number): Promise<RunOutput> {
  return new Promise((resolve) => {
    const child = spawn('python3', args, { shell: false });
    let stdout = '';
    let stderr = '';
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      child.kill('SIGKILL');
    }, timeoutMs);
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', (d: string) => {
      stdout += d;
    });
    child.stderr.on('data', (d: string) => {
      stderr += d;
    });
    child.on('error', (err) => {
      clearTimeout(timer);
      resolve({ code: null, stdout, stderr, timedOut, spawnError: err });
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      resolve({ code, stdout, stderr, timedOut });
    });
  });
}

function validateCommon(inputPath: string, scriptPath: string): RevisionsResult<never> | null {
  if (!path.isAbsolute(inputPath)) {
    return failure('invalid_input', 'Input path must be absolute');
  }
  if (!path.isAbsolute(scriptPath)) {
    return failure('invalid_input', 'Script path must be absolute');
  }
  return null;
}

function validateIds(ids: string[] | undefined): RevisionsResult<never> | null {
  if (ids == null) {
    return null;
  }
  if (!Array.isArray(ids) || ids.length > MAX_IDS) {
    return failure('invalid_input', `ids must be an array of at most ${MAX_IDS} entries`);
  }
  for (const id of ids) {
    if (typeof id !== 'string' || !ID_PATTERN.test(id)) {
      return failure('invalid_input', 'Each id must match [A-Za-z0-9_-]{1,64}');
    }
  }
  return null;
}

/** Lists tracked revisions in a .docx on disk via `revisions.py list --json`. */
export async function listFileRevisions(params: {
  inputPath: string;
  scriptPath?: string;
  timeoutMs?: number;
}): Promise<RevisionsResult<{ revisions: RevisionInfo[] }>> {
  const scriptPath = params.scriptPath ?? DEFAULT_SCRIPT_PATH;
  const timeoutMs = params.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const invalid = validateCommon(params.inputPath, scriptPath);
  if (invalid) {
    return invalid;
  }
  try {
    await fs.access(params.inputPath);
    await fs.access(scriptPath);
  } catch {
    return failure('engine_unavailable', 'Revision engine or input file unavailable');
  }
  const run = await runPython([scriptPath, 'list', params.inputPath, '--json'], timeoutMs);
  if (run.spawnError) {
    logger.error('[revisions] spawn failed:', run.spawnError.message);
    return failure('engine_unavailable', 'Revision engine unavailable');
  }
  if (run.timedOut) {
    logger.warn('[revisions] list timed out:', { inputPath: params.inputPath });
    return failure('timeout', 'Revision listing timed out');
  }
  if (run.code !== 0) {
    logger.warn('[revisions] list failed:', {
      code: run.code,
      stderr: run.stderr.slice(0, 500),
    });
    return failure('engine_failed', 'Revision engine could not read this document');
  }
  try {
    const parsed = JSON.parse(run.stdout) as { revisions?: RevisionInfo[] };
    if (!Array.isArray(parsed.revisions)) {
      throw new Error('missing revisions array');
    }
    return { ok: true, value: { revisions: parsed.revisions } };
  } catch {
    logger.warn('[revisions] unparseable list output');
    return failure('engine_failed', 'Revision engine returned unexpected output');
  }
}

/**
 * Accepts or rejects selected revisions, writing a NEW document (the input is
 * never modified). Returns the output bytes and the resolved id list.
 */
export async function resolveFileRevisions(params: {
  inputPath: string;
  action: 'accept' | 'reject';
  ids?: string[];
  scriptPath?: string;
  timeoutMs?: number;
}): Promise<RevisionsResult<{ output: Buffer; resolved: string[] }>> {
  const scriptPath = params.scriptPath ?? DEFAULT_SCRIPT_PATH;
  const timeoutMs = params.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const invalid = validateCommon(params.inputPath, scriptPath) ?? validateIds(params.ids);
  if (invalid) {
    return invalid;
  }
  if (params.action !== 'accept' && params.action !== 'reject') {
    return failure('invalid_input', "action must be 'accept' or 'reject'");
  }
  try {
    await fs.access(params.inputPath);
    await fs.access(scriptPath);
  } catch {
    return failure('engine_unavailable', 'Revision engine or input file unavailable');
  }

  const workDir = await fs.mkdtemp(path.join(os.tmpdir(), 'revisions-'));
  const outputPath = path.join(workDir, 'resolved.docx');
  try {
    const args = [scriptPath, params.action, params.inputPath, outputPath, '--json'];
    if (params.ids && params.ids.length > 0) {
      args.push('--ids', params.ids.join(','));
    }
    const run = await runPython(args, timeoutMs);
    if (run.spawnError) {
      logger.error('[revisions] spawn failed:', run.spawnError.message);
      return failure('engine_unavailable', 'Revision engine unavailable');
    }
    if (run.timedOut) {
      logger.warn('[revisions] resolve timed out:', { inputPath: params.inputPath });
      return failure('timeout', 'Revision resolution timed out');
    }
    if (run.code !== 0) {
      logger.warn('[revisions] resolve failed:', {
        code: run.code,
        stderr: run.stderr.slice(0, 500),
      });
      return failure('engine_failed', 'Revision engine could not process this document');
    }
    let resolved: string[] = [];
    try {
      const parsed = JSON.parse(run.stdout) as { resolved?: string[] };
      if (Array.isArray(parsed.resolved)) {
        resolved = parsed.resolved.map(String);
      }
    } catch {
      logger.warn('[revisions] unparseable resolve output');
      return failure('engine_failed', 'Revision engine returned unexpected output');
    }
    const output = await fs.readFile(outputPath);
    return { ok: true, value: { output, resolved } };
  } finally {
    await fs.rm(workDir, { recursive: true, force: true }).catch(() => undefined);
  }
}

export interface SaveResolvedFileParams {
  userId: string;
  tenantId?: string | null;
  uploadsDir: string;
  originalFilename: string;
  originalFileId: string;
  action: 'accept' | 'reject';
  resolvedIds: string[];
  bytes: Buffer;
  mimeType: string;
  conversationId?: string;
  /** Injected data-schemas method (module boundary: no app singletons here). */
  createFile: (data: Partial<TFile>, disableTTL?: boolean) => Promise<unknown>;
}

/**
 * Persists resolved bytes as a NEW file (save-as-new): the original file record
 * and its vectors are untouched. Records provenance in metadata for audit.
 * Local storage only — callers must reject other sources before calling.
 */
export async function saveResolvedFileAsNew(
  params: SaveResolvedFileParams,
): Promise<RevisionsResult<{ file: Record<string, unknown> }>> {
  const stem = params.originalFilename.replace(/\.[^.]+$/, '') || 'document';
  const filename = `${stem}_edited.docx`;
  const fileId = randomUUID();
  try {
    const userDir = path.join(params.uploadsDir, params.userId);
    const diskName = `${fileId}__${filename}`;
    const newPath = await writeLocalFile(userDir, diskName, params.bytes);
    const filepath = toLocalUrlPath('uploads', params.userId, path.basename(newPath));
    const record = {
      user: params.userId,
      tenantId: params.tenantId ?? undefined,
      file_id: fileId,
      filename,
      filepath,
      bytes: params.bytes.length,
      type: params.mimeType,
      source: FileSources.local,
      context: FileContext.message_attachment,
      embedded: false,
      conversationId: params.conversationId,
      metadata: {
        revisionProvenance: {
          sourceFileId: params.originalFileId,
          action: params.action,
          resolvedIds: params.resolvedIds,
          resolvedAt: new Date().toISOString(),
        },
      },
    };
    const created = (await params.createFile(record, true)) as TFile | null;
    if (!created) {
      throw new Error('createFile returned null');
    }
    return {
      ok: true,
      value: {
        file: {
          file_id: fileId,
          filename,
          filepath,
          bytes: params.bytes.length,
          type: params.mimeType,
          source: FileSources.local,
          embedded: false,
        },
      },
    };
  } catch (error) {
    logger.error('[revisions] save-as-new failed:', (error as Error).message);
    return failure('engine_failed', 'Could not save the resolved document');
  }
}

/**
 * Maps a stored file record to an absolute disk path for the engine.
 * Local source only; anything else is rejected by the caller.
 */
export async function resolveLocalInputPath(params: {
  file: Pick<TFile, 'filepath'>;
  uploadsDir: string;
}): Promise<RevisionsResult<{ inputPath: string }>> {
  const filepath = params.file.filepath ?? '';
  if (!filepath.includes('/uploads/')) {
    return failure('invalid_input', 'File is not in local uploads storage');
  }
  const basePath = filepath.split('/uploads/')[1];
  if (!basePath) {
    return failure('invalid_input', 'Invalid file path');
  }
  try {
    const fullPath = await resolveLocalFile(params.uploadsDir, basePath);
    const rel = path.relative(params.uploadsDir, fullPath);
    if (rel.startsWith('..') || path.isAbsolute(rel)) {
      return failure('invalid_input', 'Invalid file path');
    }
    await fs.access(fullPath);
    return { ok: true, value: { inputPath: fullPath } };
  } catch {
    return failure('engine_unavailable', 'File content is unavailable');
  }
}
