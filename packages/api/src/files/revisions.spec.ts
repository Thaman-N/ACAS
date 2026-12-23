/**
 * Tests for the revisions engine bridge (packages/api/src/files/revisions.ts).
 *
 * These are REAL subprocess tests: python3 spawns the canonical
 * integrations/skills/docx/scripts/revisions.py against a fixture built by the
 * skill's own test_revisions.build_docx. No mocked internals.
 *
 * Also guards the baked copy (api/scripts/revisions.py, dockerignored canonical
 * path cannot be COPYed) against divergence from the canonical skill script.
 */
import * as os from 'node:os';
import * as path from 'node:path';
import { promises as fs } from 'node:fs';
import { spawn } from 'node:child_process';
import {
  listFileRevisions,
  resolveFileRevisions,
  resolveLocalInputPath,
} from './revisions';

const REPO_ROOT = path.resolve(__dirname, '../../../..');
const CANONICAL_SCRIPT = path.join(
  REPO_ROOT,
  'integrations/skills/docx/scripts/revisions.py',
);
const BAKED_SCRIPT = path.join(REPO_ROOT, 'api/scripts/revisions.py');
const BUILDER = path.join(REPO_ROOT, 'integrations/skills/docx/scripts/test_revisions.py');

jest.setTimeout(60_000);

function runPython(args: string[]): Promise<{ code: number | null; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn('python3', args, { shell: false });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (d) => (stdout += d));
    child.stderr.on('data', (d) => (stderr += d));
    child.on('error', reject);
    child.on('close', (code) => resolve({ code, stdout, stderr }));
  });
}

describe('revisions engine bridge', () => {
  let workDir: string;
  let fixturePath: string;

  beforeAll(async () => {
    workDir = await fs.mkdtemp(path.join(os.tmpdir(), 'revisions-spec-'));
    fixturePath = path.join(workDir, 'tracked.docx');
    // Build the fixture with the skill's own builder (canonical source).
    const builder = [
      'import sys',
      `sys.path.insert(0, ${JSON.stringify(path.dirname(BUILDER))})`,
      'import test_revisions',
      `test_revisions.build_docx(${JSON.stringify(fixturePath)})`,
    ].join('\n');
    const built = await runPython(['-c', builder]);
    if (built.code !== 0) {
      throw new Error(`fixture build failed: ${built.stderr}`);
    }
  });

  afterAll(async () => {
    await fs.rm(workDir, { recursive: true, force: true });
  });

  it('guard: baked copy is byte-identical to the canonical skill script', async () => {
    const [canonical, baked] = await Promise.all([
      fs.readFile(CANONICAL_SCRIPT),
      fs.readFile(BAKED_SCRIPT),
    ]);
    expect(baked.equals(canonical)).toBe(true);
  });

  it('lists revisions via the real engine (JSON mode)', async () => {
    const result = await listFileRevisions({
      inputPath: fixturePath,
      scriptPath: CANONICAL_SCRIPT,
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const ids = result.value.revisions.map((r) => r.id);
    expect(ids).toContain('1');
    expect(ids).toContain('7');
    const ins = result.value.revisions.find((r) => r.id === '1');
    expect(ins?.type).toBe('ins');
    expect(ins?.text).toContain('beautiful');
    const del = result.value.revisions.find((r) => r.id === '2');
    expect(del?.type).toBe('del');
    expect(del?.text).toContain('stale');
  });

  it('rejects a relative input path', async () => {
    const result = await listFileRevisions({
      inputPath: 'relative/path.docx',
      scriptPath: CANONICAL_SCRIPT,
    });
    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.code).toBe('invalid_input');
    expect(result.status).toBe(400);
  });

  it('reports engine_unavailable for a missing input file', async () => {
    const result = await listFileRevisions({
      inputPath: path.join(workDir, 'nope.docx'),
      scriptPath: CANONICAL_SCRIPT,
    });
    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.code).toBe('engine_unavailable');
    expect(result.status).toBe(503);
  });

  it('reports engine_failed for a non-docx input', async () => {
    const notDocx = path.join(workDir, 'notes.txt');
    await fs.writeFile(notDocx, 'just text, not a zip');
    const result = await listFileRevisions({
      inputPath: notDocx,
      scriptPath: CANONICAL_SCRIPT,
    });
    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.code).toBe('engine_failed');
    expect(result.status).toBe(422);
  });

  it('resolves selected ids and returns valid docx bytes (accept #1)', async () => {
    const result = await resolveFileRevisions({
      inputPath: fixturePath,
      action: 'accept',
      ids: ['1'],
      scriptPath: CANONICAL_SCRIPT,
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.value.resolved).toEqual(['1']);
    // output is a valid zip/docx
    const outPath = path.join(workDir, 'accepted1.docx');
    await fs.writeFile(outPath, result.value.output);
    const relisted = await listFileRevisions({
      inputPath: outPath,
      scriptPath: CANONICAL_SCRIPT,
    });
    expect(relisted.ok).toBe(true);
    if (!relisted.ok) return;
    const remaining = relisted.value.revisions.map((r) => r.id);
    expect(remaining).not.toContain('1');
    expect(remaining).toContain('2');
  });

  it('resolves selected ids (reject #2 restores deleted text)', async () => {
    const result = await resolveFileRevisions({
      inputPath: fixturePath,
      action: 'reject',
      ids: ['2'],
      scriptPath: CANONICAL_SCRIPT,
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.value.resolved).toEqual(['2']);
    const outPath = path.join(workDir, 'rejected2.docx');
    await fs.writeFile(outPath, result.value.output);
    const relisted = await listFileRevisions({
      inputPath: outPath,
      scriptPath: CANONICAL_SCRIPT,
    });
    expect(relisted.ok).toBe(true);
    if (!relisted.ok) return;
    const remaining = relisted.value.revisions.map((r) => r.id);
    expect(remaining).not.toContain('2');
    expect(remaining).toContain('1');
  });

  it('rejects invalid actions at runtime', async () => {
    const result = await resolveFileRevisions({
      inputPath: fixturePath,
      // narrow cast to exercise the runtime guard; TS callers cannot do this
      action: 'delete' as 'accept',
      scriptPath: CANONICAL_SCRIPT,
    });
    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.code).toBe('invalid_input');
  });

  it('rejects ids that fail the pattern guard', async () => {
    const result = await resolveFileRevisions({
      inputPath: fixturePath,
      action: 'accept',
      ids: ['../etc/passwd'],
      scriptPath: CANONICAL_SCRIPT,
    });
    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.code).toBe('invalid_input');
  });
});

describe('resolveLocalInputPath', () => {
  let root: string;

  beforeAll(async () => {
    root = await fs.mkdtemp(path.join(os.tmpdir(), 'revisions-local-'));
    const userDir = path.join(root, 'user1');
    await fs.mkdir(userDir, { recursive: true });
    await fs.writeFile(path.join(userDir, 'abc__doc.docx'), 'x');
  });

  afterAll(async () => {
    await fs.rm(root, { recursive: true, force: true });
  });

  it('maps a local uploads URL path to an absolute disk path', async () => {
    const result = await resolveLocalInputPath({
      file: { filepath: '/uploads/user1/abc__doc.docx' },
      uploadsDir: root,
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.value.inputPath).toBe(path.join(root, 'user1', 'abc__doc.docx'));
  });

  it('rejects paths outside uploads', async () => {
    const result = await resolveLocalInputPath({
      file: { filepath: '/images/user1/abc.png' },
      uploadsDir: root,
    });
    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.code).toBe('invalid_input');
  });

  it('rejects traversal attempts', async () => {
    const result = await resolveLocalInputPath({
      file: { filepath: '/uploads/../etc/passwd' },
      uploadsDir: root,
    });
    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(['invalid_input', 'engine_unavailable']).toContain(result.code);
  });

  it('reports engine_unavailable for a missing file on disk', async () => {
    const result = await resolveLocalInputPath({
      file: { filepath: '/uploads/user1/missing__doc.docx' },
      uploadsDir: root,
    });
    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.code).toBe('engine_unavailable');
  });
});
