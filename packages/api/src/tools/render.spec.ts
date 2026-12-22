import { Readable } from 'node:stream';
import { createServer } from 'node:http';
import { Tools } from 'librechat-data-provider';
import {
  buildDocumentRenderContext,
  convertOfficeDocument,
  createDocumentRenderTool,
  openAuthorizedRenderFile,
  renderPublishedDocument,
  renderStoredFileToPdf,
} from './render';
import { createDocumentRenderRegistry } from './renderSchema';

const docx = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document';
const pptx = 'application/vnd.openxmlformats-officedocument.presentationml.presentation';
const pdf = Buffer.from('%PDF-1.7\nsynthetic fixture\n%%EOF');
const config = { baseUrl: 'http://renderer:3000', timeoutMs: 500, maxFileBytes: 1024 };
const input = () => Readable.from([Buffer.from('PK\x03\x04synthetic fixture')]);
const success = () => new Response(pdf, { headers: { 'content-type': 'application/pdf' } });

function setup(overrides = {}) {
  const fetch = jest.fn(async (_url: string, _init?: RequestInit) => success());
  return {
    fetch,
    options: {
      config,
      fetch,
      filename: 'contract.docx',
      mimeType: docx,
      input: input(),
      ...overrides,
    },
  };
}

describe('openAuthorizedRenderFile', () => {
  function setupOpen(overrides = {}) {
    const file = {
      file_id: 'published-file',
      user: 'user-1',
      tenantId: 'tenant-a',
      source: 'local',
      filepath: '/uploads/user-1/contract.docx',
      filename: 'contract.docx',
      type: docx,
      ...overrides,
    };
    return {
      fileId: 'published-file',
      user: { userId: 'user-1', tenantId: 'tenant-a' },
      getFile: jest.fn(async () => file),
      accessDeps: {
        getAgents: jest.fn(async () => []),
        getResourcePermissionsMap: jest.fn(async () => new Map<string, number>()),
      },
      openStream: jest.fn(async () => input()),
    };
  }
  it('checks the published record before opening the configured storage stream', async () => {
    const options = setupOpen();
    const opened = await openAuthorizedRenderFile(options);
    expect(options.getFile).toHaveBeenCalledWith('published-file');
    expect(options.openStream).toHaveBeenCalledWith(await options.getFile());
    expect(opened).toMatchObject({ filename: 'contract.docx', mimeType: docx });
    opened?.input.destroy();
  });
  it.each([{ tenantId: 'other-tenant' }, { user: 'other-user' }, { user: null }])(
    'denies unauthorized records before storage IO (%j)',
    async (override) => {
      const options = setupOpen(override);
      await expect(openAuthorizedRenderFile(options)).resolves.toBeNull();
      expect(options.openStream).not.toHaveBeenCalled();
    },
  );
  it.each(['text', 'openai', 'azure'])(
    'does not reinterpret %s storage as original Office bytes',
    async (source) => {
      const options = setupOpen({ source });
      await expect(openAuthorizedRenderFile(options)).resolves.toBeNull();
      expect(options.openStream).not.toHaveBeenCalled();
    },
  );
  it.each([{ filename: 'script.docm' }, { type: 'text/plain' }, { filename: 'broken\r\n.docx' }])(
    'rejects unsupported metadata before storage IO (%j)',
    async (override) => {
      const options = setupOpen(override);
      await expect(openAuthorizedRenderFile(options)).resolves.toBeNull();
      expect(options.openStream).not.toHaveBeenCalled();
    },
  );
  it('uses only a safe basename for stored nested artifact names', async () => {
    const options = setupOpen({ filename: 'nested/contract.docx' });
    const opened = await openAuthorizedRenderFile(options);
    expect(opened?.filename).toBe('contract.docx');
    opened?.input.destroy();
  });
  it('does not open storage for a missing file or cancelled request', async () => {
    const options = { ...setupOpen(), getFile: jest.fn(async () => null) };
    await expect(openAuthorizedRenderFile(options)).resolves.toBeNull();
    expect(options.openStream).not.toHaveBeenCalled();
    const cancelled = { ...setupOpen(), signal: AbortSignal.abort() };
    await expect(openAuthorizedRenderFile(cancelled)).rejects.toThrow();
    expect(cancelled.getFile).not.toHaveBeenCalled();
    expect(cancelled.openStream).not.toHaveBeenCalled();
  });
});

describe('renderPublishedDocument', () => {
  function setupRender() {
    const openFile = jest.fn(async (_fileId: string, _signal?: AbortSignal) => ({
      input: input(),
      filename: 'contract.docx',
      mimeType: docx,
    }));
    const writeFile = jest.fn(
      async ({ file_path }: { file_path: string; content: Buffer; signal?: AbortSignal }) => ({
        session_id: 'genuine-code-session',
        files: [{ id: 'pdf-object', name: file_path.slice('/mnt/data/'.length) }],
      }),
    );
    return {
      fileId: 'published-file',
      config,
      fetch: jest.fn(async () => success()),
      openFile,
      writeFile,
    };
  }

  it('authorizes the published input, converts it, and returns genuine host file refs without PDF bytes', async () => {
    const options = setupRender();
    const result = await renderPublishedDocument(options);
    expect(options.openFile).toHaveBeenCalledWith('published-file', undefined);
    expect(options.writeFile).toHaveBeenCalledWith(
      expect.objectContaining({
        file_path: expect.stringMatching(/^\/mnt\/data\/rendered-[0-9a-f-]+\.pdf$/),
        content: pdf,
      }),
    );
    expect(result).toMatchObject({
      ok: true,
      artifact: {
        __librechat_file_authoring: true,
        created: true,
        session_id: 'genuine-code-session',
        files: [{ id: 'pdf-object' }],
      },
    });
    expect(JSON.stringify(result)).not.toContain(pdf.toString('base64'));
    expect(JSON.stringify(result)).not.toContain('synthetic fixture');
  });

  it.each(['missing', 'denied', 'unsupported-source'])(
    'does not contact renderer or writer for an unavailable %s file',
    async () => {
      const options = { ...setupRender(), openFile: jest.fn(async () => null) };
      await expect(renderPublishedDocument(options)).resolves.toEqual({
        ok: false,
        error: 'file_unavailable',
      });
      expect(options.fetch).not.toHaveBeenCalled();
      expect(options.writeFile).not.toHaveBeenCalled();
    },
  );

  it('does not publish a failed conversion', async () => {
    const options = {
      ...setupRender(),
      fetch: jest.fn(async () => new Response('private failure', { status: 500 })),
    };
    await expect(renderPublishedDocument(options)).resolves.toEqual({
      ok: false,
      error: 'conversion_failed',
    });
    expect(options.writeFile).not.toHaveBeenCalled();
  });

  it.each([
    null,
    { session_id: 'session', files: [] },
    { session_id: 'session', files: [{ id: 'wrong', name: 'unrelated.pdf' }] },
    { session_id: 'session', files: [], artifact_delivery: { code: 'artifact_delivery_failed' } },
  ])('does not claim success when stored output is unconfirmed (%j)', async (value) => {
    const options = { ...setupRender(), writeFile: jest.fn(async () => value) };
    await expect(renderPublishedDocument(options)).resolves.toEqual({
      ok: false,
      error: 'publication_failed',
    });
  });

  it('does not declare success for partial delivery even when the PDF reference exists', async () => {
    const options = {
      ...setupRender(),
      writeFile: jest.fn(async ({ file_path }: { file_path: string }) => ({
        session_id: 'genuine-code-session',
        files: [{ id: 'pdf-object', name: file_path.slice('/mnt/data/'.length) }],
        artifact_delivery: { code: 'artifact_delivery_failed' },
      })),
    };
    await expect(renderPublishedDocument(options)).resolves.toEqual({
      ok: false,
      error: 'publication_failed',
    });
  });

  it('does not return a success artifact after cancellation during the write', async () => {
    const controller = new AbortController();
    const options = {
      ...setupRender(),
      signal: controller.signal,
      writeFile: jest.fn(async ({ file_path }: { file_path: string }) => {
        controller.abort();
        return {
          session_id: 'genuine-code-session',
          files: [{ id: 'pdf-object', name: file_path.slice('/mnt/data/'.length) }],
        };
      }),
    };
    await expect(renderPublishedDocument(options)).resolves.toEqual({
      ok: false,
      error: 'cancelled',
    });
    expect(options.writeFile).toHaveBeenCalledTimes(1);
  });

  it('sanitizes input lookup and writer exceptions', async () => {
    const lookup = {
      ...setupRender(),
      openFile: jest.fn(async () => {
        throw new Error('private storage address');
      }),
    };
    await expect(renderPublishedDocument(lookup)).resolves.toEqual({
      ok: false,
      error: 'file_unavailable',
    });
    const writer = {
      ...setupRender(),
      writeFile: jest.fn(async () => {
        throw new Error('JWT or storage details');
      }),
    };
    await expect(renderPublishedDocument(writer)).resolves.toEqual({
      ok: false,
      error: 'publication_failed',
    });
  });

  it('propagates cancellation and never starts an already cancelled tool', async () => {
    const controller = new AbortController();
    controller.abort();
    const options = { ...setupRender(), signal: controller.signal };
    await expect(renderPublishedDocument(options)).resolves.toEqual({
      ok: false,
      error: 'cancelled',
    });
    expect(options.openFile).not.toHaveBeenCalled();
    expect(options.writeFile).not.toHaveBeenCalled();
  });
});

describe('convertOfficeDocument', () => {
  it('round-trips a real multipart upload and chunked PDF response', async () => {
    let received = Buffer.alloc(0);
    let requestPath: string | undefined;
    let contentType: string | undefined;
    const server = createServer((req, res) => {
      requestPath = req.url;
      contentType = req.headers['content-type'];
      const chunks: Buffer[] = [];
      req.on('data', (chunk: Buffer) => chunks.push(chunk));
      req.on('end', () => {
        received = Buffer.concat(chunks);
        res.writeHead(200, { 'content-type': 'application/pdf' });
        res.write(pdf.subarray(0, 10));
        res.end(pdf.subarray(10));
      });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
    try {
      const address = server.address();
      if (!address || typeof address === 'string') throw new Error('Missing test listener');
      const { options } = setup({
        config: { ...config, baseUrl: `http://127.0.0.1:${address.port}`, timeoutMs: 2000 },
        fetch: globalThis.fetch,
      });
      await expect(convertOfficeDocument(options)).resolves.toEqual({ ok: true, pdf });
      expect(requestPath).toBe('/forms/libreoffice/convert');
      expect(contentType).toMatch(/^multipart\/form-data; boundary=/);
      expect(received.toString()).toContain('name="files"; filename="contract.docx"');
      expect(received.includes(Buffer.from('PK\x03\x04synthetic fixture'))).toBe(true);
    } finally {
      server.closeAllConnections();
      await new Promise<void>((resolve, reject) =>
        server.close((error) => (error ? reject(error) : resolve())),
      );
    }
  });
  it.each([
    ['contract.docx', docx],
    ['slides.pptx', pptx],
  ])('uploads %s to the fixed renderer and returns PDF bytes', async (filename, mimeType) => {
    const { fetch, options } = setup({ filename, mimeType });
    await expect(convertOfficeDocument(options)).resolves.toEqual({ ok: true, pdf });
    expect(fetch).toHaveBeenCalledTimes(1);
    const [url, init] = fetch.mock.calls[0];
    expect(url).toBe('http://renderer:3000/forms/libreoffice/convert');
    expect(init?.method).toBe('POST');
    expect(init?.redirect).toBe('error');
    const body = init?.body as FormData;
    const file = body.get('files') as File;
    expect(file.name).toBe(filename);
    expect(Buffer.from(await file.arrayBuffer())).toEqual(
      Buffer.from('PK\x03\x04synthetic fixture'),
    );
  });

  it.each([
    { filename: '../contract.docx' },
    { filename: 'a\\contract.docx' },
    { filename: 'contract.docm' },
    { filename: 'contract.docx', mimeType: 'text/html' },
    { filename: 'a\r\nb.docx' },
    { input: Readable.from([Buffer.from('not an Office ZIP')]) },
    { input: Readable.from([Buffer.alloc(0)]) },
    { input: Readable.from([Buffer.alloc(1025)]) },
  ])('rejects invalid/oversized input before any network call (%j)', async (override) => {
    const { fetch, options } = setup(override);
    await expect(convertOfficeDocument(options)).resolves.toEqual({
      ok: false,
      error: 'invalid_input',
    });
    expect(fetch).not.toHaveBeenCalled();
    expect(options.input.destroyed).toBe(true);
  });

  it.each([
    new Response('private upstream detail', { status: 500 }),
    new Response('redirect', { status: 302, headers: { location: 'http://outside.test' } }),
    new Response('<html>not a PDF</html>', { headers: { 'content-type': 'text/html' } }),
    new Response('not a PDF', { headers: { 'content-type': 'application/pdf' } }),
    new Response('%PDF-1.7\ntruncated', { headers: { 'content-type': 'application/pdf' } }),
    new Response(Buffer.alloc(1025), { headers: { 'content-type': 'application/pdf' } }),
  ])(
    'rejects renderer errors and invalid/oversized PDF output without leaking details',
    async (response) => {
      const { options } = setup({ fetch: jest.fn(async () => response) });
      await expect(convertOfficeDocument(options)).resolves.toEqual({
        ok: false,
        error: 'conversion_failed',
      });
    },
  );

  it('bounds chunked output without trusting its content-length', async () => {
    let cancelled = false;
    const response = new Response(
      new ReadableStream({
        start(controller) {
          controller.enqueue(pdf);
          controller.enqueue(Buffer.alloc(1025));
        },
        cancel() {
          cancelled = true;
        },
      }),
      { headers: { 'content-type': 'application/pdf', 'content-length': '1' } },
    );
    const { options } = setup({ fetch: jest.fn(async () => response) });
    await expect(convertOfficeDocument(options)).resolves.toEqual({
      ok: false,
      error: 'conversion_failed',
    });
    expect(cancelled).toBe(true);
  });

  it('does not send a pre-cancelled request and closes its input', async () => {
    const { fetch, options } = setup({ signal: AbortSignal.abort() });
    await expect(convertOfficeDocument(options)).resolves.toEqual({
      ok: false,
      error: 'cancelled',
    });
    expect(fetch).not.toHaveBeenCalled();
    expect(options.input.destroyed).toBe(true);
  });

  it('aborts a stalled input stream within the whole-operation budget', async () => {
    const source = new Readable({ read() {} });
    const { fetch, options } = setup({ input: source, config: { ...config, timeoutMs: 20 } });
    await expect(convertOfficeDocument(options)).resolves.toEqual({ ok: false, error: 'timeout' });
    expect(source.destroyed).toBe(true);
    expect(fetch).not.toHaveBeenCalled();
  });

  it('cancels a stalled PDF body on the operation deadline', async () => {
    let cancelled = false;
    const response = new Response(
      new ReadableStream({
        start(controller) {
          controller.enqueue(pdf);
        },
        cancel() {
          cancelled = true;
        },
      }),
      { headers: { 'content-type': 'application/pdf' } },
    );
    const { options } = setup({
      config: { ...config, timeoutMs: 100 },
      fetch: jest.fn(async () => response),
    });
    await expect(convertOfficeDocument(options)).resolves.toEqual({ ok: false, error: 'timeout' });
    expect(cancelled).toBe(true);
  });

  it('propagates caller cancellation while reading the PDF and closes its body', async () => {
    const controller = new AbortController();
    let cancelled = false;
    const response = new Response(
      new ReadableStream({
        start(stream) {
          stream.enqueue(pdf);
        },
        cancel() {
          cancelled = true;
        },
      }),
      { headers: { 'content-type': 'application/pdf' } },
    );
    const { options } = setup({
      signal: controller.signal,
      fetch: jest.fn(async () => {
        setTimeout(() => controller.abort(), 10);
        return response;
      }),
    });
    await expect(convertOfficeDocument(options)).resolves.toEqual({
      ok: false,
      error: 'cancelled',
    });
    expect(cancelled).toBe(true);
  });

  it('sanitizes transport exceptions and closes the input', async () => {
    const { options } = setup({
      fetch: jest.fn(async () => {
        throw new Error('credentials and internal URL');
      }),
    });
    await expect(convertOfficeDocument(options)).resolves.toEqual({
      ok: false,
      error: 'conversion_failed',
    });
    expect(options.input.destroyed).toBe(true);
  });

  it.each([
    'file:///etc/passwd',
    'http://user:secret@renderer:3000',
    'http://renderer:3000/path',
    'http://renderer:3000/?token=secret',
  ])('rejects invalid renderer origins (%s)', async (baseUrl) => {
    const { fetch, options } = setup({ config: { ...config, baseUrl } });
    await expect(convertOfficeDocument(options)).resolves.toEqual({
      ok: false,
      error: 'not_configured',
    });
    expect(fetch).not.toHaveBeenCalled();
  });
});

describe('document render tool factory', () => {
  const enabledConfig = { ...config, enabled: true };
  const storedFile = {
    file_id: 'published-file',
    user: 'user-1',
    tenantId: 'tenant-a',
    source: 'local',
    filepath: '/uploads/user-1/contract.docx',
    filename: 'contract.docx',
    type: docx,
  };
  const registry = () => createDocumentRenderRegistry([Tools.render_document], enabledConfig);

  function setup(overrides = {}) {
    const dynamicToolContextMap: Record<string, unknown> = {};
    const options = {
      config: enabledConfig,
      toolRegistry: registry(),
      codeExecutionAvailable: true,
      selectedTools: [Tools.execute_code, Tools.render_document],
      user: { userId: 'user-1', role: 'USER', tenantId: 'tenant-a' },
      availableFiles: [storedFile],
      dynamicToolContextMap,
      getFile: jest.fn(async () => storedFile),
      accessDeps: {
        getAgents: jest.fn(async () => []),
        getResourcePermissionsMap: jest.fn(async () => new Map<string, number>()),
      },
      openStream: jest.fn(async () => input()),
      fetch: jest.fn(async () => success()),
      writeFile: jest.fn(async ({ file_path }: { file_path: string }) => ({
        session_id: 'genuine-code-session',
        files: [{ id: 'pdf-object', name: file_path.slice('/mnt/data/'.length) }],
      })),
      ...overrides,
    };
    return { options, dynamicToolContextMap };
  }

  it.each([
    { config: undefined },
    { config: { ...enabledConfig, enabled: false } },
    { toolRegistry: undefined },
    { toolRegistry: new Map() },
    { codeExecutionAvailable: undefined },
    { codeExecutionAvailable: false },
    { selectedTools: undefined },
    { selectedTools: [Tools.execute_code] },
    { user: { userId: undefined, role: 'USER', tenantId: 'tenant-a' } },
  ])(
    'is hidden and non-executable without opt-in, registry authority, or identity (%j)',
    (override) => {
      const { options } = setup(override);
      expect(createDocumentRenderTool(options)).toBeNull();
    },
  );

  it('exposes the strict schema and metadata-only host artifact result with trusted session context', async () => {
    const { options, dynamicToolContextMap } = setup();
    const tool = createDocumentRenderTool(options);
    expect(tool?.name).toBe(Tools.render_document);
    expect(tool?.responseFormat).toBe('content_and_artifact');
    expect(dynamicToolContextMap[Tools.render_document]).toContain('published-file');

    const injectedFiles = [{ id: 'input-ref', name: 'contract.docx', storage_session_id: 's-1' }];
    const result = (await tool?.invoke({ file_id: 'published-file' }, {
      toolCall: {
        id: 'call-render',
        session_id: 'trusted-session',
        _injected_files: injectedFiles,
        _runtime_session_hint: 'trusted-hint',
      },
    } as never)) as { content?: unknown; artifact?: Record<string, unknown> };
    expect(options.getFile).toHaveBeenCalledWith('published-file');
    expect(options.openStream).toHaveBeenCalledTimes(1);
    expect(options.fetch).toHaveBeenCalledTimes(1);
    expect(options.writeFile).toHaveBeenCalledWith(
      expect.objectContaining({
        file_path: expect.stringMatching(/^\/mnt\/data\/rendered-[0-9a-f-]+\.pdf$/),
        content: pdf,
        session_id: 'trusted-session',
        files: injectedFiles,
        runtime_session_hint: 'trusted-hint',
      }),
    );
    expect(result.artifact).toMatchObject({
      __librechat_file_authoring: true,
      created: true,
      bytes_written: pdf.length,
      session_id: 'genuine-code-session',
      files: [{ id: 'pdf-object' }],
    });
    expect(String(result.content)).toMatch(/queued/i);
    expect(String(result.content)).not.toMatch(/\b(published|delivered)\b/i);
    expect(JSON.stringify(result)).not.toContain('synthetic fixture');
  });

  it('rejects model-supplied paths or session overrides through the strict schema', async () => {
    const { options } = setup();
    const tool = createDocumentRenderTool(options);
    await expect(
      tool?.invoke({ file_id: '../contract.docx' }, { toolCall: { id: 'call-1' } } as never),
    ).rejects.toThrow(/expected schema/i);
    await expect(
      tool?.invoke(
        { file_id: 'published-file', session_id: 'forged', url: 'http://outside.test' },
        { toolCall: { id: 'call-2' } } as never,
      ),
    ).rejects.toThrow(/expected schema/i);
    expect(options.getFile).not.toHaveBeenCalled();
    expect(options.fetch).not.toHaveBeenCalled();
  });

  it('denies cross-tenant access before storage, renderer, or writer IO', async () => {
    const { options } = setup({ user: { userId: 'user-1', role: 'USER', tenantId: 'tenant-b' } });
    const tool = createDocumentRenderTool(options);
    const result = (await tool?.invoke({ file_id: 'published-file' }, {
      toolCall: { id: 'call-deny' },
    } as never)) as { content?: unknown; artifact?: unknown };
    expect(options.openStream).not.toHaveBeenCalled();
    expect(options.fetch).not.toHaveBeenCalled();
    expect(options.writeFile).not.toHaveBeenCalled();
    expect(result.artifact).toBeUndefined();
    expect(String(result.content)).toContain('unavailable or you do not have access');
  });

  it.each([
    {
      name: 'conversion failure',
      options: {
        fetch: jest.fn(async () => new Response('private renderer body', { status: 500 })),
      },
    },
    {
      name: 'publication failure',
      options: {
        writeFile: jest.fn(async () => ({ session_id: 'session', files: [] })),
      },
    },
    {
      name: 'storage exception',
      options: {
        openStream: jest.fn(async () => {
          throw new Error('private storage path and token');
        }),
      },
    },
  ])(
    'returns sanitized model text for $name without an artifact',
    async ({ options: override }) => {
      const { options } = setup(override);
      const tool = createDocumentRenderTool(options);
      const result = (await tool?.invoke({ file_id: 'published-file' }, {
        toolCall: { id: 'call-fail' },
      } as never)) as { content?: unknown; artifact?: unknown };
      expect(result.artifact).toBeUndefined();
      expect(String(result.content)).not.toMatch(/private|token|\/uploads|renderer/i);
    },
  );

  it('stops on run cancellation before storage, renderer, or writer IO', async () => {
    const controller = new AbortController();
    const { options } = setup({
      getFile: jest.fn(async () => {
        controller.abort();
        return storedFile;
      }),
    });
    const tool = createDocumentRenderTool(options);
    await expect(
      tool?.invoke({ file_id: 'published-file' }, {
        signal: controller.signal,
        toolCall: { id: 'call-cancel' },
      } as never),
    ).rejects.toThrow('Aborted');
    expect(options.getFile).toHaveBeenCalledTimes(1);
    expect(options.openStream).not.toHaveBeenCalled();
    expect(options.fetch).not.toHaveBeenCalled();
    expect(options.writeFile).not.toHaveBeenCalled();
  });
});

describe('buildDocumentRenderContext', () => {
  it('lists only unique renderable authorized file IDs with safe basenames', () => {
    const context = buildDocumentRenderContext([
      { file_id: 'doc-1', filename: 'nested/contract.docx', type: docx, source: 'local' },
      { file_id: 'doc-1', filename: 'duplicate.docx', type: docx, source: 'local' },
      { file_id: 'slides-1', filename: 'deck\\slides.pptx', type: pptx, source: 's3' },
      { file_id: 'note-1', filename: 'note.txt', type: 'text/plain', source: 'local' },
      { file_id: 'text-1', filename: 'copy.docx', type: docx, source: 'text' },
      { file_id: 'openai-1', filename: 'remote.docx', type: docx, source: 'openai' },
      { file_id: '../bad', filename: 'bad.docx', type: docx, source: 'local' },
      { file_id: 'bad-name', filename: 'line\nbreak.docx', type: docx, source: 'local' },
      null,
    ]);
    expect(context).toContain('- doc-1 (contract.docx)');
    expect(context).toContain('- slides-1 (slides.pptx)');
    expect(context).not.toContain('duplicate.docx');
    expect(context).not.toContain('note-1');
    expect(context).not.toContain('text-1');
    expect(context).not.toContain('openai-1');
    expect(context).not.toContain('../bad');
    expect(context).not.toContain('bad-name');
    expect(buildDocumentRenderContext([])).toBe('');
  });
});


describe('renderStoredFileToPdf', () => {
  const file = { filename: 'contract.docx', type: docx };
  const openStream = () => Promise.resolve(input());

  it('returns 503 when rendering is not configured', async () => {
    const result = await renderStoredFileToPdf({ file, config: null, openStream, fetch: jest.fn() });
    expect(result).toEqual({ ok: false, status: 503, error: 'Document rendering is not configured' });
    const disabled = await renderStoredFileToPdf({
      file,
      config: { ...config, enabled: false },
      openStream,
      fetch: jest.fn(),
    });
    expect(disabled).toMatchObject({ ok: false, status: 503 });
  });

  it('returns 415 for non-office files without opening a stream', async () => {
    const stream = jest.fn(async () => input());
    const result = await renderStoredFileToPdf({
      file: { filename: 'notes.txt', type: 'text/plain' },
      config,
      openStream: stream,
      fetch: jest.fn(),
    });
    expect(result).toEqual({ ok: false, status: 415, error: 'File type is not renderable' });
    expect(stream).not.toHaveBeenCalled();
  });

  it('returns 404 when the file content stream is unavailable', async () => {
    const result = await renderStoredFileToPdf({
      file,
      config,
      openStream: async () => null,
      fetch: jest.fn(),
    });
    expect(result).toEqual({ ok: false, status: 404, error: 'File content is unavailable' });
  });

  it('maps renderer failures to safe statuses', async () => {
    const failing = jest.fn(async () => new Response('private upstream detail', { status: 500 }));
    const result = await renderStoredFileToPdf({ file, config, openStream, fetch: failing });
    expect(result).toEqual({ ok: false, status: 502, error: 'Document rendering failed' });
    expect(JSON.stringify(result)).not.toContain('private upstream detail');
  });

  it('returns the rendered PDF on success', async () => {
    const { fetch } = setup();
    const result = await renderStoredFileToPdf({ file, config, openStream, fetch });
    expect(result).toEqual({ ok: true, pdf });
  });
});
