/**
 * `loadTools` is the shared boundary every runtime crosses to equip
 * `file_search` and `execute_code` — agents, and the Assistants required-action
 * flow through `processRequiredActions`, which never passes the agent capability
 * filter. Before this gate, a role with `FILE_SEARCH.USE` or `RUN_CODE.USE` set
 * to false still got the tool: the permission was stored and served, never
 * checked.
 */

const { createServer } = require('node:http');
const { Readable } = require('node:stream');
const {
  fetch: undiciFetch,
  FormData: UndiciFormData,
  getGlobalDispatcher,
  setGlobalDispatcher,
  ProxyAgent,
} = require('undici');

const mockGetFiles = jest.fn();
const mockGetDownloadStream = jest.fn();
const mockWriteSandboxFile = jest.fn(async ({ file_path }) => ({
  session_id: 'code-session',
  files: [{ id: 'pdf-output', name: file_path.slice('/mnt/data/'.length) }],
}));
const mockGetRoleByName = jest.fn();
const mockPrimeSearchFiles = jest.fn(async () => ({ files: [], toolContext: undefined }));
const mockPrimeCodeFiles = jest.fn(async () => ({ files: [], toolContext: undefined }));
const mockCreateFileSearchTool = jest.fn(async () => ({ name: 'file_search' }));
const mockCountFileSearchCalls = jest.fn(async () => 3);
const mockCreateCodeExecutionTool = jest.fn(() => ({ name: 'execute_code' }));

jest.mock('@librechat/data-schemas', () => ({
  ...jest.requireActual('@librechat/data-schemas'),
  logger: { debug: jest.fn(), info: jest.fn(), warn: jest.fn(), error: jest.fn() },
}));

jest.mock('@librechat/agents', () => ({
  ...jest.requireActual('@librechat/agents'),
  createCodeExecutionTool: (...args) => mockCreateCodeExecutionTool(...args),
}));

jest.mock('~/models', () => ({
  ...jest.requireActual('~/models'),
  getRoleByName: (...args) => mockGetRoleByName(...args),
  getFiles: (...args) => mockGetFiles(...args),
  countFileSearchCalls: (...args) => mockCountFileSearchCalls(...args),
}));

jest.mock('~/server/services/Files/strategies', () => ({
  getStrategyFunctions: () => ({ getDownloadStream: (...args) => mockGetDownloadStream(...args) }),
}));

jest.mock('~/server/services/Config', () => ({
  ...jest.requireActual('~/server/services/Config'),
  checkCapability: jest.fn(async () => false),
  getMCPServerTools: jest.fn(async () => ({})),
}));

jest.mock('./fileSearch', () => ({
  primeFiles: (...args) => mockPrimeSearchFiles(...args),
  createFileSearchTool: (...args) => mockCreateFileSearchTool(...args),
}));

jest.mock('~/server/services/Files/Code/process', () => ({
  primeFiles: (...args) => mockPrimeCodeFiles(...args),
  writeSandboxFile: (...args) => mockWriteSandboxFile(...args),
}));

const { Tools, Permissions, PermissionTypes } = require('librechat-data-provider');
const { logger } = require('@librechat/data-schemas');
const { loadTools } = require('./handleTools');

/** Role document shape `checkAccess` reads; both role-gated tools granted. */
const buildRole = (overrides = {}) => ({
  name: 'USER',
  permissions: {
    [PermissionTypes.FILE_SEARCH]: { [Permissions.USE]: true },
    [PermissionTypes.RUN_CODE]: { [Permissions.USE]: true },
    ...overrides,
  },
});

const deny = (permissionType) =>
  mockGetRoleByName.mockResolvedValue(
    buildRole({ [permissionType]: { [Permissions.USE]: false } }),
  );

/** `loadTools` takes the request under a nested `options` key — passing `req` at
 * the top level silently skips every `options.req`-guarded branch. */
const buildOptions = (tools = [Tools.file_search]) => ({
  user: 'user-1',
  tools,
  options: {
    req: { user: { id: 'user-1', role: 'USER' }, config: {}, app: { locals: {} } },
  },
});

const loadedNames = async (tools) => {
  const { loadedTools } = await loadTools(buildOptions(tools));
  return loadedTools.map((tool) => tool.name);
};

describe('loadTools — tool role permission gate', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockGetRoleByName.mockResolvedValue(buildRole());
  });

  it('equips file_search when the role permits it', async () => {
    expect(await loadedNames([Tools.file_search])).toContain(Tools.file_search);
  });

  it('continues citation ordinals after prior calls for follow-up requests', async () => {
    const options = buildOptions([Tools.file_search]);
    options.options.req.body = { conversationId: 'convo-1' };
    const { loadTools: load } = require('./handleTools');
    await load(options);
    expect(mockCountFileSearchCalls).toHaveBeenCalledWith({
      user: 'user-1',
      conversationId: 'convo-1',
    });
    expect(mockCreateFileSearchTool).toHaveBeenCalledWith(
      expect.objectContaining({ tracker: expect.anything() }),
    );
  });

  it('shares one citation tracker across loadTools runs within a request', async () => {
    const options = buildOptions([Tools.file_search]);
    options.options.req.body = { conversationId: 'convo-1' };
    const { loadTools: load } = require('./handleTools');
    await load(options);
    await load(options);
    // the prior-call count is queried once per request, not once per loadTools run
    expect(mockCountFileSearchCalls).toHaveBeenCalledTimes(1);
    const trackers = mockCreateFileSearchTool.mock.calls.map((c) => c[0].tracker);
    expect(trackers.length).toBe(2);
    expect(trackers[0]).toBeDefined();
    expect(trackers[1]).toBe(trackers[0]);
  });

  it('starts citation ordinals at 0 when the request has no conversation id', async () => {
    expect(await loadedNames([Tools.file_search])).toContain(Tools.file_search);
    expect(mockCountFileSearchCalls).not.toHaveBeenCalled();
    expect(mockCreateFileSearchTool).toHaveBeenCalledWith(
      expect.objectContaining({ tracker: expect.anything() }),
    );
  });

  it('does not equip file_search when the role denies it', async () => {
    deny(PermissionTypes.FILE_SEARCH);

    expect(await loadedNames([Tools.file_search])).not.toContain(Tools.file_search);
    /** The tool must not even be constructed — a denied user should never get a
     * tool that merely fails later. */
    expect(mockCreateFileSearchTool).not.toHaveBeenCalled();
  });

  it('equips execute_code when the role permits it', async () => {
    expect(await loadedNames([Tools.execute_code])).toContain(Tools.execute_code);
  });

  /** The Assistants required-action flow reaches this loader directly, so
   *  `RUN_CODE` has to be enforced here and not only on the tool-call route. */
  it('does not equip execute_code when the role denies it', async () => {
    deny(PermissionTypes.RUN_CODE);

    expect(await loadedNames([Tools.execute_code])).not.toContain(Tools.execute_code);
    expect(mockCreateCodeExecutionTool).not.toHaveBeenCalled();
  });

  it('denies only the tool whose permission is missing', async () => {
    deny(PermissionTypes.RUN_CODE);

    const names = await loadedNames([Tools.file_search, Tools.execute_code]);
    expect(names).toContain(Tools.file_search);
    expect(names).not.toContain(Tools.execute_code);
  });

  it('logs the denial with the permission type and user', async () => {
    deny(PermissionTypes.FILE_SEARCH);

    await loadTools(buildOptions([Tools.file_search]));

    expect(logger.warn).toHaveBeenCalledWith(expect.stringContaining(PermissionTypes.FILE_SEARCH));
    expect(logger.warn).toHaveBeenCalledWith(expect.stringContaining('user-1'));
  });

  it('denies when the role lookup itself throws', async () => {
    mockGetRoleByName.mockRejectedValue(new Error('role lookup failed'));

    /** Fail closed: an unreachable role store must not hand out the tools. */
    const names = await loadedNames([Tools.file_search, Tools.execute_code]);
    expect(names).not.toContain(Tools.file_search);
    expect(names).not.toContain(Tools.execute_code);
    expect(logger.error).toHaveBeenCalled();
  });
});

describe('loadTools — GitHub comparison execution eligibility', () => {
  it.each([undefined, new Map()])(
    'does not load an unregistered model-emitted compare call (%p)',
    async (toolRegistry) => {
      const params = buildOptions(['github_compare']);
      params.options.req.config.githubCompare = { enabled: true };
      params.options.toolRegistry = toolRegistry;
      const { loadedTools } = await loadTools(params);
      expect(loadedTools).toEqual([]);
    },
  );
  it('does not load a stale registered comparison when the request disables it', async () => {
    const params = buildOptions(['github_compare']);
    params.options.toolRegistry = new Map([['github_compare', { name: 'github_compare' }]]);
    params.options.req.config.githubCompare = { enabled: false };
    const { loadedTools } = await loadTools(params);
    expect(loadedTools).toEqual([]);
  });
  it('loads the published SDK tool without code capability or workspace admission', async () => {
    const params = buildOptions(['github_compare']);
    params.options.toolRegistry = new Map([['github_compare', { name: 'github_compare' }]]);
    params.options.req.config.githubCompare = { enabled: true };
    const { loadedTools } = await loadTools(params);
    const { GitHubCompareTool } = require('@librechat/agents');
    expect(loadedTools).toHaveLength(1);
    expect(loadedTools[0]).toBeInstanceOf(GitHubCompareTool);
    expect(mockPrimeCodeFiles).not.toHaveBeenCalled();
  });
});

describe('loadTools — document rendering execution eligibility', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockGetRoleByName.mockResolvedValue(buildRole());
  });

  function renderOptions() {
    const params = buildOptions([Tools.render_document]);
    params.agent = { id: 'documents', tools: [Tools.execute_code, Tools.render_document] };
    params.options.codeExecutionAvailable = true;
    return params;
  }

  it('uploads directly to the renderer even when the default dispatcher is a proxy', async () => {
    const bytes = Buffer.from('PK\x03\x04PRIVATE_OFFICE_FIXTURE');
    const pdf = Buffer.from('%PDF-1.7\nfixture\n%%EOF');
    let uploaded = Buffer.alloc(0);
    let proxyConnections = 0;
    const origin = createServer((req, res) => {
      const chunks = [];
      req.on('data', (chunk) => chunks.push(chunk));
      req.on('end', () => {
        uploaded = Buffer.concat(chunks);
        res.writeHead(200, { 'content-type': 'application/pdf' });
        res.end(pdf);
      });
    });
    const proxy = createServer((_req, res) => res.writeHead(502).end());
    proxy.on('connect', (_req, socket) => {
      proxyConnections++;
      socket.end('HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n');
    });
    await Promise.all(
      [origin, proxy].map(
        (server) => new Promise((resolve) => server.listen(0, '127.0.0.1', resolve)),
      ),
    );
    const previousFetch = global.fetch;
    const previousFormData = global.FormData;
    const previousDispatcher = getGlobalDispatcher();
    const proxyDispatcher = new ProxyAgent(`http://127.0.0.1:${proxy.address().port}`);
    setGlobalDispatcher(proxyDispatcher);
    // Keep fetch/FormData in the same implementation inside Jest's VM.
    global.fetch = undiciFetch;
    global.FormData = UndiciFormData;
    try {
      mockGetFiles.mockResolvedValue([
        {
          file_id: 'office-input',
          user: 'user-1',
          source: 'local',
          filepath: '/uploads/input.docx',
          filename: 'input.docx',
          type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        },
      ]);
      mockGetDownloadStream.mockImplementation(async () => Readable.from([bytes]));
      const params = renderOptions();
      params.options.req.config.documentRendering = {
        ...config,
        baseUrl: `http://127.0.0.1:${origin.address().port}`,
        timeoutMs: 2000,
      };
      params.options.toolRegistry = new Map([
        [Tools.render_document, { name: Tools.render_document }],
      ]);
      const { loadedTools } = await loadTools(params);
      const result = await loadedTools[0].invoke({
        type: 'tool_call',
        id: 'render-proxy-check',
        name: Tools.render_document,
        args: { file_id: 'office-input' },
      });
      expect(proxyConnections).toBe(0);
      expect(result.artifact?.__librechat_file_authoring).toBe(true);
      expect(uploaded.toString('latin1')).toContain(bytes.toString('latin1'));
    } finally {
      global.fetch = previousFetch;
      global.FormData = previousFormData;
      setGlobalDispatcher(previousDispatcher);
      await proxyDispatcher.close();
      await Promise.all(
        [origin, proxy].map((server) => {
          server.closeAllConnections();
          return new Promise((resolve) => server.close(resolve));
        }),
      );
    }
  });

  const config = {
    enabled: true,
    baseUrl: 'http://renderer:3000',
    timeoutMs: 60000,
    maxFileBytes: 20 * 1024 * 1024,
  };
  it.each([undefined, new Map()])(
    'does not load an unregistered model-emitted render call (%p)',
    async (toolRegistry) => {
      const params = renderOptions();
      params.options.req.config.documentRendering = config;
      params.options.toolRegistry = toolRegistry;
      const { loadedTools } = await loadTools(params);
      expect(loadedTools).toEqual([]);
    },
  );
  it('does not load a stale registered render tool when the request disables it', async () => {
    const params = renderOptions();
    params.options.toolRegistry = new Map([['render_document', { name: 'render_document' }]]);
    params.options.req.config.documentRendering = { ...config, enabled: false };
    const { loadedTools } = await loadTools(params);
    expect(loadedTools).toEqual([]);
  });
  it('does not load render_document when the role denies RUN_CODE', async () => {
    deny(PermissionTypes.RUN_CODE);
    const params = renderOptions();
    params.options.toolRegistry = new Map([['render_document', { name: 'render_document' }]]);
    params.options.req.config.documentRendering = config;
    const { loadedTools } = await loadTools(params);
    expect(loadedTools).toEqual([]);
  });
  it('loads render_document when enabled, registered, and permitted', async () => {
    const params = renderOptions();
    params.options.toolRegistry = new Map([['render_document', { name: 'render_document' }]]);
    params.options.req.config.documentRendering = config;
    const { loadedTools } = await loadTools(params);
    expect(loadedTools).toHaveLength(1);
    expect(loadedTools[0].name).toBe(Tools.render_document);
  });
});
