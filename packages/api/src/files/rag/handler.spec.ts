import {
  createFileSearchHandler,
  createFileSearchTurnTracker,
  parseFileSearchInvocation,
  resolveFileSearchTurnOffset,
} from './handler';

describe('createFileSearchTurnTracker', () => {
  it('assigns increasing ordinals in invocation order', () => {
    const tracker = createFileSearchTurnTracker();
    expect(tracker.next()).toBe(0);
    expect(tracker.next()).toBe(1);
    expect(tracker.next()).toBe(2);
  });

  it('keeps the original ordinal when the same toolCallId invokes again (retry/resume)', () => {
    const tracker = createFileSearchTurnTracker();
    expect(tracker.next('call-a')).toBe(0);
    expect(tracker.next('call-b')).toBe(1);
    expect(tracker.next('call-a')).toBe(0);
    expect(tracker.next('call-c')).toBe(2);
  });

  it('does not let unkeyed calls collide with keyed ones', () => {
    const tracker = createFileSearchTurnTracker();
    expect(tracker.next('call-a')).toBe(0);
    expect(tracker.next()).toBe(1);
    expect(tracker.next('call-a')).toBe(0);
  });

  it('starts at the given offset so follow-up requests continue conversation ordinals', () => {
    const tracker = createFileSearchTurnTracker(7);
    expect(tracker.next('call-a')).toBe(7);
    expect(tracker.next('call-b')).toBe(8);
    expect(tracker.next('call-a')).toBe(7);
  });
});

describe('resolveFileSearchTurnOffset', () => {
  it('returns 0 for new or missing conversation ids without counting', async () => {
    const countPriorCalls = jest.fn().mockResolvedValue(5);
    await expect(resolveFileSearchTurnOffset({ conversationId: 'new', countPriorCalls })).resolves.toBe(0);
    await expect(resolveFileSearchTurnOffset({ conversationId: undefined, countPriorCalls })).resolves.toBe(0);
    await expect(resolveFileSearchTurnOffset({ conversationId: '', countPriorCalls })).resolves.toBe(0);
    expect(countPriorCalls).not.toHaveBeenCalled();
  });

  it('returns the persisted prior-call count for follow-up requests', async () => {
    const countPriorCalls = jest.fn().mockResolvedValue(7);
    await expect(
      resolveFileSearchTurnOffset({ conversationId: 'convo-1', countPriorCalls }),
    ).resolves.toBe(7);
    expect(countPriorCalls).toHaveBeenCalledWith('convo-1');
  });

  it('propagates count failures instead of silently restarting ordinals at 0', async () => {
    const countPriorCalls = jest.fn().mockRejectedValue(new Error('db down'));
    await expect(
      resolveFileSearchTurnOffset({ conversationId: 'convo-1', countPriorCalls }),
    ).rejects.toThrow('db down');
  });
});

describe('parseFileSearchInvocation', () => {
  it('reads the query from plain structured input', () => {
    expect(parseFileSearchInvocation({ query: 'invoice terms' })).toEqual({
      query: 'invoice terms',
      toolCallId: undefined,
    });
  });

  it('reads query and id from a raw ToolCall-shaped input', () => {
    const input = { id: 'call-1', name: 'file_search', args: { query: 'notice' }, type: 'tool_call' };
    expect(parseFileSearchInvocation(input)).toEqual({ query: 'notice', toolCallId: 'call-1' });
  });

  it('prefers the runnable config toolCall id when present', () => {
    const input = { id: 'call-1', args: { query: 'notice' } };
    expect(parseFileSearchInvocation(input, { toolCall: { id: 'call-config' } })).toEqual({
      query: 'notice',
      toolCallId: 'call-config',
    });
  });

  it('reads the config id for plain input and tolerates non-object input', () => {
    expect(parseFileSearchInvocation({ query: 'q' }, { toolCall: { id: 'call-9' } })).toEqual({
      query: 'q',
      toolCallId: 'call-9',
    });
    expect(parseFileSearchInvocation('a string')).toEqual({
      query: undefined,
      toolCallId: undefined,
    });
  });
});

describe('createFileSearchHandler', () => {
  const setup = () => {
    const httpClient = {
      post: jest.fn().mockResolvedValue({
        data: [[{ page_content: 'pay within 37 days', metadata: { source: 'a/invoice.pdf', page: 1 } }, 0.4]],
      }),
    };
    const deps = {
      userId: 'user-1',
      files: [{ file_id: 'file-pdf' }],
      fileCitations: true,
      ragApiUrl: 'http://rag',
      httpClient,
      generateShortLivedToken: jest.fn(() => 'signed-token'),
      logAxiosError: jest.fn(),
      selectFileCitationSources: jest.requireActual('../citations').selectFileCitationSources,
      logger: { debug: jest.fn() },
    };
    return { httpClient, deps };
  };

  it('stamps successive invocations with increasing turn ordinals', async () => {
    const { deps } = setup();
    const handler = createFileSearchHandler(deps);
    const [first] = await handler({ query: 'invoice' });
    const [second] = await handler({ query: 'invoice' });
    expect(first).toContain('turn0file0');
    expect(second).toContain('turn1file0');
  });

  it('reuses the ordinal when the same toolCallId invokes again', async () => {
    const { deps } = setup();
    const handler = createFileSearchHandler(deps);
    const toolCall = { id: 'call-a', name: 'file_search', args: { query: 'invoice' } };
    const [first] = await handler(toolCall);
    const [second] = await handler({ query: 'other' }, undefined, { toolCall: { id: 'call-b' } });
    const [retried] = await handler(toolCall);
    expect(first).toContain('turn0file0');
    expect(second).toContain('turn1file0');
    expect(retried).toContain('turn0file0');
  });

  it('stamps anchors from the turnOffset when provided (follow-up request)', async () => {
    const { deps } = setup();
    const handler = createFileSearchHandler({ ...deps, turnOffset: 7 });
    const [first] = await handler({ query: 'invoice' });
    const [second] = await handler({ query: 'invoice' });
    expect(first).toContain('turn7file0');
    expect(second).toContain('turn8file0');
    // the artifact carries the same ordinal for the frontend attachment map
    const [, artifact] = await handler({ query: 'invoice' });
    expect(artifact?.file_search?.turnIndex).toBe(9);
  });

  it('uses a provided shared tracker instead of creating its own', async () => {
    const { deps } = setup();
    const shared = createFileSearchTurnTracker(40);
    const handler = createFileSearchHandler({ ...deps, tracker: shared });
    const [first] = await handler({ query: 'invoice' });
    expect(first).toContain('turn40file0');
    // the shared tracker advanced: a second handler with the same tracker continues
    const handler2 = createFileSearchHandler({ ...deps, tracker: shared });
    const [second] = await handler2({ query: 'invoice' });
    expect(second).toContain('turn41file0');
  });

  it('rejects empty queries through the existing validation path', async () => {
    const { deps, httpClient } = setup();
    const handler = createFileSearchHandler(deps);
    const [message] = await handler({ query: '   ' });
    expect(message).toContain('non-empty query');
    expect(httpClient.post).not.toHaveBeenCalled();
  });
});
