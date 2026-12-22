import type { SearchOptions } from './search';
import { executeFileSearchQuery } from './search';

/**
 * Citation anchor contract tests for executeFileSearchQuery.
 *
 * The anchor turn must identify the file_search call within the message so the
 * frontend can bind `turn{N}file{M}` markers to the right attachment's sources
 * (see packages/chat useSearchResultsByTurn and client Web/Context.tsx).
 */

type Hit = [{ page_content: string; metadata: { source: string; page?: number } }, number];

const hit = (source: string, content: string, distance: number, page?: number): Hit => [
  { page_content: content, metadata: { source, ...(page != null ? { page } : {}) } },
  distance,
];

function setup(postResults: Hit[][]) {
  const httpClient = {
    post: jest.fn()
      .mockResolvedValueOnce({ data: postResults[0] })
      .mockResolvedValueOnce({ data: postResults[1] ?? [] }),
  };
  const base = {
    userId: 'user-1',
    files: [{ file_id: 'file-pdf' }, { file_id: 'file-docx' }],
    fileCitations: true,
    ragApiUrl: 'http://rag',
    httpClient,
    generateShortLivedToken: jest.fn(() => 'signed-token'),
    logAxiosError: jest.fn(),
    selectFileCitationSources: jest.requireActual('../citations').selectFileCitationSources,
    logger: { debug: jest.fn() } as unknown as SearchOptions['logger'],
  };
  return { httpClient, base };
}

describe('executeFileSearchQuery citation anchors', () => {
  it('stamps anchors with the call turn ordinal passed by the caller', async () => {
    const { base } = setup([
      [hit('a/invoice.pdf', 'pay within 37 days', 0.4, 1)],
      [hit('b/terms.docx', '11 days notice', 0.4)],
    ]);
    // Built as a variable (not a literal) so the pre-fix signature still accepts it:
    // the pre-fix code ignores turnIndex and emits turn0 -> this assertion is RED pre-fix.
    const options = { ...base, query: 'notice', turnIndex: 1 };
    const [formatted] = await executeFileSearchQuery(options);
    expect(formatted).toContain('turn1file0');
    expect(formatted).not.toContain('turn0file');
  });

  it('keeps turn0 anchors when no ordinal is provided (single-call preservation)', async () => {
    const { base } = setup([[hit('a/invoice.pdf', 'pay within 37 days', 0.4, 1)]]);
    const [formatted] = await executeFileSearchQuery({ ...base, query: 'invoice' });
    expect(formatted).toContain('turn0file0');
  });

  it('emits anchors only for sources passing the citation relevance filter', async () => {
    const { base } = setup([
      [hit('a/invoice.pdf', 'strong match', 0.3, 1), hit('b/terms.docx', 'weak match', 0.7)],
    ]);
    const [formatted] = await executeFileSearchQuery({ ...base, query: 'q' });
    const anchorLines = formatted.split('\n').filter((l) => l.includes('Anchor:'));
    expect(anchorLines).toHaveLength(1);
    expect(anchorLines[0]).toContain('invoice.pdf');
  });

  it('numbers selected sources sequentially in relevance order within one call', async () => {
    const { base } = setup([
      [
        hit('a/invoice.pdf', 'first', 0.5, 1),
        hit('b/terms.docx', 'second', 0.3),
        hit('a/invoice.pdf', 'third', 0.2, 2),
      ],
    ]);
    const [formatted] = await executeFileSearchQuery({ ...base, query: 'q' });
    const anchors = formatted.split('\n').filter((l) => l.includes('Anchor:'));
    // relevance desc: third (0.8) -> terms.docx (0.7) -> first (0.5)
    expect(anchors).toHaveLength(3);
    expect(anchors[0]).toContain('turn0file0');
    expect(anchors[0]).toContain('invoice.pdf');
    expect(anchors[1]).toContain('turn0file1');
    expect(anchors[1]).toContain('terms.docx');
    expect(anchors[2]).toContain('turn0file2');
    expect(anchors[2]).toContain('invoice.pdf');
  });

  it('appends a verbatim-copy citation reminder when citations are enabled', async () => {
    const { base } = setup([[hit('a/invoice.pdf', 'pay within 37 days', 0.4, 1)]]);
    const [formatted] = await executeFileSearchQuery({ ...base, query: 'q', turnIndex: 1 });
    // RED pre-fix: no reminder line exists yet.
    expect(formatted).toContain('copying their Anchor tokens verbatim');
    expect(formatted.toLowerCase()).toContain('bracketed');
    // the reminder example carries this call's own turn ordinal:
    expect(formatted).toContain('turn1file0');
  });

  it('carries the call turn ordinal in the artifact for the frontend attachment map', async () => {
    const { base } = setup([[hit('a/invoice.pdf', 'pay within 37 days', 0.4, 1)]]);
    const [, artifact] = await executeFileSearchQuery({ ...base, query: 'q', turnIndex: 7 });
    expect(artifact?.file_search?.turnIndex).toBe(7);
  });

  it('defaults the artifact turn ordinal to 0 when none is provided', async () => {
    const { base } = setup([[hit('a/invoice.pdf', 'pay within 37 days', 0.4, 1)]]);
    const [, artifact] = await executeFileSearchQuery({ ...base, query: 'q' });
    expect(artifact?.file_search?.turnIndex).toBe(0);
  });

  it('reminder tells the model to re-search rather than cite earlier-message anchors', async () => {
    const { base } = setup([[hit('a/invoice.pdf', 'pay within 37 days', 0.4, 1)]]);
    const [formatted] = await executeFileSearchQuery({ ...base, query: 'q', turnIndex: 0 });
    // RED pre-Part-C: no cross-turn guidance exists yet.
    expect(formatted).toContain('earlier message');
    expect(formatted).toContain('call file_search again');
  });

  it('omits the citation reminder when fileCitations is disabled', async () => {
    const { base } = setup([[hit('a/invoice.pdf', 'pay within 37 days', 0.4, 1)]]);
    const [formatted] = await executeFileSearchQuery({
      ...base,
      query: 'q',
      fileCitations: false,
    });
    expect(formatted).not.toContain('Anchor:');
    expect(formatted).not.toContain('copying their Anchor tokens verbatim');
  });
});
