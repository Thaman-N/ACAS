import { Tools } from 'librechat-data-provider';
import {
  documentRenderArguments,
  DocumentRenderToolDefinition,
  createDocumentRenderRegistry,
  filterDocumentRenderPlugins,
  getDocumentRenderCatalogTools,
} from './renderSchema';

const config = {
  enabled: true,
  baseUrl: 'http://renderer:3000',
  timeoutMs: 60000,
  maxFileBytes: 20 * 1024 * 1024,
};

describe('document rendering schema and catalog', () => {
  it('only accepts an opaque published file ID, never model-controlled paths, URLs or identities', () => {
    expect(documentRenderArguments.parse({ file_id: 'abc-123_456' })).toEqual({
      file_id: 'abc-123_456',
    });
    for (const value of [
      {},
      { file_id: '' },
      { file_id: '../doc.docx' },
      { file_id: 'http://outside.test' },
      { file_id: { $ne: null } },
      { file_id: 'a', user_id: 'another-user' },
      { file_id: 'a', url: 'http://outside.test' },
      { file_id: 'a'.repeat(257) },
    ]) {
      expect(documentRenderArguments.safeParse(value).success).toBe(false);
    }
  });
  it('shares the strict argument contract with model-facing definitions', () => {
    expect(DocumentRenderToolDefinition.name).toBe(Tools.render_document);
    expect(DocumentRenderToolDefinition.parameters).toMatchObject({
      type: 'object',
      required: ['file_id'],
      additionalProperties: false,
    });
    expect(Object.keys(DocumentRenderToolDefinition.parameters.properties ?? {})).toEqual([
      'file_id',
    ]);
  });
  it('only registers an explicitly selected and enabled tool', () => {
    expect(createDocumentRenderRegistry([Tools.render_document], undefined).size).toBe(0);
    expect(
      createDocumentRenderRegistry([Tools.render_document], { ...config, enabled: false }).size,
    ).toBe(0);
    expect(createDocumentRenderRegistry([], config).size).toBe(0);
    expect(
      createDocumentRenderRegistry([Tools.render_document], config).get(Tools.render_document),
    ).toEqual(DocumentRenderToolDefinition);
  });
  it('hides the catalog item when disabled and preserves other tools', () => {
    const tools = [
      { name: 'Render Document', pluginKey: Tools.render_document },
      { name: 'Calculator', pluginKey: 'calculator' },
    ];
    expect(filterDocumentRenderPlugins(tools, undefined)).toEqual([tools[1]]);
    expect(filterDocumentRenderPlugins(tools, { ...config, enabled: false })).toEqual([tools[1]]);
    expect(filterDocumentRenderPlugins(tools, config)).toEqual(tools);
  });
  it('honors the existing include/filter catalog settings', () => {
    expect(getDocumentRenderCatalogTools([], [])).toHaveLength(1);
    expect(getDocumentRenderCatalogTools(['calculator'], [])).toEqual([]);
    expect(getDocumentRenderCatalogTools([], [Tools.render_document])).toEqual([]);
    expect(
      getDocumentRenderCatalogTools([Tools.render_document], [Tools.render_document]),
    ).toHaveLength(1);
  });
});
