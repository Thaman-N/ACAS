import { z } from 'zod';
import { Tools } from 'librechat-data-provider';
import type { JsonSchemaType, LCToolRegistry } from '@librechat/agents';
import type { TCustomConfig, TPlugin } from 'librechat-data-provider';
import { toToolParameters } from './schema';

export const documentRenderArguments: z.ZodType<{ file_id: string }> = z
  .object({
    file_id: z
      .string()
      .min(1)
      .max(256)
      .regex(/^[A-Za-z0-9_-]+$/)
      .describe(
        'Published LibreChat file_id from an authorized attachment; not a sandbox object ID or path.',
      ),
  })
  .strict();

export const DocumentRenderToolDefinition: {
  name: Tools.render_document;
  description: string;
  parameters: JsonSchemaType;
  responseFormat: 'content_and_artifact';
  toolType: 'builtin';
} = {
  name: Tools.render_document,
  description:
    'Convert an existing published DOCX or PPTX attachment to PDF. Requires Run Code on this agent. Supply its LibreChat file_id, not a path or URL. The PDF is created in the code sandbox and queued for normal attachment publication; do not claim a download is available before publication completes. Do not automatically retry a failed conversion or storage operation.',
  parameters: toToolParameters(documentRenderArguments) as JsonSchemaType,
  responseFormat: 'content_and_artifact',
  toolType: 'builtin',
};

export function createDocumentRenderRegistry(
  tools: readonly string[] | undefined,
  config: TCustomConfig['documentRendering'],
): LCToolRegistry {
  return new Map(
    config?.enabled === true && tools?.includes(Tools.render_document) === true
      ? [[Tools.render_document, DocumentRenderToolDefinition]]
      : [],
  );
}

export function filterDocumentRenderPlugins(
  plugins: TPlugin[],
  config: TCustomConfig['documentRendering'],
): TPlugin[] {
  return config?.enabled === true
    ? plugins
    : plugins.filter((plugin) => plugin.pluginKey !== Tools.render_document);
}

export function getDocumentRenderCatalogTools(
  included: string[],
  filtered: string[],
): Array<{ type: 'function'; function: typeof DocumentRenderToolDefinition }> {
  if (
    included.length > 0
      ? !included.includes(Tools.render_document)
      : filtered.includes(Tools.render_document)
  )
    return [];
  return [{ type: 'function' as const, function: DocumentRenderToolDefinition }];
}
