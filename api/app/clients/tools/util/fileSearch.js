const axios = require('axios');
const { logger } = require('@librechat/data-schemas');
const { tool } = require('@librechat/agents/langchain/tools');
const {
  logAxiosError,
  selectFileCitationSources,
  generateShortLivedToken,
  createFileSearchHandler,
} = require('@librechat/api');
const { Tools, EToolResources } = require('librechat-data-provider');
const { filterFilesByAgentAccess } = require('~/server/services/Files/permissions');
const { getFiles } = require('~/models');

const fileSearchJsonSchema = {
  type: 'object',
  properties: {
    query: {
      type: 'string',
      description:
        "A natural language query to search for relevant information in the files. Be specific and use keywords related to the information you're looking for. The query will be used for semantic similarity matching against the file contents.",
    },
  },
  required: ['query'],
};

/**
 *
 * @param {Object} options
 * @param {ServerRequest} options.req
 * @param {Agent['tool_resources']} options.tool_resources
 * @param {string} [options.agentId] - The agent ID for file access control
 * @param {string} [options.agentResourceType] - Permission resource type for the authorized agent route
 * @returns {Promise<{
 *   files: Array<{ file_id: string; filename: string; fromAgent: boolean }>,
 *   toolContext: string
 * }>}
 */
const primeFiles = async (options) => {
  const { tool_resources, req, agentId, agentResourceType } = options;
  const file_ids = tool_resources?.[EToolResources.file_search]?.file_ids ?? [];
  const agentResourceIds = new Set(file_ids);
  const resourceFiles = tool_resources?.[EToolResources.file_search]?.files ?? [];

  // Get all files first
  const allFiles = (await getFiles({ file_id: { $in: file_ids } }, null, { text: 0 })) ?? [];

  // Filter by access if user and agent are provided
  let dbFiles;
  if (req?.user?.id && agentId) {
    dbFiles = await filterFilesByAgentAccess({
      files: allFiles,
      userId: req.user.id,
      role: req.user.role,
      agentId,
      resourceType: agentResourceType,
    });
  } else {
    dbFiles = allFiles;
  }

  dbFiles = dbFiles.concat(resourceFiles);

  let toolContext = `- Note: Semantic search is available through the ${Tools.file_search} tool but no files are currently loaded. Request the user to upload documents to search through.`;

  const files = [];
  for (let i = 0; i < dbFiles.length; i++) {
    const file = dbFiles[i];
    if (!file) {
      continue;
    }
    if (i === 0) {
      toolContext = `- Note: Use the ${Tools.file_search} tool to find relevant information within:`;
    }
    toolContext += `\n\t- ${file.filename}${
      agentResourceIds.has(file.file_id) ? '' : ' (just attached by user)'
    }`;
    files.push({
      file_id: file.file_id,
      filename: file.filename,
      fromAgent: agentResourceIds.has(file.file_id),
    });
  }

  return { files, toolContext };
};

/**
 *
 * @param {Object} options
 * @param {AppConfig} [options.appConfig]
 * @param {string} options.userId
 * @param {Array<{ file_id: string; filename: string; fromAgent?: boolean }>} options.files
 * @param {string} [options.entity_id]
 * @param {boolean} [options.fileCitations=false] - Whether to include citation instructions
 * @returns
 */
const createFileSearchTool = async ({
  userId,
  files,
  entity_id,
  fileCitations = false,
  appConfig,
  turnOffset = 0,
  tracker,
}) => {
  return tool(
    createFileSearchHandler({
      userId,
      files,
      entity_id,
      fileCitations,
      appConfig,
      turnOffset,
      tracker,
      ragApiUrl: process.env.RAG_API_URL,
      httpClient: axios,
      generateShortLivedToken,
      logAxiosError,
      selectFileCitationSources,
      logger,
    }),
    {
      name: Tools.file_search,
      responseFormat: 'content_and_artifact',
      description: `Performs semantic search across attached "${Tools.file_search}" documents using natural language queries. This tool analyzes the content of uploaded files to find relevant information, quotes, and passages that best match your query. Use this to extract specific information or find relevant sections within the available documents.${
        fileCitations
          ? `

**CITE FILE SEARCH RESULTS — REQUIRED FORMAT:**
After each statement derived from file content, append that source's citation marker VERBATIM from the tool result's "Anchor:" line, including the leading backslash. Marker format: \\ue202turnNfileM — one backslash, then "ue202", then "turn", the file_search call number N, "file", and the source index M.
- Copy the token exactly. Example: tool result "Anchor: \\ue202turn0file0 (document.pdf)" -> write "...statement... \\ue202turn0file0".
- Each file_search call has its own turn number: the first call's anchors read turn0file0, turn0file1, ...; the second call's read turn1file0, turn1file1, .... Use the anchors from the call that returned the source.
- Citations only render in the message whose file_search calls produced the anchors. In a follow-up message, if you cite file content (for example when drafting from earlier findings), call file_search again in THIS message for each source you cite and use the fresh anchors from those calls — markers copied from an earlier message's tool results will not render.
- Mention the filename in your text before the marker.
- Do NOT write bracketed labels such as [Source: file.pdf] or "Anchor: turn0file0" — without the leading backslash-ue202 prefix they are NOT citations and will not render.
- NEVER use markdown links or footnotes; do NOT substitute characters like †.
- Multiple sources for one statement: \\ue200\\ue202turn0file0\\ue202turn0file1\\ue201`
          : ''
      }`,
      schema: fileSearchJsonSchema,
    },
  );
};

module.exports = { createFileSearchTool, primeFiles, fileSearchJsonSchema };
