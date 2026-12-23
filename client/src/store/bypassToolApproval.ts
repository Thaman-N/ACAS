import { createStorageAtom } from '~/store/jotai-utils';

/** When true, tool-approval prompts are skipped for all agent runs (user opted out). */
export const bypassToolApprovalAtom = createStorageAtom<boolean>('bypassToolApproval', false);
