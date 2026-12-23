import { useAtom } from 'jotai';
import { Shield, ShieldOff } from 'lucide-react';
import { TooltipAnchor } from '@librechat/client';
import { bypassToolApprovalAtom } from '~/store/bypassToolApproval';
import { useLocalize } from '~/hooks';
import { cn } from '~/utils';

/**
 * Header toggle for skipping tool-approval prompts. When active, agent runs
 * send `bypassToolApproval: true` and the backend skips HITL wiring entirely.
 * Persisted to localStorage via the atom. Only relevant for the agents endpoint.
 */
export function BypassToolApproval() {
  const localize = useLocalize();
  const [bypass, setBypass] = useAtom(bypassToolApprovalAtom);

  const label = localize('com_ui_bypass_tool_approval');
  const hint = localize('com_ui_bypass_tool_approval_hint');

  return (
    <TooltipAnchor
      description={bypass ? hint : label}
      render={
        <button
          onClick={() => setBypass((prev) => !prev)}
          aria-label={label}
          aria-pressed={bypass}
          className={cn(
            'border-border-light text-text-primary rounded-theme-control inline-flex size-9 shrink-0 items-center justify-center border transition-all ease-in-out',
            bypass
              ? 'bg-surface-active'
              : 'bg-presentation hover:bg-surface-active-alt shadow-xs',
          )}
        >
          {bypass ? (
            <ShieldOff className="icon-md" aria-hidden="true" />
          ) : (
            <Shield className="icon-md" aria-hidden="true" />
          )}
        </button>
      }
    />
  );
}
