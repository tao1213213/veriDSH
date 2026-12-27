/**
 * Verified overflow-recovery policy for compaction-basic.
 *
 * Wraps the same verified `CompactionPolicy` adapter the cordis root exports,
 * but keeps one policy per (compactor, agent) and lets the cut-retry path
 * charge a failed recovery attempt explicitly (`chargeFailure`).
 */
import { CompactionPolicy } from '@deepseek-ai/cordis/src/verified/compaction-policy.ts'
import { DshRuntime } from '@deepseek-ai/cordis/src/verified/runtime.ts'
import { dshModule } from '@deepseek-ai/cordis/src/verified/wasm.ts'

/** Policy operation id pinned by the verified compaction adapter (`compaction.min.js`). */
const COMPACTION_POLICY_OPERATION = 194

const policies = new WeakMap<object, WeakMap<object, CompactionPolicy>>()

function policyFor(compactor: object, agent: object): CompactionPolicy {
  let byAgent = policies.get(compactor)
  if (byAgent === undefined) {
    byAgent = new WeakMap()
    policies.set(compactor, byAgent)
  }
  let policy = byAgent.get(agent)
  if (policy === undefined) {
    policy = new CompactionPolicy(new DshRuntime(dshModule()), COMPACTION_POLICY_OPERATION)
    byAgent.set(agent, policy)
  }
  return policy
}

/**
 * Begin one overflow-recovery attempt; the settle closure confirms whether the
 * surface was replaced (or the request was cancelled) before retrying.
 */
export function beginOverflowRetry(
  compactor: object, agent: object, limit: number, before: number,
): ((after: number, cancelled: boolean) => boolean) | undefined {
  if (limit === 0) return undefined
  const policy = policyFor(compactor, agent)
  const attempt = policy.beginOverflow(limit, before)
  if (attempt === undefined) return undefined
  return (after, cancelled) => policy.settleOverflow(attempt, after, cancelled)
}

/**
 * Begin one overflow-recovery attempt whose settle charges the attempt even
 * when recovery made no durable progress (the cut-reply retry is unconditional).
 */
export function beginChargedOverflowRetry(
  compactor: object, agent: object, limit: number, before: number,
): ((after: number, cancelled: boolean) => boolean) | undefined {
  if (limit === 0) return undefined
  const policy = policyFor(compactor, agent)
  const attempt = policy.beginOverflow(limit, before)
  if (attempt === undefined) return undefined
  return (after, cancelled) => policy.settleOverflow(attempt, after, cancelled, true)
}

/** Start a fresh overflow-recovery sequence for one agent. */
export function resetOverflowRetry(compactor: object, agent: object): void {
  policyFor(compactor, agent).resetOverflow()
}
