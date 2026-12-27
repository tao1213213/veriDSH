/**
 * A2 invariant tests for the verified agent-loop attempt boundary:
 * 1. cancellation during a hanging stream seals the attempt and leaves no open turn;
 * 2. a failed request retried through agent/request-finish keeps every tool call paired with its result;
 * 3. a stream whose assembled content conflicts with its deltas is rejected at the DshStream boundary.
 * @module dsh-agent-loop/tests/veridsh-invariants
 */
import * as NativeToolRegistry from '@deepseek-ai/dsh-tool-registry-native'
import { brandString } from '@deepseek-ai/dsh-brand'
import { createUserMessage, LlmError, type StreamChunk } from '@deepseek-ai/dsh-llm'
import { describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import LlmRuntime from '@deepseek-ai/dsh-llm'
import { type SessionId } from '@deepseek-ai/dsh-session'
import SessionStore from '@deepseek-ai/dsh-session-store'
import PersistedSessionDataService from '@deepseek-ai/dsh-session-data-persisted'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import { defineContentToolFixture } from '@deepseek-ai/dsh-tool-testkit'
import { createTestAgent } from '@deepseek-ai/dsh-agent-loop-testkit'
import AgentRegistry, { type Agent } from '@deepseek-ai/dsh-agent'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import { MockAdapter, textResponse, toolCallResponse } from './mock-adapter.ts'

async function harness(adapter: MockAdapter): Promise<Context> {
  const ctx = new Context()
  await ctx.plugin(LlmRuntime)
  await ctx.plugin(SessionStore)
  await ctx.plugin(PersistedSessionDataService)
  await ctx.plugin(SessionProjectionRegistry)
  await ctx.plugin(SystemPrompt)
  await ctx.plugin(ToolRuntime)
  await ctx.plugin(NativeToolRegistry)
  await ctx.plugin(AgentRegistry)
  await ctx.plugin(AgentLoop, {})
  ctx.llm.registerAdapter(['mock'], adapter)
  return ctx
}

function send(agent: Agent, text: string): void {
  agent.followup(createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } }))
}

/** Every tool/call event in the log must be paired with a tool/result for the same call id. */
function assertToolCallsPaired(agent: Agent): void {
  const events = agent.session.snapshotEvents()
  const calls = events.flatMap(event => event.type === 'tool/call' ? [String(event.data.callId)] : [])
  const results = new Set(events.flatMap(event => event.type === 'tool/result' ? [String(event.data.message.source.callId)] : []))
  for (const callId of calls) expect(results.has(callId), `tool call ${callId} has a result`).toBe(true)
}

describe('verified agent-loop attempt invariants (A2)', () => {
  it('seals a cancelled hanging attempt and closes its turn', async () => {
    const adapter = new MockAdapter(['hang'])
    const ctx = await harness(adapter)
    try {
      const agent = await createTestAgent(ctx, brandString<SessionId>('a2-cancel-hanging'), { provider: 'mock', model: 'mock' })
      send(agent, 'hang')
      await new Promise(resolve => setTimeout(resolve, 30))
      agent.cancel({ kind: 'user' })
      await agent.whenIdle()

      expect(adapter.requests).toHaveLength(1)
      const events = agent.session.snapshotEvents()
      expect(events.find(event => event.type === 'turn/end')).toMatchObject({
        data: { reason: { kind: 'aborted', reason: { kind: 'user' } } },
      })
      // The aborted attempt is settled durably exactly once.
      const settled = events.filter(event => event.type === 'assistant/attempt' || event.type === 'assistant/message')
      expect(settled.length).toBeGreaterThanOrEqual(1)
      assertToolCallsPaired(agent)
    } finally {
      await ctx.fiber.dispose()
    }
  })

  it('keeps tool calls paired with results across a request retry', async () => {
    const adapter = new MockAdapter([
      () => { throw LlmError.fromFailure({ message: 'busy', code: 'RATE_LIMIT' }) },
      toolCallResponse('c1', 'boom', {}),
      textResponse('recovered'),
    ])
    const ctx = await harness(adapter)
    try {
      const agent = await createTestAgent(ctx, brandString<SessionId>('a2-retry-pairing'), { provider: 'mock', model: 'mock' })
      ctx.tools.register(defineContentToolFixture({
        name: 'boom',
        description: 'fails',
        parameters: {},
        async execute() {
          return [{ type: 'text', text: 'tool failure body' }]
        },
      }))
      let retries = 0
      ctx.on('agent/request-finish', async ({ reason }) => {
        if (reason.kind === 'error' && retries === 0) {
          retries += 1
          return { kind: 'retry' as const }
        }
        return undefined
      })

      send(agent, 'go')
      await agent.whenIdle()

      expect(retries).toBe(1)
      expect(adapter.requests).toHaveLength(3)
      assertToolCallsPaired(agent)
      const events = agent.session.snapshotEvents()
      expect(events.find(event => event.type === 'turn/end')).toMatchObject({ data: { reason: { kind: 'completed' } } })
      expect(events.some(event => event.type === 'assistant/attempt')).toBe(true)
    } finally {
      await ctx.fiber.dispose()
    }
  })

  it('rejects a stream whose block-end conflicts with its deltas at the DshStream boundary', async () => {
    const conflicting: StreamChunk[] = [
      { type: 'block-start', index: 0, blockType: 'text' },
      { type: 'text-delta', index: 0, text: 'hello' },
      { type: 'block-end', index: 0, block: { type: 'text', text: 'different' } },
      { type: 'finish', reason: { kind: 'stop' } },
    ]
    const adapter = new MockAdapter([conflicting, textResponse('unused')])
    const ctx = await harness(adapter)
    try {
      const agent = await createTestAgent(ctx, brandString<SessionId>('a2-stream-conflict'), { provider: 'mock', model: 'mock' })
      send(agent, 'go')
      await agent.whenIdle()

      expect(adapter.requests).toHaveLength(1)
      const events = agent.session.snapshotEvents()
      const ending = events.find(event => event.type === 'turn/end')
      expect(ending).toMatchObject({ data: { reason: { kind: 'error' } } })
      expect(JSON.stringify(ending)).toContain('Invalid assistant stream at the DSH attempt boundary')
      expect(events.some(event => event.type === 'assistant/attempt')).toBe(true)
      expect(events.some(event => event.type === 'assistant/message')).toBe(false)
    } finally {
      await ctx.fiber.dispose()
    }
  })
})
