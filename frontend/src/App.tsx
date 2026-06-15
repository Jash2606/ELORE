import { useState, useEffect, useCallback } from 'react'

// ── Types ────────────────────────────────────────────────────────────────────

type Tier = 'HIGH' | 'MEDIUM' | 'LOW' | 'ABSTAIN'
type RunKind = 'v1' | 'v2' | 'v2_ablation' | 'heldout' | 'heldout_ablation'
type QStatus = 'not_started' | 'investigated' | 'learned'

interface Question { id: string; text: string; channel: string; asker: string; qclass?: string; is_held_out?: boolean | number }
interface Evidence { chunk_id: string; source_id: string; source_type: string; text: string; score: number; via: string }
interface ReasoningStep { step_no: number; stage: string; input: string; output: string; evidence_ids: string[]; checks_run: string[]; check_results: Record<string, boolean> }
interface RootCause { terminal_entity_id: string | null; ordered_path: string[]; grounded: boolean; answer_complete: boolean; validated: boolean }
interface InvestigationSession { id: string; question_id: string; run_kind: RunKind; classification: { qclass: string; confidence: number }; retrieved_chunks: Evidence[]; visited_nodes: string[]; visited_edges: { source: string; target: string; rel_type: string }[]; reasoning_steps: ReasoningStep[]; root_cause: RootCause; lessons_used: string[]; confidence_tier: Tier; confidence_score: number; abstained: boolean; answer_text: string; elapsed_ms: number }
interface Scores { coverage: number | null; root_cause: number | null; similarity: number | null; response_time_s?: number }
interface GapAnalysis { learning_event_id: string; missing_evidence?: string[]; reasoning_gap?: string; root_cause_gap?: string; ai_root_cause?: string; expert_root_cause?: string; stopped_at_symptom?: boolean; severity?: string }
interface Lesson { id: string; directive: string; entity_free: boolean; procedure?: { checks?: { name: string; type: string }[]; directives?: { directive_text: string }[] } }
interface GroundTruth { available: boolean; text?: string; true_root_cause?: string }
interface GeneralizationProbe { error?: string; _label?: string; found_real_cause?: boolean; confidence_tier?: Tier; scores?: Scores }
interface MetricEntry { question_id?: string; run_kind: string; name: string; value: number }

interface LearnResult {
  case_id: string; question_id: string
  lesson_id: string; lesson_directive: string; lesson_entity_free: boolean
  lesson_procedure: { checks?: { name: string; type: string }[]; directives?: { directive_text: string }[] } | null
  gap: GapAnalysis
  report: { v1: Scores; v2: Scores; v2_ablation?: Scores; deltas: { coverage: number; root_cause: number; similarity: number }; ablation_delta: Record<string, number>; gap_closure: number }
  attribution_chain: { helpful: boolean; lesson_necessary: boolean }
  v1_session: InvestigationSession; v2_session: InvestigationSession
  expert: { text: string; true_root_cause: string; evidence_set: string[] }
  generalization_probe?: GeneralizationProbe
}

// ── Wizard state ──────────────────────────────────────────────────────────────

type Step = 'idle' | 'v1_running' | 'v1_ready' | 'expert' | 'learning' | 'done'

interface WizardState {
  step: Step; questionId: string; questionText: string
  v1: InvestigationSession | null
  expertText: string; expertRootCause: string
  result: LearnResult | null; error: string | null
}

const INIT: WizardState = { step: 'idle', questionId: '', questionText: '', v1: null, expertText: '', expertRootCause: '', result: null, error: null }

// ── API ───────────────────────────────────────────────────────────────────────

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) throw new Error(`${res.status}: ${(await res.text().catch(() => res.statusText)).slice(0, 200)}`)
  return res.json() as Promise<T>
}
const GET = <T,>(p: string) => apiFetch<T>(`/api${p}`)
const POST = <T,>(p: string, body?: unknown) =>
  apiFetch<T>(`/api${p}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: body !== undefined ? JSON.stringify(body) : undefined })

// ── Helpers ───────────────────────────────────────────────────────────────────

const TIER: Record<string, string> = { HIGH: '#10b981', MEDIUM: '#f59e0b', LOW: '#ef4444', ABSTAIN: '#6b7280' }
const SRC: Record<string, string> = { slack: '#3b82f6', jira: '#f97316', wiki: '#8b5cf6', commit: '#10b981', postmortem: '#ef4444', ci: '#64748b', project: '#ec4899', release: '#06b6d4' }

const tC = (t: string) => TIER[t?.toUpperCase()] ?? '#6b7280'
const sC = (t: string) => SRC[t?.toLowerCase()] ?? '#94a3b8'
const pct = (v: number | null | undefined) => v == null ? '—' : `${(v * 100).toFixed(0)}%`
const fmtDelta = (d: number) => ({ text: `${d >= 0 ? '+' : ''}${(d * 100).toFixed(0)}pp`, pos: d >= 0 })

// ── Status config ─────────────────────────────────────────────────────────────

const STATUS: Record<QStatus, { label: string; color: string; bg: string }> = {
  not_started: { label: 'New',          color: '#6b7280', bg: '#374151' },
  investigated: { label: 'Investigated', color: '#60a5fa', bg: '#1e3a5f' },
  learned:      { label: 'Learned',      color: '#34d399', bg: '#064e3b' },
}

// ── Primitives ────────────────────────────────────────────────────────────────

function Spinner({ label }: { label: string }) {
  return (
    <div className="flex flex-col items-center gap-3 py-20">
      <div className="w-8 h-8 rounded-full border-2 border-indigo-500 border-t-transparent animate-spin" />
      <p className="text-zinc-400 text-sm max-w-xs text-center">{label}</p>
    </div>
  )
}

function Tag({ text, color }: { text: string; color?: string }) {
  const c = color ?? '#6366f1'
  return (
    <span className="inline-flex items-center px-2 py-0.5 rounded-md text-xs font-medium"
      style={{ background: c + '1a', color: c, border: `1px solid ${c}33` }}>
      {text}
    </span>
  )
}

function StatusBadge({ status }: { status: QStatus }) {
  const s = STATUS[status]
  return (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold" style={{ background: s.bg, color: s.color }}>
      <span className="w-1.5 h-1.5 rounded-full" style={{ background: s.color }} />
      {s.label}
    </span>
  )
}

// ── Step progress ─────────────────────────────────────────────────────────────

const STEPS: { key: Step; label: string }[] = [
  { key: 'idle', label: 'Select' },
  { key: 'v1_running', label: 'V1 Run' },
  { key: 'v1_ready', label: 'V1 Ready' },
  { key: 'expert', label: 'Expert' },
  { key: 'learning', label: 'Learn' },
  { key: 'done', label: 'Compare' },
]

function StepBar({ step }: { step: Step }) {
  const idx = STEPS.findIndex(s => s.key === step)
  return (
    <div className="flex items-center gap-0">
      {STEPS.map((s, i) => {
        const done = i < idx, active = i === idx
        return (
          <div key={s.key} className="flex items-center">
            <div className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all
              ${active ? 'bg-indigo-600 text-white shadow-lg shadow-indigo-500/20' : done ? 'text-emerald-400' : 'text-zinc-600'}`}>
              <span className={`w-4 h-4 rounded-full flex items-center justify-center text-[10px] font-bold shrink-0
                ${active ? 'bg-white/20 text-white' : done ? 'bg-emerald-500/20 text-emerald-400' : 'bg-zinc-800 text-zinc-600'}`}>
                {done ? '✓' : i + 1}
              </span>
              <span className="hidden sm:block">{s.label}</span>
            </div>
            {i < STEPS.length - 1 && (
              <div className={`w-5 h-px mx-1 transition-colors ${i < idx ? 'bg-emerald-600' : 'bg-zinc-800'}`} />
            )}
          </div>
        )
      })}
    </div>
  )
}

// ── Tabs ──────────────────────────────────────────────────────────────────────

function TabRow({ tabs, active, onChange }: { tabs: string[]; active: string; onChange: (t: string) => void }) {
  return (
    <div className="flex gap-1 px-4 pt-2 border-b border-zinc-800">
      {tabs.map(t => (
        <button key={t} onClick={() => onChange(t)}
          className={`px-3 py-2 text-xs font-medium rounded-t-lg border-b-2 -mb-px transition-colors
            ${active === t ? 'border-indigo-500 text-indigo-400 bg-indigo-500/5' : 'border-transparent text-zinc-500 hover:text-zinc-300'}`}>
          {t}
        </button>
      ))}
    </div>
  )
}

// ── Evidence list ─────────────────────────────────────────────────────────────

function EvidenceList({ chunks }: { chunks: Evidence[] }) {
  if (!chunks.length) return <p className="text-zinc-600 text-sm py-8 text-center">No evidence retrieved</p>
  return (
    <div className="space-y-2">
      {chunks.map((c, i) => (
        <div key={i} className="rounded-lg bg-zinc-900 border border-zinc-800 p-3 hover:border-zinc-700 transition-colors">
          <div className="flex items-center gap-2 mb-2">
            <span className="text-[10px] font-bold px-1.5 py-0.5 rounded text-white" style={{ background: sC(c.source_type) }}>
              {c.source_type.toUpperCase()}
            </span>
            <span className="text-xs font-mono text-zinc-300 flex-1 truncate">{c.source_id}</span>
            <span className="text-[10px] text-zinc-600 font-mono">{c.via}</span>
            <span className="text-[10px] font-mono text-zinc-400 bg-zinc-800 px-1.5 py-0.5 rounded">{c.score.toFixed(3)}</span>
          </div>
          <p className="text-xs text-zinc-400 leading-relaxed line-clamp-3">{c.text}</p>
        </div>
      ))}
    </div>
  )
}

// ── Graph view ────────────────────────────────────────────────────────────────

function GraphView({ session }: { session: InvestigationSession }) {
  if (!session.visited_nodes.length) return <p className="text-zinc-600 text-sm py-8 text-center">No graph traversal</p>
  return (
    <div className="space-y-4">
      <div>
        <p className="text-[10px] uppercase tracking-widest text-zinc-600 mb-3 font-semibold">Traversal Path</p>
        <div className="flex flex-wrap gap-2 items-center">
          {session.visited_nodes.map((n, i) => {
            const edge = session.visited_edges[i]
            return (
              <div key={i} className="flex items-center gap-2">
                <span className="px-2.5 py-1 bg-zinc-800 rounded-lg text-xs font-mono text-zinc-200 border border-zinc-700">
                  {n.split(':').pop()}
                </span>
                {edge && (
                  <span className="text-[10px] px-2 py-0.5 rounded bg-indigo-950 text-indigo-400 border border-indigo-900">
                    {edge.rel_type}
                  </span>
                )}
              </div>
            )
          })}
        </div>
      </div>
      {session.visited_edges.length > 0 && (
        <div>
          <p className="text-[10px] uppercase tracking-widest text-zinc-600 mb-3 font-semibold">{session.visited_edges.length} Edges Traversed</p>
          <div className="space-y-1.5">
            {session.visited_edges.map((e, i) => (
              <div key={i} className="flex items-center gap-2 text-xs py-1">
                <span className="font-mono text-zinc-400 min-w-0 truncate max-w-[120px]">{e.source.split(':').pop()}</span>
                <span className="shrink-0 px-2 py-0.5 rounded bg-indigo-950/60 text-indigo-400 border border-indigo-900/60 text-[10px]">{e.rel_type}</span>
                <span className="font-mono text-zinc-400 min-w-0 truncate max-w-[120px]">{e.target.split(':').pop()}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

// ── Reasoning trace ───────────────────────────────────────────────────────────

function ReasoningTrace({ steps }: { steps: ReasoningStep[] }) {
  if (!steps.length) return <p className="text-zinc-600 text-sm py-8 text-center">No trace available</p>
  return (
    <div className="space-y-2">
      {steps.map((s, i) => {
        const checkVals = Object.values(s.check_results)
        const ok = checkVals.length === 0 || checkVals.every(Boolean)
        const bad = checkVals.some(v => !v)
        return (
          <div key={i} className="relative pl-8">
            <div className="absolute left-0 top-3 w-5 h-5 rounded-full bg-zinc-800 border-2 border-indigo-600/60 flex items-center justify-center text-[9px] text-indigo-400 font-bold shrink-0">
              {s.step_no}
            </div>
            {i < steps.length - 1 && <div className="absolute left-2 top-8 w-px bg-zinc-800" style={{ bottom: '-8px' }} />}
            <div className="bg-zinc-900 rounded-lg border border-zinc-800 p-3 hover:border-zinc-700 transition-colors">
              <div className="flex items-center gap-2 mb-1.5 flex-wrap">
                <span className="text-xs font-semibold text-indigo-400">{s.stage}</span>
                {s.checks_run.length > 0 && (
                  <span className={`text-[10px] px-1.5 py-0.5 rounded font-medium ${bad ? 'bg-red-950 text-red-400' : 'bg-emerald-950 text-emerald-400'}`}>
                    {s.checks_run.length} check{s.checks_run.length > 1 ? 's' : ''} {ok ? '✓' : '✗'}
                  </span>
                )}
              </div>
              <p className="text-[11px] text-zinc-500 mb-1 leading-relaxed">
                <span className="text-zinc-600">in › </span>{s.input.slice(0, 180)}{s.input.length > 180 ? '…' : ''}
              </p>
              <p className="text-[11px] text-zinc-300 leading-relaxed">
                <span className="text-zinc-600">out › </span>{s.output.slice(0, 280)}{s.output.length > 280 ? '…' : ''}
              </p>
              {s.evidence_ids.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-1">
                  {s.evidence_ids.map(e => <span key={e} className="text-[10px] font-mono bg-zinc-800 text-zinc-500 px-1.5 rounded">{e}</span>)}
                </div>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}

// ── Investigation panel (tabbed) ──────────────────────────────────────────────

function InvPanel({ session, accentColor, label }: { session: InvestigationSession; accentColor: string; label: string }) {
  const [tab, setTab] = useState('Answer')
  const tabs = ['Answer', `Evidence (${session.retrieved_chunks.length})`, `Graph (${session.visited_nodes.length})`, `Reasoning (${session.reasoning_steps.length})`]

  return (
    <div className="flex flex-col h-full bg-zinc-950 rounded-xl border border-zinc-800 overflow-hidden">
      {/* Header */}
      <div className="px-4 py-3 flex items-center gap-3 border-b border-zinc-800" style={{ borderTop: `3px solid ${accentColor}` }}>
        <span className="text-xs font-bold" style={{ color: accentColor }}>{label}</span>
        <span className="ml-auto flex items-center gap-2">
          <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full" style={{ background: tC(session.confidence_tier) + '20', color: tC(session.confidence_tier) }}>
            {session.confidence_tier}
          </span>
          <span className="text-[10px] font-mono text-zinc-600">{(session.confidence_score * 100).toFixed(0)}%</span>
          <span className="text-[10px] text-zinc-700">·</span>
          <span className="text-[10px] text-zinc-600">{session.elapsed_ms}ms</span>
        </span>
      </div>

      <TabRow tabs={tabs} active={tab} onChange={setTab} />

      <div className="flex-1 overflow-auto p-4">
        {tab === 'Answer' && (
          <div className="space-y-4">
            <p className="text-sm text-zinc-200 leading-relaxed">{session.answer_text}</p>
            {session.root_cause.terminal_entity_id && (
              <div className="flex items-center gap-2 p-2.5 rounded-lg bg-amber-500/5 border border-amber-500/20">
                <span className="text-[10px] uppercase tracking-widest text-amber-600 font-semibold">Root cause</span>
                <span className="text-xs font-mono text-amber-400">{session.root_cause.terminal_entity_id}</span>
              </div>
            )}
            {session.root_cause.ordered_path.length > 1 && (
              <p className="text-xs text-zinc-600">
                Path: <span className="text-zinc-500 font-mono">{session.root_cause.ordered_path.join(' → ')}</span>
              </p>
            )}
            <div className="flex flex-wrap gap-1.5">
              {session.root_cause.grounded && <Tag text="Grounded" color="#10b981" />}
              {session.root_cause.validated && <Tag text="Validated" color="#6366f1" />}
              {session.root_cause.answer_complete && <Tag text="Complete" color="#8b5cf6" />}
              {session.abstained && <Tag text="ABSTAIN" color="#ef4444" />}
              {session.lessons_used.length > 0 && <Tag text={`${session.lessons_used.length} lesson applied`} color="#f59e0b" />}
            </div>
            <p className="text-[10px] text-zinc-700 font-mono">{session.classification?.qclass}</p>
          </div>
        )}
        {tab.startsWith('Evidence') && <EvidenceList chunks={session.retrieved_chunks} />}
        {tab.startsWith('Graph') && <GraphView session={session} />}
        {tab.startsWith('Reasoning') && <ReasoningTrace steps={session.reasoning_steps} />}
      </div>
    </div>
  )
}

// ── Score comparison (visual bars) ────────────────────────────────────────────

const SCORE_FACTORS = [
  {
    key: 'coverage',
    label: 'Evidence Coverage',
    desc: 'How many of the expert\'s referenced sources did the AI retrieve?',
    how: 'intersection(AI chunks, expert sources) ÷ |expert sources|',
  },
  {
    key: 'root_cause',
    label: 'Root Cause Accuracy',
    desc: 'Did the AI identify the correct terminal root-cause entity?',
    how: 'Exact match: AI terminal_entity_id === expert true_root_cause (binary)',
  },
  {
    key: 'similarity',
    label: 'Answer Quality',
    desc: 'How semantically close is the AI answer to the expert answer?',
    how: 'LLM judge (Claude Haiku) scores both answers blind on a 0.0 – 1.0 scale',
  },
]

function ScoreBar({ label, desc, how, v1, v2 }: { label: string; desc: string; how: string; v1: number | null; v2: number | null }) {
  const v1n = v1 ?? 0
  const v2n = v2 ?? 0
  const d = v2 !== null && v1 !== null ? fmtDelta(v2n - v1n) : null

  return (
    <div className="py-4 border-b border-zinc-800/60 last:border-0">
      <div className="flex items-start justify-between gap-4 mb-3">
        <div>
          <p className="text-sm font-semibold text-zinc-100">{label}</p>
          <p className="text-xs text-zinc-500 mt-0.5">{desc}</p>
        </div>
        {d && (
          <span className={`text-sm font-bold shrink-0 ${d.pos ? 'text-emerald-400' : 'text-red-400'}`}>
            {d.pos ? '▲' : '▼'} {d.text}
          </span>
        )}
      </div>

      <div className="space-y-2">
        {/* V1 bar */}
        <div className="flex items-center gap-3">
          <span className="text-[11px] font-semibold text-amber-500/70 w-5">V1</span>
          <div className="flex-1 h-2.5 bg-zinc-800 rounded-full overflow-hidden">
            <div className="h-full rounded-full bg-amber-500 transition-all duration-700"
              style={{ width: `${v1 == null ? 0 : v1n * 100}%`, opacity: v1 == null ? 0.2 : 1 }} />
          </div>
          <span className="text-xs font-mono text-amber-400 w-8 text-right">{pct(v1)}</span>
        </div>
        {/* V2 bar */}
        <div className="flex items-center gap-3">
          <span className="text-[11px] font-semibold text-emerald-500/70 w-5">V2</span>
          <div className="flex-1 h-2.5 bg-zinc-800 rounded-full overflow-hidden">
            <div className="h-full rounded-full bg-emerald-500 transition-all duration-700"
              style={{ width: `${v2 == null ? 0 : v2n * 100}%`, opacity: v2 == null ? 0.2 : 1 }} />
          </div>
          <span className="text-xs font-mono text-emerald-400 w-8 text-right font-bold">{pct(v2)}</span>
        </div>
      </div>

      <p className="text-[10px] text-zinc-700 mt-2 font-mono">{how}</p>
    </div>
  )
}

function ScorePanel({ report, v1s, v2s, attribution }: {
  report: LearnResult['report']
  v1s: InvestigationSession; v2s: InvestigationSession
  attribution: LearnResult['attribution_chain']
}) {
  const rt1 = (report.v1.response_time_s ?? v1s.elapsed_ms / 1000).toFixed(2)
  const rt2 = (report.v2.response_time_s ?? v2s.elapsed_ms / 1000).toFixed(2)

  // best improvement
  const best = Math.max(report.deltas.coverage, report.deltas.root_cause, report.deltas.similarity)
  const bestD = fmtDelta(best)

  return (
    <div className="bg-zinc-950 rounded-xl border border-zinc-800">
      {/* Section header */}
      <div className="px-5 py-4 border-b border-zinc-800 flex items-center gap-3">
        <span className="text-sm font-bold text-zinc-100">Learning Outcome</span>
        <span className="text-xs text-zinc-600">How scores are computed between V1 and V2</span>
        <div className="ml-auto flex items-center gap-3">
          <span className={`text-xs font-bold px-2.5 py-1 rounded-full ${best > 0 ? 'bg-emerald-950 text-emerald-400' : 'bg-zinc-800 text-zinc-500'}`}>
            Best gain {bestD.pos ? '▲' : '▼'} {bestD.text}
          </span>
          <span className="text-[10px] text-zinc-600">gap closure: {(report.gap_closure * 100).toFixed(0)}%</span>
        </div>
      </div>

      <div className="px-5">
        {SCORE_FACTORS.map(f => (
          <ScoreBar
            key={f.key}
            label={f.label}
            desc={f.desc}
            how={f.how}
            v1={(report.v1 as Record<string, number | null>)[f.key] as number | null}
            v2={(report.v2 as Record<string, number | null>)[f.key] as number | null}
          />
        ))}
      </div>

      {/* Response time + attribution */}
      <div className="px-5 py-4 border-t border-zinc-800 grid grid-cols-2 gap-4">
        <div className="bg-zinc-900 rounded-lg p-3">
          <p className="text-[10px] uppercase tracking-widest text-zinc-600 mb-2 font-semibold">Response Time</p>
          <div className="flex items-end gap-3">
            <div className="text-center">
              <div className="text-xs text-zinc-600 mb-0.5">V1</div>
              <div className="text-lg font-bold font-mono text-amber-400">{rt1}s</div>
            </div>
            <div className="text-zinc-700 mb-1">→</div>
            <div className="text-center">
              <div className="text-xs text-zinc-600 mb-0.5">V2</div>
              <div className="text-lg font-bold font-mono text-emerald-400">{rt2}s</div>
            </div>
            <div className="ml-auto text-[10px] text-zinc-600">target &lt; 15s</div>
          </div>
        </div>

        <div className="bg-zinc-900 rounded-lg p-3">
          <p className="text-[10px] uppercase tracking-widest text-zinc-600 mb-2 font-semibold">Lesson Attribution</p>
          <div className="flex items-center gap-2 flex-wrap">
            <Tag text={attribution.helpful ? '✓ Lesson helped' : '✗ No effect'} color={attribution.helpful ? '#10b981' : '#6b7280'} />
            <Tag text={attribution.lesson_necessary ? 'Causally necessary' : 'Not necessary'} color={attribution.lesson_necessary ? '#10b981' : '#6b7280'} />
          </div>
          {Object.keys(report.ablation_delta ?? {}).length > 0 && (
            <div className="mt-2 flex gap-3 flex-wrap">
              {Object.entries(report.ablation_delta).map(([k, v]) => {
                const d = fmtDelta(v as number)
                return (
                  <div key={k} className="text-[10px]">
                    <span className="text-zinc-600 capitalize">{k}: </span>
                    <span className="font-mono font-bold" style={{ color: d.pos ? '#10b981' : '#6b7280' }}>{d.pos ? '+' : ''}{((v as number) * 100).toFixed(0)}pp</span>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

// ── Gap card ──────────────────────────────────────────────────────────────────

function GapCard({ gap }: { gap: GapAnalysis }) {
  const sevColor = gap.severity === 'high' ? '#ef4444' : gap.severity === 'med' ? '#f59e0b' : '#10b981'
  return (
    <div className="bg-zinc-950 rounded-xl border border-zinc-800 p-5">
      <div className="flex items-center gap-2 mb-4 flex-wrap">
        <p className="text-sm font-bold text-zinc-100">Gap Analysis</p>
        {gap.severity && <Tag text={`${gap.severity} severity`} color={sevColor} />}
        {gap.stopped_at_symptom && <Tag text="Stopped at symptom" color="#f59e0b" />}
      </div>

      <div className="grid grid-cols-2 gap-3 mb-4">
        <div className="bg-zinc-900 rounded-lg p-3">
          <p className="text-[10px] uppercase tracking-widest text-zinc-600 mb-1.5 font-semibold">AI concluded (V1)</p>
          <p className="text-xs font-mono text-amber-400">{gap.ai_root_cause ?? '—'}</p>
        </div>
        <div className="bg-zinc-900 rounded-lg p-3">
          <p className="text-[10px] uppercase tracking-widest text-zinc-600 mb-1.5 font-semibold">Expert concluded</p>
          <p className="text-xs font-mono text-emerald-400">{gap.expert_root_cause ?? '—'}</p>
        </div>
      </div>

      {gap.missing_evidence && gap.missing_evidence.length > 0 && (
        <div className="mb-3">
          <p className="text-[10px] uppercase tracking-widest text-zinc-600 mb-2 font-semibold">Sources AI missed ({gap.missing_evidence.length})</p>
          <div className="flex flex-wrap gap-1.5">
            {gap.missing_evidence.map(e => (
              <span key={e} className="text-[10px] font-mono bg-red-950/40 text-red-400 px-2 py-0.5 rounded border border-red-900/40">{e}</span>
            ))}
          </div>
        </div>
      )}

      {(gap.root_cause_gap || gap.reasoning_gap) && (
        <div className="space-y-2 pt-3 border-t border-zinc-800">
          {gap.root_cause_gap && (
            <p className="text-xs text-zinc-400 leading-relaxed">
              <span className="text-zinc-600 font-medium">Root cause gap: </span>{gap.root_cause_gap}
            </p>
          )}
          {gap.reasoning_gap && (
            <p className="text-xs text-zinc-400 leading-relaxed">
              <span className="text-zinc-600 font-medium">Reasoning gap: </span>{gap.reasoning_gap}
            </p>
          )}
        </div>
      )}
    </div>
  )
}

// ── Lesson card ───────────────────────────────────────────────────────────────

function LessonCard({ result }: { result: LearnResult }) {
  const proc = result.lesson_procedure
  return (
    <div className="bg-zinc-950 rounded-xl border border-zinc-800 p-5">
      <div className="flex items-center gap-2 mb-4 flex-wrap">
        <p className="text-sm font-bold text-zinc-100">Distilled Lesson</p>
        <Tag text={result.lesson_entity_free ? 'entity-free' : 'entity-bound'} color="#8b5cf6" />
      </div>

      <blockquote className="text-sm text-emerald-300/90 italic leading-relaxed border-l-2 border-emerald-700 pl-3 mb-4">
        "{result.lesson_directive}"
      </blockquote>

      {proc && (
        <div className="space-y-3">
          {proc.checks && proc.checks.length > 0 && (
            <div>
              <p className="text-[10px] uppercase tracking-widest text-zinc-600 mb-2 font-semibold">Validation Checks</p>
              <div className="flex flex-wrap gap-1.5">
                {proc.checks.map((c, i) => <Tag key={i} text={`${c.name} (${c.type})`} color="#6366f1" />)}
              </div>
            </div>
          )}
          {proc.directives && proc.directives.length > 0 && (
            <div>
              <p className="text-[10px] uppercase tracking-widest text-zinc-600 mb-2 font-semibold">Directives Applied in V2</p>
              <ul className="space-y-1.5">
                {proc.directives.map((d, i) => (
                  <li key={i} className="flex gap-2 text-xs text-zinc-300 leading-relaxed">
                    <span className="text-indigo-500 shrink-0 mt-0.5">›</span>
                    <span>{d.directive_text}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// ── Ablation card ─────────────────────────────────────────────────────────────

function AblationCard({ report, attribution }: {
  report: LearnResult['report']
  attribution: LearnResult['attribution_chain']
}) {
  const abl = report.v2_ablation
  if (!abl) return null

  const metrics = [
    { key: 'coverage',   label: 'Evidence Coverage' },
    { key: 'root_cause', label: 'Root Cause Accuracy' },
    { key: 'similarity', label: 'Answer Quality' },
  ]

  return (
    <div className="bg-zinc-950 rounded-xl border border-zinc-800 p-5">
      <div className="flex items-center gap-2 mb-1 flex-wrap">
        <p className="text-sm font-bold text-zinc-100">Ablation Test</p>
        <span className="text-xs text-zinc-600">V2 re-run without the lesson — proves the lesson caused the improvement</span>
        <div className="ml-auto">
          {attribution.lesson_necessary
            ? <Tag text="✓ Lesson was the cause" color="#10b981" />
            : <Tag text="Inconclusive" color="#6b7280" />}
        </div>
      </div>

      <p className="text-[11px] text-zinc-600 mb-4 leading-relaxed">
        We ran the same investigation again but with the lesson switched off.
        If scores drop back toward V1 levels, the lesson — not luck — was responsible for the V2 improvement.
      </p>

      <div className="grid grid-cols-3 gap-3 mb-4">
        {metrics.map(m => {
          const v2val  = (report.v2  as Record<string, number | null>)[m.key] as number | null
          const ablval = (abl        as Record<string, number | null>)[m.key] as number | null
          const dropped = v2val !== null && ablval !== null && ablval < v2val
          const delta   = v2val !== null && ablval !== null ? v2val - ablval : null
          return (
            <div key={m.key} className="bg-zinc-900 rounded-lg p-3">
              <p className="text-[10px] uppercase tracking-widest text-zinc-600 mb-2 font-semibold">{m.label}</p>
              <div className="flex items-end gap-2 mb-1">
                <div className="text-center">
                  <div className="text-[10px] text-zinc-600 mb-0.5">V2 (with lesson)</div>
                  <div className="text-base font-bold font-mono text-emerald-400">
                    {v2val !== null ? `${(v2val * 100).toFixed(0)}%` : '—'}
                  </div>
                </div>
                <div className="text-zinc-700 mb-1 text-sm">→</div>
                <div className="text-center">
                  <div className="text-[10px] text-zinc-600 mb-0.5">Without lesson</div>
                  <div className={`text-base font-bold font-mono ${dropped ? 'text-amber-400' : 'text-zinc-400'}`}>
                    {ablval !== null ? `${(ablval * 100).toFixed(0)}%` : '—'}
                  </div>
                </div>
              </div>
              {dropped && delta !== null && (
                <div className="text-[10px] text-red-400/80 font-mono">
                  ↓ {(delta * 100).toFixed(0)}pp drop without lesson
                </div>
              )}
            </div>
          )
        })}
      </div>

      <div className="bg-zinc-900/60 border border-zinc-800 rounded-lg px-3 py-2 text-[11px] text-zinc-500 leading-relaxed">
        <span className="text-zinc-400 font-semibold">Why this matters: </span>
        Score improvement alone could be coincidence. The drop in ablation scores is the
        counterfactual proof — removing the lesson removes the improvement.
      </div>
    </div>
  )
}

// ── Generalization card ───────────────────────────────────────────────────────

function GenCard({ probe }: { probe: GeneralizationProbe }) {
  return (
    <div className="bg-zinc-950 rounded-xl border border-purple-900/40 p-5">
      <div className="flex items-center gap-2 mb-3 flex-wrap">
        <p className="text-sm font-bold text-purple-300">Generalization Probe</p>
        {!probe.error && probe.found_real_cause && <Tag text="Root cause found ✓" color="#10b981" />}
        {!probe.error && probe.confidence_tier && (
          <Tag text={probe.confidence_tier} color={tC(probe.confidence_tier)} />
        )}
      </div>
      {probe.error
        ? <p className="text-xs text-zinc-500">{probe.error}</p>
        : (
          <>
            {probe._label && <p className="text-xs text-zinc-500 italic mb-3 leading-relaxed">{probe._label}</p>}
            {probe.scores && (
              <div className="grid grid-cols-3 gap-3">
                {(['coverage', 'root_cause', 'similarity'] as const).map(k => (
                  <div key={k} className="bg-zinc-900 rounded-lg p-3 text-center">
                    <p className="text-[10px] text-zinc-600 capitalize mb-1">{k.replace('_', ' ')}</p>
                    <p className="text-sm font-bold font-mono text-zinc-300">{pct(probe.scores![k])}</p>
                  </div>
                ))}
              </div>
            )}
          </>
        )
      }
    </div>
  )
}

// ── Expert form ───────────────────────────────────────────────────────────────

function ExpertForm({ expertText, expertRootCause, loading, onChange, onSubmit }: {
  expertText: string; expertRootCause: string
  loading: boolean; onChange: (f: string, v: string) => void; onSubmit: () => void
}) {
  return (
    <div className="space-y-4">
      <div>
        <label className="block text-xs font-semibold text-zinc-400 mb-2">Expert Answer *</label>
        <textarea rows={7}
          className="w-full bg-zinc-900 border border-zinc-700 rounded-xl p-4 text-sm text-zinc-200 focus:outline-none focus:border-indigo-500 resize-none transition-colors placeholder:text-zinc-700"
          placeholder="Write the expert's detailed answer here. Include root cause, what happened, and why. The engine will auto-detect which knowledge sources your answer draws from."
          value={expertText}
          onChange={e => onChange('expertText', e.target.value)}
        />
      </div>
      <div>
        <label className="block text-xs font-semibold text-zinc-400 mb-2">
          Root Cause Entity ID
          <span className="text-zinc-600 font-normal ml-2">— optional, helps ground the evaluation</span>
        </label>
        <input
          className="w-full bg-zinc-900 border border-zinc-700 rounded-xl px-4 py-3 text-xs font-mono text-zinc-300 focus:outline-none focus:border-indigo-500 transition-colors placeholder:text-zinc-700"
          placeholder="e.g.  person:infra_team  ·  service:cert_manager  ·  decision:skip_rotation"
          value={expertRootCause}
          onChange={e => onChange('expertRootCause', e.target.value)}
        />
      </div>
      <div className="flex items-center gap-2 text-[11px] text-zinc-600 bg-zinc-900/50 rounded-lg px-3 py-2">
        <span className="text-indigo-500">✦</span>
        Evidence sources are auto-detected from your answer text via semantic retrieval — no need to specify them manually.
      </div>
      <button onClick={onSubmit} disabled={loading || !expertText.trim()}
        className="w-full py-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-30 text-sm font-bold transition-all shadow-lg shadow-indigo-500/20">
        {loading ? 'Running learning cycle…' : 'Submit Expert Answer & Run Learning Cycle →'}
      </button>
    </div>
  )
}

// ── Sidebar ───────────────────────────────────────────────────────────────────

function Sidebar({ questions, lessons, activeQid, statusMap, onSelect, onAsk }: {
  questions: Question[]; lessons: Lesson[]; activeQid: string
  statusMap: Record<string, QStatus>
  onSelect: (q: Question) => void; onAsk: (text: string) => Promise<void>
}) {
  const [newQ, setNewQ] = useState('')
  const [asking, setAsking] = useState(false)

  async function handleAsk() {
    if (!newQ.trim() || asking) return
    const t = newQ.trim(); setAsking(true); setNewQ('')
    try { await onAsk(t) } finally { setAsking(false) }
  }

  return (
    <div className="flex flex-col h-full bg-zinc-950 border-r border-zinc-800">
      {/* Brand */}
      <div className="px-5 py-4 border-b border-zinc-800 shrink-0">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-indigo-600/20 border border-indigo-600/30 flex items-center justify-center text-base">🧠</div>
          <div>
            <p className="text-sm font-bold text-zinc-100 leading-none">ELORE</p>
            <p className="text-[9px] text-zinc-600 uppercase tracking-widest mt-0.5">Reasoning Engine</p>
          </div>
        </div>
      </div>

      {/* Ask */}
      <div className="px-4 py-3 border-b border-zinc-800 shrink-0">
        <textarea rows={2}
          className="w-full bg-zinc-900 border border-zinc-800 rounded-lg p-2.5 text-xs text-zinc-300 focus:outline-none focus:border-indigo-500 resize-none placeholder:text-zinc-700 transition-colors"
          placeholder="Ask an organizational question…"
          value={newQ}
          onChange={e => setNewQ(e.target.value)}
          onKeyDown={e => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) handleAsk() }}
        />
        <button onClick={handleAsk} disabled={asking || !newQ.trim()}
          className="mt-2 w-full py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-30 text-xs font-semibold transition-colors">
          {asking ? '…' : '+ Ask'}
        </button>
      </div>

      {/* Question list */}
      <div className="flex-1 overflow-auto">
        <p className="px-4 pt-3 pb-1 text-[10px] uppercase tracking-widest text-zinc-600 font-semibold">
          Questions ({questions.length})
        </p>
        {questions.length === 0 && <p className="px-4 py-2 text-xs text-zinc-700">No questions yet</p>}
        {questions.map(q => {
          const st: QStatus = statusMap[q.id] ?? 'not_started'
          const isActive = q.id === activeQid
          return (
            <button key={q.id} onClick={() => onSelect(q)}
              className={`w-full text-left px-4 py-3 border-b border-zinc-900 hover:bg-zinc-900 transition-colors
                ${isActive ? 'bg-indigo-950/40 border-l-2 border-l-indigo-500 pl-3.5' : ''}`}>
              <p className="text-xs text-zinc-300 leading-snug mb-1.5" style={{ display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical', overflow: 'hidden' }}>
                {q.text}
              </p>
              <div className="flex items-center gap-2">
                <StatusBadge status={st} />
                {q.qclass && <span className="text-[9px] font-mono text-zinc-700 bg-zinc-900 px-1.5 rounded">{q.qclass}</span>}
                {q.is_held_out ? <span className="text-[9px] text-amber-700">[held-out]</span> : null}
              </div>
            </button>
          )
        })}
      </div>

      {/* Lessons */}
      {lessons.length > 0 && (
        <div className="border-t border-zinc-800 px-4 py-3 shrink-0">
          <p className="text-[10px] uppercase tracking-widest text-zinc-600 mb-2 font-semibold">
            Learned ({lessons.length})
          </p>
          <div className="space-y-1 max-h-28 overflow-auto">
            {lessons.map(l => (
              <div key={l.id} className="text-[10px] text-zinc-500 bg-zinc-900 rounded px-2 py-1.5 leading-snug">
                <span className="text-purple-500 mr-1">›</span>
                {(l.directive ?? '').slice(0, 80)}{(l.directive?.length ?? 0) > 80 ? '…' : ''}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

// ── App ───────────────────────────────────────────────────────────────────────

export default function App() {
  const [questions, setQuestions] = useState<Question[]>([])
  const [lessons, setLessons] = useState<Lesson[]>([])
  const [statusMap, setStatusMap] = useState<Record<string, QStatus>>({})
  const [booting, setBooting] = useState(true)
  const [wizard, setWizard] = useState<WizardState>(INIT)

  const loadAll = useCallback(async () => {
    try {
      const [qs, ls, metrics] = await Promise.all([
        GET<Question[]>('/questions'),
        GET<Lesson[]>('/lessons'),
        GET<MetricEntry[]>('/metrics'),
      ])
      setQuestions(qs)
      setLessons(ls)
      // Derive status from metrics: any question with a v2 metric row is "learned"
      const learned = new Set(metrics.filter(m => m.run_kind === 'v2').map(m => m.question_id).filter(Boolean))
      setStatusMap(prev => {
        const next: Record<string, QStatus> = { ...prev }
        qs.forEach(q => { if (learned.has(q.id)) next[q.id] = 'learned' })
        return next
      })
    } catch (e) { console.error('load failed', e) }
    finally { setBooting(false) }
  }, [])

  useEffect(() => { loadAll() }, [loadAll])

  const reset = () => setWizard(INIT)

  const selectQuestion = useCallback(async (q: Question) => {
    setWizard({ ...INIT, step: 'v1_running', questionId: q.id, questionText: q.text })
    try {
      const session = await POST<InvestigationSession>('/investigations', { question_id: q.id, run_kind: 'v1', apply_lessons: false })
      setWizard(w => ({ ...w, step: 'v1_ready', v1: session }))
      setStatusMap(prev => ({ ...prev, [q.id]: prev[q.id] === 'learned' ? 'learned' : 'investigated' }))
    } catch (e: unknown) {
      setWizard(w => ({ ...w, step: 'idle', error: String(e) }))
    }
  }, [])

  const askQuestion = useCallback(async (text: string) => {
    const { id } = await POST<{ id: string }>('/questions', { text, channel: '#general', asker: 'user', held_out: false })
    const q: Question = { id, text, channel: '#general', asker: 'user' }
    setQuestions(prev => [q, ...prev])
    setStatusMap(prev => ({ ...prev, [id]: 'not_started' }))
    await selectQuestion(q)
  }, [selectQuestion])

  const proceedToExpert = useCallback(async (questionId: string) => {
    setWizard(w => ({ ...w, step: 'expert' }))
    try {
      const gt = await GET<GroundTruth>(`/ground-truth/${questionId}`)
      if (gt.available) {
        setWizard(w => ({
          ...w,
          expertText: gt.text ?? w.expertText,
          expertRootCause: gt.true_root_cause ?? w.expertRootCause,
        }))
      }
    } catch { /* ground truth optional */ }
  }, [])

  const runLearn = useCallback(async (state: WizardState) => {
    if (!state.expertText.trim()) return
    setWizard(w => ({ ...w, step: 'learning', error: null }))
    try {
      await POST('/expert-reviews', {
        question_id: state.questionId,
        text: state.expertText.trim(),
        true_root_cause: state.expertRootCause.trim(),
        expert_reasoning: '',
      })
      const result = await POST<LearnResult>(`/learn/${state.questionId}`)
      setWizard(w => ({ ...w, step: 'done', result }))
      setStatusMap(prev => ({ ...prev, [state.questionId]: 'learned' }))
      loadAll()
    } catch (e: unknown) {
      setWizard(w => ({ ...w, step: 'expert', error: String(e) }))
    }
  }, [loadAll])

  if (booting) {
    return (
      <div className="h-screen flex items-center justify-center bg-zinc-950">
        <Spinner label="Connecting to ELORE backend…" />
      </div>
    )
  }

  return (
    <div className="h-screen flex overflow-hidden bg-zinc-950 text-zinc-100">
      {/* Sidebar */}
      <div className="w-64 shrink-0 flex flex-col overflow-hidden">
        <Sidebar questions={questions} lessons={lessons} activeQid={wizard.questionId} statusMap={statusMap} onSelect={selectQuestion} onAsk={askQuestion} />
      </div>

      {/* Main */}
      <div className="flex-1 flex flex-col overflow-hidden">
        {/* Top bar */}
        <div className="flex items-center gap-4 px-6 py-3 border-b border-zinc-800 bg-zinc-950/80 backdrop-blur shrink-0">
          <StepBar step={wizard.step} />
          {wizard.step !== 'idle' && (
            <button onClick={reset} className="ml-auto text-xs text-zinc-600 hover:text-zinc-300 transition-colors">← New question</button>
          )}
        </div>

        {/* Error */}
        {wizard.error && (
          <div className="mx-6 mt-4 px-4 py-3 bg-red-950/50 border border-red-900/60 rounded-xl text-sm text-red-300 flex items-start gap-2 shrink-0">
            <span className="flex-1">{wizard.error}</span>
            <button onClick={() => setWizard(w => ({ ...w, error: null }))} className="text-red-500 hover:text-red-300">✕</button>
          </div>
        )}

        {/* Content */}
        <div className="flex-1 overflow-auto">

          {/* ── Idle ── */}
          {wizard.step === 'idle' && (
            <div className="max-w-md mx-auto text-center pt-24 px-6">
              <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-indigo-600/30 to-purple-600/20 border border-indigo-500/30 flex items-center justify-center text-3xl mx-auto mb-6">🧠</div>
              <h1 className="text-2xl font-bold text-zinc-100 mb-2">ELORE V2</h1>
              <p className="text-zinc-500 text-sm leading-relaxed mb-8">
                Select a question from the sidebar — or ask a new one — to begin the V1 → Expert → V2 learning cycle.
              </p>
              <div className="grid grid-cols-3 gap-3 text-xs text-zinc-600">
                {[['🔍', 'V1 Investigation', 'Retrieve & reason'], ['👤', 'Expert Answer', 'Ground truth input'], ['⚡', 'V1 vs V2', 'Parallel comparison']].map(([icon, t, d]) => (
                  <div key={t} className="bg-zinc-900 rounded-xl p-4 border border-zinc-800">
                    <div className="text-2xl mb-2">{icon}</div>
                    <div className="text-zinc-400 font-semibold text-xs mb-1">{t}</div>
                    <div>{d}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* ── V1 running ── */}
          {wizard.step === 'v1_running' && (
            <div className="max-w-lg mx-auto px-6 pt-12">
              <div className="bg-zinc-900 rounded-xl border border-zinc-800 p-4 mb-6 text-sm text-zinc-300">{wizard.questionText}</div>
              <Spinner label="Running V1 — retrieving evidence and building reasoning trace…" />
            </div>
          )}

          {/* ── V1 ready ── */}
          {wizard.step === 'v1_ready' && wizard.v1 && (
            <div className="p-6 max-w-5xl mx-auto">
              <div className="flex items-start gap-4 mb-4">
                <div className="flex-1 text-sm text-zinc-400 leading-relaxed">{wizard.questionText}</div>
                <button onClick={() => proceedToExpert(wizard.questionId)}
                  className="shrink-0 px-5 py-2.5 bg-indigo-600 hover:bg-indigo-500 rounded-xl text-sm font-bold transition-all shadow-lg shadow-indigo-500/20">
                  Submit Expert Answer →
                </button>
              </div>
              <div style={{ height: '65vh' }}>
                <InvPanel session={wizard.v1} accentColor="#f59e0b" label="V1 — Base Investigation (no lessons)" />
              </div>
            </div>
          )}

          {/* ── Expert ── */}
          {wizard.step === 'expert' && (
            <div className="p-6 max-w-2xl mx-auto">
              <div className="bg-zinc-900 rounded-xl border border-zinc-800 p-4 mb-5 text-sm text-zinc-400 leading-relaxed">{wizard.questionText}</div>
              <div className="bg-zinc-950 rounded-xl border border-zinc-800 p-6">
                <p className="text-sm font-bold text-zinc-100 mb-1">Expert Answer</p>
                <p className="text-xs text-zinc-600 mb-5">Pre-filled from ground truth if available. Review and confirm.</p>
                <ExpertForm
                  expertText={wizard.expertText}
                  expertRootCause={wizard.expertRootCause}
                  loading={false}
                  onChange={(f, v) => setWizard(w => ({ ...w, [f]: v }))}
                  onSubmit={() => runLearn(wizard)}
                />
              </div>
            </div>
          )}

          {/* ── Learning ── */}
          {wizard.step === 'learning' && (
            <div className="p-6 max-w-lg mx-auto">
              <div className="bg-zinc-900 rounded-xl border border-zinc-800 p-4 mb-6 text-sm text-zinc-400 leading-relaxed">{wizard.questionText}</div>
              <Spinner label="Gap analysis → distilling lesson → V2 investigation → ablation → evaluation…" />
              <div className="mt-6 grid grid-cols-4 gap-2 text-[10px] text-zinc-700 text-center">
                {[['🔎', 'Gap Analysis'], ['📝', 'Distill Lesson'], ['🔬', 'V2 Run'], ['📊', 'Evaluate']].map(([icon, label]) => (
                  <div key={label} className="bg-zinc-900 rounded-lg p-3 border border-zinc-800">
                    <div className="text-base mb-1">{icon}</div>{label}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* ── Done: full comparison ── */}
          {wizard.step === 'done' && wizard.result && (
            <div className="p-6 max-w-7xl mx-auto space-y-5">
              {/* Header */}
              <div className="flex items-center gap-3">
                <Tag text="Learning cycle complete" color="#10b981" />
                <p className="text-sm text-zinc-400 flex-1">{wizard.questionText}</p>
                <span className="text-[10px] font-mono text-zinc-700">case {wizard.result.case_id.slice(0, 8)}</span>
              </div>

              {/* Side-by-side */}
              <div className="grid grid-cols-2 gap-4" style={{ height: '55vh' }}>
                <InvPanel session={wizard.result.v1_session} accentColor="#f59e0b" label="V1 — Before Learning" />
                <InvPanel session={wizard.result.v2_session} accentColor="#10b981" label="V2 — After Learning" />
              </div>

              {/* Expert reference */}
              <div className="bg-zinc-900/60 border border-zinc-800 rounded-xl p-4">
                <p className="text-[10px] uppercase tracking-widest text-zinc-600 mb-2 font-semibold">Expert Ground Truth</p>
                <p className="text-sm text-zinc-300 leading-relaxed mb-3">{wizard.result.expert.text}</p>
                <div className="flex flex-wrap gap-4 text-xs text-zinc-600">
                  {wizard.result.expert.true_root_cause && (
                    <span>Root cause: <span className="font-mono text-emerald-400">{wizard.result.expert.true_root_cause}</span></span>
                  )}
                  {wizard.result.expert.evidence_set.length > 0 && (
                    <span>Auto-detected sources: <span className="text-zinc-400">{wizard.result.expert.evidence_set.slice(0, 5).join(', ')}{wizard.result.expert.evidence_set.length > 5 ? '…' : ''}</span></span>
                  )}
                </div>
              </div>

              {/* Score comparison */}
              <ScorePanel report={wizard.result.report} v1s={wizard.result.v1_session} v2s={wizard.result.v2_session} attribution={wizard.result.attribution_chain} />

              {/* Gap + Lesson */}
              <div className="grid grid-cols-2 gap-4">
                <GapCard gap={wizard.result.gap} />
                <LessonCard result={wizard.result} />
              </div>

              {/* Ablation proof */}
              <AblationCard report={wizard.result.report} attribution={wizard.result.attribution_chain} />

              {/* Generalization probe */}
              {wizard.result.generalization_probe && <GenCard probe={wizard.result.generalization_probe} />}

              {/* Reset */}
              <div className="pb-8 text-center">
                <button onClick={reset} className="px-5 py-2 rounded-xl border border-zinc-800 text-sm text-zinc-500 hover:text-zinc-300 hover:border-zinc-600 transition-colors">
                  ← Try another question
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
