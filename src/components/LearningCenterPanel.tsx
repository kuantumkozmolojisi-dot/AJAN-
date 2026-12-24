import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ArrowRight,
  Brain,
  ExternalLink,
  GitBranch,
  Globe,
  Link2,
  MessageCircle,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  Zap,
} from 'lucide-react';
import { fetchJsonSafe } from '../lib/safeFetch';

type SubTab = 'automation' | 'words' | 'logic' | 'comm';
type Register = 'concise' | 'explanatory' | 'socratic' | 'analytical';

interface Config {
  schedulerEnabled: boolean;
  targetPerHour: number;
  language: 'en' | 'tr' | 'both';
  allowLiveWeb: boolean;
  autoExpandTopics: boolean;
  lastRunAt: string | null;
  nextScheduledAt: string | null;
}

interface DiscoveredTopic {
  id: string;
  topic: string;
  domain: string;
  priority: number;
  status: 'pending' | 'learned' | 'failed';
  discoveredFrom: string;
}

interface LearnedItem {
  id: string;
  topic: string;
  title: string;
  domain: string;
  summary: string;
  sourceUrl: string | null;
  sourceMode: 'live-web' | 'curated-fallback' | 'custom-url' | 'user-topic';
  qualityScore: number;
  factsExtracted: number;
  wordsIndexed: number;
  connectionsAdded: number;
  logicRulesAdded: number;
  newTopicsDiscovered: string[];
  learnedAt: string;
}

interface LogicRule {
  id: string;
  antecedent: string;
  predicate: string;
  consequent: string;
  supportCount: number;
  contradictCount: number;
  confidence: number;
  derived: boolean;
  evidence: string;
}

interface Contradiction {
  id: string;
  subject: string;
  statementA: string;
  statementB: string;
  severity: 'high' | 'medium';
}

interface StatusSnapshot {
  config: Config;
  isVercelRuntime: boolean;
  schedulerActive: boolean;
  intervalSeconds: number;
  itemsLearnedLastHour: number;
  hourlyQuotaRemaining: number;
  totalItemsLearned: number;
  totalLiveWebItems: number;
  totalFallbackItems: number;
  pendingTopicsCount: number;
  discoveredTopicsCount: number;
  totalVocabWords: number;
  totalWordConnections: number;
  totalLogicRules: number;
  derivedLogicRules: number;
  contradictionsCount: number;
  avgQualityScore: number;
  avgCommScore: number;
  totalFactsInBrain: number;
  recentItems: LearnedItem[];
  pendingTopics: DiscoveredTopic[];
  topConnectedWords: Array<{ word: string; degree: number; docFreq: number; strength: number }>;
  topLogicRules: LogicRule[];
  contradictions: Contradiction[];
  recentRuns: Array<{
    id: number;
    trigger: string;
    processed: number;
    liveWebCount: number;
    factsAdded: number;
    connectionsAdded: number;
    durationMs: number;
    createdAt: string;
  }>;
}

interface WordProfile {
  word: string;
  found: boolean;
  docFreq: number;
  idf: number;
  centrality: number;
  definitionSnippet: string | null;
  neighbors: Array<{ word: string; ppmi: number; coCount: number; relation: string; kind: 'cooccurrence' | 'typed' | 'analogy' }>;
  analogies: Array<{ word: string; similarity: number; sharedContext: string[] }>;
  typedLinks: Array<{ relation: string; target: string; direction: 'out' | 'in'; confidence: number }>;
  graphNodes: Array<{ id: string; label: string; group: 'center' | 'typed' | 'ppmi' | 'analogy'; score: number }>;
  graphEdges: Array<{ source: string; target: string; label: string; weight: number; kind: 'typed' | 'ppmi' | 'analogy' }>;
}

interface WordBridge {
  from: string;
  to: string;
  connected: boolean;
  hops: number;
  path: Array<{ word: string; relationToNext: string | null; weight: number }>;
  explanation: string;
}

interface ReasoningResult {
  query: string;
  resolved: boolean;
  verdict: string;
  confidence: number;
  groundedness: number;
  proofSteps: Array<{ step: number; ruleType: string; statement: string; confidence: number }>;
  relatedRules: LogicRule[];
  contradictionsFound: Contradiction[];
  fallacyCheck: { hasFallacyRisk: boolean; note: string };
  durationMs: number;
}

interface CommResult {
  prompt: string;
  register: Register;
  response: string;
  scores: { clarity: number; logicalFlow: number; groundedness: number; coherence: number; overall: number };
  discourseMarkersUsed: string[];
  linkedConcepts: string[];
  reasoningSummary: string[];
  followUpQuestions: string[];
  durationMs: number;
}

const SOURCE_LABEL: Record<LearnedItem['sourceMode'], string> = {
  'live-web': 'Live Web',
  'custom-url': 'Custom URL',
  'curated-fallback': 'Offline Fallback',
  'user-topic': 'User Topic',
};

const REGISTER_OPTIONS: Array<{ id: Register; label: string; hint: string }> = [
  { id: 'concise', label: 'Concise', hint: 'Direct & brief' },
  { id: 'explanatory', label: 'Explanatory', hint: 'Clear & connected' },
  { id: 'socratic', label: 'Socratic', hint: 'Guided questions' },
  { id: 'analytical', label: 'Analytical', hint: 'Premise → proof' },
];

export function LearningCenterPanel({ onKnowledgeChanged }: { onKnowledgeChanged?: () => void }) {
  const [subTab, setSubTab] = useState<SubTab>('automation');
  const [status, setStatus] = useState<StatusSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Automation controls
  const [batchSize, setBatchSize] = useState(5);
  const [newTopic, setNewTopic] = useState('');
  const [newDomain, setNewDomain] = useState('');
  const [importUrl, setImportUrl] = useState('');

  // Word connections
  const [wordQuery, setWordQuery] = useState('');
  const [wordProfile, setWordProfile] = useState<WordProfile | null>(null);
  const [bridgeFrom, setBridgeFrom] = useState('');
  const [bridgeTo, setBridgeTo] = useState('');
  const [bridgeResult, setBridgeResult] = useState<WordBridge | null>(null);

  // Logic
  const [logicQuery, setLogicQuery] = useState('');
  const [logicResult, setLogicResult] = useState<ReasoningResult | null>(null);

  // Communication
  const [commPrompt, setCommPrompt] = useState('');
  const [commRegister, setCommRegister] = useState<Register>('explanatory');
  const [commResult, setCommResult] = useState<CommResult | null>(null);

  const loadStatus = useCallback(async () => {
    setError(null);
    try {
      const { data } = await fetchJsonSafe<StatusSnapshot>('/api/learning-center/status');
      setStatus(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load learning center status.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  const updateConfig = async (patch: Partial<Config>) => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<StatusSnapshot>('/api/learning-center/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
      setStatus(data);
      if (patch.schedulerEnabled !== undefined) {
        setNotice(
          patch.schedulerEnabled
            ? data.isVercelRuntime
              ? `Automation enabled (${data.config.targetPerHour}/hr target). Use /api/learning-center/cron or Run Cycle on serverless.`
              : `Background automation started (${data.config.targetPerHour}/hr · 1 item every ${data.intervalSeconds}s).`
            : 'Automation paused.'
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update settings.');
    } finally {
      setBusy(false);
    }
  };

  const runCycle = async (count: number) => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<{
        cycle: {
          processed: number;
          liveWebCount: number;
          fallbackCount: number;
          factsAdded: number;
          wordConnectionsAdded: number;
          logicRulesAdded: number;
          newTopicsDiscovered: number;
          durationMs: number;
        };
        status: StatusSnapshot;
      }>('/api/learning-center/run-cycle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ count, respectQuota: false }),
      });
      setStatus(data.status);
      onKnowledgeChanged?.();
      const c = data.cycle;
      setNotice(
        `Learned ${c.processed} item${c.processed === 1 ? '' : 's'} (${c.liveWebCount} live web, ${c.fallbackCount} offline) · +${c.factsAdded} facts · +${c.wordConnectionsAdded} word links · +${c.logicRulesAdded} logic rules · discovered ${c.newTopicsDiscovered} new topics (${c.durationMs.toFixed(0)} ms).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Learning cycle failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleAddTopic = async () => {
    const topic = newTopic.trim();
    if (!topic) return;
    setBusy(true);
    setError(null);
    try {
      const { data } = await fetchJsonSafe<{ status: StatusSnapshot }>('/api/learning-center/topics', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topic, domain: newDomain.trim() || 'User Topic' }),
      });
      setStatus(data.status);
      setNewTopic('');
      setNewDomain('');
      setNotice(`Added "${topic}" to the discovery queue.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to enqueue topic.');
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteTopic = async (id: string) => {
    try {
      const { data } = await fetchJsonSafe<{ status: StatusSnapshot }>(
        `/api/learning-center/topics/${encodeURIComponent(id)}`,
        { method: 'DELETE' }
      );
      setStatus(data.status);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not remove topic.');
    }
  };

  const handleImportUrl = async () => {
    const url = importUrl.trim();
    if (!url) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<{ item: LearnedItem | null; status: StatusSnapshot }>(
        '/api/learning-center/ingest-url',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ url }),
        }
      );
      setStatus(data.status);
      setImportUrl('');
      onKnowledgeChanged?.();
      setNotice(data.item ? `Ingested "${data.item.title}" (+${data.item.connectionsAdded} word links).` : 'Content was already learned (deduplicated).');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'URL import failed.');
    } finally {
      setBusy(false);
    }
  };

  const inspectWord = async (overrideWord?: string) => {
    const w = (overrideWord ?? wordQuery).trim();
    if (!w) return;
    if (overrideWord) setWordQuery(overrideWord);
    setError(null);
    try {
      const { data } = await fetchJsonSafe<WordProfile>(
        `/api/learning-center/word-connections?word=${encodeURIComponent(w)}`
      );
      setWordProfile(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Word lookup failed.');
    }
  };

  const runBridge = async () => {
    if (!bridgeFrom.trim() || !bridgeTo.trim()) return;
    setError(null);
    try {
      const { data } = await fetchJsonSafe<WordBridge>('/api/learning-center/word-bridge', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ from: bridgeFrom.trim(), to: bridgeTo.trim() }),
      });
      setBridgeResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Bridge lookup failed.');
    }
  };

  const runStrengthenLogic = async () => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<{
        result: { baseRules: number; derivedAdded: number; totalRules: number; contradictionsFound: number; durationMs: number };
        status: StatusSnapshot;
      }>('/api/learning-center/logic/strengthen', { method: 'POST' });
      setStatus(data.status);
      setNotice(
        `Forward-chaining complete: +${data.result.derivedAdded} derived rules (${data.result.totalRules} total, ${data.result.contradictionsFound} contradictions checked) in ${data.result.durationMs.toFixed(0)} ms.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Logic strengthening failed.');
    } finally {
      setBusy(false);
    }
  };

  const runLogicQuery = async (override?: string) => {
    const query = (override ?? logicQuery).trim();
    if (!query) return;
    if (override) setLogicQuery(override);
    setError(null);
    try {
      const { data } = await fetchJsonSafe<ReasoningResult>('/api/learning-center/logic/reason', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query }),
      });
      setLogicResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Reasoning failed.');
    }
  };

  const runCommunicate = async (overrideRegister?: Register) => {
    const prompt = commPrompt.trim();
    const register = overrideRegister ?? commRegister;
    if (!prompt) return;
    setBusy(true);
    setError(null);
    try {
      const { data } = await fetchJsonSafe<CommResult>('/api/learning-center/communicate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, register }),
      });
      setCommResult(data);
      void loadStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Communication synthesis failed.');
    } finally {
      setBusy(false);
    }
  };

  // Compute radial SVG coordinates for semantic word graph
  const radialGraph = useMemo(() => {
    if (!wordProfile || wordProfile.graphNodes.length === 0) return null;
    const cx = 210;
    const cy = 145;
    const outer = wordProfile.graphNodes.filter((n) => n.group !== 'center');
    const positions = new Map<string, { x: number; y: number }>();
    positions.set(wordProfile.word, { x: cx, y: cy });

    outer.forEach((node, idx) => {
      const angle = (idx / Math.max(1, outer.length)) * Math.PI * 2 - Math.PI / 2;
      const radius = node.group === 'typed' ? 92 : node.group === 'analogy' ? 118 : 106;
      positions.set(node.id, {
        x: cx + Math.cos(angle) * radius,
        y: cy + Math.sin(angle) * radius * 0.85,
      });
    });

    return { positions, cx, cy };
  }, [wordProfile]);

  const hourlyPct = status
    ? Math.min(100, Math.round((status.itemsLearnedLastHour / Math.max(1, status.config.targetPerHour)) * 100))
    : 0;

  return (
    <div className="space-y-5">
      {/* Top KPI Summary & 50/hr Automation Bar */}
      <section className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-[17px] font-semibold tracking-tight text-[#0F172A]">
              Autonomous Learning Center
            </h2>
            <p className="mt-0.5 text-[12px] text-[#64748B] tabular-nums">
              Target: {status?.config.targetPerHour ?? 50} data points/hour (1 every {status?.intervalSeconds ?? 72}s) ·{' '}
              {status?.isVercelRuntime ? 'Serverless Cron Mode' : status?.schedulerActive ? 'Live Scheduler Active' : 'Manual / Ready'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={busy || !status}
              onClick={() => void updateConfig({ schedulerEnabled: !status?.config.schedulerEnabled })}
              className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[12px] font-medium transition-colors disabled:opacity-45 ${
                status?.config.schedulerEnabled
                  ? 'border-[#047857] bg-[#ECFDF5] text-[#065F46]'
                  : 'border-[#CBD5E1] bg-white text-[#0F172A] hover:bg-[#F8FAFC]'
              }`}
            >
              {status?.config.schedulerEnabled ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {status?.config.schedulerEnabled ? 'Pause Auto' : 'Enable Auto (50/hr)'}
            </button>

            <div className="flex items-center overflow-hidden rounded-lg border border-[#CBD5E1]">
              <select
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="bg-white px-2 py-1.5 text-[12px] text-[#0F172A] focus:outline-none"
                aria-label="Batch size"
              >
                <option value={1}>1 item</option>
                <option value={5}>5 items</option>
                <option value={10}>10 items</option>
              </select>
              <button
                type="button"
                disabled={busy}
                onClick={() => void runCycle(batchSize)}
                className="flex items-center gap-1.5 bg-[#0F172A] px-3 py-1.5 text-[12px] font-medium text-white transition-colors hover:bg-[#1E293B] disabled:opacity-45"
              >
                <Zap className="h-3.5 w-3.5" />
                {busy ? 'Learning…' : 'Pull & Learn'}
              </button>
            </div>

            <button
              type="button"
              onClick={() => void loadStatus()}
              title="Refresh"
              className="rounded-lg border border-[#E2E8F0] p-1.5 text-[#64748B] hover:bg-[#F8FAFC] hover:text-[#0F172A]"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Hourly Quota Progress */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-[12px] tabular-nums">
            <span className="font-medium text-[#334155]">
              Hourly Progress: {status?.itemsLearnedLastHour ?? 0} / {status?.config.targetPerHour ?? 50} data points
            </span>
            <span className="text-[#64748B]">{hourlyPct}%</span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-[#F1F5F9]">
            <div
              className="h-full rounded-full bg-[#0F172A] transition-all duration-300"
              style={{ width: `${hourlyPct}%` }}
            />
          </div>
        </div>

        {/* Compact Metrics Strip */}
        <div className="grid grid-cols-2 gap-3 border-t border-[#F1F5F9] pt-3 text-[12px] tabular-nums sm:grid-cols-5">
          <div>
            <p className="text-[#64748B]">Learned Items</p>
            <p className="text-[18px] font-semibold text-[#0F172A]">{status?.totalItemsLearned ?? 0}</p>
          </div>
          <div>
            <p className="text-[#64748B]">Word Connections</p>
            <p className="text-[18px] font-semibold text-[#0F172A]">{status?.totalWordConnections ?? 0}</p>
          </div>
          <div>
            <p className="text-[#64748B]">Logic Rules</p>
            <p className="text-[18px] font-semibold text-[#0F172A]">
              {status?.totalLogicRules ?? 0}
              {(status?.derivedLogicRules ?? 0) > 0 && (
                <span className="ml-1 text-[11px] font-medium text-[#047857]">+{status?.derivedLogicRules} deduced</span>
              )}
            </p>
          </div>
          <div>
            <p className="text-[#64748B]">Queue / Discovered</p>
            <p className="text-[18px] font-semibold text-[#0F172A]">
              {status?.pendingTopicsCount ?? 0}
              <span className="ml-1 text-[11px] font-normal text-[#64748B]">({status?.discoveredTopicsCount ?? 0} auto)</span>
            </p>
          </div>
          <div>
            <p className="text-[#64748B]">Avg Comm Score</p>
            <p className="text-[18px] font-semibold text-[#0F172A]">
              {status && status.avgCommScore > 0 ? `${Math.round(status.avgCommScore * 100)}%` : '—'}
            </p>
          </div>
        </div>
      </section>

      {error && (
        <div className="rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-4 py-2 text-[12px] text-[#991B1B]">
          {error}
        </div>
      )}
      {notice && (
        <div className="rounded-lg border border-[#A7F3D0] bg-[#ECFDF5] px-4 py-2 text-[12px] font-medium text-[#065F46] tabular-nums">
          {notice}
        </div>
      )}

      {/* Sub Navigation */}
      <nav className="flex flex-wrap gap-1 border-b border-[#E2E8F0] pb-2">
        {[
          { id: 'automation' as const, label: 'Automation & Feed', icon: Globe },
          { id: 'words' as const, label: 'Word Connections', icon: Link2 },
          { id: 'logic' as const, label: 'Logic & Reasoning', icon: GitBranch },
          { id: 'comm' as const, label: 'Communication Lab', icon: MessageCircle },
        ].map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            onClick={() => setSubTab(id)}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors ${
              subTab === id
                ? 'bg-[#0F172A] text-white'
                : 'text-[#64748B] hover:bg-[#F1F5F9] hover:text-[#0F172A]'
            }`}
          >
            <Icon className="h-3.5 w-3.5" />
            {label}
          </button>
        ))}
      </nav>

      {/* SUBTAB 1: AUTOMATION & SELF-DISCOVERED FEED */}
      {subTab === 'automation' && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Left: Discovery Queue & Settings */}
          <section className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5 lg:col-span-5">
            <div className="flex items-center justify-between">
              <h3 className="text-[14px] font-semibold text-[#0F172A]">Self-Discovery Controls</h3>
              <select
                value={status?.config.language ?? 'en'}
                onChange={(e) => void updateConfig({ language: e.target.value as 'en' | 'tr' | 'both' })}
                className="rounded-md border border-[#E2E8F0] bg-white px-2 py-1 text-[12px] text-[#334155]"
              >
                <option value="en">English (Wiki)</option>
                <option value="tr">Turkish (Wiki)</option>
                <option value="both">EN + TR</option>
              </select>
            </div>

            <div className="grid grid-cols-2 gap-3 text-[12px] text-[#475569]">
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={status?.config.allowLiveWeb ?? true}
                  onChange={(e) => void updateConfig({ allowLiveWeb: e.target.checked })}
                  className="h-3.5 w-3.5 accent-[#0F172A]"
                />
                Live Web Pulling
              </label>
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={status?.config.autoExpandTopics ?? true}
                  onChange={(e) => void updateConfig({ autoExpandTopics: e.target.checked })}
                  className="h-3.5 w-3.5 accent-[#0F172A]"
                />
                Auto-Find Next Topics
              </label>
            </div>

            <div className="space-y-2 border-t border-[#F1F5F9] pt-3">
              <p className="text-[12px] font-medium text-[#334155]">Queue a Topic</p>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={newTopic}
                  onChange={(e) => setNewTopic(e.target.value)}
                  placeholder="e.g. Quantum mechanics, Game theory…"
                  className="flex-1 rounded-lg border border-[#CBD5E1] px-3 py-1.5 text-[13px] text-[#0F172A] focus:border-[#0F172A] focus:outline-none"
                />
                <button
                  type="button"
                  disabled={busy || newTopic.trim().length < 2}
                  onClick={() => void handleAddTopic()}
                  className="flex items-center gap-1 rounded-lg bg-[#0F172A] px-3 py-1.5 text-[12px] font-medium text-white disabled:opacity-45"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Add
                </button>
              </div>
              <input
                type="text"
                value={newDomain}
                onChange={(e) => setNewDomain(e.target.value)}
                placeholder="Domain (optional, e.g. Physics)"
                className="w-full rounded-lg border border-[#E2E8F0] px-3 py-1 text-[12px] text-[#475569] focus:border-[#0F172A] focus:outline-none"
              />
            </div>

            <div className="space-y-2 border-t border-[#F1F5F9] pt-3">
              <p className="text-[12px] font-medium text-[#334155]">Pull Direct HTTPS Source</p>
              <div className="flex gap-2">
                <input
                  type="url"
                  value={importUrl}
                  onChange={(e) => setImportUrl(e.target.value)}
                  placeholder="https://en.wikipedia.org/api/rest_v1/page/summary/Logic"
                  className="flex-1 rounded-lg border border-[#CBD5E1] px-3 py-1.5 text-[12px] text-[#0F172A] focus:border-[#0F172A] focus:outline-none"
                />
                <button
                  type="button"
                  disabled={busy || !importUrl.trim()}
                  onClick={() => void handleImportUrl()}
                  className="rounded-lg border border-[#0F172A] px-3 py-1.5 text-[12px] font-medium text-[#0F172A] hover:bg-[#F8FAFC] disabled:opacity-45"
                >
                  Ingest
                </button>
              </div>
            </div>

            <div className="border-t border-[#F1F5F9] pt-3">
              <p className="mb-2 text-[12px] font-medium text-[#334155] tabular-nums">
                Discovery Queue ({status?.pendingTopicsCount ?? 0} pending)
              </p>
              <div className="max-h-56 divide-y divide-[#F1F5F9] overflow-y-auto text-[12px]">
                {(status?.pendingTopics ?? []).map((t) => (
                  <div key={t.id} className="flex items-center justify-between gap-2 py-1.5">
                    <div className="min-w-0">
                      <p className="truncate font-medium text-[#0F172A]">{t.topic}</p>
                      <p className="truncate text-[11px] text-[#64748B]">
                        {t.domain} · from {t.discoveredFrom}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => void handleDeleteTopic(t.id)}
                      className="rounded p-1 text-[#94A3B8] hover:bg-[#FEF2F2] hover:text-[#DC2626]"
                      title="Remove topic"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                ))}
                {!loading && (status?.pendingTopics?.length ?? 0) === 0 && (
                  <p className="py-4 text-center text-[#64748B]">Queue empty — add a topic to explore.</p>
                )}
              </div>
            </div>
          </section>

          {/* Right: Recent Learned Items Feed */}
          <section className="space-y-3 rounded-xl border border-[#E2E8F0] bg-white p-5 lg:col-span-7">
            <div className="flex items-center justify-between">
              <h3 className="text-[14px] font-semibold text-[#0F172A]">Autonomous Learning Feed</h3>
              <span className="text-[12px] text-[#64748B] tabular-nums">
                {status?.totalLiveWebItems ?? 0} live · {status?.totalFallbackItems ?? 0} offline
              </span>
            </div>

            {status && status.recentItems.length > 0 ? (
              <div className="max-h-[460px] divide-y divide-[#F1F5F9] overflow-y-auto">
                {status.recentItems.map((item) => (
                  <article key={item.id} className="space-y-1.5 py-3">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <h4 className="flex items-center gap-1.5 text-[14px] font-semibold text-[#0F172A]">
                          <span>{item.title}</span>
                          {item.sourceUrl && (
                            <a
                              href={item.sourceUrl}
                              target="_blank"
                              rel="noreferrer"
                              className="text-[#64748B] hover:text-[#0F172A]"
                              title="Open source"
                            >
                              <ExternalLink className="h-3 w-3" />
                            </a>
                          )}
                        </h4>
                        <p className="text-[11px] text-[#64748B] tabular-nums">
                          {item.domain} · {SOURCE_LABEL[item.sourceMode]} · Quality {Math.round(item.qualityScore * 100)}%
                        </p>
                      </div>
                      <span className="shrink-0 text-[11px] text-[#64748B] tabular-nums">
                        +{item.factsExtracted} facts · +{item.connectionsAdded} links
                      </span>
                    </div>
                    <p className="text-[13px] leading-relaxed text-[#334155]">{item.summary}</p>
                    {item.newTopicsDiscovered.length > 0 && (
                      <p className="text-[11px] text-[#047857]">
                        Auto-queued next: {item.newTopicsDiscovered.join(', ')}
                      </p>
                    )}
                  </article>
                ))}
              </div>
            ) : (
              <div className="flex flex-col items-center justify-center gap-3 py-14 text-center">
                <Sparkles className="h-6 w-6 text-[#94A3B8]" />
                <p className="max-w-sm text-[13px] text-[#64748B]">
                  Click <strong>Pull &amp; Learn</strong> to fetch real knowledge, index PPMI word connections, extract logical rules, and auto-discover follow-up topics.
                </p>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void runCycle(5)}
                  className="rounded-lg bg-[#0F172A] px-4 py-2 text-[13px] font-medium text-white hover:bg-[#1E293B]"
                >
                  Run First 5-Item Cycle
                </button>
              </div>
            )}
          </section>
        </div>
      )}

      {/* SUBTAB 2: WORD CONNECTIONS & SEMANTIC BRIDGE */}
      {subTab === 'words' && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <section className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5 lg:col-span-5">
            <h3 className="text-[14px] font-semibold text-[#0F172A]">Explore Word Connections</h3>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void inspectWord();
              }}
              className="flex gap-2"
            >
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#94A3B8]" />
                <input
                  type="text"
                  value={wordQuery}
                  onChange={(e) => setWordQuery(e.target.value)}
                  placeholder="Inspect a word (e.g. logic, evidence, energy)…"
                  className="w-full rounded-lg border border-[#CBD5E1] py-1.5 pl-8 pr-3 text-[13px] text-[#0F172A] focus:border-[#0F172A] focus:outline-none"
                />
              </div>
              <button
                type="submit"
                className="rounded-lg bg-[#0F172A] px-3.5 py-1.5 text-[12px] font-medium text-white"
              >
                Map
              </button>
            </form>

            {/* Hub words */}
            {status && status.topConnectedWords.length > 0 && (
              <div className="space-y-1.5">
                <p className="text-[11px] font-medium text-[#64748B]">Most Connected Concept Hubs</p>
                <div className="flex flex-wrap gap-1.5">
                  {status.topConnectedWords.slice(0, 12).map((hw) => (
                    <button
                      key={hw.word}
                      type="button"
                      onClick={() => void inspectWord(hw.word)}
                      className="rounded border border-[#E2E8F0] bg-[#F8FAFC] px-2 py-0.5 text-[12px] text-[#334155] transition-colors hover:border-[#0F172A] hover:text-[#0F172A]"
                    >
                      {hw.word} <span className="text-[10px] text-[#94A3B8]">{hw.degree}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Two-Word Bridge Finder */}
            <div className="space-y-2 border-t border-[#F1F5F9] pt-4">
              <h4 className="text-[13px] font-semibold text-[#0F172A]">Find Conceptual Bridge Between Two Words</h4>
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={bridgeFrom}
                  onChange={(e) => setBridgeFrom(e.target.value)}
                  placeholder="Word A"
                  className="w-full rounded-lg border border-[#CBD5E1] px-2.5 py-1.5 text-[13px] focus:border-[#0F172A] focus:outline-none"
                />
                <ArrowRight className="h-4 w-4 shrink-0 text-[#94A3B8]" />
                <input
                  type="text"
                  value={bridgeTo}
                  onChange={(e) => setBridgeTo(e.target.value)}
                  placeholder="Word B"
                  className="w-full rounded-lg border border-[#CBD5E1] px-2.5 py-1.5 text-[13px] focus:border-[#0F172A] focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => void runBridge()}
                  className="shrink-0 rounded-lg border border-[#0F172A] px-3 py-1.5 text-[12px] font-medium text-[#0F172A] hover:bg-[#F8FAFC]"
                >
                  Bridge
                </button>
              </div>
              {bridgeResult && (
                <div className="rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-3 text-[12px]">
                  <p className={bridgeResult.connected ? 'font-medium text-[#065F46]' : 'text-[#B45309]'}>
                    {bridgeResult.explanation}
                  </p>
                </div>
              )}
            </div>
          </section>

          <section className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5 lg:col-span-7">
            {wordProfile && wordProfile.found ? (
              <>
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h3 className="text-[16px] font-semibold capitalize text-[#0F172A]">{wordProfile.word}</h3>
                  <span className="text-[12px] text-[#64748B] tabular-nums">
                    DF {wordProfile.docFreq} · IDF {wordProfile.idf.toFixed(2)} · Centrality {Math.round(wordProfile.centrality * 100)}%
                  </span>
                </div>
                {wordProfile.definitionSnippet && (
                  <p className="text-[13px] text-[#475569]">{wordProfile.definitionSnippet}</p>
                )}

                {/* Radial Semantic Constellation */}
                {radialGraph && (
                  <div className="overflow-hidden rounded-lg border border-[#E2E8F0] bg-[#F8FAFC]">
                    <svg viewBox="0 0 420 290" className="h-[260px] w-full">
                      {wordProfile.graphEdges.map((e, i) => {
                        const a = radialGraph.positions.get(e.source);
                        const b = radialGraph.positions.get(e.target);
                        if (!a || !b) return null;
                        const stroke =
                          e.kind === 'typed' ? '#047857' : e.kind === 'analogy' ? '#4F46E5' : '#94A3B8';
                        return (
                          <g key={i}>
                            <line
                              x1={a.x}
                              y1={a.y}
                              x2={b.x}
                              y2={b.y}
                              stroke={stroke}
                              strokeWidth={Math.max(1, Math.min(3, e.weight / 2.2))}
                              strokeDasharray={e.kind === 'analogy' ? '4 3' : undefined}
                              strokeOpacity={0.65}
                            />
                          </g>
                        );
                      })}
                      {wordProfile.graphNodes.map((n) => {
                        const pos = radialGraph.positions.get(n.id);
                        if (!pos) return null;
                        const fill =
                          n.group === 'center'
                            ? '#0F172A'
                            : n.group === 'typed'
                              ? '#047857'
                              : n.group === 'analogy'
                                ? '#4F46E5'
                                : '#FFFFFF';
                        const textFill = n.group === 'ppmi' ? '#0F172A' : '#FFFFFF';
                        return (
                          <g
                            key={n.id}
                            transform={`translate(${pos.x},${pos.y})`}
                            className="cursor-pointer"
                            onClick={() => n.group !== 'center' && void inspectWord(n.id)}
                          >
                            <circle
                              r={n.group === 'center' ? 24 : 16}
                              fill={fill}
                              stroke={n.group === 'ppmi' ? '#64748B' : 'none'}
                              strokeWidth={1.2}
                            />
                            <text
                              y={n.group === 'center' ? 36 : 27}
                              textAnchor="middle"
                              fontSize="10.5"
                              fontWeight={n.group === 'center' ? 700 : 500}
                              fill="#0F172A"
                            >
                              {n.label.slice(0, 14)}
                            </text>
                            {n.group === 'center' && (
                              <text y={3.5} textAnchor="middle" fontSize="9.5" fill={textFill} fontWeight={600}>
                                {n.label.slice(0, 6)}
                              </text>
                            )}
                          </g>
                        );
                      })}
                    </svg>
                    <div className="flex flex-wrap gap-4 border-t border-[#E2E8F0] px-3 py-1.5 text-[11px] text-[#64748B]">
                      <span className="flex items-center gap-1"><span className="inline-block h-2 w-2 rounded-full bg-[#047857]" /> Logical Link</span>
                      <span className="flex items-center gap-1"><span className="inline-block h-2 w-2 rounded-full bg-[#94A3B8]" /> PPMI Co-occurrence</span>
                      <span className="flex items-center gap-1"><span className="inline-block h-2 w-2 rounded-full bg-[#4F46E5]" /> 2nd-Order Analogy</span>
                    </div>
                  </div>
                )}

                {wordProfile.analogies.length > 0 && (
                  <div className="text-[12px]">
                    <p className="font-medium text-[#0F172A]">Distributional Analogies (shared context vectors):</p>
                    <div className="mt-1 space-y-1 text-[#475569]">
                      {wordProfile.analogies.slice(0, 4).map((a) => (
                        <p key={a.word} className="tabular-nums">
                          <button type="button" onClick={() => void inspectWord(a.word)} className="font-medium text-[#4F46E5] hover:underline">
                            {a.word}
                          </button>{' '}
                          ({Math.round(a.similarity * 100)}% cosine) — shared: {a.sharedContext.join(', ')}
                        </p>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="flex flex-col items-center justify-center gap-2 py-16 text-center text-[13px] text-[#64748B]">
                <Brain className="h-6 w-6 text-[#94A3B8]" />
                <p>Select any concept hub on the left or search a learned word to map its PPMI associations and analogies.</p>
              </div>
            )}
          </section>
        </div>
      )}

      {/* SUBTAB 3: LOGIC & REASONING FOUNDATION */}
      {subTab === 'logic' && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <section className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5 lg:col-span-6">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-[14px] font-semibold text-[#0F172A]">Deductive Reasoning Prover</h3>
              <button
                type="button"
                disabled={busy}
                onClick={() => void runStrengthenLogic()}
                className="rounded-lg border border-[#0F172A] px-3 py-1 text-[12px] font-medium text-[#0F172A] hover:bg-[#F8FAFC] disabled:opacity-45"
              >
                Strengthen Logic
              </button>
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                void runLogicQuery();
              }}
              className="flex gap-2"
            >
              <input
                type="text"
                value={logicQuery}
                onChange={(e) => setLogicQuery(e.target.value)}
                placeholder="Ask a causal/logical question (e.g. What does critical thinking reduce?)…"
                className="flex-1 rounded-lg border border-[#CBD5E1] px-3 py-2 text-[13px] text-[#0F172A] focus:border-[#0F172A] focus:outline-none"
              />
              <button
                type="submit"
                className="rounded-lg bg-[#0F172A] px-4 py-2 text-[12px] font-medium text-white"
              >
                Prove
              </button>
            </form>

            {logicResult ? (
              <div className="space-y-3 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-4">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] tabular-nums">
                  <span className={`font-semibold ${logicResult.resolved ? 'text-[#047857]' : 'text-[#B45309]'}`}>
                    {logicResult.resolved ? 'Grounded Deduction' : 'Insufficient Evidence'} · Conf {Math.round(logicResult.confidence * 100)}%
                  </span>
                  <span className="text-[#64748B]">Groundedness {Math.round(logicResult.groundedness * 100)}%</span>
                </div>
                <p className="text-[14px] leading-relaxed text-[#0F172A]">{logicResult.verdict}</p>

                {logicResult.proofSteps.length > 0 && (
                  <ol className="space-y-1 border-t border-[#E2E8F0] pt-2 text-[12px] text-[#334155] list-decimal pl-4">
                    {logicResult.proofSteps.map((s) => (
                      <li key={s.step}>
                        <span className="font-mono text-[10.5px] uppercase text-[#64748B]">[{s.ruleType}]</span>{' '}
                        {s.statement}
                      </li>
                    ))}
                  </ol>
                )}

                <p className={`border-t border-[#E2E8F0] pt-2 text-[11px] ${logicResult.fallacyCheck.hasFallacyRisk ? 'text-[#B45309]' : 'text-[#64748B]'}`}>
                  Validity check: {logicResult.fallacyCheck.note}
                </p>
              </div>
            ) : (
              <div className="rounded-lg border border-dashed border-[#CBD5E1] p-6 text-center text-[13px] text-[#64748B]">
                Test premises and causal chains against learned formal rules. Click <strong>Strengthen Logic</strong> to run forward-chaining transitivity closure.
              </div>
            )}

            {status && status.contradictions.length > 0 && (
              <div className="space-y-2 border-t border-[#F1F5F9] pt-3">
                <p className="text-[12px] font-semibold text-[#B91C1C]">
                  Detected Contradictions ({status.contradictionsCount})
                </p>
                {status.contradictions.slice(0, 4).map((c) => (
                  <div key={c.id} className="rounded border border-[#FECACA] bg-[#FEF2F2] px-3 py-2 text-[12px] text-[#991B1B]">
                    “{c.statementA}” vs “{c.statementB}”
                  </div>
                ))}
              </div>
            )}
          </section>

          <section className="space-y-3 rounded-xl border border-[#E2E8F0] bg-white p-5 lg:col-span-6">
            <div className="flex items-center justify-between">
              <h3 className="text-[14px] font-semibold text-[#0F172A]">Learned Logic Rules</h3>
              <span className="text-[12px] text-[#64748B] tabular-nums">
                {status?.totalLogicRules ?? 0} total ({status?.derivedLogicRules ?? 0} derived)
              </span>
            </div>

            {status && status.topLogicRules.length > 0 ? (
              <div className="max-h-[420px] overflow-x-auto overflow-y-auto">
                <table className="w-full border-collapse text-left text-[12px]">
                  <thead>
                    <tr className="border-b border-[#E2E8F0] text-[#64748B]">
                      <th className="py-1.5 pr-2">Rule</th>
                      <th className="py-1.5 pr-2">Origin</th>
                      <th className="py-1.5 text-right">Conf</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F1F5F9]">
                    {status.topLogicRules.map((r) => (
                      <tr key={r.id} className="hover:bg-[#F8FAFC]">
                        <td className="py-2 pr-2 text-[#0F172A]">
                          <span className="font-medium">{r.antecedent}</span>{' '}
                          <span className="font-mono text-[10.5px] text-[#047857]">{r.predicate}</span>{' '}
                          <span>{r.consequent}</span>
                        </td>
                        <td className="py-2 pr-2 text-[#64748B]">{r.derived ? 'Deduced' : 'Extracted'}</td>
                        <td className="py-2 text-right tabular-nums text-[#334155]">{Math.round(r.confidence * 100)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="py-10 text-center text-[13px] text-[#64748B]">
                Run a learning cycle to automatically extract causal, taxonomic, and conditional rules.
              </p>
            )}
          </section>
        </div>
      )}

      {/* SUBTAB 4: EFFECTIVE COMMUNICATION LAB */}
      {subTab === 'comm' && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <section className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5 lg:col-span-5">
            <h3 className="text-[14px] font-semibold text-[#0F172A]">Communication Synthesizer</h3>
            <div className="grid grid-cols-2 gap-2">
              {REGISTER_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => {
                    setCommRegister(opt.id);
                    if (commPrompt.trim()) void runCommunicate(opt.id);
                  }}
                  className={`rounded-lg border px-3 py-2 text-left transition-colors ${
                    commRegister === opt.id
                      ? 'border-[#0F172A] bg-[#0F172A] text-white'
                      : 'border-[#E2E8F0] bg-white text-[#0F172A] hover:bg-[#F8FAFC]'
                  }`}
                >
                  <p className="text-[12px] font-semibold">{opt.label}</p>
                  <p className={`text-[11px] ${commRegister === opt.id ? 'text-[#CBD5E1]' : 'text-[#64748B]'}`}>
                    {opt.hint}
                  </p>
                </button>
              ))}
            </div>

            <textarea
              value={commPrompt}
              onChange={(e) => setCommPrompt(e.target.value)}
              rows={3}
              placeholder="Enter any topic or question to explain clearly (e.g. How does Bayesian inference improve critical thinking?)…"
              className="w-full resize-y rounded-lg border border-[#CBD5E1] px-3 py-2 text-[13px] text-[#0F172A] focus:border-[#0F172A] focus:outline-none"
            />
            <button
              type="button"
              disabled={busy || commPrompt.trim().length < 2}
              onClick={() => void runCommunicate()}
              className="w-full rounded-lg bg-[#0F172A] px-4 py-2 text-[13px] font-medium text-white hover:bg-[#1E293B] disabled:opacity-45"
            >
              Generate Structured Response
            </button>
          </section>

          <section className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5 lg:col-span-7">
            {commResult ? (
              <>
                <div className="flex items-center justify-between">
                  <h3 className="text-[14px] font-semibold capitalize text-[#0F172A]">
                    {commResult.register} Response
                  </h3>
                  <span className="text-[13px] font-semibold text-[#047857] tabular-nums">
                    Overall {Math.round(commResult.scores.overall * 100)}%
                  </span>
                </div>

                <p className="rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-4 text-[14px] leading-relaxed text-[#0F172A]">
                  {commResult.response}
                </p>

                <div className="grid grid-cols-2 gap-3 text-[12px] tabular-nums sm:grid-cols-4">
                  {[
                    { label: 'Clarity', val: commResult.scores.clarity },
                    { label: 'Logical Flow', val: commResult.scores.logicalFlow },
                    { label: 'Groundedness', val: commResult.scores.groundedness },
                    { label: 'Coherence', val: commResult.scores.coherence },
                  ].map((m) => (
                    <div key={m.label} className="space-y-1">
                      <div className="flex justify-between text-[#475569]">
                        <span>{m.label}</span>
                        <span className="font-semibold text-[#0F172A]">{Math.round(m.val * 100)}%</span>
                      </div>
                      <div className="h-1.5 rounded-full bg-[#F1F5F9]">
                        <div className="h-full rounded-full bg-[#0F172A]" style={{ width: `${Math.round(m.val * 100)}%` }} />
                      </div>
                    </div>
                  ))}
                </div>

                {commResult.linkedConcepts.length > 0 && (
                  <p className="text-[12px] text-[#64748B]">
                    Linked concepts: <span className="text-[#0F172A]">{commResult.linkedConcepts.join(' · ')}</span>
                  </p>
                )}

                {commResult.followUpQuestions.length > 0 && (
                  <div className="space-y-1 border-t border-[#F1F5F9] pt-3 text-[12px] text-[#334155]">
                    <p className="font-semibold text-[#0F172A]">Probing Follow-Up Questions</p>
                    <ul className="list-disc space-y-0.5 pl-4">
                      {commResult.followUpQuestions.map((q, i) => (
                        <li key={i}>{q}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </>
            ) : (
              <div className="flex flex-col items-center justify-center gap-2 py-16 text-center text-[13px] text-[#64748B]">
                <MessageCircle className="h-6 w-6 text-[#94A3B8]" />
                <p>Choose a communication register and generate a response evaluated on clarity, logical flow, groundedness, and coherence.</p>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
