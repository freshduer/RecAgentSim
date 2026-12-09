import React from 'react';
import { Handle, Position, type Node, type NodeProps } from '@xyflow/react';
import {
  Cpu,
  Database,
  Network,
  Power,
  Search,
  Sparkles,
  Zap,
} from 'lucide-react';
import type { HealthStatus, NodeKind, NodeTelemetryItem } from '../types';

export interface BlueprintNodeData extends Record<string, unknown> {
  kind: NodeKind;
  title: string;
  subtitle: string;
  badge: string;
  telemetry?: NodeTelemetryItem;
  isSelected: boolean;
  onToggleGr?: () => void;
}

export type BlueprintFlowNode = Node<BlueprintNodeData, 'blueprintNode'>;

const ICON_MAP: Record<NodeKind, React.ComponentType<{ className?: string }>> = {
  control_plane: Network,
  small_llm_pool: Cpu,
  ann_search: Search,
  gr_onerec: Sparkles,
  dlrm_ranker: Zap,
  feed_cache: Database,
};

const STATUS_STYLE: Record<
  HealthStatus,
  { border: string; dot: string; bar: string; badge: string; pulse: string }
> = {
  healthy: {
    border: 'border-emerald-500/50',
    dot: 'bg-emerald-400',
    bar: 'bg-emerald-400',
    badge: 'text-emerald-300 bg-emerald-500/10 border-emerald-500/30',
    pulse: '',
  },
  warning: {
    border: 'border-amber-400/80',
    dot: 'bg-amber-400',
    bar: 'bg-amber-400',
    badge: 'text-amber-300 bg-amber-500/15 border-amber-400/40',
    pulse: 'node-pulse-warning',
  },
  critical: {
    border: 'border-rose-500/90',
    dot: 'bg-rose-500',
    bar: 'bg-rose-500',
    badge: 'text-rose-200 bg-rose-500/20 border-rose-500/50',
    pulse: 'node-pulse-critical',
  },
  disabled: {
    border: 'border-slate-700 border-dashed',
    dot: 'bg-slate-600',
    bar: 'bg-slate-600',
    badge: 'text-slate-400 bg-slate-800/80 border-slate-700',
    pulse: '',
  },
};

export const BlueprintNode: React.FC<NodeProps<BlueprintFlowNode>> = ({ data }) => {
  const Icon = ICON_MAP[data.kind];
  const status: HealthStatus = data.telemetry?.status ?? 'healthy';
  const st = STATUS_STYLE[status];
  const utilPct = Math.max(0, Math.min(100, data.telemetry?.utilization_pct ?? 0));
  const hbmPct = data.telemetry?.hbm_pct;

  return (
    <div
      className={`w-[238px] rounded-xl bg-slate-900/95 backdrop-blur border-2 transition-all px-3 py-2.5 ${st.border} ${st.pulse} ${
        data.isSelected ? 'ring-2 ring-cyan-400/80 ring-offset-2 ring-offset-slate-950' : ''
      } ${status === 'disabled' ? 'opacity-60' : ''}`}
    >
      <Handle
        type="target"
        position={Position.Left}
        className="!w-2.5 !h-2.5 !bg-cyan-400 !border-2 !border-slate-950"
      />
      <Handle
        type="target"
        position={Position.Top}
        id="top-in"
        className="!w-2 !h-2 !bg-violet-400 !border !border-slate-950"
      />
      <Handle
        type="target"
        position={Position.Bottom}
        id="bottom-in"
        className="!w-2 !h-2 !bg-violet-400 !border !border-slate-950"
      />

      {/* Header */}
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <div className="p-1.5 rounded-lg bg-slate-800 border border-slate-700 shrink-0">
            <Icon className="w-4 h-4 text-cyan-300" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              <span className={`w-2 h-2 rounded-full shrink-0 ${st.dot}`} />
              <h3 className="text-xs font-semibold text-slate-100 truncate">{data.title}</h3>
            </div>
            <p className="text-[10px] text-slate-400 truncate mt-0.5">{data.subtitle}</p>
          </div>
        </div>

        <span className={`text-[10px] font-mono px-1.5 py-0.5 rounded border shrink-0 ${st.badge}`}>
          {data.badge}
        </span>
      </div>

      {/* Utilization & optional HBM bar */}
      <div className="mt-2.5 space-y-1.5">
        <div className="flex items-center justify-between text-[10px] font-mono">
          <span className="text-slate-400 truncate">{data.telemetry?.metric_primary ?? 'Ready'}</span>
        </div>
        <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
          <div
            className={`h-full rounded-full transition-all duration-300 ${st.bar}`}
            style={{ width: `${utilPct}%` }}
          />
        </div>
        {hbmPct !== undefined && (
          <div className="space-y-0.5">
            <div className="flex justify-between text-[9px] font-mono text-slate-400">
              <span>KV HBM Occupancy</span>
              <span className={hbmPct >= 90 ? 'text-rose-400 font-semibold' : 'text-slate-300'}>
                {hbmPct.toFixed(1)}%
              </span>
            </div>
            <div className="h-1 w-full rounded-full bg-slate-800 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  hbmPct >= 92 ? 'bg-rose-500' : hbmPct >= 75 ? 'bg-amber-400' : 'bg-cyan-400'
                }`}
                style={{ width: `${Math.min(100, hbmPct)}%` }}
              />
            </div>
          </div>
        )}
      </div>

      {/* Footer telemetry + optional inline GR toggle */}
      <div className="mt-2 pt-1.5 border-t border-slate-800/90 flex items-center justify-between gap-2">
        <span className="text-[10px] font-mono text-slate-400 truncate">
          {data.telemetry?.metric_secondary ?? 'Click to inspect'}
        </span>
        {data.kind === 'gr_onerec' && data.onToggleGr && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              data.onToggleGr?.();
            }}
            className={`flex items-center gap-1 text-[10px] font-mono px-1.5 py-0.5 rounded border transition-colors ${
              status !== 'disabled'
                ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300 hover:bg-emerald-500/25'
                : 'bg-slate-800 border-slate-600 text-slate-300 hover:bg-slate-700'
            }`}
            title="Toggle optional GR-OneRec SID plugin"
          >
            <Power className="w-2.5 h-2.5" />
            {status !== 'disabled' ? 'ON' : 'OFF'}
          </button>
        )}
      </div>

      <Handle
        type="source"
        position={Position.Right}
        className="!w-2.5 !h-2.5 !bg-cyan-400 !border-2 !border-slate-950"
      />
      <Handle
        type="source"
        position={Position.Top}
        id="top-out"
        className="!w-2 !h-2 !bg-violet-400 !border !border-slate-950"
      />
      <Handle
        type="source"
        position={Position.Bottom}
        id="bottom-out"
        className="!w-2 !h-2 !bg-amber-400 !border !border-slate-950"
      />
    </div>
  );
};
