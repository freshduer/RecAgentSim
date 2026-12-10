import React, { useState } from 'react';
import { Handle, Position, type Node, type NodeProps } from '@xyflow/react';
import { AlertCircle, AlertTriangle, X } from 'lucide-react';
import type { HealthStatus, NodeIssue, NodeKind, NodeTelemetryItem } from '../types';

export interface BlueprintNodeData extends Record<string, unknown> {
  id: string;
  kind: NodeKind;
  title: string;
  subtitle: string;
  badge: string;
  nodeGroup: string;
  physicalNodes?: string[];
  timeoutMs?: number | null;
  removable: boolean;
  telemetry?: NodeTelemetryItem;
  isSelected: boolean;
  onSelect?: () => void;
  onToggleGr?: () => void;
  onRemove?: () => void;
}

export type BlueprintFlowNode = Node<BlueprintNodeData, 'blueprintNode'>;

const STATUS_DOT: Record<HealthStatus, string> = {
  healthy: 'bg-[#15803D]',
  warning: 'bg-[#B45309]',
  critical: 'bg-[#B91C1C]',
  disabled: 'bg-[#94A3B8]',
};

const STATUS_BAR: Record<HealthStatus, string> = {
  healthy: 'bg-[#334155]',
  warning: 'bg-[#B45309]',
  critical: 'bg-[#B91C1C]',
  disabled: 'bg-[#CBD5E1]',
};

export const BlueprintNode: React.FC<NodeProps<BlueprintFlowNode>> = ({ data }) => {
  const [popoverOpen, setPopoverOpen] = useState(false);
  const status: HealthStatus = data.telemetry?.status ?? 'healthy';
  const utilPct = Math.max(0, Math.min(100, data.telemetry?.utilization_pct ?? 0));
  const hbmPct = data.telemetry?.hbm_pct;
  const issues: NodeIssue[] = data.telemetry?.issues ?? [];
  const primaryIssue = issues[0] ?? null;

  const containerAlertStyle =
    status === 'critical'
      ? 'border-l-[3px] border-l-[#B91C1C] bg-[#FEF2F2]'
      : status === 'warning'
        ? 'border-l-[3px] border-l-[#B45309] bg-[#FFFBEB]'
        : status === 'disabled'
          ? 'bg-[#F8FAFC] border-dashed opacity-75'
          : 'bg-white';

  return (
    <div
      onClick={() => data.onSelect?.()}
      className={`relative w-[238px] cursor-pointer rounded-md border border-[#E2E6EC] shadow-[0_1px_2px_rgba(15,23,42,0.04)] px-2.5 py-2 transition-colors ${containerAlertStyle} ${
        data.isSelected ? 'ring-1 ring-[#1D4ED8] border-[#1D4ED8]' : ''
      }`}
    >
      <Handle
        type="target"
        position={Position.Left}
        className="!w-2 !h-2 !bg-[#475569] !border !border-white"
      />
      <Handle
        type="target"
        position={Position.Top}
        id="top-in"
        className="!w-1.5 !h-1.5 !bg-[#64748B] !border !border-white"
      />
      <Handle
        type="target"
        position={Position.Bottom}
        id="bottom-in"
        className="!w-1.5 !h-1.5 !bg-[#64748B] !border !border-white"
      />

      {/* Compact Header Row */}
      <div className="flex items-center justify-between gap-1.5">
        <h3 className="text-[14px] font-semibold text-[#111827] truncate leading-tight">
          {data.title}
        </h3>
        <div className="flex items-center gap-1 shrink-0">
          <span className="text-[12px] font-mono tabular-nums px-1.5 py-0.5 rounded bg-[#F7F8FA] border border-[#E2E6EC] text-[#334155]">
            {data.badge}
          </span>
          <span
            className={`w-1.5 h-1.5 rounded-full shrink-0 ${STATUS_DOT[status]}`}
            title={`Status: ${status}`}
          />
          {data.removable && data.onRemove && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                data.onRemove?.();
              }}
              className="p-0.5 rounded text-[#94A3B8] hover:text-[#B91C1C] hover:bg-[#FEE2E2]"
              title="Remove node from DAG"
            >
              <X className="w-3 h-3" />
            </button>
          )}
        </div>
      </div>

      <div className="flex items-center justify-between gap-2 mt-0.5">
        <p className="text-[12px] text-[#64748B] truncate leading-tight">{data.subtitle}</p>
        <div className="flex items-center gap-1 shrink-0">
          {data.timeoutMs != null && data.timeoutMs > 0 && (
            <span
              className="text-[11px] font-mono tabular-nums px-1 py-0.2 rounded bg-[#FFFBEB] border border-[#FDE68A] text-[#B45309]"
              title={`Soft Timeout: ${data.timeoutMs} ms`}
            >
              TO {data.timeoutMs}ms
            </span>
          )}
          <span className="text-[11px] font-mono text-[#64748B] bg-[#F7F8FA] border border-[#E2E6EC] rounded px-1">
            {data.physicalNodes && data.physicalNodes.length > 0
              ? data.physicalNodes.length === 1
                ? data.physicalNodes[0].replace('_node_', '#')
                : `${data.physicalNodes[0].replace('_node_', '#')}..${data.physicalNodes.length}n`
              : data.nodeGroup === 'gpu_pool'
                ? 'GPU'
                : 'CPU'}
          </span>
        </div>
      </div>

      {/* Live Utilization Bar + optional KV HBM Bar */}
      <div className="mt-2 space-y-1.5">
        <div className="text-[12px] font-mono tabular-nums text-[#334155] truncate">
          {data.telemetry?.metric_primary ?? 'Ready'}
        </div>
        <div className="h-1 w-full rounded-sm bg-[#E2E6EC] overflow-hidden">
          <div
            className={`h-full transition-all duration-200 ${STATUS_BAR[status]}`}
            style={{ width: `${utilPct}%` }}
          />
        </div>

        {hbmPct !== undefined && (
          <div className="space-y-0.5 pt-0.5">
            <div className="flex justify-between text-[12px] font-mono tabular-nums text-[#64748B]">
              <span>KV HBM</span>
              <span className={hbmPct >= 90 ? 'text-[#B91C1C] font-semibold' : 'text-[#334155]'}>
                {hbmPct.toFixed(1)}%
              </span>
            </div>
            <div className="h-1 w-full rounded-sm bg-[#E2E6EC] overflow-hidden">
              <div
                className={`h-full transition-all duration-200 ${
                  hbmPct >= 92 ? 'bg-[#B91C1C]' : hbmPct >= 75 ? 'bg-[#B45309]' : 'bg-[#1D4ED8]'
                }`}
                style={{ width: `${Math.min(100, hbmPct)}%` }}
              />
            </div>
          </div>
        )}
      </div>

      {/* Footer Telemetry + Inline GR Toggle */}
      <div className="mt-2 pt-1.5 border-t border-[#E2E6EC] flex items-center justify-between gap-2">
        <span className="text-[12px] font-mono tabular-nums text-[#64748B] truncate">
          {data.telemetry?.metric_secondary ?? 'Click to inspect'}
        </span>
        {data.kind === 'gr_onerec' && data.onToggleGr && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              data.onToggleGr?.();
            }}
            className={`text-[12px] font-mono px-1.5 py-0.5 rounded border transition-colors ${
              status !== 'disabled'
                ? 'bg-[#18181B] border-[#18181B] text-white hover:bg-[#27272A]'
                : 'bg-white border-[#D1D5DB] text-[#475569] hover:bg-[#F7F8FA]'
            }`}
          >
            {status !== 'disabled' ? 'ON' : 'OFF'}
          </button>
        )}
      </div>

      {/* Inline Root-Cause Strip + Hover Diagnostic Popover */}
      {primaryIssue && (status === 'critical' || status === 'warning') && (
        <div
          className="relative mt-1.5"
          onMouseEnter={() => setPopoverOpen(true)}
          onMouseLeave={() => setPopoverOpen(false)}
        >
          <div
            className={`flex items-center justify-between gap-1 px-1.5 py-0.5 rounded border text-[12px] font-medium leading-tight ${
              primaryIssue.severity === 'critical'
                ? 'bg-[#FEF2F2] border-[#FECACA] text-[#B91C1C]'
                : 'bg-[#FFFBEB] border-[#FDE68A] text-[#B45309]'
            }`}
          >
            <span className="flex items-center gap-1 min-w-0 truncate">
              {primaryIssue.severity === 'critical' ? (
                <AlertCircle className="w-3 h-3 shrink-0" />
              ) : (
                <AlertTriangle className="w-3 h-3 shrink-0" />
              )}
              <span className="truncate">{primaryIssue.short_tag}</span>
            </span>
            {issues.length > 1 && (
              <span
                className={`px-1 rounded text-[11px] font-mono tabular-nums shrink-0 ${
                  primaryIssue.severity === 'critical'
                    ? 'bg-[#FEE2E2] text-[#991B1B]'
                    : 'bg-[#FEF3C7] text-[#92400E]'
                }`}
              >
                +{issues.length - 1}
              </span>
            )}
          </div>

          {popoverOpen && (
            <div
              onClick={(e) => e.stopPropagation()}
              className="nodrag nopan absolute left-0 top-full mt-1.5 z-50 w-[290px] rounded-md bg-white border border-[#CBD5E1] shadow-[0_4px_14px_rgba(15,23,42,0.12)] p-2.5 space-y-2 text-left"
            >
              <div className="flex items-center justify-between border-b border-[#E2E6EC] pb-1">
                <span className="text-[12px] font-semibold uppercase tracking-wider text-[#475569]">
                  Root-Cause Diagnostics ({issues.length})
                </span>
                <span className="text-[11px] font-mono text-[#64748B]">Click node for Quick-Fix</span>
              </div>
              <div className="space-y-2 max-h-[220px] overflow-y-auto">
                {issues.map((iss, idx) => (
                  <div
                    key={`${iss.dimension}-${idx}`}
                    className={`pl-2 border-l-2 space-y-0.5 ${
                      iss.severity === 'critical' ? 'border-l-[#B91C1C]' : 'border-l-[#B45309]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span
                        className={`text-[13px] font-semibold leading-tight ${
                          iss.severity === 'critical' ? 'text-[#991B1B]' : 'text-[#92400E]'
                        }`}
                      >
                        {iss.short_tag}
                      </span>
                      <span className="text-[11px] font-mono text-[#64748B]">{iss.dimension}</span>
                    </div>
                    <div className="text-[12px] text-[#334155] leading-snug">{iss.reason}</div>
                    <div className="text-[12px] text-[#1D4ED8] leading-snug">→ {iss.fix_suggestion}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      <Handle
        type="source"
        position={Position.Right}
        className="!w-2 !h-2 !bg-[#475569] !border !border-white"
      />
      <Handle
        type="source"
        position={Position.Top}
        id="top-out"
        className="!w-1.5 !h-1.5 !bg-[#64748B] !border !border-white"
      />
      <Handle
        type="source"
        position={Position.Bottom}
        id="bottom-out"
        className="!w-1.5 !h-1.5 !bg-[#64748B] !border !border-white"
      />
    </div>
  );
};
