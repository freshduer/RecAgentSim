import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Background,
  BackgroundVariant,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  applyNodeChanges,
  type Edge,
  type NodeChange,
  type NodeTypes,
} from '@xyflow/react';
import { BlueprintNode, type BlueprintFlowNode } from './BlueprintNode';
import type { BlueprintConfig, NodeKind, NodeTelemetryItem } from '../types';

interface BlueprintCanvasProps {
  blueprint: BlueprintConfig;
  telemetry: Record<NodeKind, NodeTelemetryItem> | null;
  selectedNode: NodeKind;
  onSelectNode: (kind: NodeKind) => void;
  onToggleGr: () => void;
  onDropComponent: (kind: NodeKind) => void;
}

const DEFAULT_POSITIONS: Record<NodeKind, { x: number; y: number }> = {
  control_plane: { x: 30, y: 155 },
  small_llm_pool: { x: 325, y: 55 },
  feed_cache: { x: 325, y: 270 },
  gr_onerec: { x: 630, y: 15 },
  ann_search: { x: 630, y: 185 },
  dlrm_ranker: { x: 925, y: 120 },
};

const nodeTypes: NodeTypes = {
  blueprintNode: BlueprintNode,
};

export const BlueprintCanvas: React.FC<BlueprintCanvasProps> = ({
  blueprint,
  telemetry,
  selectedNode,
  onSelectNode,
  onToggleGr,
  onDropComponent,
}) => {
  const [positions, setPositions] = useState<Record<NodeKind, { x: number; y: number }>>(DEFAULT_POSITIONS);

  const nodes: BlueprintFlowNode[] = useMemo(() => {
    const grOn = blueprint.gr_enabled && blueprint.num_gr_replicas > 0 && blueprint.routing_policy !== 'ann_only';
    const eeLabel = blueprint.early_exit_turn_cap ? `Turn-${blueprint.early_exit_turn_cap} EE` : 'Full 3-Turn';
    const modeShort =
      blueprint.cluster_mode === 'dual_mode_shared'
        ? 'DualMode'
        : blueprint.cluster_mode === 'sota_prio'
          ? 'SOTA-Prio'
          : blueprint.cluster_mode === 'naive_colocate'
            ? 'Naive-FIFO'
            : 'Static-Split';

    const specs: Array<{ kind: NodeKind; title: string; subtitle: string; badge: string }> = [
      {
        kind: 'control_plane',
        title: 'Control Plane Gateway',
        subtitle: `${blueprint.orchestrator_protocol === 'grpc' ? 'gRPC + Protobuf' : 'HTTP/1.1 + JSON'} · ${modeShort}`,
        badge: `${blueprint.cpu_nodes}x CPU`,
      },
      {
        kind: 'small_llm_pool',
        title: 'Small-LLM Pool (TP=1)',
        subtitle: `${blueprint.llm_model.replace('-Instruct', '')} · ${blueprint.kv_policy} · ${eeLabel}`,
        badge: `${blueprint.num_llm_replicas}x V100S`,
      },
      {
        kind: 'feed_cache',
        title: 'Feed Candidate Cache',
        subtitle: `Warm ${(blueprint.warm_cache_fraction * 100).toFixed(0)}% · TTL ${blueprint.feed_ttl_seconds}s`,
        badge: 'DRAM Cache',
      },
      {
        kind: 'gr_onerec',
        title: 'GR-OneRec SID Plugin',
        subtitle: grOn
          ? `Beam=${blueprint.gr_beam_width} · ${blueprint.routing_policy}`
          : 'Optional Plugin (Off)',
        badge: grOn ? `${blueprint.num_gr_replicas}x V100S` : '0 GPUs',
      },
      {
        kind: 'ann_search',
        title: 'ANN / FAISS-IVF (1M)',
        subtitle: '1M-Item Vector Retrieval',
        badge: `${blueprint.num_ann_replicas}x CPU`,
      },
      {
        kind: 'dlrm_ranker',
        title: 'DLRM Ranker Pool',
        subtitle: `Dynamic Batch <= ${blueprint.dlrm_max_batch_size}`,
        badge: `${blueprint.num_dlrm_replicas}x V100S`,
      },
    ];

    return specs.map((s) => ({
      id: s.kind,
      type: 'blueprintNode',
      position: positions[s.kind],
      data: {
        kind: s.kind,
        title: s.title,
        subtitle: s.subtitle,
        badge: s.badge,
        telemetry: telemetry?.[s.kind],
        isSelected: selectedNode === s.kind,
        onToggleGr: s.kind === 'gr_onerec' ? onToggleGr : undefined,
      },
    }));
  }, [blueprint, positions, selectedNode, telemetry, onToggleGr]);

  const edges: Edge[] = useMemo(() => {
    const grOn = blueprint.gr_enabled && blueprint.num_gr_replicas > 0 && blueprint.routing_policy !== 'ann_only';
    const fbRate = telemetry?.feed_cache?.utilization_pct ?? 20;
    const fbHot = fbRate >= 45;

    return [
      {
        id: 'e-cp-llm',
        source: 'control_plane',
        target: 'small_llm_pool',
        label: 'LC Sync Chat',
        animated: true,
        style: { stroke: '#38bdf8', strokeWidth: 2.2 },
        labelStyle: { fill: '#bae6fd', fontSize: 10, fontFamily: 'JetBrains Mono' },
        labelBgStyle: { fill: '#0f172a', fillOpacity: 0.9 },
        markerEnd: { type: MarkerType.ArrowClosed, color: '#38bdf8' },
      },
      {
        id: 'e-cp-feed',
        source: 'control_plane',
        target: 'feed_cache',
        label: 'Feed Hot Path',
        animated: true,
        style: { stroke: '#10b981', strokeWidth: 2.2 },
        labelStyle: { fill: '#a7f3d0', fontSize: 10, fontFamily: 'JetBrains Mono' },
        labelBgStyle: { fill: '#0f172a', fillOpacity: 0.9 },
        markerEnd: { type: MarkerType.ArrowClosed, color: '#10b981' },
      },
      {
        id: 'e-feed-be',
        source: 'feed_cache',
        sourceHandle: 'top-out',
        target: 'small_llm_pool',
        targetHandle: 'bottom-in',
        label: 'Async BE Refresh',
        animated: true,
        style: { stroke: '#a78bfa', strokeWidth: 1.8, strokeDasharray: '4 4' },
        labelStyle: { fill: '#ddd6fe', fontSize: 10, fontFamily: 'JetBrains Mono' },
        labelBgStyle: { fill: '#0f172a', fillOpacity: 0.9 },
        markerEnd: { type: MarkerType.ArrowClosed, color: '#a78bfa' },
      },
      {
        id: 'e-llm-gr',
        source: 'small_llm_pool',
        target: 'gr_onerec',
        label: grOn ? `GR-SID (B=${blueprint.gr_beam_width})` : 'Bypassed',
        animated: grOn,
        style: {
          stroke: grOn ? '#818cf8' : '#334155',
          strokeWidth: grOn ? 2.2 : 1.3,
          strokeDasharray: grOn ? undefined : '5 5',
        },
        labelStyle: { fill: grOn ? '#c7d2fe' : '#64748b', fontSize: 10, fontFamily: 'JetBrains Mono' },
        labelBgStyle: { fill: '#0f172a', fillOpacity: 0.9 },
        markerEnd: { type: MarkerType.ArrowClosed, color: grOn ? '#818cf8' : '#334155' },
      },
      {
        id: 'e-llm-ann',
        source: 'small_llm_pool',
        target: 'ann_search',
        label: blueprint.routing_policy === 'gr_only' && grOn ? 'Backup Recall' : 'ANN Recall',
        animated: !(blueprint.routing_policy === 'gr_only' && grOn),
        style: { stroke: '#38bdf8', strokeWidth: 1.8 },
        labelStyle: { fill: '#bae6fd', fontSize: 10, fontFamily: 'JetBrains Mono' },
        labelBgStyle: { fill: '#0f172a', fillOpacity: 0.9 },
        markerEnd: { type: MarkerType.ArrowClosed, color: '#38bdf8' },
      },
      {
        id: 'e-feed-ann-fallback',
        source: 'feed_cache',
        target: 'ann_search',
        label: `Miss Fallback (${fbRate.toFixed(0)}%)`,
        animated: true,
        style: {
          stroke: fbHot ? '#f43f5e' : '#f59e0b',
          strokeWidth: fbHot ? 2.6 : 1.9,
          strokeDasharray: '6 4',
        },
        labelStyle: { fill: fbHot ? '#fecdd3' : '#fde68a', fontSize: 10, fontFamily: 'JetBrains Mono' },
        labelBgStyle: { fill: '#0f172a', fillOpacity: 0.92 },
        markerEnd: { type: MarkerType.ArrowClosed, color: fbHot ? '#f43f5e' : '#f59e0b' },
      },
      {
        id: 'e-gr-dlrm',
        source: 'gr_onerec',
        target: 'dlrm_ranker',
        animated: grOn,
        style: {
          stroke: grOn ? '#818cf8' : '#334155',
          strokeWidth: grOn ? 2.0 : 1.2,
          strokeDasharray: grOn ? undefined : '5 5',
        },
        markerEnd: { type: MarkerType.ArrowClosed, color: grOn ? '#818cf8' : '#334155' },
      },
      {
        id: 'e-ann-dlrm',
        source: 'ann_search',
        target: 'dlrm_ranker',
        label: 'Top-K Rerank',
        animated: true,
        style: { stroke: '#22d3ee', strokeWidth: 2.0 },
        labelStyle: { fill: '#a5f3fc', fontSize: 10, fontFamily: 'JetBrains Mono' },
        labelBgStyle: { fill: '#0f172a', fillOpacity: 0.9 },
        markerEnd: { type: MarkerType.ArrowClosed, color: '#22d3ee' },
      },
    ];
  }, [blueprint, telemetry]);

  const onNodesChange = useCallback((changes: NodeChange<BlueprintFlowNode>[]) => {
    setPositions((prev) => {
      const fakeNodes: BlueprintFlowNode[] = (Object.keys(prev) as NodeKind[]).map((k) => ({
        id: k,
        type: 'blueprintNode',
        position: prev[k],
        data: { kind: k, title: '', subtitle: '', badge: '', isSelected: false },
      }));
      const updated = applyNodeChanges(changes, fakeNodes);
      const next = { ...prev };
      for (const n of updated) {
        next[n.id as NodeKind] = n.position;
      }
      return next;
    });
  }, []);

  // Ensure positions remain clean if reset is needed
  useEffect(() => {
    // Keep user-dragged positions intact across parameter edits
  }, []);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      const kind = e.dataTransfer.getData('application/recvidur-node') as NodeKind;
      if (kind) {
        onDropComponent(kind);
      }
    },
    [onDropComponent],
  );

  return (
    <div
      className="relative w-full h-full bg-slate-950"
      onDragOver={handleDragOver}
      onDrop={handleDrop}
    >
      {/* Edge Legend Overlay */}
      <div className="absolute top-3 left-3 z-10 flex flex-wrap items-center gap-3 px-3 py-1.5 rounded-lg bg-slate-900/90 border border-slate-800 backdrop-blur text-[10px] font-mono text-slate-300 pointer-events-none">
        <span className="flex items-center gap-1.5">
          <span className="w-4 h-0.5 bg-cyan-400 inline-block" /> LC Sync Path
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-4 h-0.5 bg-emerald-400 inline-block" /> Feed Cache Hit
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-4 h-0.5 border-t-2 border-dashed border-amber-400 inline-block" /> Miss Fallback
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-4 h-0.5 border-t-2 border-dotted border-violet-400 inline-block" /> Async BE Refresh
        </span>
      </div>

      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onNodeClick={(_, node) => onSelectNode(node.id as NodeKind)}
        fitView
        fitViewOptions={{ padding: 0.16 }}
        proOptions={{ hideAttribution: true }}
        minZoom={0.55}
        maxZoom={1.5}
      >
        <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="#1e293b" />
        <Controls showInteractive={false} />
        <MiniMap
          nodeColor={(n) => {
            const st = (n.data as BlueprintFlowNode['data'])?.telemetry?.status;
            if (st === 'critical') return '#f43f5e';
            if (st === 'warning') return '#f59e0b';
            if (st === 'disabled') return '#475569';
            return '#10b981';
          }}
          maskColor="rgba(2, 6, 23, 0.72)"
        />
      </ReactFlow>
    </div>
  );
};
