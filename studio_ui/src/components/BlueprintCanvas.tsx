import React, { useCallback, useMemo, useState } from 'react';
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
  control_plane: { x: 28, y: 145 },
  small_llm_pool: { x: 320, y: 45 },
  feed_cache: { x: 320, y: 260 },
  gr_onerec: { x: 620, y: 12 },
  ann_search: { x: 620, y: 175 },
  dlrm_ranker: { x: 910, y: 112 },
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
  const [hoveredEdgeId, setHoveredEdgeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);

  const nodes: BlueprintFlowNode[] = useMemo(() => {
    const grOn = blueprint.gr_enabled && blueprint.num_gr_replicas > 0 && blueprint.routing_policy !== 'ann_only';
    const eeLabel = blueprint.early_exit_turn_cap ? `Turn-${blueprint.early_exit_turn_cap} EE` : '3-Turn';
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
        subtitle: `${blueprint.orchestrator_protocol === 'grpc' ? 'gRPC' : 'HTTP/1.1'} · ${modeShort}`,
        badge: `${blueprint.cpu_nodes} CPU`,
      },
      {
        kind: 'small_llm_pool',
        title: 'Small-LLM Pool (TP=1)',
        subtitle: `${blueprint.llm_model.replace('-Instruct', '')} · ${blueprint.kv_policy} · ${eeLabel}`,
        badge: `${blueprint.num_llm_replicas} GPU`,
      },
      {
        kind: 'feed_cache',
        title: 'Feed Candidate Cache',
        subtitle: `Warm ${(blueprint.warm_cache_fraction * 100).toFixed(0)}% · TTL ${blueprint.feed_ttl_seconds}s`,
        badge: 'DRAM',
      },
      {
        kind: 'gr_onerec',
        title: 'GR-OneRec SID Plugin',
        subtitle: grOn
          ? `Beam=${blueprint.gr_beam_width} · ${blueprint.routing_policy}`
          : 'Optional Plugin (Disabled)',
        badge: grOn ? `${blueprint.num_gr_replicas} GPU` : '0 GPU',
      },
      {
        kind: 'ann_search',
        title: 'ANN / FAISS-IVF (1M)',
        subtitle: '1M-Item Vector Index',
        badge: `${blueprint.num_ann_replicas} CPU`,
      },
      {
        kind: 'dlrm_ranker',
        title: 'DLRM Ranker Pool',
        subtitle: `Dynamic Batch <= ${blueprint.dlrm_max_batch_size}`,
        badge: `${blueprint.num_dlrm_replicas} GPU`,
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
        onSelect: () => {
          setSelectedEdgeId(null);
          onSelectNode(s.kind);
        },
        onToggleGr: s.kind === 'gr_onerec' ? onToggleGr : undefined,
      },
    }));
  }, [blueprint, positions, selectedNode, telemetry, onSelectNode, onToggleGr]);

  const edges: Edge[] = useMemo(() => {
    const grOn = blueprint.gr_enabled && blueprint.num_gr_replicas > 0 && blueprint.routing_policy !== 'ann_only';
    const fbRate = telemetry?.feed_cache?.utilization_pct ?? 20;
    const fbHot = fbRate >= 45;

    const baseLabel = {
      labelStyle: { fill: '#334155', fontSize: 10, fontFamily: 'JetBrains Mono', fontWeight: 500 },
      labelBgStyle: { fill: '#FFFFFF', fillOpacity: 1, stroke: '#E2E6EC', strokeWidth: 1 },
      labelBgPadding: [4, 2] as [number, number],
      labelBgBorderRadius: 3,
    };

    const mkEdge = (
      id: string,
      source: string,
      target: string,
      color: string,
      opts: {
        label?: string;
        dash?: string;
        sourceHandle?: string;
        targetHandle?: string;
        muted?: boolean;
      } = {},
    ): Edge => {
      const active = hoveredEdgeId === id || selectedEdgeId === id;
      const strokeColor = active ? '#1D4ED8' : color;
      return {
        id,
        source,
        target,
        sourceHandle: opts.sourceHandle,
        targetHandle: opts.targetHandle,
        label: opts.label,
        animated: false,
        style: {
          stroke: strokeColor,
          strokeWidth: active ? 2.4 : opts.muted ? 1.2 : 1.5,
          strokeDasharray: opts.dash,
        },
        ...baseLabel,
        labelStyle: {
          ...baseLabel.labelStyle,
          fill: active ? '#1D4ED8' : opts.muted ? '#94A3B8' : '#334155',
        },
        markerEnd: { type: MarkerType.ArrowClosed, color: strokeColor, width: 15, height: 15 },
      };
    };

    return [
      mkEdge('e-cp-llm', 'control_plane', 'small_llm_pool', '#334155', {
        label: 'LC Sync Chat',
      }),
      mkEdge('e-cp-feed', 'control_plane', 'feed_cache', '#64748B', {
        label: 'Feed Hot Path',
      }),
      mkEdge('e-feed-be', 'feed_cache', 'small_llm_pool', '#475569', {
        sourceHandle: 'top-out',
        targetHandle: 'bottom-in',
        label: 'Async BE Refresh',
        dash: '2 3',
      }),
      mkEdge('e-llm-gr', 'small_llm_pool', 'gr_onerec', grOn ? '#334155' : '#CBD5E1', {
        label: grOn ? `GR-SID (B=${blueprint.gr_beam_width})` : 'Bypassed',
        dash: grOn ? undefined : '4 4',
        muted: !grOn,
      }),
      mkEdge('e-llm-ann', 'small_llm_pool', 'ann_search', '#334155', {
        label: blueprint.routing_policy === 'gr_only' && grOn ? 'Backup ANN' : 'ANN Recall',
      }),
      mkEdge('e-feed-ann-fallback', 'feed_cache', 'ann_search', fbHot ? '#B91C1C' : '#B45309', {
        label: `Miss Fallback (${fbRate.toFixed(0)}%)`,
        dash: '5 4',
      }),
      mkEdge('e-gr-dlrm', 'gr_onerec', 'dlrm_ranker', grOn ? '#334155' : '#CBD5E1', {
        dash: grOn ? undefined : '4 4',
        muted: !grOn,
      }),
      mkEdge('e-ann-dlrm', 'ann_search', 'dlrm_ranker', '#334155', {
        label: 'Top-K Rerank',
      }),
    ];
  }, [blueprint, telemetry, hoveredEdgeId, selectedEdgeId]);

  const onNodesChange = useCallback(
    (changes: NodeChange<BlueprintFlowNode>[]) => {
      for (const ch of changes) {
        if (ch.type === 'select' && ch.selected) {
          setSelectedEdgeId(null);
          onSelectNode(ch.id as NodeKind);
        }
      }
      const posChanges = changes.filter((ch) => ch.type === 'position');
      if (posChanges.length === 0) return;
      setPositions((prev) => {
        const fakeNodes: BlueprintFlowNode[] = (Object.keys(prev) as NodeKind[]).map((k) => ({
          id: k,
          type: 'blueprintNode',
          position: prev[k],
          data: { kind: k, title: '', subtitle: '', badge: '', isSelected: false },
        }));
        const updated = applyNodeChanges(posChanges, fakeNodes);
        const next = { ...prev };
        for (const n of updated) {
          next[n.id as NodeKind] = n.position;
        }
        return next;
      });
    },
    [onSelectNode],
  );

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
      className="relative w-full h-full bg-[#F7F8FA]"
      onDragOver={handleDragOver}
      onDrop={handleDrop}
    >
      {/* Restraint Legend */}
      <div className="absolute top-3 left-3 z-10 flex flex-wrap items-center gap-3 px-2.5 py-1 rounded-md bg-white border border-[#E2E6EC] shadow-[0_1px_2px_rgba(15,23,42,0.04)] text-[10px] font-mono text-[#475569] pointer-events-none">
        <span className="flex items-center gap-1.5">
          <span className="w-4 h-[1.5px] bg-[#334155] inline-block" /> LC Main
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-4 h-[1.5px] bg-[#64748B] inline-block" /> Feed Hit
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-4 h-0 border-t-[1.5px] border-dashed border-[#B45309] inline-block" /> Fallback
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-4 h-0 border-t-[1.5px] border-dotted border-[#475569] inline-block" /> Async BE
        </span>
      </div>

      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        nodeDragThreshold={8}
        onNodesChange={onNodesChange}
        onNodeClick={(_, node) => {
          setSelectedEdgeId(null);
          onSelectNode(node.id as NodeKind);
        }}
        onNodeDragStart={(_, node) => {
          setSelectedEdgeId(null);
          onSelectNode(node.id as NodeKind);
        }}
        onEdgeMouseEnter={(_, edge) => setHoveredEdgeId(edge.id)}
        onEdgeMouseLeave={() => setHoveredEdgeId(null)}
        onEdgeClick={(_, edge) => setSelectedEdgeId((prev) => (prev === edge.id ? null : edge.id))}
        onPaneClick={() => setSelectedEdgeId(null)}
        fitView
        fitViewOptions={{ padding: 0.16 }}
        proOptions={{ hideAttribution: true }}
        minZoom={0.55}
        maxZoom={1.5}
      >
        <Background variant={BackgroundVariant.Dots} gap={18} size={1} color="#D8DDE6" />
        <Controls showInteractive={false} />
        <MiniMap
          nodeColor={(n) => {
            const st = (n.data as BlueprintFlowNode['data'])?.telemetry?.status;
            if (st === 'critical') return '#B91C1C';
            if (st === 'warning') return '#B45309';
            if (st === 'disabled') return '#CBD5E1';
            return '#475569';
          }}
          maskColor="rgba(241, 245, 249, 0.72)"
        />
      </ReactFlow>
    </div>
  );
};
