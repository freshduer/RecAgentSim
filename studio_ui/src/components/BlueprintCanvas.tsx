import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Background,
  BackgroundVariant,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  applyNodeChanges,
  useReactFlow,
  type Connection,
  type Edge,
  type NodeChange,
  type NodeTypes,
} from '@xyflow/react';
import { Trash2 } from 'lucide-react';
import { BlueprintNode, type BlueprintFlowNode } from './BlueprintNode';
import type {
  BlueprintConfig,
  DAGEdgeConfig,
  DAGNodeConfig,
  DAGValidationInfo,
  NodeKind,
  NodeTelemetryItem,
} from '../types';

interface BlueprintCanvasProps {
  blueprint: BlueprintConfig;
  dagNodes: DAGNodeConfig[];
  dagEdges: DAGEdgeConfig[];
  dagValidation: DAGValidationInfo | null;
  telemetry: Record<string, NodeTelemetryItem> | null;
  selectedNodeId: string;
  fitViewKey?: string;
  onSelectNode: (id: string) => void;
  onMoveNodes: (updater: (prev: DAGNodeConfig[]) => DAGNodeConfig[]) => void;
  onConnectEdge: (source: string, target: string) => void;
  onDeleteEdge: (edgeId: string) => void;
  onRemoveNode: (nodeId: string) => void;
  onToggleGr: () => void;
  onDropComponent: (kind: NodeKind) => void;
}

const ANCHOR_IDS = new Set(['control_plane']);

const nodeTypes: NodeTypes = {
  blueprintNode: BlueprintNode,
};

const FIT_VIEW_OPTIONS = { padding: 0.14 } as const;

const CanvasAutoFit: React.FC<{ fitViewKey?: string }> = ({ fitViewKey }) => {
  const { fitView } = useReactFlow();
  useEffect(() => {
    const id = window.requestAnimationFrame(() => {
      void fitView({ padding: 0.14, duration: 180 });
    });
    return () => window.cancelAnimationFrame(id);
  }, [fitViewKey, fitView]);
  return null;
};

export const BlueprintCanvas: React.FC<BlueprintCanvasProps> = ({
  blueprint,
  dagNodes,
  dagEdges,
  dagValidation,
  telemetry,
  selectedNodeId,
  fitViewKey,
  onSelectNode,
  onMoveNodes,
  onConnectEdge,
  onDeleteEdge,
  onRemoveNode,
  onToggleGr,
  onDropComponent,
}) => {
  const [hoveredEdgeId, setHoveredEdgeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);

  const nodes: BlueprintFlowNode[] = useMemo(() => {
    const grOn =
      blueprint.gr_enabled && blueprint.num_gr_replicas > 0 && blueprint.routing_policy !== 'ann_only';
    const eeLabel = blueprint.early_exit_turn_cap ? `Turn-${blueprint.early_exit_turn_cap} EE` : '3-Turn';
    const dlrmR = blueprint.dlrm_v2.dp_replicas ?? blueprint.num_dlrm_replicas;
    const dlrmS = blueprint.dlrm_v2.mp_shards;
    const annR = blueprint.ann_v2.replica_groups ?? blueprint.num_ann_replicas;
    const annS = blueprint.ann_v2.index_shards;

    return dagNodes.map((n) => {
      const p = (n.params ?? {}) as Record<string, unknown>;
      let title = n.label || n.id;
      let subtitle = '';
      let badge = '';

      if (n.kind === 'control_plane') {
        title = n.label || 'Control Plane Gateway';
        subtitle = `${blueprint.orchestrator_protocol === 'grpc' ? 'gRPC' : 'HTTP/1.1'} · ${blueprint.cluster_mode}`;
        badge = `${blueprint.orch_cpu_cores}c CPU`;
      } else if (n.kind === 'small_llm_pool') {
        const mName = String(p.model_name ?? blueprint.llm_model).replace('-Instruct', '');
        const kvPol = String(p.kv_policy ?? blueprint.kv_policy);
        const reps = Number(p.num_replicas ?? (n.id === 'small_llm_pool' ? blueprint.num_llm_replicas : 2));
        title = n.label || 'Small-LLM Pool (TP=1)';
        subtitle = `${mName} · ${kvPol} · ${eeLabel}`;
        badge = `${reps} GPU`;
      } else if (n.kind === 'feed_cache') {
        title = n.label || 'Materialized Feed Cache';
        subtitle = `Warm ${(blueprint.warm_cache_fraction * 100).toFixed(0)}% · ${blueprint.feed_cache_ram_gb}G RAM`;
        badge = `${blueprint.feed_cache_ram_gb}G`;
      } else if (n.kind === 'gr_onerec') {
        const useLegacy = n.id === 'gr_onerec' && Object.keys(p).length === 0;
        const gOn = useLegacy ? grOn : Boolean(p.enabled ?? true) && Number(p.num_replicas ?? 2) > 0;
        const gBw = Number(p.beam_width ?? blueprint.gr_beam_width);
        const gRep = Number(p.num_replicas ?? (n.id === 'gr_onerec' ? blueprint.num_gr_replicas : 2));
        const gArch = String(p.gr_arch ?? 'tiger_decoder_only')
          .replace('tiger_decoder_only', 'TIGER')
          .replace('onerec_enc_dec', 'OneRec')
          .replace('hstu_sequential', 'HSTU');
        const gBs = Number(p.max_batch_size ?? 1);
        title = n.label || 'GR-OneRec SID Plugin';
        subtitle = gOn ? `${gArch} · Beam=${gBw}${gBs > 1 ? ` · B=${gBs}` : ''}` : 'Disabled';
        badge = gOn ? `${gRep} GPU` : '0 GPU';
      } else if (n.kind === 'ann_search') {
        const s = Number(p.index_shards ?? (n.id === 'ann_search' ? annS : 2));
        const r = Number(p.replica_groups ?? (n.id === 'ann_search' ? annR : 2));
        const c = Number(p.cpu_cores_per_shard ?? blueprint.ann_v2.cpu_cores_per_shard);
        const cat = Number(p.catalog_million ?? blueprint.ann_v2.catalog_million);
        title = n.label || 'Vector Index (FAISS-IVF)';
        subtitle = `S=${s} Shards × R=${r} · ${cat}M vecs`;
        badge = `${s * r * c}c`;
      } else if (n.kind === 'dlrm_ranker') {
        const r = Number(p.dp_replicas ?? (n.id === 'dlrm_ranker' ? dlrmR : 2));
        const s = Number(p.mp_shards ?? (n.id === 'dlrm_ranker' ? dlrmS : 1));
        const emb = Number(p.emb_table_gb ?? (n.id === 'dlrm_ranker' ? blueprint.dlrm_v2.emb_table_gb : 32));
        const pl = String(p.emb_placement ?? (n.id === 'dlrm_ranker' ? blueprint.dlrm_v2.emb_placement : 'gpu_hbm'));
        const hc = Number(p.hbm_cache_gb ?? (n.id === 'dlrm_ranker' ? blueprint.dlrm_v2.hbm_cache_gb ?? 0 : 0));
        const hhr = Number(p.hbm_cache_hit_rate ?? (n.id === 'dlrm_ranker' ? blueprint.dlrm_v2.hbm_cache_hit_rate ?? 0 : 0));
        const iArch = String(p.interaction_arch ?? (n.id === 'dlrm_ranker' ? blueprint.dlrm_v2.interaction_arch ?? 'dot' : 'dot'));
        const archTag = iArch === 'dot' ? '' : ` · ${iArch === 'dcn_v2' ? 'DCNv2' : iArch === 'din_attention' ? 'DIN' : 'Wukong'}`;
        title = n.label || 'Sparse Table Ranker (DLRM)';
        subtitle = `R=${r}×S=${s} · ${emb}G ${pl}${pl !== 'gpu_hbm' && hc > 0 ? `+${hc}G@${Math.round(hhr * 100)}%` : ''}${archTag}`;
        badge = `${r * s} GPU`;
      } else if (n.kind === 'feature_store') {
        const c = Number(p.cpu_cores ?? blueprint.feature_store.cpu_cores);
        const ram = Number(p.ram_gb ?? blueprint.feature_store.ram_gb);
        const bpi = Number(p.bytes_per_item ?? blueprint.feature_store.bytes_per_item);
        const kc = Number(p.k_candidates ?? blueprint.feature_store.k_candidates);
        title = n.label || 'Feature Store (KV Lookup)';
        subtitle = `K=${kc} · ${bpi}B/item`;
        badge = `${c}c · ${ram}G`;
      } else if (n.kind === 'coarse_ranker') {
        const dev = String(p.device ?? blueprint.coarse_ranker.device);
        const kin = Number(p.k_in ?? blueprint.coarse_ranker.k_in);
        const kout = Number(p.k_out ?? blueprint.coarse_ranker.k_out);
        const c = Number(p.cpu_cores ?? blueprint.coarse_ranker.cpu_cores);
        const g = Number(p.gpu_replicas ?? blueprint.coarse_ranker.gpu_replicas);
        title = n.label || 'Coarse Ranker Funnel';
        subtitle = `K ${kin} -> ${kout} (${dev.toUpperCase()})`;
        badge = dev === 'gpu' ? `${g} GPU` : `${c}c`;
      } else if (n.kind === 'second_stage_reranker') {
        const dev = String(p.device ?? blueprint.second_stage_reranker.device);
        const kin = Number(p.k_in ?? blueprint.second_stage_reranker.k_in);
        const mlp = String(p.mlp_size ?? blueprint.second_stage_reranker.mlp_size);
        const c = Number(p.cpu_cores ?? blueprint.second_stage_reranker.cpu_cores);
        const g = Number(p.gpu_replicas ?? blueprint.second_stage_reranker.gpu_replicas);
        title = n.label || '2nd-Stage Reranker';
        subtitle = `Top-${kin} · MLP ${mlp}`;
        badge = dev === 'gpu' ? `${g} GPU` : `${c}c`;
      } else {
        const cs = blueprint.custom_stages.find((c) => c.stage_id === n.id);
        const p50 = Number(p.p50_ms ?? cs?.p50_ms ?? 4.0);
        const p99 = Number(p.p99_ms ?? cs?.p99_ms ?? 10.0);
        const c = Number(p.cpu_cores ?? cs?.cpu_cores ?? 4);
        const ram = Number(p.ram_gb ?? cs?.ram_gb ?? 4);
        title = String(p.label ?? cs?.label ?? n.label ?? 'Custom Stage');
        subtitle = `p50=${p50}ms · p99=${p99}ms`;
        badge = `${c}c · ${ram}G`;
      }

      if (n.kind !== 'control_plane' && n.kind !== 'small_llm_pool' && n.kind !== 'feed_cache') {
        const tf = p.traffic_fraction != null ? Number(p.traffic_fraction) : 1.0;
        const bm = String(p.branch_mode ?? 'parallel_fanout');
        if (bm === 'exclusive_split') {
          subtitle = `${subtitle} · Split ${Math.round(tf * 100)}%`;
        } else if (tf < 0.999) {
          subtitle = `${subtitle} · ${Math.round(tf * 100)}% Traffic`;
        }
      }

      const tItem = telemetry?.[n.id];
      return {
        id: n.id,
        type: 'blueprintNode',
        position: { x: n.x, y: n.y },
        data: {
          id: n.id,
          kind: n.kind,
          title,
          subtitle,
          badge,
          nodeGroup: n.node_group,
          physicalNodes: tItem?.physical_nodes ?? (n.physical_node_id ? [n.physical_node_id] : undefined),
          timeoutMs: n.timeout_ms,
          removable: !ANCHOR_IDS.has(n.id),
          telemetry: tItem,
          isSelected: selectedNodeId === n.id,
          onSelect: () => {
            setSelectedEdgeId(null);
            onSelectNode(n.id);
          },
          onToggleGr: n.id === 'gr_onerec' ? onToggleGr : undefined,
          onRemove: !ANCHOR_IDS.has(n.id) ? () => onRemoveNode(n.id) : undefined,
        },
      };
    });
  }, [blueprint, dagNodes, selectedNodeId, telemetry, onSelectNode, onToggleGr, onRemoveNode]);

  const edges: Edge[] = useMemo(() => {
    const fbRate = telemetry?.feed_cache?.utilization_pct ?? 20;
    const fbHot = fbRate >= 45;
    const enabledSet = new Set(dagNodes.filter((n) => n.enabled).map((n) => n.id));

    return dagEdges.map((e) => {
      const active = hoveredEdgeId === e.id || selectedEdgeId === e.id;
      const muted = !enabledSet.has(e.source) || !enabledSet.has(e.target);

      let baseColor = '#334155';
      let dash: string | undefined = undefined;
      let label: string | undefined = undefined;
      let sourceHandle: string | undefined = undefined;
      let targetHandle: string | undefined = undefined;

      if (e.edge_kind === 'feed_hot') {
        baseColor = '#64748B';
        label = 'Feed Hit';
      } else if (e.edge_kind === 'feed_fallback') {
        baseColor = fbHot ? '#B91C1C' : '#B45309';
        dash = '5 4';
        label = `Fallback (${fbRate.toFixed(0)}%)`;
      } else if (e.edge_kind === 'be_refresh') {
        baseColor = '#475569';
        dash = '2 3';
        label = 'Async BE';
        sourceHandle = 'top-out';
        targetHandle = 'bottom-in';
      } else {
        if (e.source === 'control_plane' && e.target === 'small_llm_pool') label = 'LC Chat';
        else if (e.target === 'gr_onerec') label = muted ? 'Bypassed' : `GR B=${blueprint.gr_beam_width}`;
        else if (e.source === 'coarse_ranker') label = `K=${blueprint.coarse_ranker.k_out}`;
      }

      const strokeColor = active ? '#1D4ED8' : muted ? '#CBD5E1' : baseColor;
      return {
        id: e.id,
        source: e.source,
        target: e.target,
        sourceHandle,
        targetHandle,
        label,
        animated: false,
        style: {
          stroke: strokeColor,
          strokeWidth: active ? 2.4 : muted ? 1.2 : 1.5,
          strokeDasharray: muted ? '4 4' : dash,
        },
        labelStyle: {
          fill: active ? '#1D4ED8' : muted ? '#94A3B8' : '#334155',
          fontSize: 12,
          fontFamily: 'JetBrains Mono',
          fontWeight: 500,
        },
        labelBgStyle: { fill: '#FFFFFF', fillOpacity: 1, stroke: '#E2E6EC', strokeWidth: 1 },
        labelBgPadding: [4, 2] as [number, number],
        labelBgBorderRadius: 3,
        markerEnd: { type: MarkerType.ArrowClosed, color: strokeColor, width: 14, height: 14 },
      };
    });
  }, [blueprint, dagNodes, dagEdges, telemetry, hoveredEdgeId, selectedEdgeId]);

  const onNodesChange = useCallback(
    (changes: NodeChange<BlueprintFlowNode>[]) => {
      for (const ch of changes) {
        if (ch.type === 'select' && ch.selected) {
          setSelectedEdgeId(null);
          onSelectNode(ch.id);
        }
      }
      const posChanges = changes.filter((ch) => ch.type === 'position');
      if (posChanges.length === 0) return;
      onMoveNodes((prev) => {
        const fakeNodes: BlueprintFlowNode[] = prev.map((n) => ({
          id: n.id,
          type: 'blueprintNode',
          position: { x: n.x, y: n.y },
          data: {
            id: n.id,
            kind: n.kind,
            title: n.label,
            subtitle: '',
            badge: '',
            nodeGroup: n.node_group,
            removable: false,
            isSelected: false,
          },
        }));
        const updated = applyNodeChanges(posChanges, fakeNodes);
        const posById = new Map(updated.map((u) => [u.id, u.position]));
        return prev.map((n) => {
          const p = posById.get(n.id);
          return p ? { ...n, x: Math.round(p.x), y: Math.round(p.y) } : n;
        });
      });
    },
    [onMoveNodes, onSelectNode],
  );

  const handleConnect = useCallback(
    (conn: Connection) => {
      if (conn.source && conn.target && conn.source !== conn.target) {
        onConnectEdge(conn.source, conn.target);
      }
    },
    [onConnectEdge],
  );

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      const kind = e.dataTransfer.getData('application/recvidur-node') as NodeKind;
      if (kind) onDropComponent(kind);
    },
    [onDropComponent],
  );

  return (
    <div
      className="relative w-full h-full bg-[#F7F8FA]"
      onDragOver={handleDragOver}
      onDrop={handleDrop}
    >
      {/* Top-Left Legend + Interactive Edge Controls */}
      <div className="absolute top-2.5 left-2.5 z-10 flex flex-wrap items-center gap-2">
        <div className="flex flex-wrap items-center gap-3 px-2.5 py-1 rounded-md bg-white border border-[#E2E6EC] shadow-[0_1px_2px_rgba(15,23,42,0.04)] text-[12px] font-mono text-[#475569]">
          <span className="flex items-center gap-1.5">
            <span className="w-3.5 h-[1.5px] bg-[#334155] inline-block" /> LC DAG
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3.5 h-[1.5px] bg-[#64748B] inline-block" /> Feed Hit
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3.5 h-0 border-t-[1.5px] border-dashed border-[#B45309] inline-block" /> Fallback
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3.5 h-0 border-t-[1.5px] border-dotted border-[#475569] inline-block" /> Async BE
          </span>
          <span className="text-[#94A3B8] border-l border-[#E2E6EC] pl-2">
            Drag ports to connect · Click edge to remove
          </span>
        </div>

        {selectedEdgeId && (
          <button
            type="button"
            onClick={() => {
              onDeleteEdge(selectedEdgeId);
              setSelectedEdgeId(null);
            }}
            className="flex items-center gap-1 px-2 py-1 rounded-md bg-[#FEF2F2] border border-[#FECACA] text-[12px] font-medium text-[#B91C1C] hover:bg-[#FEE2E2]"
          >
            <Trash2 className="w-3 h-3" />
            Delete Selected Edge
          </button>
        )}
      </div>

      {/* Live DAG Validation Error/Warning Pill */}
      {dagValidation && (!dagValidation.valid || dagValidation.warnings.length > 0) && (
        <div className="absolute top-2.5 right-2.5 z-10 max-w-sm px-2.5 py-1.5 rounded-md border text-[13px] bg-[#FEF2F2] border-[#FECACA] text-[#991B1B] shadow-sm">
          {!dagValidation.valid ? (
            <div>
              <b>Invalid DAG:</b> {dagValidation.errors[0]}
            </div>
          ) : (
            <div className="text-[#92400E]">
              <b>Warning:</b> {dagValidation.warnings[0]}
            </div>
          )}
        </div>
      )}

      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        nodeDragThreshold={8}
        onNodesChange={onNodesChange}
        onConnect={handleConnect}
        onNodeClick={(_, node) => {
          setSelectedEdgeId(null);
          onSelectNode(node.id);
        }}
        onNodeDragStart={(_, node) => {
          setSelectedEdgeId(null);
          onSelectNode(node.id);
        }}
        onEdgeMouseEnter={(_, edge) => setHoveredEdgeId(edge.id)}
        onEdgeMouseLeave={() => setHoveredEdgeId(null)}
        onEdgeClick={(_, edge) => setSelectedEdgeId((prev) => (prev === edge.id ? null : edge.id))}
        onPaneClick={() => setSelectedEdgeId(null)}
        fitView
        fitViewOptions={FIT_VIEW_OPTIONS}
        proOptions={{ hideAttribution: true }}
        minZoom={0.35}
        maxZoom={1.5}
      >
        <CanvasAutoFit fitViewKey={fitViewKey} />
        <Background variant={BackgroundVariant.Dots} gap={18} size={1} color="#D8DDE6" />
        <Controls showInteractive={false} fitViewOptions={FIT_VIEW_OPTIONS} />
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
