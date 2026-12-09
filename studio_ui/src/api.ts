import type {
  AsyncJobProgress,
  AutoPlanRequest,
  AutoPlanResponse,
  BlueprintConfig,
  CapacityProbeResponse,
  CatalogResponse,
  CompareResponse,
  DAGEdgeConfig,
  DAGNodeConfig,
  DAGValidationInfo,
  PresetScenario,
  RightSizeRequest,
  RightSizeResponse,
  SimulationResponse,
  WorkloadConfig,
} from './types';

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${url} (${res.status}): ${text}`);
  }
  return (await res.json()) as T;
}

async function pollAsyncJob<T>(
  jobId: string,
  onProgress?: (p: AsyncJobProgress) => void,
  pollMs = 220,
): Promise<T> {
  while (true) {
    const snap = await apiFetch<AsyncJobProgress & { result?: T }>(`/api/jobs/${jobId}`);
    onProgress?.(snap);
    if (snap.status === 'done') {
      return snap.result as T;
    }
    if (snap.status === 'error') {
      throw new Error(snap.error || `Async job ${jobId} failed`);
    }
    await new Promise((resolve) => setTimeout(resolve, pollMs));
  }
}

export function fetchCatalog(): Promise<CatalogResponse> {
  return apiFetch<CatalogResponse>('/api/catalog');
}

export async function fetchPresets(): Promise<PresetScenario[]> {
  const data = await apiFetch<{ presets: PresetScenario[] }>('/api/presets');
  return data.presets;
}

export function validateDag(
  nodes: DAGNodeConfig[],
  edges: DAGEdgeConfig[],
): Promise<DAGValidationInfo> {
  return apiFetch<DAGValidationInfo>('/api/validate_dag', {
    method: 'POST',
    body: JSON.stringify({ nodes, edges }),
  });
}

export function runSimulation(
  blueprint: BlueprintConfig,
  workload: WorkloadConfig,
): Promise<SimulationResponse> {
  return apiFetch<SimulationResponse>('/api/simulate', {
    method: 'POST',
    body: JSON.stringify({ blueprint, workload }),
  });
}

export async function runSimulationWithProgress(
  blueprint: BlueprintConfig,
  workload: WorkloadConfig,
  onProgress?: (p: AsyncJobProgress) => void,
): Promise<SimulationResponse> {
  const { job_id } = await apiFetch<{ job_id: string; estimated_total_ms: number }>('/api/simulate_async', {
    method: 'POST',
    body: JSON.stringify({ blueprint, workload }),
  });
  return pollAsyncJob<SimulationResponse>(job_id, onProgress, 180);
}

export function runComparison(
  baseline: BlueprintConfig,
  candidate: BlueprintConfig,
  workload: WorkloadConfig,
): Promise<CompareResponse> {
  return apiFetch<CompareResponse>('/api/compare', {
    method: 'POST',
    body: JSON.stringify({ baseline, candidate, workload }),
  });
}

export function runAutoPlan(req: AutoPlanRequest): Promise<AutoPlanResponse> {
  return apiFetch<AutoPlanResponse>('/api/auto_plan', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export function runCapacityProbe(
  blueprint: BlueprintConfig,
  workload: WorkloadConfig,
  probeDurationS = 6.5,
): Promise<CapacityProbeResponse> {
  return apiFetch<CapacityProbeResponse>('/api/capacity_probe', {
    method: 'POST',
    body: JSON.stringify({ blueprint, workload, probe_duration_s: probeDurationS, max_scale_multiplier: 64.0 }),
  });
}

export async function runCapacityProbeWithProgress(
  blueprint: BlueprintConfig,
  workload: WorkloadConfig,
  onProgress?: (p: AsyncJobProgress) => void,
  probeDurationS = 6.5,
): Promise<CapacityProbeResponse> {
  const { job_id } = await apiFetch<{ job_id: string }>('/api/capacity_probe_async', {
    method: 'POST',
    body: JSON.stringify({ blueprint, workload, probe_duration_s: probeDurationS, max_scale_multiplier: 64.0 }),
  });
  return pollAsyncJob<CapacityProbeResponse>(job_id, onProgress, 220);
}

export function runRightSize(req: RightSizeRequest): Promise<RightSizeResponse> {
  return apiFetch<RightSizeResponse>('/api/right_size', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export function fetchSampleTrace(
  mode: 'pure_recsys' | 'dual_mode' = 'pure_recsys',
): Promise<{
  name: string;
  format: 'jsonl';
  content: string;
  meta: {
    format: string;
    total_requests: number;
    lc_requests: number;
    feed_requests: number;
    recsys_requests: number;
    duration_seconds: number;
    effective_qps: number;
  };
}> {
  return apiFetch(`/api/sample_trace?mode=${mode}`);
}
