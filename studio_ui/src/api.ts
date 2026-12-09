import type {
  AutoPlanRequest,
  AutoPlanResponse,
  BlueprintConfig,
  CatalogResponse,
  CompareResponse,
  DAGEdgeConfig,
  DAGNodeConfig,
  DAGValidationInfo,
  PresetScenario,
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
