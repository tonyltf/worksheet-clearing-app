export type OutputMode = 'color_clean' | 'grayscale_clean' | 'bw_print';
export type OutputFormat = 'png' | 'pdf';
export type PdfQuality = 'lossless' | 'compact';
export type JobStatus = 'queued' | 'processing' | 'completed' | 'failed';
export type RegionAction = 'erase' | 'keep';

export interface DetectedRegion {
  id: number;
  x: number;
  y: number;
  width: number;
  height: number;
  area: number;
  action: RegionAction;
  auto_kept?: boolean;
}

export interface PageResult {
  page: number;
  original_url: string;
  mask_url: string;
  cleaned_url: string;
  image_width: number;
  image_height: number;
  regions: DetectedRegion[];
}

export interface JobCreateResponse {
  job_id: string;
  status: JobStatus;
  page_count: number;
}

export interface JobSummary {
  job_id: string;
  title: string;
  created_at: string;
  status: JobStatus;
  progress: number;
  page_count: number;
  mode: OutputMode;
  sensitivity: number;
  revision: number;
  thumbnail_url: string | null;
}

export interface JobStatusResponse {
  job_id: string;
  title: string;
  created_at: string;
  status: JobStatus;
  progress: number;
  stage: string;
  mode: OutputMode;
  sensitivity: number;
  auto_dewarp: boolean;
  use_learned_profile?: boolean;
  output_format: OutputFormat;
  fit_a4: boolean;
  page_count: number;
  revision: number;
  results: PageResult[];
  pdf_url: string | null;
  error: string | null;
}

export interface FeedbackStatsResponse {
  keep_count: number;
  erase_count: number;
  updated_at: string;
}

export interface PropagateKeepResponse {
  job: JobStatusResponse;
  auto_kept_by_page: Record<number, number[]>;
  total_auto_kept: number;
  feedback: FeedbackStatsResponse;
}

export interface ReprocessJobOptions {
  sensitivity?: number;
  mode?: OutputMode;
  outputFormat?: OutputFormat;
  keepRegions?: Record<number, number[]>;
  page?: number;
  learnFeedback?: boolean;
}

export interface HealthResponse {
  status: string;
  device: string;
  configured_device?: string;
  segment_device?: string;
  lama_device?: string;
  active_provider?: string;
  available_providers?: string[];
  queue_mode: string;
  lama_model_loaded: boolean;
  segment_model_loaded: boolean;
}

export interface CreateJobOptions {
  files: File[];
  mode: OutputMode;
  sensitivity: number;
  autoDewarp: boolean;
  useLearnedProfile?: boolean;
  outputFormat: OutputFormat;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch('/health');
  if (!res.ok) {
    throw new Error(`Healthcheck failed (${res.status})`);
  }
  return res.json();
}

export async function fetchFeedbackStats(): Promise<FeedbackStatsResponse> {
  const res = await fetch('/api/v1/feedback');
  if (!res.ok) {
    throw new Error(`Failed loading learned profile stats (${res.status})`);
  }
  return res.json();
}

export async function resetFeedbackProfile(): Promise<FeedbackStatsResponse> {
  const res = await fetch('/api/v1/feedback', { method: 'DELETE' });
  if (!res.ok) {
    throw new Error(`Failed resetting learned profile (${res.status})`);
  }
  return res.json();
}

export async function fetchJobHistory(limit = 50): Promise<JobSummary[]> {
  const res = await fetch(`/api/v1/jobs?limit=${encodeURIComponent(String(limit))}`);
  if (!res.ok) {
    throw new Error(`Failed loading history (${res.status})`);
  }
  return res.json();
}

export async function deleteJobRecord(jobId: string): Promise<void> {
  const res = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}`, {
    method: 'DELETE',
  });
  if (!res.ok && res.status !== 204) {
    throw new Error(`Failed deleting worksheet (${res.status})`);
  }
}

export async function createClearingJob(options: CreateJobOptions): Promise<JobCreateResponse> {
  const form = new FormData();
  for (const file of options.files) {
    form.append('files[]', file, file.name);
  }
  form.append('mode', options.mode);
  form.append('sensitivity', options.sensitivity.toFixed(2));
  form.append('auto_dewarp', String(options.autoDewarp));
  form.append('use_learned_profile', String(options.useLearnedProfile ?? true));
  form.append('output_format', options.outputFormat);

  const res = await fetch('/api/v1/jobs', {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Upload failed (${res.status}): ${detail}`);
  }
  return res.json();
}

export async function reprocessClearingJob(
  jobId: string,
  options: ReprocessJobOptions,
): Promise<JobStatusResponse> {
  const body: Record<string, unknown> = {};
  if (options.sensitivity !== undefined) body.sensitivity = options.sensitivity;
  if (options.mode !== undefined) body.mode = options.mode;
  if (options.outputFormat !== undefined) body.output_format = options.outputFormat;
  if (options.keepRegions !== undefined) body.keep_regions = options.keepRegions;
  if (options.page !== undefined) body.page = options.page;
  if (options.learnFeedback !== undefined) body.learn_feedback = options.learnFeedback;

  const res = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}/reprocess`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Reprocess failed (${res.status}): ${detail}`);
  }
  return res.json();
}

export async function propagateKeepPattern(
  jobId: string,
  page: number,
  keepIds: number[],
  includeGlobalProfile = false,
): Promise<PropagateKeepResponse> {
  const res = await fetch(
    `/api/v1/jobs/${encodeURIComponent(jobId)}/pages/${page}/propagate-keep`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        keep_ids: keepIds,
        include_global_profile: includeGlobalProfile,
      }),
    },
  );
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Pattern propagation failed (${res.status}): ${detail}`);
  }
  return res.json();
}

export async function fetchJobStatus(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
  if (!res.ok) {
    throw new Error(`Status check failed (${res.status})`);
  }
  return res.json();
}

export async function cancelClearingJob(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Cancel failed (${res.status}): ${detail}`);
  }
  return res.json();
}

export async function retryClearingJob(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}/retry`, {
    method: 'POST',
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Retry failed (${res.status}): ${detail}`);
  }
  return res.json();
}

export function subscribeJobStatus(
  jobId: string,
  onUpdate: (status: JobStatusResponse) => void,
  onFallbackError?: () => void,
): () => void {
  const url = `/api/v1/jobs/${encodeURIComponent(jobId)}/events`;
  const source = new EventSource(url);

  const handleStatusEvent = (event: MessageEvent<string>) => {
    try {
      const parsed = JSON.parse(event.data) as JobStatusResponse;
      onUpdate(parsed);
      if (parsed.status === 'completed' || parsed.status === 'failed') {
        source.close();
      }
    } catch {
      // Ignore malformed SSE payload
    }
  };

  source.addEventListener('status', handleStatusEvent as EventListener);
  source.onerror = () => {
    if (onFallbackError) {
      onFallbackError();
    }
  };

  return () => {
    source.removeEventListener('status', handleStatusEvent as EventListener);
    source.close();
  };
}

export async function exportCanvasToA4(
  canvasBlob: Blob,
  format: OutputFormat,
  marginMm = 0,
  pdfQuality: PdfQuality = 'lossless',
): Promise<Blob> {
  const form = new FormData();
  form.append('file', canvasBlob, 'touchup.png');
  form.append('output_format', format);
  form.append('margin_mm', String(marginMm));
  form.append('pdf_quality', pdfQuality);

  const res = await fetch('/api/v1/export/a4', {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    throw new Error(`A4 export failed (${res.status})`);
  }
  return res.blob();
}

export async function savePageTouchup(
  jobId: string,
  page: number,
  canvasBlob: Blob,
): Promise<JobStatusResponse> {
  const form = new FormData();
  form.append('file', canvasBlob, `page_${page}_touchup.png`);

  const res = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}/pages/${page}/touchup`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Saving touch-up failed (${res.status}): ${detail}`);
  }
  return res.json();
}
