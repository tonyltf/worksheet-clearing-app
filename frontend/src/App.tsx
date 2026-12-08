import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent } from 'react';
import {
  cancelClearingJob,
  createClearingJob,
  deleteJobRecord,
  exportCanvasToA4,
  fetchFeedbackStats,
  fetchHealth,
  fetchJobHistory,
  fetchJobStatus,
  propagateKeepPattern,
  reprocessClearingJob,
  resetFeedbackProfile,
  retryClearingJob,
  savePageTouchup,
  subscribeJobStatus,
  type FeedbackStatsResponse,
  type HealthResponse,
  type JobStatusResponse,
  type JobSummary,
  type OutputFormat,
  type OutputMode,
  type PdfQuality,
} from './api/client';
import { CompareSlider } from './components/CompareSlider';
import { PipelineProgress } from './components/PipelineProgress';
import { RegionSelector } from './components/RegionSelector';
import { TouchupCanvas, type TouchupCanvasHandle } from './components/TouchupCanvas';
import { UploadDropzone } from './components/UploadDropzone';

type ViewerTab = 'compare' | 'regions' | 'touchup';

const MARGIN_OPTIONS = [0, 5, 10, 15] as const;

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function syncUrlJobId(jobId: string | null): void {
  try {
    const url = new URL(window.location.href);
    if (jobId) {
      url.searchParams.set('job', jobId);
    } else {
      url.searchParams.delete('job');
    }
    window.history.replaceState({}, '', url.toString());
  } catch {
    // Ignore history API restrictions in embedded frames
  }
}

function formatJobTimestamp(iso: string): string {
  if (!iso) return '';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function buildKeepMapFromJob(job: JobStatusResponse): Record<number, number[]> {
  const map: Record<number, number[]> = {};
  for (const page of job.results) {
    map[page.page] = page.regions.filter((r) => r.action === 'keep').map((r) => r.id);
  }
  return map;
}

function sameKeepMaps(a: Record<number, number[]>, b: Record<number, number[]>): boolean {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  for (const k of keys) {
    const arrA = [...(a[Number(k)] || [])].sort((x, y) => x - y);
    const arrB = [...(b[Number(k)] || [])].sort((x, y) => x - y);
    if (arrA.length !== arrB.length) return false;
    for (let i = 0; i < arrA.length; i++) {
      if (arrA[i] !== arrB[i]) return false;
    }
  }
  return true;
}

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [feedbackStats, setFeedbackStats] = useState<FeedbackStatsResponse | null>(null);
  const [useLearnedProfile, setUseLearnedProfile] = useState<boolean>(true);
  const [resettingFeedback, setResettingFeedback] = useState<boolean>(false);

  const [history, setHistory] = useState<JobSummary[]>([]);
  const [historyLoading, setHistoryLoading] = useState<boolean>(true);
  const [deletingJobId, setDeletingJobId] = useState<string | null>(null);

  const [files, setFiles] = useState<File[]>([]);
  const [mode, setMode] = useState<OutputMode>('color_clean');
  const [sensitivity, setSensitivity] = useState<number>(0.45);
  const [autoDewarp, setAutoDewarp] = useState<boolean>(true);
  const [outputFormat, setOutputFormat] = useState<OutputFormat>('png');

  // Post-upload fine-tuning controls
  const [tuneSensitivity, setTuneSensitivity] = useState<number>(0.45);
  const [tuneMode, setTuneMode] = useState<OutputMode>('color_clean');
  const [retuneScope, setRetuneScope] = useState<'current' | 'all'>('current');
  const [keepRegionsMap, setKeepRegionsMap] = useState<Record<number, number[]>>({});
  const [reprocessing, setReprocessing] = useState<boolean>(false);
  const [propagating, setPropagating] = useState<boolean>(false);
  const [propagateNotice, setPropagateNotice] = useState<string | null>(null);
  const [cancelling, setCancelling] = useState<boolean>(false);
  const [retrying, setRetrying] = useState<boolean>(false);

  // Export options: 0mm default avoids double borders on already-A4 flatbed scans
  const [exportMarginMm, setExportMarginMm] = useState<number>(0);
  const [pdfQuality, setPdfQuality] = useState<PdfQuality>('lossless');

  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [exporting, setExporting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [activePageIndex, setActivePageIndex] = useState<number>(0);
  const [viewerTab, setViewerTab] = useState<ViewerTab>('compare');
  const [touchupStrokes, setTouchupStrokes] = useState<number>(0);
  const touchupRef = useRef<TouchupCanvasHandle | null>(null);

  const refreshHistory = useCallback(async () => {
    try {
      const items = await fetchJobHistory(50);
      setHistory(items);
    } catch {
      // Keep previous list if offline
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  const refreshFeedbackStats = useCallback(async () => {
    try {
      const stats = await fetchFeedbackStats();
      setFeedbackStats(stats);
    } catch {
      // Keep previous stats if offline
    }
  }, []);

  const handleOpenJob = useCallback(async (jobId: string) => {
    setError(null);
    setActivePageIndex(0);
    setViewerTab('compare');
    setTouchupStrokes(0);
    setReprocessing(false);
    setPropagating(false);
    setPropagateNotice(null);
    setCancelling(false);
    setRetrying(false);
    try {
      const loaded = await fetchJobStatus(jobId);
      setJob(loaded);
      setTuneSensitivity(loaded.sensitivity);
      setTuneMode(loaded.mode);
      setKeepRegionsMap(buildKeepMapFromJob(loaded));
      syncUrlJobId(loaded.job_id);
    } catch (err) {
      syncUrlJobId(null);
      setError(err instanceof Error ? err.message : 'Could not open saved worksheet.');
    }
  }, []);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
    refreshHistory();
    refreshFeedbackStats();

    const params = new URLSearchParams(window.location.search);
    const initialJobId = params.get('job');
    if (initialJobId) {
      handleOpenJob(initialJobId);
    }
  }, [refreshHistory, refreshFeedbackStats, handleOpenJob]);

  const activeStreamJobId =
    job && (job.status === 'queued' || job.status === 'processing') ? job.job_id : null;

  useEffect(() => {
    if (!activeStreamJobId) {
      return;
    }

    let closed = false;
    let fallbackTimer: number | null = null;

    const clearFallback = () => {
      if (fallbackTimer !== null) {
        window.clearInterval(fallbackTimer);
        fallbackTimer = null;
      }
    };

    const applyUpdate = (updated: JobStatusResponse) => {
      if (closed) return;
      setJob(updated);
      if (updated.status === 'completed') {
        clearFallback();
        setReprocessing(false);
        setCancelling(false);
        setRetrying(false);
        setTuneSensitivity(updated.sensitivity);
        setTuneMode(updated.mode);
        setKeepRegionsMap(buildKeepMapFromJob(updated));
        refreshHistory();
        refreshFeedbackStats();
      } else if (updated.status === 'failed') {
        clearFallback();
        setReprocessing(false);
        setCancelling(false);
        setRetrying(false);
        refreshHistory();
      }
    };

    const startFallbackPoll = () => {
      if (closed || fallbackTimer !== null) return;
      fallbackTimer = window.setInterval(async () => {
        try {
          const updated = await fetchJobStatus(activeStreamJobId);
          applyUpdate(updated);
        } catch {
          // Keep retrying gently while service restarts or reconnects
        }
      }, 2500);
    };

    const unsubscribe = subscribeJobStatus(
      activeStreamJobId,
      (updated) => {
        clearFallback();
        applyUpdate(updated);
      },
      startFallbackPoll,
    );

    return () => {
      closed = true;
      clearFallback();
      unsubscribe();
    };
  }, [activeStreamJobId, refreshHistory, refreshFeedbackStats]);

  const handleResetFeedback = async () => {
    if (resettingFeedback) return;
    setResettingFeedback(true);
    setError(null);
    try {
      const cleared = await resetFeedbackProfile();
      setFeedbackStats(cleared);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to reset learned profile.');
    } finally {
      setResettingFeedback(false);
    }
  };

  const handleSubmit = async () => {
    if (files.length === 0) return;
    setError(null);
    setSubmitting(true);
    setActivePageIndex(0);
    setViewerTab('compare');
    setTouchupStrokes(0);
    setPropagateNotice(null);
    setTuneSensitivity(sensitivity);
    setTuneMode(mode);
    setKeepRegionsMap({});

    try {
      const created = await createClearingJob({
        files,
        mode,
        sensitivity,
        autoDewarp,
        useLearnedProfile,
        outputFormat,
      });
      syncUrlJobId(created.job_id);
      setJob({
        job_id: created.job_id,
        title: files[0]?.name || `Worksheet ${created.job_id.slice(0, 8)}`,
        created_at: new Date().toISOString(),
        status: created.status,
        progress: 2,
        stage: 'queued',
        mode,
        sensitivity,
        auto_dewarp: autoDewarp,
        use_learned_profile: useLearnedProfile,
        output_format: outputFormat,
        fit_a4: false,
        page_count: created.page_count,
        revision: 1,
        results: [],
        pdf_url: null,
        error: null,
      });
      refreshHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to upload worksheet.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleReprocess = async (
    overrideKeepMap?: Record<number, number[]>,
    forcePageNumber?: number,
  ) => {
    if (!job || reprocessing) return;
    setError(null);
    setReprocessing(true);
    setPropagateNotice(null);
    setTouchupStrokes(0);

    const sensitivityChanged = Math.abs(tuneSensitivity - job.sensitivity) > 0.001;
    const nextKeep = overrideKeepMap ?? keepRegionsMap;
    const currentPageNum = job.results[activePageIndex]?.page;
    const targetPage =
      forcePageNumber ??
      (job.results.length > 1 && retuneScope === 'current' ? currentPageNum : undefined);

    try {
      const updated = await reprocessClearingJob(job.job_id, {
        sensitivity: sensitivityChanged ? tuneSensitivity : undefined,
        mode: tuneMode,
        keepRegions: sensitivityChanged ? undefined : nextKeep,
        page: targetPage,
        learnFeedback: !sensitivityChanged,
      });
      setJob(updated);
      if (updated.status === 'completed') {
        setReprocessing(false);
        setTuneSensitivity(updated.sensitivity);
        setTuneMode(updated.mode);
        setKeepRegionsMap(buildKeepMapFromJob(updated));
        refreshHistory();
        refreshFeedbackStats();
      } else if (updated.status === 'failed') {
        setReprocessing(false);
        setError(updated.error || 'Reprocessing failed.');
      }
    } catch (err) {
      setReprocessing(false);
      setError(err instanceof Error ? err.message : 'Failed to re-apply settings.');
    }
  };

  const handlePropagateKeep = async () => {
    const currentPage = job?.results[activePageIndex];
    if (!job || !currentPage || propagating || reprocessing) return;
    const sourceKeepIds = keepRegionsMap[currentPage.page] || [];
    if (sourceKeepIds.length === 0) return;

    setError(null);
    setPropagating(true);
    setPropagateNotice(null);
    setTouchupStrokes(0);

    try {
      const resp = await propagateKeepPattern(
        job.job_id,
        currentPage.page,
        sourceKeepIds,
        useLearnedProfile,
      );
      setJob(resp.job);
      setKeepRegionsMap(buildKeepMapFromJob(resp.job));
      setFeedbackStats(resp.feedback);
      refreshHistory();

      const matchedPages = Object.keys(resp.auto_kept_by_page)
        .map(Number)
        .sort((a, b) => a - b);
      if (resp.total_auto_kept > 0) {
        const pageList = matchedPages.map((p) => `P${p}`).join(', ');
        setPropagateNotice(
          `Auto-kept ${resp.total_auto_kept} matching ${resp.total_auto_kept === 1 ? 'region' : 'regions'} across ${pageList} and updated your learned profile.`,
        );
      } else {
        setPropagateNotice(
          `Applied P${currentPage.page} selections and updated your learned profile. No additional matching regions were found on other pages.`,
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed propagating pattern across pages.');
    } finally {
      setPropagating(false);
    }
  };

  const handleCancelJob = async () => {
    if (!job || cancelling) return;
    setCancelling(true);
    setError(null);
    try {
      const updated = await cancelClearingJob(job.job_id);
      setJob(updated);
      setReprocessing(false);
      refreshHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to cancel job.');
    } finally {
      setCancelling(false);
    }
  };

  const handleRetryJob = async () => {
    if (!job || retrying) return;
    setRetrying(true);
    setError(null);
    setActivePageIndex(0);
    setViewerTab('compare');
    setTouchupStrokes(0);
    setPropagateNotice(null);
    try {
      const updated = await retryClearingJob(job.job_id);
      setJob(updated);
      refreshHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to retry job.');
    } finally {
      setRetrying(false);
    }
  };

  const handleReset = () => {
    setJob(null);
    setFiles([]);
    setError(null);
    setActivePageIndex(0);
    setViewerTab('compare');
    setTouchupStrokes(0);
    setReprocessing(false);
    setPropagating(false);
    setPropagateNotice(null);
    setCancelling(false);
    setRetrying(false);
    setKeepRegionsMap({});
    syncUrlJobId(null);
    refreshHistory();
    refreshFeedbackStats();
  };

  const handleDeleteHistoryItem = async (jobId: string, event: MouseEvent<HTMLButtonElement>) => {
    event.stopPropagation();
    if (deletingJobId) return;
    setDeletingJobId(jobId);
    setError(null);
    try {
      await deleteJobRecord(jobId);
      setHistory((prev) => prev.filter((item) => item.job_id !== jobId));
      if (job?.job_id === jobId) {
        handleReset();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete saved worksheet.');
    } finally {
      setDeletingJobId(null);
    }
  };

  const activePage = job?.results[activePageIndex] ?? null;
  const serverKeepMap = useMemo(() => (job ? buildKeepMapFromJob(job) : {}), [job]);
  const regionsDirty = job !== null && !sameKeepMaps(keepRegionsMap, serverKeepMap);
  const tuneDirty =
    job !== null &&
    (Math.abs(tuneSensitivity - job.sensitivity) > 0.001 || tuneMode !== job.mode || regionsDirty);

  const activeKeepSet = useMemo(() => {
    if (!activePage) return new Set<number>();
    return new Set<number>(keepRegionsMap[activePage.page] || []);
  }, [activePage, keepRegionsMap]);

  const toggleRegion = (regionId: number) => {
    if (!activePage) return;
    setKeepRegionsMap((prev) => {
      const current = new Set(prev[activePage.page] || []);
      if (current.has(regionId)) current.delete(regionId);
      else current.add(regionId);
      return { ...prev, [activePage.page]: Array.from(current) };
    });
  };

  const setAllPageRegions = (action: 'erase' | 'keep') => {
    if (!activePage) return;
    setKeepRegionsMap((prev) => ({
      ...prev,
      [activePage.page]: action === 'keep' ? activePage.regions.map((r) => r.id) : [],
    }));
  };

  const persistActiveTouchup = async (): Promise<JobStatusResponse | null> => {
    if (!job || !activePage || !touchupRef.current || touchupStrokes === 0) {
      return job;
    }
    const canvasBlob = await touchupRef.current.exportBlob();
    if (!canvasBlob) return job;
    const updated = await savePageTouchup(job.job_id, activePage.page, canvasBlob);
    setJob(updated);
    setTouchupStrokes(0);
    refreshHistory();
    return updated;
  };

  const handleSelectPage = async (idx: number) => {
    if (idx === activePageIndex) return;
    try {
      await persistActiveTouchup();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed saving edits before switching pages.');
      return;
    }
    setActivePageIndex(idx);
  };

  const handleExportA4 = async (format: OutputFormat) => {
    if (!job || !activePage) return;
    setExporting(true);
    setError(null);

    try {
      // For multi-page PDF export, persist current page edits first so ALL pages are included
      if (format === 'pdf' && job.results.length > 1) {
        await persistActiveTouchup();
      } else if (touchupRef.current && touchupStrokes > 0) {
        const canvasBlob = await touchupRef.current.exportBlob();
        if (canvasBlob) {
          const a4Blob = await exportCanvasToA4(canvasBlob, format, exportMarginMm, pdfQuality);
          triggerDownload(a4Blob, `worksheet_p${activePage.page}_a4.${format}`);
          return;
        }
      }

      const url =
        format === 'pdf'
          ? `/api/v1/jobs/${job.job_id}/result?format=pdf&margin_mm=${exportMarginMm}&quality=${pdfQuality}`
          : `/api/v1/jobs/${job.job_id}/result?format=png&page=${activePage.page}&fit_a4=true&margin_mm=${exportMarginMm}`;
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Export failed (${res.status})`);
      }
      const blob = await res.blob();
      triggerDownload(
        blob,
        format === 'pdf'
          ? `worksheet_${job.job_id.slice(0, 8)}_a4.pdf`
          : `worksheet_${job.job_id.slice(0, 8)}_p${activePage.page}_a4.png`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Export failed.');
    } finally {
      setExporting(false);
    }
  };

  return (
    <>
      <header className="studio-header">
        <div className="studio-header-inner">
          <div className="brand">
            <span className="brand-mark" aria-hidden="true">
              C
            </span>
            <span className="brand-name">ClearSheet</span>
            <span className="brand-tag">300 DPI Worksheet Studio</span>
          </div>

          <div className="header-actions">
            <div
              className="engine-status"
              id="engine-status-pill"
              title={
                health?.active_provider
                  ? `Active ONNX Runtime Provider: ${health.active_provider}`
                  : undefined
              }
            >
              <span className={`status-dot ${health ? '' : 'offline'}`} />
              {health
                ? `${health.segment_model_loaded ? 'IS-Net' : 'Heuristic'} + ${health.lama_model_loaded ? 'LaMa ONNX' : 'CV'} · ${health.device.toUpperCase()}`
                : 'Connecting…'}
            </div>
            {job && (
              <button
                id="new-upload-btn"
                type="button"
                className="btn btn-secondary"
                onClick={handleReset}
              >
                History &amp; New Upload
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="studio-main">
        {!job && (
          <>
            <section className="hero-intro">
              <h1>Restore marked worksheets to crisp print-ready A4.</h1>
              <p>
                Automatically straightens scanner skew &amp; camera tilt, removes shadows, erases
                pencil, pen, and red grading marks via tiled inference, and reconstructs broken
                answer underlines.
              </p>
            </section>

            <section className="paper-sheet" aria-label="Worksheet upload and settings">
              <UploadDropzone files={files} onFilesChange={setFiles} />

              <div className="controls-bar">
                <div className="controls-group">
                  <div className="control-field">
                    <span className="control-label">Output Mode</span>
                    <div className="segmented" role="group" aria-label="Output mode">
                      <button
                        id="mode-color-clean"
                        type="button"
                        className={mode === 'color_clean' ? 'active' : ''}
                        onClick={() => setMode('color_clean')}
                      >
                        Color Clean
                      </button>
                      <button
                        id="mode-grayscale-clean"
                        type="button"
                        className={mode === 'grayscale_clean' ? 'active' : ''}
                        onClick={() => setMode('grayscale_clean')}
                        title="Crisp white paper with smooth grayscale shading for diagrams"
                      >
                        Grayscale
                      </button>
                      <button
                        id="mode-bw-print"
                        type="button"
                        className={mode === 'bw_print' ? 'active' : ''}
                        onClick={() => setMode('bw_print')}
                      >
                        B&amp;W Print
                      </button>
                    </div>
                  </div>

                  <div className="control-field">
                    <label htmlFor="sensitivity-slider" className="control-label">
                      <span>Sensitivity</span>
                      <span className="mono-value" id="sensitivity-value">
                        {sensitivity.toFixed(2)}
                      </span>
                    </label>
                    <input
                      id="sensitivity-slider"
                      className="range-input"
                      type="range"
                      min={0.1}
                      max={0.9}
                      step={0.05}
                      value={sensitivity}
                      onChange={(e) => setSensitivity(Number(e.target.value))}
                    />
                  </div>

                  <div className="control-field">
                    <span className="control-label">Geometry</span>
                    <label className="checkbox-pill" htmlFor="auto-dewarp-checkbox">
                      <input
                        id="auto-dewarp-checkbox"
                        type="checkbox"
                        checked={autoDewarp}
                        onChange={(e) => setAutoDewarp(e.target.checked)}
                      />
                      Auto-dewarp &amp; deskew
                    </label>
                  </div>

                  <div className="control-field">
                    <span className="control-label">Export</span>
                    <div className="segmented" role="group" aria-label="Output format">
                      <button
                        id="format-png"
                        type="button"
                        className={outputFormat === 'png' ? 'active' : ''}
                        onClick={() => setOutputFormat('png')}
                      >
                        PNG
                      </button>
                      <button
                        id="format-pdf"
                        type="button"
                        className={outputFormat === 'pdf' ? 'active' : ''}
                        onClick={() => setOutputFormat('pdf')}
                      >
                        A4 PDF
                      </button>
                    </div>
                  </div>

                  {feedbackStats && feedbackStats.keep_count > 0 && (
                    <div className="control-field" id="learned-profile-control">
                      <span className="control-label">Learned Profile</span>
                      <div className="feedback-control-row">
                        <label
                          className="checkbox-pill"
                          htmlFor="use-learned-profile-checkbox"
                          title={`Automatically protect printed elements matching ${feedbackStats.keep_count} learned KEEP and ${feedbackStats.erase_count} ERASE examples`}
                        >
                          <input
                            id="use-learned-profile-checkbox"
                            type="checkbox"
                            checked={useLearnedProfile}
                            onChange={(e) => setUseLearnedProfile(e.target.checked)}
                          />
                          Auto-keep ({feedbackStats.keep_count})
                        </label>
                        <button
                          id="reset-learned-profile-btn"
                          type="button"
                          className="btn-link-reset"
                          disabled={resettingFeedback}
                          title="Clear all learned Keep/Erase preferences"
                          onClick={handleResetFeedback}
                        >
                          {resettingFeedback ? 'Clearing…' : 'Reset'}
                        </button>
                      </div>
                    </div>
                  )}
                </div>

                <button
                  id="submit-job-btn"
                  type="button"
                  className="btn btn-primary"
                  disabled={files.length === 0 || submitting}
                  onClick={handleSubmit}
                >
                  {submitting
                    ? 'Uploading…'
                    : `Clear ${files.length > 1 ? `${files.length} Pages` : 'Worksheet'}`}
                </button>
              </div>
            </section>

            {!historyLoading && history.length > 0 && (
              <section
                className="history-section"
                id="recent-worksheets-panel"
                aria-label="Recent worksheets"
              >
                <div className="history-header">
                  <div>
                    <h2 className="history-title">Recent Worksheets</h2>
                    <p className="history-sub">
                      Saved automatically on disk — persists across browser reloads and server
                      restarts.
                    </p>
                  </div>
                  <span className="history-count">
                    {history.length} {history.length === 1 ? 'record' : 'records'}
                  </span>
                </div>

                <div className="history-grid">
                  {history.map((item) => (
                    <div
                      key={item.job_id}
                      id={`history-card-${item.job_id.slice(0, 8)}`}
                      role="button"
                      tabIndex={0}
                      className="history-card"
                      onClick={() => handleOpenJob(item.job_id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          handleOpenJob(item.job_id);
                        }
                      }}
                    >
                      <div className="history-thumb-wrap">
                        {item.thumbnail_url ? (
                          <img
                            className="history-thumb"
                            src={item.thumbnail_url}
                            alt={item.title}
                            loading="lazy"
                          />
                        ) : (
                          <span className="history-thumb-placeholder">A4</span>
                        )}
                      </div>

                      <div className="history-card-body">
                        <div className="history-card-title" title={item.title}>
                          {item.title}
                        </div>
                        <div className="history-card-meta">
                          <span>
                            {item.page_count} {item.page_count === 1 ? 'page' : 'pages'}
                          </span>
                          <span>·</span>
                          <span>
                            {item.mode === 'bw_print'
                              ? 'B&W'
                              : item.mode === 'grayscale_clean'
                                ? 'Grayscale'
                                : 'Color'}
                          </span>
                          <span>·</span>
                          <span>T {item.sensitivity.toFixed(2)}</span>
                        </div>
                        <div className="history-card-footer">
                          <span className={`history-status ${item.status}`}>{item.status}</span>
                          {item.created_at && (
                            <span className="history-date">
                              {formatJobTimestamp(item.created_at)}
                            </span>
                          )}
                        </div>
                      </div>

                      <button
                        type="button"
                        className="icon-remove-btn history-delete-btn"
                        aria-label={`Delete ${item.title}`}
                        title="Delete saved worksheet"
                        disabled={deletingJobId === item.job_id}
                        onClick={(e) => handleDeleteHistoryItem(item.job_id, e)}
                      >
                        ×
                      </button>
                    </div>
                  ))}
                </div>
              </section>
            )}
          </>
        )}

        {job && (job.status === 'queued' || job.status === 'processing') && (
          <section className="paper-sheet" aria-live="polite">
            <PipelineProgress
              stage={job.stage}
              progress={job.progress}
              pageCount={job.page_count}
              cancelling={cancelling}
              onCancel={handleCancelJob}
            />
          </section>
        )}

        {job && job.status === 'failed' && (
          <section className="paper-sheet failed-job-panel" id="failed-job-panel" role="alert">
            <div className="failed-job-copy">
              <h2 className="failed-job-title">
                {job.stage === 'cancelled'
                  ? `Cancelled: ${job.title}`
                  : `Processing Stopped: ${job.title}`}
              </h2>
              <p className="failed-job-reason">
                {job.error || 'Processing did not complete. You can retry with the saved scan.'}
              </p>
            </div>
            <div className="failed-job-actions">
              <button
                id="retry-job-btn"
                type="button"
                className="btn btn-primary"
                disabled={retrying}
                onClick={handleRetryJob}
              >
                {retrying ? 'Retrying…' : 'Retry Job'}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={handleReset}
              >
                Back to History
              </button>
            </div>
          </section>
        )}

        {job && job.status === 'completed' && activePage && (
          <section className="paper-sheet" id="results-studio">
            <div className="viewer-toolbar">
              <div className="viewer-toolbar-left">
                <div className="segmented" role="tablist" aria-label="Inspection tools">
                  <button
                    id="tab-compare"
                    type="button"
                    role="tab"
                    aria-selected={viewerTab === 'compare'}
                    className={viewerTab === 'compare' ? 'active' : ''}
                    onClick={() => setViewerTab('compare')}
                  >
                    Compare Slider
                  </button>
                  <button
                    id="tab-regions"
                    type="button"
                    role="tab"
                    aria-selected={viewerTab === 'regions'}
                    className={viewerTab === 'regions' ? 'active' : ''}
                    onClick={() => setViewerTab('regions')}
                  >
                    Select Regions ({activePage.regions.length})
                  </button>
                  <button
                    id="tab-touchup"
                    type="button"
                    role="tab"
                    aria-selected={viewerTab === 'touchup'}
                    className={viewerTab === 'touchup' ? 'active' : ''}
                    onClick={() => setViewerTab('touchup')}
                  >
                    Manual Touch-Up &amp; Draw
                  </button>
                </div>

                {job.results.length > 1 && (
                  <div className="page-pills" aria-label="Page selector">
                    {job.results.map((res, idx) => (
                      <button
                        key={res.page}
                        id={`page-select-${res.page}`}
                        type="button"
                        className={`page-pill ${idx === activePageIndex ? 'active' : ''}`}
                        onClick={() => handleSelectPage(idx)}
                      >
                        P{res.page}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <div className="viewer-toolbar-right">
                <span className="export-meta" title={job.title}>
                  {job.title} · Rev {job.revision} · {job.mode} · T {job.sensitivity.toFixed(2)}
                </span>
              </div>
            </div>

            <div className="retune-bar" id="post-upload-retune-bar">
              <div className="retune-controls">
                <div className="retune-field">
                  <label htmlFor="retune-sensitivity-slider" className="control-label">
                    <span>Adjust Sensitivity</span>
                    <span className="mono-value" id="retune-sensitivity-value">
                      {tuneSensitivity.toFixed(2)}
                    </span>
                  </label>
                  <input
                    id="retune-sensitivity-slider"
                    className="range-input"
                    type="range"
                    min={0.1}
                    max={0.9}
                    step={0.05}
                    value={tuneSensitivity}
                    onChange={(e) => setTuneSensitivity(Number(e.target.value))}
                  />
                  <span className="retune-hint">Lower = erase more · Higher = keep more</span>
                </div>

                <div className="retune-field">
                  <span className="control-label">Mode</span>
                  <div className="segmented" role="group" aria-label="Reprocess output mode">
                    <button
                      id="retune-mode-color"
                      type="button"
                      className={tuneMode === 'color_clean' ? 'active' : ''}
                      onClick={() => setTuneMode('color_clean')}
                    >
                      Color Clean
                    </button>
                    <button
                      id="retune-mode-grayscale"
                      type="button"
                      className={tuneMode === 'grayscale_clean' ? 'active' : ''}
                      onClick={() => setTuneMode('grayscale_clean')}
                      title="Crisp white paper with smooth grayscale shading for diagrams"
                    >
                      Grayscale
                    </button>
                    <button
                      id="retune-mode-bw"
                      type="button"
                      className={tuneMode === 'bw_print' ? 'active' : ''}
                      onClick={() => setTuneMode('bw_print')}
                    >
                      B&amp;W Print
                    </button>
                  </div>
                </div>

                {job.results.length > 1 && (
                  <div className="retune-field">
                    <span className="control-label">Apply To</span>
                    <div className="segmented" role="group" aria-label="Reprocess page scope">
                      <button
                        id="retune-scope-current"
                        type="button"
                        className={retuneScope === 'current' ? 'active' : ''}
                        onClick={() => setRetuneScope('current')}
                      >
                        This Page (P{activePage.page})
                      </button>
                      <button
                        id="retune-scope-all"
                        type="button"
                        className={retuneScope === 'all' ? 'active' : ''}
                        onClick={() => setRetuneScope('all')}
                      >
                        All {job.results.length} Pages
                      </button>
                    </div>
                  </div>
                )}
              </div>

              <button
                id="reprocess-job-btn"
                type="button"
                className="btn btn-primary btn-compact"
                disabled={!tuneDirty || reprocessing}
                onClick={() => handleReprocess()}
              >
                {reprocessing
                  ? 'Re-applying…'
                  : job.results.length > 1 && retuneScope === 'current'
                    ? `Re-apply to P${activePage.page}`
                    : 'Re-apply Changes'}
              </button>
            </div>

            <div className="viewer-stage">
              {viewerTab === 'compare' && (
                <CompareSlider
                  originalUrl={activePage.original_url}
                  cleanedUrl={activePage.cleaned_url}
                  maskUrl={activePage.mask_url}
                  pageNumber={activePage.page}
                />
              )}

              {viewerTab === 'regions' && (
                <RegionSelector
                  originalUrl={activePage.original_url}
                  maskUrl={activePage.mask_url}
                  pageNumber={activePage.page}
                  totalPages={job.results.length}
                  imageWidth={activePage.image_width}
                  imageHeight={activePage.image_height}
                  regions={activePage.regions}
                  keepIds={activeKeepSet}
                  dirty={regionsDirty}
                  applying={reprocessing}
                  propagating={propagating}
                  propagateNotice={propagateNotice}
                  onToggleRegion={toggleRegion}
                  onEraseAll={() => setAllPageRegions('erase')}
                  onKeepAll={() => setAllPageRegions('keep')}
                  onApply={() => handleReprocess(keepRegionsMap, activePage.page)}
                  onPropagateToAllPages={handlePropagateKeep}
                />
              )}

              <div
                style={{
                  width: '100%',
                  display: viewerTab === 'touchup' ? 'flex' : 'none',
                  justifyContent: 'center',
                }}
              >
                <TouchupCanvas
                  ref={touchupRef}
                  cleanedUrl={activePage.cleaned_url}
                  originalUrl={activePage.original_url}
                  pageNumber={activePage.page}
                  onModifiedChange={setTouchupStrokes}
                />
              </div>
            </div>

            <div className="export-bar">
              <div className="export-left">
                <div className="export-meta">
                  Auto-Oriented A4 · Native Resolution ({activePage.image_width}×
                  {activePage.image_height} px) ·{' '}
                  {exportMarginMm === 0
                    ? 'Full A4 (0mm extra border)'
                    : `${exportMarginMm}mm print margins`}
                  {touchupStrokes > 0 ? ` · ${touchupStrokes} manual canvas edits included` : ''}
                </div>
                <div className="export-margin-row">
                  <span className="export-margin-label">Extra Border</span>
                  <div
                    className="segmented segmented-xs"
                    role="group"
                    aria-label="A4 export extra border margin"
                  >
                    {MARGIN_OPTIONS.map((mm) => (
                      <button
                        key={mm}
                        id={`export-margin-${mm}`}
                        type="button"
                        className={exportMarginMm === mm ? 'active' : ''}
                        onClick={() => setExportMarginMm(mm)}
                      >
                        {mm === 0 ? '0mm (Full A4)' : `${mm}mm`}
                      </button>
                    ))}
                  </div>

                  <span className="export-margin-label" style={{ marginLeft: '0.75rem' }}>
                    PDF Size
                  </span>
                  <div
                    className="segmented segmented-xs"
                    role="group"
                    aria-label="PDF compression quality"
                  >
                    <button
                      id="export-pdf-lossless"
                      type="button"
                      className={pdfQuality === 'lossless' ? 'active' : ''}
                      onClick={() => setPdfQuality('lossless')}
                      title="Lossless PNG pages inside PDF (maximum fidelity)"
                    >
                      Lossless
                    </button>
                    <button
                      id="export-pdf-compact"
                      type="button"
                      className={pdfQuality === 'compact' ? 'active' : ''}
                      onClick={() => setPdfQuality('compact')}
                      title="High-quality print PDF (~10x smaller for multi-page color workbooks)"
                    >
                      Compact Print
                    </button>
                  </div>
                </div>
              </div>

              <div className="export-actions">
                <a
                  id="download-raw-png-link"
                  className="btn btn-secondary"
                  href={activePage.cleaned_url}
                  download={`worksheet_page_${activePage.page}_clean.png`}
                >
                  Raw Cleaned PNG
                </a>
                <button
                  id="download-a4-png-btn"
                  type="button"
                  className="btn btn-ink"
                  disabled={exporting}
                  onClick={() => handleExportA4('png')}
                >
                  {exporting ? 'Packing A4…' : 'Download A4 PNG'}
                </button>
                <button
                  id="download-a4-pdf-btn"
                  type="button"
                  className="btn btn-primary"
                  disabled={exporting}
                  onClick={() => handleExportA4('pdf')}
                >
                  {exporting
                    ? 'Packing PDF…'
                    : job.results.length > 1
                      ? `Download All ${job.results.length} Pages (A4 PDF)`
                      : 'Download A4 PDF'}
                </button>
              </div>
            </div>
          </section>
        )}

        {error && (
          <div className="error-banner" id="error-banner" role="alert">
            {error}
          </div>
        )}
      </main>
    </>
  );
}

export default App;
