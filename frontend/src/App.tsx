import { useEffect, useRef, useState } from 'react';
import {
  createClearingJob,
  exportCanvasToA4,
  fetchHealth,
  fetchJobStatus,
  type HealthResponse,
  type JobStatusResponse,
  type OutputFormat,
  type OutputMode,
} from './api/client';
import { CompareSlider } from './components/CompareSlider';
import { PipelineProgress } from './components/PipelineProgress';
import { TouchupCanvas, type TouchupCanvasHandle } from './components/TouchupCanvas';
import { UploadDropzone } from './components/UploadDropzone';

type ViewerTab = 'compare' | 'touchup';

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

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [mode, setMode] = useState<OutputMode>('color_clean');
  const [sensitivity, setSensitivity] = useState<number>(0.45);
  const [autoDewarp, setAutoDewarp] = useState<boolean>(true);
  const [outputFormat, setOutputFormat] = useState<OutputFormat>('png');

  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [exporting, setExporting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [activePageIndex, setActivePageIndex] = useState<number>(0);
  const [viewerTab, setViewerTab] = useState<ViewerTab>('compare');
  const [touchupStrokes, setTouchupStrokes] = useState<number>(0);
  const touchupRef = useRef<TouchupCanvasHandle | null>(null);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  useEffect(() => {
    if (!job || job.status === 'completed' || job.status === 'failed') {
      return;
    }

    const timer = window.setInterval(async () => {
      try {
        const updated = await fetchJobStatus(job.job_id);
        setJob(updated);
        if (updated.status === 'failed') {
          setError(updated.error || 'Processing failed.');
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Lost connection while polling job.');
      }
    }, 350);

    return () => window.clearInterval(timer);
  }, [job]);

  const handleSubmit = async () => {
    if (files.length === 0) return;
    setError(null);
    setSubmitting(true);
    setActivePageIndex(0);
    setViewerTab('compare');
    setTouchupStrokes(0);

    try {
      const created = await createClearingJob({
        files,
        mode,
        sensitivity,
        autoDewarp,
        outputFormat,
      });
      setJob({
        job_id: created.job_id,
        status: created.status,
        progress: 2,
        stage: 'queued',
        mode,
        sensitivity,
        auto_dewarp: autoDewarp,
        output_format: outputFormat,
        fit_a4: false,
        page_count: created.page_count,
        results: [],
        pdf_url: null,
        error: null,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to upload worksheet.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleReset = () => {
    setJob(null);
    setFiles([]);
    setError(null);
    setActivePageIndex(0);
    setViewerTab('compare');
    setTouchupStrokes(0);
  };

  const activePage = job?.results[activePageIndex] ?? null;

  const handleExportA4 = async (format: OutputFormat) => {
    if (!job || !activePage) return;
    setExporting(true);
    setError(null);

    try {
      // If user applied manual brush touch-ups on HTML5 Canvas, export directly from the canvas
      if (viewerTab === 'touchup' && touchupRef.current && touchupStrokes > 0) {
        const canvasBlob = await touchupRef.current.exportBlob();
        if (canvasBlob) {
          const a4Blob = await exportCanvasToA4(canvasBlob, format, 15);
          triggerDownload(
            a4Blob,
            `worksheet_p${activePage.page}_a4.${format}`,
          );
          return;
        }
      }

      const url =
        format === 'pdf'
          ? `/api/v1/jobs/${job.job_id}/result?format=pdf&fit_a4=true`
          : `/api/v1/jobs/${job.job_id}/result?format=png&page=${activePage.page}&fit_a4=true`;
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
            <div className="engine-status" id="engine-status-pill">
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
                New Upload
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
                Automatically flattens camera tilt, removes shadows, erases pencil, pen, and red
                grading marks via tiled inference, and reconstructs broken answer underlines.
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
                    <span className="control-label">Perspective</span>
                    <label className="checkbox-pill" htmlFor="auto-dewarp-checkbox">
                      <input
                        id="auto-dewarp-checkbox"
                        type="checkbox"
                        checked={autoDewarp}
                        onChange={(e) => setAutoDewarp(e.target.checked)}
                      />
                      Auto-dewarp page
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
          </>
        )}

        {job && (job.status === 'queued' || job.status === 'processing') && (
          <section className="paper-sheet" aria-live="polite">
            <PipelineProgress
              stage={job.stage}
              progress={job.progress}
              pageCount={job.page_count}
            />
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
                    id="tab-touchup"
                    type="button"
                    role="tab"
                    aria-selected={viewerTab === 'touchup'}
                    className={viewerTab === 'touchup' ? 'active' : ''}
                    onClick={() => setViewerTab('touchup')}
                  >
                    Manual Brush Touch-Up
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
                        onClick={() => {
                          setActivePageIndex(idx);
                          setTouchupStrokes(0);
                        }}
                      >
                        P{res.page}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <div className="viewer-toolbar-right">
                <span className="export-meta">
                  Mode: {job.mode} · Sensitivity: {job.sensitivity.toFixed(2)}
                </span>
              </div>
            </div>

            <div className="viewer-stage">
              {viewerTab === 'compare' ? (
                <CompareSlider
                  originalUrl={activePage.original_url}
                  cleanedUrl={activePage.cleaned_url}
                  maskUrl={activePage.mask_url}
                  pageNumber={activePage.page}
                />
              ) : (
                <TouchupCanvas
                  ref={touchupRef}
                  cleanedUrl={activePage.cleaned_url}
                  pageNumber={activePage.page}
                  onModifiedChange={setTouchupStrokes}
                />
              )}
            </div>

            <div className="export-bar">
              <div className="export-meta">
                A4 Print Layout · 2480×3508 px (300 DPI) · 15mm margins
                {touchupStrokes > 0 ? ` · ${touchupStrokes} manual brush edits included` : ''}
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
                  {exporting ? 'Packing PDF…' : 'Download A4 PDF'}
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
