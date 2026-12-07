import React from 'react';

interface PipelineProgressProps {
  stage: string;
  progress: number;
  pageCount: number;
  cancelling?: boolean;
  onCancel?: () => void;
}

const STAGES = [
  { key: 'dewarping', label: 'Dewarp', num: '01' },
  { key: 'illumination', label: 'Shadow Norm', num: '02' },
  { key: 'segmentation', label: 'Tile Segment', num: '03' },
  { key: 'inpainting', label: 'LaMa Inpaint', num: '04' },
  { key: 'postprocessing', label: 'Post-Process', num: '05' },
];

export const PipelineProgress: React.FC<PipelineProgressProps> = ({
  stage,
  progress,
  pageCount,
  cancelling = false,
  onCancel,
}) => {
  const activeIndex = STAGES.findIndex((s) => s.key === stage);
  const completedAll = stage === 'completed' || stage === 'exporting_pdf';

  return (
    <div className="progress-panel" id="pipeline-progress-panel">
      <div className="progress-header">
        <h2 className="progress-title">
          Cleaning {pageCount} {pageCount === 1 ? 'worksheet page' : 'worksheet pages'}…
        </h2>
        <div className="progress-header-actions">
          <span className="progress-pct" id="progress-percentage">
            {progress}%
          </span>
          {onCancel && (
            <button
              id="cancel-job-btn"
              type="button"
              className="btn btn-secondary btn-compact"
              disabled={cancelling}
              onClick={onCancel}
            >
              {cancelling ? 'Cancelling…' : 'Cancel'}
            </button>
          )}
        </div>
      </div>
      <div className="progress-track">
        <div className="progress-fill" style={{ width: `${Math.max(4, progress)}%` }} />
      </div>
      <div className="stage-steps">
        {STAGES.map((step, idx) => {
          const isDone = completedAll || (activeIndex > -1 && idx < activeIndex);
          const isActive = !completedAll && idx === activeIndex;
          return (
            <div
              key={step.key}
              className={`stage-step ${isDone ? 'done' : isActive ? 'active' : ''}`}
            >
              <span className="stage-num">STAGE {step.num}</span>
              {step.label}
            </div>
          );
        })}
      </div>
    </div>
  );
};
