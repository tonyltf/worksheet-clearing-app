import React from 'react';
import type { DetectedRegion } from '../api/client';

interface RegionSelectorProps {
  originalUrl: string;
  pageNumber: number;
  imageWidth: number;
  imageHeight: number;
  regions: DetectedRegion[];
  keepIds: Set<number>;
  dirty: boolean;
  applying: boolean;
  onToggleRegion: (regionId: number) => void;
  onEraseAll: () => void;
  onKeepAll: () => void;
  onApply: () => void;
}

export const RegionSelector: React.FC<RegionSelectorProps> = ({
  originalUrl,
  pageNumber,
  imageWidth,
  imageHeight,
  regions,
  keepIds,
  dirty,
  applying,
  onToggleRegion,
  onEraseAll,
  onKeepAll,
  onApply,
}) => {
  const totalCount = regions.length;
  const keepCount = regions.filter((r) => keepIds.has(r.id)).length;
  const eraseCount = totalCount - keepCount;

  return (
    <div className="region-selector-shell" id="region-selector-container">
      <div className="region-controls">
        <div className="region-summary">
          <span className="legend-chip erase">
            <span className="legend-dot erase" />
            Erase: {eraseCount}
          </span>
          <span className="legend-chip keep">
            <span className="legend-dot keep" />
            Keep: {keepCount}
          </span>
          <span className="tool-hint">
            Click any highlighted section to toggle between Erase and Keep
          </span>
        </div>

        <div className="viewer-toolbar-right">
          <button
            id="regions-erase-all-btn"
            type="button"
            className="btn btn-secondary btn-compact"
            disabled={keepCount === 0 || applying}
            onClick={onEraseAll}
          >
            Erase All
          </button>
          <button
            id="regions-keep-all-btn"
            type="button"
            className="btn btn-secondary btn-compact"
            disabled={eraseCount === 0 || applying}
            onClick={onKeepAll}
          >
            Keep All
          </button>
          <button
            id="regions-apply-btn"
            type="button"
            className="btn btn-primary btn-compact"
            disabled={!dirty || applying}
            onClick={onApply}
          >
            {applying ? 'Applying…' : 'Apply Selection'}
          </button>
        </div>
      </div>

      {totalCount === 0 ? (
        <div className="region-empty-state">
          No handwritten sections were detected at the current sensitivity. Try lowering Sensitivity
          above and clicking Re-apply Changes.
        </div>
      ) : (
        <div className="region-stage-frame" id="region-overlay-frame">
          <img
            className="compare-img"
            src={originalUrl}
            alt={`Detected sections on worksheet page ${pageNumber}`}
          />

          {imageWidth > 0 && imageHeight > 0 && (
            <div className="region-overlay-layer" aria-label="Detected handwriting sections">
              {regions.map((region) => {
                const isKeep = keepIds.has(region.id);
                const leftPct = (region.x / imageWidth) * 100;
                const topPct = (region.y / imageHeight) * 100;
                const widthPct = Math.max(1.2, (region.width / imageWidth) * 100);
                const heightPct = Math.max(1.2, (region.height / imageHeight) * 100);

                return (
                  <button
                    key={region.id}
                    id={`region-box-${region.id}`}
                    type="button"
                    className={`region-box ${isKeep ? 'keep' : 'erase'}`}
                    style={{
                      left: `${leftPct}%`,
                      top: `${topPct}%`,
                      width: `${widthPct}%`,
                      height: `${heightPct}%`,
                    }}
                    title={`Section #${region.id}: ${isKeep ? 'KEEP (click to erase)' : 'ERASE (click to keep)'}`}
                    aria-pressed={isKeep}
                    onClick={() => onToggleRegion(region.id)}
                  >
                    <span className="region-badge">
                      #{region.id} {isKeep ? 'KEEP' : 'ERASE'}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
