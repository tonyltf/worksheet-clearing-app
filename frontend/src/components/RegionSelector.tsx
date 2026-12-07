import React, { useMemo, useState } from 'react';
import type { DetectedRegion } from '../api/client';

type RegionFilter = 'all' | 'erase' | 'keep';

interface RegionSelectorProps {
  originalUrl: string;
  maskUrl: string;
  pageNumber: number;
  totalPages: number;
  imageWidth: number;
  imageHeight: number;
  regions: DetectedRegion[];
  keepIds: Set<number>;
  dirty: boolean;
  applying: boolean;
  propagating?: boolean;
  propagateNotice?: string | null;
  onToggleRegion: (regionId: number) => void;
  onEraseAll: () => void;
  onKeepAll: () => void;
  onApply: () => void;
  onPropagateToAllPages?: () => void;
}

export const RegionSelector: React.FC<RegionSelectorProps> = ({
  originalUrl,
  maskUrl,
  pageNumber,
  totalPages,
  imageWidth,
  imageHeight,
  regions,
  keepIds,
  dirty,
  applying,
  propagating = false,
  propagateNotice = null,
  onToggleRegion,
  onEraseAll,
  onKeepAll,
  onApply,
  onPropagateToAllPages,
}) => {
  const [hoveredId, setHoveredId] = useState<number | null>(null);
  const [filter, setFilter] = useState<RegionFilter>('all');
  const [showExactMask, setShowExactMask] = useState<boolean>(false);

  const totalCount = regions.length;
  const keepCount = regions.filter((r) => keepIds.has(r.id)).length;
  const eraseCount = totalCount - keepCount;

  // Render largest bounding boxes first (lowest z-index) so smaller overlapping regions sit on top
  const overlayRegions = useMemo(
    () =>
      [...regions].sort((a, b) => {
        const areaA = a.width * a.height;
        const areaB = b.width * b.height;
        return areaB - areaA || a.id - b.id;
      }),
    [regions],
  );

  const filteredListRegions = useMemo(
    () =>
      regions.filter((r) => {
        const isKeep = keepIds.has(r.id);
        if (filter === 'keep') return isKeep;
        if (filter === 'erase') return !isKeep;
        return true;
      }),
    [regions, keepIds, filter],
  );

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
          <label className="checkbox-pill checkbox-pill-compact" htmlFor="region-mask-toggle">
            <input
              id="region-mask-toggle"
              type="checkbox"
              checked={showExactMask}
              onChange={(e) => setShowExactMask(e.target.checked)}
            />
            Show exact mask
          </label>
          <span className="tool-hint">
            Keep/Erase clicks are learned automatically to protect similar printed elements on future
            pages.
          </span>
        </div>

        <div className="viewer-toolbar-right">
          <button
            id="regions-erase-all-btn"
            type="button"
            className="btn btn-secondary btn-compact"
            disabled={keepCount === 0 || applying || propagating}
            onClick={onEraseAll}
          >
            Erase All
          </button>
          <button
            id="regions-keep-all-btn"
            type="button"
            className="btn btn-secondary btn-compact"
            disabled={eraseCount === 0 || applying || propagating}
            onClick={onKeepAll}
          >
            Keep All
          </button>
          {totalPages > 1 && onPropagateToAllPages && (
            <button
              id="regions-propagate-all-btn"
              type="button"
              className="btn btn-ink btn-compact"
              disabled={keepCount === 0 || applying || propagating}
              title="Learn from your KEEP vs. ERASE selections on this page and auto-keep matching printed elements across all remaining pages"
              onClick={onPropagateToAllPages}
            >
              {propagating ? 'Matching Pages…' : 'Apply Pattern to All Pages'}
            </button>
          )}
          <button
            id="regions-apply-btn"
            type="button"
            className="btn btn-primary btn-compact"
            disabled={!dirty || applying || propagating}
            onClick={onApply}
          >
            {applying
              ? 'Applying…'
              : totalPages > 1
                ? `Apply to P${pageNumber}`
                : 'Apply Selection'}
          </button>
        </div>
      </div>

      {propagateNotice && (
        <div className="propagate-notice-banner" id="propagate-notice-banner" role="status">
          {propagateNotice}
        </div>
      )}

      {totalCount === 0 ? (
        <div className="region-empty-state">
          No handwritten sections were detected at the current sensitivity. Try lowering Sensitivity
          above and clicking Re-apply Changes.
        </div>
      ) : (
        <div className="region-workspace-grid">
          <div className="region-stage-frame" id="region-overlay-frame">
            <img
              className="compare-img"
              src={originalUrl}
              alt={`Detected sections on worksheet page ${pageNumber}`}
            />
            {showExactMask && (
              <img
                className="compare-img region-exact-mask"
                src={maskUrl}
                alt=""
                aria-hidden="true"
              />
            )}

            {imageWidth > 0 && imageHeight > 0 && (
              <div className="region-overlay-layer" aria-label="Detected handwriting sections">
                {overlayRegions.map((region, orderIdx) => {
                  const isKeep = keepIds.has(region.id);
                  const isAutoKept = isKeep && Boolean(region.auto_kept);
                  const isHovered = hoveredId === region.id;
                  const leftPct = (region.x / imageWidth) * 100;
                  const topPct = (region.y / imageHeight) * 100;
                  const widthPct = Math.max(1.2, (region.width / imageWidth) * 100);
                  const heightPct = Math.max(1.2, (region.height / imageHeight) * 100);

                  return (
                    <div
                      key={region.id}
                      id={`region-box-${region.id}`}
                      role="button"
                      tabIndex={0}
                      className={`region-box ${isKeep ? 'keep' : 'erase'} ${isHovered ? 'highlighted' : ''}`}
                      style={{
                        left: `${leftPct}%`,
                        top: `${topPct}%`,
                        width: `${widthPct}%`,
                        height: `${heightPct}%`,
                        zIndex: isHovered ? 200 : orderIdx + 2,
                      }}
                      title={
                        isAutoKept
                          ? `Section #${region.id}: AUTO-KEPT by learned profile (click to erase)`
                          : `Section #${region.id}: ${isKeep ? 'KEEP (click to erase)' : 'ERASE (click to keep)'}`
                      }
                      aria-pressed={isKeep}
                      onMouseEnter={() => setHoveredId(region.id)}
                      onMouseLeave={() => setHoveredId((prev) => (prev === region.id ? null : prev))}
                      onClick={(e) => {
                        e.stopPropagation();
                        onToggleRegion(region.id);
                      }}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          onToggleRegion(region.id);
                        }
                      }}
                    >
                      <button
                        type="button"
                        id={`region-badge-${region.id}`}
                        className="region-badge"
                        onClick={(e) => {
                          e.stopPropagation();
                          onToggleRegion(region.id);
                        }}
                      >
                        #{region.id} {isKeep ? 'KEEP' : 'ERASE'}
                        {isAutoKept && <span className="auto-kept-tag">AUTO</span>}
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <aside className="region-sidebar" id="region-sidebar-list" aria-label="Detected sections list">
            <div className="region-sidebar-header">
              <span className="region-sidebar-title">Sections ({totalCount})</span>
              <div className="segmented segmented-xs" role="group" aria-label="Filter sections">
                <button
                  id="region-filter-all"
                  type="button"
                  className={filter === 'all' ? 'active' : ''}
                  onClick={() => setFilter('all')}
                >
                  All
                </button>
                <button
                  id="region-filter-erase"
                  type="button"
                  className={filter === 'erase' ? 'active' : ''}
                  onClick={() => setFilter('erase')}
                >
                  Erase
                </button>
                <button
                  id="region-filter-keep"
                  type="button"
                  className={filter === 'keep' ? 'active' : ''}
                  onClick={() => setFilter('keep')}
                >
                  Keep
                </button>
              </div>
            </div>

            <div className="region-list-scroll">
              {filteredListRegions.length === 0 ? (
                <div className="region-list-empty">No sections match this filter.</div>
              ) : (
                filteredListRegions.map((region) => {
                  const isKeep = keepIds.has(region.id);
                  const isAutoKept = isKeep && Boolean(region.auto_kept);
                  const isHovered = hoveredId === region.id;
                  return (
                    <button
                      key={region.id}
                      id={`region-list-item-${region.id}`}
                      type="button"
                      className={`region-list-item ${isKeep ? 'keep' : 'erase'} ${isHovered ? 'highlighted' : ''}`}
                      title={
                        isAutoKept
                          ? 'Auto-kept by learned Keep/Erase profile — click to erase'
                          : undefined
                      }
                      onMouseEnter={() => setHoveredId(region.id)}
                      onMouseLeave={() => setHoveredId((prev) => (prev === region.id ? null : prev))}
                      onFocus={() => setHoveredId(region.id)}
                      onBlur={() => setHoveredId((prev) => (prev === region.id ? null : prev))}
                      onClick={() => onToggleRegion(region.id)}
                    >
                      <span className="region-list-left">
                        <span className="region-list-id">#{region.id}</span>
                        <span className="region-list-dims">
                          {region.width}×{region.height}px
                        </span>
                      </span>
                      <span className="region-pill-group">
                        {isAutoKept && <span className="auto-kept-tag auto-kept-tag-list">AUTO</span>}
                        <span className={`region-status-pill ${isKeep ? 'keep' : 'erase'}`}>
                          {isKeep ? 'KEEP' : 'ERASE'}
                        </span>
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </aside>
        </div>
      )}
    </div>
  );
};
