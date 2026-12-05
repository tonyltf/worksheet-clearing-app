import React, { useRef, useState } from 'react';

interface CompareSliderProps {
  originalUrl: string;
  cleanedUrl: string;
  maskUrl: string;
  pageNumber: number;
}

export const CompareSlider: React.FC<CompareSliderProps> = ({
  originalUrl,
  cleanedUrl,
  maskUrl,
  pageNumber,
}) => {
  const [position, setPosition] = useState<number>(50);
  const [showMask, setShowMask] = useState<boolean>(false);
  const frameRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef<boolean>(false);

  const updateFromClientX = (clientX: number) => {
    const el = frameRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / Math.max(1, rect.width)) * 100;
    setPosition(Math.min(100, Math.max(0, Math.round(pct))));
  };

  return (
    <div className="compare-shell" id="compare-slider-container">
      <div
        ref={frameRef}
        id="compare-split-frame"
        className="compare-frame"
        onPointerDown={(e) => {
          draggingRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          updateFromClientX(e.clientX);
        }}
        onPointerMove={(e) => {
          if (draggingRef.current) {
            updateFromClientX(e.clientX);
          }
        }}
        onPointerUp={() => {
          draggingRef.current = false;
        }}
      >
        <img
          id="compare-original-img"
          className="compare-img"
          src={originalUrl}
          alt={`Original worksheet page ${pageNumber}`}
        />

        {showMask && (
          <img
            id="compare-mask-img"
            className="compare-img compare-mask-overlay"
            src={maskUrl}
            alt={`Detected handwriting mask for page ${pageNumber}`}
          />
        )}

        <div
          className="compare-after-layer"
          style={{ clipPath: `inset(0 0 0 ${position}%)` }}
        >
          <img
            id="compare-cleaned-img"
            className="compare-img"
            src={cleanedUrl}
            alt={`Cleaned worksheet page ${pageNumber}`}
          />
        </div>

        <span className="compare-tag left">ORIGINAL</span>
        <span className="compare-tag right">CLEANED</span>

        <div className="compare-divider" style={{ left: `${position}%` }}>
          <div className="compare-handle" aria-hidden="true">
            ↔
          </div>
        </div>
      </div>

      <div className="compare-controls-row">
        <div className="compare-slider-bar">
          <label htmlFor="compare-slider-range" className="control-label" style={{ margin: 0 }}>
            Split
          </label>
          <input
            id="compare-slider-range"
            type="range"
            min={0}
            max={100}
            value={position}
            aria-label="Before and after split slider"
            onChange={(e) => setPosition(Number(e.target.value))}
          />
          <span className="mono-value" id="compare-slider-value">
            {position}%
          </span>
        </div>

        <label className="checkbox-pill" htmlFor="toggle-mask-overlay">
          <input
            id="toggle-mask-overlay"
            type="checkbox"
            checked={showMask}
            onChange={(e) => setShowMask(e.target.checked)}
          />
          Overlay detected mask
        </label>
      </div>
    </div>
  );
};
