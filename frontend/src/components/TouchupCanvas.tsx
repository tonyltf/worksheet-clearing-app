import React, { useEffect, useImperativeHandle, useRef, useState } from 'react';

export interface TouchupCanvasHandle {
  exportBlob: () => Promise<Blob | null>;
}

interface TouchupCanvasProps {
  cleanedUrl: string;
  pageNumber: number;
  onModifiedChange?: (strokeCount: number) => void;
}

export const TouchupCanvas = React.forwardRef<TouchupCanvasHandle, TouchupCanvasProps>(
  ({ cleanedUrl, pageNumber, onModifiedChange }, ref) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const historyRef = useRef<ImageData[]>([]);
    const isDrawingRef = useRef<boolean>(false);
    const lastPtRef = useRef<{ x: number; y: number } | null>(null);

    const [brushSize, setBrushSize] = useState<number>(24);
    const [strokeCount, setStrokeCount] = useState<number>(0);
    const [dimensions, setDimensions] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
    const [loaded, setLoaded] = useState<boolean>(false);

    useImperativeHandle(ref, () => ({
      exportBlob: () =>
        new Promise((resolve) => {
          const canvas = canvasRef.current;
          if (!canvas) {
            resolve(null);
            return;
          }
          canvas.toBlob((blob) => resolve(blob), 'image/png');
        }),
    }));

    const loadBaseImage = () => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0);
        historyRef.current = [ctx.getImageData(0, 0, canvas.width, canvas.height)];
        setDimensions({ w: img.naturalWidth, h: img.naturalHeight });
        setStrokeCount(0);
        setLoaded(true);
        onModifiedChange?.(0);
      };
      img.src = cleanedUrl;
    };

    useEffect(() => {
      setLoaded(false);
      loadBaseImage();
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [cleanedUrl]);

    const getCanvasPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
      const canvas = canvasRef.current!;
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / Math.max(1, rect.width);
      const scaleY = canvas.height / Math.max(1, rect.height);
      return {
        x: (e.clientX - rect.left) * scaleX,
        y: (e.clientY - rect.top) * scaleY,
      };
    };

    const paintDotOrSegment = (
      from: { x: number; y: number },
      to: { x: number; y: number },
    ) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.strokeStyle = '#FFFFFF';
      ctx.fillStyle = '#FFFFFF';
      ctx.lineWidth = brushSize;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.stroke();
      ctx.restore();
    };

    const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!loaded) return;
      const canvas = canvasRef.current;
      if (!canvas) return;
      canvas.setPointerCapture(e.pointerId);
      isDrawingRef.current = true;
      const pt = getCanvasPoint(e);
      lastPtRef.current = pt;
      paintDotOrSegment(pt, { x: pt.x + 0.1, y: pt.y + 0.1 });
    };

    const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!isDrawingRef.current || !lastPtRef.current) return;
      const pt = getCanvasPoint(e);
      paintDotOrSegment(lastPtRef.current, pt);
      lastPtRef.current = pt;
    };

    const finishStroke = () => {
      if (!isDrawingRef.current) return;
      isDrawingRef.current = false;
      lastPtRef.current = null;
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (canvas && ctx) {
        historyRef.current.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
        if (historyRef.current.length > 25) {
          historyRef.current.shift();
        }
        const nextCount = strokeCount + 1;
        setStrokeCount(nextCount);
        onModifiedChange?.(nextCount);
      }
    };

    const handleUndo = () => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (!canvas || !ctx || historyRef.current.length <= 1) return;
      historyRef.current.pop();
      const prev = historyRef.current[historyRef.current.length - 1];
      ctx.putImageData(prev, 0, 0);
      const nextCount = Math.max(0, strokeCount - 1);
      setStrokeCount(nextCount);
      onModifiedChange?.(nextCount);
    };

    const handleReset = () => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (!canvas || !ctx || historyRef.current.length === 0) return;
      const base = historyRef.current[0];
      historyRef.current = [base];
      ctx.putImageData(base, 0, 0);
      setStrokeCount(0);
      onModifiedChange?.(0);
    };

    return (
      <div className="touchup-shell" id="touchup-canvas-container">
        <div className="touchup-controls">
          <div className="touchup-brush-group">
            <label htmlFor="brush-size-slider">White Eraser Brush</label>
            <input
              id="brush-size-slider"
              className="range-input"
              type="range"
              min={6}
              max={64}
              value={brushSize}
              onChange={(e) => setBrushSize(Number(e.target.value))}
            />
            <span className="mono-value" id="brush-size-value">
              {brushSize}px
            </span>
          </div>

          <div className="viewer-toolbar-right">
            <span className="stroke-counter" id="touchup-stroke-count">
              {strokeCount} {strokeCount === 1 ? 'touch-up' : 'touch-ups'}
              {dimensions.w > 0 ? ` · ${dimensions.w}×${dimensions.h}px` : ''}
            </span>
            <button
              id="touchup-undo-btn"
              type="button"
              className="btn btn-secondary"
              disabled={strokeCount === 0}
              onClick={handleUndo}
            >
              Undo
            </button>
            <button
              id="touchup-reset-btn"
              type="button"
              className="btn btn-secondary"
              disabled={strokeCount === 0}
              onClick={handleReset}
            >
              Reset
            </button>
          </div>
        </div>

        <div className="canvas-frame">
          <canvas
            id="touchup-canvas"
            ref={canvasRef}
            className="touchup-canvas"
            aria-label={`Manual white eraser canvas for page ${pageNumber}`}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={finishStroke}
            onPointerCancel={finishStroke}
          />
        </div>
      </div>
    );
  },
);

TouchupCanvas.displayName = 'TouchupCanvas';
