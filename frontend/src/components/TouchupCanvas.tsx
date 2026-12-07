import React, { useEffect, useImperativeHandle, useRef, useState } from 'react';

export type TouchupTool = 'eraser' | 'restore' | 'pen' | 'text';

export interface TouchupCanvasHandle {
  exportBlob: () => Promise<Blob | null>;
}

interface TouchupCanvasProps {
  cleanedUrl: string;
  originalUrl: string;
  pageNumber: number;
  onModifiedChange?: (editCount: number) => void;
}

interface HoverCursorState {
  visible: boolean;
  x: number;
  y: number;
  scale: number;
}

const INK_COLORS = [
  { label: 'Black', value: '#111111' },
  { label: 'Dark Gray', value: '#4B5563' },
  { label: 'Blue', value: '#1D4ED8' },
  { label: 'Red', value: '#DC2626' },
];

export const TouchupCanvas = React.forwardRef<TouchupCanvasHandle, TouchupCanvasProps>(
  ({ cleanedUrl, originalUrl, pageNumber, onModifiedChange }, ref) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const origCanvasRef = useRef<HTMLCanvasElement | null>(null);

    const historyRef = useRef<ImageData[]>([]);
    const historyIndexRef = useRef<number>(0);
    const isDrawingRef = useRef<boolean>(false);
    const lastPtRef = useRef<{ x: number; y: number } | null>(null);

    const [tool, setTool] = useState<TouchupTool>('eraser');
    const [brushSize, setBrushSize] = useState<number>(48);
    const [penSize, setPenSize] = useState<number>(6);
    const [fontSize, setFontSize] = useState<number>(42);
    const [inkColor, setInkColor] = useState<string>('#111111');
    const [stampText, setStampText] = useState<string>('');

    const [editCount, setEditCount] = useState<number>(0);
    const [canRedo, setCanRedo] = useState<boolean>(false);
    const [dimensions, setDimensions] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
    const [displayScale, setDisplayScale] = useState<number>(1);
    const [loaded, setLoaded] = useState<boolean>(false);
    const [origLoaded, setOrigLoaded] = useState<boolean>(false);
    const [cursor, setCursor] = useState<HoverCursorState>({
      visible: false,
      x: 0,
      y: 0,
      scale: 1,
    });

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

    const syncHistoryState = () => {
      const edits = historyIndexRef.current;
      setEditCount(edits);
      setCanRedo(historyIndexRef.current < historyRef.current.length - 1);
      onModifiedChange?.(edits);
    };

    const pushHistorySnapshot = () => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (!canvas || !ctx) return;
      // Drop any redo branch ahead of current pointer
      historyRef.current = historyRef.current.slice(0, historyIndexRef.current + 1);
      historyRef.current.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
      if (historyRef.current.length > 30) {
        historyRef.current.shift();
      }
      historyIndexRef.current = historyRef.current.length - 1;
      syncHistoryState();
    };

    const updateDisplayScale = () => {
      const canvas = canvasRef.current;
      if (!canvas || canvas.width <= 0) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 0) {
        setDisplayScale(rect.width / canvas.width);
      }
    };

    useEffect(() => {
      setLoaded(false);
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
        historyIndexRef.current = 0;
        setDimensions({ w: img.naturalWidth, h: img.naturalHeight });
        // Pick a comfortable default brush diameter proportional to scan DPI (~2.5% of page width)
        const smartBrush = Math.max(24, Math.min(96, Math.round(img.naturalWidth * 0.025)));
        setBrushSize(smartBrush);
        setLoaded(true);
        syncHistoryState();
        window.requestAnimationFrame(updateDisplayScale);
      };
      img.src = cleanedUrl;
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [cleanedUrl]);

    useEffect(() => {
      const canvas = canvasRef.current;
      if (!canvas || typeof ResizeObserver === 'undefined') return;
      const observer = new ResizeObserver(updateDisplayScale);
      observer.observe(canvas);
      return () => observer.disconnect();
    }, [loaded]);

    useEffect(() => {
      setOrigLoaded(false);
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        const off = document.createElement('canvas');
        off.width = img.naturalWidth;
        off.height = img.naturalHeight;
        const ctx = off.getContext('2d');
        if (ctx) {
          ctx.drawImage(img, 0, 0);
          origCanvasRef.current = off;
          setOrigLoaded(true);
        }
      };
      img.src = originalUrl;
    }, [originalUrl]);

    // Keyboard shortcuts: [ and ] decrease/increase active brush or pen size while working
    useEffect(() => {
      const onKeyDown = (e: KeyboardEvent) => {
        const tag = (e.target as HTMLElement | null)?.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA') return;
        if (e.key !== '[' && e.key !== ']') return;
        const delta = e.key === ']' ? 1 : -1;
        if (tool === 'pen') {
          setPenSize((prev) => Math.max(2, Math.min(48, prev + delta * 2)));
        } else if (tool === 'text') {
          setFontSize((prev) => Math.max(16, Math.min(140, prev + delta * 4)));
        } else {
          setBrushSize((prev) => Math.max(6, Math.min(220, prev + delta * 8)));
        }
      };
      window.addEventListener('keydown', onKeyDown);
      return () => window.removeEventListener('keydown', onKeyDown);
    }, [tool]);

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

    const updateHoverCursor = (e: React.PointerEvent<HTMLCanvasElement>) => {
      const canvas = canvasRef.current;
      if (!canvas || canvas.width <= 0) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0) return;
      const scale = rect.width / canvas.width;
      setDisplayScale(scale);
      setCursor({
        visible: true,
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
        scale,
      });
    };

    const paintRestoreSegment = (
      from: { x: number; y: number },
      to: { x: number; y: number },
      radius: number,
    ) => {
      const canvas = canvasRef.current;
      const origCanvas = origCanvasRef.current;
      if (!canvas || !origCanvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const dx = to.x - from.x;
      const dy = to.y - from.y;
      const dist = Math.hypot(dx, dy);
      const step = Math.max(1, radius * 0.35);
      const steps = Math.max(1, Math.ceil(dist / step));

      const ratioX = origCanvas.width / canvas.width;
      const ratioY = origCanvas.height / canvas.height;
      const pad = Math.ceil(radius) + 2;

      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const x = from.x + dx * t;
        const y = from.y + dy * t;

        const dstX = Math.max(0, Math.floor(x - pad));
        const dstY = Math.max(0, Math.floor(y - pad));
        const dstX2 = Math.min(canvas.width, Math.ceil(x + pad));
        const dstY2 = Math.min(canvas.height, Math.ceil(y + pad));
        const dstW = dstX2 - dstX;
        const dstH = dstY2 - dstY;
        if (dstW <= 0 || dstH <= 0) continue;

        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.clip();
        ctx.drawImage(
          origCanvas,
          dstX * ratioX,
          dstY * ratioY,
          dstW * ratioX,
          dstH * ratioY,
          dstX,
          dstY,
          dstW,
          dstH,
        );
        ctx.restore();
      }
    };

    const paintStrokeSegment = (
      from: { x: number; y: number },
      to: { x: number; y: number },
    ) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      if (tool === 'restore') {
        paintRestoreSegment(from, to, brushSize / 2);
        return;
      }

      ctx.save();
      ctx.strokeStyle = tool === 'eraser' ? '#FFFFFF' : inkColor;
      ctx.fillStyle = tool === 'eraser' ? '#FFFFFF' : inkColor;
      ctx.lineWidth = tool === 'eraser' ? brushSize : penSize;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.stroke();
      ctx.restore();
    };

    const placeTextStamp = (pt: { x: number; y: number }) => {
      const text = stampText.trim();
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (!text || !canvas || !ctx) return;

      ctx.save();
      ctx.fillStyle = inkColor;
      ctx.font = `500 ${fontSize}px "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", Georgia, sans-serif`;
      ctx.textBaseline = 'middle';
      ctx.fillText(text, pt.x, pt.y);
      ctx.restore();
      pushHistorySnapshot();
    };

    const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!loaded) return;
      const canvas = canvasRef.current;
      if (!canvas) return;

      updateHoverCursor(e);
      const pt = getCanvasPoint(e);
      if (tool === 'text') {
        placeTextStamp(pt);
        return;
      }

      canvas.setPointerCapture(e.pointerId);
      isDrawingRef.current = true;
      lastPtRef.current = pt;
      paintStrokeSegment(pt, { x: pt.x + 0.1, y: pt.y + 0.1 });
    };

    const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
      updateHoverCursor(e);
      if (!isDrawingRef.current || !lastPtRef.current) return;
      const pt = getCanvasPoint(e);
      paintStrokeSegment(lastPtRef.current, pt);
      lastPtRef.current = pt;
    };

    const handlePointerLeave = () => {
      setCursor((prev) => (prev.visible ? { ...prev, visible: false } : prev));
    };

    const finishStroke = () => {
      if (!isDrawingRef.current) return;
      isDrawingRef.current = false;
      lastPtRef.current = null;
      pushHistorySnapshot();
    };

    const handleUndo = () => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (!canvas || !ctx || historyIndexRef.current <= 0) return;
      historyIndexRef.current -= 1;
      ctx.putImageData(historyRef.current[historyIndexRef.current], 0, 0);
      syncHistoryState();
    };

    const handleRedo = () => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (!canvas || !ctx || historyIndexRef.current >= historyRef.current.length - 1) return;
      historyIndexRef.current += 1;
      ctx.putImageData(historyRef.current[historyIndexRef.current], 0, 0);
      syncHistoryState();
    };

    const handleReset = () => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      if (!canvas || !ctx || historyRef.current.length === 0) return;
      const base = historyRef.current[0];
      historyRef.current = [base];
      historyIndexRef.current = 0;
      ctx.putImageData(base, 0, 0);
      syncHistoryState();
    };

    const activeSize = tool === 'pen' ? penSize : tool === 'text' ? fontSize : brushSize;
    const activeScale = cursor.visible ? cursor.scale : displayScale;
    const screenDiameter = Math.max(4, activeSize * activeScale);
    const previewSwatchDiameter = Math.max(4, Math.min(28, screenDiameter));

    return (
      <div className="touchup-shell" id="touchup-canvas-container">
        <div className="touchup-controls">
          <div className="segmented" role="group" aria-label="Manual canvas tools">
            <button
              id="tool-eraser"
              type="button"
              className={tool === 'eraser' ? 'active' : ''}
              onClick={() => setTool('eraser')}
            >
              White Eraser
            </button>
            <button
              id="tool-restore"
              type="button"
              className={tool === 'restore' ? 'active' : ''}
              disabled={!origLoaded}
              title="Paint back original printed graphics or text that were accidentally cleared"
              onClick={() => setTool('restore')}
            >
              Restore Original
            </button>
            <button
              id="tool-pen"
              type="button"
              className={tool === 'pen' ? 'active' : ''}
              onClick={() => setTool('pen')}
            >
              Draw Pen
            </button>
            <button
              id="tool-text"
              type="button"
              className={tool === 'text' ? 'active' : ''}
              onClick={() => setTool('text')}
            >
              Add Text
            </button>
          </div>

          <div className="viewer-toolbar-right">
            <span className="stroke-counter" id="touchup-stroke-count">
              {editCount} {editCount === 1 ? 'touch-up' : 'touch-ups'}
              {dimensions.w > 0 ? ` · ${dimensions.w}×${dimensions.h}px` : ''}
            </span>
            <button
              id="touchup-undo-btn"
              type="button"
              className="btn btn-secondary btn-compact"
              disabled={editCount === 0}
              onClick={handleUndo}
            >
              Undo
            </button>
            <button
              id="touchup-redo-btn"
              type="button"
              className="btn btn-secondary btn-compact"
              disabled={!canRedo}
              onClick={handleRedo}
            >
              Redo
            </button>
            <button
              id="touchup-reset-btn"
              type="button"
              className="btn btn-secondary btn-compact"
              disabled={editCount === 0}
              onClick={handleReset}
            >
              Reset
            </button>
          </div>
        </div>

        <div className="touchup-subcontrols">
          <div className="touchup-brush-group">
            <label htmlFor="brush-size-slider">
              {tool === 'text' ? 'Font Size' : tool === 'pen' ? 'Pen Width' : 'Brush Size'}
            </label>
            <input
              id="brush-size-slider"
              className="range-input"
              type="range"
              min={tool === 'pen' ? 2 : tool === 'text' ? 16 : 6}
              max={tool === 'pen' ? 48 : tool === 'text' ? 140 : 220}
              value={activeSize}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (tool === 'pen') setPenSize(v);
                else if (tool === 'text') setFontSize(v);
                else setBrushSize(v);
              }}
            />
            <span className="mono-value" id="brush-size-value">
              {activeSize}px
            </span>
            {tool !== 'text' && (
              <span
                className="brush-size-preview-box"
                title={`On-screen brush diameter (~${Math.round(screenDiameter)}px). Tip: press [ or ] to resize.`}
              >
                <span
                  className={`brush-size-preview-dot tool-${tool}`}
                  style={{
                    width: `${previewSwatchDiameter}px`,
                    height: `${previewSwatchDiameter}px`,
                    borderColor: tool === 'pen' ? inkColor : undefined,
                    backgroundColor: tool === 'pen' ? inkColor : undefined,
                  }}
                />
              </span>
            )}
          </div>

          {(tool === 'pen' || tool === 'text') && (
            <div className="ink-swatch-group" role="group" aria-label="Ink color">
              <span className="swatch-label">Ink</span>
              {INK_COLORS.map((swatch) => (
                <button
                  key={swatch.value}
                  id={`ink-color-${swatch.label.toLowerCase().replace(/\s+/g, '-')}`}
                  type="button"
                  title={swatch.label}
                  aria-label={`${swatch.label} ink`}
                  className={`ink-swatch ${inkColor === swatch.value ? 'active' : ''}`}
                  style={{ backgroundColor: swatch.value }}
                  onClick={() => setInkColor(swatch.value)}
                />
              ))}
            </div>
          )}

          {tool === 'text' && (
            <div className="text-stamp-input-group">
              <input
                id="text-stamp-input"
                type="text"
                className="text-input"
                placeholder="Type words, then click worksheet to place…"
                value={stampText}
                onChange={(e) => setStampText(e.target.value)}
              />
            </div>
          )}

          {tool !== 'text' && (
            <span className="tool-hint">
              {tool === 'restore'
                ? 'Green ring shows exact restore area · Press [ / ] to resize'
                : 'Ring shows exact brush size · Press [ / ] to resize'}
            </span>
          )}
        </div>

        <div className="canvas-frame">
          <canvas
            id="touchup-canvas"
            ref={canvasRef}
            className={`touchup-canvas ${tool === 'text' ? 'cursor-text' : 'cursor-brush-ring'}`}
            aria-label={`Manual touch-up canvas for page ${pageNumber}`}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerEnter={updateHoverCursor}
            onPointerLeave={handlePointerLeave}
            onPointerUp={finishStroke}
            onPointerCancel={finishStroke}
          />

          {cursor.visible && tool !== 'text' && (
            <div
              id="touchup-brush-cursor"
              className={`brush-cursor-ring tool-${tool}`}
              aria-hidden="true"
              style={{
                left: `${cursor.x}px`,
                top: `${cursor.y}px`,
                width: `${screenDiameter}px`,
                height: `${screenDiameter}px`,
                borderColor: tool === 'pen' ? inkColor : undefined,
              }}
            >
              <span className="brush-cursor-center" />
            </div>
          )}

          {cursor.visible && tool === 'text' && stampText.trim() && (
            <div
              id="touchup-text-cursor"
              className="text-cursor-preview"
              aria-hidden="true"
              style={{
                left: `${cursor.x}px`,
                top: `${cursor.y}px`,
                color: inkColor,
                fontSize: `${Math.max(8, fontSize * activeScale)}px`,
              }}
            >
              {stampText}
            </div>
          )}
        </div>
      </div>
    );
  },
);

TouchupCanvas.displayName = 'TouchupCanvas';
