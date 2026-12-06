import React, { useEffect, useMemo, useRef, useState } from 'react';

interface UploadDropzoneProps {
  files: File[];
  onFilesChange: (files: File[]) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function isPdfFile(file: File): boolean {
  return file.type === 'application/pdf' || /\.pdf$/i.test(file.name);
}

export const UploadDropzone: React.FC<UploadDropzoneProps> = ({ files, onFilesChange }) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const previews = useMemo(
    () =>
      files.map((file) => ({
        file,
        isPdf: isPdfFile(file),
        url: isPdfFile(file) ? null : URL.createObjectURL(file),
      })),
    [files],
  );

  useEffect(() => {
    return () => {
      previews.forEach((p) => {
        if (p.url) URL.revokeObjectURL(p.url);
      });
    };
  }, [previews]);

  const appendFiles = (incoming: FileList | null) => {
    if (!incoming || incoming.length === 0) return;
    const valid = Array.from(incoming).filter(
      (f) =>
        f.type.startsWith('image/') ||
        isPdfFile(f) ||
        /\.(heic|heif|jpg|jpeg|png|webp|pdf)$/i.test(f.name),
    );
    if (valid.length > 0) {
      onFilesChange([...files, ...valid]);
    }
  };

  const removeAt = (index: number) => {
    onFilesChange(files.filter((_, i) => i !== index));
  };

  return (
    <div className="dropzone-wrap">
      <div
        id="upload-dropzone"
        className={`dropzone ${dragging ? 'dragging' : ''}`}
        role="button"
        tabIndex={0}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          appendFiles(e.dataTransfer.files);
        }}
      >
        <div className="dropzone-icon" aria-hidden="true">
          <svg
            width="22"
            height="22"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
          >
            <path d="M12 16V4m0 0-4 4m4-4 4 4" strokeLinecap="round" strokeLinejoin="round" />
            <path
              d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </div>
        <p className="dropzone-title">
          Drop worksheet photos, scans, or multi-page PDFs here, or click to browse
        </p>
        <p className="dropzone-sub">
          Supports multi-page PDFs (up to 30 pages / 50 MB) and JPG, PNG, WebP, HEIC images
        </p>
        <input
          id="file-upload-input"
          ref={inputRef}
          className="visually-hidden"
          type="file"
          multiple
          accept="application/pdf,.pdf,image/jpeg,image/png,image/webp,image/heic,image/heif,.heic,.heif"
          onChange={(e) => {
            appendFiles(e.target.files);
            e.target.value = '';
          }}
        />
      </div>

      {previews.length > 0 && (
        <div className="queued-files" id="queued-files-list">
          {previews.map((item, idx) => (
            <div className="queued-file-item" key={`${item.file.name}-${idx}`}>
              <div className="queued-file-meta">
                {item.isPdf || !item.url ? (
                  <div className="queued-pdf-badge" aria-hidden="true">
                    PDF
                  </div>
                ) : (
                  <img className="queued-thumb" src={item.url} alt={`File ${idx + 1}`} />
                )}
                <div style={{ minWidth: 0 }}>
                  <div className="queued-name">{item.file.name}</div>
                  <div className="queued-size">
                    {item.isPdf ? 'Multi-page PDF' : `Image ${idx + 1}`} ·{' '}
                    {formatBytes(item.file.size)}
                  </div>
                </div>
              </div>
              <button
                type="button"
                className="icon-remove-btn"
                aria-label={`Remove ${item.file.name}`}
                onClick={() => removeAt(idx)}
              >
                ×
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
