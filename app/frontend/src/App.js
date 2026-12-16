import React, { useEffect, useRef, useState } from 'react';
import './App.css';
import OceanScene3D from './components/OceanScene3D';
import ImageCompareSlider from './components/ImageCompareSlider';

const API_BASE =
  process.env.REACT_APP_API_URL ||
  (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1'
    ? window.location.port === '3000'
      ? 'http://localhost:8000'
      : ''
    : '');

const PIPELINE_STAGES = [
  {
    id: 'udcp',
    step: 'Stage 01',
    title: 'UDCP Physics Map',
    detail: 'Green-blue dark channel transmission T(x) with guided edge filtering.',
    timingKey: 'udcp_ms',
  },
  {
    id: 'dncnn',
    step: 'Stage 02',
    title: 'Enhanced DnCNN',
    detail: '4-channel [R,G,B,T] backbone with RDB + CBAM attention blocks.',
    timingKey: 'dncnn_ms',
  },
  {
    id: 'sr',
    step: 'Stage 03',
    title: '2× PixelShuffle SR',
    detail: 'Zero-initialized residual sub-pixel upscaling over bilinear skip.',
    timingKey: 'sr_ms',
  },
  {
    id: 'yolo',
    step: 'Stage 04',
    title: 'Adapted YOLOv8n',
    detail: '10-class RUOD marine detector with confidence feedback loop.',
    timingKey: 'yolo_ms',
  },
];

function base64DataUriToBlobUrl(dataUri) {
  if (!dataUri || !dataUri.includes(',')) return null;
  const [header, b64] = dataUri.split(',');
  const mimeMatch = header.match(/data:(.*?);base64/);
  const mime = mimeMatch ? mimeMatch[1] : 'video/mp4';
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return URL.createObjectURL(new Blob([bytes], { type: mime }));
}

function parseOutputResolution(resStr) {
  if (!resStr || !resStr.includes('x')) return null;
  const [w, h] = resStr.split('x').map(Number);
  return w > 0 && h > 0 ? { w, h } : null;
}

function App() {
  const [mode, setMode] = useState('image');
  const [view3DMode, setView3DMode] = useState('orbit');
  const [reset3DSignal, setReset3DSignal] = useState(0);
  const [activeStage, setActiveStage] = useState('udcp');
  const [viewLayout, setViewLayout] = useState('panels'); // 'panels' | 'compare'

  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);
  const [selectedSample, setSelectedSample] = useState('010243.jpg');

  const [selectedFile, setSelectedFile] = useState(null);
  const [originalPreview, setOriginalPreview] = useState(null);
  const [useSr, setUseSr] = useState(true);
  const [confThreshold, setConfThreshold] = useState(0.30);
  const [maxFrames, setMaxFrames] = useState(30);
  const [frameStride, setFrameStride] = useState(2);

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [highlightedIdx, setHighlightedIdx] = useState(null);
  const [compareTarget, setCompareTarget] = useState('enhanced'); // 'enhanced' | 'udcp'

  const [videoResult, setVideoResult] = useState(null);
  const [videoBlobUrl, setVideoBlobUrl] = useState(null);
  const [lightboxSrc, setLightboxSrc] = useState(null);
  const [error, setError] = useState(null);
  const fileInputRef = useRef(null);

  const checkHealth = () => {
    fetch(`${API_BASE}/health`)
      .then((r) => r.json())
      .then((d) => setHealth(d))
      .catch(() => setHealth({ status: 'offline' }));
  };

  useEffect(() => {
    checkHealth();
    const timer = setInterval(checkHealth, 15000);
    fetch(`${API_BASE}/sample-images`)
      .then((r) => r.json())
      .then((d) => {
        if (d.samples && d.samples.length > 0) {
          setSamples(d.samples);
          setSelectedSample(d.samples[0]);
        }
      })
      .catch(() => {});
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    return () => {
      if (videoBlobUrl) URL.revokeObjectURL(videoBlobUrl);
    };
  }, [videoBlobUrl]);

  const switchMode = (nextMode) => {
    if (nextMode === mode) return;
    setMode(nextMode);
    setSelectedFile(null);
    setOriginalPreview(null);
    setResult(null);
    setHighlightedIdx(null);
    setVideoResult(null);
    setError(null);
    if (videoBlobUrl) {
      URL.revokeObjectURL(videoBlobUrl);
      setVideoBlobUrl(null);
    }
    if (fileInputRef.current) fileInputRef.current.value = '';
    setUseSr(nextMode === 'image');
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (mode === 'video' && file.type.startsWith('image/')) {
      setError('Static image detected. Switch to Image Inspection or select an MP4, MOV, or WebM video.');
      setSelectedFile(null);
      if (fileInputRef.current) fileInputRef.current.value = '';
      return;
    }
    setSelectedFile(file);
    setOriginalPreview(mode === 'image' ? URL.createObjectURL(file) : null);
    setResult(null);
    setHighlightedIdx(null);
    setVideoResult(null);
    setError(null);
  };

  const handleRunImage = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    setHighlightedIdx(null);

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('use_sr', String(useSr));
    formData.append('conf_threshold', String(confThreshold));

    try {
      const resp = await fetch(`${API_BASE}/enhance-and-detect`, { method: 'POST', body: formData });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      setResult(data);
      setHealth({ status: 'healthy', device: data.device, models_loaded: true });
    } catch (err) {
      setError(err.message || 'Failed to process image');
    } finally {
      setLoading(false);
    }
  };

  const handleRunSample = async () => {
    setLoading(true);
    setError(null);
    setHighlightedIdx(null);
    setSelectedFile(null);
    if (fileInputRef.current) fileInputRef.current.value = '';

    const formData = new FormData();
    formData.append('sample_name', selectedSample);
    formData.append('use_sr', String(useSr));
    formData.append('conf_threshold', String(confThreshold));

    try {
      const resp = await fetch(`${API_BASE}/sample-test`, { method: 'POST', body: formData });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      if (data.original_image_base64) setOriginalPreview(data.original_image_base64);
      setResult(data);
      setHealth({ status: 'healthy', device: data.device, models_loaded: true });
    } catch (err) {
      setError(err.message || 'Failed to run built-in RUOD sample');
    } finally {
      setLoading(false);
    }
  };

  const handleRunVideo = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    if (videoBlobUrl) {
      URL.revokeObjectURL(videoBlobUrl);
      setVideoBlobUrl(null);
    }

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('use_sr', String(useSr));
    formData.append('conf_threshold', String(confThreshold));
    formData.append('max_frames', String(maxFrames));
    formData.append('frame_stride', String(frameStride));

    try {
      const resp = await fetch(`${API_BASE}/enhance-video`, { method: 'POST', body: formData });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      setVideoResult(data);
      setVideoBlobUrl(base64DataUriToBlobUrl(data.video_base64));
      setHealth({ status: 'healthy', device: data.device, models_loaded: true });
    } catch (err) {
      setError(err.message || 'Failed to process video');
    } finally {
      setLoading(false);
    }
  };

  const isOnline = health?.status === 'healthy';
  const outDims = parseOutputResolution(result?.output_resolution);
  const activeStageMeta = PIPELINE_STAGES.find((st) => st.id === activeStage) || PIPELINE_STAGES[0];
  const liveDetectionsCount = mode === 'image'
    ? (result?.detections_count || 0)
    : Object.values(videoResult?.class_detection_counts || {}).reduce((acc, v) => acc + v, 0);

  return (
    <div className="ocean-page">
      <div className="ocean-container">
        {/* Interactive 3D Ocean & ROV Header */}
        <section className="hero-3d-shell">
          <OceanScene3D
            isScanning={loading}
            detectionsCount={liveDetectionsCount}
            viewMode={view3DMode}
            resetSignal={reset3DSignal}
          />
          <div className="hero-overlay">
            <div className="hero-top-row">
              <div className="hero-title-wrap">
                <div className="hero-eyebrow">
                  <span>&#9670;</span> Autonomous Marine Perception Lab
                </div>
                <h1 className="hero-title">
                  Physics Informed Restoration and Residual Super-Resolution for Underwater Object Detection
                </h1>
                <p className="hero-subtitle">
                  UDCP Optical Transmission &middot; Enhanced DnCNN (RDB + CBAM) &middot; 2&times; PixelShuffle SR &middot; Adapted YOLOv8n
                </p>
              </div>

              <div className="hero-hud-right">
                <div className={`status-pill ${isOnline ? 'online' : 'offline'}`}>
                  <span className={`status-dot ${isOnline ? 'online' : 'offline'}`} />
                  {isOnline ? `API ONLINE · ${String(health.device || 'MPS').toUpperCase()}` : 'CONNECTING TO API'}
                </div>
              </div>
            </div>

            <div className="hero-controls-row">
              <div className="hero-3d-hint">
                <span>Interactive 3D Viewport: Drag scene to orbit AUV &amp; bathymetry</span>
                {loading && <strong style={{ color: '#6ee7b7' }}>&middot; Scanning Water Column...</strong>}
              </div>
              <div className="hero-3d-buttons">
                <button
                  type="button"
                  className={`hero-3d-btn ${view3DMode === 'orbit' ? 'active' : ''}`}
                  onClick={() => setView3DMode('orbit')}
                >
                  3D Orbit
                </button>
                <button
                  type="button"
                  className={`hero-3d-btn ${view3DMode === 'sonar' ? 'active' : ''}`}
                  onClick={() => setView3DMode('sonar')}
                >
                  Sonar Sweep
                </button>
                <button
                  type="button"
                  className="hero-3d-btn"
                  onClick={() => {
                    setView3DMode('orbit');
                    setReset3DSignal((n) => n + 1);
                  }}
                >
                  Reset View
                </button>
              </div>
            </div>
          </div>
        </section>

        {/* Interactive 4-Stage Pipeline Explorer */}
        <div className="pipeline-strip">
          {PIPELINE_STAGES.map((st) => {
            const ms = result?.stage_timings_ms?.[st.timingKey];
            return (
              <button
                key={st.id}
                type="button"
                className={`stage-pill ${activeStage === st.id ? 'active' : ''}`}
                onClick={() => setActiveStage(st.id)}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="stage-num">{st.step}</span>
                  {ms !== undefined && (
                    <span style={{ fontSize: '11px', fontWeight: 700, color: '#0284c7' }}>{ms} ms</span>
                  )}
                </div>
                <div className="stage-name">{st.title}</div>
                <div className="stage-desc">{st.detail}</div>
              </button>
            );
          })}
        </div>

        {/* Mode Switcher & View Toggle */}
        <div className="mode-row">
          <div className="segmented">
            <button type="button" className={`seg-btn ${mode === 'image' ? 'active' : ''}`} onClick={() => switchMode('image')}>
              Image Inspection
            </button>
            <button type="button" className={`seg-btn ${mode === 'video' ? 'active' : ''}`} onClick={() => switchMode('video')}>
              Video Clip Processing
            </button>
          </div>

          {mode === 'image' && result && originalPreview && (
            <div className="segmented">
              <button
                type="button"
                className={`seg-btn ${viewLayout === 'panels' ? 'active' : ''}`}
                onClick={() => setViewLayout('panels')}
              >
                3-Panel View
              </button>
              <button
                type="button"
                className={`seg-btn ${viewLayout === 'compare' ? 'active' : ''}`}
                onClick={() => setViewLayout('compare')}
              >
                Interactive Compare Slider
              </button>
            </div>
          )}
        </div>

        {/* Control Deck */}
        <section className="glass-card">
          <div className="controls-flex">
            <label className="upload-zone">
              <div>
                <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--ocean-deep)' }}>
                  {mode === 'image' ? 'Underwater Image Input' : 'Underwater Video Clip (.mp4, .mov, .webm)'}
                </div>
                <div style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '2px' }}>
                  {selectedFile
                    ? `${selectedFile.name} (${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB)`
                    : mode === 'image'
                    ? 'Select a marine photo (JPG, PNG, WebP)'
                    : 'Select an underwater video clip'}
                </div>
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept={
                  mode === 'image'
                    ? 'image/*'
                    : 'video/mp4,video/quicktime,video/webm,video/x-msvideo,.mp4,.mov,.avi,.webm,.mkv'
                }
                onChange={handleFileChange}
                style={{ maxWidth: '185px', fontSize: '12px' }}
              />
            </label>

            <label style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '13.5px', fontWeight: 600 }}>
              <input type="checkbox" checked={useSr} onChange={(e) => setUseSr(e.target.checked)} />
              2&times; Super-Resolution
            </label>

            <div style={{ minWidth: '210px', flex: '0 1 235px' }}>
              <div style={{ fontSize: '12px', fontWeight: 600, marginBottom: '4px', color: 'var(--ocean-deep)' }}>
                Confidence Threshold: {(confThreshold * 100).toFixed(0)}%{' '}
                {confThreshold >= 0.7 && <span style={{ color: '#047857' }}>(High Precision)</span>}
              </div>
              <input
                type="range"
                min="0.10"
                max="0.85"
                step="0.05"
                value={confThreshold}
                onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
                style={{ width: '100%', accentColor: '#0284c7' }}
              />
            </div>

            {mode === 'video' && (
              <div style={{ display: 'flex', gap: '10px', alignItems: 'center', fontSize: '12.5px', fontWeight: 600 }}>
                <label>
                  Frames:{' '}
                  <select
                    value={maxFrames}
                    onChange={(e) => setMaxFrames(Number(e.target.value))}
                    style={{ padding: '6px 8px', borderRadius: '7px', border: '1px solid var(--border-subtle)' }}
                  >
                    <option value={15}>15</option>
                    <option value={30}>30</option>
                    <option value={45}>45</option>
                    <option value={60}>60</option>
                  </select>
                </label>
                <label>
                  Stride:{' '}
                  <select
                    value={frameStride}
                    onChange={(e) => setFrameStride(Number(e.target.value))}
                    style={{ padding: '6px 8px', borderRadius: '7px', border: '1px solid var(--border-subtle)' }}
                  >
                    <option value={1}>1 (all)</option>
                    <option value={2}>2 (fast)</option>
                    <option value={3}>3 (faster)</option>
                  </select>
                </label>
              </div>
            )}

            <button
              type="button"
              onClick={mode === 'image' ? handleRunImage : handleRunVideo}
              disabled={!selectedFile || loading}
              className="btn-ocean"
            >
              {loading
                ? 'Running Pipeline...'
                : mode === 'image'
                ? 'Enhance & Detect'
                : 'Process Video Clip'}
            </button>
          </div>

          {mode === 'image' && samples.length > 0 && (
            <div
              style={{
                marginTop: '14px',
                paddingTop: '14px',
                borderTop: '1px solid var(--border-subtle)',
                display: 'flex',
                gap: '10px',
                alignItems: 'center',
                flexWrap: 'wrap',
              }}
            >
              <span style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-muted)' }}>
                Quick RUOD Ocean Sample:
              </span>
              <select
                value={selectedSample}
                onChange={(e) => setSelectedSample(e.target.value)}
                style={{ padding: '7px 10px', borderRadius: '8px', border: '1px solid var(--border-subtle)', fontSize: '13px' }}
              >
                {samples.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
              <button type="button" onClick={handleRunSample} disabled={loading} className="btn-soft">
                Run Sample Test
              </button>
              <span style={{ fontSize: '12px', color: 'var(--text-muted)', marginLeft: 'auto' }}>
                Active Stage: <strong>{activeStageMeta.title}</strong>
              </span>
            </div>
          )}
        </section>

        {error && (
          <div
            style={{
              background: '#fef2f2',
              color: '#b91c1c',
              border: '1px solid #fecaca',
              padding: '12px 16px',
              borderRadius: '10px',
              marginBottom: '18px',
              fontSize: '14px',
            }}
          >
            <strong>Notice:</strong> {error}
          </div>
        )}

        {/* Image Results */}
        {mode === 'image' && result && (
          <>
            <div className="metric-grid">
              <div className="metric-card-3d">
                <div className="metric-label">Pipeline Latency</div>
                <div className="metric-val">{(result.latency_seconds * 1000).toFixed(1)} ms</div>
                {result.stage_timings_ms && (
                  <div className="metric-sub">
                    UDCP {result.stage_timings_ms.udcp_ms} &middot; DnCNN {result.stage_timings_ms.dncnn_ms} &middot; SR{' '}
                    {result.stage_timings_ms.sr_ms} &middot; YOLO {result.stage_timings_ms.yolo_ms} ms
                  </div>
                )}
              </div>

              <div className="metric-card-3d">
                <div className="metric-label">Color &amp; Contrast (UCIQE)</div>
                <div className="metric-val">
                  {result.quality_metrics?.raw_uciqe} &rarr; {result.quality_metrics?.enhanced_uciqe}
                </div>
                <div className="metric-sub" style={{ color: '#0b6e87', fontWeight: 600 }}>
                  UIQM: {result.quality_metrics?.raw_uiqm} &rarr; {result.quality_metrics?.enhanced_uiqm}
                </div>
              </div>

              <div className="metric-card-3d">
                <div className="metric-label">Marine Detections</div>
                <div className="metric-val">{result.detections_count} targets</div>
                <div className="metric-sub">
                  Resolution: {result.input_resolution} &rarr; {result.output_resolution}
                </div>
              </div>

              <div className="metric-card-3d">
                <div className="metric-label">Feedback &amp; Compute</div>
                <div className="metric-val">
                  {result.retries_used} pass{result.retries_used > 1 ? 'es' : ''}
                </div>
                <div className="metric-sub">
                  {String(result.device || 'MPS').toUpperCase()} &middot; Threshold {(result.conf_threshold * 100).toFixed(0)}%
                </div>
              </div>
            </div>

            {viewLayout === 'compare' && originalPreview ? (
              <div className="glass-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px', marginBottom: '14px' }}>
                  <div>
                    <h4 style={{ margin: 0, color: 'var(--ocean-deep)' }}>Interactive Drag Comparison</h4>
                    <span style={{ fontSize: '12.5px', color: 'var(--text-muted)' }}>
                      Drag handle left or right to inspect restoration and physics maps pixel-by-pixel
                    </span>
                  </div>
                  <div className="segmented">
                    <button
                      type="button"
                      className={`seg-btn ${compareTarget === 'enhanced' ? 'active' : ''}`}
                      onClick={() => setCompareTarget('enhanced')}
                    >
                      Raw vs Restored
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${compareTarget === 'udcp' ? 'active' : ''}`}
                      onClick={() => setCompareTarget('udcp')}
                    >
                      Raw vs UDCP Map
                    </button>
                  </div>
                </div>
                <ImageCompareSlider
                  leftSrc={originalPreview}
                  rightSrc={
                    compareTarget === 'udcp' && result.transmission_map_base64
                      ? result.transmission_map_base64
                      : result.enhanced_image_base64
                  }
                  leftLabel="Raw Input"
                  rightLabel={compareTarget === 'udcp' ? 'UDCP Transmission T(x)' : 'Restored + Detected'}
                />
              </div>
            ) : (
              <div className="visual-grid-3">
                {originalPreview && (
                  <div className="glass-card">
                    <h4 style={{ margin: '0 0 12px 0', color: 'var(--ocean-deep)' }}>1. Raw Underwater Input</h4>
                    <div className="img-stage">
                      <img src={originalPreview} alt="Original Underwater" />
                    </div>
                  </div>
                )}

                {result.transmission_map_base64 && (
                  <div className="glass-card">
                    <h4 style={{ margin: '0 0 12px 0', color: 'var(--ocean-deep)' }}>2. UDCP Physics Map T(x)</h4>
                    <div className="img-stage">
                      <img src={result.transmission_map_base64} alt="UDCP Physics Map" />
                    </div>
                  </div>
                )}

                {result.enhanced_image_base64 && (
                  <div className="glass-card">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
                      <h4 style={{ margin: 0, color: 'var(--ocean-deep)' }}>
                        3. Restored {result.use_sr ? '+ 2x SR ' : ''}+ Detections
                      </h4>
                      <a
                        href={result.enhanced_image_base64}
                        download="underwater_detected.png"
                        style={{ fontSize: '13px', fontWeight: 600, color: 'var(--ocean-aqua)', textDecoration: 'none' }}
                      >
                        Download PNG
                      </a>
                    </div>
                    <div className="img-stage">
                      <img src={result.enhanced_image_base64} alt="Restored and Detected" />
                      {highlightedIdx !== null && outDims && result.detections?.[highlightedIdx] && (
                        <svg
                          viewBox={`0 0 ${outDims.w} ${outDims.h}`}
                          preserveAspectRatio="xMidYMid meet"
                          style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}
                        >
                          {(() => {
                            const [x1, y1, x2, y2] = result.detections[highlightedIdx].bbox;
                            return (
                              <rect
                                x={x1}
                                y={y1}
                                width={Math.max(x2 - x1, 4)}
                                height={Math.max(y2 - y1, 4)}
                                fill="rgba(34, 211, 238, 0.16)"
                                stroke="#22d3ee"
                                strokeWidth={Math.max(outDims.w * 0.006, 3)}
                              />
                            );
                          })()}
                        </svg>
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}

            <div className="glass-card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px', marginBottom: '12px' }}>
                <h4 style={{ margin: 0, color: 'var(--ocean-deep)' }}>
                  Detected Marine Targets ({result.detections_count})
                </h4>
                <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                  Hover or click a row to spotlight its bounding box above
                </span>
              </div>
              {result.detections && result.detections.length > 0 ? (
                <div style={{ overflowX: 'auto' }}>
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '14px' }}>
                    <thead>
                      <tr style={{ background: 'var(--surface-muted)', textAlign: 'left', color: 'var(--text-muted)' }}>
                        <th style={{ padding: '10px 12px', borderBottom: '1px solid var(--border-subtle)' }}>Species Class</th>
                        <th style={{ padding: '10px 12px', borderBottom: '1px solid var(--border-subtle)' }}>Confidence</th>
                        <th style={{ padding: '10px 12px', borderBottom: '1px solid var(--border-subtle)' }}>
                          Bounding Box [xmin, ymin, xmax, ymax]
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.detections.map((det, idx) => (
                        <tr
                          key={idx}
                          className={`det-row ${highlightedIdx === idx ? 'highlighted' : ''}`}
                          onMouseEnter={() => setHighlightedIdx(idx)}
                          onMouseLeave={() => setHighlightedIdx(null)}
                          onClick={() => setHighlightedIdx(highlightedIdx === idx ? null : idx)}
                        >
                          <td style={{ padding: '10px 12px', borderBottom: '1px solid var(--border-subtle)' }}>
                            <span className="species-chip">{det.class_name}</span>
                          </td>
                          <td style={{ padding: '10px 12px', borderBottom: '1px solid var(--border-subtle)', minWidth: '155px' }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                              <div
                                style={{
                                  width: '74px',
                                  height: '7px',
                                  background: '#e2e8f0',
                                  borderRadius: '999px',
                                  overflow: 'hidden',
                                }}
                              >
                                <div
                                  style={{
                                    width: `${Math.round(det.confidence * 100)}%`,
                                    height: '100%',
                                    background: det.confidence >= 0.7 ? '#059669' : '#0284c7',
                                  }}
                                />
                              </div>
                              <span style={{ fontWeight: 600 }}>{(det.confidence * 100).toFixed(1)}%</span>
                            </div>
                          </td>
                          <td
                            style={{
                              padding: '10px 12px',
                              borderBottom: '1px solid var(--border-subtle)',
                              fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
                              fontSize: '13px',
                              color: 'var(--text-muted)',
                            }}
                          >
                            {det.bbox.map((v) => Math.round(v)).join(', ')}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p style={{ color: 'var(--text-muted)', margin: 0, fontSize: '14px' }}>
                  No targets exceeded {(confThreshold * 100).toFixed(0)}%. Lower the slider to inspect weaker detections.
                </p>
              )}
            </div>
          </>
        )}

        {/* Video Results */}
        {mode === 'video' && videoResult && (
          <>
            <div className="metric-grid">
              <div className="metric-card-3d">
                <div className="metric-label">Frames Processed</div>
                <div className="metric-val">{videoResult.frames_processed} frames</div>
                <div className="metric-sub">
                  {videoResult.output_resolution || 'Auto'} @ {videoResult.output_fps || 12} FPS (
                  {String(videoResult.codec || 'avc1').toUpperCase()})
                </div>
              </div>
              <div className="metric-card-3d">
                <div className="metric-label">Processing Time</div>
                <div className="metric-val">{videoResult.latency_seconds} s</div>
                <div className="metric-sub">Device: {String(videoResult.device || 'MPS').toUpperCase()}</div>
              </div>
              <div className="metric-card-3d">
                <div className="metric-label">Cumulative Detections</div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginTop: '8px' }}>
                  {Object.keys(videoResult.class_detection_counts || {}).length > 0 ? (
                    Object.entries(videoResult.class_detection_counts).map(([cls, count]) => (
                      <span key={cls} className="species-chip">
                        {cls}: {count}
                      </span>
                    ))
                  ) : (
                    <span style={{ fontSize: '13px', color: 'var(--text-muted)' }}>None above threshold</span>
                  )}
                </div>
              </div>
            </div>

            <div className="glass-card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
                <h4 style={{ margin: 0, color: 'var(--ocean-deep)' }}>Processed Underwater Video</h4>
                <a
                  href={videoBlobUrl || videoResult.video_base64}
                  download="underwater_annotated.mp4"
                  style={{ fontSize: '13px', fontWeight: 600, color: 'var(--ocean-aqua)', textDecoration: 'none' }}
                >
                  Download Annotated MP4
                </a>
              </div>
              <video
                key={videoBlobUrl || videoResult.latency_seconds}
                controls
                playsInline
                muted
                loop
                src={videoBlobUrl || videoResult.video_base64}
                style={{
                  width: '100%',
                  maxHeight: '440px',
                  borderRadius: '10px',
                  background: '#061826',
                  border: '1px solid var(--border-subtle)',
                }}
              />

              {videoResult.sample_keyframes_base64 && videoResult.sample_keyframes_base64.length > 0 && (
                <div style={{ marginTop: '18px' }}>
                  <h4 style={{ margin: '0 0 4px 0', color: 'var(--ocean-deep)' }}>
                    Annotated Keyframes (Click to Inspect)
                  </h4>
                  <div className="keyframe-grid">
                    {videoResult.sample_keyframes_base64.map((src, idx) => (
                      <div key={idx} className="keyframe-card" onClick={() => setLightboxSrc(src)}>
                        <img src={src} alt={`Keyframe ${idx + 1}`} />
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </>
        )}
      </div>

      {/* Lightbox Modal for Keyframe Zoom */}
      {lightboxSrc && (
        <div className="lightbox-backdrop" onClick={() => setLightboxSrc(null)}>
          <div className="lightbox-content" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
              <strong style={{ color: 'var(--ocean-deep)' }}>Annotated Keyframe Preview</strong>
              <button type="button" className="btn-soft" onClick={() => setLightboxSrc(null)}>
                Close
              </button>
            </div>
            <img
              src={lightboxSrc}
              alt="Keyframe enlarged"
              style={{ width: '100%', maxHeight: '76vh', objectFit: 'contain', borderRadius: '8px', background: '#061826' }}
            />
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
