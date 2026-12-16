import React, { useRef, useState } from 'react';

function ImageCompareSlider({ leftSrc, rightSrc, leftLabel = 'Raw Input', rightLabel = 'Restored + Detected' }) {
  const [splitPct, setSplitPct] = useState(50);
  const containerRef = useRef(null);
  const draggingRef = useRef(false);

  const updateFromClientX = (clientX) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const pct = ((clientX - rect.left) / Math.max(rect.width, 1)) * 100;
    setSplitPct(Math.max(4, Math.min(96, pct)));
  };

  return (
    <div
      ref={containerRef}
      className="compare-wrapper"
      onPointerDown={(e) => {
        draggingRef.current = true;
        updateFromClientX(e.clientX);
      }}
      onPointerMove={(e) => {
        if (draggingRef.current) updateFromClientX(e.clientX);
      }}
      onPointerUp={() => {
        draggingRef.current = false;
      }}
      onPointerLeave={() => {
        draggingRef.current = false;
      }}
    >
      <img
        src={rightSrc}
        alt={rightLabel}
        draggable={false}
        style={{ width: '100%', maxHeight: '460px', objectFit: 'contain', display: 'block' }}
      />
      <img
        src={leftSrc}
        alt={leftLabel}
        draggable={false}
        style={{
          position: 'absolute',
          inset: 0,
          width: '100%',
          height: '100%',
          objectFit: 'contain',
          clipPath: `inset(0 ${100 - splitPct}% 0 0)`,
          pointerEvents: 'none',
        }}
      />
      <span className="compare-label" style={{ left: '12px' }}>
        {leftLabel}
      </span>
      <span className="compare-label" style={{ right: '12px' }}>
        {rightLabel}
      </span>
      <div className="compare-divider" style={{ left: `${splitPct}%` }}>
        <div className="compare-handle">&#8596;</div>
      </div>
    </div>
  );
}

export default ImageCompareSlider;
