import React, { useState } from 'react';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [originalPreview, setOriginalPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setOriginalPreview(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await fetch('http://localhost:8000/enhance-and-detect', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Server returned status ${response.status}`);
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message || 'Failed to process image');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ fontFamily: 'Arial, sans-serif', padding: '20px', maxWidth: '1200px', margin: '0 auto' }}>
      <h2>🌊 Underwater Object Detection & Physics-Informed Restoration</h2>
      <p style={{ color: '#555' }}>
        Enhanced DnCNN (RDB + CBAM + 4-Channel UDCP Input) + PixelShuffle SR + YOLOv8 Detection Pipeline
      </p>

      <div style={{ background: '#f4f6f8', padding: '15px', borderRadius: '8px', marginBottom: '20px' }}>
        <input type="file" accept="image/*" onChange={handleFileChange} />
        <button
          onClick={handleUpload}
          disabled={!selectedFile || loading}
          style={{
            marginLeft: '10px',
            padding: '8px 16px',
            backgroundColor: loading ? '#ccc' : '#007bff',
            color: '#fff',
            border: 'none',
            borderRadius: '4px',
            cursor: loading ? 'not-allowed' : 'pointer'
          }}
        >
          {loading ? 'Processing Physics & YOLO...' : 'Enhance & Detect'}
        </button>
      </div>

      {error && (
        <div style={{ color: 'red', background: '#ffebee', padding: '10px', borderRadius: '4px', marginBottom: '20px' }}>
          Error: {error}
        </div>
      )}

      {result && (
        <div style={{ background: '#e8f5e9', padding: '12px', borderRadius: '6px', marginBottom: '20px' }}>
          <strong>Results Summary:</strong> Latency: {result.latency_seconds}s | Detections: {result.detections_count} | Retries Used: {result.retries_used}
        </div>
      )}

      <div style={{ display: 'flex', gap: '20px', flexWrap: 'wrap' }}>
        {originalPreview && (
          <div style={{ flex: '1', minWidth: '300px' }}>
            <h4>Original Input Image</h4>
            <img src={originalPreview} alt="Original" style={{ width: '100%', borderRadius: '6px', border: '1px solid #ccc' }} />
          </div>
        )}

        {result && result.enhanced_image_base64 && (
          <div style={{ flex: '1', minWidth: '300px' }}>
            <h4>Restored & Detected Output</h4>
            <img src={result.enhanced_image_base64} alt="Restored" style={{ width: '100%', borderRadius: '6px', border: '1px solid #ccc' }} />
          </div>
        )}
      </div>

      {result && result.detections && result.detections.length > 0 && (
        <div style={{ marginTop: '20px' }}>
          <h4>Detected Objects List</h4>
          <table style={{ width: '100%', borderCollapse: 'collapse' }}>
            <thead>
              <tr style={{ background: '#eee', textAlign: 'left' }}>
                <th style={{ padding: '8px', border: '1px solid #ddd' }}>Class Name</th>
                <th style={{ padding: '8px', border: '1px solid #ddd' }}>Confidence</th>
                <th style={{ padding: '8px', border: '1px solid #ddd' }}>Bounding Box [xmin, ymin, xmax, ymax]</th>
              </tr>
            </thead>
            <tbody>
              {result.detections.map((det, idx) => (
                <tr key={idx}>
                  <td style={{ padding: '8px', border: '1px solid #ddd' }}>{det.class_name}</td>
                  <td style={{ padding: '8px', border: '1px solid #ddd' }}>{(det.confidence * 100).toFixed(1)}%</td>
                  <td style={{ padding: '8px', border: '1px solid #ddd' }}>{JSON.stringify(det.bbox)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export default App;
