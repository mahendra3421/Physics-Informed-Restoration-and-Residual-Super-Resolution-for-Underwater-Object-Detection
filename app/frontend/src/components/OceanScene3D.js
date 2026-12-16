import React, { useEffect, useRef } from 'react';

/**
 * Interactive 3D Ocean & ROV Perception Scene rendered at 60 FPS via 3D perspective projection.
 * Features:
 * - Animated 3D seafloor bathymetry wave mesh
 * - Interactive 3D AUV/ROV wireframe scanner with optical/sonar frustum
 * - Volumetric surface light rays & 110 depth-sorted marine particles / bubbles
 * - Live 3D bounding-box targets reacting to inference & detections
 * - Pointer drag orbit + mouse parallax + preset camera modes
 */
function OceanScene3D({ isScanning = false, detectionsCount = 0, viewMode = 'orbit', resetSignal = 0 }) {
  const canvasRef = useRef(null);
  const camRef = useRef({
    yaw: -0.35,
    pitch: 0.28,
    targetYaw: -0.35,
    targetPitch: 0.28,
    dragging: false,
    lastX: 0,
    lastY: 0,
  });

  useEffect(() => {
    camRef.current.targetYaw = -0.35;
    camRef.current.targetPitch = 0.28;
  }, [resetSignal]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext('2d');

    const particles = Array.from({ length: 110 }, (_, i) => ({
      x: (Math.random() - 0.5) * 16,
      y: (Math.random() - 0.5) * 7,
      z: (Math.random() - 0.5) * 14,
      speed: 0.004 + (i % 5) * 0.0025,
      size: 1.0 + (i % 4) * 0.65,
      bubble: i % 3 === 0,
      phase: Math.random() * Math.PI * 2,
    }));

    const targets3D = [
      { x: -2.4, y: 1.25, z: -0.6, w: 0.9, h: 0.65, d: 0.7 },
      { x: 1.9, y: 1.35, z: 0.8, w: 1.1, h: 0.7, d: 0.8 },
      { x: 0.2, y: 1.4, z: -2.2, w: 0.75, h: 0.6, d: 0.65 },
    ];

    let rafId = 0;
    let width = 0;
    let height = 0;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = Math.max(rect.width, 320);
      height = Math.max(rect.height, 200);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    window.addEventListener('resize', resize);

    const project = (px, py, pz, yaw, pitch) => {
      const cy = Math.cos(yaw);
      const sy = Math.sin(yaw);
      const cp = Math.cos(pitch);
      const sp = Math.sin(pitch);

      // Rotate around Y (yaw)
      const x1 = px * cy - pz * sy;
      const z1 = px * sy + pz * cy;

      // Rotate around X (pitch)
      const y2 = py * cp - z1 * sp;
      const z2 = py * sp + z1 * cp + 8.6; // push camera back along +Z

      if (z2 <= 0.4) return null;
      const fov = Math.min(width, height) * 1.45;
      return {
        sx: width * 0.64 + (x1 * fov) / z2,
        sy: height * 0.48 + (y2 * fov) / z2,
        z: z2,
        scale: fov / z2,
      };
    };

    const drawEdge = (a, b, color, lineWidth = 1) => {
      if (!a || !b) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
    };

    const render = (timeMs) => {
      const t = timeMs * 0.001;
      const cam = camRef.current;

      if (!cam.dragging && viewMode === 'orbit') {
        cam.targetYaw += 0.0016;
      } else if (!cam.dragging && viewMode === 'sonar') {
        cam.targetYaw = Math.sin(t * 0.45) * 0.55 - 0.25;
        cam.targetPitch = 0.42;
      }

      cam.yaw += (cam.targetYaw - cam.yaw) * 0.08;
      cam.pitch += (cam.targetPitch - cam.pitch) * 0.08;

      // Clear background softly so CSS gradient shines with subtle rays
      ctx.clearRect(0, 0, width, height);

      // Volumetric water light shafts descending from surface
      for (let i = 0; i < 4; i += 1) {
        const rayX = width * (0.36 + i * 0.16) + Math.sin(t * 0.5 + i) * 24;
        const grad = ctx.createLinearGradient(rayX, 0, rayX - 90, height);
        grad.addColorStop(0, 'rgba(56, 189, 248, 0.13)');
        grad.addColorStop(1, 'rgba(56, 189, 248, 0.0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.moveTo(rayX - 28, 0);
        ctx.lineTo(rayX + 34, 0);
        ctx.lineTo(rayX - 35, height);
        ctx.lineTo(rayX - 135, height);
        ctx.closePath();
        ctx.fill();
      }

      // 1. 3D Seabed Bathymetry Grid
      const cols = 12;
      const rows = 10;
      const span = 10.5;
      const gridPts = [];
      for (let r = 0; r <= rows; r += 1) {
        const rowPts = [];
        for (let c = 0; c <= cols; c += 1) {
          const gx = (c / cols - 0.5) * span;
          const gz = (r / rows - 0.5) * span;
          const wave =
            Math.sin(gx * 0.8 + t * 0.9) * 0.22 +
            Math.cos(gz * 0.9 - t * 0.7) * 0.18;
          rowPts.push(project(gx, 1.85 + wave, gz, cam.yaw, cam.pitch));
        }
        gridPts.push(rowPts);
      }

      for (let r = 0; r <= rows; r += 1) {
        for (let c = 0; c <= cols; c += 1) {
          const p = gridPts[r][c];
          if (!p) continue;
          const alpha = Math.max(0.06, Math.min(0.32, 1.6 / (p.z * 0.45)));
          const color = `rgba(56, 189, 248, ${alpha.toFixed(3)})`;
          if (c < cols) drawEdge(p, gridPts[r][c + 1], color, 0.9);
          if (r < rows) drawEdge(p, gridPts[r + 1][c], color, 0.9);
        }
      }

      // 2. 3D Floating ROV / AUV Perception Unit + Optical Scan Cone
      const bob = Math.sin(t * 1.4) * 0.12;
      const rovY = -0.35 + bob;
      const rovVerts = [
        [-0.75, rovY - 0.25, -0.42],
        [0.75, rovY - 0.25, -0.42],
        [0.95, rovY + 0.05, 0.0],
        [0.75, rovY + 0.30, -0.42],
        [-0.75, rovY + 0.30, -0.42],
        [-0.75, rovY - 0.25, 0.42],
        [0.75, rovY - 0.25, 0.42],
        [0.75, rovY + 0.30, 0.42],
        [-0.75, rovY + 0.30, 0.42],
      ].map(([vx, vy, vz]) => project(vx, vy, vz, cam.yaw, cam.pitch));

      const hullEdges = [
        [0, 1], [1, 6], [6, 5], [5, 0],
        [4, 3], [3, 7], [7, 8], [8, 4],
        [0, 4], [1, 3], [6, 7], [5, 8],
        [1, 2], [6, 2], [3, 2], [7, 2],
      ];
      hullEdges.forEach(([i, j]) =>
        drawEdge(rovVerts[i], rovVerts[j], 'rgba(125, 211, 252, 0.85)', 1.5)
      );

      // Optical / Sonar Scan Cone from AUV nose to seafloor
      const scanAngle = t * (isScanning ? 2.8 : 0.7);
      const scanTarget = project(
        0.95 + Math.cos(scanAngle) * 1.6,
        1.8,
        Math.sin(scanAngle) * 1.6,
        cam.yaw,
        cam.pitch
      );
      const conePts = [
        project(0.95 + Math.cos(scanAngle) * 1.6 - 1.1, 1.8, Math.sin(scanAngle) * 1.6 - 1.1, cam.yaw, cam.pitch),
        project(0.95 + Math.cos(scanAngle) * 1.6 + 1.1, 1.8, Math.sin(scanAngle) * 1.6 - 1.1, cam.yaw, cam.pitch),
        project(0.95 + Math.cos(scanAngle) * 1.6 + 1.1, 1.8, Math.sin(scanAngle) * 1.6 + 1.1, cam.yaw, cam.pitch),
        project(0.95 + Math.cos(scanAngle) * 1.6 - 1.1, 1.8, Math.sin(scanAngle) * 1.6 + 1.1, cam.yaw, cam.pitch),
      ];
      const coneColor = isScanning ? 'rgba(52, 211, 153, 0.45)' : 'rgba(34, 211, 238, 0.25)';
      conePts.forEach((cp, idx) => {
        drawEdge(rovVerts[2], cp, coneColor, isScanning ? 1.3 : 1.0);
        drawEdge(cp, conePts[(idx + 1) % 4], coneColor, 1.1);
      });
      if (scanTarget) {
        ctx.fillStyle = isScanning ? 'rgba(52, 211, 153, 0.8)' : 'rgba(34, 211, 238, 0.55)';
        ctx.beginPath();
        ctx.arc(scanTarget.sx, scanTarget.sy, isScanning ? 4.5 : 3, 0, Math.PI * 2);
        ctx.fill();
      }

      // 3. Highlighted 3D Bounding Box Volumes above seabed
      const activeBoxes = detectionsCount > 0 ? Math.min(targets3D.length, Math.max(1, detectionsCount)) : 2;
      for (let b = 0; b < activeBoxes; b += 1) {
        const box = targets3D[b];
        const pulse = Math.sin(t * 2.2 + b) * 0.08;
        const hw = box.w * 0.5;
        const hh = box.h * 0.5;
        const hd = box.d * 0.5;
        const by = box.y + pulse;
        const bv = [
          [box.x - hw, by - hh, box.z - hd],
          [box.x + hw, by - hh, box.z - hd],
          [box.x + hw, by + hh, box.z - hd],
          [box.x - hw, by + hh, box.z - hd],
          [box.x - hw, by - hh, box.z + hd],
          [box.x + hw, by - hh, box.z + hd],
          [box.x + hw, by + hh, box.z + hd],
          [box.x - hw, by + hh, box.z + hd],
        ].map(([vx, vy, vz]) => project(vx, vy, vz, cam.yaw, cam.pitch));

        const boxColor = detectionsCount > 0 ? 'rgba(52, 211, 153, 0.72)' : 'rgba(103, 232, 249, 0.35)';
        [
          [0, 1], [1, 2], [2, 3], [3, 0],
          [4, 5], [5, 6], [6, 7], [7, 4],
          [0, 4], [1, 5], [2, 6], [3, 7],
        ].forEach(([i, j]) => drawEdge(bv[i], bv[j], boxColor, detectionsCount > 0 ? 1.4 : 0.9));
      }

      // 4. Depth-sorted 3D Marine Snow & Rising Micro-Bubbles
      const projectedParticles = [];
      for (let i = 0; i < particles.length; i += 1) {
        const pt = particles[i];
        pt.y -= pt.speed;
        if (pt.y < -3.5) pt.y = 3.2;
        const driftX = pt.x + Math.sin(t * 0.6 + pt.phase) * 0.25;
        const pr = project(driftX, pt.y, pt.z, cam.yaw, cam.pitch);
        if (pr) projectedParticles.push({ ...pr, pt });
      }
      projectedParticles.sort((a, b) => b.z - a.z);

      for (let i = 0; i < projectedParticles.length; i += 1) {
        const { sx, sy, z, pt } = projectedParticles[i];
        const radius = Math.max(0.8, (pt.size * 8.0) / z);
        const alpha = Math.max(0.12, Math.min(0.75, 4.0 / z));
        ctx.fillStyle = pt.bubble
          ? `rgba(186, 230, 253, ${alpha.toFixed(2)})`
          : `rgba(45, 212, 191, ${(alpha * 0.7).toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(sx, sy, radius, 0, Math.PI * 2);
        ctx.fill();
      }

      rafId = window.requestAnimationFrame(render);
    };

    rafId = window.requestAnimationFrame(render);
    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
    };
  }, [isScanning, detectionsCount, viewMode]);

  const handlePointerDown = (e) => {
    camRef.current.dragging = true;
    camRef.current.lastX = e.clientX;
    camRef.current.lastY = e.clientY;
  };

  const handlePointerMove = (e) => {
    const cam = camRef.current;
    if (cam.dragging) {
      const dx = e.clientX - cam.lastX;
      const dy = e.clientY - cam.lastY;
      cam.targetYaw += dx * 0.008;
      cam.targetPitch = Math.max(-0.25, Math.min(0.85, cam.targetPitch + dy * 0.006));
      cam.lastX = e.clientX;
      cam.lastY = e.clientY;
    } else if (canvasRef.current && viewMode === 'orbit') {
      const rect = canvasRef.current.getBoundingClientRect();
      const nx = (e.clientX - rect.left) / rect.width - 0.5;
      const ny = (e.clientY - rect.top) / rect.height - 0.5;
      cam.targetPitch = Math.max(-0.1, Math.min(0.7, 0.28 + ny * 0.22));
      cam.targetYaw += nx * 0.002;
    }
  };

  const handlePointerUp = () => {
    camRef.current.dragging = false;
  };

  return (
    <canvas
      ref={canvasRef}
      className="hero-3d-canvas"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerLeave={handlePointerUp}
      aria-label="Interactive 3D underwater AUV perception viewport"
    />
  );
}

export default OceanScene3D;
