import { useEffect, useRef } from "react";
// A luminous folded filament surface projected in 3D. The diagram illustrates topology.
export default function NeuralField() {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const el = canvas.current!,
      ctx = el.getContext("2d")!;
    let frame = 0,
      last = 0,
      visible = true;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
    function draw(time: number) {
      const w = el.clientWidth,
        h = el.clientHeight,
        dpr = Math.min(devicePixelRatio, 2);
      if (!w || !h) return;
      if (
        el.width !== Math.round(w * dpr) ||
        el.height !== Math.round(h * dpr)
      ) {
        el.width = Math.round(w * dpr);
        el.height = Math.round(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const s = Math.min(w * 0.35, h * 0.43),
        cx = w * 0.55,
        cy = h * 0.51,
        t = reduce.matches ? 0 : time * 0.000055;
      const points: { x: number; y: number; z: number; hue: number }[][] = [];
      for (let j = 0; j < 64; j++) {
        const v = (j / 64) * Math.PI * 2,
          row = [];
        for (let i = 0; i < 152; i++) {
          const u = (i / 152) * Math.PI * 2;
          const rad =
            0.79 +
            0.32 * Math.cos(v) +
            0.13 * Math.sin(3 * u + 0.75 * Math.sin(v) + t) +
            0.055 * Math.cos(5 * u - v);
          const x = rad * Math.cos(u),
            y = rad * Math.sin(u),
            z =
              0.39 * Math.sin(v) +
              0.21 * Math.sin(2 * u + t) +
              0.08 * Math.cos(3 * u - v);
          const b = y * 0.57 - z * 0.82,
            depth = y * 0.82 + z * 0.57;
          const px = x * 0.9 - b * 0.435,
            py = x * 0.435 + b * 0.9;
          const hue =
            185 + 94 * (0.5 + 0.5 * Math.sin(u + 0.6)) + 8 * Math.sin(v);
          row.push({ x: cx + px * s, y: cy + py * s, z: depth, hue });
        }
        points.push(row);
      }
      // Longitudinal filaments, cross links and point samples describe the surface.
      for (let j = 0; j < 64; j++)
        for (let i = 0; i < 152; i++) {
          const p = points[j][i],
            q = points[j][(i + 1) % 152],
            light = (p.z + 1.6) / 3;
          if (j % 2 === 0) {
            ctx.beginPath();
            ctx.strokeStyle =
              "hsla(" + p.hue + ",96%,65%," + (0.17 + light * 0.5) + ")";
            ctx.lineWidth = 0.55;
            ctx.moveTo(p.x, p.y);
            ctx.lineTo(q.x, q.y);
            ctx.stroke();
          }
          if (i % 4 === 0 && j % 2 === 0) {
            const r = points[(j + 2) % 64][i];
            ctx.beginPath();
            ctx.strokeStyle = "hsla(" + p.hue + ",90%,65%,.12)";
            ctx.moveTo(p.x, p.y);
            ctx.lineTo(r.x, r.y);
            ctx.stroke();
          }
          ctx.fillStyle =
            "hsla(" +
            p.hue +
            ",100%," +
            (57 + light * 20) +
            "%," +
            (0.37 + light * 0.64) +
            ")";
          const radius = 0.45 + light * 0.75;
          ctx.fillRect(p.x, p.y, radius, radius);
        }
      for (let k = 0; k < 90; k++) {
        const x = ((((Math.sin(k * 382.49) * 19341) % 1) + 1) % 1) * w,
          y = ((((Math.cos(k * 84.32) * 7428) % 1) + 1) % 1) * h;
        ctx.fillStyle = k % 4 ? "#8184be50" : "#a8a1ee8a";
        ctx.fillRect(x, y, k % 4 ? 1 : 1.6, k % 4 ? 1 : 1.6);
      }
    }
    function tick(t: number) {
      if (visible && t - last > 95) {
        draw(t);
        last = t;
      }
      if (!reduce.matches) frame = requestAnimationFrame(tick);
    }
    const ob = new ResizeObserver(() => draw(0));
    ob.observe(el);
    const io = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
    });
    io.observe(el);
    const restart = () => {
      cancelAnimationFrame(frame);
      draw(0);
      frame = requestAnimationFrame(tick);
    };
    restart();
    reduce.addEventListener("change", restart);
    return () => {
      cancelAnimationFrame(frame);
      ob.disconnect();
      io.disconnect();
      reduce.removeEventListener("change", restart);
    };
  }, []);
  return (
    <div
      className="neural-field"
      aria-label="Illustrated three-dimensional neural network topology"
      role="img"
    >
      <canvas ref={canvas} />
      <span className="field-caption">
        FIG. 01 <i /> NEURAL MANIFOLD
      </span>
    </div>
  );
}
