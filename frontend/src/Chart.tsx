import { useLayoutEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import type { Forecast, WhatIf } from "./api";

const HEIGHT = 360;
const M = { top: 16, right: 18, bottom: 40, left: 40 };

function valueAt(points: { day: number }[], values: number[], day: number) {
  const i = points.findIndex((p) => p.day >= day);
  if (i < 0) return undefined;
  if (points[i].day === day || i === 0) return values[i];
  const [a, b] = [points[i - 1].day, points[i].day];
  return values[i - 1] + ((values[i] - values[i - 1]) * (day - a)) / (b - a);
}

export function RecoveryChart({ forecast, scenario }: { forecast: Forecast; scenario: WhatIf | null }) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(800);
  const [hover, setHover] = useState<number | null>(null);

  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(280, entry.contentRect.width)));
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, []);

  const { trajectory, observations, today, current } = forecast;
  const last = trajectory.at(-1)!.day;
  const x = (day: number) => M.left + (day / last) * (width - M.left - M.right);
  // Start the axis just below the lowest value, so the curves use the full height.
  const lowest = Math.min(...trajectory.map((p) => Math.min(p.low, p.original)), ...observations.map((o) => o.recovery_index));
  const floor = Math.max(0, Math.floor((lowest - 2) / 10) * 10);
  const levels = Array.from({ length: (100 - floor) / 10 + 1 }, (_, i) => floor + i * 10);
  const y = (value: number) => M.top + (1 - (value - floor) / (100 - floor)) * (HEIGHT - M.top - M.bottom);
  const line = (points: [number, number][]) =>
    points.map(([d, v], i) => `${i ? "L" : "M"}${x(d).toFixed(1)},${y(v).toFixed(1)}`).join("");

  const band =
    line(trajectory.map((p) => [p.day, p.high])) +
    line([...trajectory].reverse().map((p) => [p.day, p.low])).replace("M", "L") +
    "Z";
  const step = [1, 2, 5, 7, 14, 28, 56].find((s) => (last / s) * 46 < width - M.left - M.right) ?? 84;
  const ticks = Array.from({ length: Math.floor(last / step) + 1 }, (_, i) => i * step);
  const future = scenario?.trajectory.filter((p) => p.day >= today && p.day <= last) ?? [];

  const pick = (event: PointerEvent<SVGSVGElement>) => {
    const px = event.clientX - event.currentTarget.getBoundingClientRect().left;
    const day = Math.round(((px - M.left) / (width - M.left - M.right)) * last);
    setHover(Math.min(last, Math.max(0, day)));
  };
  const onKey = (event: KeyboardEvent) => {
    const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!move) return;
    event.preventDefault();
    setHover((h) => Math.min(last, Math.max(0, (h ?? today) + move)));
  };

  const at = (key: "original" | "low" | "mid" | "high") =>
    valueAt(trajectory, trajectory.map((p) => p[key]), hover!)?.toFixed(0);
  const reading = observations.find((o) => o.day === hover);
  const scenarioValue =
    scenario && hover !== null && hover >= today
      ? valueAt(scenario.trajectory, scenario.trajectory.map((p) => p.mid), hover)
      : undefined;

  return (
    <figure className="chart">
      <div className="legend">
        <span><i className="key measured" />Measured</span>
        <span><i className="key current" />Current forecast</span>
        <span><i className="key band" />80% range</span>
        <span><i className="key original" />Original forecast</span>
        {scenario && <span><i className="key scenario" />What-if</span>}
      </div>
      <div ref={box} className="plot">
        <svg
          width={width}
          height={HEIGHT}
          role="img"
          tabIndex={0}
          aria-label={`Recovery score by day. Forecast to reach 90 around day ${Math.round(current.days)}. Use the left and right arrow keys to read values.`}
          onPointerMove={pick}
          onPointerDown={pick}
          onPointerLeave={() => setHover(null)}
          onKeyDown={onKey}
          onBlur={() => setHover(null)}
        >
          {levels.map((v) => (
            <g key={v}>
              <line className="grid" x1={M.left} x2={width - M.right} y1={y(v)} y2={y(v)} />
              <text className="tick" x={M.left - 8} y={y(v) + 4} textAnchor="end">{v}</text>
            </g>
          ))}
          {ticks.map((d) => (
            <g key={d}>
              <line className="grid" x1={x(d)} x2={x(d)} y1={M.top} y2={HEIGHT - M.bottom} />
              <text className="tick" x={x(d)} y={HEIGHT - M.bottom + 18} textAnchor="middle">{d}</text>
            </g>
          ))}
          <text className="tick" x={(M.left + width - M.right) / 2} y={HEIGHT - 4} textAnchor="middle">
            Days since the procedure or admission
          </text>
          <path className="area" d={band} />
          <line className="target" x1={M.left} x2={width - M.right} y1={y(90)} y2={y(90)} />
          <text className="target-label" x={M.left + 6} y={y(90) - 6}>Recovered: 90</text>
          <path className="line original" d={line(trajectory.map((p) => [p.day, p.original]))} />
          <path className="line current" d={line(trajectory.map((p) => [p.day, p.mid]))} />
          {future.length > 1 && <path className="line scenario" d={line(future.map((p) => [p.day, p.mid]))} />}
          {observations.map((o) => (
            <circle key={o.day} className="dot" cx={x(o.day)} cy={y(o.recovery_index)} r={5} />
          ))}
          {hover !== null && (
            <line className="crosshair" x1={x(hover)} x2={x(hover)} y1={M.top} y2={HEIGHT - M.bottom} />
          )}
        </svg>
        {hover !== null && (
          <div className="tooltip" style={{ left: x(hover), transform: `translateX(${x(hover) > width / 2 ? "calc(-100% - 12px)" : "12px"})` }}>
            <div>Day {hover}</div>
            {reading && <div><i className="key measured" /><b>{reading.recovery_index}</b> measured</div>}
            <div><i className="key current" /><b>{at("mid")}</b> forecast ({at("low")} to {at("high")})</div>
            {scenarioValue !== undefined && (
              <div><i className="key scenario" /><b>{scenarioValue.toFixed(0)}</b> what-if</div>
            )}
            <div><i className="key original" /><b>{at("original")}</b> original</div>
          </div>
        )}
      </div>
    </figure>
  );
}

export function Drivers({ drivers }: { drivers: Forecast["drivers"] }) {
  const max = Math.max(1, ...drivers.map((d) => Math.abs(d.days)));
  return (
    <ul className="drivers">
      {drivers.map((d) => (
        <li key={d.feature}>
          <span>{d.label}</span>
          <span className="track" aria-hidden="true">
            <i className={d.days > 0 ? "adds" : "cuts"} style={{ width: `${(Math.abs(d.days) / max) * 50}%` }} />
          </span>
          <span className="amount">{d.days > 0 ? "+" : "−"}{Math.abs(d.days).toFixed(1)} days</span>
        </li>
      ))}
    </ul>
  );
}
