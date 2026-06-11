"use client";

import { Area, AreaChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export interface VelocityPoint {
  day: string;
  count: number;
}

/** Turn a trend's `velocitySeries` + `windowStart` into dated chart points. */
export function trendVelocityPoints(windowStart: string, series: number[]): VelocityPoint[] {
  const start = new Date(windowStart);
  return series.map((count, i) => {
    const d = new Date(start);
    d.setDate(d.getDate() + i);
    return { day: `${d.getMonth() + 1}/${d.getDate()}`, count };
  });
}

/** Topic-velocity area chart (§11 dashboard / trends). Daily in-window counts. */
export function VelocityArea({ data, height = 240 }: { data: VelocityPoint[]; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={data} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
        <defs>
          <linearGradient id="velGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#6366f1" stopOpacity={0.5} />
            <stop offset="100%" stopColor="#6366f1" stopOpacity={0.02} />
          </linearGradient>
        </defs>
        <XAxis
          dataKey="day"
          tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
          tickLine={false}
          axisLine={false}
          minTickGap={24}
        />
        <YAxis
          allowDecimals={false}
          width={28}
          tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
          tickLine={false}
          axisLine={false}
        />
        <Tooltip
          contentStyle={{
            background: "var(--card)",
            border: "1px solid var(--border)",
            borderRadius: 8,
            fontSize: 12,
            color: "var(--foreground)",
          }}
        />
        <Area
          type="monotone"
          dataKey="count"
          stroke="#6366f1"
          strokeWidth={2}
          fill="url(#velGrad)"
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}
