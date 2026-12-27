"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { stageLabel, fmtMetric } from "@/lib/format";
import type { AblationStage } from "@/lib/types";

export function AblationChart({
  stages,
  primaryMetric,
  task,
}: {
  stages: AblationStage[];
  primaryMetric: string;
  task: "classification" | "regression";
}) {
  const data = stages.map((s) => ({
    name: stageLabel(s.stage),
    value: Number(s.metrics[primaryMetric] ?? NaN),
    lift: s.lift_vs_previous_primary,
  }));

  return (
    <div style={{ width: "100%", height: 280 }}>
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" />
          <XAxis dataKey="name" tick={{ fill: "var(--muted)", fontSize: 12 }} />
          <YAxis
            tick={{ fill: "var(--muted)", fontSize: 12 }}
            domain={task === "classification" ? [0, 1] : ["auto", "auto"]}
          />
          <Tooltip
            contentStyle={{
              background: "var(--bg-elevated)",
              border: "1px solid var(--line)",
              borderRadius: 12,
              color: "var(--ink)",
            }}
            formatter={(value: number, _name, item) => {
              const lift = (item?.payload as { lift: number | null })?.lift;
              const liftText =
                lift === null || lift === undefined ? "" : ` (lift ${fmtMetric(lift, 4)})`;
              return [`${fmtMetric(value, 4)}${liftText}`, primaryMetric];
            }}
          />
          <Bar dataKey="value" fill="var(--accent)" radius={[8, 8, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
