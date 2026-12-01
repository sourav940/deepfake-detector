"use client";

import React from "react";
import {
  ResponsiveContainer,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
  AreaChart,
  Area,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceArea,
  ReferenceLine,
} from "recharts";
import { AnalysisResponse } from "@/types/analysis";
import { Activity, Clock } from "lucide-react";

interface ChartsProps {
  data: AnalysisResponse;
}

export const Charts: React.FC<ChartsProps> = ({ data }) => {
  const {
    agent_scores = {},
    timeline_timestamps = [],
    timeline_scores = [],
  } = data;

  // Radar Data
  const radarData = [
    { subject: "Visual", score: agent_scores.visual ?? 0.5 },
    { subject: "Temporal", score: agent_scores.temporal ?? 0.5 },
    { subject: "Frequency", score: agent_scores.frequency ?? 0.5 },
    { subject: "Universal", score: agent_scores.universal ?? 0.5 },
    { subject: "Audio Sync", score: agent_scores.audio ?? 0.5 },
  ];

  // Timeline Data
  const timelineData = timeline_timestamps.map((t, idx) => ({
    time: `${t.toFixed(2)}s`,
    timestamp: t,
    score: Number((timeline_scores[idx] ?? 0).toFixed(4)),
  }));

  const hasTimeline = timelineData.length > 0;

  return (
    <div className="w-full my-8 grid grid-cols-1 lg:grid-cols-12 gap-6">
      
      {/* Radar Chart (Agent Multi-Modal Signature) */}
      <div className="lg:col-span-5 rounded-3xl border border-zinc-800 bg-zinc-950/80 p-6 backdrop-blur-xl shadow-2xl flex flex-col justify-between">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <Activity className="w-4 h-4 text-indigo-400" />
            <h3 className="text-lg font-bold text-white tracking-tight">Agent Scores Radar</h3>
          </div>
          <p className="text-xs text-zinc-400 mb-4">
            Multi-modal anomaly profile across all 5 detection channels (0.0 = Real, 1.0 = Fake)
          </p>
        </div>

        <div className="w-full h-72">
          <ResponsiveContainer width="100%" height="100%">
            <RadarChart data={radarData} outerRadius="75%">
              <PolarGrid stroke="#3f3f46" strokeDasharray="3 3" />
              <PolarAngleAxis dataKey="subject" stroke="#a1a1aa" tick={{ fill: "#d4d4d8", fontSize: 12 }} />
              <PolarRadiusAxis
                angle={30}
                domain={[0, 1]}
                stroke="#52525b"
                tick={{ fill: "#71717a", fontSize: 10 }}
              />
              <Radar
                name="Score"
                dataKey="score"
                stroke="#6366f1"
                fill="#6366f1"
                fillOpacity={0.4}
              />
            </RadarChart>
          </ResponsiveContainer>
        </div>

        <div className="mt-2 pt-3 border-t border-zinc-800/80 flex items-center justify-between text-xs font-mono text-zinc-500">
          <span>Center: 0.0 (Authentic)</span>
          <span>Perimeter: 1.0 (Manipulated)</span>
        </div>
      </div>

      {/* Timeline Chart (Temporal Score Trajectory) */}
      <div className="lg:col-span-7 rounded-3xl border border-zinc-800 bg-zinc-950/80 p-6 backdrop-blur-xl shadow-2xl flex flex-col justify-between">
        <div>
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 mb-1">
              <Clock className="w-4 h-4 text-purple-400" />
              <h3 className="text-lg font-bold text-white tracking-tight">Temporal Anomaly Timeline</h3>
            </div>
            <div className="flex items-center gap-3 text-[11px] font-mono">
              <span className="flex items-center gap-1 text-emerald-400">
                <span className="w-2 h-2 rounded-full bg-emerald-500" />
                Real &lt;0.35
              </span>
              <span className="flex items-center gap-1 text-amber-400">
                <span className="w-2 h-2 rounded-full bg-amber-500" />
                0.35-0.65
              </span>
              <span className="flex items-center gap-1 text-rose-400">
                <span className="w-2 h-2 rounded-full bg-rose-500" />
                Fake &gt;0.65
              </span>
            </div>
          </div>
          <p className="text-xs text-zinc-400 mb-4">
            Frame-by-frame anomaly score trajectory across clip duration
          </p>
        </div>

        <div className="w-full h-72">
          {hasTimeline ? (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={timelineData} margin={{ top: 10, right: 20, left: -10, bottom: 0 }}>
                <defs>
                  <linearGradient id="scoreAreaGradient" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#8b5cf6" stopOpacity={0.4} />
                    <stop offset="95%" stopColor="#8b5cf6" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="#27272a" strokeDasharray="3 3" vertical={false} />
                
                {/* Shaded bands for REAL, SUSPICIOUS, FAKE */}
                <ReferenceArea y1={0.0} y2={0.35} fill="#10b981" fillOpacity={0.06} />
                <ReferenceArea y1={0.35} y2={0.65} fill="#f59e0b" fillOpacity={0.06} />
                <ReferenceArea y1={0.65} y2={1.0} fill="#ef4444" fillOpacity={0.08} />

                {/* Threshold Reference Lines */}
                <ReferenceLine
                  y={0.35}
                  stroke="#10b981"
                  strokeDasharray="4 4"
                  strokeWidth={1.5}
                  label={{ value: "Real (0.35)", position: "insideBottomRight", fill: "#10b981", fontSize: 10 }}
                />
                <ReferenceLine
                  y={0.65}
                  stroke="#ef4444"
                  strokeDasharray="4 4"
                  strokeWidth={1.5}
                  label={{ value: "Fake (0.65)", position: "insideTopRight", fill: "#ef4444", fontSize: 10 }}
                />

                <XAxis
                  dataKey="time"
                  stroke="#52525b"
                  tick={{ fill: "#a1a1aa", fontSize: 11 }}
                  tickLine={false}
                />
                <YAxis
                  domain={[0, 1]}
                  ticks={[0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]}
                  stroke="#52525b"
                  tick={{ fill: "#a1a1aa", fontSize: 10 }}
                  tickLine={false}
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const item = payload[0].payload;
                      const s = item.score;
                      const status = s < 0.35 ? "Real" : s > 0.65 ? "Fake" : "Suspicious";
                      const color = s < 0.35 ? "#10b981" : s > 0.65 ? "#ef4444" : "#f59e0b";
                      return (
                        <div className="rounded-xl border border-zinc-700 bg-zinc-900/95 p-3 shadow-xl backdrop-blur-md">
                          <p className="text-xs text-zinc-400 font-mono">Timestamp: {item.time}</p>
                          <p className="text-sm font-bold font-mono mt-0.5" style={{ color }}>
                            Score: {item.score} ({status})
                          </p>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="score"
                  stroke="#8b5cf6"
                  strokeWidth={2.5}
                  fillOpacity={1}
                  fill="url(#scoreAreaGradient)"
                />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-full flex items-center justify-center text-zinc-500 font-mono text-xs">
              No timeline data available for single image input
            </div>
          )}
        </div>

        <div className="mt-2 pt-3 border-t border-zinc-800/80 flex items-center justify-between text-xs font-mono text-zinc-500">
          <span>Frames Sampled: {timelineData.length}</span>
          <span>Adaptive Window Rate</span>
        </div>
      </div>

    </div>
  );
};
