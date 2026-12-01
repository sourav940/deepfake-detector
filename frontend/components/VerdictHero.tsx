"use client";

import React from "react";
import { motion } from "framer-motion";
import { RadialGauge } from "./RadialGauge";
import { AnalysisResponse } from "@/types/analysis";
import { ShieldCheck, AlertTriangle, ShieldX, Clock, Film, Video, Music, Layers, Percent } from "lucide-react";

interface VerdictHeroProps {
  data: AnalysisResponse;
  onReset: () => void;
}

export const VerdictHero: React.FC<VerdictHeroProps> = ({ data, onReset }) => {
  const {
    verdict,
    score,
    confidence,
    confidence_level,
    file,
    total_time_s,
    resolution,
    fps,
    duration_s,
    has_audio,
    disagreement_std,
  } = data;

  const isReal = verdict === "REAL";
  const isFake = verdict === "FAKE";
  const isSuspicious = verdict === "SUSPICIOUS";

  const verdictColor = isReal
    ? "text-emerald-400"
    : isFake
    ? "text-rose-400"
    : "text-amber-400";

  const verdictBg = isReal
    ? "bg-emerald-500/10 border-emerald-500/30"
    : isFake
    ? "bg-rose-500/10 border-rose-500/30"
    : "bg-amber-500/10 border-amber-500/30";

  const VerdictIcon = isReal ? ShieldCheck : isFake ? ShieldX : AlertTriangle;

  return (
    <div className="w-full rounded-3xl border border-zinc-800 bg-zinc-950/80 p-6 md:p-10 backdrop-blur-xl shadow-2xl relative overflow-hidden">
      {/* Ambient background glow */}
      <div
        className="absolute top-0 right-1/4 -translate-y-1/2 w-96 h-96 rounded-full blur-3xl opacity-20 pointer-events-none"
        style={{
          background: isReal
            ? "radial-gradient(circle, #10b981 0%, transparent 70%)"
            : isFake
            ? "radial-gradient(circle, #ef4444 0%, transparent 70%)"
            : "radial-gradient(circle, #f59e0b 0%, transparent 70%)",
        }}
      />

      <div className="flex flex-col lg:flex-row items-center justify-between gap-8 relative z-10">
        
        {/* Left Side: Verdict & Confidence */}
        <div className="flex-1 flex flex-col items-center lg:items-start text-center lg:text-left">
          
          <div className="flex items-center gap-3 mb-4">
            <span className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full border text-xs font-bold tracking-wider uppercase ${verdictBg} ${verdictColor}`}>
              <VerdictIcon className="w-4 h-4" />
              FINAL VERDICT
            </span>
            <span className="inline-flex items-center gap-1 px-3 py-1 rounded-full border border-zinc-700 bg-zinc-900 text-zinc-300 text-xs font-mono">
              <Percent className="w-3.5 h-3.5 text-zinc-400" />
              CONFIDENCE: {confidence_level} ({(confidence * 100).toFixed(1)}%)
            </span>
          </div>

          <motion.h2
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            className={`text-5xl md:text-6xl font-black tracking-tight ${verdictColor}`}
          >
            {verdict}
          </motion.h2>

          <p className="text-zinc-400 text-sm md:text-base mt-2 max-w-lg">
            {isReal && "Pipeline evaluated all multi-modal streams and found no statistically significant evidence of synthetic generation."}
            {isFake && "Strong evidence of deepfake manipulation detected across spatial, temporal, or spectral forensic agents."}
            {isSuspicious && "Signals exhibit borderline artifacts or high cross-agent variance, indicating probable manipulation or compression distortion."}
          </p>

          {/* Quick Media Metadata Badges */}
          <div className="mt-6 flex flex-wrap items-center justify-center lg:justify-start gap-2">
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-zinc-800 bg-zinc-900/80 text-xs text-zinc-300 font-mono">
              <Film className="w-3.5 h-3.5 text-indigo-400" />
              {file}
            </span>
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-zinc-800 bg-zinc-900/80 text-xs text-zinc-300 font-mono">
              <Video className="w-3.5 h-3.5 text-purple-400" />
              {resolution} • {fps} FPS • {duration_s}s
            </span>
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-zinc-800 bg-zinc-900/80 text-xs text-zinc-300 font-mono">
              <Music className="w-3.5 h-3.5 text-teal-400" />
              {has_audio ? "Audio Track Detected" : "No Audio"}
            </span>
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-zinc-800 bg-zinc-900/80 text-xs text-zinc-300 font-mono">
              <Clock className="w-3.5 h-3.5 text-amber-400" />
              Time: {total_time_s}s
            </span>
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-zinc-800 bg-zinc-900/80 text-xs text-zinc-300 font-mono">
              <Layers className="w-3.5 h-3.5 text-rose-400" />
              Disagreement σ: {disagreement_std.toFixed(4)}
            </span>
          </div>

          <div className="mt-6">
            <button
              onClick={onReset}
              className="px-4 py-2 rounded-xl border border-zinc-700 bg-zinc-900 text-xs font-semibold text-zinc-300 hover:text-white hover:bg-zinc-800 transition-colors"
            >
              Analyze Another Media File
            </button>
          </div>

        </div>

        {/* Right Side: Radial Score Gauge */}
        <div className="shrink-0 flex flex-col items-center p-4">
          <RadialGauge score={score} size={230} />
        </div>

      </div>
    </div>
  );
};
