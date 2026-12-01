"use client";

import React from "react";
import { motion } from "framer-motion";
import { AnalysisResponse } from "@/types/analysis";
import { Eye, Clock, Radio, Globe, MicOff, Mic, ShieldAlert, CheckCircle2 } from "lucide-react";

interface AgentCardsProps {
  data: AnalysisResponse;
}

interface AgentConfig {
  key: "visual" | "temporal" | "frequency" | "universal" | "audio";
  title: string;
  subtitle: string;
  icon: React.ElementType;
}

const AGENTS: AgentConfig[] = [
  {
    key: "visual",
    title: "Visual Artifacts",
    subtitle: "Spatial CNN & Foundation Ensemble",
    icon: Eye,
  },
  {
    key: "temporal",
    title: "Temporal Consistency",
    subtitle: "Optical Flow & 468 Landmark Jitter",
    icon: Clock,
  },
  {
    key: "frequency",
    title: "Frequency Spectrum",
    subtitle: "FFT & 2D-DCT Cross-Channel Correlation",
    icon: Radio,
  },
  {
    key: "universal",
    title: "Universal Detector",
    subtitle: "CLIP Zero-Shot & Reconstruction Error",
    icon: Globe,
  },
  {
    key: "audio",
    title: "Audio-Visual Sync",
    subtitle: "SyncNet Phoneme-Viseme Alignment",
    icon: Mic,
  },
];

export const AgentCards: React.FC<AgentCardsProps> = ({ data }) => {
  const {
    agent_scores = {},
    agent_confidences = {},
    effective_weights = {},
    active_agents = [],
    skipped_agents = {},
  } = data;

  const getScoreColor = (score: number) => {
    if (score < 0.35) return "text-emerald-400 bg-emerald-500";
    if (score > 0.65) return "text-rose-400 bg-rose-500";
    return "text-amber-400 bg-amber-500";
  };

  return (
    <div className="w-full my-8">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h3 className="text-xl font-bold text-white tracking-tight">Agent Inference Breakdown</h3>
          <p className="text-xs text-zinc-400 mt-0.5">
            5 autonomous agents analyzing independent physical and digital modalities
          </p>
        </div>
        <div className="text-xs font-mono text-zinc-500">
          Active: {active_agents.length} / 5
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5 gap-4">
        {AGENTS.map((agent, index) => {
          const isSkipped = Boolean(skipped_agents[agent.key]);
          const skipReason = skipped_agents[agent.key];
          const rawScore = agent_scores[agent.key];
          const score = typeof rawScore === "number" ? rawScore : 0.5;
          const confidence = agent_confidences[agent.key] ?? 0;
          const weight = effective_weights[agent.key] ?? 0;
          const Icon = isSkipped && agent.key === "audio" ? MicOff : agent.icon;

          const colorClasses = getScoreColor(score);
          const textColor = colorClasses.split(" ")[0];
          const barColor = colorClasses.split(" ")[1];

          return (
            <motion.div
              key={agent.key}
              initial={{ opacity: 0, y: 15 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: index * 0.08 }}
              className={`rounded-2xl p-5 flex flex-col justify-between transition-all ${
                isSkipped
                  ? "border-2 border-dashed border-zinc-800 bg-zinc-950/40 opacity-70"
                  : "border border-zinc-800 bg-zinc-900/70 hover:border-zinc-700 hover:bg-zinc-900/90 shadow-xl"
              }`}
            >
              <div>
                {/* Card Header */}
                <div className="flex items-center justify-between gap-2 mb-3">
                  <div className="flex items-center gap-2">
                    <div
                      className={`w-8 h-8 rounded-lg flex items-center justify-center ${
                        isSkipped
                          ? "bg-zinc-800/60 text-zinc-500"
                          : "bg-indigo-500/10 text-indigo-400 border border-indigo-500/20"
                      }`}
                    >
                      <Icon className="w-4 h-4" />
                    </div>
                    <div>
                      <h4 className="text-sm font-semibold text-white leading-tight">{agent.title}</h4>
                      <p className="text-[10px] text-zinc-400 truncate max-w-[130px]">{agent.subtitle}</p>
                    </div>
                  </div>
                </div>

                {/* Body Content */}
                {isSkipped ? (
                  <div className="my-4 p-3 rounded-xl border border-zinc-800 bg-zinc-900/40 text-center">
                    <span className="inline-block px-2 py-0.5 rounded text-[10px] font-mono font-semibold uppercase bg-zinc-800 text-zinc-400 mb-1">
                      SKIPPED
                    </span>
                    <p className="text-xs text-zinc-400 font-mono mt-1 break-words">
                      {skipReason}
                    </p>
                  </div>
                ) : (
                  <div className="my-3 space-y-3">
                    {/* Score readout */}
                    <div>
                      <div className="flex justify-between items-baseline mb-1">
                        <span className="text-[11px] font-mono text-zinc-400 uppercase">Score</span>
                        <span className={`text-lg font-mono font-bold ${textColor}`}>
                          {score.toFixed(4)}
                        </span>
                      </div>
                      {/* Score Bar */}
                      <div className="w-full h-1.5 rounded-full bg-zinc-800 overflow-hidden">
                        <motion.div
                          className={`h-full ${barColor}`}
                          initial={{ width: 0 }}
                          animate={{ width: `${Math.min(100, Math.max(0, score * 100))}%` }}
                          transition={{ duration: 0.8, ease: "easeOut" }}
                        />
                      </div>
                    </div>

                    {/* Confidence & Weight info */}
                    <div className="pt-2 border-t border-zinc-800/80 grid grid-cols-2 gap-2 text-center">
                      <div className="p-1.5 rounded-lg bg-zinc-950/60 border border-zinc-800/60">
                        <span className="block text-[9px] font-mono text-zinc-500 uppercase">Confidence</span>
                        <span className="text-xs font-mono font-semibold text-zinc-200">
                          {(confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="p-1.5 rounded-lg bg-zinc-950/60 border border-zinc-800/60">
                        <span className="block text-[9px] font-mono text-zinc-500 uppercase">Weight</span>
                        <span className="text-xs font-mono font-semibold text-indigo-300">
                          {(weight * 100).toFixed(1)}%
                        </span>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Status footer pill */}
              <div className="mt-2 pt-2 border-t border-zinc-800/50 flex items-center justify-between text-[11px]">
                <span className="text-zinc-500 font-mono">Agent Status</span>
                <span
                  className={`font-mono text-[10px] font-semibold ${
                    isSkipped ? "text-zinc-500" : "text-emerald-400"
                  }`}
                >
                  {isSkipped ? "INACTIVE" : "FUSED"}
                </span>
              </div>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
};
