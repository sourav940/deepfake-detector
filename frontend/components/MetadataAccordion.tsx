"use client";

import React, { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { ChevronDown, Code2, Cpu, AlertCircle, Clock } from "lucide-react";
import { AgentMetadataMap, Timings } from "@/types/analysis";

interface MetadataAccordionProps {
  metadata?: AgentMetadataMap;
  pipelineErrors?: string[];
  timings?: Timings;
}

export const MetadataAccordion: React.FC<MetadataAccordionProps> = ({
  metadata = {},
  pipelineErrors = [],
  timings = {},
}) => {
  const [openSections, setOpenSections] = useState<Record<string, boolean>>({
    visual: false,
    temporal: false,
    frequency: false,
    universal: false,
    audio: false,
    timings: false,
    errors: pipelineErrors.length > 0,
  });

  const toggle = (key: string) => {
    setOpenSections((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const agentKeys = ["visual", "temporal", "frequency", "universal", "audio"] as const;

  return (
    <div className="w-full my-8 rounded-3xl border border-zinc-800 bg-zinc-950/80 p-6 md:p-8 backdrop-blur-xl shadow-2xl">
      <div className="flex items-center gap-2 mb-2">
        <Code2 className="w-4 h-4 text-indigo-400" />
        <h3 className="text-lg font-bold text-white tracking-tight">Technical Forensics & Metadata</h3>
      </div>
      <p className="text-xs text-zinc-400 mb-6">
        Detailed sensor metrics, sub-signal activations, and stage execution latencies
      </p>

      {/* Pipeline Errors if non-empty */}
      {pipelineErrors.length > 0 && (
        <div className="mb-4 rounded-2xl border border-rose-500/40 bg-rose-950/20 p-4">
          <div className="flex items-center gap-2 text-rose-400 text-sm font-bold mb-2">
            <AlertCircle className="w-4 h-4" />
            <span>Pipeline Warnings & Errors ({pipelineErrors.length})</span>
          </div>
          <ul className="space-y-1 text-xs font-mono text-rose-300">
            {pipelineErrors.map((err, i) => (
              <li key={i} className="list-disc list-inside">
                {err}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Stage Timings */}
      <div className="mb-4 rounded-2xl border border-zinc-800 bg-zinc-900/40 overflow-hidden">
        <button
          onClick={() => toggle("timings")}
          className="w-full flex items-center justify-between p-4 text-left hover:bg-zinc-800/40 transition-colors"
        >
          <div className="flex items-center gap-2 text-sm font-semibold text-zinc-200">
            <Clock className="w-4 h-4 text-amber-400" />
            <span>Stage Execution Timings (Seconds)</span>
          </div>
          <ChevronDown
            className={`w-4 h-4 text-zinc-400 transition-transform duration-200 ${
              openSections.timings ? "rotate-180" : ""
            }`}
          />
        </button>

        <AnimatePresence>
          {openSections.timings && (
            <motion.div
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: "auto", opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              className="p-4 pt-0 border-t border-zinc-800/60"
            >
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3 text-xs font-mono">
                {Object.entries(timings).map(([stage, seconds]) => (
                  <div key={stage} className="p-2.5 rounded-xl bg-zinc-950 border border-zinc-800">
                    <span className="text-zinc-500 uppercase text-[10px] block">{stage}</span>
                    <span className="text-amber-300 font-bold text-sm">
                      {typeof seconds === "number" ? `${seconds.toFixed(3)}s` : "N/A"}
                    </span>
                  </div>
                ))}
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* Per-Agent Metadata Accordions */}
      <div className="space-y-3">
        {agentKeys.map((agentKey) => {
          const agentData = metadata[agentKey];
          if (!agentData) return null;

          const isOpen = openSections[agentKey];

          return (
            <div key={agentKey} className="rounded-2xl border border-zinc-800 bg-zinc-900/40 overflow-hidden">
              <button
                onClick={() => toggle(agentKey)}
                className="w-full flex items-center justify-between p-4 text-left hover:bg-zinc-800/40 transition-colors"
              >
                <div className="flex items-center gap-2 text-sm font-semibold text-zinc-200 capitalize">
                  <Cpu className="w-4 h-4 text-indigo-400" />
                  <span>{agentKey} Agent Internal State</span>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-xs font-mono text-zinc-500">
                    {Object.keys(agentData).length} parameters
                  </span>
                  <ChevronDown
                    className={`w-4 h-4 text-zinc-400 transition-transform duration-200 ${
                      isOpen ? "rotate-180" : ""
                    }`}
                  />
                </div>
              </button>

              <AnimatePresence>
                {isOpen && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: "auto", opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    className="p-4 pt-0 border-t border-zinc-800/60"
                  >
                    <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2 text-xs font-mono">
                      {Object.entries(agentData).map(([k, v]) => (
                        <div key={k} className="p-2 rounded-lg bg-zinc-950 border border-zinc-800/80 flex justify-between items-center">
                          <span className="text-zinc-400 text-[11px] truncate max-w-[150px]">{k}</span>
                          <span className="text-zinc-200 font-semibold">
                            {typeof v === "number" ? v.toFixed(4) : String(v)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          );
        })}
      </div>

    </div>
  );
};
