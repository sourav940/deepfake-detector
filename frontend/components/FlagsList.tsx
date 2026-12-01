"use client";

import React from "react";
import { motion } from "framer-motion";
import { Flag, Info, AlertTriangle, ShieldCheck } from "lucide-react";

interface FlagsListProps {
  flags: string[];
}

export const FlagsList: React.FC<FlagsListProps> = ({ flags }) => {
  if (!flags || flags.length === 0) {
    return (
      <div className="w-full my-6 p-4 rounded-2xl border border-zinc-800 bg-zinc-950/60 flex items-center gap-3">
        <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
        <span className="text-xs text-zinc-400 font-mono">
          No anomaly flags triggered across all active inspection agents.
        </span>
      </div>
    );
  }

  return (
    <div className="w-full my-6">
      <div className="flex items-center gap-2 mb-3">
        <Flag className="w-4 h-4 text-indigo-400" />
        <h4 className="text-sm font-bold text-white tracking-tight uppercase">
          Forensic Signal Flags ({flags.length})
        </h4>
      </div>

      <div className="flex flex-wrap gap-2">
        {flags.map((flag, index) => {
          const isWarning =
            flag.includes("anomaly") || flag.includes("fake") || flag.includes("jitter") || flag.includes("error");
          const isSkip = flag.includes("skipped");

          return (
            <motion.div
              key={flag + index}
              initial={{ opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ delay: index * 0.05 }}
              className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-xl border text-xs font-mono transition-all ${
                isWarning
                  ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
                  : isSkip
                  ? "border-zinc-700 bg-zinc-800/80 text-zinc-300"
                  : "border-indigo-500/30 bg-indigo-500/10 text-indigo-300"
              }`}
            >
              {isWarning ? (
                <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
              ) : (
                <Info className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
              )}
              <span>{flag}</span>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
};
