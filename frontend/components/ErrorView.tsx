"use client";

import React from "react";
import { motion } from "framer-motion";
import { ShieldAlert, RefreshCw, AlertTriangle } from "lucide-react";
import { AnalysisResponse } from "@/types/analysis";

interface ErrorViewProps {
  errorData?: Partial<AnalysisResponse>;
  rawMessage?: string;
  onReset: () => void;
}

export const ErrorView: React.FC<ErrorViewProps> = ({ errorData, rawMessage, onReset }) => {
  const errorMessage =
    errorData?.error || rawMessage || "An unexpected error occurred during deepfake analysis.";
  const errorStage = errorData?.error_stage || "pipeline";
  const flags = errorData?.flags || [];

  return (
    <div className="w-full max-w-3xl mx-auto my-12 p-8 rounded-3xl border border-rose-500/40 bg-zinc-950/90 backdrop-blur-2xl shadow-2xl flex flex-col items-center text-center">
      <div className="w-16 h-16 rounded-2xl bg-rose-500/10 border border-rose-500/30 flex items-center justify-center text-rose-400 mb-4 shadow-lg shadow-rose-500/10">
        <ShieldAlert className="w-8 h-8" />
      </div>

      <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full border border-rose-500/30 bg-rose-500/10 text-rose-400 text-xs font-mono font-bold uppercase mb-3">
        <AlertTriangle className="w-3.5 h-3.5" />
        ERROR OCCURRED IN STAGE: {errorStage}
      </div>

      <h3 className="text-2xl md:text-3xl font-extrabold text-white tracking-tight mb-2">
        Analysis Pipeline Halted
      </h3>

      <p className="text-sm text-zinc-400 max-w-lg mb-6">
        The backend engine was unable to complete inspection for this input. Review the error diagnostic below.
      </p>

      {/* Error Message Box */}
      <div className="w-full p-4 rounded-xl border border-rose-500/20 bg-rose-950/30 text-rose-200 text-xs font-mono text-left break-words mb-6">
        <span className="text-rose-400 font-bold block mb-1">Diagnostic Detail:</span>
        {errorMessage}
      </div>

      {flags.length > 0 && (
        <div className="w-full flex flex-wrap gap-2 justify-center mb-6">
          {flags.map((f, i) => (
            <span
              key={i}
              className="px-2.5 py-1 rounded-lg border border-rose-500/20 bg-zinc-900 text-rose-300 text-xs font-mono"
            >
              {f}
            </span>
          ))}
        </div>
      )}

      <button
        onClick={onReset}
        className="inline-flex items-center gap-2 rounded-xl bg-zinc-800 hover:bg-zinc-700 text-white px-6 py-3 text-sm font-semibold transition-all hover:scale-[1.02] active:scale-95 border border-zinc-700"
      >
        <RefreshCw className="w-4 h-4" />
        <span>Try Another Media File</span>
      </button>
    </div>
  );
};
