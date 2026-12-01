"use client";

import React from "react";
import { Spotlight } from "./Spotlight";
import { motion } from "framer-motion";
import { ShieldCheck, Cpu, Network, ArrowDown, Activity } from "lucide-react";

interface HeroProps {
  onScrollToUpload: () => void;
}

export const Hero: React.FC<HeroProps> = ({ onScrollToUpload }) => {
  return (
    <div className="relative w-full overflow-hidden rounded-3xl border border-zinc-800 bg-zinc-950/70 p-8 md:p-16 backdrop-blur-xl shadow-2xl">
      <Spotlight
        className="-top-40 left-0 md:left-60 md:-top-20 opacity-100"
        fill="#6366f1"
      />
      <div className="relative z-10 mx-auto max-w-5xl text-center flex flex-col items-center">
        {/* Top Badges */}
        <motion.div
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
          className="flex flex-wrap items-center justify-center gap-2 mb-6"
        >
          <span className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/30 bg-indigo-500/10 px-3 py-1 text-xs font-medium text-indigo-400">
            <ShieldCheck className="w-3.5 h-3.5" />
            5-Agent LangGraph Ensemble
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-violet-500/30 bg-violet-500/10 px-3 py-1 text-xs font-medium text-violet-400">
            <Cpu className="w-3.5 h-3.5" />
            DirectML Neural Acceleration
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-400">
            <Activity className="w-3.5 h-3.5" />
            Bayesian Evidence Fusion
          </span>
        </motion.div>

        {/* Main Headline */}
        <motion.h1
          initial={{ opacity: 0, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.1 }}
          className="text-4xl md:text-6xl font-extrabold tracking-tight text-white mb-6 leading-tight"
        >
          Autonomous Deepfake <br className="hidden md:block" />
          <span className="bg-gradient-to-r from-indigo-400 via-purple-400 to-pink-400 bg-clip-text text-transparent">
            Forensic Intelligence
          </span>
        </motion.h1>

        {/* Subtitle */}
        <motion.p
          initial={{ opacity: 0, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.2 }}
          className="max-w-2xl text-base md:text-lg text-zinc-400 mb-8 leading-relaxed"
        >
          Multi-agent deep neural pipeline orchestrated with LangGraph. Fuses spatial artifacts,
          temporal biomechanics, high-frequency spectral signatures, CLIP zero-shot semantics, and
          phoneme-viseme sync into a single calibrated verdict.
        </motion.p>

        {/* CTA Button */}
        <motion.div
          initial={{ opacity: 0, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.4, delay: 0.3 }}
          className="flex flex-col sm:flex-row items-center gap-4"
        >
          <button
            onClick={onScrollToUpload}
            className="group relative inline-flex items-center gap-2 overflow-hidden rounded-xl bg-gradient-to-r from-indigo-600 via-indigo-500 to-purple-600 px-7 py-3.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/25 transition-all hover:scale-[1.02] hover:shadow-indigo-500/40 active:scale-95"
          >
            <span>Analyze Media Now</span>
            <ArrowDown className="w-4 h-4 transition-transform group-hover:translate-y-0.5" />
          </button>
        </motion.div>
      </div>
    </div>
  );
};
