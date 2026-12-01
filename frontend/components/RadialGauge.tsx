"use client";

import React from "react";
import { motion } from "framer-motion";

interface RadialGaugeProps {
  score: number; // 0.0 to 1.0
  size?: number;
}

export const RadialGauge: React.FC<RadialGaugeProps> = ({ score, size = 220 }) => {
  const strokeWidth = 14;
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  // Arc angle: 260 degrees (leaving an opening at the bottom)
  const arcLength = circumference * (260 / 360);
  const gapLength = circumference - arcLength;
  
  // Clamped score between 0 and 1
  const clampedScore = Math.max(0, Math.min(1, score));
  const progressOffset = arcLength * (1 - clampedScore);

  // Determine color based on threshold (real_threshold: 0.35, fake_threshold: 0.65)
  const isReal = clampedScore < 0.35;
  const isFake = clampedScore > 0.65;
  const color = isReal ? "#10b981" : isFake ? "#ef4444" : "#f59e0b";
  const glow = isReal ? "rgba(16, 185, 129, 0.4)" : isFake ? "rgba(239, 68, 68, 0.4)" : "rgba(245, 158, 11, 0.4)";

  // Calculate coordinates for threshold marker ticks on the arc
  const getMarkerCoords = (fraction: number) => {
    // 260 degree arc starts at 140 degrees (down-left) and sweeps clockwise to 40 degrees (down-right)
    const startAngle = 140;
    const angle = (startAngle + fraction * 260) * (Math.PI / 180);
    const cx = size / 2;
    const cy = size / 2;
    const innerR = radius - strokeWidth / 2 - 4;
    const outerR = radius + strokeWidth / 2 + 4;
    return {
      x1: cx + innerR * Math.cos(angle),
      y1: cy + innerR * Math.sin(angle),
      x2: cx + outerR * Math.cos(angle),
      y2: cy + outerR * Math.sin(angle),
      labelX: cx + (outerR + 14) * Math.cos(angle),
      labelY: cy + (outerR + 14) * Math.sin(angle),
    };
  };

  const m35 = getMarkerCoords(0.35);
  const m65 = getMarkerCoords(0.65);

  return (
    <div className="relative flex flex-col items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="overflow-visible">
        <defs>
          <linearGradient id="gaugeTrackGradient" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#27272a" />
            <stop offset="100%" stopColor="#18181b" />
          </linearGradient>
          <filter id="gaugeGlow" x="-20%" y="-20%" width="140%" height="140%">
            <feDropShadow dx="0" dy="0" stdDeviation="6" floodColor={color} floodOpacity="0.6" />
          </filter>
        </defs>

        {/* Background Track */}
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="url(#gaugeTrackGradient)"
          strokeWidth={strokeWidth}
          strokeDasharray={`${arcLength} ${gapLength}`}
          strokeDashoffset={0}
          strokeLinecap="round"
          transform={`rotate(140 ${size / 2} ${size / 2})`}
        />

        {/* 0.35 Threshold Marker */}
        <line
          x1={m35.x1}
          y1={m35.y1}
          x2={m35.x2}
          y2={m35.y2}
          stroke="#10b981"
          strokeWidth="2.5"
          strokeLinecap="round"
        />
        <text
          x={m35.labelX}
          y={m35.labelY}
          fill="#10b981"
          fontSize="9"
          fontWeight="bold"
          textAnchor="middle"
          dominantBaseline="central"
        >
          0.35
        </text>

        {/* 0.65 Threshold Marker */}
        <line
          x1={m65.x1}
          y1={m65.y1}
          x2={m65.x2}
          y2={m65.y2}
          stroke="#ef4444"
          strokeWidth="2.5"
          strokeLinecap="round"
        />
        <text
          x={m65.labelX}
          y={m65.labelY}
          fill="#ef4444"
          fontSize="9"
          fontWeight="bold"
          textAnchor="middle"
          dominantBaseline="central"
        >
          0.65
        </text>

        {/* Animated Score Progress Arc */}
        <motion.circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={color}
          strokeWidth={strokeWidth}
          strokeDasharray={`${arcLength} ${gapLength}`}
          initial={{ strokeDashoffset: arcLength }}
          animate={{ strokeDashoffset: progressOffset }}
          transition={{ duration: 1.2, ease: "easeOut" }}
          strokeLinecap="round"
          filter="url(#gaugeGlow)"
          transform={`rotate(140 ${size / 2} ${size / 2})`}
        />
      </svg>

      {/* Center Readout */}
      <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none mt-2">
        <span className="text-[10px] font-mono tracking-widest text-zinc-500 uppercase">
          Fused Score
        </span>
        <motion.span
          initial={{ opacity: 0, scale: 0.8 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.5, delay: 0.2 }}
          className="text-3xl font-extrabold font-mono tracking-tight"
          style={{ color }}
        >
          {clampedScore.toFixed(4)}
        </motion.span>
        <span className="text-[11px] font-medium text-zinc-400 mt-0.5">
          {isReal ? "Authentic Range" : isFake ? "Manipulated Range" : "Inconclusive"}
        </span>
      </div>
    </div>
  );
};
