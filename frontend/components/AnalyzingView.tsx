"use client";

import React, { useRef, useState, useEffect } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Points, PointMaterial } from "@react-three/drei";
import * as THREE from "three";
import { motion } from "framer-motion";
import { Loader2, ShieldAlert, Cpu, Sparkles, Orbit } from "lucide-react";

// Procedural particle cloud rotating and pulsing in 3D
function AmbientParticleCloud() {
  const pointsRef = useRef<THREE.Points>(null!);
  const meshRef = useRef<THREE.Mesh>(null!);

  // Generate sphere particles
  const [particlePositions] = useState(() => {
    const count = 1800;
    const positions = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const radius = 1.8 + Math.random() * 0.7;
      const theta = THREE.MathUtils.randFloatSpread(360);
      const phi = THREE.MathUtils.randFloatSpread(360);

      const x = radius * Math.sin(theta) * Math.cos(phi);
      const y = radius * Math.sin(theta) * Math.sin(phi);
      const z = radius * Math.cos(theta);

      positions[i * 3] = x;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = z;
    }
    return positions;
  });

  useFrame((state, delta) => {
    if (pointsRef.current) {
      pointsRef.current.rotation.x += delta * 0.15;
      pointsRef.current.rotation.y += delta * 0.25;
    }
    if (meshRef.current) {
      meshRef.current.rotation.x -= delta * 0.1;
      meshRef.current.rotation.y += delta * 0.12;
      const scale = 1.0 + Math.sin(state.clock.elapsedTime * 2.0) * 0.05;
      meshRef.current.scale.set(scale, scale, scale);
    }
  });

  return (
    <group>
      {/* Inner pulsing wireframe icosahedron */}
      <mesh ref={meshRef}>
        <icosahedronGeometry args={[1.3, 2]} />
        <meshStandardMaterial
          color="#6366f1"
          wireframe
          transparent
          opacity={0.35}
          emissive="#4338ca"
          emissiveIntensity={0.6}
        />
      </mesh>

      {/* Outer ambient particles */}
      <Points ref={pointsRef} positions={particlePositions} stride={3} frustumCulled={false}>
        <PointMaterial
          transparent
          color="#a855f7"
          size={0.035}
          sizeAttenuation={true}
          depthWrite={false}
          blending={THREE.AdditiveBlending}
        />
      </Points>
    </group>
  );
}

interface AnalyzingViewProps {
  fileName?: string;
}

export const AnalyzingView: React.FC<AnalyzingViewProps> = ({ fileName }) => {
  const [mounted, setMounted] = useState(false);
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    setMounted(true);
    const timer = setInterval(() => {
      setElapsed((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, []);

  const steps = [
    { label: "Preprocessing & Adaptive Frame Sampling", desc: "Decodes clip, detects faces & normalizes color spaces" },
    { label: "Multi-Agent Neural Inference", desc: "Running Visual, Temporal, Frequency, Universal, & Audio agents" },
    { label: "LangGraph Bayesian Fusion", desc: "Calibrating probability distributions and anomaly flags" },
  ];

  return (
    <div className="w-full max-w-4xl mx-auto my-12 p-8 rounded-3xl border border-indigo-500/20 bg-zinc-950/80 backdrop-blur-2xl shadow-2xl flex flex-col items-center">
      
      {/* Top Banner */}
      <div className="flex flex-col items-center text-center mb-4">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full border border-indigo-500/30 bg-indigo-500/10 text-indigo-400 text-xs font-semibold mb-3">
          <Loader2 className="w-3.5 h-3.5 animate-spin" />
          <span>INSPECTION IN FLIGHT • {elapsed}s ELAPSED</span>
        </div>
        <h3 className="text-2xl md:text-3xl font-bold text-white tracking-tight">
          Analyzing {fileName ? `"${fileName}"` : "Media File"}
        </h3>
        <p className="text-sm text-zinc-400 mt-1 max-w-md">
          Deep neural pipeline evaluating multi-modal forensic signals. Processing times vary naturally with frame count.
        </p>
      </div>

      {/* 3D Ambient Canvas */}
      <div className="relative w-full h-64 md:h-80 my-4 flex items-center justify-center overflow-hidden rounded-2xl bg-zinc-900/40 border border-zinc-800/60">
        {mounted && (
          <Canvas camera={{ position: [0, 0, 4.2], fov: 50 }}>
            <ambientLight intensity={0.8} />
            <pointLight position={[5, 5, 5]} intensity={1.5} color="#818cf8" />
            <pointLight position={[-5, -5, -5]} intensity={1.0} color="#c084fc" />
            <AmbientParticleCloud />
          </Canvas>
        )}
        <div className="absolute inset-0 pointer-events-none bg-gradient-to-t from-zinc-950/80 via-transparent to-zinc-950/80" />
      </div>

      {/* Step Indicators with Framer Motion */}
      <div className="w-full max-w-xl flex flex-col gap-3 mt-4">
        {steps.map((step, idx) => (
          <motion.div
            key={idx}
            initial={{ opacity: 0, x: -10 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: idx * 0.15 }}
            className="flex items-center gap-3 p-3 rounded-xl border border-zinc-800/80 bg-zinc-900/60"
          >
            <div className="w-7 h-7 rounded-lg bg-indigo-500/10 border border-indigo-500/30 flex items-center justify-center text-indigo-400 shrink-0 font-mono text-xs font-bold">
              {idx + 1}
            </div>
            <div className="flex-1 min-w-0">
              <p className="text-sm font-semibold text-zinc-200">{step.label}</p>
              <p className="text-xs text-zinc-400 truncate">{step.desc}</p>
            </div>
            <div className="w-2.5 h-2.5 rounded-full bg-indigo-500 animate-ping shrink-0" />
          </motion.div>
        ))}
      </div>

      {/* Live Technology Badges */}
      <div className="mt-8 flex flex-wrap items-center justify-center gap-2 text-xs text-zinc-400">
        <span className="flex items-center gap-1.5 px-3 py-1 rounded-lg bg-zinc-900 border border-zinc-800">
          <Cpu className="w-3.5 h-3.5 text-indigo-400" />
          DirectML Accelerated
        </span>
        <span className="flex items-center gap-1.5 px-3 py-1 rounded-lg bg-zinc-900 border border-zinc-800">
          <Orbit className="w-3.5 h-3.5 text-purple-400" />
          Optical Flow & Landmarks
        </span>
        <span className="flex items-center gap-1.5 px-3 py-1 rounded-lg bg-zinc-900 border border-zinc-800">
          <Sparkles className="w-3.5 h-3.5 text-teal-400" />
          2D-DCT Spectral Analysis
        </span>
      </div>

    </div>
  );
};
