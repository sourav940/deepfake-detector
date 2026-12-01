"use client";

import React, { useState, useEffect } from "react";
import { Hero } from "@/components/Hero";
import { Dropzone } from "@/components/Dropzone";
import { AnalyzingView } from "@/components/AnalyzingView";
import { VerdictHero } from "@/components/VerdictHero";
import { AgentCards } from "@/components/AgentCards";
import { Charts } from "@/components/Charts";
import { FlagsList } from "@/components/FlagsList";
import { MetadataAccordion } from "@/components/MetadataAccordion";
import { ErrorView } from "@/components/ErrorView";
import { AnalysisResponse, AnalysisState } from "@/types/analysis";
import { Shield, Activity, Radio, Cpu } from "lucide-react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function Home() {
  const [state, setState] = useState<AnalysisState>("idle");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [analysisResult, setAnalysisResult] = useState<AnalysisResponse | null>(null);
  const [errorData, setErrorData] = useState<Partial<AnalysisResponse> | null>(null);
  const [rawErrorMessage, setRawErrorMessage] = useState<string | null>(null);
  const [systemHealth, setSystemHealth] = useState<{ status: string; device: string } | null>(null);

  // Check backend health on mount
  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data) setSystemHealth(data);
      })
      .catch(() => {
        setSystemHealth(null);
      });
  }, []);

  const handleScrollToUpload = () => {
    const el = document.getElementById("upload-section");
    if (el) {
      el.scrollIntoView({ behavior: "smooth" });
    }
  };

  const handleFileSelect = async (file: File) => {
    setSelectedFile(file);
    setState("analyzing");
    setErrorData(null);
    setRawErrorMessage(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${API_URL}/analyze`, {
        method: "POST",
        body: formData,
      });

      const json = await response.json();

      if (!response.ok || json.verdict === "ERROR") {
        setState("error");
        setErrorData(json);
        setRawErrorMessage(json.error || `HTTP ${response.status}: Failed to analyze`);
        return;
      }

      setAnalysisResult(json as AnalysisResponse);
      setState("result");
    } catch (err: unknown) {
      setState("error");
      const msg = err instanceof Error ? err.message : "Network error connecting to backend service";
      setRawErrorMessage(msg);
      setErrorData({
        verdict: "ERROR",
        error: msg,
        error_stage: "network",
      });
    }
  };

  const handleReset = () => {
    setState("idle");
    setSelectedFile(null);
    setAnalysisResult(null);
    setErrorData(null);
    setRawErrorMessage(null);
    setTimeout(() => {
      handleScrollToUpload();
    }, 100);
  };

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col justify-between">
      
      {/* Top Navbar */}
      <header className="sticky top-0 z-50 w-full border-b border-zinc-800/80 bg-zinc-950/80 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-indigo-600 to-purple-600 flex items-center justify-center text-white shadow-lg shadow-indigo-500/20">
              <Shield className="w-5 h-5" />
            </div>
            <div>
              <span className="font-bold tracking-tight text-white text-base">DEEPFAKE DETECTOR</span>
              <span className="ml-2 px-1.5 py-0.5 rounded text-[10px] font-mono bg-indigo-500/10 text-indigo-400 border border-indigo-500/20">
                v2.0
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {systemHealth ? (
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 text-emerald-400 text-xs font-mono">
                <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
                API ONLINE • {systemHealth.device.toUpperCase()}
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full border border-zinc-700 bg-zinc-900 text-zinc-400 text-xs font-mono">
                <span className="w-2 h-2 rounded-full bg-zinc-500" />
                PORT 8000
              </span>
            )}
          </div>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 w-full flex-1">
        
        {/* Landing Hero (Always visible at top when idle or analyzing) */}
        {state === "idle" && (
          <div className="mb-12">
            <Hero onScrollToUpload={handleScrollToUpload} />
          </div>
        )}

        {/* Dynamic Section depending on State Machine */}
        {state === "idle" && (
          <Dropzone onFileSelect={handleFileSelect} isLoading={false} />
        )}

        {state === "analyzing" && (
          <AnalyzingView fileName={selectedFile?.name} />
        )}

        {state === "result" && analysisResult && (
          <div className="space-y-8 animate-in fade-in duration-500">
            <VerdictHero data={analysisResult} onReset={handleReset} />
            <FlagsList flags={analysisResult.flags} />
            <AgentCards data={analysisResult} />
            <Charts data={analysisResult} />
            <MetadataAccordion
              metadata={analysisResult.agent_metadata}
              pipelineErrors={analysisResult.pipeline_errors}
              timings={analysisResult.timings_s}
            />
          </div>
        )}

        {state === "error" && (
          <ErrorView
            errorData={errorData || undefined}
            rawMessage={rawErrorMessage || undefined}
            onReset={handleReset}
          />
        )}

      </main>

      {/* Footer */}
      <footer className="border-t border-zinc-800/80 bg-zinc-950 py-8 mt-16">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col md:flex-row items-center justify-between gap-4 text-xs text-zinc-500 font-mono">
          <div className="flex items-center gap-4">
            <span>LangGraph Multi-Agent Architecture</span>
            <span>•</span>
            <span>DirectML Accelerated</span>
            <span>•</span>
            <span>FastAPI Backend</span>
          </div>
          <div>
            <span>Autonomous Deepfake Forensic Intelligence</span>
          </div>
        </div>
      </footer>

    </div>
  );
}
