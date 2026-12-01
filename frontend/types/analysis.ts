/**
 * frontend/types/analysis.ts
 * ===========================
 * Strongly-typed definitions matching FastAPI / DeepfakePipeline response shapes.
 */

export type Verdict = "REAL" | "SUSPICIOUS" | "FAKE" | "ERROR";
export type ConfidenceLevel = "LOW" | "MEDIUM" | "HIGH";
export type AgentName = "visual" | "temporal" | "frequency" | "audio" | "universal";

export interface VisualAgentMetadata {
  n_frames?: number;
  face_coverage?: number;
  fallback_ratio?: number;
  effnet_mean?: number;
  xcep_mean?: number;
  clip_mean?: number;
  model_agreement?: number;
  effnet_available?: boolean;
  xcep_available?: boolean;
  clip_available?: boolean;
  [key: string]: unknown;
}

export interface TemporalAgentMetadata {
  n_frames?: number;
  valid_frames?: number;
  optical_flow_score?: number;
  landmark_score?: number;
  temporal_diff_score?: number;
  mean_flow_magnitude?: number;
  flow_variance?: number;
  mean_landmark_jitter?: number;
  mean_frame_diff?: number;
  [key: string]: unknown;
}

export interface FrequencyAgentMetadata {
  input_source?: string;
  n_frames_used?: number;
  fft_score?: number;
  cross_channel_score?: number;
  dct_score?: number;
  dct_ratio_mean?: number;
  mean_pearson_rgb?: number;
  dct_mid_ratio?: number;
  dct_high_ratio?: number;
  [key: string]: unknown;
}

export interface UniversalAgentMetadata {
  n_frames?: number;
  clip_score?: number;
  fft_score?: number;
  cnn_score?: number;
  face_ratio?: number;
  cnn_logit_mean?: number;
  cnn_prob_mean?: number;
  cnn_n_crops?: number;
  [key: string]: unknown;
}

export interface AudioAgentMetadata {
  phoneme_viseme_score?: number;
  geometry_score?: number;
  rms_sync_score?: number;
  geometry_coverage?: number;
  n_geo?: number;
  audio_len_s?: number;
  n_frames?: number;
  n_active?: number;
  sync_score?: number;
  lse_c?: number;
  lse_d?: number;
  confidence?: number;
  [key: string]: unknown;
}

export interface AgentMetadataMap {
  visual?: VisualAgentMetadata;
  temporal?: TemporalAgentMetadata;
  frequency?: FrequencyAgentMetadata;
  universal?: UniversalAgentMetadata;
  audio?: AudioAgentMetadata;
  [agent: string]: unknown;
}

export interface AgentScores {
  visual?: number;
  temporal?: number;
  frequency?: number;
  audio?: number;
  universal?: number;
  [key: string]: number | undefined;
}

export interface AgentConfidences {
  visual?: number;
  temporal?: number;
  frequency?: number;
  audio?: number;
  universal?: number;
  [key: string]: number | undefined;
}

export interface EffectiveWeights {
  visual?: number;
  temporal?: number;
  frequency?: number;
  audio?: number;
  universal?: number;
  [key: string]: number | undefined;
}

export interface Timings {
  load?: number;
  preprocess?: number;
  agents?: number;
  [stage: string]: number | undefined;
}

export interface AnalysisResponse {
  verdict: Verdict;
  score: number;
  confidence: number;
  confidence_level: ConfidenceLevel;
  flags: string[];
  agent_scores: AgentScores;
  agent_confidences: AgentConfidences;
  effective_weights: EffectiveWeights;
  active_agents: string[];
  skipped_agents: Record<string, string>;
  weight_profile: string;
  disagreement_std: number;
  timeline_timestamps: number[];
  timeline_scores: number[];
  total_time_s: number;
  file: string;
  fps: number;
  duration_s: number;
  resolution: string;
  has_audio: boolean;
  agent_metadata?: AgentMetadataMap;
  pipeline_errors?: string[];
  timings_s?: Timings;
  error?: string;
  error_stage?: string;
}

export type AnalysisState = "idle" | "uploading" | "analyzing" | "result" | "error";
