"use client";

import React, { useState, useCallback } from "react";
import { useDropzone, FileRejection } from "react-dropzone";
import { motion, AnimatePresence } from "framer-motion";
import { UploadCloud, Film, Image as ImageIcon, X, AlertTriangle, ArrowRight, CheckCircle2 } from "lucide-react";

const SUPPORTED_EXTENSIONS = [
  ".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv",
  ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"
];

const MAX_SIZE_BYTES = 500 * 1024 * 1024; // 500 MB

interface DropzoneProps {
  onFileSelect: (file: File) => void;
  isLoading: boolean;
}

export const Dropzone: React.FC<DropzoneProps> = ({ onFileSelect, isLoading }) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);

  const validateFile = (file: File): string | null => {
    const ext = "." + file.name.split(".").pop()?.toLowerCase();
    if (!SUPPORTED_EXTENSIONS.includes(ext)) {
      return `Format '${ext}' not supported. Supported: ${SUPPORTED_EXTENSIONS.join(", ")}`;
    }
    if (file.size > MAX_SIZE_BYTES) {
      const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
      return `File size (${sizeMb}MB) exceeds limit of 500MB`;
    }
    return null;
  };

  const onDrop = useCallback((acceptedFiles: File[], rejectedFiles: FileRejection[]) => {
    setValidationError(null);

    if (rejectedFiles && rejectedFiles.length > 0) {
      const rejection = rejectedFiles[0];
      setValidationError(rejection.errors[0]?.message || "File rejected");
      return;
    }

    if (acceptedFiles.length > 0) {
      const file = acceptedFiles[0];
      const error = validateFile(file);
      if (error) {
        setValidationError(error);
        setSelectedFile(null);
      } else {
        setSelectedFile(file);
        setValidationError(null);
      }
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    multiple: false,
    maxSize: MAX_SIZE_BYTES,
    disabled: isLoading,
  });

  const handleClear = (e: React.MouseEvent) => {
    e.stopPropagation();
    setSelectedFile(null);
    setValidationError(null);
  };

  const handleSubmit = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (selectedFile) {
      onFileSelect(selectedFile);
    }
  };

  const formatSize = (bytes: number): string => {
    if (bytes < 1024 * 1024) {
      return `${(bytes / 1024).toFixed(1)} KB`;
    }
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  const isVideo = selectedFile?.name.match(/\.(mp4|avi|mov|mkv|webm|flv)$/i);

  return (
    <div id="upload-section" className="w-full max-w-4xl mx-auto my-10">
      {/* Container with Aceternity glowing border effect */}
      <div className="relative group rounded-3xl p-1 bg-gradient-to-b from-indigo-500/20 via-purple-500/10 to-transparent">
        <div className="relative rounded-[22px] bg-zinc-900/90 border border-zinc-800/80 p-6 md:p-10 backdrop-blur-xl shadow-2xl">
          
          <div className="mb-6 text-center">
            <h2 className="text-2xl font-bold text-white tracking-tight">Upload Media for Inspection</h2>
            <p className="text-sm text-zinc-400 mt-1">
              Supports raw video (up to 500MB) or uncompressed stills. Analyzed locally in private sandbox.
            </p>
          </div>

          {/* Dropzone Area */}
          <div
            {...getRootProps()}
            className={`relative flex flex-col items-center justify-center border-2 border-dashed rounded-2xl p-8 md:p-12 transition-all cursor-pointer select-none ${
              isDragActive
                ? "border-indigo-400 bg-indigo-500/10 scale-[1.01]"
                : selectedFile
                ? "border-emerald-500/50 bg-emerald-950/10 hover:border-emerald-500"
                : "border-zinc-700 bg-zinc-950/50 hover:border-indigo-500/50 hover:bg-zinc-900/50"
            }`}
          >
            <input {...getInputProps()} />

            <AnimatePresence mode="wait">
              {!selectedFile ? (
                <motion.div
                  key="empty-state"
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  className="flex flex-col items-center text-center"
                >
                  <div className="w-16 h-16 rounded-2xl bg-indigo-600/10 border border-indigo-500/30 flex items-center justify-center text-indigo-400 mb-4 group-hover:scale-110 transition-transform">
                    <UploadCloud className="w-8 h-8" />
                  </div>
                  <p className="text-base font-medium text-zinc-200">
                    {isDragActive ? "Release to drop the media file" : "Drag & drop your video or image here"}
                  </p>
                  <p className="text-xs text-zinc-500 mt-2">
                    or click to browse your computer
                  </p>
                  <div className="mt-4 flex flex-wrap items-center justify-center gap-1.5 max-w-md">
                    {SUPPORTED_EXTENSIONS.map((ext) => (
                      <span
                        key={ext}
                        className="px-2 py-0.5 text-[11px] font-mono text-zinc-400 bg-zinc-800/60 rounded-md border border-zinc-700/50"
                      >
                        {ext}
                      </span>
                    ))}
                  </div>
                </motion.div>
              ) : (
                <motion.div
                  key="selected-file"
                  initial={{ opacity: 0, scale: 0.95 }}
                  animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0, scale: 0.95 }}
                  className="w-full max-w-lg flex flex-col items-center"
                  onClick={(e) => e.stopPropagation()}
                >
                  <div className="w-full rounded-xl bg-zinc-800/80 border border-zinc-700 p-4 flex items-center justify-between gap-4 shadow-lg">
                    <div className="flex items-center gap-3 overflow-hidden">
                      <div className="w-12 h-12 rounded-lg bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center text-indigo-400 shrink-0">
                        {isVideo ? <Film className="w-6 h-6" /> : <ImageIcon className="w-6 h-6" />}
                      </div>
                      <div className="min-w-0">
                        <p className="text-sm font-semibold text-white truncate">{selectedFile.name}</p>
                        <p className="text-xs text-zinc-400 mt-0.5">
                          {formatSize(selectedFile.size)} • {isVideo ? "Video Track" : "Static Image"}
                        </p>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={handleClear}
                      className="p-1.5 rounded-lg text-zinc-400 hover:text-white hover:bg-zinc-700 transition-colors"
                      title="Remove file"
                    >
                      <X className="w-5 h-5" />
                    </button>
                  </div>

                  <div className="mt-6 flex items-center gap-3">
                    <button
                      type="button"
                      onClick={handleSubmit}
                      disabled={isLoading}
                      className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-emerald-600 via-teal-600 to-emerald-500 px-7 py-3 text-sm font-semibold text-white shadow-lg shadow-emerald-500/20 hover:shadow-emerald-500/30 hover:scale-[1.02] active:scale-95 transition-all disabled:opacity-50"
                    >
                      <span>Start Deepfake Analysis</span>
                      <ArrowRight className="w-4 h-4" />
                    </button>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* Validation Error Message */}
          <AnimatePresence>
            {validationError && (
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: 10 }}
                className="mt-4 p-4 rounded-xl border border-rose-500/30 bg-rose-950/30 text-rose-300 text-sm flex items-start gap-3"
              >
                <AlertTriangle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold">Validation Error</p>
                  <p className="text-xs text-rose-300/80 mt-0.5">{validationError}</p>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

        </div>
      </div>
    </div>
  );
};
