import React, { useState, useEffect } from "react";
import {
  Cpu,
  CheckCircle2,
  FileCode,
  Download,
  Copy,
  Check,
  Play,
  Layers,
  ArrowRight,
  RefreshCw,
  Sparkles,
  Info,
} from "lucide-react";
import { PipelineRecommendation, PipelineStep } from "../types";
import * as api from "../api";

interface PipelineBuilderLabProps {
  sessionId: string;
  onRefreshSession?: () => Promise<void>;
  showNotification?: (type: "success" | "error", message: string) => void;
}

export const PipelineBuilderLab: React.FC<PipelineBuilderLabProps> = ({
  sessionId,
  onRefreshSession,
  showNotification,
}) => {
  const [pipeline, setPipeline] = useState<PipelineRecommendation | null>(null);
  const [steps, setSteps] = useState<PipelineStep[]>([]);
  const [loading, setLoading] = useState(true);
  const [pythonCode, setPythonCode] = useState<string | null>(null);
  const [loadingCode, setLoadingCode] = useState(false);
  const [copiedCode, setCopiedCode] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!sessionId) return;
    setLoading(true);
    api
      .getPipelineRecommendations(sessionId)
      .then((data) => {
        setPipeline(data);
        setSteps(data.steps);
      })
      .catch((err) => setError(err.message || "Impossible de générer le pipeline recommandé."))
      .finally(() => setLoading(false));
  }, [sessionId]);

  const toggleStep = (stepId: string) => {
    setSteps((prev) =>
      prev.map((s) => (s.step_id === stepId ? { ...s, enabled: !s.enabled } : s))
    );
  };

  const handleFetchCode = async () => {
    if (!sessionId) return;
    setLoadingCode(true);
    try {
      const res = await api.getPipelineCode(sessionId);
      setPythonCode(res.code);
    } catch (err: any) {
      setError(err.message || "Échec de génération du code.");
    } finally {
      setLoadingCode(false);
    }
  };

  const handleCopyCode = () => {
    if (pythonCode) {
      navigator.clipboard.writeText(pythonCode);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 2000);
    }
  };

  const handleDownloadCode = () => {
    if (!pythonCode) return;
    const blob = new Blob([pythonCode], { type: "text/x-python" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "dataprep_pipeline.py";
    a.click();
    URL.revokeObjectURL(url);
  };

  if (loading) {
    return (
      <div className="flex h-72 items-center justify-center text-slate-400">
        <RefreshCw className="mr-3 h-6 w-6 animate-spin text-cyan-400" />
        <span>Génération de la séquence de préparation optimale...</span>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/80 p-6 shadow-xl backdrop-blur flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-tr from-cyan-500 to-blue-600 text-white shadow-md shadow-cyan-500/20">
              <Cpu className="h-5 w-5" />
            </div>
            <h2 className="text-xl font-bold tracking-tight text-white">
              Smart Pipeline Builder
            </h2>
            <span className="rounded-full border border-cyan-500/30 bg-cyan-950/50 px-2.5 py-0.5 text-xs font-semibold text-cyan-300">
              Automatisation Supervisée & Code Scikit-Learn
            </span>
          </div>
          <p className="text-xs text-slate-400">
            Séquence ordonnée d'étapes recommandées selon vos données. Activez, désactivez ou
            exportez le script Python prêt à l'emploi.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={handleFetchCode}
            className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-xs font-bold text-white shadow-lg shadow-cyan-500/20 transition hover:brightness-110 active:scale-[0.98]"
          >
            <FileCode className="h-4 w-4" />
            <span>Générer le Code Python</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/30 p-4 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Recommended Steps DAG List */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4">
        <div className="flex items-center justify-between pb-2 border-b border-slate-800">
          <h3 className="text-sm font-bold text-white flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-cyan-400" />
            Séquence de Préparation Proposée ({steps.length} étapes)
          </h3>
          <span className="text-xs text-slate-400 font-mono">
            {steps.filter((s) => s.enabled).length} actives
          </span>
        </div>

        <div className="space-y-3">
          {steps.map((step, idx) => (
            <div
              key={step.step_id}
              className={`rounded-2xl border p-4.5 transition-all text-xs flex flex-col md:flex-row md:items-center md:justify-between gap-4 ${
                step.enabled
                  ? "border-slate-800 bg-slate-900/60 shadow-sm"
                  : "border-slate-800/40 bg-slate-950/40 opacity-60"
              }`}
            >
              <div className="flex items-start gap-3.5">
                <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-cyan-500/20 text-xs font-bold text-cyan-300 font-mono">
                  {idx + 1}
                </span>
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <span className="font-bold text-sm text-white">{step.title}</span>
                    <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] font-mono text-cyan-300">
                      {step.stage}
                    </span>
                  </div>
                  <p className="text-slate-300 leading-relaxed text-[11px]">{step.description}</p>
                  <span className="text-slate-400 text-[10px] block italic">
                    Justification : {step.justification}
                  </span>
                </div>
              </div>

              <div className="flex items-center gap-3 shrink-0">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={step.enabled}
                    onChange={() => toggleStep(step.step_id)}
                    className="accent-cyan-500 h-4 w-4 rounded"
                  />
                  <span className="text-xs text-slate-300 font-medium">
                    {step.enabled ? "Inclus" : "Exclu"}
                  </span>
                </label>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Python Code Export Modal / Area */}
      {pythonCode && (
        <div className="rounded-3xl border border-cyan-500/30 bg-slate-950/90 p-6 space-y-4 shadow-2xl">
          <div className="flex items-center justify-between pb-2 border-b border-slate-800">
            <div className="flex items-center gap-2">
              <FileCode className="h-5 w-5 text-cyan-400" />
              <h3 className="text-sm font-bold text-white">
                Script Scikit-Learn Python Reproductible (100% Conforme)
              </h3>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={handleCopyCode}
                className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs text-slate-300 hover:text-white transition"
              >
                {copiedCode ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
                <span>{copiedCode ? "Copié !" : "Copier"}</span>
              </button>
              <button
                onClick={handleDownloadCode}
                className="flex items-center gap-1.5 rounded-lg bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500 transition shadow"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Télécharger .py</span>
              </button>
            </div>
          </div>

          <pre className="max-h-96 overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/80 p-4 font-mono text-xs text-cyan-200 leading-relaxed">
            {pythonCode}
          </pre>
        </div>
      )}
    </div>
  );
};

