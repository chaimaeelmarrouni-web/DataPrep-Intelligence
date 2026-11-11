import React, { useState, useEffect } from "react";
import {
  Sparkles,
  AlertTriangle,
  AlertCircle,
  Info,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ArrowRight,
  RefreshCw,
  Copy,
  Check,
} from "lucide-react";
import { SynthesizedDiagnosis } from "../types";
import * as api from "../api";

interface IntelligenceDiagnosticsLabProps {
  sessionId: string;
  onNavigateToTab?: (tabId: string) => void;
}

export const IntelligenceDiagnosticsLab: React.FC<IntelligenceDiagnosticsLabProps> = ({
  sessionId,
  onNavigateToTab,
}) => {
  const [diagnoses, setDiagnoses] = useState<SynthesizedDiagnosis[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [severityFilter, setSeverityFilter] = useState<string>("ALL");

  useEffect(() => {
    if (!sessionId) return;
    setLoading(true);
    api
      .getSynthesizedDiagnostics(sessionId)
      .then((res) => {
        setDiagnoses(res.diagnoses);
        if (res.diagnoses.length > 0) {
          setExpandedId(res.diagnoses[0].id);
        }
      })
      .catch((err) => setError(err.message || "Échec du chargement des diagnostics."))
      .finally(() => setLoading(false));
  }, [sessionId]);

  const toggleExpand = (id: string) => {
    setExpandedId((prev) => (prev === id ? null : id));
  };

  const copyDiagnosis = (diag: SynthesizedDiagnosis) => {
    const text = `DIAGNOSTIC SCIENTIFIQUE [${diag.id}]\nProblème : ${diag.problem}\nPreuve numérique : ${diag.numerical_evidence}\nRaisonnement : ${diag.reasoning}\nSolution : ${diag.proposed_solution}\nJustification : ${diag.scientific_justification}\nImpact : ${diag.expected_impact}\nLimites : ${diag.limitations}`;
    navigator.clipboard.writeText(text);
    setCopiedId(diag.id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const filtered = diagnoses.filter((d) => {
    if (severityFilter === "ALL") return true;
    return d.severity === severityFilter;
  });

  if (loading) {
    return (
      <div className="flex h-72 items-center justify-center text-slate-400">
        <RefreshCw className="mr-3 h-6 w-6 animate-spin text-cyan-400" />
        <span>Synthèse des diagnostics en cours...</span>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/80 p-6 shadow-xl backdrop-blur flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-tr from-cyan-500 to-indigo-600 text-white shadow-md shadow-cyan-500/20">
              <Sparkles className="h-5 w-5" />
            </div>
            <h2 className="text-xl font-bold tracking-tight text-white">
              DataPrep Intelligence Engine
            </h2>
            <span className="rounded-full border border-indigo-500/30 bg-indigo-950/50 px-2.5 py-0.5 text-xs font-semibold text-indigo-300">
              Recommandations Formelles en 8 Volets
            </span>
          </div>
          <p className="text-xs text-slate-400">
            Diagnostics contextualisés et explicables, étayés par des preuves numériques
            et des justifications statistiques pour la soutenance académique.
          </p>
        </div>

        {/* Severity Filter Pills */}
        <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/60 p-1 text-xs">
          {["ALL", "CRITICAL", "WARNING"].map((f) => (
            <button
              key={f}
              onClick={() => setSeverityFilter(f)}
              className={`rounded-lg px-3 py-1 font-semibold transition ${
                severityFilter === f
                  ? "bg-cyan-500/20 text-cyan-300 shadow-sm border border-cyan-500/30"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              {f === "ALL" ? `Tous (${diagnoses.length})` : f}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/30 p-4 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Diagnoses Accordion Cards */}
      <div className="space-y-4">
        {filtered.length === 0 ? (
          <div className="rounded-2xl border border-slate-800 bg-slate-950/60 p-8 text-center text-slate-400 text-xs">
            <CheckCircle2 className="mx-auto h-8 w-8 text-emerald-400 mb-2" />
            Aucun problème identifié dans cette catégorie. Votre dataset est sain !
          </div>
        ) : (
          filtered.map((diag) => {
            const isExpanded = expandedId === diag.id;
            const isCritical = diag.severity === "CRITICAL";

            return (
              <div
                key={diag.id}
                className={`rounded-2xl border transition-all duration-300 ${
                  isExpanded
                    ? "border-cyan-500/40 bg-slate-950/90 shadow-xl"
                    : "border-slate-800 bg-slate-900/60 hover:border-slate-700"
                }`}
              >
                {/* Accordion Summary Row */}
                <div
                  onClick={() => toggleExpand(diag.id)}
                  className="flex cursor-pointer items-center justify-between p-5"
                >
                  <div className="flex items-center gap-3">
                    <div
                      className={`flex h-8 w-8 items-center justify-center rounded-xl ${
                        isCritical
                          ? "bg-rose-500/20 text-rose-400 border border-rose-500/30"
                          : "bg-amber-500/20 text-amber-400 border border-amber-500/30"
                      }`}
                    >
                      {isCritical ? (
                        <AlertCircle className="h-4 w-4" />
                      ) : (
                        <AlertTriangle className="h-4 w-4" />
                      )}
                    </div>
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="font-bold text-sm text-white">{diag.problem}</span>
                        <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] font-mono text-cyan-300 border border-slate-700">
                          {diag.feature}
                        </span>
                      </div>
                      <span className="text-[11px] text-slate-400">{diag.numerical_evidence}</span>
                    </div>
                  </div>

                  <div className="flex items-center gap-3">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        copyDiagnosis(diag);
                      }}
                      title="Copier la fiche de diagnostic complète"
                      className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-400 hover:text-white transition"
                    >
                      {copiedId === diag.id ? (
                        <Check className="h-4 w-4 text-emerald-400" />
                      ) : (
                        <Copy className="h-4 w-4" />
                      )}
                    </button>
                    {isExpanded ? (
                      <ChevronUp className="h-5 w-5 text-slate-400" />
                    ) : (
                      <ChevronDown className="h-5 w-5 text-slate-400" />
                    )}
                  </div>
                </div>

                {/* Expanded 8-Part Diagnostic Content */}
                {isExpanded && (
                  <div className="border-t border-slate-800/80 p-5 space-y-4 text-xs">
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      {/* 1. Reasoning */}
                      <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3.5 space-y-1">
                        <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-400 block">
                          3. Raisonnement Algorithmique
                        </span>
                        <p className="text-slate-300 leading-relaxed">{diag.reasoning}</p>
                      </div>

                      {/* 2. Proposed Solution */}
                      <div className="rounded-xl border border-cyan-500/30 bg-cyan-950/20 p-3.5 space-y-1">
                        <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-300 block">
                          4. Solution Préconisée
                        </span>
                        <p className="text-white font-semibold leading-relaxed">{diag.proposed_solution}</p>
                      </div>

                      {/* 3. Scientific Justification */}
                      <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3.5 space-y-1">
                        <span className="text-[10px] font-bold uppercase tracking-wider text-indigo-400 block">
                          5. Justification Scientifique (Défense Académique)
                        </span>
                        <p className="text-slate-300 leading-relaxed">{diag.scientific_justification}</p>
                      </div>

                      {/* 4. Expected Impact */}
                      <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3.5 space-y-1">
                        <span className="text-[10px] font-bold uppercase tracking-wider text-emerald-400 block">
                          6. Impact Mesurable Attendu
                        </span>
                        <p className="text-emerald-200 leading-relaxed">{diag.expected_impact}</p>
                      </div>
                    </div>

                    {/* Limitations and Alternatives */}
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-1">
                      <div className="rounded-xl border border-slate-800/80 bg-slate-900/30 p-3 text-[11px] text-slate-400">
                        <span className="font-semibold text-amber-300 block mb-1">
                          7. Limites Méthodologiques & Trade-offs :
                        </span>
                        {diag.limitations}
                      </div>

                      <div className="rounded-xl border border-slate-800/80 bg-slate-900/30 p-3 text-[11px] space-y-1.5">
                        <span className="font-semibold text-cyan-300 block">
                          8. Alternatives Envisageables :
                        </span>
                        {diag.alternatives.map((alt, idx) => (
                          <div key={idx} className="flex items-start gap-1.5 text-slate-300">
                            <span className="text-cyan-400 font-bold">•</span>
                            <span>
                              <strong className="text-white">{alt.method} :</strong> {alt.tradeoff}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
