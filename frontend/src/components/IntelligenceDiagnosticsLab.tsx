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
  ShieldCheck,
  Compass,
  Sliders,
  Scale,
  BrainCircuit,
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
        setDiagnoses(res.diagnoses || []);
        if (res.diagnoses && res.diagnoses.length > 0) {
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
    const text = `DIAGNOSTIC SCIENTIFIQUE [Axe ${diag.axis_number || "?"}/8 - ${diag.id}]
Statut : ${diag.severity}
Problème : ${diag.problem}
Preuve numérique : ${diag.numerical_evidence}
Raisonnement : ${diag.reasoning}
Solution recommandée : ${diag.proposed_solution}
Justification scientifique : ${diag.scientific_justification}
Impact attendu : ${diag.expected_impact}
Limites : ${diag.limitations}
Alternatives : ${diag.alternatives?.map((a) => `${a.method} (${a.tradeoff})`).join(", ") || "Aucune"}`;
    navigator.clipboard.writeText(text);
    setCopiedId(diag.id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const filtered = diagnoses.filter((d) => {
    if (severityFilter === "ALL") return true;
    return d.severity === severityFilter;
  });

  const getSeverityBadge = (severity: string) => {
    switch (severity) {
      case "CRITICAL":
        return {
          bg: "bg-rose-500/20 text-rose-300 border-rose-500/40",
          icon: <AlertCircle className="h-4 w-4 text-rose-400" />,
          label: "CRITIQUE",
        };
      case "WARNING":
        return {
          bg: "bg-amber-500/20 text-amber-300 border-amber-500/40",
          icon: <AlertTriangle className="h-4 w-4 text-amber-400" />,
          label: "AVERTISSEMENT",
        };
      case "INFO":
        return {
          bg: "bg-blue-500/20 text-blue-300 border-blue-500/40",
          icon: <Info className="h-4 w-4 text-blue-400" />,
          label: "INFORMATION",
        };
      case "CONFORME":
      default:
        return {
          bg: "bg-emerald-500/20 text-emerald-300 border-emerald-500/40",
          icon: <CheckCircle2 className="h-4 w-4 text-emerald-400" />,
          label: "CONFORME",
        };
    }
  };

  if (loading) {
    return (
      <div className="flex h-72 items-center justify-center text-slate-400">
        <RefreshCw className="mr-3 h-6 w-6 animate-spin text-cyan-400" />
        <span>Synthèse des 8 axes de diagnostic en cours...</span>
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
              <BrainCircuit className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
                <span>Diagnostic Décisionnel</span>
                <span className="rounded-full border border-cyan-500/30 bg-cyan-950/50 px-2.5 py-0.5 text-xs font-semibold text-cyan-300">
                  Exactement 8 Axes Scientifiques
                </span>
              </h2>
            </div>
          </div>
          <p className="text-xs text-slate-400 max-w-2xl">
            Audit décisionnel exhaustif généré à partir des données réelles du dataset, structuré en 8 volets formels pour la soutenance académique et l'ingénierie de production.
          </p>
        </div>

        {/* Severity Filter Pills */}
        <div className="flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900/60 p-1 text-xs">
          {[
            { id: "ALL", label: `Tous (8)` },
            { id: "CRITICAL", label: "Critique" },
            { id: "WARNING", label: "Alerte" },
            { id: "CONFORME", label: "Conforme" },
          ].map((f) => (
            <button
              key={f.id}
              onClick={() => setSeverityFilter(f.id)}
              className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                severityFilter === f.id
                  ? "bg-cyan-500/20 text-cyan-300 shadow-sm border border-cyan-500/30"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              {f.label}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/30 p-4 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* 8 Axes Diagnoses Cards */}
      <div className="space-y-4">
        {filtered.length === 0 ? (
          <div className="rounded-2xl border border-slate-800 bg-slate-950/60 p-8 text-center text-slate-400 text-xs">
            <CheckCircle2 className="mx-auto h-8 w-8 text-emerald-400 mb-2" />
            Aucun diagnostic ne correspond au filtre sélectionné.
          </div>
        ) : (
          filtered.map((diag, idx) => {
            const isExpanded = expandedId === diag.id;
            const badge = getSeverityBadge(diag.severity);
            const axisNum = diag.axis_number || idx + 1;

            return (
              <div
                key={diag.id}
                className={`rounded-2xl border transition-all duration-300 ${
                  isExpanded
                    ? "border-cyan-500/40 bg-slate-950/90 shadow-xl shadow-cyan-950/20"
                    : "border-slate-800/80 bg-slate-900/60 hover:border-slate-700"
                }`}
              >
                {/* Accordion Summary Header Row */}
                <div
                  onClick={() => toggleExpand(diag.id)}
                  className="flex cursor-pointer items-center justify-between p-5 select-none"
                >
                  <div className="flex items-center gap-3.5 min-w-0">
                    {/* Axis Number Badge */}
                    <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-slate-800/90 border border-slate-700 font-mono font-black text-sm text-cyan-300 shadow-inner">
                      {axisNum}
                    </div>

                    <div className="min-w-0 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-bold text-sm text-white">
                          {diag.title || `Axe ${axisNum} : ${diag.category}`}
                        </span>
                        <span
                          className={`flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-bold tracking-wide uppercase ${badge.bg}`}
                        >
                          {badge.icon}
                          <span>{badge.label}</span>
                        </span>
                        <span className="rounded bg-slate-800/90 px-2 py-0.5 text-[10px] font-mono text-slate-300 border border-slate-700">
                          {diag.feature}
                        </span>
                      </div>
                      <p className="text-xs text-slate-300 line-clamp-1">{diag.problem}</p>
                    </div>
                  </div>

                  <div className="flex items-center gap-2 shrink-0 ml-3">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        copyDiagnosis(diag);
                      }}
                      title="Copier la fiche académique de ce diagnostic"
                      className="rounded-lg border border-slate-800 bg-slate-900 p-2 text-slate-400 hover:text-white transition"
                    >
                      {copiedId === diag.id ? (
                        <Check className="h-4 w-4 text-emerald-400" />
                      ) : (
                        <Copy className="h-4 w-4" />
                      )}
                    </button>
                    <div className="p-1 text-slate-400">
                      {isExpanded ? (
                        <ChevronUp className="h-5 w-5" />
                      ) : (
                        <ChevronDown className="h-5 w-5" />
                      )}
                    </div>
                  </div>
                </div>

                {/* Expanded Formal Scientific Content (8 parts) */}
                {isExpanded && (
                  <div className="border-t border-slate-800/80 p-5 space-y-4 text-xs">
                    {/* Numerical Evidence Banner */}
                    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5 flex items-start gap-3">
                      <div className="rounded-lg bg-cyan-950/80 p-1.5 border border-cyan-800/50 text-cyan-400 shrink-0">
                        <Sparkles className="h-4 w-4" />
                      </div>
                      <div className="space-y-0.5">
                        <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-400">
                          2. Preuve Numérique Empirique
                        </span>
                        <p className="text-slate-200 font-mono text-xs">{diag.numerical_evidence}</p>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      {/* Reasoning */}
                      <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3.5 space-y-1">
                        <span className="text-[10px] font-bold uppercase tracking-wider text-indigo-400 block">
                          3. Raisonnement Algorithmique & Déduction
                        </span>
                        <p className="text-slate-300 leading-relaxed">{diag.reasoning}</p>
                      </div>

                      {/* Proposed Solution */}
                      <div className="rounded-xl border border-cyan-500/30 bg-cyan-950/20 p-3.5 space-y-1">
                        <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-300 block">
                          4. Solution Préconisée
                        </span>
                        <p className="text-white font-semibold leading-relaxed">{diag.proposed_solution}</p>
                      </div>

                      {/* Scientific Justification */}
                      <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3.5 space-y-1">
                        <span className="text-[10px] font-bold uppercase tracking-wider text-purple-400 block">
                          5. Justification Mathématique (Défense Académique)
                        </span>
                        <p className="text-slate-300 leading-relaxed">{diag.scientific_justification}</p>
                      </div>

                      {/* Expected Impact */}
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
                        {diag.alternatives && diag.alternatives.length > 0 ? (
                          diag.alternatives.map((alt, aIdx) => (
                            <div key={aIdx} className="flex items-start gap-1.5 text-slate-300">
                              <span className="text-cyan-400 font-bold">•</span>
                              <span>
                                <strong className="text-white">{alt.method} :</strong> {alt.tradeoff}
                              </span>
                            </div>
                          ))
                        ) : (
                          <span className="text-slate-500 italic">Aucune alternative nécessaire pour cette configuration conforme.</span>
                        )}
                      </div>
                    </div>

                    {/* Action Shortcut Button */}
                    {diag.action_tab && onNavigateToTab && (
                      <div className="pt-2 flex justify-end">
                        <button
                          onClick={() => onNavigateToTab(diag.action_tab!)}
                          className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-600 px-4 py-2 text-xs font-bold text-white hover:opacity-95 transition shadow-md shadow-cyan-500/20"
                        >
                          <span>Accéder à l'action recommandée</span>
                          <ArrowRight className="h-4 w-4" />
                        </button>
                      </div>
                    )}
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
