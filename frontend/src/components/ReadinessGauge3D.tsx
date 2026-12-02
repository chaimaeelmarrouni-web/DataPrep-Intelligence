import React from "react";
import {
  CheckCircle2,
  AlertTriangle,
  Info,
  TrendingUp,
  ArrowRight,
  ShieldCheck,
  FileQuestion,
  Sparkles,
} from "lucide-react";
import { DataReadinessReport } from "../types";

interface ReadinessGauge3DProps {
  report: DataReadinessReport | null;
  initialScore?: number;
  delta?: number;
  onNavigateToTab?: (tabId: string) => void;
}

export const ReadinessGauge3D: React.FC<ReadinessGauge3DProps> = ({
  report,
  initialScore,
  delta,
  onNavigateToTab,
}) => {
  if (!report) {
    return (
      <div className="flex h-56 items-center justify-center rounded-2xl border border-slate-800 bg-slate-900/40 p-6 text-slate-400">
        Chargement de l'audit de préparation aux modèles...
      </div>
    );
  }

  const score = report.overall_score;
  const grade = report.grade;

  // Arc Gauge configuration (SVG radial)
  const radius = 64;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset = circumference - (score / 100) * circumference;

  const scoreColor =
    score >= 85
      ? "text-emerald-400 stroke-emerald-400"
      : score >= 70
      ? "text-cyan-400 stroke-cyan-400"
      : score >= 50
      ? "text-amber-400 stroke-amber-400"
      : "text-rose-400 stroke-rose-400";

  // Documented formulas and explanations from backend DataReadinessEngine
  const PILLAR_METADATA: Record<string, { formula: string; explanation: string }> = {
    completeness: {
      formula: "Score = max(0, 25.0 - min(25.0, missing_pct * 125))",
      explanation:
        "Évalue l'exhaustivité des cellules. Déduit jusqu'à 25 points si des données manquantes subsistent avant l'entraînement.",
    },
    uniqueness: {
      formula: "Score = max(0, 15.0 - min(15.0, duplicate_pct * 150))",
      explanation:
        "Sanctionne la présence de lignes dupliquées strictes pouvant biaiser la représentativité de l'échantillon.",
    },
    distribution: {
      formula: "Score = max(0, 15.0 - (inf_cells * 2.0 + min(10.0, n_outlier_cols * 2.5)))",
      explanation:
        "Pénalise la présence de valeurs infinies (+inf/-inf) et de valeurs aberrantes extrêmes au seuil IQR 3x.",
    },
    feature_quality: {
      formula: "Score = max(0, 15.0 - (n_const * 2.5 + min(7.5, n_collinear_pairs * 2.0)))",
      explanation:
        "Mesure la variance des colonnes et pénalise la multicolinéarité sévère (|r| >= 0.95) entre variables explicatives.",
    },
    type_consistency: {
      formula: "Score = max(0, 15.0 - (min(8.0, n_mixed * 3.0) + min(7.0, n_high_card * 2.5)))",
      explanation:
        "Vérifie l'homogénéité des types. Identifie les identifiants techniques à haute cardinalité (>85% uniques) qui doivent être conservés pour la traçabilité mais exclus des features prédictives pour éviter la mémorisation d'ID.",
    },
    paradigm_readiness: {
      formula: "Score = max(0, 15.0 - (pen_target + pen_na_target + min(5.0, (ratio - 1) * 0.4)))",
      explanation:
        "Évalue la présence d'une cible confirmée (2 pts si en attente de validation), l'absence de NaN sur le label et l'équilibre des classes.",
    },
  };

  return (
    <div className="space-y-6">
      {/* Top Banner: Score Gauge + Formula Overview */}
      <div className="grid grid-cols-1 gap-6 md:grid-cols-12 rounded-3xl border border-slate-800 bg-slate-950/80 p-6 shadow-xl backdrop-blur">
        {/* Gauge Circle Column (4 cols) */}
        <div className="flex flex-col items-center justify-center border-b border-slate-800/80 pb-4 md:border-b-0 md:border-r md:pb-0 md:pr-6 md:col-span-4">
          <div className="relative flex h-40 w-40 items-center justify-center">
            {/* Ambient circle glow */}
            <div
              className={`absolute h-28 w-28 rounded-full blur-xl opacity-30 ${
                score >= 80 ? "bg-emerald-500" : score >= 60 ? "bg-cyan-500" : "bg-amber-500"
              }`}
            />

            <svg className="h-full w-full -rotate-90 transform" viewBox="0 0 160 160">
              {/* Background track */}
              <circle
                cx="80"
                cy="80"
                r={radius}
                className="stroke-slate-800"
                strokeWidth="12"
                fill="transparent"
              />
              {/* Progress arc */}
              <circle
                cx="80"
                cy="80"
                r={radius}
                className={`transition-all duration-1000 ease-out ${scoreColor}`}
                strokeWidth="12"
                strokeDasharray={circumference}
                strokeDashoffset={strokeDashoffset}
                strokeLinecap="round"
                fill="transparent"
              />
            </svg>

            {/* Score in center */}
            <div className="absolute flex flex-col items-center justify-center text-center">
              <span className="font-mono text-3xl font-black tracking-tight text-white">
                {score}
              </span>
              <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                sur 100
              </span>
              <span
                className={`mt-1 rounded-md px-2 py-0.5 text-xs font-bold ${
                  grade === "A"
                    ? "bg-emerald-500/20 text-emerald-300"
                    : grade === "B"
                    ? "bg-cyan-500/20 text-cyan-300"
                    : grade === "C"
                    ? "bg-amber-500/20 text-amber-300"
                    : "bg-rose-500/20 text-rose-300"
                }`}
              >
                Grade {grade}
              </span>
            </div>
          </div>

          <div className="mt-3 flex flex-col items-center text-center max-w-[200px]">
            <span className="rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1 text-[11px] font-bold text-white tracking-wide leading-snug">
              {report.status_label}
            </span>
            {initialScore !== undefined && delta !== undefined && delta !== 0 && (
              <div className="mt-1 flex items-center justify-center gap-1 text-[11px] font-mono">
                <span className="text-slate-400">Initial : {initialScore}</span>
                <span className={`font-bold ${delta > 0 ? "text-emerald-400" : "text-rose-400"}`}>
                  ({delta > 0 ? `+${delta}` : delta} pts)
                </span>
              </div>
            )}
          </div>
        </div>

        {/* 6 Components Breakdown (8 cols) */}
        <div className="flex flex-col justify-between space-y-4 md:col-span-8">
          <div>
            <div className="flex flex-col gap-1 pb-2 border-b border-slate-800">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-white flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-cyan-400 shrink-0" />
                  <span>Les 6 Piliers de Préparation ML</span>
                </h3>
                <span className="text-[10px] font-mono px-2.5 py-0.5 rounded-full bg-slate-900 border border-slate-800 text-cyan-300">
                  Pondération : 100 pts
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Évaluation algorithmique déterministe pré-entraînement Scikit-Learn
              </p>
            </div>

            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
              {Object.entries(report.components).map(([key, comp]) => {
                const pct = comp.percentage;
                const meta = PILLAR_METADATA[key] || {
                  formula: report.formula,
                  explanation: comp.name,
                };
                return (
                  <div
                    key={key}
                    className="group rounded-xl border border-slate-800/80 bg-slate-900/60 p-3 space-y-2 transition hover:border-slate-700 hover:bg-slate-900/90"
                    title={`${comp.name}\n${meta.explanation}\n\nFormule codée : ${meta.formula}`}
                  >
                    {/* Ligne 1 : Nom complet du pilier */}
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="font-semibold text-slate-200 text-xs leading-snug">
                        {comp.name}
                      </span>
                      <Info className="h-3.5 w-3.5 shrink-0 text-slate-400 opacity-60 group-hover:opacity-100 cursor-help" />
                    </div>

                    {/* Ligne 2 : Score obtenu / Score maximal & Pourcentage */}
                    <div className="flex items-baseline justify-between text-xs font-mono">
                      <span className="text-slate-300 font-bold">
                        {comp.score} <span className="text-[11px] font-normal text-slate-400">/ {comp.max_score} pts</span>
                      </span>
                      <span
                        className={`text-[11px] font-bold px-1.5 py-0.2 rounded ${
                          pct >= 85
                            ? "bg-emerald-950/80 text-emerald-300 border border-emerald-800/60"
                            : pct >= 65
                            ? "bg-cyan-950/80 text-cyan-300 border border-cyan-800/60"
                            : pct >= 40
                            ? "bg-amber-950/80 text-amber-300 border border-amber-800/60"
                            : "bg-rose-950/80 text-rose-300 border border-rose-800/60"
                        }`}
                      >
                        {pct}%
                      </span>
                    </div>

                    {/* Ligne 3 : Barre de progression */}
                    <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800/90">
                      <div
                        className={`h-full rounded-full transition-all duration-700 ${
                          pct >= 85
                            ? "bg-emerald-500"
                            : pct >= 65
                            ? "bg-cyan-500"
                            : pct >= 40
                            ? "bg-amber-500"
                            : "bg-rose-500"
                        }`}
                        style={{ width: `${Math.max(5, pct)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="rounded-xl bg-slate-900/80 p-3 text-[11px] text-slate-400 flex items-center justify-between border border-slate-800">
            <span className="font-mono text-cyan-300 truncate">
              {report.formula}
            </span>
            <span className="text-[10px] text-slate-400 ml-2 shrink-0">
              Évaluation déterministe pré-entraînement
            </span>
          </div>
        </div>
      </div>

      {/* Explication Scientifique des Deux Scores */}
      <div className="rounded-2xl border border-indigo-500/20 bg-indigo-950/20 p-4 text-xs space-y-1.5">
        <div className="flex items-center gap-2 text-indigo-300 font-semibold">
          <Info className="h-4 w-4 shrink-0 text-indigo-400" />
          <span>Distinction méthodologique entre Qualité des Données et Préparation ML</span>
        </div>
        <p className="text-slate-300 text-[11px] leading-relaxed">
          Le <strong className="text-emerald-400">Score de Qualité des Données (Header)</strong> atteste de l'hygiène de la table brute (absence de corruption, 0 doublon).
          Le <strong className="text-cyan-300">Score de Préparation ML ({score}/100)</strong> évalue quant à lui la maturité algorithmique selon les 6 piliers codés :
          les déductions actuelles reflètent les exigences pré-entraînement (cible en attente de confirmation explicite, déséquilibre de classe, valeurs extrêmes et présence d'identifiants techniques à exclure de la matrice X).
        </p>
      </div>

      {/* Deductions & Prescriptive Actions Cards */}
      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        {/* Deductions Table */}
        <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-slate-800 pb-2">
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
              <AlertTriangle className="h-4 w-4 text-amber-400" />
              Pénalités appliquées ({report.total_deductions})
            </h4>
            <span className="text-[10px] text-slate-400">Détail des déductions</span>
          </div>

          {report.deductions.length === 0 ? (
            <div className="flex h-36 items-center justify-center text-xs text-emerald-400">
              <CheckCircle2 className="mr-2 h-4 w-4" />
              Aucune pénalité ! Vos données respectent tous les seuils d'excellence.
            </div>
          ) : (
            <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
              {report.deductions.map((d, i) => (
                <div
                  key={i}
                  className="rounded-xl border border-slate-800/80 bg-slate-900/60 p-2.5 text-xs space-y-1"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-amber-300">{d.component}</span>
                    <span className="font-mono font-bold text-rose-400">
                      -{d.penalty} pts
                    </span>
                  </div>
                  <p className="text-slate-300 text-[11px] leading-relaxed">
                    {d.reason}
                  </p>
                  <span className="font-mono text-[9px] text-slate-400 block">
                    Formule : {d.formula}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Prescriptive Improvements */}
        <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-5 space-y-3 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between border-b border-slate-800 pb-2">
              <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
                <ShieldCheck className="h-4 w-4 text-cyan-400" />
                Actions Correctives Recommandées
              </h4>
              <span className="text-[10px] text-slate-400">Pour atteindre 100/100</span>
            </div>

            <div className="mt-3 space-y-2.5">
              {report.prescriptive_actions.map((act, i) => (
                <div
                  key={i}
                  className="flex items-start gap-2.5 rounded-xl border border-cyan-500/20 bg-cyan-950/20 p-2.5 text-xs text-slate-200"
                >
                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-cyan-500/30 text-[10px] font-bold text-cyan-300">
                    {i + 1}
                  </span>
                  <span className="leading-relaxed">{act}</span>
                </div>
              ))}
            </div>
          </div>

          {onNavigateToTab && (
            <button
              onClick={() => onNavigateToTab("cleaning")}
              className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-slate-900 border border-slate-700 py-2.5 px-4 text-xs font-semibold text-slate-200 hover:border-cyan-500/50 hover:bg-slate-800 hover:text-white transition"
            >
              <span>Accéder au Cleaning Studio</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
};

