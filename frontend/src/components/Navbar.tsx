import React from "react";
import {
  BrainCircuit,
  Undo2,
  Redo2,
  RotateCcw,
  Download,
  FileSpreadsheet,
  FileText,
  Activity,
  Layers,
  ShieldCheck,
  Target,
  Sparkles,
} from "lucide-react";
import { getExportUrl } from "../api";

interface NavbarProps {
  sessionId: string | null;
  filename: string | null;
  shape: number[] | null;
  rawShape: number[] | null;
  healthScore: number | null;
  healthGrade: string | null;
  targetColumn?: string | null;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  onReset: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  sessionId,
  filename,
  shape,
  rawShape,
  healthScore,
  healthGrade,
  targetColumn,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  onReset,
}) => {
  return (
    <header className="sticky top-0 z-30 flex h-16 w-full items-center justify-between border-b border-slate-800/80 bg-slate-950/90 px-6 backdrop-blur-xl text-white">
      {/* Brand & Futuristic SaaS Logo */}
      <div className="flex items-center gap-3">
        <div className="relative flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-tr from-cyan-500 via-blue-600 to-indigo-600 text-white shadow-lg shadow-cyan-500/25">
          <BrainCircuit className="h-5 w-5" />
          <span className="absolute -top-0.5 -right-0.5 flex h-2 w-2">
            <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-cyan-400 opacity-75" />
            <span className="relative inline-flex h-2 w-2 rounded-full bg-cyan-500" />
          </span>
        </div>
        <div>
          <div className="flex items-center gap-2">
            <span className="font-extrabold tracking-tight text-white text-base sm:text-lg">
              DataPrep <span className="bg-gradient-to-r from-cyan-400 to-blue-400 bg-clip-text text-transparent">Intelligence</span>
            </span>
            <span className="rounded-md border border-cyan-500/30 bg-cyan-950/60 px-1.5 py-0.5 text-[10px] font-mono font-bold text-cyan-300">
              AI-Ready Data Core
            </span>
          </div>
          <p className="text-[11px] text-slate-400 hidden sm:block">
            From Raw Data to AI-Ready Data
          </p>
        </div>
      </div>

      {/* Dataset & Session Indicators HUD */}
      {sessionId && (
        <div className="flex items-center gap-3">
          {/* Active Dataset Shape Pill */}
          <div className="hidden lg:flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/80 px-3 py-1.5 text-xs text-slate-300 shadow-sm backdrop-blur">
            <Layers className="h-3.5 w-3.5 text-cyan-400" />
            <span className="font-mono font-semibold text-white truncate max-w-[140px]">
              {filename}
            </span>
            {shape && (
              <span className="rounded-md bg-slate-950 px-1.5 py-0.5 font-mono text-[10px] font-bold text-cyan-300 border border-slate-800">
                {shape[0]} × {shape[1]}
              </span>
            )}
            {rawShape && shape && (rawShape[0] !== shape[0] || rawShape[1] !== shape[1]) && (
              <span className="text-[9px] text-amber-400 font-mono">
                (brut: {rawShape[0]}×{rawShape[1]})
              </span>
            )}
          </div>

          {/* Active Target Pill */}
          {targetColumn && (
            <div className="hidden md:flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 text-xs">
              <Target className="h-3.5 w-3.5 text-indigo-400" />
              <span className="text-[10px] text-slate-400">Cible :</span>
              <span className="font-mono font-bold text-indigo-300 truncate max-w-[90px]">
                {targetColumn}
              </span>
            </div>
          )}

          {/* Health / Raw Data Quality Score Indicator */}
          {healthScore !== null && (
            <div
              className="group relative flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900/80 px-3 py-1.5 shadow-sm cursor-help transition hover:border-slate-700"
              title="Score de Qualité des Données Brutes (Profilage) : Évalue l'hygiène intrinsèque de la table (complétude, absence de doublons, colonnes non constantes). Formule : 100 - (Pén_NaN + Pén_Doublons + Pén_Constantes + Pén_Outliers)."
            >
              <Activity
                className={`h-4 w-4 shrink-0 ${
                  healthScore >= 75
                    ? "text-emerald-400"
                    : healthScore >= 50
                    ? "text-amber-400"
                    : "text-rose-400"
                }`}
              />
              <span className="text-xs font-medium text-slate-400 hidden sm:inline">Qualité des données :</span>
              <span
                className={`text-xs font-mono font-bold ${
                  healthScore >= 75
                    ? "text-emerald-400"
                    : healthScore >= 50
                    ? "text-amber-400"
                    : "text-rose-400"
                }`}
              >
                {healthScore}/100 ({healthGrade})
              </span>
            </div>
          )}

          {/* Undo / Redo / Reset Control Strip */}
          <div className="flex items-center rounded-xl border border-slate-800 bg-slate-900/80 p-0.5">
            <button
              onClick={onUndo}
              disabled={!canUndo}
              title="Annuler la dernière action (Undo)"
              className="flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-30 hover:bg-slate-800 text-slate-300"
            >
              <Undo2 className="h-3.5 w-3.5" />
              <span className="hidden xl:inline">Annuler</span>
            </button>
            <button
              onClick={onRedo}
              disabled={!canRedo}
              title="Rétablir l'action (Redo)"
              className="flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-30 hover:bg-slate-800 text-slate-300"
            >
              <Redo2 className="h-3.5 w-3.5" />
              <span className="hidden xl:inline">Rétablir</span>
            </button>
            <button
              onClick={onReset}
              title="Réinitialiser au dataset brut d'origine"
              className="flex items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium text-rose-400 hover:bg-rose-950/40 transition"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* Quick Export Downloads */}
          <div className="flex items-center gap-1.5">
            <a
              href={getExportUrl(sessionId, "audit-excel")}
              download
              className="hidden sm:inline-flex items-center gap-1 rounded-xl border border-emerald-500/30 bg-emerald-950/50 px-2.5 py-1.5 text-xs font-semibold text-emerald-300 hover:bg-emerald-900/60 transition shadow-sm"
              title="Télécharger le Rapport d’Audit Excel 6-feuilles"
            >
              <Download className="h-3.5 w-3.5 text-emerald-400" />
              Audit Excel
            </a>
            <a
              href={getExportUrl(sessionId, "report/pdf")}
              download
              className="inline-flex items-center gap-1 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-3 py-1.5 text-xs font-bold text-white hover:brightness-110 transition shadow-md shadow-cyan-500/20"
              title="Télécharger le rapport d'exécution PDF complet"
            >
              <FileText className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Rapport</span> PDF
            </a>
          </div>
        </div>
      )}
    </header>
  );
};
