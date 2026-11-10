import React from "react";
import {
  Database,
  Undo2,
  Redo2,
  RotateCcw,
  Download,
  FileSpreadsheet,
  FileCode,
  FileText,
  Activity,
  Layers
} from "lucide-react";
import { getExportUrl } from "../api";

interface NavbarProps {
  sessionId: string | null;
  filename: string | null;
  shape: number[] | null;
  rawShape: number[] | null;
  healthScore: number | null;
  healthGrade: string | null;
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
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  onReset,
}) => {
  return (
    <header className="sticky top-0 z-30 flex h-16 w-full items-center justify-between border-b border-slate-200 bg-white/95 px-6 backdrop-blur">
      {/* Brand */}
      <div className="flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-600 text-white shadow-md shadow-blue-500/20">
          <Database className="h-5 w-5" />
        </div>
        <div>
          <div className="flex items-center gap-2">
            <span className="font-bold tracking-tight text-slate-900 text-lg">
              DataPrep Intelligence
            </span>
            <span className="rounded-md bg-blue-50 px-2 py-0.5 text-xs font-semibold text-blue-700">
              v2.0 Full-Stack
            </span>
          </div>
          <p className="text-xs text-slate-500">
            From Raw Data to AI-Ready Data
          </p>
        </div>
      </div>

      {/* Dataset & Session Indicators */}
      {sessionId && (
        <div className="flex items-center gap-4">
          <div className="hidden md:flex items-center gap-2 rounded-lg bg-slate-100 px-3 py-1.5 text-xs text-slate-700">
            <Layers className="h-4 w-4 text-slate-500" />
            <span className="font-medium text-slate-900 truncate max-w-[180px]">
              {filename}
            </span>
            {shape && (
              <span className="rounded bg-white px-1.5 py-0.5 font-mono text-[11px] font-semibold text-slate-600 shadow-sm border border-slate-200">
                {shape[0]} × {shape[1]}
              </span>
            )}
            {rawShape && shape && (rawShape[0] !== shape[0] || rawShape[1] !== shape[1]) && (
              <span className="text-[10px] text-amber-600 font-medium">
                (init: {rawShape[0]}×{rawShape[1]})
              </span>
            )}
          </div>

          {/* Health Score Pill */}
          {healthScore !== null && (
            <div className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 shadow-sm">
              <Activity
                className={`h-4 w-4 ${
                  healthScore >= 75
                    ? "text-emerald-500"
                    : healthScore >= 50
                    ? "text-amber-500"
                    : "text-rose-500"
                }`}
              />
              <span className="text-xs font-medium text-slate-500">Santé:</span>
              <span
                className={`text-xs font-bold ${
                  healthScore >= 75
                    ? "text-emerald-700"
                    : healthScore >= 50
                    ? "text-amber-700"
                    : "text-rose-700"
                }`}
              >
                {healthScore}/100 ({healthGrade})
              </span>
            </div>
          )}

          {/* Undo / Redo / Reset */}
          <div className="flex items-center rounded-lg border border-slate-200 bg-slate-50 p-0.5">
            <button
              onClick={onUndo}
              disabled={!canUndo}
              title="Annuler la dernière action (Undo)"
              className="flex items-center gap-1 rounded-md px-2.5 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-30 hover:bg-white text-slate-700 shadow-sm disabled:shadow-none"
            >
              <Undo2 className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Annuler</span>
            </button>
            <button
              onClick={onRedo}
              disabled={!canRedo}
              title="Rétablir l'action (Redo)"
              className="flex items-center gap-1 rounded-md px-2.5 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-30 hover:bg-white text-slate-700 shadow-sm disabled:shadow-none"
            >
              <Redo2 className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Rétablir</span>
            </button>
            <button
              onClick={onReset}
              title="Réinitialiser au dataset brut d'origine"
              className="flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-rose-600 hover:bg-rose-50 transition"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* Quick Export Downloads */}
          <div className="flex items-center gap-1.5">
            <a
              href={getExportUrl(sessionId, "audit-excel")}
              download
              className="inline-flex items-center gap-1 rounded-lg border border-emerald-300 bg-emerald-50 px-2.5 py-1.5 text-xs font-medium text-emerald-800 hover:bg-emerald-100 transition shadow-sm"
              title="Télécharger le Rapport d’Audit Excel"
            >
              <Download className="h-3.5 w-3.5 text-emerald-600" />
              Audit Excel
            </a>
            <a
              href={getExportUrl(sessionId, "csv")}
              download
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition shadow-sm"
              title="Télécharger CSV nettoyé"
            >
              <Download className="h-3.5 w-3.5 text-blue-600" />
              CSV
            </a>
            <a
              href={getExportUrl(sessionId, "report/pdf")}
              download
              className="inline-flex items-center gap-1 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-700 transition shadow-sm shadow-blue-500/20"
              title="Télécharger le rapport d'exécution PDF complet"
            >
              <FileText className="h-3.5 w-3.5" />
              Rapport PDF
            </a>
          </div>
        </div>
      )}
    </header>
  );
};
