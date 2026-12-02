import React, { useState } from "react";
import {
  Layers,
  Cpu,
  BrainCircuit,
  Sparkles,
  Activity,
  ShieldCheck,
  Zap,
  TrendingUp,
} from "lucide-react";

interface DataTensorCenterpieceProps {
  nRows: number;
  nCols: number;
  healthScore: number;
  healthGrade: string;
  paradigm: string | null;
  targetColumn: string | null;
  recommendedTarget?: string | null;
  isTargetConfirmed?: boolean;
  operationsCount: number;
  hasSplit?: boolean;
  leakageStatus?: string | null;
  onExploreDiagnostics?: () => void;
  onOpenPipeline?: () => void;
  onConfirmTarget?: (target: string) => void;
}

export const DataTensorCenterpiece: React.FC<DataTensorCenterpieceProps> = ({
  nRows,
  nCols,
  healthScore,
  healthGrade,
  paradigm,
  targetColumn,
  recommendedTarget,
  isTargetConfirmed = false,
  operationsCount,
  hasSplit = false,
  leakageStatus,
  onExploreDiagnostics,
  onOpenPipeline,
  onConfirmTarget,
}) => {
  const [isHovered, setIsHovered] = useState(false);

  return (
    <div
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
      className="relative overflow-hidden rounded-3xl border border-cyan-500/30 bg-gradient-to-br from-slate-950 via-[#0B132B] to-[#0A192F] p-8 text-white shadow-2xl backdrop-blur-xl"
    >
      {/* Background futuristic glow grids and ambient orbs */}
      <div className="pointer-events-none absolute -left-20 -top-20 h-72 w-72 rounded-full bg-cyan-500/15 blur-3xl" />
      <div className="pointer-events-none absolute -bottom-20 -right-20 h-80 w-80 rounded-full bg-blue-600/20 blur-3xl" />
      <div className="pointer-events-none absolute right-1/3 top-10 h-48 w-48 rounded-full bg-indigo-500/10 blur-2xl" />

      {/* Grid line overlay */}
      <div
        className="pointer-events-none absolute inset-0 opacity-[0.04]"
        style={{
          backgroundImage: `linear-gradient(#06b6d4 1px, transparent 1px), linear-gradient(90deg, #06b6d4 1px, transparent 1px)`,
          backgroundSize: "32px 32px",
        }}
      />

      <div className="relative z-10 grid grid-cols-1 items-center gap-8 lg:grid-cols-12">
        {/* Left Column: Intelligence Telemetry (7 cols) */}
        <div className="space-y-6 lg:col-span-7">
          {/* Badge indicator */}
          <div className="inline-flex items-center gap-2 rounded-full border border-cyan-500/40 bg-cyan-950/40 px-3.5 py-1 text-xs font-semibold text-cyan-300 shadow-inner">
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-cyan-400 opacity-75" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-cyan-500" />
            </span>
            <span>Moteur d'Intelligence Cognitive & Préparation ML</span>
            <span className="rounded bg-cyan-500/20 px-2 py-0.5 text-[10px] font-mono text-cyan-200">
              AI-Ready Core
            </span>
          </div>

          <div className="space-y-1">
            <h2 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
              Télémétrie & Tenseur des Données
            </h2>
            <p className="text-xs text-slate-300 leading-relaxed max-w-xl">
              Métriques structurelles, maturité algorithmique et modélisation isométrique des flux de variables prédictives.
            </p>
          </div>

          {/* Holographic Matrix Telemetry - Disposition 2x2 claire et lisible */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
            {/* Carte 1 : Dimensions */}
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-3.5 shadow-sm backdrop-blur transition hover:border-cyan-500/40">
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 block">
                Dimensions du Dataset
              </span>
              <div className="mt-1 font-mono text-base font-bold text-white flex items-baseline gap-1.5">
                <span>{nRows.toLocaleString()} lignes</span>
                <span className="text-xs text-slate-400">×</span>
                <span className="text-cyan-300">{nCols} variables</span>
              </div>
              <span className="text-[11px] text-slate-400 block mt-0.5">
                Matrice d'apprentissage (X)
              </span>
            </div>

            {/* Carte 2 : Paradigme & Cible */}
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-3.5 shadow-sm backdrop-blur transition hover:border-indigo-500/40">
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 block">
                Paradigme & Cible ML
              </span>
              <div className="mt-1 font-mono text-xs font-bold text-indigo-300">
                {paradigm
                  ? paradigm.includes("CLASSIFICATION")
                    ? "Classification Binaire"
                    : paradigm.includes("REGRESSION")
                    ? "Régression"
                    : "Non-Supervisé"
                  : "Auto-Détection"}
              </div>
              {isTargetConfirmed && targetColumn ? (
                <div className="mt-1 text-[11px] text-emerald-300 font-medium flex items-center gap-1">
                  <span>Cible :</span>
                  <span className="font-mono font-bold text-emerald-400">{targetColumn}</span>
                  <span className="text-[10px] px-1 py-0.2 rounded bg-emerald-950 text-emerald-300 border border-emerald-800">
                    Validée ✓
                  </span>
                </div>
              ) : (targetColumn || recommendedTarget) ? (
                <div className="mt-1 flex items-center justify-between text-[11px] gap-1">
                  <div className="text-amber-300">
                    <span className="text-slate-400 text-[10px]">Suggérée : </span>
                    <strong className="font-mono text-amber-400">{targetColumn || recommendedTarget}</strong>
                  </div>
                  {onConfirmTarget && (
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onConfirmTarget(targetColumn || recommendedTarget || "");
                      }}
                      className="rounded bg-amber-500/20 px-2 py-0.5 text-[10px] text-amber-300 hover:bg-amber-500/40 font-semibold border border-amber-500/30 transition shrink-0"
                    >
                      Confirmer
                    </button>
                  )}
                </div>
              ) : (
                <span className="text-[11px] text-slate-400 block mt-1">
                  Cible : Non définie (Clustering)
                </span>
              )}
            </div>

            {/* Carte 3 : Préparation ML */}
            <div
              className="rounded-2xl border border-slate-800 bg-slate-900/70 p-3.5 shadow-sm backdrop-blur transition hover:border-emerald-500/40 cursor-help"
              title="Score de Préparation au Machine Learning (sur 100) : Évalue l'aptitude algorithmique du dataset sur les 6 piliers (complétude, encodage, distribution, cible, équilibre)."
            >
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 block">
                Score de Préparation ML
              </span>
              <div
                className={`mt-1 flex items-baseline gap-1.5 font-mono text-base font-bold ${
                  healthGrade === "A"
                    ? "text-emerald-400"
                    : healthGrade === "B"
                    ? "text-cyan-400"
                    : healthGrade === "C"
                    ? "text-amber-400"
                    : "text-rose-400"
                }`}
              >
                <span>{healthScore}</span>
                <span className="text-xs font-semibold text-slate-400">/ 100</span>
                <span
                  className={`ml-1 rounded px-1.5 py-0.5 text-[10px] font-bold border ${
                    healthGrade === "A"
                      ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/30"
                      : healthGrade === "B"
                      ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/30"
                      : healthGrade === "C"
                      ? "bg-amber-500/20 text-amber-300 border-amber-500/30"
                      : "bg-rose-500/20 text-rose-300 border-rose-500/30"
                  }`}
                >
                  Grade {healthGrade}
                </span>
              </div>
              <span className="text-[11px] text-slate-400 block mt-0.5">
                Maturité algorithmique (6 Piliers)
              </span>
            </div>

            {/* Carte 4 : Piste d'audit */}
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-3.5 shadow-sm backdrop-blur transition hover:border-blue-500/40">
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 block">
                Piste d'Audit & Traçabilité
              </span>
              <div className="mt-1 font-mono text-base font-bold text-blue-400 flex items-baseline gap-1">
                <span>{operationsCount}</span>
                <span className="text-xs font-normal text-slate-300">action(s) tracée(s)</span>
              </div>
              <span className="text-[11px] text-slate-400 block mt-0.5">
                Traçabilité immuable & reproductible
              </span>
            </div>
          </div>

          {/* Quick Action Buttons */}
          <div className="flex flex-wrap items-center gap-3 pt-2">
            {onExploreDiagnostics && (
              <button
                onClick={onExploreDiagnostics}
                className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2.5 text-xs font-bold text-white shadow-lg shadow-cyan-500/25 transition hover:brightness-110 active:scale-[0.98]"
              >
                <Sparkles className="h-4 w-4" />
                <span>Consulter les Diagnostics (8 volets)</span>
              </button>
            )}

            {onOpenPipeline && (
              <button
                onClick={onOpenPipeline}
                className="flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/80 px-4 py-2.5 text-xs font-semibold text-slate-200 shadow transition hover:border-cyan-500/50 hover:bg-slate-800 hover:text-white"
              >
                <Cpu className="h-4 w-4 text-cyan-400" />
                <span>Smart Pipeline Builder</span>
              </button>
            )}
          </div>
        </div>

        {/* Right Column: 3D Isometric Tensor Visualization (5 cols) */}
        <div className="relative flex flex-col justify-between items-center min-h-[390px] lg:col-span-5 p-2">
          {/* Top Status Bar: Title & Zero Leakage Badge */}
          <div className="w-full flex items-center justify-between z-20 pb-2">
            <span className="text-[10px] font-mono text-slate-400">Tenseur Isométrique</span>
            <span
              className={`rounded-xl border px-2.5 py-1 text-[10px] font-mono shadow-sm backdrop-blur ${
                hasSplit
                  ? "border-emerald-500/40 bg-emerald-950/80 text-emerald-300"
                  : "border-amber-500/40 bg-amber-950/80 text-amber-300"
              }`}
            >
              {hasSplit ? "Zero Leakage Certifié ✓" : "Zero Leakage : En attente de Split"}
            </span>
          </div>

          {/* Central 3D Perspective Tensor Structure */}
          <div className="relative flex items-center justify-center flex-1 my-4 w-full">
            {/* Orbital glowing ring */}
            <div
              className={`pointer-events-none absolute h-64 w-64 rounded-full border border-cyan-500/20 transition-all duration-1000 ${
                isHovered ? "scale-110 border-cyan-400/40 rotate-45" : "rotate-0"
              }`}
            />
            <div
              className={`pointer-events-none absolute h-48 w-48 rounded-full border border-dashed border-indigo-500/30 transition-all duration-700 ${
                isHovered ? "scale-95 -rotate-90" : "rotate-0"
              }`}
            />

            <div
              className="relative flex items-center justify-center"
              style={{
                perspective: "1000px",
              }}
            >
              {/* Layer 1: Feature Matrix Base */}
              <div
                className="relative h-44 w-44 rounded-2xl border border-cyan-400/30 bg-gradient-to-tr from-cyan-950/80 to-blue-900/60 p-4 shadow-2xl backdrop-blur transition-transform duration-700"
                style={{
                  transform: isHovered
                    ? "rotateX(55deg) rotateZ(-35deg) translateZ(30px)"
                    : "rotateX(60deg) rotateZ(-40deg) translateZ(10px)",
                  transformStyle: "preserve-3d",
                }}
              >
                {/* Internal grid cells simulating data array */}
                <div className="grid grid-cols-4 gap-1.5 opacity-80">
                  {Array.from({ length: 16 }).map((_, i) => (
                    <div
                      key={i}
                      className={`h-6 rounded border ${
                        i % 5 === 0
                          ? "border-cyan-400 bg-cyan-400/40 shadow-sm shadow-cyan-400/50"
                          : i % 3 === 0
                          ? "border-blue-400 bg-blue-500/30"
                          : "border-slate-700 bg-slate-800/40"
                      }`}
                    />
                  ))}
                </div>
              </div>

              {/* Layer 2: Floating Transformation Plane */}
              <div
                className="pointer-events-none absolute h-36 w-36 rounded-2xl border border-indigo-400/50 bg-gradient-to-br from-indigo-900/40 via-purple-900/20 to-transparent p-3 shadow-xl backdrop-blur transition-transform duration-700"
                style={{
                  transform: isHovered
                    ? "rotateX(55deg) rotateZ(-35deg) translateZ(75px)"
                    : "rotateX(60deg) rotateZ(-40deg) translateZ(50px)",
                  transformStyle: "preserve-3d",
                }}
              >
                <div className="flex h-full flex-col justify-between">
                  <div className="flex items-center justify-between text-[10px] font-mono font-bold text-indigo-300">
                    <span>TRANSFORM_DAG</span>
                    <Zap className="h-3.5 w-3.5 text-indigo-400" />
                  </div>
                  <div className="flex items-center justify-center">
                    <BrainCircuit className="h-10 w-10 text-cyan-300 drop-shadow-[0_0_12px_rgba(6,182,212,0.8)]" />
                  </div>
                  <div className="text-[9px] font-mono text-cyan-200">
                    {hasSplit ? "X_train_split" : "X_raw (Tensor Initial)"}
                  </div>
                </div>
              </div>

              {/* Layer 3: Top Output / Target Node */}
              <div
                className="pointer-events-none absolute flex h-14 w-14 items-center justify-center rounded-2xl border-2 border-cyan-300 bg-cyan-500/30 shadow-[0_0_25px_rgba(6,182,212,0.8)] backdrop-blur transition-transform duration-700"
                style={{
                  transform: isHovered
                    ? "rotateX(55deg) rotateZ(-35deg) translateZ(120px)"
                    : "rotateX(60deg) rotateZ(-40deg) translateZ(90px)",
                  transformStyle: "preserve-3d",
                }}
              >
                <ShieldCheck className="h-7 w-7 text-white drop-shadow" />
              </div>
            </div>
          </div>

          {/* Bottom Telemetry Pill */}
          <div className="w-full flex items-center justify-start z-20 pt-1">
            <span className="rounded-xl border border-slate-700/80 bg-slate-950/80 px-2.5 py-1 text-[10px] font-mono text-slate-300 shadow backdrop-blur">
              {operationsCount > 0 ? `${operationsCount} opération(s)` : "État : Import Initial"}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

