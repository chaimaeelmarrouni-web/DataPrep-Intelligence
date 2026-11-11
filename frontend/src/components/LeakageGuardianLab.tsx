import React, { useState, useEffect } from "react";
import {
  ShieldCheck,
  ShieldAlert,
  AlertTriangle,
  AlertCircle,
  CheckCircle2,
  Lock,
  RefreshCw,
  Info,
} from "lucide-react";
import { LeakageAudit } from "../types";
import * as api from "../api";

interface LeakageGuardianLabProps {
  sessionId: string;
}

export const LeakageGuardianLab: React.FC<LeakageGuardianLabProps> = ({ sessionId }) => {
  const [audit, setAudit] = useState<LeakageAudit | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchAudit = () => {
    if (!sessionId) return;
    setLoading(true);
    api
      .getLeakageAudit(sessionId)
      .then((data) => setAudit(data))
      .catch((err) => setError(err.message || "Échec de l'audit de fuite."))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    fetchAudit();
  }, [sessionId]);

  if (loading) {
    return (
      <div className="flex h-72 items-center justify-center text-slate-400">
        <RefreshCw className="mr-3 h-6 w-6 animate-spin text-cyan-400" />
        <span>Scan approfondi de la chaîne d'étanchéité ML (Data Leakage)...</span>
      </div>
    );
  }

  if (!audit) return null;

  const isSafe = audit.critical_count === 0 && audit.warning_count === 0;

  return (
    <div className="space-y-6">
      {/* 1. Header & Security Status */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/80 p-6 shadow-xl backdrop-blur flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <div
              className={`flex h-9 w-9 items-center justify-center rounded-xl text-white shadow-md ${
                isSafe
                  ? "bg-emerald-600 shadow-emerald-500/20"
                  : "bg-rose-600 shadow-rose-500/20"
              }`}
            >
              {isSafe ? <ShieldCheck className="h-5 w-5" /> : <ShieldAlert className="h-5 w-5" />}
            </div>
            <h2 className="text-xl font-bold tracking-tight text-white">
              Data Leakage Guardian
            </h2>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-semibold border ${
                isSafe
                  ? "bg-emerald-950/60 text-emerald-300 border-emerald-500/40"
                  : "bg-rose-950/60 text-rose-300 border-rose-500/40"
              }`}
            >
              {audit.overall_status}
            </span>
          </div>
          <p className="text-xs text-slate-400">
            Contrôleur d'étanchéité méthodologique : Target Leakage, Contamination Train/Test,
            Fuite de prétraitement et Isolation stricte du rééchantillonnage.
          </p>
        </div>

        <button
          onClick={fetchAudit}
          className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/80 px-4 py-2 text-xs font-semibold text-slate-300 hover:border-cyan-500/40 hover:text-white transition"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          <span>Ré-auditer</span>
        </button>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/30 p-4 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* 2. Architecture Security Checklist */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4 space-y-1">
          <span className="text-[10px] uppercase font-bold text-slate-400">
            1. Partitionnement Disjoint
          </span>
          <div className="font-mono text-sm font-bold text-white flex items-center gap-1.5">
            <Lock className="h-4 w-4 text-cyan-400" />
            {audit.architecture_checks.split_integrity}
          </div>
          <p className="text-[10px] text-slate-400">
            Indices Train/Test sans intersection.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4 space-y-1">
          <span className="text-[10px] uppercase font-bold text-slate-400">
            2. Isolation du Rééquilibrage
          </span>
          <div className="font-mono text-sm font-bold text-emerald-400 flex items-center gap-1.5">
            <ShieldCheck className="h-4 w-4" />
            {audit.architecture_checks.resampling_isolation}
          </div>
          <p className="text-[10px] text-slate-400">
            Partition Test 100% exempte de points synthétiques.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4 space-y-1">
          <span className="text-[10px] uppercase font-bold text-slate-400">
            3. Pipeline Preprocessing
          </span>
          <div className="font-mono text-sm font-bold text-indigo-300 flex items-center gap-1.5">
            <Lock className="h-4 w-4 text-indigo-400" />
            {audit.architecture_checks.pipeline_isolation}
          </div>
          <p className="text-[10px] text-slate-400">
            Statistiques (μ, σ, médianes) calculées sur Train uniquement.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4 space-y-1">
          <span className="text-[10px] uppercase font-bold text-slate-400">
            4. Séparation de la Cible
          </span>
          <div className="font-mono text-sm font-bold text-white flex items-center gap-1.5">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            {audit.architecture_checks.target_isolated ? "Cible Séparée ✓" : "Pas de cible"}
          </div>
          <p className="text-[10px] text-slate-400">
            La cible n'apparaît dans aucun prédicteur.
          </p>
        </div>
      </div>

      {/* 3. Detailed Leakage Findings */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4">
        <h3 className="text-sm font-bold text-white flex items-center gap-2">
          <Info className="h-4 w-4 text-cyan-400" />
          Analyse des Risques Détectés ({audit.findings.length})
        </h3>

        {audit.findings.length === 0 ? (
          <div className="rounded-2xl border border-emerald-500/30 bg-emerald-950/20 p-6 text-center text-xs text-emerald-300">
            <CheckCircle2 className="mx-auto h-8 w-8 text-emerald-400 mb-2" />
            <span className="font-bold block text-sm">Félicitations : Aucune fuite de données détectée !</span>
            Votre architecture garantit une évaluation non biaisée et fidèle en production.
          </div>
        ) : (
          <div className="space-y-3">
            {audit.findings.map((finding, idx) => (
              <div
                key={idx}
                className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-2 text-xs"
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span
                      className={`rounded px-2 py-0.5 text-[10px] font-bold ${
                        finding.severity === "CRITICAL"
                          ? "bg-rose-500/20 text-rose-300 border border-rose-500/30"
                          : "bg-amber-500/20 text-amber-300 border border-amber-500/30"
                      }`}
                    >
                      {finding.severity}
                    </span>
                    <span className="font-bold text-white text-sm">
                      {finding.category}
                    </span>
                    <span className="font-mono text-cyan-300 rounded bg-slate-800 px-1.5 py-0.5 text-[10px]">
                      {finding.feature}
                    </span>
                  </div>
                </div>

                <div className="text-slate-300 font-mono text-[11px]">
                  Preuve empirique : {finding.evidence}
                </div>

                <p className="text-slate-300 leading-relaxed text-[11px]">
                  {finding.risk_explanation}
                </p>

                <div className="rounded-xl bg-slate-950/80 p-2 text-emerald-300 text-[11px] font-medium border border-slate-800">
                  Action corrective recommandée : {finding.action}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

