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
  Clock,
  Layers,
  Sparkles,
  GitBranch,
  Split,
} from "lucide-react";
import { LeakageAudit, LeakageCheckItem } from "../types";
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
      .then((data) => {
        setAudit(data);
        setError(null);
      })
      .catch((err) => setError(err.message || "Échec de l'audit d'étanchéité."))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    fetchAudit();
  }, [sessionId]);

  if (loading) {
    return (
      <div className="flex h-72 flex-col items-center justify-center gap-3 text-slate-400">
        <RefreshCw className="h-7 w-7 animate-spin text-cyan-400" />
        <span className="text-sm font-medium">Audit exhaustif de l'étanchéité méthodologique ML (11 points de contrôle)...</span>
        <span className="text-xs text-slate-400">Vérification de l'isolation du split, des estimateurs et des dérives de cibles</span>
      </div>
    );
  }

  if (!audit) return null;

  const isCertified = audit.overall_status === "CHAÎNE_ÉQUILIBRÉE_ZÉRO_LEAKAGE_CERTIFIÉE";
  const isPendingSplit = audit.overall_status === "EN_ATTENTE_DE_PARTITIONNEMENT";
  const isCritical = audit.critical_count > 0 || audit.overall_status === "VIOLATION_MÉTHODOLOGIQUE_CRITIQUE";

  const renderStatusBadge = (status: LeakageCheckItem["status"]) => {
    switch (status) {
      case "SAFE":
        return (
          <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-950/40 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-300">
            <CheckCircle2 className="h-3 w-3 text-emerald-400" />
            CONFORME (SAFE)
          </span>
        );
      case "WARNING":
        return (
          <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-950/40 px-2.5 py-0.5 text-[11px] font-semibold text-amber-300">
            <AlertTriangle className="h-3 w-3 text-amber-400" />
            ATTENTION (WARNING)
          </span>
        );
      case "CRITICAL":
        return (
          <span className="inline-flex items-center gap-1 rounded-full border border-rose-500/30 bg-rose-950/40 px-2.5 py-0.5 text-[11px] font-semibold text-rose-300">
            <AlertCircle className="h-3 w-3 text-rose-400" />
            VIOLATION (CRITICAL)
          </span>
        );
      case "NOT_VERIFIABLE":
        return (
          <span className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-800/80 px-2.5 py-0.5 text-[11px] font-semibold text-amber-300/80">
            <Clock className="h-3 w-3 text-amber-400/80" />
            EN ATTENTE DU SPLIT
          </span>
        );
      case "NOT_APPLICABLE":
      default:
        return (
          <span className="inline-flex items-center gap-1 rounded-full border border-slate-700/60 bg-slate-800/40 px-2.5 py-0.5 text-[11px] font-semibold text-slate-400">
            <Info className="h-3 w-3 text-slate-400" />
            NON APPLICABLE
          </span>
        );
    }
  };

  const getStatusBorderColor = (status: LeakageCheckItem["status"]) => {
    switch (status) {
      case "SAFE":
        return "border-emerald-500/20 bg-emerald-950/10 hover:border-emerald-500/40";
      case "WARNING":
        return "border-amber-500/30 bg-amber-950/10 hover:border-amber-500/50";
      case "CRITICAL":
        return "border-rose-500/40 bg-rose-950/20 hover:border-rose-500/60";
      case "NOT_VERIFIABLE":
        return "border-slate-800 bg-slate-900/40 hover:border-slate-700";
      case "NOT_APPLICABLE":
      default:
        return "border-slate-800/60 bg-slate-900/20";
    }
  };

  const renderCheckCard = (key: string, check?: LeakageCheckItem) => {
    if (!check) return null;
    return (
      <div
        key={key}
        className={`rounded-2xl border p-4 transition duration-150 space-y-2.5 ${getStatusBorderColor(
          check.status
        )}`}
      >
        <div className="flex items-start justify-between gap-2">
          <span className="text-xs font-semibold text-slate-200 leading-snug">
            {check.name}
          </span>
          {renderStatusBadge(check.status)}
        </div>
        <p className="text-[11px] text-slate-400 leading-relaxed">
          <strong className="text-slate-300 font-medium">Constat : </strong>
          {check.evidence}
        </p>
        <div className="rounded-xl bg-slate-950/70 border border-slate-800/80 px-2.5 py-1.5 text-[11px] text-cyan-300/90">
          <strong className="text-cyan-400">Action : </strong>
          {check.action}
        </div>
      </div>
    );
  };

  const tier1Keys = [
    "train_test_overlap",
    "preprocessing_full_dataset",
    "scaling_imputation_isolation",
    "feature_selection_isolation",
  ];

  const tier2Keys = [
    "resampling_isolation",
    "pipeline_execution_order",
  ];

  const tier3Keys = [
    "target_leakage_predictors",
    "identifier_leakage",
    "duplicate_contamination",
    "group_leakage",
    "temporal_lookahead_leakage",
  ];

  return (
    <div className="space-y-6">
      {/* 1. Header & Security Status */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/80 p-6 shadow-xl backdrop-blur flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2.5">
            <div
              className={`flex h-10 w-10 items-center justify-center rounded-xl text-white shadow-md ${
                isCertified
                  ? "bg-emerald-600 shadow-emerald-500/20"
                  : isCritical
                  ? "bg-rose-600 shadow-rose-500/20"
                  : "bg-amber-600 shadow-amber-500/20"
              }`}
            >
              {isCertified ? (
                <ShieldCheck className="h-5 w-5" />
              ) : isCritical ? (
                <ShieldAlert className="h-5 w-5" />
              ) : (
                <Clock className="h-5 w-5" />
              )}
            </div>
            <div>
              <h2 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
                Data Leakage Guardian
                <span className="text-xs font-mono font-normal text-slate-400">
                  (Audit d'Étanchéité Méthodologique en 11 Axes)
                </span>
              </h2>
            </div>
          </div>
          <p className="text-xs text-slate-400 max-w-2xl leading-relaxed">
            Surveillance continue contre les fuites de données : Train/Test contamination,
            calcul d'estimateurs (μ, σ) sur données globales, interpolation synthétique SMOTE hors périmètre
            d'entraînement, et prédicteurs proxys de la cible.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <span
            className={`rounded-full px-3 py-1.5 text-xs font-bold border ${
              isCertified
                ? "bg-emerald-950/80 text-emerald-300 border-emerald-500/40"
                : isCritical
                ? "bg-rose-950/80 text-rose-300 border-rose-500/40"
                : "bg-amber-950/80 text-amber-300 border-amber-500/40"
            }`}
          >
            {audit.overall_status}
          </span>

          <button
            onClick={fetchAudit}
            className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/80 px-4 py-2 text-xs font-semibold text-slate-300 hover:border-cyan-500/40 hover:text-white transition"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span>Ré-auditer</span>
          </button>
        </div>
      </div>

      {/* 2. Pedagogical Methodology Alert */}
      <div className="rounded-2xl border border-cyan-500/20 bg-slate-900/70 p-4 flex items-start gap-3.5">
        <div className="rounded-lg bg-cyan-500/10 p-2 text-cyan-400 mt-0.5">
          <Info className="h-5 w-5" />
        </div>
        <div className="space-y-1 text-xs">
          <div className="font-semibold text-cyan-200">
            Règle d'or de la Science des Données : Pourquoi "Zéro Leakage" ne peut pas être certifié sur un dataset brut ?
          </div>
          <p className="text-slate-300 leading-relaxed">
            {isPendingSplit ? (
              <>
                Le jeu de données actuel est à l'état <strong className="text-amber-300">importé brut</strong>.
                Tant que la séparation Train/Test n'a pas été exécutée via le module de Partitionnement,
                les contrôles de contamination des estimateurs et de disjonction des ensembles sont
                naturellement <strong className="text-amber-300">en attente de partitionnement</strong>.
                Aucune étanchéité ne peut être scientifiquement revendiquée avant d'avoir isolé X_test.
              </>
            ) : isCertified ? (
              <>
                <strong className="text-emerald-300">Certification Validée :</strong> Les partitions Train et Test
                sont rigoureusement disjointes. Tous les estimateurs de prétraitement ont été ajustés exclusivement
                sur X_train et appliqués sur X_test sans transfert d'information.
              </>
            ) : (
              <>
                <strong className="text-rose-300">Risque Identifié :</strong> Des alertes méthodologiques ont été
                relevées sur les données ou les transformations. Consultez le tableau détaillé ci-dessous pour
                neutraliser les fuites avant tout déploiement de modèle.
              </>
            )}
          </p>
        </div>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/30 p-4 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* 3. The 11 Architectural Security Checks by Tiers */}
      {audit.checks && (
        <div className="space-y-6">
          {/* Étage 1 */}
          <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
              <div className="flex items-center gap-2">
                <Split className="h-4 w-4 text-cyan-400" />
                <h3 className="text-sm font-bold text-white tracking-wide uppercase">
                  Étage 1 : Intégrité du Partitionnement & Isolation des Estimateurs
                </h3>
              </div>
              <span className="text-[11px] text-slate-400">Contrôles 1 à 4</span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {tier1Keys.map((key) => renderCheckCard(key, audit.checks?.[key]))}
            </div>
          </div>

          {/* Étage 2 */}
          <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
              <div className="flex items-center gap-2">
                <Layers className="h-4 w-4 text-indigo-400" />
                <h3 className="text-sm font-bold text-white tracking-wide uppercase">
                  Étage 2 : Isolation du Rééquilibrage & Séquence d'Exécution
                </h3>
              </div>
              <span className="text-[11px] text-slate-400">Contrôles 5 et 11</span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {tier2Keys.map((key) => renderCheckCard(key, audit.checks?.[key]))}
            </div>
          </div>

          {/* Étage 3 */}
          <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
              <div className="flex items-center gap-2">
                <GitBranch className="h-4 w-4 text-amber-400" />
                <h3 className="text-sm font-bold text-white tracking-wide uppercase">
                  Étage 3 : Analyse des Variables, Identifiants & Dérives Temporelles / Groupes
                </h3>
              </div>
              <span className="text-[11px] text-slate-400">Contrôles 6 à 10</span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {tier3Keys.map((key) => renderCheckCard(key, audit.checks?.[key]))}
            </div>
          </div>
        </div>
      )}

      {/* 4. Detailed Leakage Findings */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4">
        <h3 className="text-sm font-bold text-white flex items-center gap-2">
          <Info className="h-4 w-4 text-cyan-400" />
          Analyse des Risques Détectés ({audit.findings.length})
        </h3>

        {audit.findings.length === 0 ? (
          <div className="rounded-2xl border border-emerald-500/30 bg-emerald-950/20 p-6 text-center text-xs text-emerald-300">
            <CheckCircle2 className="mx-auto h-8 w-8 text-emerald-400 mb-2" />
            <span className="font-bold block text-sm">Aucun risque de fuite de données actif détecté</span>
            L'architecture et les colonnes actuelles ne présentent pas d'anomalie bloquante pour le partitionnement.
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
