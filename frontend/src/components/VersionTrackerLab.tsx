import React, { useState, useEffect } from "react";
import {
  History,
  RotateCcw,
  BookmarkPlus,
  Layers,
  CheckCircle2,
  Clock,
  Sparkles,
  ArrowRight,
  RefreshCw,
  AlertCircle,
} from "lucide-react";
import { DatasetVersionItem } from "../types";
import * as api from "../api";

interface VersionTrackerLabProps {
  sessionId: string;
  onRefreshSession?: () => Promise<void>;
  showNotification?: (type: "success" | "error", message: string) => void;
}

export const VersionTrackerLab: React.FC<VersionTrackerLabProps> = ({
  sessionId,
  onRefreshSession,
  showNotification,
}) => {
  const [versions, setVersions] = useState<DatasetVersionItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [newLabel, setNewLabel] = useState("");
  const [creating, setCreating] = useState(false);
  const [restoring, setRestoring] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const fetchVersions = async () => {
    if (!sessionId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.getDatasetVersions(sessionId);
      setVersions(res.versions);
    } catch (err: any) {
      setError(err.message || "Échec de récupération des versions.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchVersions();
  }, [sessionId]);

  const handleCreateCheckpoint = async () => {
    if (!newLabel.trim() || !sessionId || creating) return;
    setCreating(true);
    try {
      await api.createCheckpointVersion(sessionId, newLabel.trim());
      setNewLabel("");
      if (showNotification) showNotification("success", "Nouveau checkpoint créé !");
      await fetchVersions();
    } catch (err: any) {
      setError(err.message || "Échec de création du checkpoint.");
    } finally {
      setCreating(false);
    }
  };

  const handleRestore = async (version: string) => {
    if (!sessionId || restoring) return;
    if (!confirm(`Confirmez-vous la restauration du dataset vers la version ${version} ?`)) return;

    setRestoring(version);
    try {
      await api.restoreCheckpointVersion(sessionId, version);
      if (showNotification) showNotification("success", `Dataset restauré vers la version ${version}.`);
      if (onRefreshSession) await onRefreshSession();
      await fetchVersions();
    } catch (err: any) {
      setError(err.message || "Échec de restauration.");
    } finally {
      setRestoring(null);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/80 p-6 shadow-xl backdrop-blur flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-tr from-cyan-500 to-indigo-600 text-white shadow-md shadow-cyan-500/20">
              <History className="h-5 w-5" />
            </div>
            <h2 className="text-xl font-bold tracking-tight text-white">
              Dataset Version Tracker & Expérimentation
            </h2>
            <span className="rounded-full border border-cyan-500/30 bg-cyan-950/50 px-2.5 py-0.5 text-xs font-semibold text-cyan-300">
              Traçabilité & Snapshots Temporels
            </span>
          </div>
          <p className="text-xs text-slate-400">
            Enregistrez des instantanés jalonnés de votre dataset, comparez les dimensions
            et effectuez un rollback immédiat sans jamais écraser la donnée d'origine.
          </p>
        </div>

        <button
          onClick={fetchVersions}
          className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/80 px-4 py-2 text-xs font-semibold text-slate-300 hover:border-cyan-500/40 hover:text-white transition"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          <span>Rafraîchir</span>
        </button>
      </div>

      {error && (
        <div className="rounded-2xl border border-rose-500/30 bg-rose-950/30 p-4 text-xs text-rose-300 flex items-center gap-2">
          <AlertCircle className="h-4 w-4 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Checkpoint Creation Card */}
      <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4 flex flex-col sm:flex-row items-center gap-3">
        <div className="flex items-center gap-2 text-xs text-slate-300 font-semibold shrink-0">
          <BookmarkPlus className="h-4 w-4 text-cyan-400" />
          <span>Créer un Checkpoint :</span>
        </div>
        <input
          type="text"
          value={newLabel}
          onChange={(e) => setNewLabel(e.target.value)}
          placeholder="Ex: Avant encodage One-Hot & suppression outliers..."
          className="flex-1 rounded-xl border border-slate-800 bg-slate-900 px-3.5 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-500"
        />
        <button
          onClick={handleCreateCheckpoint}
          disabled={creating || !newLabel.trim()}
          className="rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-xs font-bold text-white shadow hover:brightness-110 transition active:scale-[0.98] disabled:opacity-40 shrink-0"
        >
          {creating ? "Enregistrement..." : "Sauvegarder Checkpoint"}
        </button>
      </div>

      {/* Version Timeline */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4 shadow-xl">
        <h3 className="text-sm font-bold text-white flex items-center gap-2 pb-2 border-b border-slate-800">
          <Clock className="h-4 w-4 text-cyan-400" />
          Chronologie des Versions ({versions.length} versions)
        </h3>

        {loading ? (
          <div className="flex h-36 items-center justify-center text-slate-400 text-xs">
            <RefreshCw className="mr-2 h-4 w-4 animate-spin text-cyan-400" />
            Chargement de l'arbre des versions...
          </div>
        ) : versions.length === 0 ? (
          <div className="text-center text-xs text-slate-400 py-6">
            Aucun checkpoint enregistré.
          </div>
        ) : (
          <div className="space-y-3">
            {versions.map((v, i) => (
              <div
                key={v.version}
                className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 text-xs flex flex-col md:flex-row md:items-center md:justify-between gap-4 transition hover:border-slate-700 hover:bg-slate-900/80"
              >
                <div className="flex items-start gap-3.5">
                  <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-xl bg-cyan-500/20 text-xs font-bold text-cyan-300 font-mono border border-cyan-500/30">
                    {v.version}
                  </span>
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-bold text-sm text-white">{v.label}</span>
                      {i === versions.length - 1 && (
                        <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300 border border-emerald-500/30">
                          Dernier jalon
                        </span>
                      )}
                    </div>
                    <div className="flex items-center gap-3 text-[11px] text-slate-400 mt-1">
                      <span>Date : {v.timestamp}</span>
                      <span>•</span>
                      <span className="font-mono text-cyan-300">
                        {v.rows} lignes × {v.cols} colonnes
                      </span>
                      <span>•</span>
                      <span>{v.operations_count} transformation(s)</span>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <button
                    onClick={() => handleRestore(v.version)}
                    disabled={restoring === v.version}
                    className="flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-semibold text-slate-200 hover:border-cyan-500/50 hover:bg-slate-800 hover:text-white transition"
                  >
                    <RotateCcw className={`h-3.5 w-3.5 ${restoring === v.version ? "animate-spin" : ""}`} />
                    <span>{restoring === v.version ? "Restauration..." : "Restaurer cette version"}</span>
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

