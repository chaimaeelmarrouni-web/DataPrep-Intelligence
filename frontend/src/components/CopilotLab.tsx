import React, { useState } from "react";
import {
  BrainCircuit,
  Send,
  Sparkles,
  ShieldCheck,
  Bot,
  User,
  RefreshCw,
  HelpCircle,
  Lightbulb,
} from "lucide-react";
import * as api from "../api";
import { CopilotResponse } from "../types";

interface MessageItem {
  sender: "user" | "copilot";
  content: string;
  provider?: string;
  timestamp: string;
}

interface CopilotLabProps {
  sessionId: string;
}

export const CopilotLab: React.FC<CopilotLabProps> = ({ sessionId }) => {
  const [messages, setMessages] = useState<MessageItem[]>([
    {
      sender: "copilot",
      content:
        "Bonjour ! Je suis votre **AI Data Scientist Copilot**. Je suis connecté aux métadonnées réelles de votre jeu de données. Posez-moi vos questions sur le choix des algorithmes, les anomalies détectées, la justification de SMOTE, ou le choix des scalers.",
      provider: "DataPrep Deterministic AI (Expert System)",
      timestamp: new Date().toLocaleTimeString(),
    },
  ]);
  const [inputPrompt, setInputPrompt] = useState("");
  const [loading, setLoading] = useState(false);

  const suggestedPrompts = [
    "Pourquoi appliquer SMOTE et comment évite-t-il la fuite de données ?",
    "Quelles sont les anomalies critiques à traiter en priorité ?",
    "Comment choisir entre StandardScaler et RobustScaler ?",
    "Explique-moi le calcul du Data Readiness Score.",
  ];

  const handleSend = async (textToSend?: string) => {
    const prompt = textToSend || inputPrompt;
    if (!prompt.trim() || !sessionId || loading) return;

    const userMsg: MessageItem = {
      sender: "user",
      content: prompt,
      timestamp: new Date().toLocaleTimeString(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setInputPrompt("");
    setLoading(true);

    try {
      const res: CopilotResponse = await api.askCopilot(sessionId, prompt);
      const copilotMsg: MessageItem = {
        sender: "copilot",
        content: res.response,
        provider: res.provider,
        timestamp: new Date().toLocaleTimeString(),
      };
      setMessages((prev) => [...prev, copilotMsg]);
    } catch (err: any) {
      const errMsg: MessageItem = {
        sender: "copilot",
        content: `Erreur lors de la réponse du Copilot : ${err.message}`,
        timestamp: new Date().toLocaleTimeString(),
      };
      setMessages((prev) => [...prev, errMsg]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/80 p-6 shadow-xl backdrop-blur flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-tr from-cyan-500 to-indigo-600 text-white shadow-md shadow-cyan-500/20">
              <Bot className="h-5 w-5" />
            </div>
            <h2 className="text-xl font-bold tracking-tight text-white">
              AI Data Scientist Copilot
            </h2>
            <span className="rounded-full border border-cyan-500/30 bg-cyan-950/50 px-2.5 py-0.5 text-xs font-semibold text-cyan-300">
              Architecture Hybride Déterministe + LLM
            </span>
          </div>
          <p className="text-xs text-slate-400">
            Assistant scientifique embarqué spécialisé dans l'explication des méthodes statistiques,
            la modélisation et la préparation de données pour l'apprentissage automatique.
          </p>
        </div>

        {/* Privacy badge */}
        <div className="flex items-center gap-2 rounded-xl border border-emerald-500/30 bg-emerald-950/30 px-3 py-1.5 text-xs text-emerald-300">
          <ShieldCheck className="h-4 w-4 text-emerald-400" />
          <span>Confidentialité Absolue : Zéro Donnée Brute Transmise</span>
        </div>
      </div>

      {/* Suggested Prompts Pill Bar */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-semibold text-slate-400 flex items-center gap-1">
          <Lightbulb className="h-3.5 w-3.5 text-amber-400" /> Suggestions :
        </span>
        {suggestedPrompts.map((p, i) => (
          <button
            key={i}
            onClick={() => handleSend(p)}
            className="rounded-xl border border-slate-800 bg-slate-900/60 px-3 py-1.5 text-[11px] text-slate-300 hover:border-cyan-500/40 hover:text-white transition"
          >
            {p}
          </button>
        ))}
      </div>

      {/* Chat Messages Container */}
      <div className="rounded-3xl border border-slate-800 bg-slate-950/70 p-6 space-y-4 min-h-[380px] max-h-[500px] overflow-y-auto">
        {messages.map((m, idx) => (
          <div
            key={idx}
            className={`flex items-start gap-3 text-xs ${
              m.sender === "user" ? "justify-end" : "justify-start"
            }`}
          >
            {m.sender === "copilot" && (
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 mt-0.5">
                <Bot className="h-4 w-4" />
              </div>
            )}

            <div
              className={`max-w-2xl rounded-2xl p-4 space-y-1.5 shadow ${
                m.sender === "user"
                  ? "bg-gradient-to-r from-cyan-600 to-blue-600 text-white"
                  : "border border-slate-800 bg-slate-900/90 text-slate-200"
              }`}
            >
              <div className="flex items-center justify-between text-[10px] text-slate-400 pb-1">
                <span className="font-bold text-slate-300">
                  {m.sender === "user" ? "Vous" : m.provider || "AI Copilot"}
                </span>
                <span>{m.timestamp}</span>
              </div>
              <div className="prose prose-invert prose-xs max-w-none leading-relaxed whitespace-pre-wrap">
                {m.content}
              </div>
            </div>

            {m.sender === "user" && (
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-slate-800 text-slate-300 mt-0.5">
                <User className="h-4 w-4" />
              </div>
            )}
          </div>
        ))}

        {loading && (
          <div className="flex items-center gap-2 text-xs text-cyan-400">
            <RefreshCw className="h-4 w-4 animate-spin" />
            <span>Le Copilot analyse les métadonnées et rédige la réponse...</span>
          </div>
        )}
      </div>

      {/* Input Bar */}
      <div className="flex items-center gap-2 rounded-2xl border border-slate-800 bg-slate-950/80 p-2 shadow-lg">
        <input
          type="text"
          value={inputPrompt}
          onChange={(e) => setInputPrompt(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleSend()}
          placeholder="Posez votre question sur le dataset, les méthodes de nettoyage ou le ML..."
          className="flex-1 rounded-xl bg-transparent px-4 py-2 text-xs text-white placeholder-slate-500 focus:outline-none"
        />
        <button
          onClick={() => handleSend()}
          disabled={loading || !inputPrompt.trim()}
          className="flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2.5 text-xs font-bold text-white shadow hover:brightness-110 transition active:scale-[0.98] disabled:opacity-40"
        >
          <Send className="h-3.5 w-3.5" />
          <span>Envoyer</span>
        </button>
      </div>
    </div>
  );
};

