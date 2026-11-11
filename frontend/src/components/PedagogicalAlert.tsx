import React, { useState } from "react";
import { HelpCircle, ChevronDown, ChevronUp, BookOpen } from "lucide-react";

interface PedagogicalAlertProps {
  title: string;
  concept: string;
  explanation: string;
  mathFormula?: string;
  recommendationTip?: string;
}

export const PedagogicalAlert: React.FC<PedagogicalAlertProps> = ({
  title,
  concept,
  explanation,
  mathFormula,
  recommendationTip,
}) => {
  const [open, setOpen] = useState(false);

  return (
    <div className="rounded-xl border border-blue-500/20 bg-blue-950/30 p-4 transition-all">
      <div className="flex items-start justify-between cursor-pointer" onClick={() => setOpen(!open)}>
        <div className="flex items-center gap-2.5">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-blue-600 text-white shadow-sm">
            <BookOpen className="h-4 w-4" />
          </div>
          <div>
            <h4 className="text-sm font-semibold text-blue-300">{title}</h4>
            <span className="text-xs font-medium text-blue-400/80">Concept clé : {concept}</span>
          </div>
        </div>
        <button className="text-blue-600 hover:text-blue-300 p-1">
          {open ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
        </button>
      </div>

      {open && (
        <div className="mt-3 pt-3 border-t border-blue-500/20 text-xs text-slate-300 space-y-2">
          <p className="leading-relaxed">{explanation}</p>
          {mathFormula && (
            <div className="rounded-md bg-slate-900/60 border border-blue-500/30 p-2 font-mono text-[11px] text-blue-300">
              Formule : {mathFormula}
            </div>
          )}
          {recommendationTip && (
            <div className="rounded-md bg-emerald-950/30 border border-emerald-500/30 p-2 text-emerald-300 font-medium">
              💡 Conseil DataPrep : {recommendationTip}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
