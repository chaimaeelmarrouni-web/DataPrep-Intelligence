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
    <div className="rounded-xl border border-blue-100 bg-blue-50/60 p-4 transition-all">
      <div className="flex items-start justify-between cursor-pointer" onClick={() => setOpen(!open)}>
        <div className="flex items-center gap-2.5">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-blue-600 text-white shadow-sm">
            <BookOpen className="h-4 w-4" />
          </div>
          <div>
            <h4 className="text-sm font-semibold text-blue-900">{title}</h4>
            <span className="text-xs font-medium text-blue-700/80">Concept clé : {concept}</span>
          </div>
        </div>
        <button className="text-blue-600 hover:text-blue-800 p-1">
          {open ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
        </button>
      </div>

      {open && (
        <div className="mt-3 pt-3 border-t border-blue-100 text-xs text-slate-700 space-y-2">
          <p className="leading-relaxed">{explanation}</p>
          {mathFormula && (
            <div className="rounded-md bg-white border border-blue-200 p-2 font-mono text-[11px] text-blue-900">
              Formule : {mathFormula}
            </div>
          )}
          {recommendationTip && (
            <div className="rounded-md bg-emerald-50 border border-emerald-200 p-2 text-emerald-800 font-medium">
              💡 Conseil DataPrep : {recommendationTip}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
