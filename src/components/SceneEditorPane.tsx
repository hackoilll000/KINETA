import { AlertCircle, Check, Copy, RotateCcw, Wand2 } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import type { ValidationIssue } from '@/packages/kineta-schema/src/types';

interface SceneEditorPaneProps {
  jsonText: string;
  onChangeJson: (next: string) => void;
  onFormatJson: () => void;
  onResetPreset: () => void;
  parseError: string | null;
  issues: ValidationIssue[];
}

export function SceneEditorPane({
  jsonText,
  onChangeJson,
  onFormatJson,
  onResetPreset,
  parseError,
  issues,
}: SceneEditorPaneProps) {
  const [copied, setCopied] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const lineCount = useMemo(() => jsonText.split('\n').length, [jsonText]);
  const errorCount = (parseError ? 1 : 0) + issues.filter((i) => i.severity === 'error').length;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(jsonText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard unavailable in restricted context
    }
  };

  const jumpToIssuePath = (path: string) => {
    const keyMatch = path.split('.').pop()?.replace(/\[\d+\]/g, '');
    if (!keyMatch || !textareaRef.current) return;
    const idx = jsonText.indexOf(`"${keyMatch}"`);
    if (idx >= 0) {
      textareaRef.current.focus();
      textareaRef.current.setSelectionRange(idx, idx + keyMatch.length + 2);
    }
  };

  return (
    <section
      aria-label="Scene Graph JSON Editor"
      className="flex flex-col h-full bg-[#181B20] border-r border-[#F5F5F0]/[0.08] min-h-0"
    >
      <div className="h-10 px-4 border-b border-[#F5F5F0]/[0.08] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <span className="text-xs font-medium text-[#F5F5F0] truncate">
            scene.kineta.json
          </span>
          <span className="text-xs text-[#8E929B] tabular-nums whitespace-nowrap">
            · {lineCount} lines
          </span>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={onFormatJson}
            title="Format JSON"
            className="inline-flex items-center gap-1 px-2 py-1 text-xs text-[#8E929B] hover:text-[#F5F5F0] rounded hover:bg-[#F5F5F0]/[0.06] transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <Wand2 className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Format</span>
          </button>
          <button
            type="button"
            onClick={handleCopy}
            title="Copy Scene JSON"
            className="inline-flex items-center gap-1 px-2 py-1 text-xs text-[#8E929B] hover:text-[#F5F5F0] rounded hover:bg-[#F5F5F0]/[0.06] transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            {copied ? (
              <Check className="w-3.5 h-3.5 text-[#E2E4E9]" aria-hidden="true" />
            ) : (
              <Copy className="w-3.5 h-3.5" aria-hidden="true" />
            )}
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>
          <button
            type="button"
            onClick={onResetPreset}
            title="Reset to preset"
            className="inline-flex items-center gap-1 px-2 py-1 text-xs text-[#8E929B] hover:text-[#F5F5F0] rounded hover:bg-[#F5F5F0]/[0.06] transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      <div className="relative flex-1 min-h-0 flex overflow-hidden">
        <textarea
          ref={textareaRef}
          value={jsonText}
          onChange={(e) => onChangeJson(e.target.value)}
          spellCheck={false}
          aria-label="KINETA Scene JSON source"
          className="w-full h-full p-4 bg-[#121214]/60 text-[#F5F5F0] font-mono text-[12px] leading-[1.6] resize-none focus:outline-none overflow-auto"
        />
      </div>

      {(parseError || issues.length > 0) && (
        <div className="max-h-36 overflow-y-auto border-t border-[#F5F5F0]/[0.08] bg-[#121214] px-4 py-2.5 space-y-2 shrink-0">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-[#F5F5F0]">
              Schema Diagnostics ({errorCount} {errorCount === 1 ? 'error' : 'errors'})
            </span>
          </div>
          {parseError && (
            <div className="flex items-start gap-2 text-xs text-red-300">
              <AlertCircle className="w-3.5 h-3.5 mt-0.5 shrink-0" aria-hidden="true" />
              <div className="min-w-0">
                <p className="font-mono break-words">{parseError}</p>
              </div>
            </div>
          )}
          {issues.map((issue, idx) => (
            <button
              key={`${issue.path}-${idx}`}
              type="button"
              onClick={() => jumpToIssuePath(issue.path)}
              className="w-full text-left flex items-start gap-2 text-xs hover:bg-[#181B20] p-1.5 rounded transition-colors cursor-pointer"
            >
              <AlertCircle
                className={`w-3.5 h-3.5 mt-0.5 shrink-0 ${
                  issue.severity === 'error' ? 'text-red-400' : 'text-amber-300'
                }`}
                aria-hidden="true"
              />
              <div className="min-w-0">
                <p className="font-mono text-[#E2E4E9] truncate">{issue.path}</p>
                <p className="text-[#8E929B]">{issue.message}</p>
                <p className="text-[#8E929B]/80">Fix: {issue.suggestion}</p>
              </div>
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
