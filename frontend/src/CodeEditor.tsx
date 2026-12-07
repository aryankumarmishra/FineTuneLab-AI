import { useEffect, useRef } from "react";
import * as monaco from "monaco-editor/esm/vs/editor/editor.api";
import "monaco-editor/esm/vs/basic-languages/python/python.contribution";
import Worker from "monaco-editor/esm/vs/editor/editor.worker?worker";
(self as any).MonacoEnvironment = { getWorker: () => new Worker() };
export default function CodeEditor({
  value,
  onChange,
}: {
  value: string;
  onChange: (s: string) => void;
}) {
  const el = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const editor = monaco.editor.create(el.current!, {
      value,
      language: "python",
      theme: "vs-dark",
      automaticLayout: true,
      minimap: { enabled: false },
      fontSize: 13,
      lineNumbersMinChars: 2,
      scrollBeyondLastLine: false,
      ariaLabel: "Python prompt editor",
    });
    const listener = editor.onDidChangeModelContent(() =>
      onChange(editor.getValue()),
    );
    return () => {
      listener.dispose();
      editor.getModel()?.dispose();
      editor.dispose();
    };
  }, []);
  return <div ref={el} style={{ height: 170 }} />;
}
