"""Benchmark local Ollama cleanup models on book sections."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]

import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.document_extractor import extract_document_from_file
from src.local_llm_processor import LocalLLMProcessor


DEFAULT_PROMPT = (
    "You are an audiobook text cleanup editor. Clean the input for narration while preserving meaning, "
    "order, and chapter structure. Rules: 1. Do not add speaker tags. 2. Do not summarize, censor, or invent content. "
    "3. Keep chapter, part, prologue, epilogue, and section headings in place. 4. Remove obvious extraction junk like "
    "duplicated blank lines, navigation leftovers, image-only placeholders, and broken spacing. 5. Normalize punctuation "
    "and quotes so the text reads naturally aloud. 6. Expand abbreviations only when it improves narration clarity. "
    "7. Convert awkward symbols into spoken-friendly text only when clearly needed. 8. Keep names, numbers, and story facts intact. "
    "9. Return only the cleaned text with no commentary."
)


def pick_sections(sections: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    preferred = ["synopsis", "prologue", "chapter", "epilogue", "content"]
    chosen: List[Dict[str, Any]] = []
    seen = set()
    for kind in preferred:
        for section in sections:
            if section.get("kind") != kind:
                continue
            key = section.get("index")
            if key in seen:
                continue
            chosen.append(section)
            seen.add(key)
            break
        if len(chosen) >= limit:
            return chosen[:limit]

    for section in sections:
        key = section.get("index")
        if key in seen:
            continue
        chosen.append(section)
        seen.add(key)
        if len(chosen) >= limit:
            break
    return chosen[:limit]


def build_prompt(prompt: str, title: str, content: str) -> str:
    parts = [prompt.strip()]
    if title:
        parts.append(f"Section title: {title}")
    parts.append(content.strip())
    return "\n\n".join(part for part in parts if part)


def trim_to_words(text: str, max_words: int) -> str:
    if max_words <= 0:
        return text.strip()
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).strip()


def simple_metrics(source: str, output: str, title: str) -> Dict[str, Any]:
    source_words = len(source.split())
    output_words = len(output.split())
    delta = output_words - source_words
    title_present = title.lower() in output.lower() if title else True
    return {
        "source_words": source_words,
        "output_words": output_words,
        "word_delta": delta,
        "title_preserved": title_present,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark local Ollama cleanup models on book sections.")
    parser.add_argument("--input", required=True, help="Path to source document, e.g. EPUB")
    parser.add_argument("--models", nargs="+", required=True, help="Ollama model names to compare")
    parser.add_argument("--sections", type=int, default=3, help="Number of sections to benchmark")
    parser.add_argument("--base-url", default="http://localhost:11434", help="Ollama base URL")
    parser.add_argument("--timeout", type=int, default=600, help="Timeout per request in seconds")
    parser.add_argument("--max-words", type=int, default=450, help="Trim each benchmark slice to this many words")
    parser.add_argument("--output", default="tmp_llm_benchmark/report.json", help="Where to write JSON report")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Cleanup prompt override")
    args = parser.parse_args()

    extracted = extract_document_from_file(args.input)
    sections = pick_sections(extracted.get("sections") or [], args.sections)
    if not sections:
        raise SystemExit("No sections were extracted from the input document.")

    source_metadata = dict(extracted.get("metadata") or {})
    source_metadata.pop("cover_base64", None)

    report: Dict[str, Any] = {
        "input": str(Path(args.input).resolve()),
        "source_metadata": source_metadata,
        "models": {},
        "section_titles": [section.get("title") for section in sections],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    output_dir = Path(args.output).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)

    for model in args.models:
        model_key = model.replace(":", "_")
        model_dir = output_dir / model_key
        model_dir.mkdir(parents=True, exist_ok=True)
        model_results: List[Dict[str, Any]] = []
        model_error = None

        try:
            processor = LocalLLMProcessor(
                provider="ollama",
                base_url=args.base_url,
                model_name=model,
                timeout=args.timeout,
                temperature=0.1,
                top_p=0.1,
                top_k=1,
                repeat_penalty=1.0,
                max_tokens=0,
                disable_reasoning=True,
            )

            for section in sections:
                title = section.get("title") or f"section-{section.get('index')}"
                source_text = trim_to_words(section.get("content") or "", args.max_words)
                prompt = build_prompt(args.prompt, title, source_text)
                started = time.perf_counter()
                output = processor.generate_text(prompt)
                elapsed = round(time.perf_counter() - started, 2)
                safe_name = f"section_{int(section.get('index') or 0):02d}.txt"
                (model_dir / safe_name).write_text(output, encoding="utf-8")
                model_results.append({
                    "index": section.get("index"),
                    "title": title,
                    "kind": section.get("kind"),
                    "elapsed_seconds": elapsed,
                    "metrics": simple_metrics(source_text, output, title),
                    "output_file": str((model_dir / safe_name).resolve()),
                })
        except Exception as exc:
            model_error = str(exc)

        report["models"][model] = {
            "results": model_results,
            "total_elapsed_seconds": round(sum(item["elapsed_seconds"] for item in model_results), 2),
            "error": model_error,
        }

    output_path = Path(args.output).resolve()
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
