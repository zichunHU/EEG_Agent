"""Independent command-line interface delegating all business work to RagService."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import warnings
from pathlib import Path
from typing import Any

try:
    from pydantic.warnings import UnsupportedFieldAttributeWarning
except ImportError:  # pragma: no cover - compatibility with older Pydantic
    UnsupportedFieldAttributeWarning = Warning  # type: ignore[assignment,misc]

# A third-party schema alias may attach ``validate_default`` to a union member.
# Suppress only this harmless, known warning; all other Pydantic warnings remain.
warnings.filterwarnings(
    "ignore",
    message=r".*'validate_default'.*has no effect.*",
    category=UnsupportedFieldAttributeWarning,
)

from pydantic import BaseModel

from rag.config import RagSettings
from rag.models import RagError
from rag.output_projection import project_payload
from rag.service import RagService


def _configure_streams() -> None:
    """Force UTF-8 structured output on Windows and legacy GBK consoles."""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


class ConsoleRenderer:
    """Stable plain-text event renderer suitable for TTY and non-TTY output."""

    def __init__(self) -> None:
        self._started = False

    def __call__(self, event: dict[str, Any]) -> None:
        if not self._started:
            print("=" * 70)
            print(
                f"[RAG][{str(event['stage']).upper()}][START] "
                f"operation_id={event['operation_id']}"
            )
            print("=" * 70)
            self._started = True
        metrics = event.get("metrics") or {}
        metric_text = " ".join(
            f"{key}={_compact(value)}" for key, value in metrics.items() if value is not None
        )
        error_text = f" code={event['error_code']}" if event.get("error_code") else ""
        progress = event.get("progress")
        progress_text = f" progress={float(progress) * 100:.0f}%" if progress is not None else ""
        suffix = " ".join(part for part in (metric_text, event.get("message", "")) if part)
        print(
            f"[RAG][{str(event['stage']).upper()}][{str(event['status']).upper()}]"
            f"{progress_text}{error_text} {suffix}".rstrip()
        )


def _compact(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))[:500]
    return str(value)


def _json_object(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    candidate = Path(value)
    text = candidate.read_text(encoding="utf-8") if candidate.is_file() else value
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return parsed


def _print_evidence(items: list[dict[str, Any]]) -> None:
    for index, item in enumerate(items, start=1):
        source = item.get("source") or item.get("source_id") or "unknown"
        score = item.get("relevance_score")
        score_text = "n/a" if score is None else f"{float(score):.4f}"
        locator = item.get("locator") or "location unavailable"
        print(f"  {index}. {source} | score={score_text} | {locator}")
        print(f"     {item.get('summary') or ''}")


def _print_model(
    model: BaseModel,
    *,
    as_json: bool,
    full_json: bool = False,
) -> None:
    payload = model.model_dump(mode="json")
    projected = payload if full_json else project_payload(payload)
    if as_json:
        print(json.dumps(projected, ensure_ascii=False, indent=2))
        return

    status = projected.get("status")
    if status is None and "ready" in projected:
        status = "ready" if projected.get("ready") else "not_ready"
    print(f"[RAG][DONE] status={status or 'completed'}")

    if "answer" in projected:
        print(str(projected.get("answer") or ""))
        print("Evidence:")
        _print_evidence(list(projected.get("evidence") or []))
    elif "evidence" in projected and "cases" not in projected:
        if not projected.get("evidence"):
            print("  no evidence returned")
        else:
            print("Evidence:")
            _print_evidence(list(projected.get("evidence") or []))
    elif "cases" in projected:
        summary = projected.get("summary") or {}
        if summary:
            summary_text = " ".join(f"{key}={_compact(value)}" for key, value in summary.items())
            print(f"  summary {summary_text}")
        for case in projected.get("cases", []):
            print(
                f"  [{case.get('case_id')}] route={case.get('route')} "
                f"status={case.get('status')} latency_ms={case.get('latency_ms')}"
            )
            checks = case.get("checks") or {}
            if checks:
                print("     checks " + " ".join(f"{k}={_compact(v)}" for k, v in checks.items()))
            _print_evidence(list(case.get("evidence") or []))
            if case.get("warnings"):
                print("     warnings=" + ",".join(case["warnings"]))
    elif "checks" in projected and isinstance(projected["checks"], list):
        for check in projected["checks"]:
            print(f"  {check['status'].upper():12} {check['name']} - {check['detail']}")
    elif "kind" in projected and "identifier" in projected:
        print(
            f"  kind={projected['kind']} identifier={projected['identifier']} "
            f"found={projected.get('found', False)}"
        )
        if projected.get("data") is not None:
            print(json.dumps(projected["data"], ensure_ascii=False, indent=2))
    else:
        summary_keys = (
            "success", "updated", "unchanged", "skipped", "failed",
            "source_count", "passage_count", "assertion_count",
            "corpus_version", "graph_version", "warnings",
        )
        summary = " ".join(
            f"{key}={_compact(projected[key])}" for key in summary_keys if key in projected
        )
        if summary:
            print(f"  {summary}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag")
    parser.add_argument("--data-dir", type=Path, default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)

    sync = subparsers.add_parser("sync-zotero")
    sync.add_argument("--collection-key")
    sync.add_argument("--force", action="store_true")
    sync.add_argument("--json", action="store_true", dest="as_json")

    import_parser = subparsers.add_parser("import")
    import_parser.add_argument("paths", nargs="+")
    import_parser.add_argument("--metadata")
    import_parser.add_argument("--json", action="store_true", dest="as_json")

    preflight = subparsers.add_parser("preflight")
    preflight.add_argument(
        "--extraction-mode",
        choices=["rule_only", "hybrid_fast", "full_llm"],
    )
    preflight.add_argument("--extraction-workers", type=int)
    preflight.add_argument("--extraction-batch-size", type=int)
    preflight.add_argument("--extraction-priority-threshold", type=float)
    preflight.add_argument("--extraction-llm-max-passages", type=int)
    preflight.add_argument("--json", action="store_true", dest="as_json")

    build = subparsers.add_parser("build")
    build.add_argument("--force", action="store_true")
    build.add_argument("--resume", action="store_true")
    build.add_argument("--operation-id")
    build.add_argument(
        "--extraction-mode",
        choices=["rule_only", "hybrid_fast", "full_llm"],
    )
    build.add_argument("--extraction-workers", type=int)
    build.add_argument("--extraction-batch-size", type=int)
    build.add_argument("--extraction-priority-threshold", type=float)
    build.add_argument("--extraction-llm-max-passages", type=int)
    build.add_argument("--json", action="store_true", dest="as_json")

    rebuild_graph = subparsers.add_parser("rebuild-graph")
    rebuild_graph.add_argument("--force", action="store_true")
    rebuild_graph.add_argument("--operation-id")
    rebuild_graph.add_argument(
        "--extraction-mode",
        choices=["rule_only", "hybrid_fast", "full_llm"],
    )
    rebuild_graph.add_argument("--extraction-workers", type=int)
    rebuild_graph.add_argument("--extraction-batch-size", type=int)
    rebuild_graph.add_argument("--extraction-priority-threshold", type=float)
    rebuild_graph.add_argument("--extraction-llm-max-passages", type=int)
    rebuild_graph.add_argument("--json", action="store_true", dest="as_json")

    query = subparsers.add_parser("query")
    query.add_argument("query")
    query.add_argument("--top-k", type=int, default=8)
    query.add_argument("--filters")
    query.add_argument("--context")
    query.add_argument("--resume", action="store_true")
    query.add_argument("--operation-id")
    query.add_argument("--json", action="store_true", dest="as_json")
    query.add_argument("--full-json", action="store_true")

    ask = subparsers.add_parser("ask")
    ask.add_argument("query")
    ask.add_argument("--top-k", type=int, default=8)
    ask.add_argument("--filters")
    ask.add_argument("--context")
    ask.add_argument("--operation-id")
    ask.add_argument("--json", action="store_true", dest="as_json")
    ask.add_argument("--full-json", action="store_true")


    verify = subparsers.add_parser("verify")
    verify.add_argument("claim")
    verify.add_argument(
        "--claim-type",
        required=True,
        choices=["OBSERVED", "LITERATURE", "INTERPRETATION"],
    )
    verify.add_argument("--filters")
    verify.add_argument("--context")
    verify.add_argument("--json", action="store_true", dest="as_json")

    status = subparsers.add_parser("status")
    status.add_argument("--json", action="store_true", dest="as_json")

    doctor = subparsers.add_parser("doctor")
    doctor.add_argument("--json", action="store_true", dest="as_json")

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--cases", required=True)
    evaluate.add_argument("--output")
    evaluate.add_argument("--json", action="store_true", dest="as_json")
    evaluate.add_argument("--full-json", action="store_true")

    warmup = subparsers.add_parser("warmup-models")
    warmup.add_argument("--json", action="store_true", dest="as_json")

    inspect_source = subparsers.add_parser("inspect-source")
    inspect_source.add_argument("source_id")
    inspect_source.add_argument("--json", action="store_true", dest="as_json")

    inspect_passage = subparsers.add_parser("inspect-passage")
    inspect_passage.add_argument("passage_id")
    inspect_passage.add_argument("--json", action="store_true", dest="as_json")

    inspect_assertions = subparsers.add_parser("inspect-assertions")
    inspect_assertions.add_argument("passage_id")
    inspect_assertions.add_argument("--json", action="store_true", dest="as_json")
    return parser


async def _run(args: argparse.Namespace) -> int:
    settings_data: dict[str, Any] = {}
    if args.data_dir is not None:
        settings_data["data_dir"] = args.data_dir
    if args.command in {"build", "preflight", "rebuild-graph"}:
        build_overrides = {
            "extraction_mode": args.extraction_mode,
            "extraction_workers": args.extraction_workers,
            "extraction_batch_size": args.extraction_batch_size,
            "extraction_priority_threshold": args.extraction_priority_threshold,
            "extraction_llm_max_passages": args.extraction_llm_max_passages,
        }
        settings_data.update(
            {key: value for key, value in build_overrides.items() if value is not None}
        )
    settings = RagSettings(**settings_data)
    settings.ensure_directories()
    callback = None if args.as_json else ConsoleRenderer()
    service = RagService(settings, progress_callback=callback)
    try:
        if args.command == "sync-zotero":
            result = await service.sync_zotero(args.collection_key, args.force)
        elif args.command == "import":
            result = await service.import_documents(args.paths, _json_object(args.metadata))
        elif args.command == "preflight":
            result = await service.build_preflight()
        elif args.command == "build":
            result = await service.build(
                args.force,
                operation_id=args.operation_id,
                resume=args.resume,
            )
        elif args.command == "rebuild-graph":
            result = await service.rebuild_graph(
                args.force,
                operation_id=args.operation_id,
            )
        elif args.command == "query":
            result = await service.retrieve(
                args.query,
                args.top_k,
                _json_object(args.filters),
                _json_object(args.context),
                operation_id=args.operation_id,
                resume=args.resume,
            )
        elif args.command == "ask":
            result = await service.ask(
                args.query,
                args.top_k,
                _json_object(args.filters),
                _json_object(args.context),
                operation_id=args.operation_id,
            )
        elif args.command == "verify":
            result = await service.verify_claim(
                args.claim,
                args.claim_type,
                _json_object(args.filters),
                _json_object(args.context),
            )
        elif args.command == "status":
            result = await service.status()
        elif args.command == "doctor":
            result = await service.doctor()
        elif args.command == "evaluate":
            result = await service.evaluate(args.cases, args.output)
        elif args.command == "warmup-models":
            result = await service.warmup_models()
        elif args.command == "inspect-source":
            result = await service.inspect_source(args.source_id)
        elif args.command == "inspect-passage":
            result = await service.inspect_passage(args.passage_id)
        elif args.command == "inspect-assertions":
            result = await service.inspect_assertions(args.passage_id)
        else:
            parser_error = f"unsupported command: {args.command}"
            raise RuntimeError(parser_error)
    except (RagError, json.JSONDecodeError, OSError, argparse.ArgumentTypeError) as exc:
        if args.as_json:
            code = exc.code if isinstance(exc, RagError) else "RAG_CONTEXT_INVALID"
            payload = {"status": "failed", "error_code": code, "message": str(exc)}
            print(json.dumps(payload, ensure_ascii=False))
        else:
            code = exc.code if isinstance(exc, RagError) else "RAG_CONTEXT_INVALID"
            print(f"[RAG][FAILED] code={code} message={exc}", file=sys.stderr)
        return 1
    finally:
        await service.close()
    _print_model(
        result,
        as_json=args.as_json,
        full_json=bool(getattr(args, "full_json", False)),
    )
    payload = result.model_dump(mode="json")
    if payload.get("status") == "failed" or payload.get("ok") is False:
        return 1
    return 0


def main() -> None:
    _configure_streams()
    args = build_parser().parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
