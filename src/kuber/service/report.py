"""Daily report generation from journal logs."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Optional


def _read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    return events


def write_daily_report(report_path: Path, journal_path: Path, report_date: date) -> Optional[Path]:
    journal_file = journal_path / f"{report_date.isoformat()}.jsonl"
    events = _read_events(journal_file)
    if not events:
        return None

    signal_events = [e for e in events if e.get("event") == "signals"]
    order_events = [e for e in events if e.get("event") == "orders"]
    execution_events = [e for e in events if e.get("event") == "execution"]
    close_events = [e for e in events if e.get("event") == "close_intraday"]
    rejection_events = [e for e in events if e.get("event") == "rejection"]
    account_events = [e for e in events if e.get("event") == "account_snapshot"]

    report_path.mkdir(parents=True, exist_ok=True)
    report_file = report_path / f"{report_date.isoformat()}.md"

    total_signals = sum(len(e.get("payload", {}).get("top_signals", [])) for e in signal_events)
    total_orders = sum(len(e.get("payload", {}).get("orders", [])) for e in order_events)
    order_tag_counts: dict[str, int] = {}
    signal_scores: list[float] = []
    for event in order_events:
        for order in event.get("payload", {}).get("orders", []):
            tag = order.get("strategy_tag") or "untracked"
            order_tag_counts[tag] = order_tag_counts.get(tag, 0) + 1
            score = order.get("signal_score")
            if isinstance(score, (int, float)):
                signal_scores.append(float(score))
    avg_signal_score = sum(signal_scores) / len(signal_scores) if signal_scores else 0.0

    last_signals = []
    if signal_events:
        last_signals = signal_events[-1].get("payload", {}).get("top_signals", [])[:5]

    with report_file.open("w", encoding="utf-8") as handle:
        handle.write(f"# Kuber Daily Report - {report_date.isoformat()}\n\n")
        handle.write(f"Signals events: {len(signal_events)}\n\n")
        handle.write(f"Signals logged: {total_signals}\n\n")
        handle.write(f"Orders generated: {total_orders}\n\n")
        if order_tag_counts:
            handle.write("Orders by strategy tag:\n\n")
            for tag, count in sorted(order_tag_counts.items()):
                handle.write(f"- {tag}: {count}\n")
            handle.write("\n")
        handle.write(f"Orders submitted: {len(execution_events)}\n\n")
        handle.write(f"Orders rejected: {len(rejection_events)}\n\n")
        handle.write(f"Avg signal score (orders): {avg_signal_score:.3f}\n\n")
        if last_signals:
            handle.write("Latest top signals:\n\n")
            for signal in last_signals:
                handle.write(f"- {signal.get('symbol')}: {signal.get('composite'):.3f}\n")
            handle.write("\n")
        handle.write(f"Account snapshots: {len(account_events)}\n\n")
        handle.write(f"Auto-closed symbols: {len(close_events)}\n\n")

    return report_file
