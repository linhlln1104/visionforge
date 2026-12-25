"""Send on the alerts a person called back on the second look page.

    python projects/alert-review/call_back.py sample_answers.json
    python projects/alert-review/call_back.py answers.json --events outputs/gate/cam1_events.jsonl

The page saves its answers to a file. Every set-aside alert that was answered "Yes, call it back"
goes to the webhook (``VISIONFORGE_WEBHOOK_URL``) with its original type, severity and time and is
then added to the run's event log. What is in the log is not sent again, so a second run only sends
what is new or did not arrive. ``--log-only`` adds to the log without sending.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path

from pipeline import SET_ASIDE_EVENT, AlertReviewConfig

from core.config import WebhookConfig, load_config
from core.events import WebhookSender, to_json

HERE = Path(__file__).resolve().parent
CALLED_BACK = "called back"
WAIT_S = 60.0
"""Wait at most this long for one alert, retries included."""


def called_back(events: list[dict], answers: Mapping[str, Mapping]) -> list[dict]:
    """The event to send for every set-aside alert the person says was real."""
    known = {event["id"] for event in events}
    sent = []
    for event in events:
        answer = answers.get(event["id"]) or {}
        name = f"{event['id']}-back"
        if event["type"] != SET_ASIDE_EVENT or answer.get("a") != "real" or name in known:
            continue
        values = dict(event["values"])
        kind, severity = values.pop("original_type"), values.pop("original_severity")
        values["review"] = {**values["review"], "decision": CALLED_BACK, "by": answer.get("by", ""),
                            "note": answer.get("n", ""), "called_back_at": answer.get("when", "")}
        message = event["message"].split(" - looks like: ")[0]
        sent.append({**event, "id": name, "type": kind, "severity": severity,
                     "message": f"{message} - {CALLED_BACK}", "values": values})
    return sent


def call_back(answers_path: Path, events_path: Path, webhook: WebhookConfig, *,
              send: bool = True, environ: Mapping[str, str] = os.environ,
              opener: Callable | None = None) -> tuple[list[dict], list[dict]]:
    """Send the called-back alerts and add them to the log: ``(added, not delivered)``."""
    answers = json.loads(answers_path.read_text(encoding="utf-8"))["answers"]
    lines = events_path.read_text(encoding="utf-8").splitlines()
    added, failed = [], []
    for alert in called_back([json.loads(line) for line in lines if line.strip()], answers):
        if send and not deliver(alert, webhook, environ, opener):
            failed.append(alert)
            continue
        with events_path.open("a", encoding="utf-8", newline="\n") as log:
            log.write(to_json(alert) + "\n")
        added.append(alert)
    return added, failed


def deliver(alert: dict, webhook: WebhookConfig, environ: Mapping[str, str],
            opener: Callable | None) -> bool:
    secret = environ.get(webhook.secret_env) or None if webhook.secret_env else None
    sender = WebhookSender(environ.get(webhook.url_env) or None, webhook, secret=secret,
                           opener=opener)
    sender.send(alert)
    sender.close(WAIT_S)
    return sender.sent == 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("answers", type=Path, help="the file saved by the page")
    parser.add_argument("--events", type=Path,
                        help="event log of the run (default: the one named in the answers, in "
                             "this project's output folder)")
    parser.add_argument("--log-only", action="store_true",
                        help="add them to the event log, send nothing")
    args = parser.parse_args()
    config = load_config(HERE / "config.yaml", AlertReviewConfig)
    webhook = config.events.webhook
    try:
        named = json.loads(args.answers.read_text(encoding="utf-8"))["events"]
    except (OSError, ValueError, KeyError, TypeError):
        parser.error(f"not a file of answers from the second look page: {args.answers}")
    events = args.events or config.output_dir / Path(named).name
    if not events.is_file():
        parser.error(f"no such event log: {events} (give it with --events)")
    if not (args.log_only or webhook.dry_run or os.environ.get(webhook.url_env)):
        parser.error(f"{webhook.url_env} is not set: set it, or use --log-only")
    added, failed = call_back(args.answers, events, webhook, send=not args.log_only)
    for alert in added:
        print(f"{alert['video_s']:7.2f} s  {alert['type']} ({alert['severity']})  "
              f"{alert['message']}")
    if added:
        print(f"{len(added)} {'added to' if args.log_only else 'sent and added to'} {events}")
    elif not failed:
        print("nothing new to call back")
    if failed:
        raise SystemExit(f"{len(failed)} not delivered; run this again to retry")


if __name__ == "__main__":
    main()
