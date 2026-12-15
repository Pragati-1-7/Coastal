"""Notification channels. Secrets are read from environment variables only."""
from __future__ import annotations

import json
import os
import smtplib
from email.message import EmailMessage
from pathlib import Path

import requests


class Notifier:
    def __init__(self, cfg: dict, outbox_dir: Path, store):
        self.cfg = cfg
        self.outbox = outbox_dir
        self.outbox.mkdir(parents=True, exist_ok=True)
        self.store = store

    def send(self, incident_id: int, authority: dict, subject: str, body: str,
             attachment: Path | None = None, escalate: bool = False) -> list[dict]:
        recipient = authority.get("escalation_email") if escalate else authority.get("email")
        results = []
        for ch in self.cfg.get("channels", ["console"]):
            try:
                detail = getattr(self, f"_{ch}")(recipient, subject, body, attachment, incident_id)
                ok = True
            except Exception as e:  # a failing channel must not break the pipeline
                detail, ok = f"{type(e).__name__}: {e}", False
            self.store.log_notification(incident_id, ch, recipient, ok, detail)
            results.append({"channel": ch, "recipient": recipient, "ok": ok, "detail": detail})
        return results

    def _console(self, to, subject, body, attachment, incident_id):
        line = "=" * 70
        print(f"\n{line}\nNOTIFY -> {to}\n{subject}\n{line}\n{body}\nImage: {attachment}\n{line}\n")
        return "printed"

    def _outbox(self, to, subject, body, attachment, incident_id):
        f = self.outbox / f"incident_{incident_id}_{len(list(self.outbox.glob('*.json')))}.json"
        f.write_text(json.dumps({"to": to, "subject": subject, "body": body,
                                 "attachment": str(attachment) if attachment else None},
                                ensure_ascii=False, indent=2), encoding="utf-8")
        return str(f)

    def _email(self, to, subject, body, attachment, incident_id):
        e = self.cfg["email"]
        host = os.environ.get(e["smtp_host_env"])
        if not host:
            raise RuntimeError(f"{e['smtp_host_env']} not set")
        msg = EmailMessage()
        msg["From"] = os.environ.get(e["smtp_user_env"], "plastify@localhost")
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)
        if attachment and Path(attachment).exists():
            msg.add_attachment(Path(attachment).read_bytes(), maintype="image", subtype="jpeg",
                               filename=Path(attachment).name)
        with smtplib.SMTP(host, int(os.environ.get(e["smtp_port_env"], 587)), timeout=30) as s:
            s.starttls()
            user, pw = os.environ.get(e["smtp_user_env"]), os.environ.get(e["smtp_pass_env"])
            if user and pw:
                s.login(user, pw)
            s.send_message(msg)
        return "sent"

    def _webhook(self, to, subject, body, attachment, incident_id):
        url = os.environ.get(self.cfg.get("webhook_url_env", ""), "")
        if not url:
            raise RuntimeError("webhook URL env var not set")
        r = requests.post(url, json={"incident_id": incident_id, "to": to, "subject": subject,
                                     "text": body}, timeout=20)
        r.raise_for_status()
        return f"HTTP {r.status_code}"
