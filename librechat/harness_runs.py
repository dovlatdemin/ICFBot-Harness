"""Run Harness jobs for authenticated LibreChat users in the local bridge."""

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from dotenv import dotenv_values

from api import MODELS, configured
from chat_input import MAX_TEXT
from harness import Harness, Run


RUN_ID = re.compile(r"[a-f0-9]{32}")
RETENTION_SECONDS = 2 * 60 * 60
MAX_ACTIVE = 16
MAX_PER_USER = 8
PII_SETTING = "ICFBOT_HARNESS_PII_CHECK"
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def local_harness(*, model):
    value = os.getenv(PII_SETTING)
    if value is None:
        value = dotenv_values(ENV_FILE, encoding="utf-8-sig").get(PII_SETTING)
    return Harness(model=model, pii_check=value != "0")


class RunRequestError(ValueError):
    def __init__(self, status, code):
        super().__init__(code)
        self.status = status


@dataclass
class Job:
    model: str
    touched: float
    run: Run | None = None
    active: bool = True
    decision_step: int | None = None


def view(run):
    result = {
        "status": run.stage, "step": run.step, "stop_reason": run.stop_reason,
        "trace": list(run.trace),
    }
    if run.stage == "done":
        result["answer"] = run.answer
    elif run.stage == "paused":
        pending = run.pending_action
        if pending["kind"] == "tool":
            result["pending"] = {
                "kind": "tool", "tool": pending["tool"],
                "queries": pending["arguments"].get("queries", []),
            }
        else:
            result["pending"] = {"kind": "review", "cases": [
                {"code": run.candidates[case["fact"]][case["index"]]["code"],
                 "title": run.candidates[case["fact"]][case["index"]]["title"],
                 "fact": run.facts[case["fact"]]["evidence"], "reason": case["reason"],
                 "evidence": case["evidence"]}
                for case in run.disputed
            ]}
    return result


class HarnessRuns:
    def __init__(self, factory=Harness):
        self.factory = factory
        self.jobs = {}
        self.lock = Lock()
        self.workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="icf-harness")

    def snapshot(self, job):
        return {"status": "running"} if job.active else view(job.run)

    def perform(self, job, *, text=None, approved=None):
        try:
            harness = self.factory(model=job.model)
            run = harness.start(text) if text is not None else harness.resume(job.run, approved)
        except Exception:
            run = job.run or Run()
            Harness.stop(run, "service_error")
        with self.lock:
            job.run = run
            job.active = False
            job.touched = time.monotonic()

    def request(self, payload):
        if not isinstance(payload, dict):
            raise RunRequestError(400, "invalid_request")
        owner, run_id, operation = (payload.get(key) for key in ("owner", "run_id", "operation"))
        if (not isinstance(owner, str) or not 1 <= len(owner) <= 128 or
                not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id)):
            raise RunRequestError(400, "invalid_request")

        key = owner, run_id
        now = time.monotonic()
        with self.lock:
            self.jobs = {k: job for k, job in self.jobs.items()
                         if job.active or now - job.touched < RETENTION_SECONDS}
            job = self.jobs.get(key)
            if operation == "start":
                return self.start(key, job, payload, now)
            if job is None:
                raise RunRequestError(404, "run_not_found")
            if operation == "resume":
                self.resume(job, payload)
            elif operation != "status":
                raise RunRequestError(400, "invalid_request")
            job.touched = now
            return self.snapshot(job)

    def ensure_capacity(self):
        if sum(job.active for job in self.jobs.values()) >= MAX_ACTIVE:
            raise RunRequestError(429, "busy")

    def start(self, key, job, payload, now):
        if job is not None:
            return self.snapshot(job)
        model, text = payload.get("model"), payload.get("text")
        if (not isinstance(model, str) or model not in MODELS or
                not isinstance(text, str) or not 1 <= len(text.strip()) <= MAX_TEXT):
            raise RunRequestError(400, "invalid_request")
        if not configured(model):
            raise RunRequestError(503, "model_unconfigured")
        self.ensure_capacity()
        previous = [(k, entry) for k, entry in self.jobs.items() if k[0] == key[0]]
        if len(previous) >= MAX_PER_USER:
            finished = [(k, entry) for k, entry in previous
                        if not entry.active and entry.run.stage in {"done", "stopped"}]
            if not finished:
                raise RunRequestError(429, "busy")
            oldest, _ = min(finished, key=lambda pair: pair[1].touched)
            del self.jobs[oldest]
        job = Job(model=model, touched=now)
        self.jobs[key] = job
        self.workers.submit(self.perform, job, text=text.strip())
        return self.snapshot(job)

    def resume(self, job, payload):
        step, approved = payload.get("step"), payload.get("approved")
        if type(step) is not int or type(approved) is not bool:
            raise RunRequestError(400, "invalid_request")
        # A retry cannot approve a different pause or run the same tool twice.
        if job.decision_step == step:
            return
        if job.active or job.run.stage != "paused" or job.run.step != step:
            raise RunRequestError(409, "stale_decision")
        self.ensure_capacity()
        job.active = True
        job.decision_step = step
        self.workers.submit(self.perform, job, approved=approved)


runs = HarnessRuns(local_harness)
