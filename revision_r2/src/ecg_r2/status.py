"""Experiment status with the categories required for the reviewer-coverage report.

IMPLEMENTED            code exists and is connected to the runner
TESTED_SYNTHETIC       passed on synthetic WFDB data / synthetic predictions
COMPLETED_REAL_DATA    ran to completion on the real datasets
VALIDATED              completed on real data AND passed the integrity audit (E9)
PARTIAL                some runs / evaluation sets finished, others not
FAILED                 raised an error (traceback recorded)
NOT_APPLICABLE         does not apply in this mode or configuration
REQUIRES_MANUAL_REVIEW finished but with a flagged deviation a person must judge
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Dict, Optional

from .io import atomic_write_json

CATEGORIES = ("IMPLEMENTED", "TESTED_SYNTHETIC", "COMPLETED_REAL_DATA", "VALIDATED", "PARTIAL",
              "FAILED", "NOT_APPLICABLE", "REQUIRES_MANUAL_REVIEW")


class Partial(Exception):
    pass


class NotApplicable(Exception):
    pass


class StatusBook:
    def __init__(self, path: Path, smoke: bool = False):
        self.path = Path(path)
        self.smoke = smoke
        self.data: Dict = json.loads(self.path.read_text()) if self.path.exists() else {}

    def set(self, name: str, status: str, **info):
        assert status in CATEGORIES + ("RUNNING",), status
        d = self.data.get(name, {})
        d.update(info)
        d["status"] = status
        d["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        d["data"] = "synthetic (smoke test)" if self.smoke else d.get("data", "real")
        self.data[name] = d
        atomic_write_json(self.path, self.data)

    def get(self, name: str) -> Dict:
        return self.data.get(name, {})

    def run(self, name: str, fn, *args, **kwargs):
        t0 = time.time()
        self.set(name, "RUNNING", started=time.strftime("%Y-%m-%d %H:%M:%S"))
        try:
            out = fn(*args, **kwargs) or {}
            status = out.pop("_status", None) if isinstance(out, dict) else None
            if status is None:
                status = "TESTED_SYNTHETIC" if self.smoke else "COMPLETED_REAL_DATA"
            self.set(name, status, minutes=round((time.time() - t0) / 60, 2),
                     detail=out.get("_detail") if isinstance(out, dict) else None,
                     traceback=None)
            return out
        except Partial as p:
            self.set(name, "PARTIAL", detail=str(p), minutes=round((time.time() - t0) / 60, 2))
        except NotApplicable as n:
            self.set(name, "NOT_APPLICABLE", detail=str(n))
        except KeyboardInterrupt:
            self.set(name, "PARTIAL", detail="interrupted")
            raise
        except Exception as exc:  # noqa: BLE001
            self.set(name, "FAILED", detail=repr(exc), traceback=traceback.format_exc(),
                     minutes=round((time.time() - t0) / 60, 2))
            print(f"*** {name} FAILED: {exc!r}", flush=True)
        return None
