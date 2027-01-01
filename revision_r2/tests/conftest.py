import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTHONHASHSEED", "0")

from ecg_r2.r1_resolver import ensure_snapshot_on_path  # noqa: E402

ensure_snapshot_on_path()
FIX = ROOT / "tests" / "fixtures"


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    from ecg_r2.synthetic import make_databases
    root = tmp_path_factory.mktemp("synthetic_data")
    make_databases(root, seconds=45.0, n_svdb=3, n_ptbxl=6, incart_seconds=30.0)
    return root


@pytest.fixture(scope="session")
def settings_factory():
    from ecg_r2.config import load_settings

    def make(out, data_root, r1_out=None):
        s = load_settings(smoke=True, overrides={"r2_outputs": str(out)})
        s.paths.data_root = Path(data_root)
        s.paths.r1_outputs = Path(r1_out) if r1_out else Path(out) / "no_r1"
        s.paths.old_outputs = Path(out) / "no_old"
        s.paths.previous_results = Path(out) / "no_prev"
        s.paths.r1_source = Path(out) / "no_src"
        s.extra["e4_guard_s"] = 3.0
        return s
    return make


@pytest.fixture(scope="session")
def cfg_smoke(tmp_path_factory, settings_factory, synth_root):
    from ecg_r2.config import r1_model_config
    s = settings_factory(tmp_path_factory.mktemp("cfgout"), synth_root)
    return r1_model_config(s)


@pytest.fixture()
def ctx_factory(settings_factory, synth_root, tmp_path):
    def make(r1_out=None):
        import torch
        from experiments.common import Ctx
        from ecg_r2.config import r1_model_config
        from ecg_r2.data import R2Data
        from ecg_r2.status import StatusBook
        out = tmp_path / "out"
        s = settings_factory(out, synth_root, r1_out)
        cfg = r1_model_config(s)
        data = R2Data(s, cfg)
        data.locate()
        return Ctx(settings=s, cfg=cfg, data=data, device=torch.device("cpu"), out=out,
                   status=StatusBook(out / "r2_status.json", smoke=True))
    return make
