"""Reader for WFDB records stored as .hea + .mat (PhysioNet/CinC 2020 packaging).

The standard PTB-XL release ships `ptbxl_database.csv` plus `records100/`,
`records500/` with .dat signal files. The CinC 2020 repackaging instead ships one
`.hea` text header and one `.mat` signal file per record, with NO metadata CSV -
diagnoses live in the header as `#Dx:` SNOMED-CT codes.

`wfdb.rdrecord` does not read the .mat container reliably, so this module parses
the header directly and loads the matrix with scipy.io.loadmat.

Physical units follow the WFDB spec:  physical = (raw - baseline) / gain
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

# Signal-spec line, e.g.
#   HR00001.mat 16+24 1000.0(0)/mV 16 0 -49 12345 0 I
_SIG_RE = re.compile(
    r"^(?P<file>\S+)\s+(?P<fmt>\S+)\s+"
    r"(?P<gain>[-\d.eE+]+)"
    r"(?:\((?P<baseline>[-\d]+)\))?"
    r"(?:/(?P<units>\S+))?"
    r"(?:\s+(?P<adcres>\d+))?"
    r"(?:\s+(?P<adczero>[-\d]+))?"
    r"(?:\s+(?P<init>[-\d]+))?"
    r"(?:\s+(?P<checksum>[-\d]+))?"
    r"(?:\s+(?P<block>\d+))?"
    r"(?:\s+(?P<desc>.*))?$"
)


@dataclass
class MatRecord:
    name: str
    fs: float
    n_sig: int
    n_samples: int
    sig_names: List[str]
    gains: np.ndarray
    baselines: np.ndarray
    signal_file: str
    dx_codes: List[str] = field(default_factory=list)
    age: Optional[str] = None
    sex: Optional[str] = None

    def to_dict(self) -> Dict:
        return {"name": self.name, "fs": self.fs, "n_sig": self.n_sig,
                "n_samples": self.n_samples, "sig_names": self.sig_names,
                "dx_codes": self.dx_codes, "age": self.age, "sex": self.sex}


def parse_header(hea_path: str | Path) -> MatRecord:
    """Parse a WFDB .hea header, including CinC-style `#Dx:` comment lines."""
    hea_path = Path(hea_path)
    lines = [ln.rstrip("\n") for ln in hea_path.read_text().splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty header: {hea_path}")

    head = lines[0].split()
    if len(head) < 4:
        raise ValueError(f"Malformed header line in {hea_path}: {lines[0]!r}")
    name, n_sig, fs, n_samples = head[0], int(head[1]), float(head[2]), int(head[3])

    sig_names, gains, baselines, sig_file = [], [], [], None
    dx: List[str] = []
    age = sex = None

    for ln in lines[1:]:
        if ln.startswith("#"):
            body = ln.lstrip("#").strip()
            low = body.lower()
            if low.startswith("dx:"):
                dx = [c.strip() for c in body.split(":", 1)[1].split(",") if c.strip()]
            elif low.startswith("age:"):
                age = body.split(":", 1)[1].strip()
            elif low.startswith("sex:"):
                sex = body.split(":", 1)[1].strip()
            continue

        m = _SIG_RE.match(ln.strip())
        if not m:
            continue
        sig_file = sig_file or m.group("file")
        gain = float(m.group("gain") or 200.0)
        if gain == 0:                      # WFDB: 0 means "uncalibrated"
            gain = 200.0
        base = m.group("baseline")
        adczero = m.group("adczero")
        baseline = float(base) if base is not None else float(adczero or 0)
        gains.append(gain)
        baselines.append(baseline)
        sig_names.append((m.group("desc") or f"ch{len(sig_names)}").strip())

    if not gains:
        raise ValueError(f"No signal specification lines parsed from {hea_path}")

    return MatRecord(name=name, fs=fs, n_sig=n_sig, n_samples=n_samples,
                     sig_names=sig_names, gains=np.asarray(gains, dtype=np.float64),
                     baselines=np.asarray(baselines, dtype=np.float64),
                     signal_file=sig_file or f"{name}.mat",
                     dx_codes=dx, age=age, sex=sex)


def read_signal(hea_path: str | Path, header: Optional[MatRecord] = None) -> np.ndarray:
    """Return the physical-unit signal as [n_samples, n_sig] float64."""
    from scipy.io import loadmat

    hea_path = Path(hea_path)
    hdr = header or parse_header(hea_path)
    mat_path = hea_path.parent / hdr.signal_file
    if not mat_path.exists():
        alt = hea_path.with_suffix(".mat")
        if not alt.exists():
            raise FileNotFoundError(
                f"Signal file for {hdr.name} not found (looked for {mat_path} "
                f"and {alt})")
        mat_path = alt

    md = loadmat(str(mat_path))
    key = "val" if "val" in md else next(
        (k for k in md if not k.startswith("__")), None)
    if key is None:
        raise ValueError(f"No signal matrix found in {mat_path}")
    raw = np.asarray(md[key], dtype=np.float64)

    # CinC stores [n_sig, n_samples]; transpose to [n_samples, n_sig]
    if raw.shape[0] == hdr.n_sig:
        raw = raw.T
    elif raw.shape[1] != hdr.n_sig:
        raise ValueError(f"{mat_path}: shape {raw.shape} matches neither "
                         f"n_sig={hdr.n_sig} orientation")

    n = min(raw.shape[1], len(hdr.gains))
    return (raw[:, :n] - hdr.baselines[:n]) / hdr.gains[:n]


def list_records(root: str | Path, limit: Optional[int] = None) -> List[Path]:
    """All .hea files under root, sorted. Sorting keeps sampling reproducible."""
    root = Path(root)
    out = sorted(root.rglob("*.hea"))
    return out[:limit] if limit else out


def scan_dx_codes(hea_paths: Sequence[Path], max_scan: Optional[int] = None
                  ) -> Dict[str, int]:
    """Histogram of SNOMED-CT Dx codes across headers, for empirical verification.

    Use this before trusting any code->class mapping: print the histogram and
    check the frequent codes against the dataset's own documentation.
    """
    from collections import Counter
    c: Counter = Counter()
    for p in (hea_paths[:max_scan] if max_scan else hea_paths):
        try:
            c.update(parse_header(p).dx_codes)
        except Exception:  # noqa: BLE001 - a bad header must not abort the scan
            continue
    return dict(c.most_common())


# --------------------------------------------------------------------------- #
# SNOMED-CT codes used by the PhysioNet/CinC 2020 challenge.
#
# VERIFY THESE against the dataset documentation before publishing anything that
# depends on them. `scan_dx_codes` prints what is actually present so you can
# check that the frequencies are plausible (sinus rhythm should dominate).
# --------------------------------------------------------------------------- #
SNOMED_SINUS_RHYTHM = "426783006"          # sinus rhythm - the "normal" label

SNOMED_LABELS: Dict[str, str] = {
    "426783006": "sinus rhythm",
    "164889003": "atrial fibrillation",
    "164890007": "atrial flutter",
    "270492004": "1st degree AV block",
    "284470004": "premature atrial contraction",
    "63593006":  "supraventricular premature beats",
    "164884008": "ventricular ectopic beats",
    "427172004": "premature ventricular contractions",
    "17338001":  "ventricular premature beats",
    "426177001": "sinus bradycardia",
    "427084000": "sinus tachycardia",
    "164909002": "left bundle branch block",
    "59118001":  "right bundle branch block",
}


def select_sinus_only_records(hea_paths: Sequence[Path],
                              normal_code: str = SNOMED_SINUS_RHYTHM
                              ) -> List[Path]:
    """Records whose ONLY diagnostic code is sinus rhythm.

    This is the CinC-format analogue of `scp_codes == {'NORM'}`. Records carrying
    any additional statement are excluded, so the assumption "every beat in this
    record is class N" is defensible rather than a broadcast record diagnosis.
    """
    keep = []
    for p in hea_paths:
        try:
            hdr = parse_header(p)
        except Exception:  # noqa: BLE001
            continue
        if hdr.dx_codes and set(hdr.dx_codes) == {normal_code}:
            keep.append(p)
    return keep
