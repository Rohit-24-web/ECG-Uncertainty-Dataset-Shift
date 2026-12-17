"""Gradio research demonstration.

RESEARCH DEMONSTRATION ONLY - NOT A MEDICAL DIAGNOSTIC DEVICE.

Loads a trained checkpoint plus its frozen rejection policy and shows, per input:
waveform, predicted class, confidence, uncertainty, and the ACCEPT / UNCERTAIN
decision. The threshold is read from the saved experiment result; it is never
recomputed here, so the demo behaves exactly like the reported evaluation.

Run:  python app/gradio_app.py --checkpoint <path.best.pt> --result <result.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.architectures import build_model
from src.uncertainty.mc_dropout import get_score, mc_dropout_predict
from src.utils import get_device, load_config

DISCLAIMER = (
    "**Research demonstration - not a medical diagnostic device.** "
    "Outputs are from a model trained on a public research dataset and must not "
    "be used for clinical decisions."
)


class Predictor:
    def __init__(self, checkpoint: str, result_json: str, config: str):
        self.cfg = load_config(config)
        self.device = get_device()
        with open(result_json) as f:
            self.result = json.load(f)

        variant = self.result.get("variant")
        overrides = {}
        if variant:
            from experiments.run_experiment import ABLATION_VARIANTS
            v = ABLATION_VARIANTS.get(variant, {})
            if "use_attention" in v:
                overrides["use_attention"] = v["use_attention"]
        self.model = build_model(self.result["model"], self.cfg, **overrides)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck.get("model_state", ck))
        self.model.to(self.device).eval()

        pol = self.result["rejection_policy"]
        self.threshold = float(pol["threshold"])
        self.score_name = pol["score_name"]
        self.mc_samples = int(self.result.get("mc_samples", 20))
        self.class_names = list(self.cfg.data.class_names_long)
        self.L = int(self.cfg.representation.input_length)

    # ------------------------------------------------------------------ #
    def _prepare(self, sig: np.ndarray) -> np.ndarray:
        sig = np.asarray(sig, dtype=np.float64).ravel()
        if sig.size == 0:
            raise ValueError("Empty signal.")
        if not np.isfinite(sig).all():
            raise ValueError("Signal contains NaN or infinite values.")
        if sig.size != self.L:
            sig = np.interp(np.linspace(0, sig.size - 1, self.L),
                            np.arange(sig.size), sig)
        lo, rng = sig.min(), sig.max() - sig.min()
        if rng < 1e-8:
            raise ValueError("Signal is constant - nothing to classify.")
        return ((sig - lo) / rng).astype(np.float32)[None, :]

    def predict(self, x: np.ndarray) -> dict:
        unc = mc_dropout_predict(self.model, x, self.device,
                                 mc_samples=self.mc_samples, batch_size=1)
        score = float(get_score(unc, self.score_name)[0])
        idx = int(unc["predictions"][0])
        return {
            "class": self.class_names[idx],
            "confidence": float(unc["confidence"][0]),
            "uncertainty": score,
            "threshold": self.threshold,
            "decision": "ACCEPT" if score <= self.threshold else "UNCERTAIN / REJECT",
            "probs": {self.class_names[i]: float(p)
                      for i, p in enumerate(unc["mean_probs"][0])},
        }


def build_interface(pred: Predictor):
    import gradio as gr
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _plot(sig: np.ndarray):
        t = np.arange(sig.size) / pred.cfg.representation.sampling_rate
        fig, ax = plt.subplots(figsize=(6, 2.4))
        ax.plot(t, sig, lw=1.1)
        ax.set_xlabel("time (s)"); ax.set_ylabel("normalised amplitude")
        ax.set_title("Input beat"); ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig

    def run(text, file_obj):
        try:
            if file_obj is not None:
                raw = np.loadtxt(file_obj.name, delimiter=",").ravel()
            elif text and text.strip():
                raw = np.array([float(v) for v in text.replace("\n", ",").split(",")
                                if v.strip()])
            else:
                return None, "Provide a beat as comma-separated values or a CSV file.", {}
            x = pred._prepare(raw)
        except ValueError as e:
            return None, f"Invalid input: {e}", {}
        except Exception as e:  # noqa: BLE001
            return None, f"Could not read input: {e}", {}

        out = pred.predict(x)
        flag = "✅" if out["decision"] == "ACCEPT" else "⚠️"
        msg = (
            f"### {flag} {out['decision']}\n\n"
            f"| | |\n|---|---|\n"
            f"| Predicted class | **{out['class']}** |\n"
            f"| Confidence | {out['confidence']:.3f} |\n"
            f"| Uncertainty ({pred.score_name}) | {out['uncertainty']:.4f} |\n"
            f"| Rejection threshold | {out['threshold']:.4f} |\n"
            f"| MC-Dropout passes | {pred.mc_samples} |\n\n"
            + ("The model's uncertainty exceeds the validation-derived threshold. "
               "In the intended workflow this beat is routed for manual review "
               "rather than reported as a prediction.\n\n"
               if out["decision"] != "ACCEPT" else "")
            + DISCLAIMER
        )
        return _plot(x[0]), msg, out["probs"]

    def load_example():
        rng = np.random.default_rng(0)
        t = np.linspace(0, 1, pred.L)
        s = np.exp(-((t - 0.12) ** 2) / (2 * 0.03 ** 2))
        s += 0.22 * np.exp(-((t - 0.42) ** 2) / (2 * 0.055 ** 2))
        s += 0.03 * rng.standard_normal(pred.L)
        return ",".join(f"{v:.5f}" for v in s)

    with gr.Blocks(title="Uncertainty-Aware Arrhythmia Classifier") as demo:
        gr.Markdown("# Uncertainty-Aware Arrhythmia Classification")
        gr.Markdown(DISCLAIMER)
        gr.Markdown(
            f"Model **{pred.result['model']}** · trained on MIT-BIH · "
            f"input {pred.L} samples @ {pred.cfg.representation.sampling_rate} Hz · "
            f"threshold frozen from the validation split "
            f"({pred.score_name} ≤ {pred.threshold:.4f})."
        )
        with gr.Row():
            with gr.Column():
                txt = gr.Textbox(label=f"Beat ({pred.L} comma-separated samples; "
                                       "other lengths are resampled)", lines=4)
                up = gr.File(label="…or upload a CSV of one beat",
                             file_types=[".csv", ".txt"])
                with gr.Row():
                    btn = gr.Button("Classify", variant="primary")
                    ex = gr.Button("Load example beat")
            with gr.Column():
                plot = gr.Plot(label="Waveform")
                md = gr.Markdown()
                probs = gr.Label(label="Class probabilities", num_top_classes=5)
        btn.click(run, [txt, up], [plot, md, probs])
        ex.click(load_example, None, txt)
    return demo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="path to *.best.pt")
    ap.add_argument("--result", required=True, help="path to *_result.json")
    ap.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    for p in (args.checkpoint, args.result):
        if not Path(p).exists():
            raise FileNotFoundError(
                f"{p} not found. Train a model first (notebook section 12) - the "
                "demo deliberately refuses to run on an untrained model.")
    pred = Predictor(args.checkpoint, args.result, args.config)
    build_interface(pred).launch(share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
