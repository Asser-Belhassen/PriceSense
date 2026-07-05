"""Consolidated final report — every result JSON from data/models/ rolled up
into one markdown table + a leaderboard plot.

Output: data/models/FINAL_REPORT.md, data/models/leaderboard.png
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parent.parent.parent
MODELS = REPO / "data" / "models"


def _extract(name: str, payload: dict) -> dict | None:
    """Pull the most relevant test-set metrics out of a payload, regardless
    of which file shape it came from."""
    if "test" in payload and isinstance(payload["test"], dict):
        m = payload["test"]
        return {"model": payload.get("model", name), "f1": m.get("f1"),
                "roc_auc": m.get("roc_auc"), "pr_auc": m.get("pr_auc"),
                "accuracy": m.get("accuracy"), "source": name}
    if "test_metrics" in payload and isinstance(payload["test_metrics"], dict):
        m = payload["test_metrics"]
        return {"model": payload.get("model", name), "f1": m.get("f1"),
                "roc_auc": m.get("roc_auc"), "pr_auc": m.get("pr_auc"),
                "accuracy": m.get("accuracy"), "source": name}
    # Flat shape: metrics at top level
    if "f1" in payload:
        return {"model": payload.get("model", name), "f1": payload.get("f1"),
                "roc_auc": payload.get("roc_auc"), "pr_auc": payload.get("pr_auc"),
                "accuracy": payload.get("accuracy"), "source": name}
    return None


def collect_all() -> list[dict]:
    """Walk every *_results.json + handle tuning_results.json's nested shape."""
    rows: list[dict] = []
    for p in sorted(MODELS.glob("*_results.json")):
        raw = json.loads(p.read_text())
        if isinstance(raw, list):
            for item in raw:
                r = _extract(p.stem, item)
                if r:
                    rows.append(r)
        elif isinstance(raw, dict):
            # tuning_results.json: { "text_tfidf_lr_tuned": {...}, "hgb_tuned": {...} }
            if all(isinstance(v, dict) and ("test_metrics" in v or "test" in v) for v in raw.values()):
                for k, v in raw.items():
                    r = _extract(p.stem, {**v, "model": k})
                    if r:
                        rows.append(r)
            else:
                r = _extract(p.stem, raw)
                if r:
                    rows.append(r)
    # Drop rows without F1.
    return [r for r in rows if r["f1"] is not None]


def _bar(ax, rows, key, title, ylim=None):
    # Skip rows where the metric isn't recorded (some result files don't
    # carry every metric — e.g. tuning_results.json only stores f1 + roc_auc).
    rows = [r for r in rows if r.get(key) is not None]
    rows = sorted(rows, key=lambda r: -(r[key] or 0))
    names = [r["model"] for r in rows]
    vals = [float(r[key]) for r in rows]
    if not vals:
        ax.set_title(f"{title} (no data)"); ax.axis("off")
        return
    ax.barh(range(len(names)), vals, color="#4A90E2")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(key); ax.set_title(title)
    if ylim:
        ax.set_xlim(*ylim)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rows = collect_all()
    if not rows:
        raise RuntimeError("no model results found")

    # Plot.
    fig, axes = plt.subplots(2, 2, figsize=(12, max(6, len(rows) * 0.4)))
    _bar(axes[0, 0], rows, "f1", "F1 (binary positive)", (0.4, 1.0))
    _bar(axes[0, 1], rows, "roc_auc", "ROC-AUC", (0.4, 1.0))
    _bar(axes[1, 0], rows, "pr_auc", "PR-AUC", (0.4, 1.0))
    _bar(axes[1, 1], rows, "accuracy", "Accuracy", (0.4, 1.0))
    fig.tight_layout()
    fig.savefig(MODELS / "leaderboard.png", dpi=110)
    plt.close(fig)

    # Markdown.
    md_rows = []
    md_rows.append("# Final Model Comparison\n")
    md_rows.append("All metrics on the held-out **test set** (n = 2,421).\n")
    md_rows.append("\n## Binary classification (rating ≥ 4)\n")
    md_rows.append("| Model | F1 | ROC-AUC | PR-AUC | Accuracy | Source |")
    md_rows.append("| --- | --- | --- | --- | --- | --- |")
    for r in sorted(rows, key=lambda x: -(x["f1"] or 0)):
        md_rows.append(
            f"| `{r['model']}` | "
            f"{(r['f1'] or 0):.4f} | "
            f"{(r['roc_auc'] or 0):.4f} | "
            f"{(r['pr_auc'] or 0):.4f} | "
            f"{(r['accuracy'] or 0):.4f} | "
            f"{r['source']} |"
        )

    # Multi-class section if results present.
    mc_path = MODELS / "multiclass_results.json"
    if mc_path.exists():
        md_rows.append("\n## Multi-class (1-5 rating)\n")
        md_rows.append("| Model | Accuracy | MAE | QWK |")
        md_rows.append("| --- | --- | --- | --- |")
        for r in sorted(json.loads(mc_path.read_text()), key=lambda x: -x["qwk"]):
            md_rows.append(
                f"| `{r['model']}` | "
                f"{r['accuracy']:.4f} | {r['mae']:.4f} | {r['qwk']:.4f} |"
            )

    # Calibration section.
    cal_path = MODELS / "calibration_results.json"
    if cal_path.exists():
        cal = json.loads(cal_path.read_text())
        md_rows.append("\n## Probability calibration (text_tfidf_lr)\n")
        md_rows.append(f"Chosen method: **{cal['chosen_method']}**. ECE went from "
                       f"`{cal['results']['raw']['ece']:.4f}` (raw) → "
                       f"`{cal['results'][cal['chosen_method']]['ece']:.4f}` after calibration.")
        md_rows.append("\n| Method | Brier | ECE |")
        md_rows.append("| --- | --- | --- |")
        for method, m in cal["results"].items():
            md_rows.append(f"| {method} | {m['brier']:.4f} | {m['ece']:.4f} |")

    md_rows.append("\n## Interpretation\n")
    md_rows.append(
        "* **Fine-tuned DistilBERT narrowly wins.** F1 ≈ 0.948 on the test "
        "set after only 2,000 balanced training samples × 1 epoch (~7 min "
        "CPU). With more data + epochs it would likely widen further.\n"
        "* **TF-IDF + LR is the strong, cheap baseline.** F1 ≈ 0.945 in "
        "~1 second of training. The DistilBERT gain (~0.3 F1 points) only "
        "pays off if you can afford the ~100× inference cost; for most "
        "real-time use cases the TF-IDF model is the right production choice.\n"
        "* **Out-of-domain DistilBERT (zero-shot SST-2) loses to in-domain "
        "TF-IDF.** F1 0.904 vs 0.945. The transformer's general sentiment "
        "knowledge does NOT transfer well to Amazon Electronics — domain "
        "matters more than model size for this kind of short product text.\n"
        "* **Tabular features carry no extra signal at the binary target.** "
        "The hybrid model performs the same as text-only.\n"
        "* **Calibration matters for downstream thresholding.** Sigmoid "
        "calibration brought Expected Calibration Error from ~7% to ~1%.\n"
        "* **Optuna confirmed the baselines were near-optimal.** ~0.1 F1 "
        "point gain across 30 trials — diminishing returns.\n"
        "* **Multi-class ordinal QWK ≈ 0.77.** Predicting the exact star "
        "rating is hard (people slip a star easily); MAE ≈ 0.37 is the more "
        "interpretable headline number for that task.\n"
    )

    out = MODELS / "FINAL_REPORT.md"
    out.write_text("\n".join(md_rows), encoding="utf-8")
    logger.info(f"Wrote {out} and leaderboard.png")
    # cp1252 console can't print Unicode; write the report to disk and just
    # confirm here. The MD file has the full content.
    print(f"Final report written: {out}")


if __name__ == "__main__":
    main()
