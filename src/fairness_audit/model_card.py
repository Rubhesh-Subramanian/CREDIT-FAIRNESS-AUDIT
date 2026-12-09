"""Write a model card from audit results, and a CLI to run the whole audit.

    python -m fairness_audit.model_card --data german     # real public dataset
    python -m fairness_audit.model_card --data synthetic
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from .audit import FOUR_FIFTHS, AuditResult, run_audit
from .data import load_german_credit, make_synthetic


def _table(df) -> str:
    return df.to_markdown()


def render(result: AuditResult, dataset: str) -> str:
    g_lines = []
    for name, g in result.groups.items():
        flag = "**fails** the four-fifths rule" if g.fails_four_fifths else "passes the four-fifths rule"
        g_lines += [
            f"### By {name.replace('_', ' ')}",
            "",
            _table(g.by_group),
            "",
            f"- Approval-rate ratio (lowest / highest group): **{g.dp_ratio}**, which {flag} (threshold {FOUR_FIFTHS})",
            f"- Approval-rate difference: {g.dp_difference}; equalised-odds difference: {g.eo_difference}",
            "",
        ]
    return "\n".join([
        "# Model card: credit-risk classifier (audit prototype)",
        "",
        f"*Generated {datetime.now(UTC):%d %B %Y} from `{dataset}` data by `fairness_audit.model_card`.*",
        "",
        "## Intended use",
        ("A research prototype showing how to audit a credit-approval model for unfair outcomes. "
        "**Not for real lending decisions.**"),
        "",
        "## Model",
        ("Logistic regression with standardised numeric and one-hot categorical inputs. Sex and age are "
        "**excluded from the inputs** and used only to measure outcomes by group."),
        "",
        "## Overall performance",
        f"- Test set: {result.n_test} applicants. Accuracy {result.accuracy}, ROC-AUC {result.auc}",
        "",
        "## Fairness by group (test set, threshold 0.5)",
        "",
        *g_lines,
        "## Proxy check",
        ("Inputs carrying the most information about the attribute used for mitigation "
        "(mutual information). Removing a sensitive attribute does not remove its influence if proxies remain."),
        "",
        _table(result.proxies),
        "",
        "## Mitigation trade-offs",
        "",
        _table(result.mitigation.set_index("method")),
        "",
        ("- **threshold_optimizer** adjusts decision thresholds per group on the existing model. It is effective, but "
        "needs the sensitive attribute at decision time, which raises legal questions."),
        ("- **exponentiated_gradient** retrains under an equalised-odds constraint, so the attribute is needed "
        "only during training."),
        "",
        "## Context and limitations",
        ("- In UK law, age and sex are protected characteristics under the Equality Act 2010. Indirect "
        "discrimination through proxies matters as much as direct use. UK GDPR and ICO guidance on AI also "
        "expect fairness to be assessed and documented."),
        ("- The German Credit data is small (1,000 rows), from the 1990s, and its sex field is derived from a "
        "combined marital-status code. Results show the method, not the behaviour of any real lender."),
        ("- Fairness metrics can conflict: equal approval rates and equal error rates generally can't both hold "
        "when base rates differ. Which one matters is a policy decision, not a purely technical one."),
        "- Group sizes are small, so differences should be read alongside the counts above.",
    ])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=["german", "synthetic"], default="synthetic")
    p.add_argument("--out", type=Path, default=Path("MODEL_CARD.md"))
    args = p.parse_args()
    df = load_german_credit() if args.data == "german" else make_synthetic()
    result = run_audit(df)
    args.out.write_text(render(result, args.data), encoding="utf-8")
    print(args.out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
