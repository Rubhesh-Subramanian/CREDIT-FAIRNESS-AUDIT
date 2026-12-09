# Credit Model Fairness Audit

![CI](https://github.com/USERNAME/credit-fairness-audit/actions/workflows/ci.yml/badge.svg)

A credit-approval model can be unfair even when it never sees age or sex. This project audits a credit-risk model for unequal outcomes, finds the **proxy features** that let bias back in, compares two mitigation methods, and writes the results up as a **model card**.

**Stack:** Python · scikit-learn · Fairlearn · pandas · pytest · GitHub Actions
**Data:** [German Credit](https://www.openml.org/d/31) (UCI / OpenML `credit-g`, 1,000 applicants), plus a synthetic generator with controllable bias for tests

## What it checks
| Step | Question |
|---|---|
| **Group metrics** | Do approval rates, true-positive rates (creditworthy people approved) and false-positive rates differ by sex or age group? |
| **Four-fifths rule** | Is any group's approval rate below 80% of the highest group's? This is a common red flag for adverse impact. |
| **Proxy detection** | Which inputs carry information about the protected attribute (mutual information)? Dropping `age` doesn't help if `years_at_address` encodes it. |
| **Mitigation** | What does fairness cost in accuracy, comparing post-processing (group thresholds) against in-processing (a constrained retrain)? |
| **Model card** | Can a non-specialist see the results, the trade-offs and the limits in one document? |

Sex and age are **never model inputs**. They're used only to measure outcomes.

## Example output (synthetic data, built-in bias against under-25s)
```bash
python -m fairness_audit.model_card --data synthetic
```
| method | accuracy | approval rate | approval-rate ratio | equalised-odds gap |
|---|---|---|---|---|
| baseline | 0.694 | 0.864 | 0.784 ⚠️ | 0.201 |
| threshold optimizer | 0.689 | 0.897 | 0.998 | 0.059 |
| exponentiated gradient | 0.682 | 0.883 | 0.985 | 0.044 |

**What this shows:**
- **The baseline fails the four-fifths rule** for under-25s even though age isn't an input. The proxy check correctly ranks `years_at_address` as the top carrier of age information.
- **Both mitigations cut the equalised-odds gap from about 0.20 to about 0.05, for roughly 1 accuracy point.**
- **They are not interchangeable.** The threshold optimizer needs the protected attribute *at decision time*, which is legally difficult in lending. The constrained retrain needs it only during training.

Run on the real dataset with `python -m fairness_audit.model_card --data german`. The generated `MODEL_CARD.md` is the deliverable; commit it alongside the code.

## UK context
Age and sex are protected characteristics under the **Equality Act 2010**, which covers indirect discrimination, the route proxies create. UK GDPR and the ICO's guidance on AI expect fairness to be assessed and documented, and the FCA's Consumer Duty expects firms to avoid foreseeable harm to groups of customers. A model card like this is the kind of evidence those expectations point to.

## Tests
`pytest -q` (7 tests) covers:
- That sensitive attributes never reach the model
- Group-metric maths and the four-fifths flag
- That the audit **detects bias injected** into synthetic labels, and shows a smaller gap when none is injected
- That the proxy check finds the planted proxy
- That both mitigations reduce disparity
- That the model card has its required sections

## Limitations
- German Credit is small, old and German. Its "sex" field comes from a combined marital-status code, so it's suitable for showing the method, not for conclusions about lending.
- Fairness definitions conflict. When base rates differ, equal approval rates and equal error rates can't generally both hold. Choosing between them is a policy decision; the card states which one was optimised.
- Small groups mean noisy estimates. The card prints counts next to every rate.

## What I'd do next
- Bootstrap confidence intervals for each group metric
- Intersectional groups (e.g. young women) where sample size allows
- SHAP explanations to show how proxies drive individual decisions
