# Deployment-aware Functional Subspace Repair (DFSR, provisional name)

Follow-up to directional_repair/SSR. Same frozen Qwen2.5-1.5B, original
GroupTaylor mask, exact train/validation/test manifests and evaluation code.
No optimizer or new backbone training. The new arms learn a rank-16 affine
activation correction at block 20. These are new experimental candidates,
not verified improvements or a claim of literature novelty.

## Run on original Pod

Full MMLU-only calibration, all 6 repairs + original OOD benchmark evaluation:

```bash
cd /workspace/Shift_pruning_project
git pull
nohup bash functional_repair/run.sh --ood > /workspace/functional_repair.log 2>&1 &
echo $!
tail -f /workspace/functional_repair.log
```

For a fit/validation-only pilot (no test data examined), then resume with
full evaluation in the same directory:

```bash
bash functional_repair/run.sh --fit-only
# when complete
bash functional_repair/run.sh --ood
```

Optional protected-LM experiment: 64 nonoverlapping WikiText *train* contexts
(with next-token targets) and 32 separate contexts for validation, three additional arms. Since here
WikiText train helps fit/select the correction, its test is in-corpus held-out
LM evaluation, not fully unseen-domain transfer. HellaSwag/PIQA remain
unseen evaluation tasks.

```bash
nohup bash functional_repair/run.sh --ood --lm-calibration 64 \
  --out /workspace/functional_protection_run \
  > /workspace/functional_protection.log 2>&1 &
```

Run one job at a time on the GPU. Original /workspace/ood_fisher_run must
still exist with the locked input archive, manifest and summary files. The
original LoRA adapter files are not used during new calibration/inference.
Uses existing ood_fisher + directional_repair dependencies; SciPy is already
required by the original pipeline. Dense and pruned models coexist during
calibration. All-token gradients and moments can require GB-scale host
memory and temporary CPU linear algebra; full evaluation of 6 (or 9) models
is inference-intensive. This implementation has locally passed syntax and
synthetic mathematical tests only, not a full Qwen GPU run.

## Why change SSR?

SSR locally maximizes trace(P sym(E[e g^T])) for an *oracle* projected
correction -Pe; the separate ridge regression predicts the projection from
student activations, which need not be recoverable from those activations.
It neglects finite-step curvature, input-dependent downstream sensitivity,
and interaction of edits to multiple tokens. A small norm of the residual
or large first-order gain alone does not ensure a deployable repair.

DFSR instead directly optimizes a **shared all-token rank-k repair map**
for local function-space loss, including cross-token interaction in its
coefficient-space Fisher. A second local model is estimated through the
actual clipped adapter, then measured nonlinear KL decides step acceptance.

## Derivation, row-vector convention

Let h be the block output before correction. Use augmented features
x=[(h-mu)/s, 1], centering and RMS scaling fixed from MMLU train. The correction
is x W, rank(W)<=k. The default functional loss per calibration prompt is
mean KL(dense || pruned) at four deterministic output positions. Gradients
are propagated to **all** block-output tokens, not only the four logits.

For prompt j, let g_j be gradient w.r.t. all block tokens of its mean
KL. Estimate score gradients f_j by sampling labels from the current
student distribution independently for the chosen output positions; sum
log probabilities divided by sqrt(number of output positions). Two
independent draws per prompt by default, no true label needed. Conditional
on the teacher-forced prefixes, this estimates the model-distribution
Gauss-Newton/Fisher metric for mean per-position KL. It is NOT generally
the exact Hessian of dense-teacher KL away from the dense distribution.

Define B=mean_prompt(X_j^T G_j),
C=mean_token(x^T x), F=mean_prompt(sum_token(f^T f)) over draws, with
trace-scaled diagonal damping of C,F. A separable local objective is
tr(B^T W)+0.5 tr(W^T C W F). Let T=C^{-1/2} B F^{-1/2},
T_k=L_k diag(sigma) R_k^T, then
W=-C^{-1/2} T_k F^{-1/2}. This is the exact rank-k minimizer of the
specified damped separable quadratic (Eckart-Young), NOT the exact
optimal network repair. Its optimal predicted gain at rank k is
0.5 sum_{i<=k} sigma_i^2; fit_audit.json records the gain spectrum at
multiple ranks and fraction of separable-quadratic gain captured. This
can motivate future layer/rank-budget allocation, but is not yet a
validated predictor of held-out performance. This uses existing natural-gradient, K-FAC and
weighted low-rank optimization ideas.

Write W=V K U^T with V=C^{-1/2}L_k, U=F^{-1/2}R_k. For each context,
A_j=X_j V, D_j=G_j U, S_j=Fscore_j U. The shared coefficient gradient is
ell=mean vec(A_j^T D_j). Curvature uses
q_j=vec(A_j^T S_j)=sum_token vec(a_jt^T s_jt).
H_joint=mean q_j q_j^T. The tokenwise comparison instead sums the outer
products separately per token, discarding cross-token terms. This
preserves contributions of interacting edits under the same shared map,
rather than treating individual activation corrections as independent.
Solve the r^2-dimensional systems with H_shrunk=(1-eta)H+eta I, eta=.25,
to reduce noise/low sample rank. Same V,U for separable/tokenwise/joint.

The final joint_refined arm relinearizes once in actual deployment
coordinates K through the all-token, clipped residual map. A fixed
calibration-only anchor-scale grid [0,.125,.5,1] chooses the anchor.
Compute real K gradients and sampled K-space Fisher at anchor (includes
the clipping Jacobian), solve one damped update, and accept a step from
[0,.125,.5,1] based on **actual calibration KL**. Rank is unchanged.
The final validation-scale grid is shared with other arms. This guarantees
only non-increase on that measured calibration objective relative to its
chosen anchor, not held-out or downstream improvement. Refinement uses more
gradient/forward evaluations than one-shot models; no compute parity claim.

## Optional cross-domain protection (QCQP)

MMLU determines the input/output basis. In that same basis compute ell_L,
H_L on independent WikiText train text. Default LM objective is actual
next-token cross-entropy/NLL at the sampled prediction positions, so it
protects a language modeling objective rather than teacher KL. Optional
--lm-objective kl is a distinct teacher-KL ablation (new output directory).
The protected arm minimizes MMLU local quadratic subject to
ell_L^T k + .5 k^T H_L k <= 0 (no predicted increase of LM loss).
Use PSD shrinkage as above. For a Lagrange multiplier beta >= 0:
k(beta)=-(H_M+beta H_L)^(-1)(ell_M+beta ell_L).
If unconstrained feasible use beta=0; else bisection; zero fallback if no
numerically feasible finite solution. Separate LM validation guard permits
scales only if measured LM loss does not exceed unmodified pruned loss (default
strict; optional guard-tol). Scale zero always feasible. Actual validation loss measured
after clipping, not assumed from quadratic. This is not a universal
no-forgetting guarantee. Sampled-position NLL is not identical to full
sliding-window corpus PPL, and protection on train/validation does not
guarantee test or cross-task retention.

## Matched controls

- signed_ridge: SSR signed error-gradient projector + ridge, using identical
  all-token MMLU calibrations (not the original sampled-position SSR).
- first_order: input-aware low-rank gradient, identity output curvature.
- separable: two-sided damped low-rank fit.
- tokenwise: same separable basis, rank^2 fit ignores cross-token curvature.
- joint: same basis, retains joint prompt score curvature.
- joint_refined: same basis, deployed-parameter relinearization and real
  calibration acceptance (extra compute).
- joint_guarded (optional): exact joint map, LM validation-only guard;
  isolates effect of scale selection from constraint-aware map learning.
- mixed (optional): same basis, fixed weight 1 for LM local objective;
  same LM guard and data as protected.
- protected (optional): enforce LM quadratic functional constraint with
  adaptive dual; same basis and LM guard as mixed/joint_guarded.

All arms have the same deployed rank, single block, clipping (25% of input
hidden L2), final MMLU validation scale grid (0,.0625,.125,.25,.5,1,1.5).
No dense teacher at deployment. Original pruned / FT / Fisher are reference
points rather than matched-compute baselines. Full OOD results are directly
comparable to original locked benchmarks if settings unchanged. The
optional LM groups use extra unlabeled calibration data; do not attribute
their advantage purely to algorithm vs MMLU-only arms. Future confirmatory
experiments should add exact same-rank direct KL training and external
EoRA/RestoreLCC-style baselines, multiple models, seeds and prune ratios.

## Outputs

- fit_audit.json: spectrum, surrogate gains, relative cross-token curvature
  difference, joint curvature rank, measured relinearization trials and
  optional protection dual + predicted functional changes.
- validation_scales.csv and scales.json: measured calibration-independent
  validation scale selection, including protected-domain feasibility.
- repair_comparison.csv, repair_paired_accuracy.csv and repair_paired_ppl.csv
  (PPL only with --ood), per-arm metrics and layer profiles.
- fit.npz: small learned maps and basis; retained on Pod.
- fit-only does not run the test evaluator. Resume exact configuration
  with --ood or without it as desired. Once test evaluation begins do not
  reuse same path for a different evaluation scope or calibration config.

```bash
cd /workspace
tar --exclude='fit.npz' -czf functional_repair_analysis.tar.gz \
  functional_repair_run functional_repair.log
# Optional:
tar --exclude='fit.npz' -czf functional_protection_analysis.tar.gz \
  functional_protection_run functional_protection.log
```

## Related work and limits to novelty

- Martens & Grosse, K-FAC (ICML 2015):
  https://proceedings.mlr.press/v37/martens15.html
- Eschenhagen et al., K-FAC for Modern Neural Network Architectures (NeurIPS 2023):
  https://papers.nips.cc/paper_files/paper/2023/hash/6a6679e3d5b9f7d5f09cdb79a5fc3fd8-Abstract-Conference.html
- EoRA (2024): https://arxiv.org/abs/2410.21271
- RestoreLCC (NeurIPS 2025): https://arxiv.org/abs/2510.21834
- RCPU (ICLR 2026): https://arxiv.org/abs/2510.07782
- LoRA-DA (ICML 2026): https://proceedings.mlr.press/v306/zhang26y.html
- Gradient Episodic Memory (NeurIPS 2017), prior-task loss constraints:
  https://arxiv.org/abs/1706.08840
- Output-aware Residual Stream Pruning (2026 preprint):
  https://arxiv.org/abs/2609.35579

Rank-constrained weighted SVD, natural gradient, Fisher curvature, line search,
activation repair, and convex QCQP are known tools. The proposed research
contribution is how to define and test **deployment-aware, cross-token
functional repair** after pruning with explicit cross-domain functional
protection. Novelty depends on further related-work review and experimental
evidence; this is not a claim of a new underlying numerical optimization
principle.
