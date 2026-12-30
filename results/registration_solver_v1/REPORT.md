# Mirror registration with eight calibration images

**Noether Labs · Technical report · 29 December 2026 · Noether Twin**

The revised solver resolved all 32 shifted fits in a new paired simulation, using 15.9% fewer objective-and-gradient calls across the full 51 cases than the original solver. The old solver rejected 17 of those 32. The agreement threshold stayed fixed at 0.0001 actuator spacings. The benefit came almost entirely from avoiding unnecessary returns to zero. At perfect alignment the revised solver missed the strict no-increase criterion for expected loss. A separate test below examines that trade-off.

## 1 — What the comment revealed

As [@Twu31 pointed out](https://huggingface.co/blog/n01labs/noether-twin-optical-calibration#6b3320f153a3d8b412f3f09b), in the [published experiment](https://huggingface.co/blog/n01labs/noether-twin-optical-calibration#6b3320f153a3d8b412f3f09b), the nine fallbacks at −0.10 pitch made identical predictions to the uncalibrated 128 model. The seven accepted trials averaged −3.530 against that same baseline. At +0.10 the analogous mean was −3.264. These are retrospective subgroup estimates. All 16 belong in each published row.

For every 128 fit we identified the endpoint with the lowest calibration loss before applying the agreement rule. The mean absolute errors below are in actuator spacings. The evaluator knew the true offset. The solver received only the calibration objective. Rejected endpoints were never used as published predictions.

| Noise cohort | Rejected candidates | Accepted candidates |
|---|---:|---:|
| Original, both shifted states | 0.001606 (18) | 0.007493 (14) |
| Fresh solver test, both shifted states | 0.001569 (17) | 0.008810 (15) |

The association recurred, but its size depends on the two chosen offsets, starts and optics. An accurate shift does not guarantee an optimal finite-grid image prediction. Exact physical accuracy is unavailable to the solver.

## 2 — Why the rule rejected close estimates

All five starts in each of the 18 original shifted rejections reached the gradient criterion and were near-best. Their final positions spanned 0.00010164 to 0.00016330 pitch. All exceeded the allowed 0.0001. In all 18 the outer endpoint arose from the ±0.20 start on the side of the shift. In 16, the opposite endpoint came from the ∓0.10 start. In the other two a start at the true offset already satisfied the gradient rule and stayed there. The same rejection occurred without photon noise for both nonzero offsets.

A gradient of magnitude at most 0.000001 allowed a start to stop. Re-evaluating twice at that position confirmed the same gradient without narrowing the spread. Across the extreme endpoints, measured changes in gradient divided by changes in position ranged from 0.010207 to 0.010454 in those 18 cases. At a slope near 0.0103, opposite gradients of ±0.000001 can therefore correspond to about **0.000194 pitch** of separation, almost twice the agreement limit. The local slope calculation explains how the two criteria can disagree. It supplies no global curvature guarantee.

In the original −0.10 trial 13, the extreme endpoints were −0.10016330 and −0.10000000. Their gradients were approximately −8.86 × 10⁻⁷ and +8.02 × 10⁻⁷. Both met the stopping test. The best candidate was −0.10007916, yet the prediction reverted to zero. By contrast trial 09 passed at −0.08165485. The rule assessed how closely the starts agreed. It had no information about which trial's optimum lay closer to the true offset.

### Paired intervention

The revised solver requires a projected gradient no larger than 4 × 10⁻⁷ and starts with inverse curvature 100, close to the reciprocal of the original calibration slopes. The first change makes premature stopping less likely. The second aims to move the first proposal closer to the minimum and reduce the number of iterations. Secant updates, backtracking, five starts, two confirmations, near-best tolerance 10⁻⁸, agreement 10⁻⁴ pitch and the limit of 64 charged calls per start remain unchanged. A separate existing method continued already stationary ambiguous fits, requiring strict observed descent.

| 128 method | Original shifted rejections / 32 | Fresh shifted rejections / 32 | Fresh aligned rejections / 16 | Fresh calls / 51 cases |
|---|---:|---:|---:|---:|
| Original | 18 | 17 | 1 | 1,547 |
| Continue ambiguous fits | 6 | 8 | 1 | 1,852 |
| Change first step only | 6 | 6 | 4 | 1,247 |
| Tighten stopping only | 0 | 0 | 0 | 1,580 |
| Both changes, chosen before testing | 0 | 0 | 0 | 1,301 |

The tighter test alone recovered the fits at an extra cost. The two changes together used fewer calls overall, with no higher count on any matched case. The revised solver needed at most six calls per start. On archived calibration data it used 1,305 calls versus the recorded 1,537. That replay reproduced all original 128 decisions and matched each original endpoint within 10⁻¹¹ pitch. No archived scoring data were used for this intervention.

## 3 — New predictions with every fallback retained

The study fixed the method, seeds, analysis and thresholds locally before acquisition. Every candidate used the same eight calibration images. All predictions were sealed before generating the four scoring images for the unseen actuator. Each state has 16 independent noise draws. Three deterministic checks contribute to the call totals and are excluded from noisy loss means and tests. A negative contrast means lower loss for the first method. Units throughout are Poisson loss differences per incident scoring photon multiplied by 100,000.

| Shift | Original → revised fallbacks | Revised − original 128, mean [approx. 95% CI] | Revised − nominal 128 | Revised − nominal 256 | Revised − revised 256 |
|---|---:|---:|---:|---:|---:|
| −0.10 | 8 → 0 | −1.777 [−2.771, −0.784] | −3.578 | −0.853 | +2.719 |
| Aligned | 1 → 0 | −0.00000654 [−0.00003483, +0.00002174] | +0.01156 | +2.605 | +2.594 |
| +0.10 | 9 → 0 | −1.858 [−2.785, −0.930] | −3.499 | −0.999 | +2.500 |

Each of the 17 recovered shifted trials improved against the original solver. The average changes were −3.555 and −3.302 in the two rescued subgroups. For previously accepted shifted trials the average change in each direction was below 0.00001 in magnitude. Across all trials, the revised 128 beat the uncalibrated 256 in 14/16 at each shift. The revised 256 beat the revised 128 in all 48 noisy cases. The original fitted 256 also retained lower mean loss than revised 128 at each shift, by 0.942 and 0.641. The comparison against an uncalibrated finer grid depends on the solver.

**Prespecified tests.** At −0.10 and +0.10 respectively, paired fallback rescues were 8 and 9 with no losses of accepted fits. Exact one-sided McNemar p-values after Holm adjustment were 0.00781 and 0.00586. Loss wins were 15/16 and 13/16, with exact adjusted one-sided sign-test p-values 0.00104 and 0.01064. These tests concern discordant decisions and win frequencies. The paired t intervals for mean loss are approximate with small, mixed samples. Expected contrasts against the old solver were −1.7724 and −1.9332 on the 512 reference and −1.7719 and −1.9340 on the 1024 reference. Both shifted strata passed the frozen directional criteria.

**Alignment guard failed.** At zero, 11 of 16 observed differences favoured the old solver. The tiny mean observed change favoured the revision, while expected loss increased by 8.07 × 10⁻⁷ and 7.21 × 10⁻⁷ in table units on the two reference grids. The zero-tolerance criterion failed on both. Against leaving a perfectly aligned model alone the revised fit increased mean observed loss by 0.01156. Resolving every fit cannot establish that every fitted offset should be used.

## 4 — Separate test of the decision to apply an offset

After seeing the alignment result we froze a second experiment. It used new noise seeds at the three main states and two additional states at ±0.01 pitch. The numerical solver stayed fixed. For a resolved fit, the rule applied the offset only if twice the improvement in total calibration log likelihood over zero exceeded 9. Otherwise the prediction used zero. The existing zero start and best endpoint supply both values. There is no extra model evaluation. The cutoff is a heuristic, with no guaranteed error rate.

The table reports the guarded 128 model. Each row uses all 16 trials. Brackets on the application rate give exact two-sided 95% binomial intervals. Brackets on the loss difference give approximate paired 95% t intervals. No numerical failures occurred with the revised 128 solver in this cohort.

| Shift | Original fallbacks | Applied [95% interval] | Guarded − original 128 | Guarded − revised 128 without hold | Guarded − nominal 128 |
|---|---:|---:|---:|---:|---:|
| −0.10 | 9 | 16/16 [79.4%, 100%] | −1.918 [−2.868, −0.968] | 0 | −3.580 |
| −0.01 | 0 | 1/16 [0.16%, 30.2%] | +0.02865 [+0.00012, +0.05717] | +0.02865 | −0.00394 |
| Aligned | 0 | 0/16 [0%, 20.6%] | −0.00873 [−0.02348, +0.00602] | −0.00873 | 0 |
| +0.01 | 0 | 3/16 [4.0%, 45.6%] | +0.02349 [−0.00297, +0.04995] | +0.02349 | +0.00273 |
| +0.10 | 7 | 16/16 [79.4%, 100%] | −1.509 [−2.470, −0.548] | 0 | −3.372 |

The second experiment met its descriptive criteria at the three main states. At zero, the guarded prediction exactly matched nominal. The likelihood rule withheld 28 of 32 small offsets. Both reference grids confirmed higher expected loss than the unguarded revised fit at both small shifts. The measured expected penalties were +0.02905 and +0.02429 at 512, +0.02895 and +0.02438 at 1024. A system that must track small drift would pay for the protection at zero. Keep this rule optional.

Across the 51 core cases the solver used 1,297 versus 1,546 calls. The extra 34 weak-shift cases used 878 versus 1,054. All revised 128 fits met the numerical acceptance criteria. On the two ±0.10 states, the original solver's rejected candidates again had smaller mean absolute shift errors (0.001971 vs 0.006113). The outermost endpoint in all 16 rejections again came from the same-side ±0.20 start. This is evidence of how the fixed starting paths interact with the stopping rule. It does not show that noise intrinsically favours inaccurate solutions.

## 5 — Decision and scope

Keep the two solver changes together as an opt-in method for this model. Retain the published baseline. Do not adopt the likelihood cutoff as a default for small drifts. Do not generalise the constant 100 to other parameter scalings, flux regimes or instruments. No turbulence, unknown wavefront, hardware, latency target or control performance was tested. All repetitions within each state vary noise alone. A local freeze gives a record of ordering, without third-party preregistration or external review.

The budget comparison is per method under the same imaging and solver limits. Testing many alternatives costs more than running one method. Historical calibration replay used 7,493 calls across all arms, the first fresh experiment used 10,375, and the second used 6,947. Fresh experiments retained 459 and 425 prediction blocks respectively. The first generated 72 reference images. The second reused only the deterministic reference means for the original states and generated 32 reference images for weak offsets. Both experiments sealed predictions before scoring. Total measured fit time for the first fresh 128 comparison was 4.31 s original and 3.62 s revised, including event logging. Timing is descriptive.

## Evidence checks

The code and evidence archive contains both protocols and analysis scripts, full traces and arrays, CSV reductions, tests, seals and receipts. The optical code matched the six source hashes in the original [acquisition packet](https://huggingface.co/datasets/n01labs/twin-registration-development-v1/tree/57f9c9e6bdbe794d199de4de21692c10d27fcfe3/packet). The original packet was rechecked against its pinned manifest. The primary comparison used the original scoring convention, evaluated directly as a paired difference. A second implementation replayed scalar steps and call charges and compared those results with separately summed image losses. Across 867 fits, 4,335 starting paths and 9,945 paired scoring reductions, the maximum discrepancy was below 1.7 × 10⁻¹⁰ in table units. This verifies arithmetic and traces within the recorded models. It is not independent physical validation.

| Local freeze | SHA-256 |
|---|---|
| Solver comparison | `71efe6d321ab6fd0c654d227897865d45c520fd48a3ca6b295435e9075e1aac4` |
| Application decision | `2c316b0212c46f08fff174a97699304eae27f5ba647efadadfca1c94bdf88468` |
