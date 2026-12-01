# When does Dreamer improve root-cause diagnosis?

The primary comparison is **Qwen + Dreamer versus the same Qwen alone on the same incidents**. We count both directions: how often Dreamer’s advice corrects a Qwen error and how often it changes a correct answer to a wrong one. Top-1 means the injected root service was the first choice.

## Findings

**RCAEval (9/9 cohorts complete).** Of 555 incidents, BARO ranked the root first on 327, Qwen on 438, Qwen with original Dreamer on 440, and Qwen with enhanced Dreamer on 468. Enhanced advice corrected 38 and broke 8 Qwen diagnoses. Standalone Dreamer moved from 270 to 435 correct.

**External Sock Shop archives (4/4 cohorts complete).** Of 684 incidents, BARO ranked the root first on 263, Qwen on 316, Qwen with original Dreamer on 311, and Qwen with enhanced Dreamer on 334. Enhanced advice corrected 38 and broke 20 Qwen diagnoses. Standalone Dreamer moved from 143 to 216 correct.

Counts weight each incident equally within its group. The dataset rows show how effects vary.

## How the experiments got here

| Question | Prior observation | What it motivated |
|---|---|---|
| Can a learned ranking help a language model? | On RE2 Online Boutique, Qwen rose from 27/30 to 29/30 with Dreamer. On RE3 Online Boutique, it rose from 29/30 to 30/30 even though Dreamer alone got 10/30. [RE2 experiment](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#09ce8dd74bc6) · [RE3 experiment](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#ba555ac142ba) | Measure assistance separately from Dreamer's own accuracy. |
| Does that transfer? | On RE2 Train Ticket, assistance moved Qwen from 22/30 to 23/30. On RE3, Qwen was already 30/30 while frozen Dreamer fell to 3/30. [RE2 experiment](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#cd9793205aa4) · [RE3 experiment](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#2a92b0a03bc5) | Track ceiling effects and harmful overrides. |
| Did metric availability influence the model? | Replacing all presence flags with RE2 training averages moved standalone Dreamer from 159 to 284 correct on 375 RE1 incidents, from 85 to 87 on 90 RE2 incidents, and from 26 to 64 on 90 RE3 incidents. [Nine presence-indicator replays](#presence-indicator-replays) | Test the same transformation everywhere, including collections outside RCAEval. |
| Do stronger symptoms identify the cause? | On one CPU/memory collection telemetry corrected 16 diagnoses and lost none. On TVDiag network faults it corrected 9 and lost 10. A paired trace distinguished Front-end from User on a controlled two-candidate test, gaining 4 and losing none. [CPU/memory](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#bd8b69474baa) · [Network faults](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#4af9fe5f6d58) · [Trace experiment](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#43bf2211eab8) | Keep the four-method benchmark metrics-only. Report the trace mechanism as a separate experiment. |

### Presence-indicator replays

Each historical report compares original, disk-only, non-disk-only, and all-indicator inputs with the same frozen model. Study and replay links open in the Experiments UI and require an authorized lab sign-in.

| Suite | Online Boutique | Sock Shop | Train Ticket |
|---|---|---|---|
| RE1 | [RE1-OB](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#53a53f011341) | [RE1-SS](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#ccc69137d973) | [RE1-TT](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#d2123f72f7db) |
| RE2 | [RE2-OB](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#b0e9802fa046) | [RE2-SS](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#69e492a33698) | [RE2-TT](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#41e599ff68a8) |
| RE3 | [RE3-OB](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#46a973a06be9) | [RE3-SS](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#e3e1bcac3a33) | [RE3-TT](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#f8ece70d20d9) |

## Study design

Each cohort has two conditions. **Original** uses observed metric presence. **Enhanced** replaces only Dreamer's availability flags in each window with that system's RE2 training means. The measured values, service candidates, injection anchors and frozen model weights stay fixed. This avoids selecting the best mask separately for each dataset. The experiments use two RE2-trained Dreamer seeds per system with their frozen diagnosis readouts. RE2 tests only held-out repetitions.

Every condition reports BARO, Qwen on the AMD, Qwen given Dreamer's top five available candidates, and Dreamer alone. All observed services are eligible. Qwen receives the same telemetry and instructions across paired calls. Only the advisory ranking changes. Identical prompts share one new response across rounds. BARO runs once per scorable case and is common to both. Qwen and BARO receive no target label or case name. Rank files are sealed before scoring. Top-3 and the per-case predictions are available in each completed UI report. Only two services are eligible in the live lab, so its top-3 score is uninformative.

The nine RCAEval cohorts cover all 555 evaluation incidents. The four external archives contain 684 labeled incidents: FEUP (400), OpenNetAI (94), legacy CPU/memory (50) and TVDiag (140). The live lab adds 8 controlled network scenarios. Insufficient coverage counts as a miss for all four methods: 2 RE1 Online Boutique, 47 FEUP and 2 OpenNetAI cases. Repeated injections, common references and different candidate counts limit comparisons across collections. RE1–RE3 and these external archives have appeared in prior development. These are retrospective paired comparisons, not a prospective generalization test.

The AMD endpoint identified its model as Qwen3.6-35B-A3B-Q8_0 (server build b1-876a432). Decoding used temperature 0 and seed 8172. Historical scores provide context only: the prior RE2 Online Boutique Qwen run scored 27/30 and the new unassisted control scored 28/30. Each assistance gain below uses its own fresh, matched control.

Repeat any row with the [parameterized runner](../../README.md#repeat-an-experiment). A fresh two-condition repeat on the eight-case lab reproduced BARO (8/8), standalone Qwen (4/8), and standalone Dreamer (4/8). Assisted Qwen scored 7/8 in both conditions, versus 8/8 in the published pair. The fixed decoding settings did not guarantee identical Qwen answers across invocations. The tables below retain the originally published results.

## New paired runs

28 of 28 completed reports verified in the Experiments store. Scores are correct first choices. Gains and losses compare assisted Qwen with unassisted Qwen.

### RCAEval

| Dataset | Condition / experiment | Cases | BARO | Qwen | Qwen + Dreamer | Dreamer | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RE1-OB | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#01b6bf9faefc) | 125 | 90 | 83 | 87 | 35 | 12 | 8 |
| RE1-OB | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#cde56fff046e) | 125 | 90 | 83 | 87 | 64 | 9 | 5 |
| RE1-SS | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#e133dadec551) | 125 | 104 | 104 | 95 | 54 | 0 | 9 |
| RE1-SS | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#485cf5de237c) | 125 | 104 | 104 | 109 | 108 | 7 | 2 |
| RE1-TT | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#928394f66339) | 125 | 74 | 85 | 91 | 70 | 11 | 5 |
| RE1-TT | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#1e80acf87add) | 125 | 74 | 85 | 105 | 112 | 20 | 0 |
| RE2-OB | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#0d43e25504b3) | 30 | 3 | 28 | 29 | 28 | 1 | 0 |
| RE2-OB | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#4255e99f5879) | 30 | 3 | 28 | 29 | 30 | 1 | 0 |
| RE2-SS | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#03aaeb13e946) | 30 | 5 | 27 | 27 | 30 | 0 | 0 |
| RE2-SS | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#275e7a5ebc15) | 30 | 5 | 27 | 26 | 28 | 0 | 1 |
| RE2-TT | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#9f05e1d58786) | 30 | 25 | 22 | 22 | 27 | 0 | 0 |
| RE2-TT | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#0eccdd823d27) | 30 | 25 | 22 | 23 | 29 | 1 | 0 |
| RE3-OB | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#613b46f3d7ed) | 30 | 0 | 30 | 30 | 10 | 0 | 0 |
| RE3-OB | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#f81b6c582d20) | 30 | 0 | 30 | 30 | 16 | 0 | 0 |
| RE3-SS | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#5c3cf636a559) | 30 | 0 | 29 | 29 | 13 | 1 | 1 |
| RE3-SS | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#9adc560664a7) | 30 | 0 | 29 | 29 | 21 | 0 | 0 |
| RE3-TT | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#b501e41468d6) | 30 | 26 | 30 | 30 | 3 | 0 | 0 |
| RE3-TT | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#a3d71134fa42) | 30 | 26 | 30 | 30 | 27 | 0 | 0 |

### External Sock Shop archives

| Dataset | Condition / experiment | Cases | BARO | Qwen | Qwen + Dreamer | Dreamer | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PORTO-SS | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#f2b092d2cafc) | 400 | 164 | 200 | 199 | 71 | 15 | 16 |
| PORTO-SS | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#3627cfa67507) | 400 | 164 | 200 | 214 | 122 | 27 | 13 |
| OPENNET-SS | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#2f8b94e96fff) | 94 | 31 | 46 | 45 | 17 | 5 | 6 |
| OPENNET-SS | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#a7e4ac1c705d) | 94 | 31 | 46 | 51 | 30 | 5 | 0 |
| LEGACY-SS | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#d4b4c9a067fe) | 50 | 48 | 48 | 50 | 33 | 2 | 0 |
| LEGACY-SS | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#b64349135110) | 50 | 48 | 48 | 50 | 49 | 2 | 0 |
| TVDIAG-SS | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#dbad4f13f7f3) | 140 | 20 | 22 | 17 | 22 | 6 | 11 |
| TVDIAG-SS | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#31f37f9dde36) | 140 | 20 | 22 | 19 | 15 | 4 | 7 |

### Controlled two-service lab

| Dataset | Condition / experiment | Cases | BARO | Qwen | Qwen + Dreamer | Dreamer | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| TRACE-PAIR-SS | [Original](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#54d13847b67d) | 8 | 8 | 4 | 8 | 4 | 4 | 0 |
| TRACE-PAIR-SS | [Enhanced](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#8e2bd4276df5) | 8 | 8 | 4 | 8 | 4 | 4 | 0 |

### Reading the result

On 13 published archive cohorts with original inputs, Dreamer advice improved Qwen on 4, reduced accuracy on 4, and tied on 5.

On 13 published archive cohorts with enhanced inputs, Dreamer advice improved Qwen on 8, reduced accuracy on 2, and tied on 3.

Among 13 archives with both rounds complete, changing the flags improved assisted Qwen on 6, hurt on 1 and tied on 6.

The largest original increase in assisted top-1 among completed archives was RE1-TT (+4.8 percentage points). Qwen changed from 85/125 to 91/125. [Experiment](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#928394f66339)

The largest original decrease in assisted top-1 among completed archives was RE1-SS (-7.2 percentage points). Qwen changed from 104/125 to 95/125. [Experiment](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#e133dadec551)

The largest enhanced increase in assisted top-1 among completed archives was RE1-TT (+16.0 percentage points). Qwen changed from 85/125 to 105/125. [Experiment](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#1e80acf87add)

The largest enhanced decrease in assisted top-1 among completed archives was RE2-SS (-3.3 percentage points). Qwen changed from 27/30 to 26/30. [Experiment](https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#275e7a5ebc15)

Stronger standalone Dreamer rankings did not raise assisted top-1 on RE1-OB, RE2-OB, RE3-OB, RE3-SS, RE3-TT, LEGACY-SS.

### When correct advice reaches Qwen

Enhanced round, scored incidents only. The repair column counts Qwen errors it corrected when Dreamer ranked the root first. The loss column counts correct Qwen diagnoses it lost when Dreamer ranked a different service first. The final column counts cases where both standalone methods missed but assisted Qwen succeeded. These are descriptive comparisons within the completed cohorts.

| Cohort | Repaired / opportunities | Lost / at risk | Both alone missed, assisted correct |
|---|---:|---:|---:|
| External archives | 15/65 | 19/165 | 23 |
| RE1 | 33/54 | 6/42 | 3 |
| RE2 | 2/11 | 1/1 | 0 |
| RE3 | 0/0 | 0/25 | 0 |
| Two-service lab | 4/4 | 0/4 | 0 |
