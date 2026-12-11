# patch_library – the patch library

Method reference for the scripts in this folder. Step-by-step instructions are in the [top-level README](../README.md); every script lists its options with `--help`.

## What a patch is

A patch is a LoRA adapter stored as weight changes: the factors A and B and their scale, with ΔW = scale · B·A (exactly what PEFT's merge adds). The classifier head stays frozen by default (`--condition lora_only`), so a patch is purely low-rank. A composed model is the base weights plus the changes of any subset of the library, so a patch is added by one training run and removed without any training.

```
results/patch_library/<model>/<source>/
  library.json          base model + fingerprint; per patch: attack or threat, rank, seed, training
                        settings, accuracy alone, check that the stored patch reproduces the trained model
  patches/<name>.pt     LoRA factors (+ dense deltas for modules trained in full)
  grams/<name>.pt       layer-input statistics, only needed by the regmean merge
  eval/<name>/          one folder per evaluation
  runs/                 config.json of each training run
  _work/<patch>/        epoch checkpoints of interrupted runs
```

A library belongs to one base checkpoint (checked by fingerprint); patches from another base are refused. Patch names are `<attack>_r<rank>[_<tag>]` or `at_<threat>_r<rank>[_<tag>]`; `--tag` lets one library hold variants of the same patch. Training an existing name is refused: `--resume` keeps it, `--overwrite` retrains it.

Supported `--model_type` values: `deit3_base`, `swinv2_base`, `dinov2_base`, `resnet50`, `convnext_tiny`. CNN patches include Conv2d LoRA layers, and BatchNorm statistics stay frozen during training so the stored patch reproduces the trained model.

## Two kinds of patch (`library_train.py`)

**Known-attack patches** (`--attacks NAME ...`) train on clean images plus the stored examples of one attack, which were generated against the base model. They restore accuracy on that attack's examples. They do not make the model robust: an attacker who targets the patched model is not stopped. `--attacks clean` trains a control patch on clean images only.

**Robust patches** (`--mode adversarial --threats NAME ...`) attack every training batch against the model being trained, and only the patch learns (adversarial training restricted to the LoRA factors). There is one patch per threat model:

| `--threats` | Attack during training (evaluation) |
|---|---|
| `linf` | PGD L∞ 8/255, step 2/255, random start, 5 steps (10) |
| `linf_fast` | FGSM with random start, step 10/255 (PGD-10); about 3x cheaper |
| `l2` | PGD L2 ε = 1.0, 5 steps (10) |
| `patch` | per-image square or circle patch, side 10–25 % of the image, random position, any colour, 5 steps (20) |
| `l2_3`, `patch_large`, `linf_16` | harder presets: L2 radius 3, patch side 25–40 %, L∞ 16/255 |

The loss is `(1 − clean_weight) · CE(adversarial) + clean_weight · CE(clean)` (default 0.5). The best epoch is the one with the highest robust accuracy on `--val_max` validation images. A 5-step attack plus the clean pass costs about 7 forward/backward passes per image; `--max_train N` trains on a fixed random subset.

## The core and patches on it (`--on_top_of`)

Independently trained patches have nearly orthogonal weights but a large shared effect on the outputs, so summing them applies that effect several times and the model collapses. The design therefore pays for the shared part once: one robust patch is the **core**, and every other patch is trained from base + core (core frozen) and stores only its change relative to that.

```
W = W0 + ΔW_core + merge(ΔW_1, …, ΔW_n)      every ΔW_i trained from W0 + ΔW_core, knowing no other patch
```

| Operation | Cost |
|---|---|
| Add a patch | one training run on base + core; nothing else changes |
| Remove a patch | none: re-merge the rest |
| Replace the core | patches on it are retrained, or tested unchanged on the new core with `core_swap.py` (`remove` refuses unless `--force`) |

- Names are `<patch>_on_<core>` unless `--tag` is given. Each entry records `requires: [core]`; composition, export and every evaluation add the core themselves.
- `--retain_core` keeps the core's robustness while the new patch trains. A known-attack patch trained without it destroys the core's robustness to fresh attacks.
  - Robust patches: batches alternate between the new threat and the core's threat, and the epoch is selected on the mean of both.
  - Known-attack patches: an extra loss, `--retain_weight` × CE on a clean batch attacked on the fly with the core's threat, on every `--retain_every`-th step. A retain step costs about 6 extra passes.
- Every patch on a core records the core's own robust accuracy measured on core + patch.

## Merging (`compose.py`, `library_compose.py`)

The stored patches never change. A set is turned into one model by a method that is run again whenever a patch is added or removed; the result depends only on the set, not on the order. The core is always added whole and the method is applied to the patches on it.

| `--method` | Composed change | Needs |
|---|---|---|
| `sum` | Σ ΔW_i | – |
| `average` | Σ ΔW_i / N | – |
| `ties` | TIES-merging: keep each patch's largest `--ties_density` (0.2) of entries, elect a sign per entry, average the entries that agree | – |
| `regmean` | per layer, the ΔW that best reproduces every patch's output on that patch's own inputs | Gram matrices (`--gram_images`, or `library_compose.py grams`) |

`library_compose.py eval` measures the base and each patch alone once, then every multi-patch set under each method. `export` writes a merged checkpoint (with `class_mappings.txt`) that every other script loads like a base model.

No method makes the result robust by construction: read the fresh-attack columns of every merged model.

## Evaluation

| Script | What it measures |
|---|---|
| `library_eval.py` | Chosen sets (`--sets base each all loo pairs`, `--compose` for explicit sets) on clean test, each stored attack set, and fresh attacks (`--adaptive linf patch l2`, on `--adaptive_max` test images) |
| `library_sweep.py` | Why a sum collapses: each patch and the sum at several scales, every pair, and the overlap of the patches' effects on the logits next to the overlap of their weights |
| `sequential_chain.py` | The alternative to a library: each patch trained on the previous one. Reports the model after every step (forgetting) and the final model with one earlier patch subtracted (removal) |
| `stored_eval.py` | Full checkpoints on any stored test sets: unseen attacks, corruptions, or the sets made against another model (`--from_model`); balanced accuracy, worst class, most frequent confusion |
| `patch_attack_eval.py` | A cascade of patch attacks (new positions, margin loss, gradient-guided placement) and, with `--universal`, a patch learned against each model |
| `classifier/adaptive_attack.py` | On an exported model: PGD, a radius sweep (`--eps_sweep`; accuracy must fall towards 0, a curve that levels off means the attack is failing) and AutoAttack with accuracy after each of its four attacks |
| `core_swap.py`, `deploy_cost.py`, `cost_curve.py` | Patches on a replaced core; file sizes, re-merge time and latency; cost against the baselines |
| `compare_libraries.py`, `aggregate_seeds.py` | Two evaluation folders side by side; mean and spread over seeds |
| `library_manage.py` | `list`, `remove`, `export`, `check` (order invariance and exact removal of the stored patches, no data needed), `stats` (patch sizes relative to the base weights and their overlap) |

Reading a report:

- `report.txt` / `composition_matrix.csv`: accuracy of every set on clean test and each attack's test set.
- `interference.csv`: for each patch, accuracy on its own column alone minus inside each larger set. Positive means the set lost some of that patch's effect.
- Columns named after an attack are **stored-set** numbers (examples made against the base model). `adaptive_<threat>` columns attack each merged model itself. Report the two separately.

## Baselines (`baseline_train.py`)

One model trained once for everything, evaluated the same way as the library.

| `--method` | What |
|---|---|
| `fixed_lora` / `fixed_full` | One LoRA, or full fine-tuning, on clean data plus every `--attacks` stored set |
| `at_lora` / `at_full` | One LoRA, or the full model, adversarially trained on all `--threats` |
| `mixed_lora` / `mixed_full` | Stored sets and on-the-fly threats together: the single-adapter counterpart of a core with robust and known-attack patches |

Writes `results/baselines/<model>/<source>/<name>/` with `results.json`, `report.txt` and a merged `model.pth`. `mixed_lora` sees more data per epoch than the other baselines, so compare training time as well as accuracy.

## Other options

- `--blocks SPEC` (training scripts) puts a patch's LoRA layers in some blocks only: `all`, `last:K`, `first:K`, `last:P%`, `first:P%`, `A-B`, counted from the input. For `*_full` baselines it trains those blocks and the head at full rank.
- `--condition` chooses what a patch trains: `lora_only` (default), `full_lora` (LoRA plus head), `head_only`, `output_proj`. `ablation_conditions.py` trains and compares all four.
- `--amp` runs the training steps, and the attacks made while training, in bfloat16; validation, test and every reported attack stay in full precision. Results change slightly, so use it for every compared run or for none.
- `--orthogonal hard|soft`, `--max_delta_rel`, `--delta_penalty` constrain a patch to be orthogonal to the others or small. They are kept for comparison: orthogonal weights did not stop the collapse of a plain sum.
- `--max_train`, `--max_stored`, `--max_test` cap the images used, for trial runs.
