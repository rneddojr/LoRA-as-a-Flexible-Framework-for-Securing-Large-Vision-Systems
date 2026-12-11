# ELYTRA

Composable LoRA "security patches" for vision classifiers. A deployed traffic-sign classifier is hardened with small low-rank adapters that can be added and removed one at a time, without retraining the model or the other patches.

**Status:** research code for a paper in preparation. The pipeline runs end to end; the paper's numbers come from a full run that has not finished, so no results are reported here yet.

## The design

| Part | What it is |
|---|---|
| **Base** | The classifier, fine-tuned once and never changed. |
| **Core** | One rank-16 adapter, adversarially trained against L∞ (8/255): `at_linf_r16`. It covers attacks nobody has seen yet. |
| **Robust patches** | Adversarially trained on top of the core, one per threat (patch attack, L2). |
| **Known-attack patches** | Trained on top of the core on stored examples of one attack. A retain term keeps the core's robustness while they train. |
| **Merge** | The core is added whole; the installed patches are merged with TIES (density 0.2). |

Every patch is trained with the classifier head frozen and independently of the other patches. Adding a patch trains only that patch. Removing one re-merges the rest, with no training.

A known-attack patch restores accuracy on examples of the attack it was trained on. That is reported separately from robustness to fresh attacks generated against the patched model itself.

Models: `deit3_base` and `swinv2_base` in the paper; `dinov2_base`, `resnet50` and `convnext_tiny` are also supported. Data: 55-class sign crops from the Mapillary Traffic Sign Dataset.

## Repository layout

| Path | Content |
|---|---|
| `Datasets/` | `process_mapillary.py` builds the sign crops from the raw dataset; class rules in `mapillary_classes.json` |
| `classifier/train.py`, `train_all.py` | Fine-tune the base classifiers |
| `Attack_Scripts/` | `make_attacks.py` generates the stored attack and corruption sets; attack code in `attacks/` |
| `classifier/` | Shared image, label and model handling (`adv_common.py`, `Utils.py`); `adaptive_attack.py` runs PGD, a radius sweep and AutoAttack against an exported model |
| `elytra/` | Shared library: models and LoRA targets, data, training loop, run bookkeeping |
| `patch_library/` | The patch library: training, merging, evaluation, baselines, cost. Method reference in `patch_library/README.md` |

Every script prints its description and all of its options with `--help`.

## How to read the commands

- Run every command from the repository root: image paths in the metadata are relative to it.
- Each command is on one line and uses `$M` for the model. Set it first: `M=deit3_base` in bash, `$M = "deit3_base"` in PowerShell. Repeat steps 3 to 11 with `swinv2_base`.
- Every script defaults to the 55-class data, seed 42 and the whole training set, and writes under `results/`. The default `--model_type` is `deit3_base`.
- Every command resumes. After an interruption, run the same line again: finished work is skipped. A changed setting in an existing output folder is refused.
- For a quick test of a training command, add `--epochs 1 --max_train 2000 --max_stored 2000` and point `--library` (or `--output_dir`) at a scratch folder.
- The names used below: the core is `at_linf_r16`; the four patches on it are `at_patch_r16_on_at_linf_r16`, `at_l2_r16_on_at_linf_r16`, `patch_circle_r16_on_at_linf_r16_retain` and `patch_square_r16_on_at_linf_r16_retain`.

## 1. Setup

Python 3.10 and a CUDA GPU.

```
pip install -r requirements.txt
```

`requirements.txt` pins the CUDA 12.8 build of PyTorch; edit its first lines for another CUDA version. Stay on transformers 4.55: 5.x renames the Swin attention modules that the LoRA targets refer to.

## 2. Data

The dataset is not part of this repository. Download the [Mapillary Traffic Sign Dataset](https://www.mapillary.com/dataset/trafficsign) (annotations and images) into `Datasets/Mapillary/`, then build the sign crops:

```
python Datasets/process_mapillary.py --workers 8
python Datasets/analyze_splits.py
```

The split is by photo group, so re-photographed signs never fall on both sides of it. This writes the crops and a 40-class `metadata.csv` to `Datasets/Mapillary_Signs/`, and the 55-class metadata (speed limits split by design and value) to `Datasets/Mapillary_Signs_fine/`, pointing at the same images. `analyze_splits.py` prints the per-class counts of each split.

## 3. Base models

```
python classifier/train_all.py --models deit3_base swinv2_base
```

Writes `base_models_fine/<model>/mapillary/<model>_best_model_finetuned.pth` (best validation macro-F1), `class_mappings.txt` and the training records, and a comparison table in `base_models_fine/training_summary.md`. Training stops early; at most 50 epochs.

## 4. Stored attack sets

Each set is generated against the base model and written to `Datasets/Mapillary_Signs_fine_Adv/<model>/mapillary/<split>/<attack>/`.

```
python Attack_Scripts/make_attacks.py --model_type $M --attacks core --resume
python Attack_Scripts/make_attacks.py --model_type $M --attacks mifgsm tpgd jitter ffgsm apgd uap adv_patch --splits test --resume
python Attack_Scripts/make_attacks.py --model_type $M --attacks corruptions --splits test --resume
```

`core` is fgsm, pgd, autoattack, patch_circle and patch_square on all three splits; the known-attack patches train on these. The other two lines make the test-only sets of step 10. `--list` shows every attack. AutoAttack on the training split is the slowest part.

Check `_generation.json` in each test folder: `max_linf_u8` is at most 8 for the L∞ attacks, and accuracy on the saved images is far below clean accuracy.

## 5. Train the patch library

Patches are stored as weight deltas in `results/patch_library/<model>/mapillary/`.

```
python patch_library/library_train.py --model_type $M --rank 16 --attacks fgsm pgd autoattack patch_circle patch_square clean --resume
python patch_library/library_train.py --model_type $M --mode adversarial --threats linf --rank 16 --resume
python patch_library/library_train.py --model_type $M --mode adversarial --threats patch l2 --rank 16 --on_top_of at_linf_r16 --retain_core --resume
python patch_library/library_train.py --model_type $M --rank 16 --attacks fgsm pgd autoattack patch_circle patch_square --on_top_of at_linf_r16 --retain_core --retain_every 2 --tag on_at_linf_r16_retain --resume
python patch_library/library_manage.py --model_type $M list
```

In order: five known-attack patches and a clean control trained from the base (for the comparisons of step 7); the core; two robust patches on the core; five known-attack patches on the core with the retain term on every second step. The last line lists the library.

## 6. Train the single-model baselines

One rank-32 adapter trained for 8 epochs (the budget of the core plus its patches) on everything at once, one such adapter per stage of the patch lifecycle, and full adversarial fine-tuning. Output: `results/baselines/<model>/mapillary/<name>/model.pth`.

```
python patch_library/baseline_train.py --model_type $M --method at_lora --tag r32_e8_linf --rank 32 --epochs 8 --threats linf --eval_threats linf patch l2 --eval_max 2000 --resume
python patch_library/baseline_train.py --model_type $M --method at_lora --tag r32_e8 --rank 32 --epochs 8 --threats linf patch --eval_threats linf patch l2 --eval_max 2000 --resume
python patch_library/baseline_train.py --model_type $M --method mixed_lora --tag r32_e8_life2 --rank 32 --epochs 8 --threats linf patch --attacks patch_circle --eval_threats linf patch l2 --eval_max 2000 --resume
python patch_library/baseline_train.py --model_type $M --method mixed_lora --tag r32_e8_life3 --rank 32 --epochs 8 --threats linf patch l2 --attacks patch_circle --eval_threats linf patch l2 --eval_max 2000 --resume
python patch_library/baseline_train.py --model_type $M --method mixed_lora --tag r32_e8_all --rank 32 --epochs 8 --threats linf patch l2 --attacks patch_circle patch_square --eval_threats linf patch l2 --eval_max 2000 --resume
python patch_library/baseline_train.py --model_type $M --method at_lora --tag r32_e8_3threats --rank 32 --epochs 8 --threats linf patch l2 --eval_threats linf patch l2 --eval_max 2000 --resume
python patch_library/baseline_train.py --model_type $M --method at_full --tag all --threats linf --eval_threats linf patch l2 --eval_max 2000 --resume
```

## 7. Independent patches: why a plain sum fails

Evaluates the patches trained from the base, alone and in every subset, under sum, average and TIES. Reports go to `results/patch_library/<model>/mapillary/eval/<name>/`.

```
python patch_library/library_eval.py --model_type $M --sets base each --adaptive linf patch --adaptive_max 2000 --name paper_single --resume --patches fgsm_r16 pgd_r16 autoattack_r16 patch_circle_r16 patch_square_r16 clean_r16
python patch_library/library_compose.py eval --model_type $M --methods sum average ties --sets all --subset_sizes 2 3 4 --adaptive --adaptive_max 2000 --name paper_parallel --resume --patches fgsm_r16 pgd_r16 autoattack_r16 patch_circle_r16 patch_square_r16
python patch_library/library_sweep.py --model_type $M --pairs --adaptive --name paper_sweep --resume --patches fgsm_r16 pgd_r16 autoattack_r16 patch_circle_r16 patch_square_r16
```

`library_sweep.py` measures how much the patches overlap in weights and in their effect on the outputs.

## 8. Sequential patching

The alternative to a library: each patch trained on top of the previous ones. Two orders from the base, then the lifecycle order on the core. Reports forgetting after each step and what removing a patch costs.

```
python patch_library/sequential_chain.py --model_type $M --rank 16 --adaptive_max 2000 --name seqA --adaptive linf patch --chain patch_circle pgd patch_square fgsm autoattack --resume
python patch_library/sequential_chain.py --model_type $M --rank 16 --adaptive_max 2000 --name seqB --adaptive linf patch --chain autoattack fgsm patch_square pgd patch_circle --resume
python patch_library/sequential_chain.py --model_type $M --rank 16 --adaptive_max 2000 --name life --start at_linf_r16 --retain_core --retain_every 2 --chain at_patch patch_circle at_l2 patch_square --resume
```

## 9. The library on the core

The main result: each patch on the core, all four merged, and leave-one-out, under sum, average and TIES.

```
python patch_library/library_eval.py --model_type $M --compose at_linf_r16 --sets base each --adaptive_max 2000 --name core_each --resume --patches at_patch_r16_on_at_linf_r16 at_l2_r16_on_at_linf_r16 patch_circle_r16_on_at_linf_r16_retain patch_square_r16_on_at_linf_r16_retain
python patch_library/library_compose.py eval --model_type $M --methods sum average ties --sets all loo --adaptive_max 2000 --name core_methods --resume --patches at_patch_r16_on_at_linf_r16 at_l2_r16_on_at_linf_r16 patch_circle_r16_on_at_linf_r16_retain patch_square_r16_on_at_linf_r16_retain
```

`methods_report.txt` and `methods.csv` in the report folder hold the table: clean accuracy, accuracy on each stored set, and accuracy under fresh L∞, L2 and patch attacks.

## 10. Export and attack the merged models

Export merged checkpoints that every other script loads like a base model:

```
python patch_library/library_compose.py export --model_type $M --method sum --patches at_linf_r16 --out ./results/composed/$M/core_only/model.pth
python patch_library/library_compose.py export --model_type $M --method ties --patches at_patch_r16_on_at_linf_r16 at_l2_r16_on_at_linf_r16 patch_circle_r16_on_at_linf_r16_retain patch_square_r16_on_at_linf_r16_retain --out ./results/composed/$M/core_four_ties/model.pth
```

PGD, a radius sweep and AutoAttack on 1,000 test images. Run it for each exported model and each baseline of step 6 (`results/baselines/$M/mapillary/<name>/model.pth`):

```
python classifier/adaptive_attack.py --patched_model ./results/composed/$M/core_four_ties/model.pth --model_type $M --attacks pgd autoattack --eps_sweep 1 2 4 8 16 32 64 --batch_size 16 --max_batches 63 --no_base --seed 42 --output_dir ./results/adaptive_attack/$M/core_four_ties
```

`adaptive_report.txt` records which AutoAttack component breaks the model. Leave `autoattack` out for a faster PGD-only pass.

A stronger patch-attack test (a cascade of patch attacks and a universal patch learned against each model), and the stored sets no patch was trained on. Both take `LABEL=PATH` pairs:

```
python patch_library/patch_attack_eval.py --model_type $M --name strong_patch --universal --max_eval 2000 --resume --checkpoints core_only=./results/composed/$M/core_only/model.pth core_four_ties=./results/composed/$M/core_four_ties/model.pth mixed_lora_r32_e8_all=./results/baselines/$M/mapillary/mixed_lora_r32_e8_all/model.pth
python patch_library/stored_eval.py --model_type $M --name unseen --attacks mifgsm tpgd jitter ffgsm apgd uap adv_patch --checkpoints base=./base_models_fine/$M/mapillary/${M}_best_model_finetuned.pth core_four_ties=./results/composed/$M/core_four_ties/model.pth
python patch_library/stored_eval.py --model_type $M --name corruptions --attacks shadow fog rain snow graffiti occlusion color_fade dirty_lens elastic motion_blur low_light glare rotation --checkpoints base=./base_models_fine/$M/mapillary/${M}_best_model_finetuned.pth core_four_ties=./results/composed/$M/core_four_ties/model.pth
python patch_library/stored_eval.py --model_type $M --name transfer --from_model <the other model> --attacks fgsm pgd autoattack patch_circle patch_square --checkpoints core_four_ties=./results/composed/$M/core_four_ties/model.pth
```

The last line evaluates on the attack sets made against the other model.

## 11. Further experiments

Each uses the library of step 5.

| Question | Command |
|---|---|
| Does the TIES density matter? | `python patch_library/library_compose.py eval --model_type $M --methods ties --ties_density 0.5 --sets all --name ties_density_05 --resume --patches <the four patches>` (also 0.1, 0.2, 1.0) |
| What does the retain term do? | Train `patch_circle` on the core without `--retain_core`, and with `--retain_every 1` or `4`, or `--retain_weight 0.5`, each under its own `--tag`; compare with `library_eval.py --compose at_linf_r16 --sets base each` |
| Can the core be replaced under installed patches? | Train a second core with `--tag alt --seed 1042`, then `python patch_library/core_swap.py --model_type $M --new_core at_linf_r16_alt --method ties --name core_swap --resume --patches <the four patches>` |
| Do orthogonally trained patches sum better? | `python patch_library/library_train.py --model_type $M --rank 16 --orthogonal hard --attacks fgsm pgd autoattack patch_circle patch_square --library "./results/patch_library_orth/{model}/{source}" --resume`, then `library_eval.py --sets base each all` on that library |
| Which layers should a patch or the core use? | Add `--blocks last:25%`, `last:50%`, `last:75%` or `first:50%` and a `--tag` to a `library_train.py` command |
| Which rank? | `python patch_library/library_train.py --model_type $M --attacks autoattack --rank 4 --tag rank --gram_images 0 --resume` (also 8, 32, 64) |
| Which parameters should a patch train? | `python patch_library/ablation_conditions.py --model_type $M` (LoRA only, LoRA + head, head only, output projections) |
| What does deployment cost? | `python patch_library/deploy_cost.py --model_type $M --method ties --patches <the four patches>`, and `python patch_library/cost_curve.py --help` for cost against the baselines |

## Where the results are

| Folder | Content |
|---|---|
| `results/patch_library/<model>/mapillary/` | The patches, `library.json`, and one report folder per `--name` under `eval/` |
| `results/baselines/<model>/mapillary/<name>/` | Baseline checkpoints and their results |
| `results/composed/<model>/<name>/` | Exported merged checkpoints |
| `results/adaptive_attack/<model>/<name>/` | PGD, radius sweep and AutoAttack reports |
| `results/patch_attack_eval/`, `results/stored_eval/` | Strong patch attacks; unseen attacks, corruptions and transfer sets |

## License

MIT. See [LICENSE](LICENSE).

## Author

Richard Neddo
