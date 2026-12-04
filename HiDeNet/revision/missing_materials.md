# Outstanding materials and exact directory list

## Already received and verified

- The supplement package containing `00_给Devin的回复.md`, `稿件表格与审稿原文.md`, the duplicate PairLIE CSV, and `peerj_source/` was verified against its package manifest. The document provides submitted Tables 1–3 and editor/R1/R2-1…R2-6 text. It remains outside the public repository.
- The candidate source/config is present outside Git and its source-file hashes are recorded in `evidence_ledger.md`. It is a candidate implementation, not linked to submission weights or run records.
- The PairLIE CPU starter and CSV are verified. Two starter weights passed strict loading and sample replay; the submitter reports 21 PairLIE weights passed their load check, but those additional files were not independently accessible here.

## Outstanding provenance and experimental artifacts

1. **Submission HiDeNet provenance:** original submission checkpoint and SHA-256; exact code commit/branch or source archive hash; actual training and inference commands; complete training/evaluation logs; full train/validation/test manifest and data-preparation rules; environment/package versions; optimizer/scheduler, seed, crop/patch/batch/epoch and loss configuration; best/last checkpoint selection and inference gamma. The supplied candidate config is not a substitute for these records.
2. **Historical five-variant ablations:** each `model.pth` plus SHA-256, predictions, per-image metrics, run logs, source/config identity, and SICE train/test list. If the reviewer-requested LOL repeat is retained, also provide LOL train/test lists and any historic LOL variant checkpoints/predictions. Current CPU smoke outputs are software checks, not historic experiment evidence.
3. **R2-5 architecture/loss reconciliation:** the original comment specifically requests N/L/R layer counts, channel dimensions, per-subnetwork training details, and consistent loss weights between Algorithm 1 and prose. Candidate source/config details are documented as candidate evidence only; provide the complete manuscript/Algorithm 1 and submission configuration/logs to verify the submitted values.
4. **Full manuscript body:** the current private attachment provides review text and tables but not the complete editable manuscript. To map every requested edit to an exact section, equation, figure, and paragraph, provide the actual submitted DOCX/TeX and supplementary source. Do not resend the review/table file already received.
5. **Detection materials (only if quantitative detection claims are retained):** independent image/scene manifest and files, bounding-box annotation files and class mapping, detector architecture/size and exact YOLOv8 package/version, checkpoint/hash, preprocessing and thresholds, raw per-image detections/scores, and grouping rule. Without these, use the qualitative-only route: remove unsupported mAP figures and quantitative generalizations; do not fabricate detector overlays.
6. **Budget details (only if GPU is later approved):** maximum budget, selected instance price/card, private backup destination, and shutdown method/window. AutoDL remains off pending those details.

## PairLIE full-image metrics: minimum required directories

The submitter reports that a complete PairLIE archive is held locally, but no accessible full-archive path was supplied in this session. For **metrics-only recomputation of existing predictions**, provide only these directories; raw inputs, model weights, and training images are not required:

| Role | Exact directory |
|---|---|
| LOL archive A predictions | `results/LOL/I/` |
| LOL archive B predictions | `data/PairLIE/PairLIE-our-results/LOL-test/I/` |
| SICE predictions | `data/PairLIE/PairLIE-our-results/SICE-test/I/` |
| LOL references | `data/PairLIE/PairLIE-testing-dataset/LOL-test/reference/` |
| SICE scene references | `data/PairLIE/PairLIE-testing-dataset/SICE-test/label/` |

Keep both LOL prediction sources separate. Include the existing filename-to-CSV mapping and image files with stable names; provide a SHA manifest. If only one goal is approved, send only its prediction directory and corresponding reference directory.

Additional inputs are needed only for other work:

- **Weight replay:** `data/PairLIE/PairLIE-testing-dataset/LOL-test/raw/`; for any separately authorized SICE replay, also `data/PairLIE/PairLIE-testing-dataset/SICE-test/image/`.
- **PairLIE retraining:** `data/PairLIE/PairLIE-training-dataset/` with pair/scene manifest, plus the actual train/validation/test split.
- **Candidate SICE ablation retraining:** the configured SICE low-light train directory (candidate config names `data/SICE/train/low`) and explicit split manifest; the exact dataset location is not present in this session.
- **LOL ablation repetition:** LOL training images/pairs and an explicit train/test manifest; not needed for metrics-only archive evaluation.

No private file, review text, manuscript prose, submitted table value, source tree, checkpoint, or image is to be copied into the public repository. The full reviewer-to-evidence map and all numerical Table 1–3 comparisons remain in the private revision workspace.
