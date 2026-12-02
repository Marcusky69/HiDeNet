# Revision evidence ledger

## Scope and privacy

The supplemental package and its 14 listed payload hashes were verified outside this repository. The manuscript-table/review document is available only in the private revision workspace. This public ledger records row names, source classes, neutral status summaries, and candidate-source paths/hashes only; it does not reproduce reviewer text, manuscript prose, submitted table scores, private images, CSV rows, weights, or candidate source code. `peerj_source` remains outside the repository and is addressed by the runner through an external `source_root`.

The submitter reports that full PairLIE material is available locally. Only the CPU starter is accessible in this session; full image-derived means therefore remain pending. CPU checks covered ten archive images (two from each LOL history and six SICE exposures), not all archive images. The two LOL histories remain separate.

## Input identity and validation

| Input | Identity / validation | Evidence boundary |
|---|---|---|
| Six-item supplement ZIP | SHA-256 `2e24ba41d8eb75842d2157be7717f648e08027f73f9b831f338f8eb56af67e72`; all 14 package entries match `SHA256SUMS` | Review/table text remains private. |
| PairLIE CPU starter ZIP | SHA-256 `03c755fd24bc92f1c51b164558e2ba2a0da7266880e7d494336aded2f31d1b58`; all listed payloads verified | Sample package only; not the full PairLIE archive. |
| PairLIE CSV | SHA-256 `496b7e5b805e7e5b7a34f982d88ecc05d7413dc3604c00e60bbbbbbfd170a961`; supplemental copy byte-identical; 180 data rows | Recomputed CSV row means are not image-derived full-archive means. |
| `PairLIE.pth` | SHA-256 `e223ec9e66504550e69f65b631ce520be9b5c4e8e0aba882768d06af355b0631`; strict load passed; 30 keys; 341,767 parameters | Two LOL sample replays at gamma 0.14 agree with the second LOL history to max RGB difference 1. |
| `epoch_400.pth` | SHA-256 `9cdfdf0e3958b8bf1f98bf94bd9df9213f7f1620278c996dc533e4e926a37526`; strict load passed; 30 keys; 341,767 parameters | Two LOL sample replays at gamma 0.20 agree with the first LOL history to max RGB difference 1. |
| Full PairLIE archive | Reported by submitter as locally held; no accessible path/archive in this session | Do not claim full-image metric recomputation. |

## Candidate source identity (source files are not committed)

The following hashes identify files under the external `peerj_source/` tree; the ZIP/container SHA was verified separately. No `__pycache__` or generated outputs are included.

| External source path | SHA-256 |
|---|---|
| `peerj_source/README.md` | `9c690ea3edc3f0d8b4cfd625662c9eb7fa12edb84ad18f6b9a75682929922c37` |
| `peerj_source/ablation.py` | `629c3d8511b81c1e043f31f38217b52baf0a6226eb23720efccffdf0f92eb559` |
| `peerj_source/configs/ablation.yml` | `927c969d3d721d397eacf1509953205cb8275977aba12555896cb30e713d9b21` |
| `peerj_source/data.py` | `53a70e663e2e09927e84b30c41a97c54790e97626a61ee733c5cc3440b6b2bdb` |
| `peerj_source/dataset.py` | `85e4f3b6b010a468816f81fa38e2b714a177c7e5c6509569c2583d97912d6af2` |
| `peerj_source/eval.py` | `40bba78a549aefaa97235d7a995c34c5902c61556991cb67bc0478b181dfaba7` |
| `peerj_source/main.py` | `554a21dca7390c7956ddf150968f8d143fc3964c1984e4192fedebca8604e2e7` |
| `peerj_source/measure.py` | `b66cb80c4098215de0e63824359eced3390e2281a6dd808cd83bc41805381695` |
| `peerj_source/net/net.py` | `c8adde1a6a0091437303dde7af0efbb90564e40eec93e422536ee069dd72c356` |
| `peerj_source/utils.py` | `c06c2f956efde40c0c7624c4eb9cddbe6a54e7b57ed3345b62a2b4ec7113cacb` |

Candidate `main.py` uses two distinct files from one scene directory. Candidate `ablation.py` applies two independent exposure/gamma transforms to one source image after shared spatial crop/flip. They are two training protocols, not interchangeable descriptions of one run. The runner config now names each protocol and invokes the external candidate root without copying source into Git. The external adapter currently supports list and short CPU smoke/reload only; the candidate source does not save optimizer/RNG state during a full training run.

## Candidate/public architecture comparison and CPU smoke

The public base at `876ddb95a5eea7fc788de28ae80845103fcba741` and the external candidate are different implementations. These code-derived profiles do not establish which code produced the submitted checkpoint.

| Aspect | Public base | External candidate |
|---|---|---|
| Proxy/N-net | 32-channel residual CNN with three residual blocks | Five-convolution proxy CNN with 64 hidden channels |
| L/R decomposition | 64-channel shallow features, one stride-2 convolutional reduction to 128 channels, multi-scale blocks, and hierarchical fusion; R adds a refinement block | Shared decomposition design with shallow/middle/deep widths 32/72/284, two average-pool reductions, optional multi-scale branches and optional hierarchical fusion/projection |
| Parameters / 256×256 Conv2d MACs | 3,258,183 / 86,706,749,440 | 1,250,615 / 15,585,476,608 (full variant) |
| Training inputs | Same-scene pair of distinct files | `main.py`: same-scene distinct files; `ablation.py`: two independently sampled photometric views of one image |
| Dataset/loss implementation | `data.py` and `utils.py` are byte-identical to the candidate; `DatasetFromFolder` samples distinct files from one scene. `C_loss` uses both outputs; `P_loss` and `R_loss` are applied to the first view. | `main.py` differs only in its default training-data path; `dataset.py` adds `PhotometricPairDataset`. `ablation.py` applies proxy and Retinex losses to both views and reflectance consistency across views, with configured weights 500/1/1. |

Candidate ablation counts and Conv2d-only MACs at 256×256:

| Variant | N-net / MultiScaleBlock / HierarchicalFusion | Parameters | Conv2d MACs |
|---|---|---:|---:|
| `exp1_baseline` | off / off / off | 487,900 | 4,506,255,360 |
| `exp2_n_net` | on / off / off | 602,207 | 11,980,505,088 |
| `exp3_multiscale` | on / on / off | 1,238,199 | 14,552,367,104 |
| `exp4_hierarchical` | on / off / on | 614,623 | 13,013,614,592 |
| `exp5_full` | on / on / on | 1,250,615 | 15,585,476,608 |

The exact requested `ablation.py --config configs/ablation.yml --list` command produced the five names, switch combinations, and parameter counts above. A separate CPU smoke trained each variant for one epoch on one synthetic sample (one optimizer update, 32×32 patch), saved a checkpoint, then ran the candidate evaluation stage, which strict-loaded all five checkpoints and evaluated one synthetic pair. This verifies the software path only; the synthetic scores are not dataset results, historic ablation evidence, or support for the manuscript's table values. All generated checkpoints, logs, and the export archive remain in the private workspace.

## Row-by-row source classification

The original numeric comparisons and the full comment-to-manuscript crosswalk remain private. This table deliberately contains no submitted Table 1–3 scores.

### Table 1

| Row | Public source classification | Neutral evidence summary / gap |
|---|---|---|
| SDD | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| STAR | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| MBLLEN | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| RetinexNet | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| GLADNet | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| KinD | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| DRBN | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| URetinexNet | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| ZeroDCE | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| RRDNet | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| RUAS | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| SCI | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| EnlightenGAN | Manuscript-reported / source unverified | No traceable original citation/result, local checkpoint, prediction archive, or evaluation record. |
| PairLIE | Archive-prediction sample verified; CSV-only row re-mean | Two LOL archives are separate sources; CPU replay/load evidence exists for both weights. Full-image metric recomputation remains pending. |
| HiDeNet | Candidate-source code verified; submission run provenance missing | Candidate source is available, but no submission checkpoint, corresponding code SHA, actual training command, log, or data manifest links it to the manuscript row. |

### Table 2

| Row | Public source classification | Neutral evidence summary / gap |
|---|---|---|
| Zero-DCE | Manuscript-reported / source unverified | No traceable original citation/result, common profiling source, checkpoint/version, timing procedure, or hardware record. |
| URetinexNet | Manuscript-reported / source unverified | No traceable original citation/result, common profiling source, checkpoint/version, timing procedure, or hardware record. |
| PairLIE | Historical row untraced; current supplied source profiled separately | Available code and manuscript row are not linked by provenance; operation-count convention and latency remain unresolved. |
| HiDeNet | Candidate-source profile verified; submission row not proven | Candidate source is 1,250,615 parameters and 15.5855 GMAC for 256×256 Conv2d only. The manuscript's model/checkpoint and runtime remain untraced; candidate documentation uses MACs, so unit equivalence is not assumed. |

### Table 3

| Row | Candidate implementation | Historical result source classification |
|---|---|---|
| Baseline | Flags match; 487,900 parameters | Manuscript-reported / source unverified; no historic checkpoint, prediction, split manifest, or log. |
| N-net | Flags match; 602,207 parameters | Manuscript-reported / source unverified; no historic checkpoint, prediction, split manifest, or log. |
| MultiScaleBlock | Flags match; 1,238,199 parameters | Manuscript-reported / source unverified; no historic checkpoint, prediction, split manifest, or log. |
| HierarchicalFusion | Flags match; 614,623 parameters | Manuscript-reported / source unverified; no historic checkpoint, prediction, split manifest, or log. |
| Full | Flags match; 1,250,615 parameters | Manuscript-reported / source unverified; no historic checkpoint, prediction, split manifest, or log. |

## Reusable PairLIE checks

The CSV means below are recomputed from CSV rows only; they are not predictions re-evaluated from every image.

| Separate CSV directory | Rows | PSNR mean | SSIM mean | LPIPS-Alex mean |
|---|---:|---:|---:|---:|
| `results/LOL/I` | 15 | 18.3318565369 | 0.7455699050 | 0.2537070751 |
| `data/PairLIE/PairLIE-our-results/LOL-test/I` | 15 | 19.5137275696 | 0.7358414901 | 0.2477346202 |
| `data/PairLIE/PairLIE-our-results/SICE-test/I` | 150 | 21.3125355275 | 0.8399865529 | 0.2155072019 |

CPU image checks paired predictions and CSV rows by path/filename. LOL sample images from both histories match the CSV at recorded precision. SICE samples `10_1..10_3` map to scene reference `10.JPG`; `11_1..11_3` map to `11.JPG`. For the six SICE samples, LPIPS differences are within `3e-8`; PSNR differences are `+0.005877` to `+0.011902 dB` and SSIM differences are `+0.001169` to `+0.002149`. The earlier CSV-generation environment/script was not supplied, so these differences are recorded, not rationalized.

Metric implementation: RGB decode; PSNR/SSIM resized to the reference dimensions; SSIM uses Gaussian 11×11, sigma 1.5; LPIPS-Alex 0.1.4 with the recorded CPU environment. Full image-derived means remain unverified.

## Reviewer-response status (neutral summaries only)

| Item | Supported without new full training | Remaining boundary |
|---|---|---|
| Editor / R1 | Equation/notation/language and research-gap revisions can be made after the manuscript body is available. | Exact manuscript locations are not present in the attachment; candidate config is not proof of submission settings. |
| R2-1 / R2-6 | Distinguish `main.py` same-scene distinct-file pairs from `ablation.py` same-image photometric views. Only the photometric transform is verified not to add independent sensor noise; do not infer noise dependence for historical distinct captures without capture metadata. | No capture metadata for historical pairs, submission checkpoint, or independent sensor-noise evaluation set. |
| R2-2 | Report the two training protocols and archive histories separately. | No verified same-protocol HiDeNet/PairLIE comparison. |
| R2-3 | Candidate implementation and switches can be checked on CPU. | Historical five-variant scores remain unverified; complete preservation of the claim needs historic artifacts or new runs. |
| R2-4 | Use only a small clearly illustrative enhancement case; remove unsupported quantitative detection claims and broad generalizations. | No traceable detection set, annotation, detector identity/version/weights, or raw detections. |
| R2-5 | The comment asks for N/L/R layer counts, channel dimensions, training details, and reconciliation of loss weights between Algorithm 1 and prose. Candidate-source details can be described with hashes, explicitly as candidate evidence. | Cannot establish those files generated submitted weights/results without submission code SHA, run provenance, or the complete manuscript/training record needed to reconcile the submitted description. |

## PairLIE full-image re-evaluation inputs

Metrics-only recomputation needs prediction images and reference images only:

- Predictions: `results/LOL/I`, `data/PairLIE/PairLIE-our-results/LOL-test/I`, `data/PairLIE/PairLIE-our-results/SICE-test/I`.
- References: `data/PairLIE/PairLIE-testing-dataset/LOL-test/reference`, `data/PairLIE/PairLIE-testing-dataset/SICE-test/label`.

Raw input images are additionally needed only for model replay; training directories are additionally needed only for retraining. See `missing_materials.md` for the one-time outstanding materials list. AutoDL remains off and GPU budget remains zero.
