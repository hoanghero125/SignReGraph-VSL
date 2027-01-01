# SignReGraph-VSL

**English** | [Tiếng Việt](README.vi.md)

Vietnamese Sign Language (VSL) recognition: give it a video of one sign, get the Vietnamese word back.

This project fine-tunes [SignReGraph](https://github.com/CypriumCuprum/SignReGraph), a skeleton-based graph network
pretrained on 2,731 American signs, to recognize 124 Vietnamese signs. It also adds what is needed to go from raw
video to text: keypoint extraction, dataset packing, ONNX export and a command-line recognizer.

**99.49% top-1** on the original 100 signs, on 7 test signers the model has never seen ([details](#results)). On signers from
a different source it is lower: 83.6%. VSL weights are not released yet.

## How it works

```mermaid
flowchart LR
    A[Video] --> B[RTMW whole-body pose]
    B --> C[77 keypoints per frame]
    C --> D[Joint stream]
    C --> E[Bone stream]
    D --> F[Average probabilities]
    E --> F
    F --> G[Vietnamese word]
```

1. A pose model locates the arms, both hands, the jaw line and the lips in every frame.
2. SignReGraph networks read the movement: the joint stream sees positions, the bone stream the vectors between joints.
   Each stream averages two networks fine-tuned with different settings.
3. The probabilities, averaged over 10 temporal samples, give the final word.

Only keypoints reach the recognizer, so clothing and background have no direct influence on its prediction.

## Results

### VSL-100

Top-1 accuracy (%). In both protocols, every signer used for evaluation is absent from training.

| Model | Cross-validation (40 signers, 11,451 clips) | Test (7 signers, 2,562 clips) |
|---|---|---|
| Recipe A, joint | 98.22 | 99.49 |
| Recipe A, bone | 98.46 | 98.20 |
| Recipe A, joint + bone | 98.99 | 99.38 |
| Recipe B, joint | 98.43 | 98.75 |
| Recipe B, bone | 98.52 | 98.75 |
| Recipe B, joint + bone | 99.14 | 99.18 |
| **A + B, joint + bone (selected)** | **99.20** | **99.26** |

- **Recipe A**: `100_j.py`, `100_b.py`, learning rate 5e-4. **Recipe B**: `100_j_crop.py`, `100_b_crop.py`, learning rate
  2.5e-3 with random temporal cropping, trained after a final cleaning pass on the training clips.
- The combination was selected by 3-fold cross-validation over signers before the test set was scored. Recipe A scores
  slightly higher on test, but the gap is 3 clips and the choice was not revisited.
- Cross-validation models train for 12 epochs and test models for 30. All results use the last checkpoint.
- Differences between the fused models are within noise. Accuracy varies more between signers: in cross-validation,
  webcam clips reach 97.55% and other clips 99.38%.
- The most common test error is *Thương* read as *Nôn ói*: both move the hand from the face outwards.

**Rejecting uncertain clips** (`--min-conf`, measured in cross-validation):

| Threshold | Clips answered | Accuracy on answered clips |
|---|---|---|
| none | 100% | 99.20% |
| 0.5 | 98.6% | 99.70% |
| 0.7 | 96.0% | 99.84% |

These clips all show one of the 100 signs. How well the threshold rejects other movements has not been measured.

### VSL-124: 24 new signs and other ways to sign the known ones

The 100-sign model read only about half of the clips from a second source, [VieSign-10K](https://zenodo.org/records/23610105),
because many words are signed differently there. VSL-124 adds that source to training: 24 new signs, and new variants of
47 known ones. The old clips stay in the training set, so the model keeps rehearsing them.

Top-1 accuracy (%), A + B, joint + bone. No signer identified in training appears in evaluation.

| Evaluation clips | 100 signs, before | 124 signs, after |
|---|---|---|
| Original test (7 signers, 2,562 clips) | 99.26 | **99.49** |
| Second source, known signs (5 signers, 61 clips) | 50.8 | **83.6** |
| Second source, new signs (same 5 signers, 53 clips) | not covered | 90.6 |

- The original test is scored with all 124 signs as possible answers. 12 clips were gained and 6 lost, which is within
  noise (McNemar p = 0.24): the model did not forget, but the gain there is not proven either.
- **Signs that got worse:** *An ủi* 28 to 25 of 28 clips (read as *Giúp*, all from one signer), *Ban ngày* and *Xin phép*
  one clip each. **Better:** *Thương* 30 to 39 of 45, *Sốt* 32 to 34 of 35.
- The second-source sets are small. One clip is worth about 2 points, and most new signs have 1 to 4 test clips.
- About half of the remaining errors there are between close meanings, such as *Tối* (evening) and *Ban đêm* (night).
- Configs: `124_j.py`, `124_b.py` (recipe A) and `124_j_crop.py`, `124_b_crop.py` (recipe B), 12 epochs, last checkpoint.
  The clip repetition rule was fixed before scoring, and nothing was tuned on these test sets.

`tools/check_forgetting.py` prints this per-sign comparison for any two models.

### Live webcam: where the signer sits matters more than image quality

The network sees coordinates divided by frame width and height, so a signer who sits far away or off-center falls outside
the training distribution. Before inference, move the skeleton back: take the median shoulder positions of the clip,
scale it so that shoulder width is 0.25 of a 16:9 frame, and put the shoulder midpoint at (0.50, 0.52). Skip this when the
signer is already within the training range (shoulder width 0.20 to 0.42 of frame width).

Second-source test clips re-rendered as a webcam image, 960x540 JPEG, whole clip, VSL-124 trained without these signers. The
target position was chosen on 2 signers (53 clips) and scored on the other 3 (61 clips), re-framing every clip. "Confident" means correct with
probability 0.6 or more.

| 61 clips | Correct, raw → re-framed | Confident, raw → re-framed |
|---|---|---|
| Normal seat | 49 → 52 | 39 → 45 |
| Far seat | 40 → 53 | 18 → 43 |
| Skeleton from the original video (upper bound) | 51 | 45 |

- Almost all of the loss at a distance came from framing. Hand detection cost 2 to 3 clips, and smoothing the person box did
  not reduce jitter.
- **Left-handed signers.** The training clips are almost all right-handed. When the left wrist makes more than 65% of the movement,
  run the mirrored skeleton as well (swap left and right points, x to 1 - x) and keep the more confident answer. Doing this
  for everyone lowers accuracy for right-handed signers, so it is not recommended.
- **Side effect.** Re-framing also makes the model more confident on movements that are not signs, above all a hand simply held
  still. Ask the user to confirm whenever the wrists and fingertips stay within 0.12 shoulder widths for 80% of the time the
  hand is raised, whatever the confidence. About 3% of real signs in validation fall under this rule.
- **Two words that look alike.** Also classify the clip at 1.7x speed and average the two; when both speeds name the same
  word, keep the normal-speed result if it is more confident than the average. When the second word still has 0.25 or more, ask "X or Y?" instead of answering. Both values were chosen on validation and the 2
  selection signers. On the 61 clips of the other 3 signers, replayed through the live segmenter, wrong answers went from 5
  to 0 and correct ones from 42 to 40; the rest became questions that list the right word.
- **Signs that are a held pose.** Some words hold the hand still by nature (here "Nghe", "Ăn", "Nghỉ ngơi"). Accept them without
  asking when the probability is 0.80 or more and the 21 hand points lie within 0.12 shoulder widths of a training pose.

### Reproduction of the pretrained checkpoints

Top-1 accuracy on the ASL Citizen test split (32,941 clips), using the checkpoints released by the SignReGraph authors:

| Stream | Reported | Reproduced here |
|---|---|---|
| Joint | 82.28 | 82.29 |
| Bone | 79.97 | 79.97 |
| Joint + bone | 84.05 | 84.20 |

Single-stream reported values come from the authors' training logs, the fused value from their README.

## Recognize a video

You need an exported model (`vsl.onnx`) and its word list (`classes.json`). PyTorch is not required.

```bash
pip install rtmlib onnxruntime-gpu opencv-python-headless "numpy<2"

python tools/sign2text.py --model vsl.onnx --classes classes.json video.mp4
```

Each line of output holds the file name, the recognized word and the three best candidates. Useful options:

| Option | Purpose |
|---|---|
| `--device cpu` | Run without a GPU (install `onnxruntime` instead of `onnxruntime-gpu`) |
| `--min-conf 0.5` | Print `?` when the best word is below this probability |
| `--bone-weight 0.5` | Weight of the bone stream in the average |

From Python, run from the `tools` directory or add it to `sys.path`:

```python
from sign2text import Sign2Text

recognize = Sign2Text('vsl.onnx', 'classes.json')
print(recognize('video.mp4'))   # [(word, probability), ...]
```

## Train on your own signs

**1. Install.** Follow [docs/PYTORCH2.md](docs/PYTORCH2.md) for recent GPUs, or the
[original instructions](docs/SIGNREGRAPH.md#installation) for PyTorch 1.11.

**2. Download the ASL Citizen checkpoints** from the
[SignReGraph release](docs/SIGNREGRAPH.md#pretrained-models-and-our-logging-file) and place them here:

```
checkpoints/
├── aslcitizen_joint/best_top1_acc_epoch_136.pth
└── aslcitizen_bone/best_top1_acc_epoch_139.pth
```

**3. Prepare the data.** Extract keypoints and pack them as described in [docs/KEYPOINTS.md](docs/KEYPOINTS.md). Write the
result to `data/signlanguage_vsl/100vsl.pkl`, or edit `ann_file` and `num_classes` in the configs.

**4. Fine-tune both streams.**

```bash
bash tools/dist_train.sh configs/signlanguage_vsl/100_j.py 1 --validate
bash tools/dist_train.sh configs/signlanguage_vsl/100_b.py 1 --validate
```

This is recipe A. For recipe B, use `100_j_crop.py` and `100_b_crop.py`.

To add signs, or new recordings of known signs, from a second source, merge them with `tools/helper/merge_signs.py` and
train the `124_*` configs. Compare the result with the previous model using `tools/check_forgetting.py`.

The classification layer is replaced, and all other weights start from ASL Citizen. A log message about a size mismatch
in `cls_head.fc_cls` is expected.

**5. Evaluate and export.**

```bash
bash tools/dist_test.sh configs/signlanguage_vsl/100_j.py JOINT.pth 1 --out joint.pkl

PYTHONPATH=. python tools/export_onnx.py configs/signlanguage_vsl/100_j.py JOINT.pth \
    configs/signlanguage_vsl/100_b.py BONE.pth vsl.onnx
```

To average several networks per stream, separate their checkpoints with commas: `JOINT_A.pth,JOINT_B.pth`.

## Data

The main VSL dataset is **private and is not distributed**: no videos, keypoints or signer identities are in this repository.
[docs/VSL_DATASET.md](docs/VSL_DATASET.md) describes its composition, how it was cleaned and how it was split.
The second source is the public [VieSign-10K](https://zenodo.org/records/23610105) (CC BY 4.0); only its keypoints were used.

## Limitations

- **One word at a time.** The model classifies isolated signs. It does not translate sentences.
- **Closed vocabulary.** Any movement is mapped to one of the 124 words. Use `--min-conf` to reject uncertain clips.
- **Recording conditions.** Training clips show one person, facing the camera, usually against a plain wall.
- **Not reviewed by a VSL expert.** Labels were checked for consistency, not against a reference dictionary.
- Not suitable for medical, legal or emergency communication.

## Repository layout

| Path | Content |
|---|---|
| `configs/signlanguage_vsl/` | Fine-tuning configs for VSL |
| `tools/sign2text.py` | Video to text |
| `tools/export_onnx.py` | Export both streams to one ONNX file |
| `tools/helper/extract_keypoint.py` | Video to 77 keypoints |
| `tools/helper/build_pose_pkl.py` | Keypoints to training annotation file |
| `tools/helper/merge_signs.py` | Add signs or recordings from a second source |
| `tools/check_forgetting.py` | Per-sign comparison of two models |
| `signregraph/` | Model and training code from SignReGraph |
| `docs/SIGNREGRAPH.md` | Original README: ASL Citizen, WLASL and MS-ASL |

Run the tests with `PYTHONPATH=. python -m pytest tests`.

## Citation

The model and pretrained checkpoints are the work of the SignReGraph authors. Please cite their paper:

```bibtex
@article{vu2026signregraph,
  title   = {{SignReGraph}: rethinking skeleton-based sign language recognition with masked self-supervision},
  author  = {Vu, Ket Dong and Vu, Hoai Nam},
  journal = {Multimedia Systems},
  volume  = {32},
  number  = {10},
  pages   = {616},
  year    = {2026},
  doi     = {10.1007/s00530-026-02686-z}
}
```

SignReGraph builds on ProtoGCN:

```bibtex
@inproceedings{liu2025revealing,
  title     = {Revealing key details to see differences: A novel prototypical perspective for skeleton-based action recognition},
  author    = {Liu, Hongda and Liu, Yunfan and Ren, Min and Wang, Hao and Wang, Yunlong and Sun, Zhenan},
  booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages     = {29248--29257},
  year      = {2025}
}
```

## Acknowledgements

- [SignReGraph](https://github.com/CypriumCuprum/SignReGraph): model, training code and pretrained checkpoints
- [ProtoGCN](https://github.com/firework8/ProtoGCN) and [PYSKL](https://github.com/kennymckormick/pyskl): codebase it derives from
- [RTMW / MMPose](https://github.com/open-mmlab/mmpose) and [rtmlib](https://github.com/Tau-J/rtmlib): pose estimation
- [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/): pretraining data
- [VieSign-10K](https://zenodo.org/records/23610105) (CC BY 4.0): second source of Vietnamese signs
- Everyone who recorded signs for the VSL dataset

## License

SignReGraph has not published a license yet, so this fork does not declare one either. Third-party components keep
their own licenses. ASL Citizen, used for pretraining, is limited to non-commercial research; check its terms before using
derived weights for anything else.
