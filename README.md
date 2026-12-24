# SignReGraph-VSL

**English** | [Tiếng Việt](README.vi.md)

Vietnamese Sign Language (VSL) recognition: give it a video of one sign, get the Vietnamese word back.

This project fine-tunes [SignReGraph](https://github.com/CypriumCuprum/SignReGraph), a skeleton-based graph network
pretrained on 2,731 American signs, to recognize 100 Vietnamese signs. It also adds what is needed to go from raw
video to text: keypoint extraction, dataset packing, ONNX export and a command-line recognizer.

> **Status:** fine-tuning is in progress. VSL accuracy will be added here once it has been measured on the held-out
> test signers. No VSL weights are released yet.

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
2. Two SignReGraph networks read the movement: one sees joint positions, the other the vectors between joints.
3. Their probabilities, averaged over 10 temporal samples, give the final word.

Only keypoints reach the recognizer, so clothing and background have no direct influence on its prediction.

## Results

### VSL-100

| Model | Val top-1 | Test top-1 |
|---|---|---|
| Joint | in progress | in progress |
| Bone | in progress | in progress |
| Joint + bone | in progress | in progress |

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
| `--min-conf 0.6` | Print `?` when the best word is below this probability |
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

The classification layer is replaced, and all other weights start from ASL Citizen. A log message about a size mismatch
in `cls_head.fc_cls` is expected.

**5. Evaluate and export.**

```bash
bash tools/dist_test.sh configs/signlanguage_vsl/100_j.py JOINT.pth 1 --out joint.pkl

PYTHONPATH=. python tools/export_onnx.py configs/signlanguage_vsl/100_j.py JOINT.pth \
    configs/signlanguage_vsl/100_b.py BONE.pth vsl.onnx
```

## Data

The VSL dataset is **private and is not distributed**: no videos, keypoints or signer identities are in this repository.
[docs/VSL_DATASET.md](docs/VSL_DATASET.md) describes its composition, how it was cleaned and how it was split.

## Limitations

- **One word at a time.** The model classifies isolated signs. It does not translate sentences.
- **Closed vocabulary.** Any movement is mapped to one of the 100 words. Use `--min-conf` to reject uncertain clips.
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
- Everyone who recorded signs for the VSL dataset

## License

SignReGraph has not published a license yet, so this fork does not declare one either. Third-party components keep
their own licenses. ASL Citizen, used for pretraining, is limited to non-commercial research; check its terms before using
derived weights for anything else.
