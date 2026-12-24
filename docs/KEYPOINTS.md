# Extracting keypoints from your own videos

SignReGraph consumes 77 keypoints per frame. `tools/helper/extract_keypoint.py` produces them with
[RTMW-DW-X-L 384x288](https://github.com/open-mmlab/mmpose) through [rtmlib](https://github.com/Tau-J/rtmlib) (`performance` mode).

## Agreement with the released data

We re-extracted 12 ASL Citizen videos and compared them with the released `2731asl_citizen.pkl`:

| Setting | Points more than 1% of the frame away | Median error |
|---|---|---|
| Detect the person in every frame (default) | 0.76% | 0.0000 |
| `--det-every 5` | 11.96% | 0.0015 |
| `--det-every 10` | 15.97% | 0.0018 |

With one frame per batch the first figure is 0.63%. Remaining differences are concentrated in wrists and hands, mostly at low
model confidence. Keep `--det-every 1` when fine-tuning from the released checkpoints.

## Layout

Indices refer to the 133 COCO-WholeBody keypoints. `x` is divided by the frame width and `y` by the frame height; points
outside the image keep values below 0 or above 1.

| Output index | Part | COCO-WholeBody index |
|---|---|---|
| 0-5 | shoulders, elbows, wrists (left, right) | 5-10 |
| 6-26 | left hand | 91-111 |
| 27-47 | right hand | 112-132 |
| 48-64 | jaw line | 23-39 |
| 65-76 | outer lips | 71-82 |

## Usage

```bash
pip install rtmlib onnxruntime-gpu opencv-python-headless "numpy<2"

# One .npz per video. Safe to interrupt and rerun; use --shard i/n to run n processes.
python tools/helper/extract_keypoint.py path/to/videos path/to/keypoints --shard 0/1

# meta.csv columns: rel,label,signer,split,id
python tools/helper/build_pose_pkl.py meta.csv path/to/keypoints data/my_dataset/my_dataset.pkl
```

`rel` is the video path relative to the video folder, `split` is `train`, `val` or `test`, and `id` is unique per clip.
Split by signer: clips of one person in both train and test inflate the score.

Videos faster than 30 fps are subsampled by default (`--max-fps 0` keeps every frame).
