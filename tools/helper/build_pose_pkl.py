"""Pack .npz keypoints from extract_keypoint.py into a SignReGraph annotation .pkl.

META_CSV columns: rel (video path relative to the video root), label, signer, split, id
Usage: python build_pose_pkl.py META_CSV KP_DIR OUT_PKL
"""
import csv
import hashlib
import os.path as osp
import pickle
import sys

import numpy as np


def main(meta, kp_dir, out):
    split, annos, missing, short = {'train': [], 'val': [], 'test': []}, [], 0, 0
    for r in csv.DictReader(open(meta, encoding='utf-8')):
        f = osp.join(kp_dir, hashlib.md5(r['rel'].encode()).hexdigest() + '.npz')
        if not osp.exists(f):
            missing += 1
            continue
        z = np.load(f)
        kp = z['keypoint'].astype(np.float32)[None]  # M T V C, coordinates divided by frame width/height
        assert kp.shape[2:] == (77, 2) and np.isfinite(kp).all(), r['id']
        if kp.shape[1] < 10:
            short += 1
            continue
        annos.append(dict(frame_dir=r['id'], label=int(r['label']), total_frames=kp.shape[1], keypoint=kp,
                          keypoint_score=np.full(kp.shape[:3], .9, np.float32), signer=r['signer']))
        split[r['split']].append(r['id'])
    assert len({a['frame_dir'] for a in annos}) == len(annos), 'duplicate ids'
    with open(out, 'wb') as fp:
        pickle.dump(dict(split=split, annotations=annos), fp, protocol=4)
    print({k: len(v) for k, v in split.items()}, 'missing keypoints', missing, 'shorter than 10 frames', short)


if __name__ == '__main__':
    main(*sys.argv[1:4])
