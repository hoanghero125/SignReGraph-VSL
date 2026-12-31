"""Add clips from a second source to an annotation .pkl: new recordings of known signs, and new signs.

The old clips stay in the training set, so the model rehearses them while it learns the new ones. Scarce signs are
repeated: known signs up to 8x (at most 40 clips), new signs up to about 60 clips.

ITEMS_JSON: {"new": [new sign, ...], "items": [{"rel": video path given to extract_keypoint.py, "sign": ..., "signer": ...,
"part": "train" or "test"}, ...]}. Choose "part" by signer, never by clip.

Usage: python merge_signs.py OLD_PKL OLD_CLASSES_JSON ITEMS_JSON KP_DIR OUT_PKL OUT_CLASSES_JSON [--all]
Adds two splits: "new_test" (held-out clips of the second source) and "both_test" (old test clips, then those).
--all trains on every clip of both sources, for the model to release; it leaves nothing to measure on.
"""
import argparse
import collections
import hashlib
import json
import os.path as osp
import pickle

import numpy as np


def repeat(annos, n_old):
    count, out = collections.Counter(a['label'] for a in annos), []
    for a in annos:
        n = count[a['label']]
        goal = 60 if a['label'] >= n_old else min(40, 8 * n)
        out += [dict(a, frame_dir=f"{a['frame_dir']}_{i:02d}") for i in range(max(1, round(goal / n)))]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ('old_pkl', 'old_classes', 'items', 'kp_dir', 'out_pkl', 'out_classes'):
        p.add_argument(a)
    p.add_argument('--all', action='store_true')
    a = p.parse_args()
    with open(a.old_pkl, 'rb') as f:
        old = pickle.load(f)
    items = json.load(open(a.items, encoding='utf-8'))
    names = json.load(open(a.old_classes, encoding='utf-8'))
    n_old, names = len(names), names + items['new']  # old labels keep their index
    parts, missing = {'train': [], 'test': []}, 0
    for x in items['items']:
        f = osp.join(a.kp_dir, hashlib.md5(x['rel'].encode()).hexdigest() + '.npz')
        if not osp.exists(f):
            missing += 1
            continue
        z = np.load(f)
        kp = z['keypoint'].astype(np.float32)[None]
        parts['train' if a.all else x['part']].append(dict(
            frame_dir='new_' + osp.splitext(x['rel'])[0], label=names.index(x['sign']), total_frames=kp.shape[1],
            keypoint=kp, keypoint_score=np.full(kp.shape[:3], .9, np.float32), signer='new_' + str(x['signer'])))
    train, s = repeat(parts['train'], n_old), old['split']
    base = s['train'] + s['val'] + s['test'] if a.all else s['train']
    split = dict(s, train=base + [x['frame_dir'] for x in train])
    if not a.all:
        split['new_test'] = [x['frame_dir'] for x in parts['test']]
        split['both_test'] = s['test'] + split['new_test']
    annos = old['annotations'] + train + parts['test']
    assert len({x['frame_dir'] for x in annos}) == len(annos), 'duplicate ids'
    with open(a.out_pkl, 'wb') as f:
        pickle.dump(dict(split=split, annotations=annos), f, protocol=4)
    json.dump(names, open(a.out_classes, 'w', encoding='utf-8'), ensure_ascii=False)
    print({k: len(v) for k, v in split.items()}, len(names), 'signs, missing keypoints', missing)


if __name__ == '__main__':
    main()
