"""Compare two models on the same clips and list every sign that got worse.

A fine-tuned model can gain on average while losing a few signs, so the overall accuracy is not enough. Scores are the
joint and bone outputs of tools/test.py --out, averaged. Extra signs in the new model count as possible mistakes.

Usage: python tools/check_forgetting.py ANN_PKL SPLIT CLASSES_JSON --old J.pkl B.pkl ... --new J.pkl B.pkl ... [--max-drop 1.0]
Exit code 1 when the overall accuracy drops, or a sign loses more than --max-drop points and at least two clips.
"""
import argparse
import collections
import json
import math
import pickle
import sys

import numpy as np


def scores(files):
    out = []
    for f in files:
        with open(f, 'rb') as fp:
            out.append(np.array(pickle.load(fp)))
    return np.mean(out, 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('ann')
    p.add_argument('split')
    p.add_argument('classes')
    p.add_argument('--old', nargs='+', required=True)
    p.add_argument('--new', nargs='+', required=True)
    p.add_argument('--max-drop', type=float, default=1.0)
    a = p.parse_args()
    with open(a.ann, 'rb') as f:
        d = pickle.load(f)
    ids, names = set(d['split'][a.split]), json.load(open(a.classes, encoding='utf-8'))
    y = np.array([x['label'] for x in d['annotations'] if x['frame_dir'] in ids])
    old, new = scores(a.old), scores(a.new)
    assert len(old) == len(new) == len(y), (len(old), len(new), len(y))
    c0, c1 = old.argmax(1) == y, new.argmax(1) == y
    lost, won = int((c0 & ~c1).sum()), int((~c0 & c1).sum())
    n = lost + won  # exact McNemar test on the clips where the two models disagree
    pval = min(1., 2 * sum(math.comb(n, i) for i in range(min(lost, won) + 1)) / 2 ** n) if n else 1.
    print(f'top-1 {c0.mean():.2%} -> {c1.mean():.2%} on {len(y)} clips; lost {lost}, won {won}, McNemar p={pval:.3f}')
    bad = c1.mean() < c0.mean()
    for k in sorted(set(y)):
        i = y == k
        b, w = c0[i].mean() * 100, c1[i].mean() * 100
        if b == w:
            continue
        drop = b - w > a.max_drop and int(c0[i].sum() - c1[i].sum()) >= 2
        bad |= drop
        wrong = collections.Counter(names[q] for q in new[i].argmax(1) if q != k).most_common(3)
        print(f"  {'WORSE ' if drop else ''}{names[k]}: {b:.1f} -> {w:.1f} ({i.sum()} clips) {wrong}")
    sys.exit(int(bad))


if __name__ == '__main__':
    main()
