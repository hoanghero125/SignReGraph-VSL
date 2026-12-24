"""Extract the 77 SignReGraph keypoints from videos with RTMW-DW-X-L (rtmlib 'performance').

On ASL Citizen this reproduces the authors' released keypoints. Resumable: one .npz per video.
Usage: python extract_keypoint.py VIDEO_ROOT OUT_DIR --shard 0/6
"""
import argparse
import glob
import hashlib
import os
import os.path as osp

import cv2
import numpy as np

# COCO-WholeBody 133 -> 77: shoulders/elbows/wrists, both hands, jaw line, outer lips
IDX = list(range(5, 11)) + list(range(91, 133)) + list(range(23, 40)) + list(range(71, 83))
EXTS = ('.mp4', '.avi', '.mov', '.mkv')


def biggest_box(det, frame):
    """Largest detected person, (box or None, number of people)."""
    boxes = np.asarray(det(frame)).reshape(-1, 4)
    if len(boxes) == 0:
        return None, 0
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return boxes[area.argmax()].astype(np.float32), len(boxes)


def pose_batch(pose, frames, boxes):
    pre = [pose.preprocess(f, b) for f, b in zip(frames, boxes)]
    x = np.stack([p[0].transpose(2, 0, 1) for p in pre]).astype(np.float32)
    names = [o.name for o in pose.session.get_outputs()]
    out = pose.session.run(names, {pose.session.get_inputs()[0].name: x})
    res = [pose.postprocess([o[i:i + 1] for o in out], p[1], p[2]) for i, p in enumerate(pre)]
    return [r[0][0] for r in res], [r[1][0] for r in res]


def extract(path, det, pose, max_fps, det_every=1, batch=32):
    """Detect every `det_every` kept frames, interpolate boxes in between, run pose in batches."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    stride = max(1, round(fps / max_fps)) if max_fps and 0 < fps < 1000 else 1
    kps, scores, missed, multi, wh, i = [], [], 0, 0, (0, 0), -1
    prev, end = None, False
    while not end:
        frames = []
        while len(frames) < batch:
            if not cap.grab():
                end = True
                break
            i += 1
            if i % stride == 0:
                ok, frame = cap.retrieve()
                if ok:
                    frames.append(frame)
        if not frames:
            break
        h, w = frames[0].shape[:2]
        wh, n = (w, h), len(frames)
        at, found = [], []
        for t in sorted(set(range(0, n, det_every)) | {n - 1}):
            box, people = biggest_box(det, frames[t])
            missed += people == 0
            multi += people > 1
            if box is not None:
                at.append(t)
                found.append(box)
        if found:
            found = np.array(found)
            boxes = np.stack([np.interp(np.arange(n), at, found[:, c]) for c in range(4)], 1)
            prev = found[-1]
        else:
            boxes = np.repeat([prev if prev is not None else [0, 0, w, h]], n, 0)
        k, s = pose_batch(pose, frames, boxes.astype(np.float32))
        kps += [x[IDX] / [w, h] for x in k]
        scores += [x[IDX] for x in s]
    cap.release()
    if not kps:
        return None
    return dict(keypoint=np.array(kps, np.float32), score=np.array(scores, np.float32), fps=fps, stride=stride,
                missed=missed, multi=multi, wh=np.array(wh))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root')
    p.add_argument('out')
    p.add_argument('--shard', default='0/1')
    p.add_argument('--max-fps', type=float, default=30, help='subsample faster videos; 0 keeps every frame')
    p.add_argument('--det-every', type=int, default=1, help='run person detection every N kept frames')
    p.add_argument('--batch', type=int, default=32)
    a = p.parse_args()
    cv2.setNumThreads(1)
    import onnxruntime
    onnxruntime.set_default_logger_severity(3)
    from rtmlib import Wholebody
    m = Wholebody(mode='performance', backend='onnxruntime', device='cuda', to_openpose=False)
    assert m.pose_model.session.get_providers()[0] == 'CUDAExecutionProvider', 'GPU not in use'
    r, n = map(int, a.shard.split('/'))
    os.makedirs(a.out, exist_ok=True)
    done = 0
    for f in sorted(glob.glob(osp.join(glob.escape(a.root), '**', '*'), recursive=True)):
        rel = osp.relpath(f, a.root)
        key = hashlib.md5(rel.encode()).hexdigest()
        dst = osp.join(a.out, key + '.npz')
        if not f.lower().endswith(EXTS) or int(key, 16) % n != r or osp.exists(dst):
            continue
        try:
            res = extract(f, m.det_model, m.pose_model, a.max_fps, a.det_every, a.batch)
        except Exception as e:
            print('ERROR', key, repr(e), flush=True)
            continue
        if res is None:
            print('EMPTY', key, flush=True)
            continue
        with open(dst + '.tmp', 'wb') as fp:
            np.savez(fp, rel=rel, **res)
        os.replace(dst + '.tmp', dst)
        done += 1
        if done % 50 == 0:
            print('done', done, flush=True)
    print('SHARD_DONE', a.shard, done, flush=True)


if __name__ == '__main__':
    main()
