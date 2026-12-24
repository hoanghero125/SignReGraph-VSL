"""Recognize the sign in each video and print it as text. Needs only onnxruntime, rtmlib, opencv and numpy.

Usage: python tools/sign2text.py --model vsl.onnx --classes classes.json VIDEO [VIDEO ...]
"""
import argparse
import json
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), 'helper'))


def test_clips(num_frames, clip_len, num_clips=10, seed=255):
    """Same deterministic sampling as UniformSampleFrames in test mode."""
    rng = np.random.RandomState(seed)
    out = []
    for i in range(num_clips):
        rng.rand()  # keep the random stream aligned with UniformSampleFrames
        rng.randint(1)
        if num_frames < clip_len:
            start = i if num_frames < num_clips else i * num_frames // num_clips
            inds = np.arange(start, start + clip_len)
        elif num_frames < clip_len * 2:
            pick = rng.choice(clip_len + 1, num_frames - clip_len, replace=False)
            offset = np.zeros(clip_len + 1, dtype=np.int64)
            offset[pick] = 1
            inds = np.arange(clip_len) + np.cumsum(offset)[:-1]
        else:
            bids = np.array([k * num_frames // clip_len for k in range(clip_len + 1)])
            inds = bids[:clip_len] + rng.randint(np.diff(bids))
        out.append(np.mod(inds, num_frames))
    return np.stack(out)


class Sign2Text:
    def __init__(self, model, classes, device='cuda', bone_weight=0.5):
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        prov = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device == 'cuda' else ['CPUExecutionProvider']
        self.net = ort.InferenceSession(model, providers=prov)
        self.clip_len = self.net.get_inputs()[0].shape[1]
        self.classes = json.load(open(classes, encoding='utf-8'))
        self.w, self.device, self.pose = bone_weight, device, None

    def from_keypoints(self, kp):
        """kp: (T, 77, 2), x and y divided by frame width and height."""
        x = kp[test_clips(len(kp), self.clip_len)].astype(np.float32)
        joint, bone = (p.mean(0) for p in self.net.run(None, {'keypoint': x}))
        return (1 - self.w) * joint + self.w * bone

    def __call__(self, video, topk=5):
        from extract_keypoint import extract
        if self.pose is None:
            from rtmlib import Wholebody
            self.pose = Wholebody(mode='performance', backend='onnxruntime', device=self.device, to_openpose=False)
        res = extract(video, self.pose.det_model, self.pose.pose_model, 30)
        if res is None:
            raise ValueError(f'cannot read {video}')
        p = self.from_keypoints(res['keypoint'])
        return [(self.classes[i], float(p[i])) for i in p.argsort()[::-1][:topk]]


def main():
    a = argparse.ArgumentParser()
    a.add_argument('videos', nargs='+')
    a.add_argument('--model', required=True)
    a.add_argument('--classes', required=True)
    a.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    a.add_argument('--bone-weight', type=float, default=0.5)
    a.add_argument('--min-conf', type=float, default=0.0, help='print "?" below this confidence')
    a = a.parse_args()
    s2t = Sign2Text(a.model, a.classes, a.device, a.bone_weight)
    for v in a.videos:
        try:
            top = s2t(v)
        except ValueError as e:
            print(e, file=sys.stderr)
            continue
        text = top[0][0] if top[0][1] >= a.min_conf else '?'
        print(f"{osp.basename(v)}\t{text}\t" + ', '.join(f'{c} {p:.0%}' for c, p in top[:3]))


if __name__ == '__main__':
    main()
