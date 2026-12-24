"""Export trained joint + bone checkpoints as one ONNX file: keypoints (N,100,77,2) -> class probabilities.

Usage: PYTHONPATH=. python tools/export_onnx.py JOINT_CFG JOINT_CKPT BONE_CFG BONE_CKPT OUT.onnx

A checkpoint argument may list several comma-separated files; their probabilities are averaged within the stream.
"""
import sys

import torch
import torch.nn as nn
from mmcv import Config
from mmcv.runner import load_checkpoint

from signregraph.datasets.pipelines import JointToBone
from signregraph.models import build_model


class Fused(nn.Module):
    def __init__(self, joint, bone):
        super().__init__()
        self.joint, self.bone = nn.ModuleList(joint), nn.ModuleList(bone)
        parent = torch.arange(77)
        for child, par in JointToBone('sign_language').pairs:
            parent[child] = par
        self.register_buffer('parent', parent)

    def stream(self, nets, x):
        return sum(net.cls_head(net.extract_feat(x[:, None])[0]).softmax(1) for net in nets) / len(nets)

    def forward(self, keypoint):
        bone = keypoint - keypoint.index_select(2, self.parent)
        return self.stream(self.joint, keypoint), self.stream(self.bone, bone)


def load(cfg, ckpts):
    return [load_one(cfg, ckpt) for ckpt in ckpts.split(',')]


def load_one(cfg, ckpt):
    net = build_model(Config.fromfile(cfg).model)
    load_checkpoint(net, ckpt, map_location='cpu', strict=True)
    net.backbone.hand_reconstruction = nn.Identity()  # training-only branch
    return net


def main(jc, jp, bc, bp, out):
    net = Fused(load(jc, jp), load(bc, bp)).eval()
    clip_len = Config.fromfile(jc).data.test.pipeline[0].clip_len
    with torch.no_grad():
        torch.onnx.export(net, torch.rand(2, clip_len, 77, 2), out, input_names=['keypoint'],
                          output_names=['joint', 'bone'], opset_version=14,
                          dynamic_axes={k: {0: 'n'} for k in ('keypoint', 'joint', 'bone')})


if __name__ == '__main__':
    main(*sys.argv[1:6])
