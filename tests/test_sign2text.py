"""The standalone sampler must pick the same frames as the training pipeline in test mode."""
import os.path as osp
import sys

import numpy as np
import pytest

sys.path.insert(0, osp.join(osp.dirname(__file__), '..', 'tools'))
from sign2text import test_clips as sample_clips  # noqa: E402

from signregraph.datasets.pipelines import UniformSampleFrames  # noqa: E402


@pytest.mark.parametrize('frames', [5, 40, 99, 100, 101, 150, 199, 200, 201, 485])
@pytest.mark.parametrize('clip_len', [80, 100])
def test_matches_uniform_sample_frames(frames, clip_len):
    ref = UniformSampleFrames(clip_len=clip_len, num_clips=10)
    out = ref(dict(total_frames=frames, start_index=0, test_mode=True))['frame_inds']
    np.testing.assert_array_equal(sample_clips(frames, clip_len).reshape(-1), out)
