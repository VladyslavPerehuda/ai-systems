import math
import sys
import types

import torch


def _hz_to_mel(freq):
    return 2595.0 * math.log10(1.0 + freq / 700.0)


def _mel_to_hz(mels):
    return 700.0 * (10 ** (mels / 2595.0) - 1.0)


def melscale_fbanks(n_freqs, f_min, f_max, n_mels, sample_rate, norm=None, mel_scale='htk'):
    if norm is not None or mel_scale != 'htk':
        raise NotImplementedError('only unnormalised HTK filters are supported')
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    f_pts = _mel_to_hz(torch.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2))
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return torch.clamp(torch.min(down, up), min=0.0)


def install():
    try:
        import torchaudio
        return
    except ImportError:
        pass
    module = types.ModuleType('torchaudio')
    functional = types.ModuleType('torchaudio.functional')
    functional.melscale_fbanks = melscale_fbanks
    module.functional = functional
    sys.modules['torchaudio'] = module
    sys.modules['torchaudio.functional'] = functional
