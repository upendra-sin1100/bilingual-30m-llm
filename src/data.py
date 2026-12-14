"""Memory-mapped, mix-weighted batch sampler over the per-domain .bin files from stage 1."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class MixBatcher:
    def __init__(self, bin_dir, mix: dict, seq_len: int, split: str):
        self.seq_len = seq_len
        self.domains, self.mm, w = [], {}, []
        for d, share in mix.items():
            f = Path(bin_dir) / f"{split}_{d}.bin"
            if not f.exists() or f.stat().st_size < 2 * (seq_len + 2):
                print(f"[data] skipping domain '{d}' ({split}): no/too little data")
                continue
            self.domains.append(d)
            self.mm[d] = np.memmap(f, dtype=np.uint16, mode="r")
            w.append(share)
        assert self.domains, f"no {split} data found in {bin_dir}"
        self.p = np.array(w, dtype=np.float64) / sum(w)

    def batch(self, n_seq: int, rng: np.random.Generator, domain: str | None = None):
        """Returns x, y int64 tensors of shape (n_seq, seq_len). y is x shifted by one."""
        L = self.seq_len
        buf = np.empty((n_seq, L + 1), dtype=np.int64)
        picks = [domain] * n_seq if domain else rng.choice(self.domains, size=n_seq, p=self.p)
        for i, d in enumerate(picks):
            mm = self.mm[d]
            off = int(rng.integers(0, len(mm) - L - 1))
            buf[i] = mm[off: off + L + 1]
        t = torch.from_numpy(buf)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()
