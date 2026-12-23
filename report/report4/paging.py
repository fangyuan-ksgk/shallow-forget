"""Optionally page FP32 Adam moments between steps, without changing arithmetic."""

import os, torch


def page(opt, dst):
    if os.getenv("PAGE", "0") == "0":
        return
    for param, d in opt.state.items():
        if param.numel() < 10000000:
            continue
        for k in ("exp_avg", "exp_avg_sq"):
            if k in d:
                d[k] = d[k].to(dst)
