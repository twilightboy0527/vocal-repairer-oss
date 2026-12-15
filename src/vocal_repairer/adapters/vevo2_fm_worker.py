"""One FM-only call inside the separately installed Vevo2 POC interpreter.

Never import this module's runtime dependencies into the application process.
No downloads, AR, pitch shifting, gain matching, trimming, padding or stretching.
"""
from __future__ import annotations

import argparse
from math import gcd
import os
from pathlib import Path
import random
import sys


def call_fm(official, pipeline, guide: Path, target: Path, output: Path) -> None:
    if pipeline.ar_model is not None or hasattr(pipeline, "style_tokenizer"):
        raise RuntimeError("FM-only requires AR and prosody tokenizer to remain unloaded")
    if output.exists():
        raise FileExistsError(output)
    official.inference_pipeline = pipeline
    official.vevo2_fm(
        content_wav_path=str(guide), reference_wav_path=str(target),
        output_path=str(output), shifted_src=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--guide", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, choices=(44100, 48000), required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    root = args.runtime_root.resolve(strict=True)
    args.guide = args.guide.resolve(strict=True)
    args.target = args.target.resolve(strict=True)
    args.output = args.output.resolve()
    # Exclusive marker precedes even model loading; a failed attempt is not retried.
    with args.output.with_suffix(".started").open("x", encoding="utf-8") as marker:
        marker.write("FM-only; shifted_src=False; one attempt; production_approved=False\n")
    if args.output.exists():
        raise FileExistsError(args.output)

    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The existing POC requires CUDA; no implicit fallback")
    sys.path.insert(0, str(root / "Amphion"))
    # The unchanged POC config names whisper_stats.pt relative to Amphion.
    os.chdir(root / "Amphion")
    from models.svc.vevo2 import infer_vevo2_fm as official, vevo2_utils

    original_load = vevo2_utils.whisper.load_model

    def cached_load(name, device=None, **kwargs):
        if name != "medium":
            raise RuntimeError("Only the existing local Whisper medium asset is allowed")
        return original_load(str(root / "cache/whisper/medium.pt"), device=device, **kwargs)

    vevo2_utils.whisper.load_model = cached_load
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = root / "ckpts/Vevo2"
    fm = model / "acoustic_modeling/fm_emilia101k_singnet7k_repa"
    vocoder = model / "vocoder"
    pipeline = vevo2_utils.Vevo2InferencePipeline(
        content_style_tokenizer_ckpt_path=str(model / "tokenizer/contentstyle_fvq16384_12.5hz"),
        fmt_cfg_path=str(fm / "config.json"), fmt_ckpt_path=str(fm),
        vocoder_cfg_path=str(vocoder / "config.json"), vocoder_ckpt_path=str(vocoder),
        device=torch.device("cuda"),
    )
    raw = args.output.with_name("raw-24k.wav")
    call_fm(official, pipeline, args.guide, args.target, raw)
    samples, rate = sf.read(raw, dtype="float64")
    if rate != 24000 or samples.ndim != 1 or not len(samples):
        raise RuntimeError("Unexpected FM output format")
    if not np.isfinite(samples).all() or not np.any(samples):
        raise RuntimeError("FM output is non-finite or silent")
    factor = gcd(rate, args.sample_rate)
    canonical = resample_poly(samples, args.sample_rate // factor, rate // factor)
    if not np.isfinite(canonical).all() or np.max(np.abs(canonical)) >= 32767 / 32768:
        raise RuntimeError("FM output clips; no automatic gain correction")
    with args.output.open("xb") as output:
        sf.write(output, canonical, args.sample_rate, format="WAV", subtype="PCM_16")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
