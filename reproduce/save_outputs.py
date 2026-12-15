"""Save received PCM from completed benchmark sessions after collecting their original metrics."""

import os
from pathlib import Path

from vllm.entrypoints.cli.main import main

from vllm_omni.benchmarks import duplex_session_metrics
from vllm_omni.clients.duplex import write_pcm16_wav

collect = duplex_session_metrics.collect_duplex_session_metrics
audio_root = Path(os.environ["MINICPM_PR_AUDIO_DIR"])


def collect_with_audio(collector, **kwargs):
    bundle = collect(collector, **kwargs)
    sample = str(kwargs["session_id"])
    if sample.isdecimal():
        audio = collector.audio_bytes()
        if audio:
            write_pcm16_wav(audio_root / f"{sample}.wav", audio, sample_rate_hz=collector.output_sample_rate_hz)
    return bundle


duplex_session_metrics.collect_duplex_session_metrics = collect_with_audio
main()
