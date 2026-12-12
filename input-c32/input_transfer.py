"""One pass over a mixed batch-size trace from host patches to encoder-ready BF16 CUDA tensors."""
import json
import sys
import time
from contextlib import ExitStack
from multiprocessing import get_context

import torch
from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_instance as enc

DEVICE = torch.device("cuda", 0)
TRACE = (1, 2, 4, 8) * 12


def decode(channel, mode):
    with channel, torch.inference_mode(), ExitStack() as stack:
        if mode == "ipc":
            slot, _ = stack.enter_context(enc._cuda_ipc_buffer(DEVICE, handle=channel.recv_bytes()))
        enc._send(channel, True)
        while True:
            operation, data, verify = enc._receive(channel)
            if operation == "stop":
                return
            frames = enc._mapped_vision_inputs(data, slot) if operation == "ipc" else data
            pixels = [f["pixel_values"][0][0].to(DEVICE, torch.bfloat16) for f in frames]
            if verify:
                for index, pixel in enumerate(pixels):
                    assert torch.equal(pixel, build_patch(index).to(DEVICE, torch.bfloat16))
            torch.accelerator.current_stream(DEVICE).synchronize()
            enc._send(channel, len(pixels))


def build_patch(index):
    return (torch.arange(3 * 448 * 448, dtype=torch.float32) % 251).view(3, 14, -1) / 255 + index


def run(mode):
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=decode, args=(child, mode))
    data = [{"pixel_values": [[build_patch(i)]], "tgt_sizes": [torch.tensor([[32, 32]])]} for i in range(8)]
    with parent, ExitStack() as stack:
        proc.start()
        child.close()
        try:
            if mode == "ipc":
                slot, handle = stack.enter_context(enc._cuda_ipc_buffer(DEVICE))
                assert handle
                parent.send_bytes(handle)
                stream = torch.Stream(device=DEVICE)
            assert parent.poll(120) and enc._receive(parent)
            def send(n, verify):
                frames = data[:n]
                info = enc._stage_vision_inputs(frames, slot, stream) if mode == "ipc" else None
                enc._send(parent, ("ipc", info, verify) if info is not None else ("socket", frames, verify))
                assert parent.poll(60) and enc._receive(parent) == n
                return info is not None
            for count in sorted(set(TRACE)):
                send(count, True)
            start = time.perf_counter()
            fast = sum(send(count, False) for count in TRACE)
            elapsed = time.perf_counter() - start
            print(json.dumps(dict(mode=mode, n=len(TRACE), fast=fast, seconds=elapsed, ms=1000*elapsed/len(TRACE), verified=True)))
            enc._send(parent, ("stop", None, None))
            proc.join(30)
            assert proc.exitcode == 0
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()


if __name__ == "__main__":
    run(sys.argv[1])
