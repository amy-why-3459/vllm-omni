import json
import sys
import tempfile
import time
from contextlib import ExitStack
from multiprocessing import get_context

import torch
from vllm_omni.model_executor.models.minicpmo_4_5.duplex import encoder_instance as enc

ROWS = (13, 64, 208, 512, 2048)
DEVICE = torch.device("cuda", 0)


def child_main(pipe, directory, mode):
    with pipe, ExitStack() as stack, torch.inference_mode():
        tensors = {
            rows: torch.arange(rows * 4096, device=DEVICE, dtype=torch.int32)
            .remainder_(113)
            .to(torch.bfloat16)
            .view(rows, 4096)
            for rows in ROWS
        }
        producer = enc._connector(directory, "ec_producer")
        if mode == "candidate":
            buf, _ = stack.enter_context(enc._cuda_ipc_buffer(DEVICE, handle=pipe.recv_bytes()))
        torch.accelerator.synchronize(DEVICE)
        enc._send(pipe, True)
        while True:
            rows = enc._receive(pipe)
            if not rows:
                break
            chunks = list(tensors[rows].split(max(1, rows // 4)))
            out = enc._publish(producer, chunks, buf) if mode == "candidate" else enc._publish(producer, chunks)
            enc._send(pipe, out)


def main(mode):
    ctx = get_context("spawn")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as directory, ExitStack() as stack, torch.inference_mode():
        parent, child = ctx.Pipe()
        worker = ctx.Process(target=child_main, args=(child, directory, mode))
        worker.start()
        child.close()
        try:
            torch.empty(1, device=DEVICE)
            if mode == "candidate":
                buf, handle = stack.enter_context(enc._cuda_ipc_buffer(DEVICE))
                parent.send_bytes(handle)
            assert parent.poll(180) and enc._receive(parent)
            consumer = enc._connector(directory, "ec_consumer")

            def get(rows):
                enc._send(parent, rows)
                desc = enc._receive(parent)
                if mode == "candidate":
                    assert isinstance(desc[0], dict)
                    return enc._consume(consumer, directory, desc, buf)
                return enc._consume(consumer, directory, desc)

            for rows in ROWS:
                values = torch.cat(get(rows)).flatten()
                expected = (
                    torch.arange(rows * 4096, device=DEVICE, dtype=torch.int32).remainder_(113).to(torch.bfloat16)
                )
                torch.testing.assert_close(values, expected, atol=0, rtol=0)
            torch.accelerator.synchronize(DEVICE)
            trace = ROWS * 24
            start = time.monotonic()
            for rows in trace:
                get(rows)
            torch.accelerator.synchronize(DEVICE)
            elapsed = time.monotonic() - start
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        batches=len(trace),
                        bytes=sum(trace) * 4096 * 2,
                        wall_s=elapsed,
                        ms_per_batch=elapsed * 1000 / len(trace),
                    )
                ),
                flush=True,
            )
            enc._send(parent, 0)
            worker.join(30)
            assert worker.exitcode == 0
        finally:
            parent.close()
            if worker.is_alive():
                worker.kill()
                worker.join()


if __name__ == "__main__":
    main(sys.argv[1])
