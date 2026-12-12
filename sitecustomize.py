import dataclasses
import functools
import hashlib
import json
import time
from pathlib import Path

from wrapt import register_post_import_hook

trace = Path(__file__).with_name("server-events.jsonl")


def emit(kind, **values):
    with trace.open("a") as out:
        out.write(json.dumps(dict(time=time.time(), event=kind, **values), default=str) + "\n")


def channel(module):
    cls = module.ModelChannel
    stage_output = cls._on_stage_output_item

    @functools.wraps(stage_output)
    async def stage(self, item):
        emit(
            "stage.output",
            stage=item.stage_id,
            request=item.request_id,
            turn=item.context.model_turn_id,
            session=self._ctx.session.session_id,
        )
        return await stage_output(self, item)

    cls._on_stage_output_item = stage
    projected = cls._send_one_model_output_event

    @functools.wraps(projected)
    async def model_output(self, model_result, **kwargs):
        fields = {
            k: v
            for k, v in model_result.items()
            if isinstance(v, (str, int, float, bool)) and len(str(v)) <= 150 and k not in ("audio", "session_id")
        }
        emit(
            "model.output",
            session=self._ctx.session.session_id,
            response=self._ctx.session.active_response_id,
            fields=fields,
        )
        return await projected(self, model_result, **kwargs)

    cls._send_one_model_output_event = model_output
    for name in (
        "_record_submitted_unit",
        "_record_unit_audio_progress",
        "record_unit_stage0_forwarded",
        "resolve_interruption_rollback_seq",
    ):

        def wrap(method, action):
            @functools.wraps(method)
            def run(self, *a, **kw):
                result = method(self, *a, **kw)
                sess = self._ctx.session
                payload = kw.get("payload") or {}
                args = {k: v for k, v in kw.items() if k != "payload"}
                if a and dataclasses.is_dataclass(a[0]):
                    args.update(dataclasses.asdict(a[0]))
                emit(
                    action,
                    session=sess.session_id,
                    request=sess.active_request_id,
                    response=sess.active_response_id,
                    args=args,
                    media=payload.get("type") if isinstance(payload, dict) else None,
                    result=result,
                    ledger=[dataclasses.asdict(u) for u in self._ctx.run.submitted_unit_ledger],
                )
                return result

            return run

        setattr(cls, name, wrap(getattr(cls, name), name))


def worker(module):
    cls = module.MiniCPMO45Stage0DuplexRuntime
    original = cls._build_tail_rollback_prefill

    def digest(self, unit):
        import torch

        rows = self._slice_embed_list(
            unit.embeds, 0, unit.input_len if unit.input_len is not None else len(unit.token_ids)
        )
        t = torch.cat([self._as_2d_tensor(r) for r in rows]).detach().contiguous().view(torch.uint8).cpu().numpy()
        return hashlib.sha256(t.tobytes()).hexdigest()

    @functools.wraps(original)
    def wrapped(self, state, tail_rb, **kw):
        units = [*state.carried_window_units, *state.window_units]
        if state.pending_window_unit:
            units.append(state.pending_window_unit)
        wanted = {seq for seq, n in tail_rb["rolled_unit_inputs"] if n is not None}
        before = {u.seq: digest(self, u) for u in units if u.seq in wanted}
        old = {u.seq: u.token_ids[u.input_len :] for u in units if u.input_len is not None}
        first = units[tail_rb["kept_unit_count"]]
        snapshot = first.history_before
        try:
            result = original(self, state, tail_rb, **kw)
        except Exception as exc:
            emit(
                "worker.rollback.failed",
                session=state.session_id,
                plan=tail_rb,
                error=str(exc),
                sources=[(u.seq, u.input_len, len(u.token_ids)) for u in units],
            )
            raise
        after = {u.seq: digest(self, u) for u in state.window_units if u.seq in wanted}
        emit(
            "worker.rollback",
            session=state.session_id,
            seq=kw.get("seq"),
            plan=tail_rb,
            old_suffix_ids=old,
            kept_seqs=[u.seq for u in state.window_units],
            media_before=before,
            media_after=after,
            new_suffix_ids={u.seq: u.token_ids[u.input_len :] for u in state.window_units if u.input_len is not None},
            history_restored=state.generated_tokens == snapshot,
            pending_speech=state.pending_speech_context,
        )
        return result

    cls._build_tail_rollback_prefill = wrapped


register_post_import_hook(channel, "vllm_omni.engine.duplex.session.model_channel")
register_post_import_hook(worker, "vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0")
