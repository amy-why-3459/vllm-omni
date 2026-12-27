# openSkydive spoken desktop benchmark

This Linux harness connects openSkydive LiveVoice and LiveBrain to a single
MiniCPM-o 5.5 duplex session. It sends 16 kHz speech and screenshots to the
Thinker and receives tool calls and text. It does not synthesize spoken replies.

Use only a disposable test environment with the supplied local pages.
The launcher creates a private Xvfb display, Xauthority file, home directory
and D-Bus session. The Chrome for Testing instance runs with its sandbox
disabled and external host resolution blocked. Do not use real accounts.

## Client setup

Use Python 3.12 and openSkydive revision
`0571162166102136f832c20195853db801f388fe`. Follow its
[Linux setup](https://github.com/ThinkFlowLab/openSkydive/blob/0571162166102136f832c20195853db801f388fe/docs/linux.md)
for the bridge and patched computer-use driver. Make sure the client can
import `computer_use_mcp.session` and the driver can locate its Python worker.
The benchmark also needs Pillow, NumPy, SciPy, websockets, python-xlib,
PyGObject with AT-SPI 2, pytest and piper-tts 1.9.2 for generating speech.
Install Xvfb, xauth, xdpyinfo, mcookie, Openbox, dbus-run-session, GNOME
Calculator, GNOME Dictionary and Chrome for Testing.

Set `OPENSKYDIVE_ROOT` to the absolute checkout path and `CHROME_PATH` to the
browser executable. Extract just the two mock mail files from the archived
[openSkydive experiment](https://github.com/Yunaik/openSkydive/pull/4).
Run the following from the vLLM-Omni repository root. The fixture files are
ignored by Git.

```bash
git -C "$OPENSKYDIVE_ROOT" fetch https://github.com/Yunaik/openSkydive.git refs/pull/4/head
git -C "$OPENSKYDIVE_ROOT" show a1690cfb154c8adcaffcce6635a841a4630e207d:docs/experiments/v3-experiments/source/01-benchmark-base.patch |
  git apply --directory=benchmarks/openskydive/fixtures --include='benchmarks/openskydive/fixtures/qa/live/mail_page.*'
cd benchmarks/openskydive
export PYTHONPATH="$PWD/fixtures/qa/live:$OPENSKYDIVE_ROOT/bridge:$OPENSKYDIVE_ROOT/qa/live${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest --noconftest -q test_adapter.py test_fast.py
./run.sh python check_wire.py form
./run.sh python check_desktop.py correction
```

These checks run without a model. For the voice tasks, put the Piper
`en_US-lessac-medium.onnx` voice and its matching `.onnx.json` file in
`data/` and run `python make_audio.py` once. Reuse the same WAV files across
configurations. Alternatively, supply mono 16 kHz signed 16-bit PCM WAV files
with the task names from `batch.sh`.

## Thinker server

The measured single-stage profile uses a benchmark-only registry override.
Apply it in a separate worktree so other deployments keep their normal
pipeline resolution. In the server environment, set `MODEL_PATH` to the
MiniCPM-o 5.5 checkpoint. From the vLLM-Omni repository root run the following
on one GPU. On managed machines, launch the server through the GPU scheduler.

```bash
git worktree add --detach ../openskydive-thinker HEAD
cd ../openskydive-thinker
git apply benchmarks/openskydive/thinker.patch
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code \
  --host 127.0.0.1 --port 19676 --served-model-name minicpm-o-5.5 \
  --stage-init-timeout 1800 --init-timeout 3000 --parallel-stage-init \
  --deploy-config "$PWD/benchmarks/openskydive/thinker.yaml"
```

## Run and score

In the client terminal, run `./batch.sh` from this directory. Each task gets a
new display and session. Existing JSON results are skipped. The unscored
`smoke` task checks 2 + 5. Seven scored tasks exercise an app correction,
two sums, train times, a form and two mock mail requests. Two separate
12-second quiet checks cover negation and speech addressed to another person.

The client requests `single_tool_call_per_unit`, matches results by call ID and
waits for an accepted voice request before acting. The driver binds approved
actions to the private window and requires two matching observations after
each action. A page change can invalidate a proposal before dispatch.
The model then receives a new view without replaying the input.

Inspect `results/<task>.json` for the independent verdict, observed desktop
state and ordered events. For successful tasks, `elapsed_s` measures time from
the end of the spoken input to the final reply, excluding external scoring.
For failed tasks it records time to stop. Desktop intervals overlap model
inference. The form and mail tasks are proxies for the
[published Gemini Live round](https://github.com/ThinkFlowLab/openSkydive/blob/0571162166102136f832c20195853db801f388fe/docs/benchmarks.md#spoken-round-22-december-2026).
Its platform, speech generator and early-start policy differ.
