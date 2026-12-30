// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use crate::driver::{Driver, Machine, Step};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use vllm_omni::serving::speech::{self, Utterances};

#[pyfunction]
pub fn audio_delta(
    py: Python<'_>,
    data: &[u8],
    format: &str,
    metadata: Option<(u32, u32)>,
) -> String {
    py.detach(|| speech::audio_delta(data, format, metadata))
}

#[pyfunction]
pub fn audio_done(
    duration: Option<f64>,
    usage: Option<&str>,
    truncated: Option<bool>,
) -> PyResult<String> {
    let usage = usage
        .map(serde_json::from_str)
        .transpose()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(speech::audio_done(duration, usage, truncated))
}

#[pyfunction]
pub fn audio_error(message: &str, partial: bool) -> String {
    speech::audio_error(message, partial)
}

enum Phase {
    Read,
    Message,
    Configure,
    Generated,
    Close,
}

struct Session {
    service: Py<PyAny>,
    socket: Py<PyAny>,
    config: Py<PyAny>,
    input: Utterances,
    phase: Phase,
}

#[pyfunction]
pub fn speech_session(py: Python<'_>, service: Py<PyAny>, socket: Py<PyAny>) -> Driver {
    Driver::new(Session {
        service,
        socket,
        config: py.None(),
        input: Utterances::default(),
        phase: Phase::Read,
    })
}

impl Session {
    fn done(&self, py: Python<'_>, count: usize) -> PyResult<Step> {
        let event = PyDict::new(py);
        event.set_item("type", "session.done")?;
        event.set_item("utterance_index", self.input.index() - 1)?;
        event.set_item("total_sentences", count)?;
        Ok(Step::Await(self.socket.call_method1(
            py,
            "send_json",
            (event,),
        )?))
    }
}

impl Machine for Session {
    fn resume(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<Step> {
        let socket = self.socket.bind(py);
        let service = self.service.bind(py);
        let configured = !self.config.is_none(py);
        match std::mem::replace(&mut self.phase, Phase::Read) {
            Phase::Close => return Ok(Step::Return(py.None())),
            Phase::Generated => {
                let sent = service
                    .call_method1("_generation_precondition_error", (self.config.bind(py),))?
                    .is_none();
                return self.done(py, usize::from(sent));
            }
            Phase::Configure => {
                if value.is_none(py) {
                    if !configured {
                        return Ok(Step::Return(py.None()));
                    }
                } else {
                    let cfg = value.bind(py);
                    if cfg.getattr("text_input_mode")?.extract::<String>()? != "buffered"
                        || cfg.getattr("split_granularity")?.extract::<String>()? != "none"
                    {
                        // Continue at the same utterance boundary in the selected
                        // model-specific input processor without a second handshake.
                        return Ok(Step::Return(
                            (value, self.input.index())
                                .into_pyobject(py)?
                                .into_any()
                                .unbind(),
                        ));
                    }
                    self.config = value;
                }
            }
            Phase::Message => {
                if value.is_none(py) {
                    return Ok(Step::Return(py.None()));
                }
                let msg = value.bind(py);
                let kind = msg.call_method1("get", ("type",))?;
                let kind = kind.str()?;
                let kind = kind.to_str()?;
                let error = match kind {
                    "session.ping" => {
                        let pong = PyDict::new(py);
                        pong.set_item("type","session.pong")?;
                        return Ok(Step::Await(socket.call_method1("send_json",(pong,))?.unbind()));
                    }
                    "session.config" if self.input.is_open() =>
                        "session.config cannot be applied while an utterance is in progress; send input.done first".to_owned(),
                    "session.config" => {
                        self.phase = Phase::Configure;
                        return Ok(Step::Await(service.call_method1("_build_config",(socket,msg))?.unbind()));
                    }
                    _ if !configured => {
                        self.phase = Phase::Close;
                        format!("Expected session.config, got: {kind}")
                    }
                    "session.close" => {
                        self.phase = Phase::Close;
                        return Ok(Step::Await(socket.call_method0("close")?.unbind()));
                    }
                    "input.text" => {
                        let text = msg.call_method1("get",("text",""))?;
                        if let Ok(text) = text.cast::<PyString>() {
                            self.input.push(text.to_str()?);
                            self.phase = Phase::Message;
                            return Ok(Step::Await(service.call_method1("_receive_buffered",(socket,true))?.unbind()));
                        }
                        "input.text requires a string value".to_owned()
                    }
                    "input.done" => {
                        let (index, text) = self.input.finish();
                        if text.is_empty() { return self.done(py,0); }
                        self.phase = Phase::Generated;
                        let kwargs = PyDict::new(py);
                        kwargs.set_item("utterance_index",index)?;
                        kwargs.set_item("sentence_index",0)?;
                        return Ok(Step::Await(service.call_method("_generate_and_send",
                            (socket,self.config.bind(py),text), Some(&kwargs))?.unbind()));
                    }
                    _ => format!("Unknown message type: {kind}"),
                };
                return Ok(Step::Await(
                    service
                        .call_method1("_send_error", (socket, error))?
                        .unbind(),
                ));
            }
            Phase::Read => {}
        }
        self.phase = Phase::Message;
        Ok(Step::Await(
            service
                .call_method1("_receive_buffered", (socket, !self.config.is_none(py)))?
                .unbind(),
        ))
    }
}

// Read only after the previous ASGI write has completed. Backpressure,
// cancellation, and a disconnect therefore reach the original generator
// without a forwarding task or an unbounded channel of PCM chunks.
#[pyclass]
pub struct AudioStream {
    #[pyo3(get)]
    total_bytes: usize,
}

#[pymethods]
impl AudioStream {
    #[new]
    fn new() -> Self {
        Self { total_bytes: 0 }
    }

    fn send(
        slf: Py<Self>,
        py: Python<'_>,
        stream: Bound<'_, PyAny>,
        socket: Bound<'_, PyAny>,
        start: Py<PyAny>,
    ) -> PyResult<Driver> {
        Ok(Driver::new(Frames {
            counter: slf,
            next: py.import("builtins")?.getattr("anext")?.unbind(),
            stream: stream.call_method0("__aiter__")?.unbind(),
            send: socket.getattr("send_bytes")?.unbind(),
            start: Some(start),
            phase: FramePhase::Read,
        }))
    }
}

enum FramePhase {
    Read,
    Chunk,
    Started(Py<PyAny>),
}

struct Frames {
    counter: Py<AudioStream>,
    next: Py<PyAny>,
    stream: Py<PyAny>,
    send: Py<PyAny>,
    start: Option<Py<PyAny>>,
    phase: FramePhase,
}

impl Machine for Frames {
    fn resume(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<Step> {
        let chunk = match std::mem::replace(&mut self.phase, FramePhase::Read) {
            FramePhase::Read => {
                self.phase = FramePhase::Chunk;
                return Ok(Step::Await(
                    self.next.call1(py, (self.stream.bind(py), py.None()))?,
                ));
            }
            FramePhase::Chunk => {
                if value.is_none(py) {
                    return Ok(Step::Return(py.None()));
                }
                if let Some(start) = self.start.take() {
                    self.phase = FramePhase::Started(value);
                    return Ok(Step::Await(start.call0(py)?));
                }
                value
            }
            FramePhase::Started(first) => {
                // The model adapter supplies the optional WAV header once
                // the actual sample rate and channel count are known.
                if value.is_none(py) {
                    first
                } else {
                    value.bind(py).add(first)?.unbind()
                }
            }
        };
        self.counter.borrow_mut(py).total_bytes += chunk.bind(py).len()?;
        Ok(Step::Await(self.send.call1(py, (chunk,))?))
    }
}
