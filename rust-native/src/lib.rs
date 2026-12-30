// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use pyo3::exceptions::{PyLookupError, PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use vllm_omni::coordinator::{CoordinatorClient as Client, ReplicaStatus as Status};
use vllm_omni::duplex::{ReplayError as Error, ReplayJournal as Journal};

mod companions;
mod delivery;
mod dispatch;
mod driver;
mod pipeline;
mod rollout;
mod runtime;
mod serving;
mod speech;
mod stage_call;

type ReplicaRow = (String, String, i64, &'static str, i64, f64, f64);

#[pyfunction]
fn forwarding_plan(inputs: Vec<Vec<i64>>, auxiliary: Vec<bool>) -> Vec<usize> {
    vllm_omni::orchestration::forwarding_plan(&inputs, &auxiliary)
}

#[pyclass]
struct RouteTable(vllm_omni::serving::dispatch::RouteTable);

type RouteSpec = (Option<String>, Option<bool>, Vec<String>);
type RouteResult = (usize, Option<bool>, Vec<(String, String)>);

#[pymethods]
impl RouteTable {
    #[new]
    fn new(routes: Vec<RouteSpec>) -> PyResult<Self> {
        use vllm_omni::serving::dispatch::{RoutePattern, RouteTable};
        let routes = routes
            .into_iter()
            .map(|(pattern, websocket, methods)| RoutePattern {
                pattern,
                websocket,
                methods,
            })
            .collect();
        RouteTable::new(routes)
            .map(Self)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
    fn resolve(&self, websocket: bool, method: &str, path: &str) -> Vec<RouteResult> {
        self.0
            .resolve(websocket, method, path)
            .into_iter()
            .map(|m| {
                let params = m
                    .params
                    .into_iter()
                    .map(|(k, v)| (k.to_owned(), v.to_owned()))
                    .collect();
                (m.index, m.full, params)
            })
            .collect()
    }
}

#[pyclass]
struct CoordinatorClient(Client);

#[pymethods]
impl CoordinatorClient {
    #[new]
    fn new(py: Python<'_>, endpoint: String) -> PyResult<Self> {
        py.detach(move || Client::connect(&endpoint))
            .map(Self)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }

    #[pyo3(signature = (stage_id=None))]
    fn snapshot(&self, stage_id: Option<i64>) -> (f64, Vec<ReplicaRow>) {
        let view = self.0.snapshot();
        let rows = view
            .replicas
            .iter()
            .filter(|replica| stage_id.is_none_or(|id| replica.stage_id == id))
            .map(|replica| {
                let status = match replica.status {
                    Status::Up => "up",
                    Status::Down => "down",
                    Status::Error => "error",
                };
                (
                    replica.input_addr.clone(),
                    replica.output_addr.clone(),
                    replica.stage_id,
                    status,
                    replica.queue_length,
                    replica.last_heartbeat,
                    replica.registered_at,
                )
            })
            .collect();
        (view.timestamp, rows)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.0.close())
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }
}

#[pyclass]
struct ReplayJournal(Journal<Py<PyAny>>);

#[pymethods]
impl ReplayJournal {
    #[new]
    fn new(max_bytes: usize, ttl_s: f64) -> PyResult<Self> {
        if max_bytes == 0 || ttl_s <= 0.0 {
            return Err(PyValueError::new_err("journal limits must be positive"));
        }
        Ok(Self(Journal::new(max_bytes, ttl_s)))
    }

    #[getter]
    fn last_sequence(&self) -> u64 {
        self.0.head()
    }

    #[getter]
    fn retained_bytes(&self) -> usize {
        self.0.retained()
    }

    #[getter]
    fn overflowed(&self) -> bool {
        self.0.overflowed()
    }

    fn record(&mut self, entry: Py<PyAny>, bytes: usize, now: f64) -> PyResult<()> {
        self.0
            .record(entry, bytes, now)
            .map_err(|_| PyOverflowError::new_err("duplex event journal byte limit exceeded"))
    }

    fn acknowledge(&mut self, sequence: u64) -> PyResult<usize> {
        self.0
            .acknowledge(sequence)
            .map_err(|_| PyValueError::new_err("acknowledged sequence is newer than journal head"))
    }

    fn prune(&mut self, now: f64) -> usize {
        self.0.prune(now)
    }

    fn replay_after(
        &mut self,
        py: Python<'_>,
        sequence: u64,
        now: f64,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let entries = self
            .0
            .replay_after(sequence, now)
            .map_err(|err| match err {
                Error::Gap => PyLookupError::new_err(
                    "requested sequence is older than retained journal boundary",
                ),
                Error::Overflow => {
                    PyLookupError::new_err("duplex event journal overflowed; replay is incomplete")
                }
                Error::Future => {
                    PyValueError::new_err("requested sequence is newer than journal head")
                }
            })?;
        Ok(entries.map(|entry| entry.clone_ref(py)).collect())
    }
}

#[pymodule]
fn vllm_omni_control(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("CONTROL_API_VERSION", 5)?;
    module.add_function(wrap_pyfunction!(speech::audio_delta, module)?)?;
    module.add_function(wrap_pyfunction!(speech::audio_done, module)?)?;
    module.add_function(wrap_pyfunction!(speech::audio_error, module)?)?;
    module.add_class::<speech::AudioStream>()?;
    module.add_function(wrap_pyfunction!(speech::speech_session, module)?)?;
    module.add_function(wrap_pyfunction!(runtime::poll_outputs, module)?)?;
    module.add_function(wrap_pyfunction!(delivery::route_output, module)?)?;
    module.add_class::<delivery::RequestProgress>()?;
    module.add_class::<runtime::BatchScheduler>()?;
    module.add_function(wrap_pyfunction!(runtime::requests, module)?)?;
    module.add_class::<companions::CfgCompanionTracker>()?;
    module.add_class::<RouteTable>()?;
    module.add_class::<dispatch::StageDispatcher>()?;
    module.add_class::<serving::RobotSession>()?;
    module.add_function(wrap_pyfunction!(forwarding_plan, module)?)?;
    module.add_class::<CoordinatorClient>()?;
    module.add_class::<ReplayJournal>()?;
    module.add_class::<pipeline::Pipeline>()?;
    module.add_class::<rollout::RolloutService>()?;
    module.add_function(wrap_pyfunction!(serving::serve_local, module)?)?;
    module.add_function(wrap_pyfunction!(serving::management_reply, module)?)?;
    module.add_function(wrap_pyfunction!(stage_call::run_stage, module)?)?;
    Ok(())
}
