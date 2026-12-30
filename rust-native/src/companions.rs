// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use pyo3::prelude::*;
use pyo3::types::PyDict;
use vllm_omni::orchestration::Companions;

#[pyclass(module = "vllm_omni.vllm_omni_control")]
pub struct CfgCompanionTracker(Companions<Py<PyAny>>);

#[pymethods]
impl CfgCompanionTracker {
    #[new]
    fn new() -> Self {
        Self(Companions::new())
    }
    fn register_parent(&mut self, parent_id: &str) {
        self.0.register_parent(parent_id);
    }
    fn register_companion(&mut self, parent_id: &str, role: &str, companion_id: &str) {
        self.0.register_companion(parent_id, role, companion_id);
    }
    fn is_companion(&self, req_id: &str) -> bool {
        self.0.owner(req_id).is_some()
    }
    fn get_parent_id(&self, req_id: &str) -> Option<&str> {
        self.0.owner(req_id)
    }
    fn has_companions(&self, parent_id: &str) -> bool {
        self.0.has_parent(parent_id)
    }
    fn all_companions_done(&self, parent_id: &str) -> bool {
        self.0.all_done(parent_id)
    }
    fn get_companion_request_ids<'py>(
        &self,
        py: Python<'py>,
        parent_id: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let roles = PyDict::new(py);
        for (role, id) in self.0.roles(parent_id) {
            roles.set_item(role, id)?;
        }
        Ok(roles)
    }
    fn set_companion_output(&mut self, py: Python<'_>, companion_id: String, output: Py<PyAny>) {
        let output = (!output.is_none(py)).then_some(output);
        self.0.set_output(companion_id, output);
    }
    fn get_companion_outputs(&self, py: Python<'_>, parent_id: &str) -> Vec<Py<PyAny>> {
        self.0.outputs(parent_id).map(|v| v.clone_ref(py)).collect()
    }
    fn is_companion_done(&self, companion_id: &str) -> bool {
        self.0.is_done(companion_id)
    }
    fn on_companion_completed(&mut self, companion_id: &str) -> Option<String> {
        self.0.complete(companion_id)
    }
    fn defer_parent(&mut self, parent_id: String, engine_outputs: Py<PyAny>, stage_id: i64) {
        self.0.defer(parent_id, engine_outputs, stage_id);
    }
    fn defer_if_waiting(&mut self, parent_id: &str, output: Py<PyAny>, stage_id: i64) -> bool {
        self.0.defer_if_waiting(parent_id, output, stage_id)
    }
    fn pop_pending_parent<'py>(
        &mut self,
        py: Python<'py>,
        parent_id: &str,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some((output, stage)) = self.0.take_pending(parent_id) else {
            return Ok(None);
        };
        let data = PyDict::new(py);
        data.set_item("engine_outputs", output)?;
        data.set_item("stage_id", stage)?;
        Ok(Some(data))
    }
    fn cleanup_parent(&mut self, parent_id: &str) -> Vec<String> {
        self.0.cleanup(parent_id)
    }
    fn abort_parents(&mut self, request_ids: Vec<String>) -> Vec<String> {
        self.0.abort(request_ids)
    }
}
