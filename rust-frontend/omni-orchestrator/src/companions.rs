// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::collections::{HashMap, HashSet};

struct Parent {
    roles: Vec<(String, String)>,
    done: HashSet<String>,
}

pub struct Companions<T> {
    parents: HashMap<String, Parent>,
    owners: HashMap<String, String>,
    pending: HashMap<String, (T, i64)>,
    outputs: HashMap<String, T>,
}

impl<T> Default for Companions<T> {
    fn default() -> Self {
        Self {
            parents: HashMap::new(),
            owners: HashMap::new(),
            pending: HashMap::new(),
            outputs: HashMap::new(),
        }
    }
}

impl<T> Companions<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_parent(&mut self, parent: &str) {
        self.parents
            .entry(parent.to_owned())
            .or_insert_with(|| Parent {
                roles: Vec::new(),
                done: HashSet::new(),
            });
    }

    pub fn register_companion(&mut self, parent: &str, role: &str, id: &str) {
        self.register_parent(parent);
        let roles = &mut self
            .parents
            .get_mut(parent)
            .expect("registered parent")
            .roles;
        if let Some((_, previous)) = roles.iter_mut().find(|(name, _)| name == role) {
            id.clone_into(previous);
        } else {
            roles.push((role.to_owned(), id.to_owned()));
        }
        self.owners.insert(id.to_owned(), parent.to_owned());
    }

    pub fn owner(&self, id: &str) -> Option<&str> {
        self.owners.get(id).map(String::as_str)
    }
    pub fn has_parent(&self, id: &str) -> bool {
        self.parents.contains_key(id)
    }
    pub fn roles(&self, parent: &str) -> &[(String, String)] {
        self.parents.get(parent).map_or(&[], |p| p.roles.as_slice())
    }
    pub fn all_done(&self, parent: &str) -> bool {
        self.parents
            .get(parent)
            .is_none_or(|p| p.roles.iter().all(|(_, id)| p.done.contains(id)))
    }
    pub fn is_done(&self, id: &str) -> bool {
        self.owner(id)
            .and_then(|p| self.parents.get(p))
            .is_some_and(|p| p.done.contains(id))
    }

    pub fn set_output(&mut self, id: String, output: Option<T>) {
        if let Some(output) = output {
            self.outputs.insert(id, output);
        } else {
            self.outputs.remove(&id);
        }
    }
    pub fn outputs<'a>(&'a self, parent: &str) -> impl Iterator<Item = &'a T> {
        self.roles(parent)
            .iter()
            .filter_map(|(_, id)| self.outputs.get(id))
    }
    pub fn complete(&mut self, id: &str) -> Option<String> {
        let parent = self.owners.get(id)?;
        let state = self.parents.get_mut(parent)?;
        if state.done.insert(id.to_owned())
            && self.pending.contains_key(parent)
            && self.all_done(parent)
        {
            Some(parent.clone())
        } else {
            None
        }
    }
    pub fn defer(&mut self, parent: String, output: T, stage: i64) {
        self.pending.insert(parent, (output, stage));
    }
    /// Hold a stage output only while a registered companion is outstanding.
    pub fn defer_if_waiting(&mut self, parent: &str, output: T, stage: i64) -> bool {
        if self.all_done(parent) {
            return false;
        }
        self.defer(parent.to_owned(), output, stage);
        true
    }
    pub fn take_pending(&mut self, parent: &str) -> Option<(T, i64)> {
        self.pending.remove(parent)
    }
    pub fn cleanup(&mut self, parent: &str) -> Vec<String> {
        self.pending.remove(parent);
        let Some(state) = self.parents.remove(parent) else {
            return Vec::new();
        };
        state
            .roles
            .into_iter()
            .map(|(_, id)| {
                self.owners.remove(&id);
                self.outputs.remove(&id);
                id
            })
            .collect()
    }
    pub fn abort(&mut self, mut ids: Vec<String>) -> Vec<String> {
        let mut seen: HashSet<_> = ids.iter().cloned().collect();
        let parents: Vec<_> = ids
            .iter()
            .filter(|id| self.owner(id).is_none())
            .cloned()
            .collect();
        for parent in parents {
            ids.extend(
                self.cleanup(&parent)
                    .into_iter()
                    .filter(|id| seen.insert(id.clone())),
            );
        }
        ids
    }
}
