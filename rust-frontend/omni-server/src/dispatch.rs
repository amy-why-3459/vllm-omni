// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Ordered dispatch for a deployment's HTTP and WebSocket routes. Custom
//! ASGI mounts may implement host matching or arbitrary converter semantics.
use regex::{Regex, RegexSet};

pub struct RoutePattern {
    /// Anchored path expression. None delegates this route to its adapter.
    pub pattern: Option<String>,
    /// None for a custom mount that may handle either protocol.
    pub websocket: Option<bool>,
    /// Empty means all HTTP methods.
    pub methods: Vec<String>,
}

pub struct RouteMatch<'a> {
    pub index: usize,
    /// None means the custom route still needs to determine its match.
    pub full: Option<bool>,
    pub params: Vec<(&'a str, &'a str)>,
}

pub struct RouteTable {
    http: RegexSet,
    websocket: RegexSet,
    routes: Vec<(Option<Regex>, Vec<String>)>,
}

impl RouteTable {
    pub fn new(routes: Vec<RoutePattern>) -> Result<Self, regex::Error> {
        // Compile unsupported plugin regular expressions as custom routes.
        let compiled: Vec<_> = routes
            .iter()
            .map(|r| r.pattern.as_ref().and_then(|s| Regex::new(s).ok()))
            .collect();
        let build = |ws| {
            RegexSet::new(routes.iter().zip(&compiled).map(|(route, regex)| {
                if route.websocket.is_some_and(|v| v != ws) {
                    r"[^\s\S]"
                } else {
                    regex.as_ref().map_or("(?s:.*)", Regex::as_str)
                }
            }))
        };
        Ok(Self {
            http: build(false)?,
            websocket: build(true)?,
            routes: compiled
                .into_iter()
                .zip(routes.into_iter().map(|r| r.methods))
                .collect(),
        })
    }

    /// Return possible custom routes, the first method mismatch, and the
    /// first full match, in registration order. Later routes cannot win.
    pub fn resolve<'a>(
        &'a self,
        websocket: bool,
        method: &str,
        path: &'a str,
    ) -> Vec<RouteMatch<'a>> {
        let set = if websocket {
            &self.websocket
        } else {
            &self.http
        };
        let mut result = Vec::new();
        let mut partial = false;
        for index in set.matches(path).iter() {
            let (pattern, methods) = &self.routes[index];
            let Some(regex) = pattern else {
                result.push(RouteMatch {
                    index,
                    full: None,
                    params: Vec::new(),
                });
                continue;
            };
            let full = websocket || methods.is_empty() || methods.iter().any(|m| m == method);
            if !full && partial {
                continue;
            }
            let mut params = Vec::new();
            if regex.captures_len() > 1 {
                let captures = regex
                    .captures(path)
                    .expect("same regex matched the dispatch set");
                for name in regex.capture_names().flatten() {
                    if let Some(value) = captures.name(name) {
                        params.push((name, value.as_str()));
                    }
                }
            }
            result.push(RouteMatch {
                index,
                full: Some(full),
                params,
            });
            if full {
                break;
            }
            partial = true;
        }
        result
    }
}
