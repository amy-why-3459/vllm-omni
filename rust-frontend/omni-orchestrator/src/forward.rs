// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The online engine's one-successor forwarding policy. An explicit consuming
//! stage wins over the next sequential data stage. Auxiliary stages receive
//! control messages separately.

/// Resolve all ordinary forward destinations in one pass over deployment
/// metadata. A destination equal to the number of stages means no successor.
/// Source IDs preceding the pipeline or naming later stages are ignored, as
/// in the serving engine's forward-only scan.
pub fn forwarding_plan(inputs: &[Vec<i64>], auxiliary: &[bool]) -> Vec<usize> {
    let count = auxiliary.len();
    let mut destinations = vec![count; count];
    let mut sequential = count;
    for stage in (0..count).rev() {
        if destinations[stage] == count {
            destinations[stage] = sequential;
        }
        if auxiliary[stage] {
            continue;
        }
        sequential = stage;
        if let Some(sources) = inputs.get(stage) {
            for &source in sources {
                if let Ok(source) = usize::try_from(source) {
                    if source < stage {
                        destinations[source] = stage;
                    }
                }
            }
        }
    }
    destinations
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_consumers_sidecars_and_sequential_fallback() {
        let inputs = [vec![], vec![0], vec![], vec![0], vec![0], vec![]];
        assert_eq!(
            forwarding_plan(&inputs, &[false, true, false, false, false, true]),
            [3, 2, 3, 4, 6, 6]
        );
        assert_eq!(forwarding_plan(&[], &[false, true, false]), [2, 2, 3]);
    }
}
