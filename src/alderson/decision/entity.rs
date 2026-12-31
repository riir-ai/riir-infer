// Ported from github.com/divergentlabsxyz/alderson at
// a50e14e5fd0a83da9aae372c83bf3b37ed9cc5ab, rust/aldersond/src/engine.rs.
// Licensed under the Apache License, Version 2.0; see licenses/alderson-APACHE-2.0.txt.
// Changed: single-threaded (`&mut self`, no mutex), the caps are a `Limits`
// value, and the feedback arithmetic of `record_feedback` lives on the tenant.

//! Per-tenant state: actors, targets, operation transitions, feedback.

use std::collections::{HashMap, HashSet, VecDeque};

use half::f16;

use super::EvidenceItem;

/// How much state is kept before the oldest is dropped.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub tenants: usize,
    /// Actors per tenant, least recently used out first.
    pub actors: usize,
    /// Targets per tenant, first seen out first.
    pub targets: usize,
    /// Operation pairs per tenant, first seen out first.
    pub transitions: usize,
}

impl Default for Limits {
    /// Upstream's constants.
    fn default() -> Self {
        Self {
            tenants: 1_024,
            actors: 100_000,
            targets: 50_000,
            transitions: 100_000,
        }
    }
}

pub(super) struct EntitySlot {
    state_fp16: Vec<f16>,
    pub(super) first_ts: f64,
    pub(super) last_ts: f64,
    last_access: u64,
    pub(super) last_was_err: bool,
    pub(super) last_op: String,
    pub(super) ewma_rate_1m: f32,
    pub(super) high_hits: u32,
    pub(super) last_ent_score: f32,
    /// `(ts, operation, target, denied, privileged)`
    pub(super) win_events: VecDeque<(f64, String, String, bool, bool)>,
    pub(super) evidence: Vec<EvidenceItem>,
}

impl EntitySlot {
    fn new(state_elems: usize, ts: f64, access_seq: u64) -> Self {
        Self {
            state_fp16: vec![f16::ZERO; state_elems],
            first_ts: ts,
            last_ts: ts,
            last_access: access_seq,
            last_was_err: false,
            last_op: String::new(),
            ewma_rate_1m: 0.0,
            high_hits: 0,
            last_ent_score: -3.0,
            win_events: VecDeque::with_capacity(64),
            evidence: Vec::with_capacity(5),
        }
    }

    pub(super) fn state_f32(&self) -> Vec<f32> {
        self.state_fp16.iter().map(|v| v.to_f32()).collect()
    }

    pub(super) fn set_state_f32(&mut self, data: &[f32]) {
        for (dst, &src) in self.state_fp16.iter_mut().zip(data.iter()) {
            *dst = f16::from_f32(src);
        }
    }
}

pub(super) struct TenantStore {
    limits: Limits,
    pub(super) actors: HashMap<String, EntitySlot>,
    actor_order: VecDeque<(String, u64)>,
    access_seq: u64,
    pub(super) targets: HashMap<String, Vec<f16>>,
    target_ts: HashMap<String, f64>,
    target_order: VecDeque<String>,
    op_transitions: HashMap<String, u32>,
    transition_order: VecDeque<String>,
    pub(super) threshold_offsets: HashMap<String, f32>,
    pub(super) allowlist_entities: HashSet<String>,
}

impl TenantStore {
    fn new(limits: Limits) -> Self {
        Self {
            limits,
            actors: HashMap::new(),
            actor_order: VecDeque::new(),
            access_seq: 0,
            targets: HashMap::new(),
            target_ts: HashMap::new(),
            target_order: VecDeque::new(),
            op_transitions: HashMap::new(),
            transition_order: VecDeque::new(),
            threshold_offsets: HashMap::new(),
            allowlist_entities: HashSet::new(),
        }
    }

    pub(super) fn touch_actor(
        &mut self,
        entity_id: &str,
        state_elems: usize,
        now_ts: f64,
    ) -> &mut EntitySlot {
        let max_entities = self.limits.actors;
        self.access_seq = self.access_seq.wrapping_add(1);
        let seq = self.access_seq;
        if let Some(slot) = self.actors.get_mut(entity_id) {
            slot.last_access = seq;
            self.actor_order.push_back((entity_id.to_string(), seq));
            if self.actor_order.len() > max_entities.saturating_mul(4).max(1024) {
                self.compact_actor_order();
            }
            return self.actors.get_mut(entity_id).expect("actor present");
        }
        while self.actors.len() >= max_entities {
            if let Some((old_k, old_seq)) = self.actor_order.pop_front() {
                let should_evict = self
                    .actors
                    .get(&old_k)
                    .map(|s| s.last_access == old_seq)
                    .unwrap_or(false);
                if should_evict {
                    self.actors.remove(&old_k);
                    break;
                }
            } else {
                if let Some(any_k) = self.actors.keys().next().cloned() {
                    self.actors.remove(&any_k);
                }
                break;
            }
        }
        self.actor_order.push_back((entity_id.to_string(), seq));
        self.actors.insert(
            entity_id.to_string(),
            EntitySlot::new(state_elems, now_ts, seq),
        );
        self.actors.get_mut(entity_id).expect("actor just inserted")
    }

    fn compact_actor_order(&mut self) {
        let mut live: Vec<(String, u64)> = self
            .actors
            .iter()
            .map(|(k, s)| (k.clone(), s.last_access))
            .collect();
        live.sort_by_key(|(_, seq)| *seq);
        self.actor_order = live.into_iter().collect();
    }

    pub(super) fn record_target_ts(&mut self, target_id: &str, now_ts: f64) -> f32 {
        let t_dt = match self.target_ts.get(target_id) {
            Some(&prev_t) => (now_ts - prev_t).max(0.0) as f32,
            None => 0.0,
        };
        if !self.target_ts.contains_key(target_id) {
            while self.target_ts.len() >= self.limits.targets {
                if let Some(old_t) = self.target_order.pop_front() {
                    self.target_ts.remove(&old_t);
                    self.targets.remove(&old_t);
                } else {
                    break;
                }
            }
            self.target_order.push_back(target_id.to_string());
        }
        self.target_ts.insert(target_id.to_string(), now_ts);
        t_dt
    }

    pub(super) fn set_target_state(&mut self, target_id: &str, state_fp16: Vec<f16>) {
        if !self.targets.contains_key(target_id) && !self.target_ts.contains_key(target_id) {
            while self.targets.len() >= self.limits.targets {
                if let Some(old_t) = self.target_order.pop_front() {
                    self.target_ts.remove(&old_t);
                    self.targets.remove(&old_t);
                } else {
                    break;
                }
            }
            self.target_order.push_back(target_id.to_string());
        }
        self.targets.insert(target_id.to_string(), state_fp16);
    }

    /// One verdict from an operator. A false positive raises the surface's
    /// threshold and allowlists the entity; a confirmed hit lowers it again,
    /// never below the shipped value. Returns the new offset.
    pub(super) fn record_feedback(
        &mut self,
        surface: &str,
        is_false_positive: bool,
        entity_id: Option<&str>,
    ) -> f32 {
        let cur = self
            .threshold_offsets
            .entry(surface.to_string())
            .or_insert(0.0);
        if is_false_positive {
            *cur = (*cur + 0.15).min(0.75);
            if let Some(eid) = entity_id {
                self.allowlist_entities.insert(eid.to_string());
            }
        } else {
            *cur = (*cur - 0.05).max(0.0);
        }
        *cur
    }

    pub(super) fn record_transition(&mut self, bg: String) -> f32 {
        let cnt = *self.op_transitions.get(&bg).unwrap_or(&0);
        let rarity = 1.0 / (1.0 + cnt as f32).sqrt();
        if cnt == 0 {
            while self.op_transitions.len() >= self.limits.transitions {
                if let Some(old_bg) = self.transition_order.pop_front() {
                    self.op_transitions.remove(&old_bg);
                } else {
                    break;
                }
            }
            self.transition_order.push_back(bg.clone());
        }
        self.op_transitions.insert(bg, cnt.saturating_add(1));
        rarity
    }
}

pub(super) struct TenantRegistry {
    limits: Limits,
    map: HashMap<String, TenantStore>,
    order: VecDeque<String>,
}

impl TenantRegistry {
    pub(super) fn new(limits: Limits) -> Self {
        let mut map = HashMap::new();
        map.insert("default".to_string(), TenantStore::new(limits));
        Self {
            limits,
            map,
            order: VecDeque::new(),
        }
    }

    pub(super) fn get_or_create(&mut self, tenant_id: &str) -> &mut TenantStore {
        if !self.map.contains_key(tenant_id) {
            while self.map.len() >= self.limits.tenants {
                if let Some(old_t) = self.order.pop_front() {
                    if old_t != "default" {
                        self.map.remove(&old_t);
                        break;
                    }
                } else {
                    break;
                }
            }
            if tenant_id != "default" {
                self.order.push_back(tenant_id.to_string());
            }
            self.map
                .insert(tenant_id.to_string(), TenantStore::new(self.limits));
        }
        self.map.get_mut(tenant_id).expect("tenant exists")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: Limits = Limits {
        tenants: 3,
        actors: 2,
        targets: 2,
        transitions: 2,
    };

    #[test]
    fn actor_cap_evicts_the_least_recently_used() {
        let mut t = TenantStore::new(SMALL);
        for (id, ts) in [("a", 1.0), ("b", 2.0), ("a", 3.0), ("c", 4.0)] {
            t.touch_actor(id, 4, ts);
        }
        assert!(t.actors.contains_key("a") && t.actors.contains_key("c"));
        assert!(!t.actors.contains_key("b"), "b was the stalest");
        // the survivor kept its slot, a returning one starts over
        assert_eq!(t.touch_actor("a", 4, 5.0).first_ts, 1.0);
        assert_eq!(t.touch_actor("b", 4, 6.0).first_ts, 6.0);
        assert_eq!(t.actors.len(), 2);
    }

    #[test]
    fn repeated_touches_compact_the_order_queue() {
        let mut t = TenantStore::new(SMALL);
        for i in 0..5_000 {
            t.touch_actor(if i % 2 == 0 { "a" } else { "b" }, 4, f64::from(i));
        }
        assert!(t.actor_order.len() <= 1_025, "{}", t.actor_order.len());
        t.touch_actor("c", 4, 9_999.0);
        assert!(!t.actors.contains_key("a") && t.actors.contains_key("b"));
    }

    #[test]
    fn target_cap_drops_clock_and_state_together() {
        let mut t = TenantStore::new(SMALL);
        for (id, ts) in [("x", 1.0), ("y", 2.0)] {
            assert_eq!(t.record_target_ts(id, ts), 0.0);
            t.set_target_state(id, vec![f16::ONE]);
        }
        assert_eq!(t.record_target_ts("x", 5.5), 4.5);
        assert_eq!(t.record_target_ts("z", 6.0), 0.0);
        assert!(!t.targets.contains_key("x"), "first seen goes first");
        assert_eq!(t.record_target_ts("x", 7.0), 0.0, "x starts over");
        assert_eq!(t.target_ts.len(), 2);
    }

    #[test]
    fn transition_rarity_falls_with_repeats_and_the_cap_forgets() {
        let mut t = TenantStore::new(SMALL);
        assert_eq!(t.record_transition("a->b".into()), 1.0);
        assert_eq!(t.record_transition("a->b".into()), 1.0 / 2.0f32.sqrt());
        t.record_transition("b->c".into());
        t.record_transition("c->d".into());
        assert_eq!(t.op_transitions.len(), 2);
        assert_eq!(t.record_transition("a->b".into()), 1.0);
    }

    #[test]
    fn tenant_cap_never_drops_default() {
        let mut r = TenantRegistry::new(SMALL);
        for id in ["t1", "t2", "t3"] {
            r.get_or_create(id);
        }
        assert!(r.map.contains_key("default") && r.map.contains_key("t3"));
        assert!(!r.map.contains_key("t1"));
        assert_eq!(r.map.len(), 3);
    }

    #[test]
    fn state_survives_as_f16() {
        let mut t = TenantStore::new(SMALL);
        let slot = t.touch_actor("a", 2, 0.0);
        slot.set_state_f32(&[0.1, 1.0e-9]);
        assert_eq!(slot.state_f32(), [f16::from_f32(0.1).to_f32(), 0.0]);
    }
}
