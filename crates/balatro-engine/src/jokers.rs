//! Complete 150/150 vanilla Balatro 1.0.1o Joker lifecycle and scoring hooks
//! (`vendor/balatro/steam-local/extracted/card.lua:calculate_joker`, `add_to_deck`,
//! `remove_from_deck`, `calculate_dollar_bonus`).
//!
//! Includes cycle-safe `Blueprint` / `Brainstorm` resolution respecting `blueprint_compat`.

use crate::hand_eval::evaluate_hand;
use crate::pools::{
    make_consumable_instance, poll_consumable_key, poll_joker_key, random_playing_card_front,
};
use crate::types::{
    hand_key_to_idx, hand_type_to_key, make_event, CardInstance, Event, EventStage, JokerInstance,
    Phase, Rank, Suit, TransitionTrace, HAND_KEYS, HAND_NAMES,
};
use crate::Engine;

/// Resolve what Joker slot index `slot` effectively executes when copying via
/// `Blueprint` (right neighbor) or `Brainstorm` (leftmost slot 0).
/// Returns `Some((target_slot, is_blueprint_copy))` or `None` if self-debuffed,
/// pointing off the end, cyclic, or pointing at a non-`blueprint_compat` Joker.
pub fn resolve_copy_target(
    jokers: &[JokerInstance],
    slot: usize,
    require_compat: impl Fn(&str) -> bool,
) -> Option<(usize, bool)> {
    let cur_j = jokers.get(slot)?;
    if cur_j.debuffed {
        return None;
    }
    let mut cur = slot;
    let mut is_copy = false;
    let max_hops = jokers.len() + 1;
    for _ in 0..max_hops {
        let j = jokers.get(cur)?;
        if j.debuffed {
            return None;
        }
        match j.joker_id.as_str() {
            "j_blueprint" => {
                let next = cur + 1;
                if next >= jokers.len() || next == cur {
                    return None;
                }
                cur = next;
                is_copy = true;
            }
            "j_brainstorm" => {
                if cur == 0 || jokers.is_empty() {
                    return None;
                }
                cur = 0;
                is_copy = true;
            }
            other => {
                if is_copy && !require_compat(other) {
                    return None;
                }
                return Some((cur, is_copy));
            }
        }
    }
    None
}

impl Engine {
    #[inline]
    pub(crate) fn has_active_joker(&self, joker_id: &str) -> bool {
        self.state
            .jokers
            .iter()
            .any(|j| !j.debuffed && j.joker_id == joker_id)
    }

    #[inline]
    pub(crate) fn count_active_joker(&self, joker_id: &str) -> usize {
        self.state
            .jokers
            .iter()
            .filter(|j| !j.debuffed && j.joker_id == joker_id)
            .count()
    }

    #[inline]
    pub(crate) fn is_joker_blueprint_compat(&self, joker_id: &str) -> bool {
        self.pools
            .joker_by_id
            .get(joker_id)
            .map(|s| s.blueprint_compat)
            .unwrap_or(false)
    }

    /// Exact `G.GAME.probabilities.normal` (1.0 doubled per active `Oops! All 6s`).
    #[inline]
    pub(crate) fn probabilities_normal(&self) -> f64 {
        let oops = self.count_active_joker("j_oops");
        (1_u64 << oops.min(20)) as f64
    }

    /// Effective debt floor (`-$20` per `Credit Card`, `0` otherwise).
    #[inline]
    pub(crate) fn bankrupt_at(&self) -> i32 {
        -(self.count_active_joker("j_credit_card") as i32) * 20
    }

    /// Toggle a Joker's `debuffed` flag while keeping passive `add_to_deck`/`remove_from_deck` balanced.
    pub(crate) fn set_joker_debuffed(&mut self, idx: usize, debuffed: bool) {
        let Some(cur) = self.state.jokers.get(idx).map(|j| j.debuffed) else {
            return;
        };
        if cur == debuffed {
            return;
        }
        self.state.jokers[idx].debuffed = debuffed;
        let snap = self.state.jokers[idx].clone();
        if debuffed {
            self.apply_joker_remove_from_deck(&snap);
        } else {
            self.apply_joker_add_to_deck(&snap);
        }
    }

    /// Roll a visible poker hand index for `To Do List` (`card.lua:311-323`).
    pub(crate) fn roll_todo_hand_idx(&mut self, exclude_idx: Option<usize>) -> usize {
        let mut cands: Vec<String> = self
            .state
            .hand_stats
            .iter()
            .filter(|(_, st)| st.visible)
            .map(|(nm, _)| nm.clone())
            .collect();
        cands.sort_unstable();
        if let Some(ex) = exclude_idx {
            let ex_key = HAND_KEYS[ex.min(HAND_KEYS.len() - 1)];
            let filtered: Vec<&str> = cands
                .iter()
                .map(|s| s.as_str())
                .filter(|&nm| hand_type_to_key(nm) != ex_key)
                .collect();
            if !filtered.is_empty() {
                let pick = self.lua_rng.pick_sorted_key(&filtered, "to_do");
                return hand_key_to_idx(hand_type_to_key(pick));
            }
        }
        let refs: Vec<&str> = cands.iter().map(|s| s.as_str()).collect();
        if refs.is_empty() {
            return 0;
        }
        let pick = self.lua_rng.pick_sorted_key(&refs, "to_do");
        hand_key_to_idx(hand_type_to_key(pick))
    }

    /// Mirror the first owned `To Do List`'s target hand into `state.todo_list_target`.
    pub(crate) fn sync_todo_list_target(&mut self) {
        if let Some(j) = self
            .state
            .jokers
            .iter()
            .find(|j| j.joker_id == "j_todo_list")
        {
            if let Some(&idx) = j.runtime_state.get("todo_hand_idx") {
                let i = (idx as usize).min(HAND_KEYS.len() - 1);
                self.state.todo_list_target = Some(HAND_KEYS[i].to_string());
            }
        }
    }

    /// Resolve a specific `To Do List` joker instance's target hand key.
    #[inline]
    pub(crate) fn todo_target_for_joker<'a>(&'a self, j: &JokerInstance) -> Option<&'a str> {
        if let Some(&idx) = j.runtime_state.get("todo_hand_idx") {
            HAND_KEYS.get(idx as usize).copied()
        } else {
            self.state.todo_list_target.as_deref()
        }
    }

    /// Apply passive `Card:add_to_deck` effects when a Joker enters `state.jokers`.
    pub(crate) fn apply_joker_add_to_deck(&mut self, j: &JokerInstance) {
        match j.joker_id.as_str() {
            "j_juggler" => self.state.hand_size = self.state.hand_size.saturating_add(1),
            "j_drunkard" => {
                self.state.base_discards += 1;
                self.state.discards += 1;
            }
            "j_merry_andy" => {
                self.state.base_discards += 3;
                self.state.discards += 3;
                self.state.hand_size = self.state.hand_size.saturating_sub(1).max(1);
            }
            "j_troubadour" => {
                self.state.hand_size = self.state.hand_size.saturating_add(2);
                self.state.base_plays = (self.state.base_plays - 1).max(1);
            }
            "j_stuntman" => {
                self.state.hand_size = self.state.hand_size.saturating_sub(2).max(1);
            }
            "j_turtle_bean" => {
                let hs = j.runtime_state.get("h_size").copied().unwrap_or(5.0) as usize;
                self.state.hand_size = self.state.hand_size.saturating_add(hs);
            }
            "j_chaos" => {
                self.state.free_rerolls += 1;
                self.recalculate_reroll_cost();
            }
            "j_astronomer" => self.refresh_all_shop_costs(),
            "j_chicot" => {
                if self.state.phase == Phase::Blind
                    && self.state.active_boss_effect.is_some()
                    && !self.state.boss_blind_disabled
                {
                    let mut ev = Vec::new();
                    self.disable_active_boss(&mut ev);
                }
            }
            _ => {}
        }
    }

    /// Apply passive `Card:remove_from_deck` effects when a Joker leaves `state.jokers`.
    pub(crate) fn apply_joker_remove_from_deck(&mut self, j: &JokerInstance) {
        match j.joker_id.as_str() {
            "j_juggler" => self.state.hand_size = self.state.hand_size.saturating_sub(1).max(1),
            "j_drunkard" => {
                self.state.base_discards = (self.state.base_discards - 1).max(0);
                self.state.discards = (self.state.discards - 1).max(0);
            }
            "j_merry_andy" => {
                self.state.base_discards = (self.state.base_discards - 3).max(0);
                self.state.discards = (self.state.discards - 3).max(0);
                self.state.hand_size = self.state.hand_size.saturating_add(1);
            }
            "j_troubadour" => {
                self.state.hand_size = self.state.hand_size.saturating_sub(2).max(1);
                self.state.base_plays += 1;
            }
            "j_stuntman" => {
                self.state.hand_size = self.state.hand_size.saturating_add(2);
            }
            "j_turtle_bean" => {
                let hs = j.runtime_state.get("h_size").copied().unwrap_or(5.0) as usize;
                self.state.hand_size = self.state.hand_size.saturating_sub(hs).max(1);
            }
            "j_chaos" => {
                self.state.free_rerolls = (self.state.free_rerolls - 1).max(0);
                self.recalculate_reroll_cost();
            }
            "j_astronomer" => self.refresh_all_shop_costs(),
            _ => {}
        }
    }

    /// `context.setting_blind` (Chicot, Madness, Burglar, Riff-raff, Cartomancer, Ceremonial Dagger, Marble Joker).
    pub(crate) fn trigger_jokers_setting_blind(
        &mut self,
        is_boss: bool,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) {
        let snapshot_ids: Vec<u32> = self.state.jokers.iter().map(|j| j.sort_id).collect();
        for sid in snapshot_ids {
            let Some(slot) = self.state.jokers.iter().position(|j| j.sort_id == sid) else {
                continue;
            };
            let Some((target, is_bp)) =
                resolve_copy_target(&self.state.jokers, slot, |id| self.is_joker_blueprint_compat(id))
            else {
                continue;
            };
            let jid = self.state.jokers[target].joker_id.clone();
            match jid.as_str() {
                "j_chicot" if !is_bp && is_boss => {
                    self.disable_active_boss(events);
                }
                "j_madness" if !is_bp && !is_boss => {
                    let xm = self.state.jokers[target]
                        .runtime_state
                        .entry("x_mult".into())
                        .or_insert(1.0);
                    *xm += 0.5;
                    let new_xm = *xm;
                    let mut destructible: Vec<usize> = (0..self.state.jokers.len())
                        .filter(|&i| i != target && !self.state.jokers[i].eternal)
                        .collect();
                    destructible.sort_by_key(|&i| self.state.jokers[i].sort_id);
                    if !destructible.is_empty() {
                        let pick = self.lua_rng.pick_array_index(destructible.len(), "madness");
                        let rem = self.remove_owned_joker(destructible[pick]);
                        events.push(make_event(
                            EventStage::BlindPrePlay,
                            "joker_destroyed",
                            format!("Madness (X{new_xm:.1}) destroyed {}", rem.name),
                        ));
                    }
                }
                "j_burglar" => {
                    self.state.discards = 0;
                    self.state.plays += 3;
                    events.push(make_event(
                        EventStage::BlindPrePlay,
                        "joker_blind_select",
                        "Burglar: +3 hands, 0 discards",
                    ));
                }
                "j_riff_raff" => {
                    let room = self
                        .effective_joker_slot_limit()
                        .saturating_sub(self.state.jokers.len())
                        .min(2);
                    for _ in 0..room {
                        let q = self.pool_query();
                        let new_id = poll_joker_key(
                            &self.pools,
                            &mut self.lua_rng,
                            &q,
                            Some(0.0),
                            false,
                            "rif",
                            trace,
                        );
                        if let Some(j) = self.instantiate_joker(&new_id, "edirif", false, false, trace)
                        {
                            let nm = j.name.clone();
                            self.push_owned_joker(j);
                            events.push(make_event(
                                EventStage::BlindPrePlay,
                                "joker_blind_select",
                                format!("Riff-raff spawned {nm}"),
                            ));
                        }
                    }
                }
                "j_cartomancer" => {
                    if self.state.consumables.len() < self.effective_consumable_slot_limit() {
                        let q = self.pool_query();
                        let cid = poll_consumable_key(
                            &self.pools,
                            &mut self.lua_rng,
                            &q,
                            "Tarot",
                            "car",
                            false,
                            trace,
                        );
                        if let Some(spec) = self.pools.consumable_by_id.get(&cid).cloned() {
                            let csid = self.alloc_sort_id();
                            let inst = make_consumable_instance(
                                &spec,
                                csid,
                                self.state.discount_percent,
                                self.state.inflation,
                                self.has_active_joker("j_astronomer"),
                                None,
                            );
                            let nm = inst.name.clone();
                            self.push_owned_consumable(inst);
                            events.push(make_event(
                                EventStage::BlindPrePlay,
                                "joker_blind_select",
                                format!("Cartomancer created {nm}"),
                            ));
                        }
                    }
                }
                "j_ceremonial" if !is_bp => {
                    if target + 1 < self.state.jokers.len() && !self.state.jokers[target + 1].eternal
                    {
                        let sliced = self.remove_owned_joker(target + 1);
                        let add = (sliced.sell_value * 2) as f64;
                        let m = self.state.jokers[target]
                            .runtime_state
                            .entry("mult".into())
                            .or_insert(0.0);
                        *m += add;
                        events.push(make_event(
                            EventStage::BlindPrePlay,
                            "joker_destroyed",
                            format!(
                                "Ceremonial Dagger sliced {} (+{} mult)",
                                sliced.name, add as i32
                            ),
                        ));
                    }
                }
                "j_marble" => {
                    let (suit, rank) = random_playing_card_front(&mut self.lua_rng, "marb_fr");
                    let cid = self.alloc_card_id();
                    let mut card = CardInstance::new(cid, rank, suit);
                    card.enhancement = Some("m_stone".to_string());
                    self.add_playing_cards_to_deck(vec![card], false);
                    events.push(make_event(
                        EventStage::BlindPrePlay,
                        "joker_blind_select",
                        "Marble Joker added a Stone Card to deck",
                    ));
                }
                _ => {}
            }
        }
    }

    /// `context.first_hand_drawn` (`Certificate`).
    pub(crate) fn trigger_jokers_first_hand_drawn(&mut self, events: &mut Vec<Event>) {
        let n = self.state.jokers.len();
        for slot in 0..n {
            let Some((target, _)) =
                resolve_copy_target(&self.state.jokers, slot, |id| self.is_joker_blueprint_compat(id))
            else {
                continue;
            };
            if self.state.jokers[target].joker_id == "j_certificate" {
                let (suit, rank) = random_playing_card_front(&mut self.lua_rng, "cert_fr");
                let sp = self.lua_rng.pseudorandom("certsl");
                let seal = if sp > 0.75 {
                    "Red"
                } else if sp > 0.5 {
                    "Blue"
                } else if sp > 0.25 {
                    "Gold"
                } else {
                    "Purple"
                };
                let cid = self.alloc_card_id();
                let mut card = CardInstance::new(cid, rank, suit);
                card.seal = Some(seal.to_string());
                self.add_playing_cards_to_deck(vec![card], true);
                events.push(make_event(
                    EventStage::BlindPrePlay,
                    "joker_first_hand",
                    format!("Certificate added {seal} Seal card to hand"),
                ));
            }
        }
    }

    /// `context.open_booster` (`Hallucination`).
    pub(crate) fn trigger_jokers_open_booster(
        &mut self,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) {
        let n = self.state.jokers.len();
        for slot in 0..n {
            let Some((target, _)) =
                resolve_copy_target(&self.state.jokers, slot, |id| self.is_joker_blueprint_compat(id))
            else {
                continue;
            };
            if self.state.jokers[target].joker_id == "j_hallucination"
                && self.state.consumables.len() < self.effective_consumable_slot_limit()
            {
                let key = format!("halu{}", self.state.ante);
                if self.lua_rng.pseudorandom(&key) < self.probabilities_normal() / 2.0 {
                    let q = self.pool_query();
                    let cid = poll_consumable_key(
                        &self.pools,
                        &mut self.lua_rng,
                        &q,
                        "Tarot",
                        "hal",
                        false,
                        trace,
                    );
                    if let Some(spec) = self.pools.consumable_by_id.get(&cid).cloned() {
                        let sid = self.alloc_sort_id();
                        let inst = make_consumable_instance(
                            &spec,
                            sid,
                            self.state.discount_percent,
                            self.state.inflation,
                            self.has_active_joker("j_astronomer"),
                            None,
                        );
                        self.push_owned_consumable(inst);
                        events.push(make_event(
                            EventStage::Shop,
                            "joker_open_booster",
                            "Hallucination created a Tarot card",
                        ));
                    }
                }
            }
        }
    }

    /// `context.skipping_booster` (`Red Card` +3 mult).
    pub(crate) fn trigger_jokers_skip_booster(&mut self, events: &mut Vec<Event>) {
        for j in self.state.jokers.iter_mut() {
            if !j.debuffed && j.joker_id == "j_red_card" {
                let m = j.runtime_state.entry("mult".into()).or_insert(0.0);
                *m += 3.0;
                events.push(make_event(
                    EventStage::Shop,
                    "joker_scaled",
                    format!("Red Card scaled to +{} mult", *m as i32),
                ));
            }
        }
    }

    /// `context.reroll_shop` (`Flash Card` +2 mult).
    pub(crate) fn trigger_jokers_reroll_shop(&mut self) {
        for j in self.state.jokers.iter_mut() {
            if !j.debuffed && j.joker_id == "j_flash" {
                let m = j.runtime_state.entry("mult".into()).or_insert(0.0);
                *m += 2.0;
            }
        }
    }

    /// `context.selling_card` (`Campfire` +X0.25 mult).
    pub(crate) fn trigger_jokers_selling_card(&mut self) {
        for j in self.state.jokers.iter_mut() {
            if !j.debuffed && j.joker_id == "j_campfire" {
                let xm = j.runtime_state.entry("x_mult".into()).or_insert(1.0);
                *xm += 0.25;
            }
        }
    }

    /// `context.selling_self` (`Luchador`, `Diet Cola`, `Invisible Joker`,
    /// plus `Blueprint`/`Brainstorm` copying `Luchador` or `Diet Cola`).
    pub(crate) fn trigger_joker_selling_self(
        &mut self,
        sold: &JokerInstance,
        copied_target_id: Option<&str>,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) {
        if sold.debuffed {
            return;
        }
        let eff_id = copied_target_id.unwrap_or(sold.joker_id.as_str());
        let is_bp_copy = copied_target_id.is_some();
        match eff_id {
            "j_luchador" => {
                if self.state.active_boss_effect.is_some() && !self.state.boss_blind_disabled {
                    self.disable_active_boss(events);
                }
            }
            "j_diet_cola" => {
                self.add_tag("tag_double", None, events, trace);
            }
            "j_invisible" if !is_bp_copy => {
                let rounds = sold
                    .runtime_state
                    .get("invis_rounds")
                    .copied()
                    .unwrap_or(0.0) as i32;
                let was_negative = sold.edition.as_deref() == Some("e_negative");
                let has_room = if was_negative {
                    self.state.jokers.len() <= self.effective_joker_slot_limit()
                } else {
                    self.state.jokers.len() < self.effective_joker_slot_limit()
                };
                if rounds >= 2 && !self.state.jokers.is_empty() && has_room {
                    let mut idxs: Vec<usize> = (0..self.state.jokers.len()).collect();
                    idxs.sort_by_key(|&i| self.state.jokers[i].sort_id);
                    let pick = idxs[self.lua_rng.pick_array_index(idxs.len(), "invisible")];
                    let mut copy = self.state.jokers[pick].clone();
                    let stripped_neg = copy.edition.as_deref() == Some("e_negative");
                    if stripped_neg {
                        copy.edition = None;
                    }
                    if copy.joker_id == "j_invisible" {
                        copy.runtime_state.insert("invis_rounds".into(), 0.0);
                    }
                    copy.sort_id = self.alloc_sort_id();
                    let nm = copy.name.clone();
                    self.push_owned_joker(copy);
                    if stripped_neg {
                        let last = self.state.jokers.len() - 1;
                        self.refresh_joker_cost(last);
                    }
                    events.push(make_event(
                        EventStage::Shop,
                        "joker_duplicated",
                        format!("Invisible Joker duplicated {nm}"),
                    ));
                }
            }
            _ => {}
        }
    }

    /// `context.ending_shop` (`Perkeo`).
    pub(crate) fn trigger_jokers_ending_shop(&mut self, events: &mut Vec<Event>) {
        if self.state.consumables.is_empty() {
            return;
        }
        let n = self.state.jokers.len();
        for slot in 0..n {
            let Some((target, _)) =
                resolve_copy_target(&self.state.jokers, slot, |id| self.is_joker_blueprint_compat(id))
            else {
                continue;
            };
            if self.state.jokers[target].joker_id == "j_perkeo" && !self.state.consumables.is_empty()
            {
                let mut idxs: Vec<usize> = (0..self.state.consumables.len()).collect();
                idxs.sort_by_key(|&i| self.state.consumables[i].sort_id);
                let pick = idxs[self.lua_rng.pick_array_index(idxs.len(), "perkeo")];
                let mut copy = self.state.consumables[pick].clone();
                copy.edition = Some("e_negative".to_string());
                copy.sort_id = self.alloc_sort_id();
                let nm = copy.name.clone();
                self.push_owned_consumable(copy);
                let last = self.state.consumables.len() - 1;
                self.refresh_consumable_cost(last);
                events.push(make_event(
                    EventStage::Shop,
                    "joker_ending_shop",
                    format!("Perkeo created Negative copy of {nm}"),
                ));
            }
        }
    }

    /// `context.pre_discard` + `context.discard` + `Purple Seal`.
    /// Returns card_ids permanently removed (e.g. by `Trading Card`).
    pub(crate) fn trigger_jokers_on_discard(
        &mut self,
        discarded: &[CardInstance],
        from_hook: bool,
        events: &mut Vec<Event>,
    ) -> Vec<u32> {
        let mut permanently_removed: Vec<u32> = Vec::new();
        if discarded.is_empty() {
            return permanently_removed;
        }
        let mut trace = TransitionTrace::default();

        // 1. Purple Seal on discarded cards -> create random Tarot
        for c in discarded {
            if !c.debuffed
                && c.seal.as_deref() == Some("Purple")
                && self.state.consumables.len() < self.effective_consumable_slot_limit()
            {
                let q = self.pool_query();
                let cid = poll_consumable_key(
                    &self.pools,
                    &mut self.lua_rng,
                    &q,
                    "Tarot",
                    "8ba",
                    false,
                    &mut trace,
                );
                if let Some(spec) = self.pools.consumable_by_id.get(&cid).cloned() {
                    let sid = self.alloc_sort_id();
                    let inst = make_consumable_instance(
                        &spec,
                        sid,
                        self.state.discount_percent,
                        self.state.inflation,
                        self.has_active_joker("j_astronomer"),
                        None,
                    );
                    self.push_owned_consumable(inst);
                    events.push(make_event(
                        EventStage::EndOfHand,
                        "seal_purple",
                        "Purple Seal created a Tarot card",
                    ));
                }
            }
        }

        // 2. `context.pre_discard`: Burnt Joker (first discard of round, not from The Hook!)
        if !from_hook && self.state.discards_used_this_round == 0 {
            let flags = self.hand_eval_flags();
            let eval = evaluate_hand(discarded, &flags);
            let hkey = HAND_KEYS[eval.top_hand];
            let n = self.state.jokers.len();
            for slot in 0..n {
                let Some((target, _)) = resolve_copy_target(&self.state.jokers, slot, |id| {
                    self.is_joker_blueprint_compat(id)
                }) else {
                    continue;
                };
                if self.state.jokers[target].joker_id == "j_burnt" {
                    let lvl = self.bump_hand_level(hkey, 1);
                    events.push(make_event(
                        EventStage::EndOfHand,
                        "hand_leveled_up",
                        format!("Burnt Joker leveled {} to Lv.{lvl}", HAND_NAMES[eval.top_hand]),
                    ));
                }
            }
        }

        // 3. `context.discard` per discarded card
        let smeared = self.has_active_joker("j_smeared");
        let pareidolia = self.has_active_joker("j_pareidolia");
        let castle_suit = self.state.castle_suit;
        let mail_rank = self.state.mail_rank;
        let is_first_discard = self.state.discards_used_this_round == 0;
        let mut ramen_eaten: Vec<u32> = Vec::new();

        for (ci, card) in discarded.iter().enumerate() {
            let is_last = ci + 1 == discarded.len();
            let n = self.state.jokers.len();
            for slot in 0..n {
                let Some((target, is_bp)) = resolve_copy_target(&self.state.jokers, slot, |id| {
                    self.is_joker_blueprint_compat(id)
                }) else {
                    continue;
                };
                let jid = self.state.jokers[target].joker_id.clone();
                let jsid = self.state.jokers[target].sort_id;
                match jid.as_str() {
                    "j_ramen" if !is_bp => {
                        let xm = self.state.jokers[target]
                            .runtime_state
                            .entry("x_mult".into())
                            .or_insert(2.0);
                        if *xm - 0.01 <= 1.0 + 1e-9 {
                            *xm = 1.0;
                            if !ramen_eaten.contains(&jsid) {
                                ramen_eaten.push(jsid);
                            }
                        } else {
                            *xm -= 0.01;
                        }
                    }
                    "j_yorick" if !is_bp => {
                        let rem = self.state.jokers[target]
                            .runtime_state
                            .entry("yorick_discards".into())
                            .or_insert(23.0);
                        if *rem <= 1.0 {
                            *rem = 23.0;
                            let xm = self.state.jokers[target]
                                .runtime_state
                                .entry("x_mult".into())
                                .or_insert(1.0);
                            *xm += 1.0;
                        } else {
                            *rem -= 1.0;
                        }
                    }
                    "j_trading" if !is_bp && is_first_discard && discarded.len() == 1 => {
                        self.state.money += 3;
                        if !permanently_removed.contains(&card.card_id) {
                            permanently_removed.push(card.card_id);
                        }
                        events.push(make_event(
                            EventStage::EndOfHand,
                            "joker_discard",
                            "Trading Card destroyed card for +$3",
                        ));
                    }
                    "j_castle"
                        if !is_bp
                            && !card.debuffed
                            && card.matches_suit(castle_suit, smeared, false, false) =>
                    {
                        let ch = self.state.jokers[target]
                            .runtime_state
                            .entry("chips".into())
                            .or_insert(0.0);
                        *ch += 3.0;
                    }
                    "j_mail" if !card.debuffed && card.effective_rank_id() == mail_rank.vanilla_id() => {
                        self.state.money += 5;
                    }
                    "j_hit_the_road" if !is_bp && !card.debuffed && card.effective_rank_id() == 11 => {
                        let xm = self.state.jokers[target]
                            .runtime_state
                            .entry("x_mult".into())
                            .or_insert(1.0);
                        *xm += 0.5;
                    }
                    "j_green_joker" if !is_bp && is_last => {
                        let m = self.state.jokers[target]
                            .runtime_state
                            .entry("mult".into())
                            .or_insert(0.0);
                        *m = (*m - 1.0).max(0.0);
                    }
                    "j_faceless" if is_last => {
                        let faces = discarded
                            .iter()
                            .filter(|c| c.is_face_with_pareidolia(pareidolia, false))
                            .count();
                        if faces >= 3 {
                            self.state.money += 5;
                        }
                    }
                    _ => {}
                }
            }
        }

        if !ramen_eaten.is_empty() {
            for sid in ramen_eaten {
                if let Some(pos) = self.state.jokers.iter().position(|j| j.sort_id == sid) {
                    self.remove_owned_joker(pos);
                    events.push(make_event(
                        EventStage::EndOfHand,
                        "joker_destroyed",
                        "Ramen eaten!",
                    ));
                }
            }
        }
        if !permanently_removed.is_empty() {
            self.destroy_playing_cards(&permanently_removed, false, events);
        }
        permanently_removed
    }

    /// `context.end_of_round` joker effects (decay, growth, extinction, perishable tick, rental)
    /// + held-in-hand Gold Cards & Blue Seals + `calculate_dollar_bonus` payouts.
    /// Returns `(pre_interest_dollars, cashout_joker_dollars)` (`state_events.lua:108-109, 221-222, 1191-1202`).
    pub(crate) fn trigger_end_of_round_effects(
        &mut self,
        cleared_boss: bool,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) -> (i32, i32) {
        let mut pre_interest_dollars = 0_i32;
        let mut joker_dollars = 0_i32;

        // 1. Held-in-hand end-of-round: Gold Cards (+$3 applied BEFORE interest!) & Blue Seals
        // Retriggered by Red Seal and Mime (including Blueprint/Brainstorm copying Mime!).
        let mime_count = self.count_effective_joker("j_mime");
        let last_hand_key = self.state.last_hand_played.clone();
        let hand_cards: Vec<CardInstance> = self.state.available.clone();
        for c in &hand_cards {
            if c.debuffed {
                continue;
            }
            let has_gold = c.enhancement.as_deref() == Some("m_gold");
            let has_blue = c.seal.as_deref() == Some("Blue");
            if !has_gold && !has_blue {
                continue;
            }
            let red = usize::from(c.seal.as_deref() == Some("Red"));
            let passes = 1 + red + mime_count;
            for _ in 0..passes {
                if has_gold {
                    pre_interest_dollars += 3;
                }
                if has_blue
                    && self.state.consumables.len() < self.effective_consumable_slot_limit()
                {
                    if let Some(ref hk) = last_hand_key {
                        let hname = HAND_NAMES[hand_key_to_idx(hk)];
                        if let Some(spec) = self
                            .pools
                            .planets
                            .iter()
                            .find(|p| {
                                p.config.get("hand_type").and_then(|v| v.as_str()) == Some(hname)
                            })
                            .cloned()
                        {
                            let sid = self.alloc_sort_id();
                            let inst = make_consumable_instance(
                                &spec,
                                sid,
                                self.state.discount_percent,
                                self.state.inflation,
                                self.has_active_joker("j_astronomer"),
                                None,
                            );
                            self.push_owned_consumable(inst);
                            events.push(make_event(
                                EventStage::EndOfRound,
                                "seal_blue",
                                format!("Blue Seal created {}", spec.name),
                            ));
                        }
                    }
                }
            }
        }

        // 2. Joker `end_of_round` mutations + Rental (-$3 BEFORE interest!) + Perishable tick
        //    (runs BEFORE `calculate_dollar_bonus` so Rocket +$2 applies & expiring Perishable is debuffed!)
        let probs = self.probabilities_normal();
        let mut to_remove_sids: Vec<(u32, String)> = Vec::new();
        let mut gift_card_triggers = 0_i32;

        for i in 0..self.state.jokers.len() {
            if !self.state.jokers[i].debuffed {
                let jid = self.state.jokers[i].joker_id.clone();
                let sid = self.state.jokers[i].sort_id;
                match jid.as_str() {
                    "j_campfire" if cleared_boss => {
                        self.state.jokers[i]
                            .runtime_state
                            .insert("x_mult".into(), 1.0);
                    }
                    "j_rocket" if cleared_boss => {
                        let d = self.state.jokers[i]
                            .runtime_state
                            .entry("dollars".into())
                            .or_insert(1.0);
                        *d += 2.0;
                    }
                    "j_turtle_bean" => {
                        let cur = self.state.jokers[i]
                            .runtime_state
                            .get("h_size")
                            .copied()
                            .unwrap_or(5.0);
                        if cur - 1.0 <= 0.0 {
                            to_remove_sids.push((sid, "Turtle Bean eaten".into()));
                        } else {
                            self.state.jokers[i]
                                .runtime_state
                                .insert("h_size".into(), cur - 1.0);
                            self.state.hand_size = self.state.hand_size.saturating_sub(1).max(1);
                        }
                    }
                    "j_invisible" => {
                        let r = self.state.jokers[i]
                            .runtime_state
                            .entry("invis_rounds".into())
                            .or_insert(0.0);
                        *r += 1.0;
                    }
                    "j_popcorn" => {
                        let m = self.state.jokers[i]
                            .runtime_state
                            .get("mult")
                            .copied()
                            .unwrap_or(20.0);
                        if m - 4.0 <= 0.0 {
                            to_remove_sids.push((sid, "Popcorn eaten".into()));
                        } else {
                            self.state.jokers[i]
                                .runtime_state
                                .insert("mult".into(), m - 4.0);
                        }
                    }
                    "j_todo_list" => {
                        let cur_idx = self.state.jokers[i]
                            .runtime_state
                            .get("todo_hand_idx")
                            .map(|&v| v as usize);
                        let next_idx = self.roll_todo_hand_idx(cur_idx);
                        self.state.jokers[i]
                            .runtime_state
                            .insert("todo_hand_idx".into(), next_idx as f64);
                    }
                    "j_egg" => {
                        self.state.jokers[i].extra_sell_value += 3;
                        self.refresh_joker_cost(i);
                    }
                    "j_gift" => {
                        gift_card_triggers += 1;
                    }
                    "j_hit_the_road" => {
                        self.state.jokers[i]
                            .runtime_state
                            .insert("x_mult".into(), 1.0);
                    }
                    "j_gros_michel" => {
                        let r = self.lua_rng.pseudorandom("gros_michel");
                        trace.add_rng_call("gros_michel", format!("{r:.6}"), vec![]);
                        if r < probs / 6.0 {
                            self.state
                                .pool_flags
                                .insert("gros_michel_extinct".to_string());
                            to_remove_sids.push((sid, "Gros Michel extinct!".into()));
                        }
                    }
                    "j_cavendish" => {
                        let r = self.lua_rng.pseudorandom("cavendish");
                        trace.add_rng_call("cavendish", format!("{r:.6}"), vec![]);
                        if r < probs / 1000.0 {
                            to_remove_sids.push((sid, "Cavendish extinct!".into()));
                        }
                    }
                    _ => {}
                }
            }
            // Rental -$3 ticks BEFORE interest regardless of debuff (`state_events.lua:108`)
            if self.state.jokers[i].rental {
                pre_interest_dollars -= 3;
            }
            // Perishable countdown ticks even while Crimson Heart debuffs the Joker (`state_events.lua:109`)
            let expired_now = if let Some(ref mut tally) = self.state.jokers[i].perishable_tally {
                if *tally > 0 {
                    *tally -= 1;
                    *tally == 0
                } else {
                    false
                }
            } else {
                false
            };
            if expired_now {
                self.set_joker_debuffed(i, true);
            }
        }
        self.sync_todo_list_target();

        if gift_card_triggers > 0 {
            for i in 0..self.state.jokers.len() {
                self.state.jokers[i].extra_sell_value += gift_card_triggers;
                self.refresh_joker_cost(i);
            }
            for i in 0..self.state.consumables.len() {
                self.state.consumables[i].extra_sell_value += gift_card_triggers;
                self.refresh_consumable_cost(i);
            }
        }

        for (sid, msg) in to_remove_sids {
            if let Some(pos) = self.state.jokers.iter().position(|j| j.sort_id == sid) {
                self.remove_owned_joker(pos);
                events.push(make_event(EventStage::EndOfRound, "joker_destroyed", msg));
            }
        }

        // 3. Joker end_of_round payouts (`calculate_dollar_bonus` inside `evaluate_round`)
        let nines = self
            .state
            .master_deck
            .iter()
            .filter(|c| !c.is_stone() && c.rank == Rank::Nine)
            .count() as i32;
        for j in &self.state.jokers {
            if j.debuffed {
                continue;
            }
            match j.joker_id.as_str() {
                "j_golden" => joker_dollars += 4,
                "j_cloud_9" => joker_dollars += nines,
                "j_rocket" => {
                    joker_dollars += j.runtime_state.get("dollars").copied().unwrap_or(1.0) as i32;
                }
                "j_satellite" => joker_dollars += self.state.unique_planets_used,
                "j_delayed_grat" => {
                    if self.state.discards_used_this_round == 0 && self.state.discards > 0 {
                        joker_dollars += self.state.discards * 2;
                    }
                }
                _ => {}
            }
        }

        (pre_interest_dollars, joker_dollars)
    }

    pub(crate) fn count_effective_joker(&self, target_id: &str) -> usize {
        let mut c = 0;
        for slot in 0..self.state.jokers.len() {
            if let Some((t, _)) =
                resolve_copy_target(&self.state.jokers, slot, |id| self.is_joker_blueprint_compat(id))
            {
                if self.state.jokers[t].joker_id == target_id {
                    c += 1;
                }
            }
        }
        c
    }

    /// Check `Mr. Bones` save when `plays == 0 && score < required_score`.
    pub(crate) fn try_mr_bones_save(&mut self, events: &mut Vec<Event>) -> bool {
        let req = self.required_score_f64();
        if req <= 0.0 || self.state.score_f64 / req < 0.25 {
            return false;
        }
        if let Some(pos) = self
            .state
            .jokers
            .iter()
            .position(|j| !j.debuffed && j.joker_id == "j_mr_bones")
        {
            self.remove_owned_joker(pos);
            events.push(make_event(
                EventStage::EndOfRound,
                "mr_bones_saved",
                "Mr. Bones saved the run and was destroyed",
            ));
            return true;
        }
        false
    }

    /// Reset `idol_card`, `mail_card`, `ancient_card`, `castle_card` using exact vanilla RNG keys.
    /// When `initial` is true (at `start_run`), `ancient_suit` draws from all 4 suits.
    pub(crate) fn reset_per_round_target_cards(&mut self, initial: bool) {
        let ante = self.state.ante;
        // Idol & Mail & Castle draw from non-Stone cards in master_deck (sorted by sort_id)
        let mut valid_cards: Vec<(u32, Suit, Rank)> = self
            .state
            .master_deck
            .iter()
            .filter(|c| !c.is_stone())
            .map(|c| (c.sort_id, c.suit, c.rank))
            .collect();
        valid_cards.sort_by_key(|x| x.0);
        if !valid_cards.is_empty() {
            let ik = format!("idol{ante}");
            let i_idx = self.lua_rng.pick_array_index(valid_cards.len(), &ik);
            self.state.idol_suit = valid_cards[i_idx].1;
            self.state.idol_rank = valid_cards[i_idx].2;

            let mk = format!("mail{ante}");
            let m_idx = self.lua_rng.pick_array_index(valid_cards.len(), &mk);
            self.state.mail_rank = valid_cards[m_idx].2;

            let ck = format!("cas{ante}");
            let c_idx = self.lua_rng.pick_array_index(valid_cards.len(), &ck);
            self.state.castle_suit = valid_cards[c_idx].1;
        }
        // Ancient Joker switches to one of the other 3 suits (or all 4 at run start)
        let all_suits = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];
        let others: Vec<Suit> = if initial {
            all_suits.to_vec()
        } else {
            all_suits
                .into_iter()
                .filter(|&s| s != self.state.ancient_suit)
                .collect()
        };
        let ak = format!("anc{ante}");
        let a_idx = self.lua_rng.pick_array_index(others.len(), &ak);
        self.state.ancient_suit = others[a_idx];
    }

    /// Pure calculation of a single Joker's `joker_main` effect (`card.lua:3632-4058`).
    /// Used by BOTH `scoring.rs` (live play) AND `fast_api.rs` (visible-info preview & lineup probes)!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_joker_main_effect(
        &self,
        joker: &JokerInstance,
        is_blueprint: bool,
        lineup: &[JokerInstance],
        joker_limit: usize,
        smeared: bool,
        discards_left: i32,
        stat_override: Option<(f64, f64, f64)>, // (chips, mult, x_mult)
        deck_tallies: Option<(usize, usize, usize)>, // (stone, steel, enhanced)
        contained_mask: u16,
        played_len: usize,
        scoring_cards: &[&CardInstance],
        held_cards: &[&CardInstance],
        effective_money: i32,
        vagabond_money: i32,
        hands_left_after_play: i32,
        deck_len: usize,
        full_deck_len: usize,
        misprint_val: Option<f64>,
        played_count_of_top_hand: i32,
        played_this_round_of_top_hand: i32,
    ) -> (f64, f64, f64, i32, Option<&'static str>) {
        // Returns (chips_add, mult_add, xmult_mul, dollars_add, spawn_consumable_set)
        let contains = |idx: usize| -> bool { (contained_mask & (1_u16 << idx)) != 0 };
        let spec = self.pools.joker_by_id.get(&joker.joker_id);
        let jid = joker.joker_id.as_str();

        // Loyalty Card: every 6th hand (`every=5`, activates when `rem == 5`, with `total_hands_played` incremented AFTER scoring!)
        if jid == "j_loyalty_card" {
            let rem = (5 - 1 - (self.state.total_hands_played - joker.hands_played_at_create))
                .rem_euclid(6);
            if rem == 5 {
                return (0.0, 0.0, 4.0, 0, None);
            }
            return (0.0, 0.0, 1.0, 0, None);
        }

        // Static hand-type conditional Jokers (`The Duo/Trio/Family/Order/Tribe`, `Jolly..Droll`, `Sly..Crafty`)
        if let Some(sp) = spec {
            if let Some(ht_name) = sp.config.get("type").and_then(|v| v.as_str()) {
                if !ht_name.is_empty() {
                    let req_idx = hand_key_to_idx(hand_type_to_key(ht_name));
                    if contains(req_idx) {
                        let xm = sp
                            .config
                            .get("Xmult")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(1.0);
                        let tm = sp
                            .config
                            .get("t_mult")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0);
                        let tc = sp
                            .config
                            .get("t_chips")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0);
                        if xm > 1.0 || tm > 0.0 || tc > 0.0 {
                            return (tc, tm, xm, 0, None);
                        }
                    }
                    return (0.0, 0.0, 1.0, 0, None);
                }
            }
        }

        match jid {
            "j_joker" => (0.0, 4.0, 1.0, 0, None),
            "j_half" => {
                if played_len <= 3 {
                    (0.0, 20.0, 1.0, 0, None)
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_abstract" => (0.0, (lineup.len() * 3) as f64, 1.0, 0, None),
            "j_acrobat" => {
                if hands_left_after_play == 0 {
                    (0.0, 0.0, 3.0, 0, None)
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_mystic_summit" => {
                if discards_left == 0 {
                    (0.0, 15.0, 1.0, 0, None)
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_misprint" => (0.0, misprint_val.unwrap_or(11.5), 1.0, 0, None),
            "j_banner" => {
                if discards_left > 0 {
                    ((discards_left * 30) as f64, 0.0, 1.0, 0, None)
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_stuntman" => (250.0, 0.0, 1.0, 0, None),
            "j_matador" => {
                if self.state.boss_triggered {
                    (0.0, 0.0, 1.0, 8, None)
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_supernova" => (0.0, played_count_of_top_hand.max(0) as f64, 1.0, 0, None),
            "j_ceremonial" | "j_trousers" | "j_ride_the_bus" | "j_flash" | "j_popcorn"
            | "j_green_joker" | "j_red_card" => {
                let m = stat_override
                    .map(|s| s.1)
                    .unwrap_or_else(|| joker.runtime_state.get("mult").copied().unwrap_or(0.0));
                (0.0, m.max(0.0), 1.0, 0, None)
            }
            "j_constellation" | "j_madness" | "j_vampire" | "j_hologram" | "j_obelisk"
            | "j_lucky_cat" | "j_campfire" | "j_hit_the_road" | "j_glass" | "j_caino"
            | "j_yorick" | "j_ramen" => {
                let xm = stat_override
                    .map(|s| s.2)
                    .unwrap_or_else(|| joker.runtime_state.get("x_mult").copied().unwrap_or(1.0));
                (0.0, 0.0, xm.max(1.0), 0, None)
            }
            "j_throwback" => {
                let xm = 1.0 + 0.25 * (self.state.skipped_blind_count.max(0) as f64);
                (0.0, 0.0, xm, 0, None)
            }
            "j_vagabond" => {
                if vagabond_money <= 4 {
                    (0.0, 0.0, 1.0, 0, Some("Tarot_vag"))
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_superposition" => {
                // Vanilla checks `v:get_id() == 14` on scoring hand (includes debuffed Aces).
                let has_ace = scoring_cards.iter().any(|c| c.effective_rank_id() == 14);
                if has_ace && contains(4) {
                    (0.0, 0.0, 1.0, 0, Some("Tarot_sup"))
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_seance" => {
                if contains(8) {
                    (0.0, 0.0, 1.0, 0, Some("Spectral_sea"))
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_flower_pot" => {
                let mut seen = [false; 4]; // S, H, D, C
                for c in scoring_cards {
                    if !c.is_wild() {
                        for si in 0..4 {
                            if !seen[si] && c.matches_suit(Suit::from_index(si), smeared, true, false) {
                                seen[si] = true;
                                break;
                            }
                        }
                    }
                }
                for c in scoring_cards {
                    if c.is_wild() && !c.debuffed {
                        for si in 0..4 {
                            if !seen[si] {
                                seen[si] = true;
                                break;
                            }
                        }
                    }
                }
                if seen.iter().all(|&x| x) {
                    (0.0, 0.0, 3.0, 0, None)
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_seeing_double" => {
                let mut has_club = false;
                let mut has_other = false;
                for c in scoring_cards {
                    if !c.is_wild() && !c.debuffed {
                        if c.matches_suit(Suit::Clubs, smeared, false, false) {
                            has_club = true;
                        }
                        if c.matches_suit(Suit::Hearts, smeared, false, false)
                            || c.matches_suit(Suit::Diamonds, smeared, false, false)
                            || c.matches_suit(Suit::Spades, smeared, false, false)
                        {
                            has_other = true;
                        }
                    }
                }
                for c in scoring_cards {
                    if c.is_wild() && !c.debuffed {
                        if !has_club {
                            has_club = true;
                        } else if !has_other {
                            has_other = true;
                        }
                    }
                }
                if has_club && has_other {
                    (0.0, 0.0, 2.0, 0, None)
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_wee" | "j_castle" | "j_square" | "j_runner" | "j_ice_cream" => {
                let ch = stat_override
                    .map(|s| s.0)
                    .unwrap_or_else(|| joker.runtime_state.get("chips").copied().unwrap_or(0.0));
                (ch.max(0.0), 0.0, 1.0, 0, None)
            }
            "j_blue_joker" => ((deck_len * 2) as f64, 0.0, 1.0, 0, None),
            "j_erosion" => {
                let diff = (self.state.starting_deck_size as i32 - full_deck_len as i32).max(0);
                (0.0, (diff * 4) as f64, 1.0, 0, None)
            }
            "j_stone" => {
                let tally = deck_tallies.map(|t| t.0).unwrap_or_else(|| {
                    self.state
                        .master_deck
                        .iter()
                        .filter(|c| c.is_stone())
                        .count()
                });
                ((tally * 25) as f64, 0.0, 1.0, 0, None)
            }
            "j_steel_joker" => {
                let tally = deck_tallies.map(|t| t.1).unwrap_or_else(|| {
                    self.state
                        .master_deck
                        .iter()
                        .filter(|c| c.enhancement.as_deref() == Some("m_steel"))
                        .count()
                });
                (0.0, 0.0, 1.0 + 0.2 * (tally as f64), 0, None)
            }
            "j_bull" => {
                let ch = (effective_money.max(0) * 2) as f64;
                (ch, 0.0, 1.0, 0, None)
            }
            "j_drivers_license" => {
                let enhanced = deck_tallies.map(|t| t.2).unwrap_or_else(|| {
                    self.state
                        .master_deck
                        .iter()
                        .filter(|c| c.enhancement.is_some())
                        .count()
                });
                if enhanced >= 16 {
                    (0.0, 0.0, 3.0, 0, None)
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_blackboard" => {
                let all_black = held_cards.iter().all(|c| {
                    c.matches_suit(Suit::Clubs, smeared, false, true)
                        || c.matches_suit(Suit::Spades, smeared, false, true)
                });
                if all_black {
                    (0.0, 0.0, 3.0, 0, None)
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_stencil" => {
                let empty = joker_limit.saturating_sub(lineup.len());
                let stencils = lineup.iter().filter(|j| j.joker_id == "j_stencil").count();
                let xm = (empty + stencils).max(1) as f64;
                (0.0, 0.0, xm, 0, None)
            }
            "j_swashbuckler" => {
                let sum: i32 = lineup
                    .iter()
                    .filter(|j| j.sort_id != joker.sort_id || is_blueprint)
                    .map(|j| j.sell_value)
                    .sum();
                let adj = if is_blueprint {
                    sum - joker.sell_value
                } else {
                    sum
                };
                (0.0, adj.max(0) as f64, 1.0, 0, None)
            }
            "j_fortune_teller" => (0.0, self.state.tarot_used_total as f64, 1.0, 0, None),
            "j_gros_michel" => (0.0, 15.0, 1.0, 0, None),
            "j_cavendish" => (0.0, 0.0, 3.0, 0, None),
            "j_card_sharp" => {
                if played_this_round_of_top_hand > 1 {
                    (0.0, 0.0, 3.0, 0, None)
                } else {
                    (0.0, 0.0, 1.0, 0, None)
                }
            }
            "j_bootstraps" => {
                let steps = (effective_money.max(0)) / 5;
                (0.0, (steps * 2) as f64, 1.0, 0, None)
            }
            // Card-scored / held / repetition / passive / economy jokers return no joker_main bonus.
            _ => (0.0, 0.0, 1.0, 0, None),
        }
    }
}
