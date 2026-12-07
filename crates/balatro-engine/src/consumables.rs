//! All 52 vanilla Consumables: 22 Tarots + 12 Planets + 18 Spectrals
//! (`vendor/balatro/steam-local/extracted/card.lua:use_consumeable`).
//!
//! All card mutations synchronize directly with `state.master_deck` (persistent
//! across the entire run!) as well as the live `state.available` hand.

use crate::pools::{
    make_consumable_instance, poll_consumable_key, poll_edition, poll_joker_key,
    random_playing_card_front,
};
use crate::types::{
    hand_type_to_key, make_event, CardInstance, ConsumableInstance, Event, EventStage, Phase, Rank,
    Suit, TransitionTrace,
};
use crate::Engine;

impl Engine {
    /// Returns `(min_targets, max_targets)` when a consumable operates on highlighted hand cards.
    pub fn consumable_target_limits(id: &str) -> (usize, usize) {
        match id {
            "c_magician" | "c_empress" | "c_heirophant" | "c_strength" | "c_hanged_man" => (1, 2),
            "c_lovers" | "c_chariot" | "c_justice" | "c_devil" | "c_tower" | "c_aura"
            | "c_talisman" | "c_deja_vu" | "c_trance" | "c_medium" | "c_cryptid" => (1, 1),
            "c_death" => (2, 2),
            "c_star" | "c_moon" | "c_sun" | "c_world" => (1, 3),
            _ => (0, 0),
        }
    }

    /// Exact port of vanilla `Card:can_use_consumeable` + `Card:check_use` (`card.lua:1523-1588`).
    /// When `ignore_highlight_count` is true, checks whether a valid target selection *exists* in hand
    /// (used by macro-action builders before setting `selected_slots`).
    pub fn can_use_consumable_id(
        &self,
        id: &str,
        set: &str,
        from_inventory: bool,
        ignore_highlight_count: bool,
    ) -> bool {
        if set == "Planet" || matches!(id, "c_hermit" | "c_temperance" | "c_black_hole") {
            return true;
        }
        let j_limit = self.effective_joker_slot_limit();
        let c_limit = self.effective_consumable_slot_limit();
        match id {
            "c_wheel_of_fortune" | "c_ectoplasm" | "c_hex" => {
                return self.state.jokers.iter().any(|j| j.edition.is_none());
            }
            "c_ankh" => {
                return !self.state.jokers.is_empty()
                    && j_limit > 1
                    && self.state.jokers.len() < j_limit;
            }
            "c_emperor" | "c_high_priestess" => {
                return from_inventory || self.state.consumables.len() < c_limit;
            }
            "c_fool" => {
                return (from_inventory || self.state.consumables.len() < c_limit)
                    && matches!(self.state.last_tarot_planet.as_deref(), Some(k) if k != "c_fool");
            }
            "c_judgement" | "c_soul" | "c_wraith" => {
                return self.state.jokers.len() < j_limit;
            }
            _ => {}
        }
        let in_hand = self.state.phase == Phase::Blind || self.state.pack_dealt_hand;
        if !in_hand {
            return false;
        }
        if id == "c_aura" {
            if ignore_highlight_count {
                return self.state.available.iter().any(|c| c.edition.is_none());
            }
            let sel: Vec<usize> = self
                .state
                .selected_slots
                .iter()
                .copied()
                .filter(|&s| s < self.state.available.len())
                .collect();
            return sel.len() == 1 && self.state.available[sel[0]].edition.is_none();
        }
        if matches!(
            id,
            "c_familiar" | "c_grim" | "c_incantation" | "c_immolate" | "c_sigil" | "c_ouija"
        ) {
            return self.state.available.len() > 1;
        }
        let (min_t, max_t) = Self::consumable_target_limits(id);
        if max_t > 0 {
            if ignore_highlight_count {
                return self.state.available.len() >= min_t;
            }
            let sel_n = self
                .state
                .selected_slots
                .iter()
                .filter(|&&s| s < self.state.available.len())
                .count();
            return sel_n >= min_t && sel_n <= max_t;
        }
        false
    }

    /// Check whether `cons` is legally usable in the current state (`card.lua:1523-1588`).
    pub fn can_use_consumable(&self, cons: &ConsumableInstance, from_inventory: bool) -> bool {
        self.can_use_consumable_id(&cons.consumable_id, &cons.set, from_inventory, false)
    }

    /// Execute a consumable card (either from inventory or directly from an open booster pack).
    /// Mutates persistent `master_deck`, updates `last_tarot_planet` for `The Fool`,
    /// increments `tarot_used_count` / `unique_planets_used`, and fires `context.using_consumeable`.
    pub(crate) fn execute_consumable(
        &mut self,
        cons: &ConsumableInstance,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) -> bool {
        // Track Fool target BEFORE running Fool itself (Fool cannot copy Fool).
        let prev_fool = self.state.last_tarot_planet.clone();
        let id = cons.consumable_id.as_str();

        match cons.set.as_str() {
            "Planet" => self.apply_planet_effect(cons, events),
            "Tarot" => self.apply_tarot_effect(cons, prev_fool.as_deref(), events, trace),
            "Spectral" => self.apply_spectral_effect(cons, events, trace),
            _ => return false,
        }

        // Update persistent consumable usage stats (`c_fool` sets `last_tarot_planet = "c_fool"`, blocking double-Fool!)
        match cons.set.as_str() {
            "Tarot" => {
                self.state.tarot_used_total += 1;
                self.state.last_tarot_planet = Some(id.to_string());
            }
            "Planet" => {
                self.state.unique_planets_set.insert(id.to_string());
                self.state.unique_planets_used = self.state.unique_planets_set.len() as i32;
                self.state.last_tarot_planet = Some(id.to_string());
                // Constellation: +X0.1 mult per Planet card used
                for j in self.state.jokers.iter_mut() {
                    if !j.debuffed && j.joker_id == "j_constellation" {
                        let xm = j.runtime_state.entry("x_mult".into()).or_insert(1.0);
                        *xm += 0.1;
                    }
                }
            }
            _ => {}
        }

        self.refresh_all_card_debuffs();
        true
    }

    /// Resolve target cards in hand; if none highlighted, fall back to the first `min_n`
    /// cards when executing from a booster pack so single-action pack picks still function cleanly.
    fn resolve_target_ids(&self, max_n: usize, fallback_pick: bool) -> Vec<u32> {
        let mut ids: Vec<u32> = self
            .state
            .selected_slots
            .iter()
            .filter_map(|&slot| self.state.available.get(slot).map(|c| c.card_id))
            .take(max_n)
            .collect();
        if ids.is_empty() && fallback_pick {
            ids = self
                .state
                .available
                .iter()
                .take(max_n)
                .map(|c| c.card_id)
                .collect();
        }
        ids
    }

    fn mutate_card_everywhere(&mut self, card_id: u32, mut f: impl FnMut(&mut CardInstance)) {
        for c in self.state.master_deck.iter_mut() {
            if c.card_id == card_id {
                f(c);
            }
        }
        for c in self.state.available.iter_mut() {
            if c.card_id == card_id {
                f(c);
            }
        }
        for c in self.state.deck.iter_mut() {
            if c.card_id == card_id {
                f(c);
            }
        }
        for c in self.state.discarded.iter_mut() {
            if c.card_id == card_id {
                f(c);
            }
        }
    }

    pub(crate) fn destroy_playing_cards(
        &mut self,
        card_ids: &[u32],
        is_glass_shatter: bool,
        events: &mut Vec<Event>,
    ) {
        if card_ids.is_empty() {
            return;
        }
        let mut removed: Vec<CardInstance> = Vec::new();
        for &cid in card_ids {
            if let Some(c) = self
                .state
                .master_deck
                .iter()
                .find(|c| c.card_id == cid)
                .cloned()
                .or_else(|| self.state.available.iter().find(|c| c.card_id == cid).cloned())
            {
                removed.push(c);
            }
        }
        self.state.master_deck.retain(|c| !card_ids.contains(&c.card_id));
        self.state.available.retain(|c| !card_ids.contains(&c.card_id));
        self.state.deck.retain(|c| !card_ids.contains(&c.card_id));
        self.state.discarded.retain(|c| !card_ids.contains(&c.card_id));
        self.reassert_cerulean_bell_selection();

        // Trigger Canio (+X1 per face card destroyed) & Glass Joker (+X0.75 per ANY destroyed Glass card)
        let _ = is_glass_shatter;
        let pareidolia = self.has_active_joker("j_pareidolia");
        let faces = removed
            .iter()
            .filter(|c| c.is_face_with_pareidolia(pareidolia, false))
            .count() as f64;
        let glass_n = removed
            .iter()
            .filter(|c| c.enhancement.as_deref() == Some("m_glass"))
            .count() as f64;
        for j in self.state.jokers.iter_mut() {
            if j.debuffed {
                continue;
            }
            if j.joker_id == "j_caino" && faces > 0.0 {
                let xm = j.runtime_state.entry("x_mult".into()).or_insert(1.0);
                *xm += 1.0 * faces;
                events.push(make_event(
                    EventStage::EndOfHand,
                    "joker_scaled",
                    format!("Canio scaled to X{:.2}", *xm),
                ));
            }
            if j.joker_id == "j_glass" && glass_n > 0.0 {
                let xm = j.runtime_state.entry("x_mult".into()).or_insert(1.0);
                *xm += 0.75 * glass_n;
                events.push(make_event(
                    EventStage::EndOfHand,
                    "joker_scaled",
                    format!("Glass Joker scaled to X{:.2}", *xm),
                ));
            }
        }
    }

    pub(crate) fn add_playing_cards_to_deck(&mut self, cards: Vec<CardInstance>, to_hand: bool) {
        let added = cards.len();
        if added == 0 {
            return;
        }
        for c in cards {
            self.state.master_deck.push(c.clone());
            if to_hand {
                self.state.available.push(c);
            } else {
                self.state.deck.push(c);
            }
        }
        if to_hand {
            self.sort_hand();
        }
        // Trigger Hologram (+X0.25 mult per playing card added!)
        for j in self.state.jokers.iter_mut() {
            if !j.debuffed && j.joker_id == "j_hologram" {
                let xm = j.runtime_state.entry("x_mult".into()).or_insert(1.0);
                *xm += 0.25 * (added as f64);
            }
        }
    }

    fn apply_planet_effect(&mut self, cons: &ConsumableInstance, events: &mut Vec<Event>) {
        if let Some(ht) = cons.config.get("hand_type").and_then(|v| v.as_str()) {
            let key = hand_type_to_key(ht);
            let new_lvl = self.bump_hand_level(key, 1);
            events.push(make_event(
                EventStage::Shop,
                "hand_leveled_up",
                format!("{} leveled {} to Lv.{}", cons.name, ht, new_lvl),
            ));
        }
    }

    fn apply_tarot_effect(
        &mut self,
        cons: &ConsumableInstance,
        prev_fool: Option<&str>,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) {
        let id = cons.consumable_id.as_str();
        let in_pack = self.state.open_pack.is_some();
        let neg_spawn_bonus = usize::from(cons.edition.as_deref() == Some("e_negative"));
        match id {
            "c_fool" => {
                if let Some(last_id) = prev_fool {
                    if last_id != "c_fool"
                        && self.state.consumables.len()
                            < self.effective_consumable_slot_limit() + neg_spawn_bonus
                    {
                        if let Some(spec) = self.pools.consumable_by_id.get(last_id).cloned() {
                            let sid = self.alloc_sort_id();
                            let copy = make_consumable_instance(
                                &spec,
                                sid,
                                self.state.discount_percent,
                                self.state.inflation,
                                self.has_active_joker("j_astronomer"),
                                None,
                            );
                            let nm = copy.name.clone();
                            self.push_owned_consumable(copy);
                            events.push(make_event(
                                EventStage::Shop,
                                "consumable_used",
                                format!("The Fool created {nm}"),
                            ));
                        }
                    }
                }
            }
            "c_magician" => self.enhance_targets(2, "m_lucky", in_pack, "Magician", events),
            "c_empress" => self.enhance_targets(2, "m_mult", in_pack, "Empress", events),
            "c_heirophant" => self.enhance_targets(2, "m_bonus", in_pack, "Hierophant", events),
            "c_lovers" => self.enhance_targets(1, "m_wild", in_pack, "Lovers", events),
            "c_chariot" => self.enhance_targets(1, "m_steel", in_pack, "Chariot", events),
            "c_justice" => self.enhance_targets(1, "m_glass", in_pack, "Justice", events),
            "c_devil" => self.enhance_targets(1, "m_gold", in_pack, "Devil", events),
            "c_tower" => self.enhance_targets(1, "m_stone", in_pack, "Tower", events),
            "c_star" => self.convert_suit_targets(3, Suit::Diamonds, in_pack, "Star", events),
            "c_moon" => self.convert_suit_targets(3, Suit::Clubs, in_pack, "Moon", events),
            "c_sun" => self.convert_suit_targets(3, Suit::Hearts, in_pack, "Sun", events),
            "c_world" => self.convert_suit_targets(3, Suit::Spades, in_pack, "World", events),
            "c_strength" => {
                let ids = self.resolve_target_ids(2, in_pack);
                for cid in &ids {
                    self.mutate_card_everywhere(*cid, |c| c.rank = c.rank.rank_up());
                }
                events.push(make_event(
                    EventStage::Shop,
                    "consumable_used",
                    format!("Strength upgraded {} card(s)", ids.len()),
                ));
            }
            "c_hanged_man" => {
                let ids = self.resolve_target_ids(2, in_pack);
                self.destroy_playing_cards(&ids, false, events);
                events.push(make_event(
                    EventStage::Shop,
                    "consumable_used",
                    format!("Hanged Man destroyed {} card(s)", ids.len()),
                ));
            }
            "c_death" => {
                // Convert LEFT selected card into an exact copy of RIGHT selected card
                let mut slots: Vec<usize> = self
                    .state
                    .selected_slots
                    .iter()
                    .copied()
                    .filter(|&s| s < self.state.available.len())
                    .take(2)
                    .collect();
                if slots.len() < 2 && in_pack && self.state.available.len() >= 2 {
                    slots = vec![0, 1];
                }
                if slots.len() == 2 {
                    slots.sort_unstable();
                    let left_id = self.state.available[slots[0]].card_id;
                    let right = self.state.available[slots[1]].clone();
                    self.mutate_card_everywhere(left_id, |c| {
                        c.rank = right.rank;
                        c.suit = right.suit;
                        c.enhancement = right.enhancement.clone();
                        c.edition = right.edition.clone();
                        c.seal = right.seal.clone();
                        c.perma_bonus = right.perma_bonus;
                        c.played_this_ante = right.played_this_ante;
                    });
                    events.push(make_event(
                        EventStage::Shop,
                        "consumable_used",
                        "Death converted left card into right card",
                    ));
                }
            }
            "c_hermit" => {
                let gain = self.state.money.max(0).min(20);
                self.state.money += gain;
                events.push(make_event(
                    EventStage::Shop,
                    "consumable_used",
                    format!("The Hermit gained +${gain}"),
                ));
            }
            "c_temperance" => {
                let sum: i32 = self.state.jokers.iter().map(|j| j.sell_value).sum();
                let gain = sum.clamp(0, 50);
                self.state.money += gain;
                events.push(make_event(
                    EventStage::Shop,
                    "consumable_used",
                    format!("Temperance gained +${gain}"),
                ));
            }
            "c_emperor" => {
                let mut created = 0;
                let cap = self.effective_consumable_slot_limit() + neg_spawn_bonus;
                for _ in 0..2 {
                    if self.state.consumables.len() < cap {
                        let q = self.pool_query();
                        let cid = poll_consumable_key(
                            &self.pools,
                            &mut self.lua_rng,
                            &q,
                            "Tarot",
                            "emp",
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
                            created += 1;
                        }
                    }
                }
                events.push(make_event(
                    EventStage::Shop,
                    "consumable_used",
                    format!("The Emperor created {created} Tarot(s)"),
                ));
            }
            "c_high_priestess" => {
                let mut created = 0;
                let cap = self.effective_consumable_slot_limit() + neg_spawn_bonus;
                for _ in 0..2 {
                    if self.state.consumables.len() < cap {
                        let q = self.pool_query();
                        let cid = poll_consumable_key(
                            &self.pools,
                            &mut self.lua_rng,
                            &q,
                            "Planet",
                            "pri",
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
                            created += 1;
                        }
                    }
                }
                events.push(make_event(
                    EventStage::Shop,
                    "consumable_used",
                    format!("The High Priestess created {created} Planet(s)"),
                ));
            }
            "c_judgement" => {
                if self.state.jokers.len() < self.effective_joker_slot_limit() {
                    let q = self.pool_query();
                    let jid = poll_joker_key(
                        &self.pools,
                        &mut self.lua_rng,
                        &q,
                        None,
                        false,
                        "jud",
                        trace,
                    );
                    if let Some(j) = self.instantiate_joker(&jid, "edijud", false, false, trace) {
                        let nm = j.name.clone();
                        self.push_owned_joker(j);
                        events.push(make_event(
                            EventStage::Shop,
                            "consumable_used",
                            format!("Judgement created {nm}"),
                        ));
                    }
                }
            }
            "c_wheel_of_fortune" => {
                let mut eligible: Vec<usize> = self
                    .state
                    .jokers
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| j.edition.is_none())
                    .map(|(i, _)| i)
                    .collect();
                eligible.sort_by_key(|&i| self.state.jokers[i].sort_id);
                if !eligible.is_empty() {
                    let hit = self.lua_rng.pseudorandom("wheel_of_fortune")
                        < self.probabilities_normal() / 4.0;
                    if hit {
                        let pick = self
                            .lua_rng
                            .pick_array_index(eligible.len(), "wheel_of_fortune");
                        let ji = eligible[pick];
                        let ed = poll_edition(
                            &mut self.lua_rng,
                            "wheel_of_fortune",
                            1.0,
                            self.state.edition_rate,
                            true,
                            true,
                            trace,
                        )
                        .unwrap_or_else(|| "e_foil".to_string());
                        self.state.jokers[ji].edition = Some(ed.clone());
                        let nm = self.state.jokers[ji].name.clone();
                        self.refresh_joker_cost(ji);
                        events.push(make_event(
                            EventStage::Shop,
                            "consumable_used",
                            format!("Wheel of Fortune applied {ed} to {nm}"),
                        ));
                    } else {
                        events.push(make_event(
                            EventStage::Shop,
                            "consumable_used",
                            "Wheel of Fortune: Nope!",
                        ));
                    }
                }
            }
            _ => {
                events.push(make_event(
                    EventStage::Shop,
                    "consumable_used",
                    format!("Used {}", cons.name),
                ));
            }
        }
    }

    fn apply_spectral_effect(
        &mut self,
        cons: &ConsumableInstance,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) {
        let id = cons.consumable_id.as_str();
        let in_pack = self.state.open_pack.is_some();
        match id {
            "c_familiar" => self.spectral_destroy_and_add(1, 3, "face", "familiar", events),
            "c_grim" => self.spectral_destroy_and_add(1, 2, "ace", "grim", events),
            "c_incantation" => self.spectral_destroy_and_add(1, 4, "num", "incantation", events),
            "c_talisman" => self.seal_target("Gold", in_pack, "Talisman", events),
            "c_deja_vu" => self.seal_target("Red", in_pack, "Deja Vu", events),
            "c_trance" => self.seal_target("Blue", in_pack, "Trance", events),
            "c_medium" => self.seal_target("Purple", in_pack, "Medium", events),
            "c_aura" => {
                let ids = self.resolve_target_ids(1, in_pack);
                if let Some(&cid) = ids.first() {
                    let ed = poll_edition(
                        &mut self.lua_rng,
                        "aura",
                        1.0,
                        self.state.edition_rate,
                        true,
                        true,
                        trace,
                    )
                    .unwrap_or_else(|| "e_foil".to_string());
                    self.mutate_card_everywhere(cid, |c| c.edition = Some(ed.clone()));
                    events.push(make_event(
                        EventStage::Shop,
                        "consumable_used",
                        format!("Aura applied {ed}"),
                    ));
                }
            }
            "c_wraith" => {
                if self.state.jokers.len() < self.effective_joker_slot_limit() {
                    let q = self.pool_query();
                    let jid = poll_joker_key(
                        &self.pools,
                        &mut self.lua_rng,
                        &q,
                        Some(0.99), // Rare
                        false,
                        "wra",
                        trace,
                    );
                    if let Some(j) = self.instantiate_joker(&jid, "ediwra", false, false, trace) {
                        let nm = j.name.clone();
                        self.push_owned_joker(j);
                        self.state.money = 0;
                        events.push(make_event(
                            EventStage::Shop,
                            "consumable_used",
                            format!("Wraith created {nm} and set money to $0"),
                        ));
                    }
                }
            }
            "c_sigil" => {
                let suits = [Suit::Spades, Suit::Hearts, Suit::Diamonds, Suit::Clubs];
                let s = suits[self.lua_rng.pick_array_index(4, "sigil")];
                let ids: Vec<u32> = self.state.available.iter().map(|c| c.card_id).collect();
                for cid in ids {
                    self.mutate_card_everywhere(cid, |c| c.suit = s);
                }
                events.push(make_event(
                    EventStage::Shop,
                    "consumable_used",
                    format!("Sigil converted hand to {}", s.as_str()),
                ));
            }
            "c_ouija" => {
                let r = Rank::ALL[self.lua_rng.pick_array_index(13, "ouija")];
                let ids: Vec<u32> = self.state.available.iter().map(|c| c.card_id).collect();
                for cid in ids {
                    self.mutate_card_everywhere(cid, |c| c.rank = r);
                }
                self.state.hand_size = self.state.hand_size.saturating_sub(1).max(1);
                events.push(make_event(
                    EventStage::Shop,
                    "consumable_used",
                    format!("Ouija converted hand to {:?} (-1 hand size)", r),
                ));
            }
            "c_ectoplasm" => {
                let mut eligible: Vec<usize> = self
                    .state
                    .jokers
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| j.edition.is_none())
                    .map(|(i, _)| i)
                    .collect();
                eligible.sort_by_key(|&i| self.state.jokers[i].sort_id);
                if !eligible.is_empty() {
                    let pick = self.lua_rng.pick_array_index(eligible.len(), "ectoplasm");
                    let ji = eligible[pick];
                    self.state.jokers[ji].edition = Some("e_negative".to_string());
                    self.refresh_joker_cost(ji);
                    let minus = self.state.ecto_minus.max(1);
                    self.state.hand_size = self.state.hand_size.saturating_sub(minus).max(1);
                    self.state.ecto_minus = minus + 1;
                    events.push(make_event(
                        EventStage::Shop,
                        "consumable_used",
                        format!("Ectoplasm added Negative (-{minus} hand size)"),
                    ));
                }
            }
            "c_immolate" => {
                let n = 5.min(self.state.available.len());
                let mut temp_hand: Vec<u32> = self.state.available.iter().map(|c| c.card_id).collect();
                temp_hand.sort_unstable();
                self.lua_rng.pseudoshuffle(&mut temp_hand, "immolate");
                let to_kill: Vec<u32> = temp_hand.into_iter().take(n).collect();
                self.destroy_playing_cards(&to_kill, false, events);
                self.state.money += 20;
                events.push(make_event(
                    EventStage::Shop,
                    "consumable_used",
                    format!("Immolate destroyed {} card(s) for +$20", to_kill.len()),
                ));
            }
            "c_ankh" => {
                if !self.state.jokers.is_empty() {
                    let mut idxs: Vec<usize> = (0..self.state.jokers.len()).collect();
                    idxs.sort_by_key(|&i| self.state.jokers[i].sort_id);
                    let pick = idxs[self.lua_rng.pick_array_index(idxs.len(), "ankh_choice")];
                    let mut chosen = self.state.jokers[pick].clone();
                    let stripped_neg = chosen.edition.as_deref() == Some("e_negative");
                    if stripped_neg {
                        chosen.edition = None;
                    }
                    chosen.sort_id = self.alloc_sort_id();
                    // Destroy all other non-eternal jokers (properly invoking remove_from_deck!)
                    let mut to_remove: Vec<usize> = (0..self.state.jokers.len())
                        .filter(|&i| i != pick && !self.state.jokers[i].eternal)
                        .collect();
                    to_remove.sort_unstable_by(|a, b| b.cmp(a));
                    for idx in to_remove {
                        self.remove_owned_joker(idx);
                    }
                    if self.state.jokers.len() < self.effective_joker_slot_limit() {
                        self.push_owned_joker(chosen);
                        if stripped_neg {
                            let last = self.state.jokers.len() - 1;
                            self.refresh_joker_cost(last);
                        }
                    }
                    events.push(make_event(
                        EventStage::Shop,
                        "consumable_used",
                        "Ankh duplicated a Joker and destroyed others",
                    ));
                }
            }
            "c_hex" => {
                let mut eligible: Vec<usize> = self
                    .state
                    .jokers
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| j.edition.is_none())
                    .map(|(i, _)| i)
                    .collect();
                eligible.sort_by_key(|&i| self.state.jokers[i].sort_id);
                if !eligible.is_empty() {
                    let pick = self.lua_rng.pick_array_index(eligible.len(), "hex");
                    let chosen_idx = eligible[pick];
                    self.state.jokers[chosen_idx].edition = Some("e_polychrome".to_string());
                    self.refresh_joker_cost(chosen_idx);
                    let keep_sort_id = self.state.jokers[chosen_idx].sort_id;
                    let mut to_remove: Vec<usize> = (0..self.state.jokers.len())
                        .filter(|&i| {
                            self.state.jokers[i].sort_id != keep_sort_id
                                && !self.state.jokers[i].eternal
                        })
                        .collect();
                    to_remove.sort_unstable_by(|a, b| b.cmp(a));
                    for idx in to_remove {
                        self.remove_owned_joker(idx);
                    }
                    events.push(make_event(
                        EventStage::Shop,
                        "consumable_used",
                        "Hex added Polychrome and destroyed other Jokers",
                    ));
                }
            }
            "c_cryptid" => {
                let ids = self.resolve_target_ids(1, in_pack);
                if let Some(&cid) = ids.first() {
                    if let Some(src) = self
                        .state
                        .available
                        .iter()
                        .find(|c| c.card_id == cid)
                        .cloned()
                    {
                        let mut copies = Vec::with_capacity(2);
                        for _ in 0..2 {
                            let mut cp = src.clone();
                            let nid = self.alloc_card_id();
                            cp.card_id = nid;
                            cp.sort_id = nid;
                            copies.push(cp);
                        }
                        self.add_playing_cards_to_deck(copies, true);
                        events.push(make_event(
                            EventStage::Shop,
                            "consumable_used",
                            "Cryptid created 2 copies of selected card",
                        ));
                    }
                }
            }
            "c_soul" => {
                if self.state.jokers.len() < self.effective_joker_slot_limit() {
                    let q = self.pool_query();
                    let jid = poll_joker_key(
                        &self.pools,
                        &mut self.lua_rng,
                        &q,
                        None,
                        true,
                        "sou",
                        trace,
                    );
                    if let Some(j) = self.instantiate_joker(&jid, "edisou", false, false, trace) {
                        let nm = j.name.clone();
                        self.push_owned_joker(j);
                        events.push(make_event(
                            EventStage::Shop,
                            "consumable_used",
                            format!("The Soul created Legendary {nm}"),
                        ));
                    }
                }
            }
            "c_black_hole" => {
                let keys: Vec<String> = self
                    .ruleset
                    .hand_specs
                    .iter()
                    .map(|h| h.key.clone())
                    .collect();
                for k in keys {
                    self.bump_hand_level(&k, 1);
                }
                events.push(make_event(
                    EventStage::Shop,
                    "hand_leveled_up",
                    "Black Hole leveled up every poker hand by 1",
                ));
            }
            _ => {
                events.push(make_event(
                    EventStage::Shop,
                    "consumable_used",
                    format!("Used {}", cons.name),
                ));
            }
        }
    }

    fn enhance_targets(
        &mut self,
        max_n: usize,
        enh: &str,
        fallback: bool,
        name: &str,
        events: &mut Vec<Event>,
    ) {
        let ids = self.resolve_target_ids(max_n, fallback);
        for cid in &ids {
            self.mutate_card_everywhere(*cid, |c| c.enhancement = Some(enh.to_string()));
        }
        events.push(make_event(
            EventStage::Shop,
            "consumable_used",
            format!("{name} applied {enh} to {} card(s)", ids.len()),
        ));
    }

    fn convert_suit_targets(
        &mut self,
        max_n: usize,
        suit: Suit,
        fallback: bool,
        name: &str,
        events: &mut Vec<Event>,
    ) {
        let ids = self.resolve_target_ids(max_n, fallback);
        for cid in &ids {
            self.mutate_card_everywhere(*cid, |c| c.suit = suit);
        }
        events.push(make_event(
            EventStage::Shop,
            "consumable_used",
            format!("{name} converted {} card(s) to {}", ids.len(), suit.as_str()),
        ));
    }

    fn seal_target(&mut self, seal: &str, fallback: bool, name: &str, events: &mut Vec<Event>) {
        let ids = self.resolve_target_ids(1, fallback);
        if let Some(&cid) = ids.first() {
            self.mutate_card_everywhere(cid, |c| c.seal = Some(seal.to_string()));
            events.push(make_event(
                EventStage::Shop,
                "consumable_used",
                format!("{name} applied {seal} Seal"),
            ));
        }
    }

    fn spectral_destroy_and_add(
        &mut self,
        destroy_n: usize,
        add_n: usize,
        kind: &str,
        rng_key: &str,
        events: &mut Vec<Event>,
    ) {
        if !self.state.available.is_empty() {
            let mut pool: Vec<(u32, u32)> = self
                .state
                .available
                .iter()
                .map(|c| (c.sort_id, c.card_id))
                .collect();
            pool.sort_by_key(|x| x.0);
            let mut kill = Vec::new();
            for _ in 0..destroy_n.min(pool.len()) {
                let idx = self.lua_rng.pick_array_index(pool.len(), "random_destroy");
                kill.push(pool.remove(idx).1);
            }
            self.destroy_playing_cards(&kill, false, events);
        }
        // Vanilla `card.lua:1319-1336`: Familiar/Grim/Incantation keys & non-Stone `Enhanced` pool.
        const NON_STONE_ENH: [&str; 7] = [
            "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_gold", "m_lucky",
        ];
        let create_key = format!("{rng_key}_create");
        let mut added = Vec::with_capacity(add_n);
        let suits = [Suit::Spades, Suit::Hearts, Suit::Diamonds, Suit::Clubs];
        for _ in 0..add_n {
            let (suit, rank) = match kind {
                "face" => {
                    let faces = [Rank::Jack, Rank::Queen, Rank::King];
                    let r = faces[self.lua_rng.pick_array_index(3, &create_key)];
                    let s = suits[self.lua_rng.pick_array_index(4, &create_key)];
                    (s, r)
                }
                "ace" => {
                    let s = suits[self.lua_rng.pick_array_index(4, &create_key)];
                    (s, Rank::Ace)
                }
                "num" => {
                    let nums = [
                        Rank::Two,
                        Rank::Three,
                        Rank::Four,
                        Rank::Five,
                        Rank::Six,
                        Rank::Seven,
                        Rank::Eight,
                        Rank::Nine,
                        Rank::Ten,
                    ];
                    let r = nums[self.lua_rng.pick_array_index(nums.len(), &create_key)];
                    let s = suits[self.lua_rng.pick_array_index(4, &create_key)];
                    (s, r)
                }
                _ => random_playing_card_front(&mut self.lua_rng, &create_key),
            };
            let cid = self.alloc_card_id();
            let mut card = CardInstance::new(cid, rank, suit);
            let eidx = self.lua_rng.pick_array_index(NON_STONE_ENH.len(), "spe_card");
            card.enhancement = Some(NON_STONE_ENH[eidx].to_string());
            added.push(card);
        }
        self.add_playing_cards_to_deck(added, true);
        events.push(make_event(
            EventStage::Shop,
            "consumable_used",
            format!("{rng_key}: destroyed {destroy_n}, added {add_n} enhanced cards"),
        ));
    }
}
