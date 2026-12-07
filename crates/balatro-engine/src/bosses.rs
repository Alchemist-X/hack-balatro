//! All 28 vanilla Boss Blinds (`vendor/balatro/steam-local/extracted/blind.lua`).
//!
//! Zero stubs: every Boss Blind hook (`set_blind`, `debuff_card`, `debuff_hand`,
//! `modify_hand`, `press_play`, `drawn_to_hand`, `stay_flipped`, `disable`, `defeat`)
//! mirrors `blind.lua` 1.0.1o-FULL directly.

use crate::types::{
    make_event, BossEffect, CardInstance, Event, EventStage, Phase, Suit, TransitionTrace,
    HAND_KEYS, HAND_NAMES,
};
use crate::Engine;

impl Engine {
    /// Check whether a single card should be debuffed by the active Boss Blind.
    #[inline]
    pub(crate) fn is_card_debuffed(&self, c: &CardInstance) -> bool {
        if self.state.boss_blind_disabled {
            return false;
        }
        let Some(eff) = self.state.active_boss_effect else {
            return false;
        };
        let smeared = self.has_active_joker("j_smeared");
        let pareidolia = self.has_active_joker("j_pareidolia");
        match eff {
            BossEffect::TheGoad => c.matches_suit(Suit::Spades, smeared, true, false),
            BossEffect::TheHead => c.matches_suit(Suit::Hearts, smeared, true, false),
            BossEffect::TheClub => c.matches_suit(Suit::Clubs, smeared, true, false),
            BossEffect::TheWindow => c.matches_suit(Suit::Diamonds, smeared, true, false),
            BossEffect::ThePlant => c.is_face_with_pareidolia(pareidolia, true),
            BossEffect::ThePillar => c.played_this_ante,
            BossEffect::VerdantLeaf => true,
            _ => false,
        }
    }

    /// Recompute `card.debuffed` across `master_deck`, `deck`, `available`, `discarded`
    /// and sync `debuffed_cards` set. Matches `Blind:debuff_card`.
    pub(crate) fn refresh_all_card_debuffs(&mut self) {
        let active = if self.state.boss_blind_disabled {
            None
        } else {
            self.state.active_boss_effect
        };
        let smeared = self.has_active_joker("j_smeared");
        let pareidolia = self.has_active_joker("j_pareidolia");

        let is_debuffed = |c: &CardInstance| -> bool {
            let Some(eff) = active else { return false };
            match eff {
                BossEffect::TheGoad => c.matches_suit(Suit::Spades, smeared, true, false),
                BossEffect::TheHead => c.matches_suit(Suit::Hearts, smeared, true, false),
                BossEffect::TheClub => c.matches_suit(Suit::Clubs, smeared, true, false),
                BossEffect::TheWindow => c.matches_suit(Suit::Diamonds, smeared, true, false),
                BossEffect::ThePlant => c.is_face_with_pareidolia(pareidolia, true),
                BossEffect::ThePillar => c.played_this_ante,
                BossEffect::VerdantLeaf => true,
                _ => false,
            }
        };

        self.state.debuffed_cards.clear();
        for c in self.state.master_deck.iter_mut() {
            c.debuffed = is_debuffed(c);
            if c.debuffed {
                self.state.debuffed_cards.insert(c.card_id);
            }
        }
        for c in self.state.deck.iter_mut() {
            c.debuffed = is_debuffed(c);
            if c.debuffed {
                self.state.debuffed_cards.insert(c.card_id);
            }
        }
        for c in self.state.available.iter_mut() {
            c.debuffed = is_debuffed(c);
            if c.debuffed {
                self.state.debuffed_cards.insert(c.card_id);
            }
        }
        for c in self.state.discarded.iter_mut() {
            c.debuffed = is_debuffed(c);
            if c.debuffed {
                self.state.debuffed_cards.insert(c.card_id);
            }
        }
    }

    /// Exact port of `Blind:set_blind` boss activation hooks.
    pub(crate) fn apply_boss_set_blind(&mut self, events: &mut Vec<Event>) {
        if self.state.boss_blind_disabled {
            return;
        }
        if !matches!(self.state.current_blind_slot, crate::types::BlindSlot::Boss) {
            return;
        }
        let Some(eff) = BossEffect::from_blind_name(&self.state.boss_blind.name)
            .or_else(|| BossEffect::from_blind_name(&self.state.boss_blind.id))
        else {
            return;
        };
        self.state.active_boss_effect = Some(eff);
        self.state.boss_prepped = true;
        self.state.boss_triggered = false;
        self.state.boss_discards_sub = 0;
        self.state.boss_hands_sub = 0;

        match eff {
            BossEffect::TheEye => {
                self.state.boss_hand_types_played.clear();
            }
            BossEffect::TheMouth => {
                self.state.boss_forced_hand_type = None;
            }
            BossEffect::TheFish => {
                self.state.boss_prepped = false;
            }
            BossEffect::TheWater => {
                self.state.boss_discards_sub = self.state.discards;
                self.state.discards = 0;
            }
            BossEffect::TheNeedle => {
                self.state.boss_hands_sub = (self.state.plays - 1).max(0);
                self.state.plays = 1;
            }
            BossEffect::TheManacle => {
                self.state.boss_manacle_hand_size_reduced = true;
                self.state.hand_size = self.state.hand_size.saturating_sub(1).max(1);
            }
            BossEffect::AmberAcorn => {
                // Flipped & shuffled AFTER `context.setting_blind` jokers (`state_events.lua`).
            }
            BossEffect::TheGoad
            | BossEffect::TheHead
            | BossEffect::TheClub
            | BossEffect::TheWindow
            | BossEffect::ThePlant
            | BossEffect::ThePsychic
            | BossEffect::TheWall
            | BossEffect::TheFlint
            | BossEffect::TheHook
            | BossEffect::TheOx
            | BossEffect::TheTooth
            | BossEffect::TheArm
            | BossEffect::TheSerpent
            | BossEffect::ThePillar
            | BossEffect::TheWheel
            | BossEffect::TheHouse
            | BossEffect::TheMark
            | BossEffect::VioletVessel
            | BossEffect::CeruleanBell
            | BossEffect::VerdantLeaf
            | BossEffect::CrimsonHeart => {}
        }

        self.refresh_all_card_debuffs();
        events.push(make_event(
            EventStage::BlindPrePlay,
            "boss_effect",
            format!("Boss active: {}", self.state.boss_blind.name),
        ));
    }

    /// Flip & shuffle Jokers for `Amber Acorn` after `context.setting_blind` (`Chicot`/`Dagger`/`Riff-raff`).
    pub(crate) fn apply_amber_acorn_post_setting_blind(&mut self) {
        if self.state.boss_blind_disabled
            || self.state.active_boss_effect != Some(BossEffect::AmberAcorn)
        {
            return;
        }
        for j in self.state.jokers.iter_mut() {
            j.face_down = true;
        }
        if self.state.jokers.len() > 1 {
            for _ in 0..3 {
                self.state.jokers.sort_by_key(|j| j.sort_id);
                self.lua_rng.pseudoshuffle(&mut self.state.jokers, "aajk");
            }
            self.reindex_jokers();
        }
    }

    /// Exact port of `Blind:stay_flipped(G.hand, card)` when drawing a card into hand.
    pub(crate) fn boss_should_flip_drawn_card(&mut self, card: &CardInstance) -> bool {
        if self.state.boss_blind_disabled {
            return false;
        }
        let Some(eff) = self.state.active_boss_effect else {
            return false;
        };
        let pareidolia = self.has_active_joker("j_pareidolia");
        match eff {
            BossEffect::TheWheel => {
                let p = self.lua_rng.pseudorandom("wheel");
                p < self.probabilities_normal() / 7.0
            }
            BossEffect::TheHouse => {
                self.state.hands_played_this_round == 0 && self.state.discards_used_this_round == 0
            }
            BossEffect::TheMark => card.is_face_with_pareidolia(pareidolia, true),
            BossEffect::TheFish => self.state.boss_prepped,
            _ => false,
        }
    }

    /// Exact port of `Blind:drawn_to_hand()` — handles `Cerulean Bell` & `Crimson Heart`.
    pub(crate) fn apply_boss_drawn_to_hand(&mut self, events: &mut Vec<Event>) {
        if !self.state.boss_blind_disabled {
            match self.state.active_boss_effect {
                Some(BossEffect::CeruleanBell) => {
                    let any_forced = self.state.available.iter().any(|c| c.forced_selection);
                    if !any_forced && !self.state.available.is_empty() {
                        self.state.selected_slots.clear();
                        // Sort order for pseudorandom_element on G.hand.cards (sort_id ascending)
                        let mut idxs: Vec<usize> = (0..self.state.available.len()).collect();
                        idxs.sort_by_key(|&i| self.state.available[i].sort_id);
                        let pick = self.lua_rng.pick_array_index(idxs.len(), "cerulean_bell");
                        let slot = idxs[pick];
                        self.state.available[slot].forced_selection = true;
                        self.state.selected_slots.insert(slot);
                        events.push(make_event(
                            EventStage::BlindPrePlay,
                            "boss_effect",
                            format!("Cerulean Bell forced slot {slot} selected"),
                        ));
                    }
                }
                Some(BossEffect::CrimsonHeart) if self.state.boss_prepped && !self.state.jokers.is_empty() => {
                    let n = self.state.jokers.len();
                    let mut eligible: Vec<usize> = (0..n)
                        .filter(|&i| !self.state.jokers[i].debuffed || n < 2)
                        .collect();
                    eligible.sort_by_key(|&i| self.state.jokers[i].sort_id);
                    for i in 0..n {
                        // Only clear Crimson Heart debuff (preserve expired perishable debuff!)
                        if self.state.jokers[i].perishable_tally != Some(0) {
                            self.set_joker_debuffed(i, false);
                        }
                    }
                    if !eligible.is_empty() {
                        let pick = self.lua_rng.pick_array_index(eligible.len(), "crimson_heart");
                        let target = eligible[pick];
                        self.set_joker_debuffed(target, true);
                        let name = self.state.jokers[target].name.clone();
                        events.push(make_event(
                            EventStage::BlindPrePlay,
                            "boss_effect",
                            format!("Crimson Heart disabled {name}"),
                        ));
                    }
                    self.refresh_all_card_debuffs();
                }
                _ => {}
            }
        }
        self.state.boss_prepped = false;
    }

    /// Exact port of `Blind:press_play()` — runs AFTER played cards leave `available`,
    /// BEFORE `evaluate_play` (so `The Hook` discards from remaining hand before held-in-hand!).
    pub(crate) fn apply_boss_press_play(&mut self, played_len: usize, events: &mut Vec<Event>) {
        if self.state.boss_blind_disabled {
            return;
        }
        let Some(eff) = self.state.active_boss_effect else {
            return;
        };
        match eff {
            BossEffect::TheHook => {
                let count = 2.min(self.state.available.len());
                let mut hook_discarded = Vec::new();
                for _ in 0..count {
                    if self.state.available.is_empty() {
                        break;
                    }
                    let mut idxs: Vec<usize> = (0..self.state.available.len()).collect();
                    idxs.sort_by_key(|&i| self.state.available[i].sort_id);
                    let pick = self.lua_rng.pick_array_index(idxs.len(), "hook");
                    let slot = idxs[pick];
                    let card = self.state.available.remove(slot);
                    hook_discarded.push(card);
                }
                if !hook_discarded.is_empty() {
                    // The Hook triggers `context.discard` (Ramen, Yorick, Castle, Mail, Hit the Road, Green, Faceless, Purple Seal)
                    // with `hook = true` (so Burnt Joker does NOT trigger!).
                    let removed_ids = self.trigger_jokers_on_discard(&hook_discarded, true, events);
                    for c in hook_discarded {
                        if !removed_ids.contains(&c.card_id) {
                            self.state.discarded.push(c);
                        }
                    }
                    self.state.boss_triggered = true;
                    events.push(make_event(
                        EventStage::OnPlayed,
                        "boss_effect_scoring",
                        format!("The Hook discarded {count} card(s)"),
                    ));
                }
            }
            BossEffect::CrimsonHeart => {
                if !self.state.jokers.is_empty() {
                    self.state.boss_triggered = true;
                    self.state.boss_prepped = true;
                }
            }
            BossEffect::TheFish => {
                self.state.boss_prepped = true;
            }
            BossEffect::TheTooth => {
                let penalty = played_len as i32;
                self.state.money -= penalty;
                self.state.boss_triggered = true;
                events.push(make_event(
                    EventStage::OnPlayed,
                    "boss_effect_scoring",
                    format!("The Tooth: lost ${penalty}"),
                ));
            }
            _ => {}
        }
    }

    /// Exact port of `Blind:debuff_hand(cards, poker_hands, handname, check)`.
    /// Returns `true` if the played hand is completely debuffed (scores 0!).
    pub(crate) fn apply_boss_debuff_hand(
        &mut self,
        played_len: usize,
        hand_idx: usize,
        check_only: bool,
        events: &mut Vec<Event>,
    ) -> bool {
        if self.state.boss_blind_disabled {
            return false;
        }
        let Some(eff) = self.state.active_boss_effect else {
            return false;
        };
        let hand_key = HAND_KEYS[hand_idx];
        let hand_name = HAND_NAMES[hand_idx];
        if !check_only {
            self.state.boss_triggered = false;
        }
        match eff {
            BossEffect::ThePsychic => {
                if played_len < 5 {
                    if !check_only {
                        self.state.boss_triggered = true;
                    }
                    return true;
                }
            }
            BossEffect::TheEye => {
                if self.state.boss_hand_types_played.contains(hand_key) {
                    if !check_only {
                        self.state.boss_triggered = true;
                    }
                    return true;
                }
                if !check_only {
                    self.state.boss_hand_types_played.insert(hand_key.to_string());
                }
            }
            BossEffect::TheMouth => {
                if let Some(ref only) = self.state.boss_forced_hand_type {
                    if only != hand_key {
                        if !check_only {
                            self.state.boss_triggered = true;
                        }
                        return true;
                    }
                } else if !check_only {
                    self.state.boss_forced_hand_type = Some(hand_key.to_string());
                }
            }
            BossEffect::TheArm => {
                let cur_lvl = self.state.hand_levels.get(hand_key).copied().unwrap_or(1);
                if cur_lvl > 1 && !check_only {
                    self.state.boss_triggered = true;
                    let new_lvl = self.bump_hand_level(hand_key, -1);
                    events.push(make_event(
                        EventStage::OnPlayed,
                        "boss_effect_scoring",
                        format!("The Arm decreased {hand_name} to Lv.{new_lvl}"),
                    ));
                }
            }
            BossEffect::TheOx => {
                if hand_name == self.state.most_played_poker_hand && !check_only {
                    self.state.boss_triggered = true;
                    self.state.money = 0;
                    events.push(make_event(
                        EventStage::OnPlayed,
                        "boss_effect_scoring",
                        format!("The Ox set money to $0 ({hand_name})"),
                    ));
                }
            }
            _ => {}
        }
        false
    }

    /// Exact port of `Blind:modify_hand` (`The Flint`).
    #[inline]
    pub(crate) fn boss_modify_hand_values(&mut self, chips: f64, mult: f64) -> (f64, f64, bool) {
        if !self.state.boss_blind_disabled && self.state.active_boss_effect == Some(BossEffect::TheFlint) {
            self.state.boss_triggered = true;
            let new_m = (mult * 0.5 + 0.5).floor().max(1.0);
            let new_c = (chips * 0.5 + 0.5).floor().max(0.0);
            return (new_c, new_m, true);
        }
        (chips, mult, false)
    }

    /// Exact port of `Blind:disable()` (called by Chicot, Luchador, and selling a Joker on Verdant Leaf).
    pub(crate) fn disable_active_boss(&mut self, events: &mut Vec<Event>) {
        if self.state.boss_blind_disabled {
            return;
        }
        let Some(eff) = self.state.active_boss_effect else {
            return;
        };
        self.state.boss_blind_disabled = true;
        let nj = self.state.jokers.len();
        for i in 0..nj {
            self.state.jokers[i].face_down = false;
            if self.state.jokers[i].perishable_tally != Some(0) {
                self.set_joker_debuffed(i, false);
            }
        }
        match eff {
            BossEffect::TheWater => {
                self.state.discards += self.state.boss_discards_sub;
                self.state.boss_discards_sub = 0;
            }
            BossEffect::TheNeedle => {
                self.state.plays += self.state.boss_hands_sub;
                self.state.boss_hands_sub = 0;
            }
            BossEffect::TheWheel | BossEffect::TheHouse | BossEffect::TheMark | BossEffect::TheFish => {
                for c in self.state.available.iter_mut() {
                    c.face_down = false;
                }
            }
            BossEffect::CeruleanBell => {
                for c in self.state.available.iter_mut() {
                    c.forced_selection = false;
                }
            }
            BossEffect::TheManacle => {
                if self.state.boss_manacle_hand_size_reduced {
                    self.state.boss_manacle_hand_size_reduced = false;
                    self.state.hand_size += 1;
                    self.draw_cards_to_hand(1);
                }
            }
            _ => {}
        }
        self.refresh_all_card_debuffs();
        events.push(make_event(
            EventStage::BlindPrePlay,
            "boss_disabled",
            format!("Disabled {}", self.state.boss_blind.name),
        ));
        // Vanilla `blind.lua:397-406`: disabling The Wall / Violet Vessel mid-blind lowers
        // required score immediately and clears the blind if current score now suffices.
        if self.state.phase == Phase::Blind
            && !self.state.over
            && matches!(eff, BossEffect::TheWall | BossEffect::VioletVessel)
            && self.state.score_f64 >= self.required_score_f64()
        {
            let mut tr = TransitionTrace::default();
            self.finish_blind_cleared(false, events, &mut tr);
        }
    }

    /// Exact port of `Blind:defeat()` cleanup at round end.
    pub(crate) fn clear_boss_on_round_end(&mut self) {
        if self.state.boss_manacle_hand_size_reduced && !self.state.boss_blind_disabled {
            self.state.hand_size += 1;
        }
        self.state.boss_manacle_hand_size_reduced = false;
        self.state.boss_blind_disabled = false;
        self.state.active_boss_effect = None;
        self.state.boss_hand_types_played.clear();
        self.state.boss_forced_hand_type = None;
        self.state.boss_prepped = false;
        self.state.boss_triggered = false;
        self.state.boss_discards_sub = 0;
        self.state.boss_hands_sub = 0;
        let nj = self.state.jokers.len();
        for i in 0..nj {
            self.state.jokers[i].face_down = false;
            if self.state.jokers[i].perishable_tally != Some(0) {
                self.set_joker_debuffed(i, false);
            }
        }
        for c in self.state.master_deck.iter_mut() {
            c.debuffed = false;
            c.face_down = false;
            c.forced_selection = false;
        }
        for c in self.state.available.iter_mut() {
            c.debuffed = false;
            c.face_down = false;
            c.forced_selection = false;
        }
        self.state.debuffed_cards.clear();
    }
}
