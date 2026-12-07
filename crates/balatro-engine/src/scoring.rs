//! Exact vanilla Balatro 1.0.1o `evaluate_play` scoring pipeline
//! (`vendor/balatro/steam-local/extracted/functions/state_events.lua`).
//!
//! Order of execution:
//! 1. `get_poker_hand_info` + `Splash` / `Stone Card` scoring-hand assembly.
//! 2. `press_play` (`The Hook` discards 2 cards from remaining hand, `The Tooth` -$1/card).
//! 3. Increment `hands[text].played` & `played_this_round`, mark `visible`, update `most_played_poker_hand`.
//! 4. `blind:debuff_hand` (`The Psychic`, `The Eye`, `The Mouth`, `The Arm` -1 level, `The Ox` $0).
//!    - If debuffed: trigger `Matador`, hand scores 0!
//! 5. Fetch base `chips` & `mult` from `hands[text]` (as `f64` — zero `i32` overflow!).
//! 6. `context.before` Jokers left-to-right (Spare Trousers, Space Joker, Square, Runner,
//!    Midas Mask, Vampire, To Do List, DNA, Ride the Bus, Obelisk, Green Joker).
//! 7. `blind:modify_hand` (`The Flint` halves starting chips & mult, rounding half-up).
//! 8. Per-scoring-card pass (left-to-right, `1 + red_seal + repetition_jokers` passes):
//!    - Base chips (`card.chip_value() + card.perma_bonus`)
//!    - Card enhancement (`Bonus +30c`, `Mult +4m`, `Glass X2m`, `Stone +50c`, `Lucky 1/5 +20m & 1/15 +$20`)
//!    - Card edition (`Foil +50c`, `Holo +10m`, `Polychrome X1.5m`)
//!    - Gold Seal (`+$3`)
//!    - `context.individual` (`G.play`) Jokers left-to-right (with Blueprint/Brainstorm!)
//! 9. Held-in-hand pass (left-to-right, `1 + red_seal + Mime` passes):
//!    - Steel Card (`X1.5m`)
//!    - `context.individual` (`G.hand`) Jokers left-to-right (`Shoot the Moon`, `Baron`, `Reserved Parking`, `Raised Fist` 2× lowest!)
//! 10. Joker pass (left-to-right, **ONCE per Joker**!):
//!    - Joker edition `Foil` (+50c) / `Holo` (+10m)
//!    - `context.joker_main` (`+chips`, `+mult`, `*xmult` applied **in exact left-to-right order**!)
//!    - `context.other_joker` (`Baseball Card` `X1.5m` per Uncommon Joker!)
//!    - Joker edition `Polychrome` (`X1.5m`)
//! 11. Held `Observatory` Planet cards (`X1.5m` each if matching `scoring_name`).
//! 12. `Plasma Deck` balance: `avg = floor((chips + mult) / 2); chips = avg; mult = avg`.
//! 13. `hand_score = (chips * mult).floor()`; add to `state.score_f64`.
//! 14. `context.after` Jokers (`Ice Cream` -5 chips, `Seltzer` -1 use).
//! 15. `context.destroying_card` (`Sixth Sense`) & Glass Card 1/4 shatter (`Canio`, `Glass Joker`).
//! 16. Mark played cards `played_this_ante = true` (for `The Pillar`).

use crate::hand_eval::evaluate_hand;
use crate::jokers::resolve_copy_target;
use crate::pools::{make_consumable_instance, poll_consumable_key};
use crate::types::{
    f64_to_i32_sat, make_event, BlindProgress, CardInstance, Event, EventStage,
    JokerResolutionTrace, Phase, Suit, TransitionTrace, HAND_KEYS, HAND_NAMES,
};
use crate::Engine;

impl Engine {
    /// Count per-card scoring retriggers (`Red Seal` + `Sock and Buskin`, `Hanging Chad` (+2!),
    /// `Dusk`, `Seltzer`, `Hack`, including `Blueprint` / `Brainstorm` copies!).
    pub(crate) fn card_play_retriggers(
        &self,
        card: &CardInstance,
        is_first_scoring: bool,
        hands_left_after_play: i32,
        pareidolia: bool,
    ) -> usize {
        if card.debuffed {
            return 0;
        }
        let mut reps = usize::from(card.seal.as_deref() == Some("Red"));
        let rid = card.effective_rank_id();
        let is_face = card.is_face_with_pareidolia(pareidolia, false);
        for slot in 0..self.state.jokers.len() {
            let Some((target, _)) =
                resolve_copy_target(&self.state.jokers, slot, |id| self.is_joker_blueprint_compat(id))
            else {
                continue;
            };
            match self.state.jokers[target].joker_id.as_str() {
                "j_sock_and_buskin" if is_face => reps += 1,
                "j_hanging_chad" if is_first_scoring => reps += 2, // 1.0.1o vanilla = 2 retriggers!
                "j_dusk" if hands_left_after_play == 0 => reps += 1,
                "j_selzer" => reps += 1,
                "j_hack" if matches!(rid, 2 | 3 | 4 | 5) => reps += 1,
                _ => {}
            }
        }
        reps
    }

    /// Execute full vanilla `play_selected` (`G.FUNCS.play_cards_from_highlighted` + `evaluate_play`).
    pub(crate) fn execute_play_selected(&mut self, trace: &mut TransitionTrace) -> Vec<Event> {
        let mut events = Vec::new();
        if self.state.available.is_empty() || self.state.plays <= 0 {
            return events;
        }

        // Extract selected cards in left-to-right hand order (fallback: slot 0 if none selected).
        let mut chosen_slots: Vec<usize> = self
            .state
            .selected_slots
            .iter()
            .copied()
            .filter(|&s| s < self.state.available.len())
            .take(5)
            .collect();
        chosen_slots.sort_unstable();
        let cerulean_fpos = if !self.state.boss_blind_disabled
            && self.state.active_boss_effect == Some(crate::types::BossEffect::CeruleanBell)
        {
            self.state.available.iter().position(|c| c.forced_selection)
        } else {
            None
        };
        if chosen_slots.is_empty() {
            chosen_slots.push(cerulean_fpos.unwrap_or(0));
        }
        // Cerulean Bell safety: ensure forced card is included if somehow cleared
        if let Some(fpos) = cerulean_fpos {
            if !chosen_slots.contains(&fpos) {
                if chosen_slots.len() >= 5 {
                    chosen_slots.pop();
                }
                chosen_slots.push(fpos);
                chosen_slots.sort_unstable();
            }
        }

        let mut played = Vec::with_capacity(chosen_slots.len());
        let mut remaining_hand = Vec::with_capacity(self.state.available.len());
        for (i, mut c) in self.state.available.drain(..).enumerate() {
            if chosen_slots.contains(&i) {
                c.forced_selection = false;
                c.face_down = false;
                played.push(c);
            } else {
                remaining_hand.push(c);
            }
        }
        self.state.available = remaining_hand;
        self.state.selected_slots.clear();

        // Decrement `hands_left` BEFORE scoring (matches vanilla `ease_hands_played(-1)` in `play_cards_from_highlighted`,
        // so Dusk & Acrobat check `hands_left == 0` on the final hand!).
        self.state.plays -= 1;
        let hands_left_after = self.state.plays;

        // `Blind:press_play()` runs BEFORE `evaluate_play` (The Hook discards 2 cards from `available`, The Tooth -$1/card).
        self.apply_boss_press_play(played.len(), &mut events);

        // Classify hand & scoring cards
        let flags = self.hand_eval_flags();
        let eval = evaluate_hand(&played, &flags);
        let hand_idx = eval.top_hand;
        let hand_key = HAND_KEYS[hand_idx];
        let hand_name = HAND_NAMES[hand_idx];

        // Track played counts (before `debuff_hand` & `before` jokers; `total_hands_played` increments AFTER scoring per `state_events.lua:512,523`!)
        self.state.last_hand_played = Some(hand_key.to_string());
        self.record_hand_played(hand_key);
        let (played_total_for_hand, played_this_round_for_hand) = self
            .state
            .hand_stats
            .get(hand_name)
            .map(|s| (s.played, s.played_this_round))
            .unwrap_or((1, 1));
        events.push(make_event(
            EventStage::OnPlayed,
            "hand_played",
            format!("Played {hand_name}"),
        ));
        trace.add_transient("HAND_PLAYED");
        trace.retrigger_supported = true;

        // Build aggregate Joker traces (1 per owned Joker for audit compatibility)
        let mut joker_traces: Vec<JokerResolutionTrace> = self
            .state
            .jokers
            .iter()
            .enumerate()
            .map(|(i, j)| JokerResolutionTrace {
                order: i,
                joker_id: j.joker_id.clone(),
                joker_name: j.name.clone(),
                slot_index: j.slot_index,
                stage: j.activation_class.clone(),
                supported: true,
                matched: false,
                retrigger_count: 0,
                effect_key: Some(j.joker_id.clone()),
                summary: format!("{} evaluated", j.name),
            })
            .collect();

        // Check `Blind:debuff_hand` (Psychic / Eye / Mouth / Arm / Ox)
        let hand_debuffed = self.apply_boss_debuff_hand(played.len(), hand_idx, false, &mut events);
        // Capture pre-scoring money (post-Tooth & post-Ox, before deferred scoring dollars) for Vagabond.
        let pre_scoring_money = self.state.money;

        let gained_f64: f64;
        let mut glass_shattered_ids: Vec<u32> = Vec::new();
        let mut sixth_sense_destroy_id: Option<u32> = None;

        if hand_debuffed {
            // Matador still triggers on debuffed hand!
            if self.state.boss_triggered {
                let matadors = self.count_effective_joker("j_matador") as i32;
                if matadors > 0 {
                    self.state.money += matadors * 8;
                }
            }
            trace.final_chips = Some(0.0);
            trace.final_mult = Some(0.0);
            trace.hand_score = Some(0.0);
            self.state.last_final_chips = 0.0;
            self.state.last_final_mult = 0.0;
            gained_f64 = 0.0;
            events.push(make_event(
                EventStage::JokerPostScore,
                "hand_debuffed",
                format!("{hand_name} debuffed by boss — scored 0"),
            ));
        } else {
            let probs = self.probabilities_normal();
            let pareidolia = self.has_active_joker("j_pareidolia");
            let smeared = self.has_active_joker("j_smeared");

            // `context.before` Jokers (left-to-right, WITH Blueprint/Brainstorm support!)
            let n_jokers = self.state.jokers.len();
            for slot in 0..n_jokers {
                let Some((target, is_bp)) = resolve_copy_target(&self.state.jokers, slot, |id| {
                    self.is_joker_blueprint_compat(id)
                }) else {
                    continue;
                };
                let jid = self.state.jokers[target].joker_id.clone();
                match jid.as_str() {
                    "j_trousers" if !is_bp && (eval.contains(2) || eval.contains(6)) => {
                        let m = self.state.jokers[target]
                            .runtime_state
                            .entry("mult".into())
                            .or_insert(0.0);
                        *m += 2.0;
                        joker_traces[slot].matched = true;
                    }
                    "j_space" => {
                        let r = self.lua_rng.pseudorandom("space");
                        trace.add_rng_call("space", format!("{r:.6}"), vec![]);
                        if r < probs / 4.0 {
                            let new_lvl = self.bump_hand_level(hand_key, 1);
                            joker_traces[slot].matched = true;
                            events.push(make_event(
                                EventStage::OnPlayed,
                                "hand_leveled_up",
                                format!("Space Joker leveled {hand_name} to Lv.{new_lvl}"),
                            ));
                        }
                    }
                    "j_square" if !is_bp && played.len() == 4 => {
                        let c = self.state.jokers[target]
                            .runtime_state
                            .entry("chips".into())
                            .or_insert(0.0);
                        *c += 4.0;
                        joker_traces[slot].matched = true;
                    }
                    "j_runner" if !is_bp && eval.contains(4) => {
                        let c = self.state.jokers[target]
                            .runtime_state
                            .entry("chips".into())
                            .or_insert(0.0);
                        *c += 15.0;
                        joker_traces[slot].matched = true;
                    }
                    "j_midas_mask" if !is_bp => {
                        let mut changed = Vec::new();
                        for &si in &eval.scoring_indices {
                            if played[si].is_face_with_pareidolia(pareidolia, false) {
                                played[si].enhancement = Some("m_gold".to_string());
                                played[si].debuffed = self.is_card_debuffed(&played[si]);
                                changed.push(played[si].card_id);
                            }
                        }
                        for cid in &changed {
                            for mc in self.state.master_deck.iter_mut() {
                                if mc.card_id == *cid {
                                    mc.enhancement = Some("m_gold".to_string());
                                }
                            }
                            joker_traces[slot].matched = true;
                        }
                        if !changed.is_empty() {
                            self.refresh_all_card_debuffs();
                        }
                    }
                    "j_vampire" if !is_bp => {
                        let mut stripped = 0_usize;
                        for &si in &eval.scoring_indices {
                            if played[si].enhancement.is_some() && !played[si].debuffed {
                                let cid = played[si].card_id;
                                played[si].enhancement = None;
                                played[si].debuffed = self.is_card_debuffed(&played[si]);
                                for mc in self.state.master_deck.iter_mut() {
                                    if mc.card_id == cid {
                                        mc.enhancement = None;
                                    }
                                }
                                stripped += 1;
                            }
                        }
                        if stripped > 0 {
                            self.refresh_all_card_debuffs();
                            let xm = self.state.jokers[target]
                                .runtime_state
                                .entry("x_mult".into())
                                .or_insert(1.0);
                            *xm += 0.1 * (stripped as f64);
                            joker_traces[slot].matched = true;
                        }
                    }
                    "j_todo_list" => {
                        if self.todo_target_for_joker(&self.state.jokers[target]) == Some(hand_key) {
                            self.state.money += 4;
                            joker_traces[slot].matched = true;
                        }
                    }
                    "j_dna" if self.state.hands_played_this_round == 0 && played.len() == 1 => {
                        let mut cp = played[0].clone();
                        let nid = self.alloc_card_id();
                        cp.card_id = nid;
                        cp.sort_id = nid;
                        self.add_playing_cards_to_deck(vec![cp], true);
                        joker_traces[slot].matched = true;
                    }
                    "j_ride_the_bus" if !is_bp => {
                        let any_face = eval
                            .scoring_indices
                            .iter()
                            .any(|&si| played[si].is_face_with_pareidolia(pareidolia, false));
                        let m = self.state.jokers[target]
                            .runtime_state
                            .entry("mult".into())
                            .or_insert(0.0);
                        if any_face {
                            *m = 0.0;
                        } else {
                            *m += 1.0;
                        }
                        joker_traces[slot].matched = true;
                    }
                    "j_obelisk" if !is_bp => {
                        // Reset if `hand_name` is now strictly the most played (no other visible hand has `played >= cur`)
                        // Note: in vanilla `Obelisk` checks AFTER `hands[text].played` was incremented!
                        let cur_p = played_total_for_hand;
                        let other_ge = self
                            .state
                            .hand_stats
                            .iter()
                            .any(|(nm, st)| nm != hand_name && st.visible && st.played >= cur_p);
                        let xm = self.state.jokers[target]
                            .runtime_state
                            .entry("x_mult".into())
                            .or_insert(1.0);
                        if !other_ge {
                            *xm = 1.0;
                        } else {
                            *xm += 0.2;
                        }
                        joker_traces[slot].matched = true;
                    }
                    "j_green_joker" if !is_bp => {
                        let m = self.state.jokers[target]
                            .runtime_state
                            .entry("mult".into())
                            .or_insert(0.0);
                        *m += 1.0;
                        joker_traces[slot].matched = true;
                    }
                    _ => {}
                }
            }

            // Fetch base hand chips & mult (AFTER The Arm & Space Joker!)
            let (mut chips, mut mult) = self
                .state
                .hand_stats
                .get(hand_name)
                .map(|s| (s.chips as f64, s.mult as f64))
                .unwrap_or((5.0, 1.0));

            // `Blind:modify_hand` (The Flint)
            let (mc, mm, flint_hit) = self.boss_modify_hand_values(chips, mult);
            chips = mc;
            mult = mm;
            if flint_hit {
                events.push(make_event(
                    EventStage::OnPlayed,
                    "boss_effect_scoring",
                    format!("The Flint halved base to {chips} x {mult}"),
                ));
            }

            // Identify first scoring face card (for Photograph)
            let first_face_card_id: Option<u32> = eval
                .scoring_indices
                .iter()
                .map(|&si| &played[si])
                .find(|c| c.is_face_with_pareidolia(pareidolia, false))
                .map(|c| c.card_id);

            let first_scoring_card_id: Option<u32> =
                eval.scoring_indices.first().map(|&si| played[si].card_id);

            // --- Per-scoring-card pass (left-to-right, with retriggers!) ---
            let scoring_indices = eval.scoring_indices.clone();
            for &si in &scoring_indices {
                if played[si].debuffed {
                    // Vanilla `state_events.lua:655-656`: debuffed scoring card sets `boss_triggered` for Matador!
                    self.state.boss_triggered = true;
                    events.push(make_event(
                        EventStage::CardScored,
                        "card_debuffed",
                        format!("Card {} debuffed", played[si].key()),
                    ));
                    continue;
                }
                let is_first_scoring = Some(played[si].card_id) == first_scoring_card_id;
                let reps = self.card_play_retriggers(
                    &played[si],
                    is_first_scoring,
                    hands_left_after,
                    pareidolia,
                );
                let passes = 1 + reps;

                for _pass in 0..passes {
                    let card_id = played[si].card_id;
                    let card_rid = played[si].effective_rank_id();
                    let is_face = played[si].is_face_with_pareidolia(pareidolia, false);

                    // a. Base card chips + Hiker perma_bonus
                    chips += (played[si].chip_value() + played[si].perma_bonus) as f64;

                    // b. Card Enhancement
                    let mut lucky_triggered = false;
                    match played[si].enhancement.as_deref() {
                        Some("m_bonus") => chips += 30.0,
                        Some("m_mult") => mult += 4.0,
                        Some("m_glass") => mult *= 2.0,
                        Some("m_stone") => chips += 50.0,
                        Some("m_lucky") => {
                            if self.lua_rng.pseudorandom("lucky_mult") < probs / 5.0 {
                                mult += 20.0;
                                lucky_triggered = true;
                            }
                            if self.lua_rng.pseudorandom("lucky_money") < probs / 15.0 {
                                self.state.money += 20;
                                lucky_triggered = true;
                            }
                        }
                        _ => {}
                    }

                    // c. Card Edition
                    match played[si].edition.as_deref() {
                        Some("e_foil") => chips += 50.0,
                        Some("e_holo") => mult += 10.0,
                        Some("e_polychrome") => mult *= 1.5,
                        _ => {}
                    }

                    // d. Gold Seal (+$3 when card is scored!)
                    if played[si].seal.as_deref() == Some("Gold") {
                        self.state.money += 3;
                    }

                    // e. `context.individual` (`G.play`) Jokers left-to-right (with Blueprint/Brainstorm!)
                    for slot in 0..self.state.jokers.len() {
                        let Some((target, is_bp)) =
                            resolve_copy_target(&self.state.jokers, slot, |id| {
                                self.is_joker_blueprint_compat(id)
                            })
                        else {
                            continue;
                        };
                        let jid = self.state.jokers[target].joker_id.clone();
                        match jid.as_str() {
                            "j_hiker" => {
                                played[si].perma_bonus += 5;
                                for mc in self.state.master_deck.iter_mut() {
                                    if mc.card_id == card_id {
                                        mc.perma_bonus += 5;
                                    }
                                }
                                joker_traces[slot].matched = true;
                            }
                            "j_lucky_cat" if lucky_triggered && !is_bp => {
                                let xm = self.state.jokers[target]
                                    .runtime_state
                                    .entry("x_mult".into())
                                    .or_insert(1.0);
                                *xm += 0.25;
                                joker_traces[slot].matched = true;
                            }
                            "j_wee" if card_rid == 2 && !is_bp => {
                                let c = self.state.jokers[target]
                                    .runtime_state
                                    .entry("chips".into())
                                    .or_insert(0.0);
                                *c += 8.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_photograph" if Some(card_id) == first_face_card_id => {
                                mult *= 2.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_8_ball"
                                if card_rid == 8
                                    && self.state.consumables.len()
                                        < self.effective_consumable_slot_limit() =>
                            {
                                if self.lua_rng.pseudorandom("8ball") < probs / 4.0 {
                                    let q = self.pool_query();
                                    let cid = poll_consumable_key(
                                        &self.pools,
                                        &mut self.lua_rng,
                                        &q,
                                        "Tarot",
                                        "8ba",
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
                                    }
                                    joker_traces[slot].matched = true;
                                }
                            }
                            "j_idol"
                                if card_rid == self.state.idol_rank.vanilla_id()
                                    && played[si].matches_suit(
                                        self.state.idol_suit,
                                        smeared,
                                        false,
                                        false,
                                    ) =>
                            {
                                mult *= 2.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_scary_face" if is_face => {
                                chips += 30.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_smiley" if is_face => {
                                mult += 5.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_ticket" if played[si].enhancement.as_deref() == Some("m_gold") => {
                                self.state.money += 4;
                                joker_traces[slot].matched = true;
                            }
                            "j_scholar" if card_rid == 14 => {
                                chips += 20.0;
                                mult += 4.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_walkie_talkie" if card_rid == 10 || card_rid == 4 => {
                                chips += 10.0;
                                mult += 4.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_business" if is_face => {
                                if self.lua_rng.pseudorandom("business") < probs / 2.0 {
                                    self.state.money += 2;
                                    joker_traces[slot].matched = true;
                                }
                            }
                            "j_fibonacci" if matches!(card_rid, 2 | 3 | 5 | 8 | 14) => {
                                mult += 8.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_even_steven" if matches!(card_rid, 2 | 4 | 6 | 8 | 10) => {
                                mult += 4.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_odd_todd" if matches!(card_rid, 3 | 5 | 7 | 9 | 14) => {
                                chips += 31.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_greedy_joker"
                                if played[si].matches_suit(Suit::Diamonds, smeared, false, false) =>
                            {
                                mult += 3.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_lusty_joker"
                                if played[si].matches_suit(Suit::Hearts, smeared, false, false) =>
                            {
                                mult += 3.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_wrathful_joker"
                                if played[si].matches_suit(Suit::Spades, smeared, false, false) =>
                            {
                                mult += 3.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_gluttenous_joker"
                                if played[si].matches_suit(Suit::Clubs, smeared, false, false) =>
                            {
                                mult += 3.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_rough_gem"
                                if played[si].matches_suit(Suit::Diamonds, smeared, false, false) =>
                            {
                                self.state.money += 1;
                                joker_traces[slot].matched = true;
                            }
                            "j_onyx_agate"
                                if played[si].matches_suit(Suit::Clubs, smeared, false, false) =>
                            {
                                mult += 7.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_arrowhead"
                                if played[si].matches_suit(Suit::Spades, smeared, false, false) =>
                            {
                                chips += 50.0;
                                joker_traces[slot].matched = true;
                            }
                            "j_bloodstone"
                                if played[si].matches_suit(Suit::Hearts, smeared, false, false) =>
                            {
                                if self.lua_rng.pseudorandom("bloodstone") < probs / 2.0 {
                                    mult *= 1.5;
                                    joker_traces[slot].matched = true;
                                }
                            }
                            "j_ancient"
                                if played[si].matches_suit(
                                    self.state.ancient_suit,
                                    smeared,
                                    false,
                                    false,
                                ) =>
                            {
                                mult *= 1.5;
                                joker_traces[slot].matched = true;
                            }
                            "j_triboulet" if card_rid == 12 || card_rid == 13 => {
                                mult *= 2.0;
                                joker_traces[slot].matched = true;
                            }
                            _ => {}
                        }
                    }
                }

                // Glass card destruction roll: once per scored Glass card (matches vanilla `state_events.lua`: `pseudorandom('glass') < normal/4`)
                if played[si].enhancement.as_deref() == Some("m_glass")
                    && self.lua_rng.pseudorandom("glass") < probs / 4.0
                {
                    glass_shattered_ids.push(played[si].card_id);
                }
            }

            // --- Held-in-hand pass (left-to-right, `1 + red_seal + Mime` passes) ---
            let mime_reps = self.count_effective_joker("j_mime");
            // Raised Fist selects the RIGHTMOST card tied for lowest rank (`temp_ID >= id` in `card.lua:3324`)!
            let raised_fist_card_id: Option<u32> = {
                let mut best_id = 15_i32;
                let mut chosen = None;
                for c in &self.state.available {
                    if !c.is_stone() && c.rank.vanilla_id() <= best_id {
                        best_id = c.rank.vanilla_id();
                        chosen = Some(c.card_id);
                    }
                }
                chosen
            };
            let held_snapshot: Vec<CardInstance> = self.state.available.clone();
            for hc in &held_snapshot {
                let red = usize::from(!hc.debuffed && hc.seal.as_deref() == Some("Red"));
                let passes = 1 + red + mime_reps;
                for pass in 0..passes {
                    let mut pass_triggered = false;
                    if !hc.debuffed && hc.enhancement.as_deref() == Some("m_steel") {
                        mult *= 1.5;
                        pass_triggered = true;
                    }
                    let hrid = hc.effective_rank_id();
                    let h_face = hc.is_face_with_pareidolia(pareidolia, false);
                    for slot in 0..self.state.jokers.len() {
                        let Some((target, _)) =
                            resolve_copy_target(&self.state.jokers, slot, |id| {
                                self.is_joker_blueprint_compat(id)
                            })
                        else {
                            continue;
                        };
                        match self.state.jokers[target].joker_id.as_str() {
                            "j_shoot_the_moon" if !hc.debuffed && hrid == 12 => {
                                mult += 13.0;
                                pass_triggered = true;
                                joker_traces[slot].matched = true;
                            }
                            "j_baron" if !hc.debuffed && hrid == 13 => {
                                mult *= 1.5;
                                pass_triggered = true;
                                joker_traces[slot].matched = true;
                            }
                            "j_reserved_parking" if !hc.debuffed && h_face => {
                                if self.lua_rng.pseudorandom("parking") < probs / 2.0 {
                                    self.state.money += 1;
                                    pass_triggered = true;
                                    joker_traces[slot].matched = true;
                                }
                            }
                            "j_raised_fist"
                                if !hc.debuffed && Some(hc.card_id) == raised_fist_card_id =>
                            {
                                mult += (2 * hc.chip_value()) as f64; // Exact vanilla 2× nominal!
                                pass_triggered = true;
                                joker_traces[slot].matched = true;
                            }
                            _ => {}
                        }
                    }
                    // Vanilla `state_events.lua`: Mime/Red Seal do not retrigger a held card whose pass 1 produced zero effects.
                    if pass == 0 && !pass_triggered {
                        break;
                    }
                }
            }

            // --- Joker pass: ONCE per Joker, exact left-to-right order! ---
            let baseball_count = self.count_effective_joker("j_baseball");
            let deck_len = self.state.deck.len();
            let full_deck_len = self.state.master_deck.len();
            let n_j = self.state.jokers.len();
            for slot in 0..n_j {
                let own_debuffed = self.state.jokers[slot].debuffed;
                let own_edition = self.state.jokers[slot].edition.clone();
                let own_rarity = self.state.jokers[slot].rarity;
                let own_id = self.state.jokers[slot].joker_id.clone();

                if !own_debuffed {
                    // 1. Foil (+50 chips) & Holographic (+10 mult) fire BEFORE the joker's own effect
                    match own_edition.as_deref() {
                        Some("e_foil") => chips += 50.0,
                        Some("e_holo") => mult += 10.0,
                        _ => {}
                    }

                    // 2. Joker's own `joker_main` (following Blueprint / Brainstorm!)
                    if let Some((target, is_bp)) =
                        resolve_copy_target(&self.state.jokers, slot, |id| {
                            self.is_joker_blueprint_compat(id)
                        })
                    {
                        let target_joker = self.state.jokers[target].clone();
                        let misprint_val = if target_joker.joker_id == "j_misprint" {
                            Some(self.lua_rng.pseudorandom_range("misprint", 0, 23) as f64)
                        } else {
                            None
                        };
                        let scoring_refs: Vec<&CardInstance> =
                            eval.scoring_indices.iter().map(|&i| &played[i]).collect();
                        let held_refs: Vec<&CardInstance> = self.state.available.iter().collect();
                        let j_limit = self.effective_joker_slot_limit();
                        let (dc, dm, xm, dd, spawn) = self.compute_joker_main_effect(
                            &target_joker,
                            is_bp,
                            &self.state.jokers,
                            j_limit,
                            smeared,
                            self.state.discards,
                            None,
                            None,
                            eval.contained_mask,
                            played.len(),
                            &scoring_refs,
                            &held_refs,
                            self.state.money,
                            pre_scoring_money,
                            hands_left_after,
                            deck_len,
                            full_deck_len,
                            misprint_val,
                            played_total_for_hand,
                            played_this_round_for_hand,
                        );
                        if dc != 0.0 || dm != 0.0 || xm != 1.0 || dd != 0 || spawn.is_some() {
                            joker_traces[slot].matched = true;
                        }
                        chips += dc;
                        mult += dm;
                        mult *= xm;
                        self.state.money += dd;

                        if let Some(sp_tag) = spawn {
                            if self.state.consumables.len() < self.effective_consumable_slot_limit()
                            {
                                let (set, append) = match sp_tag {
                                    "Tarot_vag" => ("Tarot", "vag"),
                                    "Tarot_sup" => ("Tarot", "sup"),
                                    _ => ("Spectral", "sea"),
                                };
                                let q = self.pool_query();
                                let cid = poll_consumable_key(
                                    &self.pools,
                                    &mut self.lua_rng,
                                    &q,
                                    set,
                                    append,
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
                                }
                            }
                        }
                    }

                    // 3. Polychrome (X1.5 mult) fires AFTER the joker's own effect
                    if own_edition.as_deref() == Some("e_polychrome") {
                        mult *= 1.5;
                    }
                }

                // 4. `context.other_joker`: Baseball Card gives X1.5 for every Uncommon Joker (even if debuffed!)
                if own_rarity == 2 && own_id != "j_baseball" && baseball_count > 0 {
                    for _ in 0..baseball_count {
                        mult *= 1.5;
                    }
                }
            }

            // --- Observatory voucher: held Planet cards matching played hand give X1.5 mult ---
            if self.state.owned_vouchers.iter().any(|v| v == "v_observatory") {
                for c in &self.state.consumables {
                    if c.set == "Planet"
                        && c.config.get("hand_type").and_then(|v| v.as_str()) == Some(hand_name)
                    {
                        mult *= 1.5;
                    }
                }
            }

            // --- Plasma Deck: balance chips and mult ---
            if self.config.deck_key == "plasma" {
                let tot = chips + mult;
                let half = (tot / 2.0).floor();
                chips = half;
                mult = half;
            }

            chips = chips.max(0.0);
            mult = mult.max(1.0);
            gained_f64 = (chips * mult).floor();

            trace.final_chips = Some(chips);
            trace.final_mult = Some(mult);
            trace.hand_score = Some(gained_f64);
            self.state.last_final_chips = chips;
            self.state.last_final_mult = mult;

            events.push(make_event(
                EventStage::CardScored,
                "base_score",
                format!("Final {chips} chips x {mult} mult = {gained_f64}"),
            ));

            // --- `context.destroying_card`: Sixth Sense (single 6 on first hand of round) ---
            if self.state.hands_played_this_round == 0
                && played.len() == 1
                && played[0].effective_rank_id() == 6
                && self.has_active_joker("j_sixth_sense")
            {
                sixth_sense_destroy_id = Some(played[0].card_id);
                if self.state.consumables.len() < self.effective_consumable_slot_limit() {
                    let q = self.pool_query();
                    let cid = poll_consumable_key(
                        &self.pools,
                        &mut self.lua_rng,
                        &q,
                        "Spectral",
                        "sixth",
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
                    }
                }
            }
        }

        // --- `context.after`: Ice Cream & Seltzer decay (runs EVEN on debuffed hands!) ---
        let mut eaten_sids: Vec<(u32, String)> = Vec::new();
        for j in self.state.jokers.iter_mut() {
            if j.debuffed {
                continue;
            }
            if j.joker_id == "j_ice_cream" {
                let c = j.runtime_state.get("chips").copied().unwrap_or(100.0);
                if c - 5.0 <= 0.0 {
                    eaten_sids.push((j.sort_id, "Ice Cream melted".into()));
                } else {
                    j.runtime_state.insert("chips".into(), c - 5.0);
                }
            } else if j.joker_id == "j_selzer" {
                let u = j.remaining_uses.unwrap_or(10);
                if u <= 1 {
                    j.remaining_uses = Some(0);
                    eaten_sids.push((j.sort_id, "Seltzer ran out".into()));
                } else {
                    j.remaining_uses = Some(u - 1);
                    j.runtime_state.insert("uses".into(), (u - 1) as f64);
                }
            }
        }
        for (sid, msg) in eaten_sids {
            if let Some(pos) = self.state.jokers.iter().position(|j| j.sort_id == sid) {
                self.remove_owned_joker(pos);
                events.push(make_event(EventStage::EndOfHand, "joker_destroyed", msg));
            }
        }

        trace.joker_resolution = joker_traces;

        // Apply score & hand counters (`total_hands_played` incremented AFTER scoring per `state_events.lua:512,523`!)
        self.state.score_f64 += gained_f64;
        self.state.score = f64_to_i32_sat(self.state.score_f64);
        self.state.hands_played_this_round += 1;
        self.state.total_hands_played += 1;

        // Mark all played cards as `played_this_ante = true` (for The Pillar) & move surviving ones to discard pile
        for mut c in played {
            let cid = c.card_id;
            for mc in self.state.master_deck.iter_mut() {
                if mc.card_id == cid {
                    mc.played_this_ante = true;
                }
            }
            c.played_this_ante = true;
            if !glass_shattered_ids.contains(&cid) && sixth_sense_destroy_id != Some(cid) {
                self.state.discarded.push(c);
            }
        }
        if !glass_shattered_ids.is_empty() {
            self.destroy_playing_cards(&glass_shattered_ids, true, &mut events);
            events.push(make_event(
                EventStage::EndOfHand,
                "glass_card_destroyed",
                format!("{} Glass card(s) shattered", glass_shattered_ids.len()),
            ));
        }
        if let Some(sid) = sixth_sense_destroy_id {
            if !glass_shattered_ids.contains(&sid) {
                self.destroy_playing_cards(&[sid], false, &mut events);
            }
        }

        events.push(make_event(
            EventStage::JokerPostScore,
            "score_total",
            format!("Scored {} points", f64_to_i32_sat(gained_f64)),
        ));

        // Check blind clear vs next draw vs failure (Mr. Bones!)
        if self.state.score_f64 >= self.required_score_f64() {
            self.finish_blind_cleared(false, &mut events, trace);
        } else if self.state.plays <= 0 {
            if self.try_mr_bones_save(&mut events) {
                self.finish_blind_cleared(true, &mut events, trace);
            } else {
                self.state.phase = Phase::End;
                self.state.over = true;
                self.state.won = false;
            }
        } else {
            // Draw back up (The Serpent draws strictly 3 cards after play/discard!)
            trace.add_transient("DRAW_TO_HAND");
            self.draw_after_action();
            self.apply_boss_drawn_to_hand(&mut events);
            // If hand is completely empty after drawing (deck exhausted), fail blind (or Mr. Bones).
            if self.state.available.is_empty() {
                if self.try_mr_bones_save(&mut events) {
                    self.finish_blind_cleared(true, &mut events, trace);
                } else {
                    self.state.phase = Phase::End;
                    self.state.over = true;
                    self.state.won = false;
                }
            }
        }
        events
    }

    pub(crate) fn finish_blind_cleared(
        &mut self,
        saved_by_bones: bool,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) {
        trace.add_transient("NEW_ROUND");
        self.state.unused_discards += self.state.discards.max(0);
        self.mark_current_blind_progress(BlindProgress::Defeated);
        self.state.phase = Phase::PostBlind;
        self.state.saved_by_mr_bones = saved_by_bones;
        self.state.reward = if saved_by_bones {
            0
        } else {
            self.current_blind_dollar_reward()
        };
        let cleared_boss = matches!(self.state.current_blind_slot, crate::types::BlindSlot::Boss);
        if cleared_boss && self.state.ante >= self.state.max_ante {
            self.state.won = true;
        }
        events.push(make_event(
            EventStage::EndOfHand,
            "blind_cleared",
            format!("Cleared {}", self.state.blind_name),
        ));
    }
}
