//! All 24 vanilla Skip-Blind Tags (`vendor/balatro/steam-local/extracted/tag.lua`).
//!
//! Zero stubs: every tag triggers in its authentic vanilla context:
//! - `immediate`: Economy, Speed (`tag_skip`), Handy, Garbage, Top-up, Orbital
//! - `new_blind_choice`: Charm, Meteor, Ethereal, Standard, Buffoon (queued free Mega/Spectral pack), Boss (free boss reroll)
//! - `tag_add`: Double Tag (duplicates next non-Double tag added, preserving `orbital_hand`)
//! - `round_start_bonus`: Juggle Tag (+3 hand size for next blind only)
//! - `shop_start`: D6 Tag (next shop reroll starts at $0)
//! - `voucher_add`: Voucher Tag (adds an extra voucher slot to next shop)
//! - `store_joker_create`: Uncommon Tag (free Uncommon), Rare Tag (free Rare)
//! - `store_joker_modify`: Foil / Holographic / Polychrome / Negative Tag (adds edition + makes free)
//! - `shop_final_pass`: Coupon Tag (zeros initial shop cards & booster packs)
//! - `eval`: Investment Tag (+$25 on next Boss Blind clear)

use crate::pools::{
    make_booster_instance, make_joker_instance, make_voucher_instance, poll_boss_blind,
    poll_edition, poll_joker_key, poll_voucher_key,
};
use crate::types::{
    hand_type_to_key, make_event, ActiveTag, Event, EventStage, JokerInstance, ShopCard,
    ShopItemKind, TransitionTrace,
};
use crate::Engine;

impl Engine {
    /// Add a tag to `G.GAME.tags` (`add_tag(_tag)` in `common_events.lua`), immediately
    /// executing `immediate` tags and firing any waiting `Double Tag`s (`tag_add`).
    pub(crate) fn add_tag(
        &mut self,
        tag_id: &str,
        orbital_hand: Option<String>,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) {
        let name = self
            .pools
            .tag_by_id
            .get(tag_id)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| tag_id.to_string());
        let resolved_orbital = if tag_id == "tag_orbital" {
            Some(orbital_hand.unwrap_or_else(|| self.roll_orbital_hand()))
        } else {
            None
        };

        let mut tag = ActiveTag {
            tag_id: tag_id.to_string(),
            name: name.clone(),
            orbital_hand: resolved_orbital.clone(),
            triggered: false,
        };

        // Fire waiting `Double Tag`s (only when the newly added tag is NOT itself `tag_double`).
        let mut double_copies = 0_usize;
        if tag_id != "tag_double" {
            for existing in self.state.active_tags.iter_mut() {
                if !existing.triggered && existing.tag_id == "tag_double" {
                    existing.triggered = true;
                    double_copies += 1;
                }
            }
            self.state.active_tags.retain(|t| !t.triggered);
        }

        // Apply `immediate` or `new_blind_choice` (Boss reroll / free packs).
        let consumed_now = self.try_apply_tag_immediate(&mut tag, events, trace);
        if !consumed_now {
            self.state.active_tags.push(tag);
        }

        // Materialize Double Tag copies (each copy preserves orbital_hand and does not re-trigger spent Double Tags).
        for _ in 0..double_copies {
            events.push(make_event(
                EventStage::BlindPrePlay,
                "tag_effect",
                format!("Double Tag duplicated {name}"),
            ));
            let mut copy = ActiveTag {
                tag_id: tag_id.to_string(),
                name: name.clone(),
                orbital_hand: resolved_orbital.clone(),
                triggered: false,
            };
            if !self.try_apply_tag_immediate(&mut copy, events, trace) {
                self.state.active_tags.push(copy);
            }
        }
    }

    fn try_apply_tag_immediate(
        &mut self,
        tag: &mut ActiveTag,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) -> bool {
        match tag.tag_id.as_str() {
            "tag_economy" => {
                let bonus = self.state.money.max(0).min(40);
                self.state.money += bonus;
                tag.triggered = true;
                events.push(make_event(
                    EventStage::BlindPrePlay,
                    "tag_effect",
                    format!("Economy Tag paid +${bonus}"),
                ));
                true
            }
            "tag_skip" => {
                // `G.GAME.skips` is already incremented before `add_tag` in `button_callbacks.lua`.
                let bonus = 5 * self.state.skipped_blind_count;
                self.state.money += bonus;
                tag.triggered = true;
                events.push(make_event(
                    EventStage::BlindPrePlay,
                    "tag_effect",
                    format!(
                        "Speed Tag paid +${bonus} ({} skips)",
                        self.state.skipped_blind_count
                    ),
                ));
                true
            }
            "tag_handy" => {
                let bonus = self.state.total_hands_played;
                self.state.money += bonus;
                tag.triggered = true;
                events.push(make_event(
                    EventStage::BlindPrePlay,
                    "tag_effect",
                    format!("Handy Tag paid +${bonus}"),
                ));
                true
            }
            "tag_garbage" => {
                let bonus = self.state.unused_discards;
                self.state.money += bonus;
                tag.triggered = true;
                events.push(make_event(
                    EventStage::BlindPrePlay,
                    "tag_effect",
                    format!("Garbage Tag paid +${bonus}"),
                ));
                true
            }
            "tag_orbital" => {
                let hand_name = tag
                    .orbital_hand
                    .clone()
                    .unwrap_or_else(|| "Pair".to_string());
                let hand_key = hand_type_to_key(&hand_name);
                let new_lvl = self.bump_hand_level(hand_key, 3);
                tag.triggered = true;
                events.push(make_event(
                    EventStage::BlindPrePlay,
                    "tag_effect",
                    format!("Orbital Tag leveled {hand_name} +3 to Lv.{new_lvl}"),
                ));
                true
            }
            "tag_top_up" => {
                let mut spawned = 0;
                for _ in 0..2 {
                    if self.state.jokers.len() < self.effective_joker_slot_limit() {
                        let q = self.pool_query();
                        let jid = poll_joker_key(
                            &self.pools,
                            &mut self.lua_rng,
                            &q,
                            Some(0.0), // Common
                            false,
                            "top",
                            trace,
                        );
                        if let Some(j) = self.instantiate_joker(&jid, "editop", false, false, trace) {
                            let jname = j.name.clone();
                            self.push_owned_joker(j);
                            spawned += 1;
                            events.push(make_event(
                                EventStage::BlindPrePlay,
                                "tag_effect",
                                format!("Top-up Tag spawned {jname}"),
                            ));
                        }
                    }
                }
                if spawned == 0 {
                    events.push(make_event(
                        EventStage::BlindPrePlay,
                        "tag_effect",
                        "Top-up Tag (no empty joker slots)",
                    ));
                }
                tag.triggered = true;
                true
            }
            "tag_boss" => {
                let new_boss = poll_boss_blind(
                    &self.pools,
                    &mut self.lua_rng,
                    self.state.ante,
                    self.state.max_ante,
                    &mut self.state.bosses_used,
                    &self.state.banned_keys,
                    trace,
                );
                let bname = new_boss.name.clone();
                self.state.boss_blind = new_boss;
                self.state.boss_rerolled_this_ante = true;
                self.sync_current_blind_descriptor();
                tag.triggered = true;
                events.push(make_event(
                    EventStage::BlindPrePlay,
                    "tag_effect",
                    format!("Boss Tag rerolled boss to {bname}"),
                ));
                true
            }
            "tag_charm" | "tag_meteor" | "tag_ethereal" | "tag_standard" | "tag_buffoon" => {
                let booster_id = match tag.tag_id.as_str() {
                    "tag_charm" => format!("p_arcana_mega_{}", self.lua_rng.raw_random_range(1, 2)),
                    "tag_meteor" => {
                        format!("p_celestial_mega_{}", self.lua_rng.raw_random_range(1, 2))
                    }
                    "tag_ethereal" => "p_spectral_normal_1".to_string(),
                    "tag_standard" => "p_standard_mega_1".to_string(),
                    _ => "p_buffoon_mega_1".to_string(),
                };
                self.state.pending_free_packs.push(booster_id.clone());
                tag.triggered = true;
                events.push(make_event(
                    EventStage::BlindPrePlay,
                    "tag_effect",
                    format!("{} granted free {}", tag.name, booster_id),
                ));
                true
            }
            _ => false,
        }
    }

    /// Open next queued free booster pack (from Charm/Meteor/Ethereal/Standard/Buffoon Tags).
    pub(crate) fn pop_next_pending_free_pack(
        &mut self,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) {
        if self.state.open_pack.is_some() || self.state.pending_free_packs.is_empty() {
            return;
        }
        let booster_id = self.state.pending_free_packs.remove(0);
        if let Some(spec) = self.pools.booster_by_id.get(&booster_id).cloned() {
            let has_astro = self.has_active_joker("j_astronomer");
            let pack = make_booster_instance(
                &spec,
                self.state.discount_percent,
                self.state.inflation,
                has_astro,
                true,
            );
            self.open_booster_pack(pack, events, trace);
        }
    }

    /// Apply `round_start_bonus` tags (`Juggle Tag`) when entering a blind.
    pub(crate) fn apply_tags_round_start(&mut self, events: &mut Vec<Event>) {
        let mut total_bonus = 0_usize;
        for tag in self.state.active_tags.iter_mut() {
            if !tag.triggered && tag.tag_id == "tag_juggle" {
                tag.triggered = true;
                total_bonus += 3;
            }
        }
        self.state.active_tags.retain(|t| !t.triggered);
        if total_bonus > 0 {
            self.state.hand_size = self.state.hand_size.saturating_add(total_bonus);
            self.state.active_juggle_hand_size =
                self.state.active_juggle_hand_size.saturating_add(total_bonus);
            events.push(make_event(
                EventStage::BlindPrePlay,
                "tag_effect",
                format!("Juggle Tag granted +{total_bonus} hand size this blind"),
            ));
        }
    }

    /// Apply `eval` tags (`Investment Tag`: +$25 per tag after Boss Blind defeat).
    pub(crate) fn apply_tags_eval_boss(&mut self, events: &mut Vec<Event>) -> i32 {
        let mut total = 0_i32;
        for tag in self.state.active_tags.iter_mut() {
            if !tag.triggered && tag.tag_id == "tag_investment" {
                tag.triggered = true;
                total += 25;
            }
        }
        self.state.active_tags.retain(|t| !t.triggered);
        if total > 0 {
            events.push(make_event(
                EventStage::EndOfRound,
                "tag_effect",
                format!("Investment Tag paid +${total}"),
            ));
        }
        total
    }

    /// Apply `shop_start` tags (`D6 Tag`: one per shop entry, sets `temp_reroll_cost = 0`).
    pub(crate) fn apply_tags_shop_start(&mut self, events: &mut Vec<Event>) {
        if self.state.shop_d6ed {
            return;
        }
        for tag in self.state.active_tags.iter_mut() {
            if !tag.triggered && tag.tag_id == "tag_d_six" {
                tag.triggered = true;
                self.state.shop_d6ed = true;
                self.state.shop_temp_reroll_zero = true;
                self.recalculate_reroll_cost();
                events.push(make_event(
                    EventStage::Shop,
                    "tag_effect",
                    "D6 Tag set shop reroll start to $0",
                ));
                break;
            }
        }
        self.state.active_tags.retain(|t| !t.triggered);
    }

    /// Apply `voucher_add` tags (`Voucher Tag`: adds extra voucher slot(s) to current shop).
    pub(crate) fn apply_tags_voucher_add(
        &mut self,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) {
        let mut count = 0_usize;
        for tag in self.state.active_tags.iter_mut() {
            if !tag.triggered && tag.tag_id == "tag_voucher" {
                tag.triggered = true;
                count += 1;
            }
        }
        self.state.active_tags.retain(|t| !t.triggered);
        for _ in 0..count {
            let q = self.pool_query();
            let vid = poll_voucher_key(&self.pools, &mut self.lua_rng, &q, true, trace);
            if let Some(spec) = self.pools.voucher_by_id.get(&vid).cloned() {
                let inst =
                    make_voucher_instance(&spec, self.state.discount_percent, self.state.inflation);
                let vname = inst.name.clone();
                self.state.shop_vouchers.push(inst);
                events.push(make_event(
                    EventStage::Shop,
                    "tag_effect",
                    format!("Voucher Tag added {vname} to shop"),
                ));
            }
        }
        self.sync_primary_voucher();
    }

    /// Apply `store_joker_create` tags (`Uncommon Tag`, `Rare Tag`) when populating a shop card slot.
    pub(crate) fn try_tag_store_joker_create(
        &mut self,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) -> Option<JokerInstance> {
        let (forced_rarity, append, label) = loop {
            let mut idx_found: Option<(usize, &'static str)> = None;
            for (i, tag) in self.state.active_tags.iter().enumerate() {
                if !tag.triggered {
                    if tag.tag_id == "tag_rare" {
                        idx_found = Some((i, "tag_rare"));
                        break;
                    } else if tag.tag_id == "tag_uncommon" {
                        idx_found = Some((i, "tag_uncommon"));
                        break;
                    }
                }
            }
            let (idx, kind) = idx_found?;
            self.state.active_tags[idx].triggered = true;
            self.state.active_tags.retain(|t| !t.triggered);

            if kind == "tag_rare" {
                // Rare Tag skips ("NOPE") if player owns every rare joker — continue checking subsequent tags!
                let rare_owned: std::collections::BTreeSet<&str> = self
                    .state
                    .jokers
                    .iter()
                    .filter(|j| j.rarity == 3)
                    .map(|j| j.joker_id.as_str())
                    .collect();
                if rare_owned.len() >= self.pools.jokers_by_rarity[2].len() {
                    continue;
                }
                break (1.0_f64, "rta", "Rare Tag");
            } else {
                break (0.9_f64, "uta", "Uncommon Tag");
            }
        };

        let q = self.pool_query();
        let jid = poll_joker_key(
            &self.pools,
            &mut self.lua_rng,
            &q,
            Some(forced_rarity),
            false,
            append,
            trace,
        );
        let spec = self.pools.joker_by_id.get(&jid)?.clone();
        let ed_key = format!("edi{append}{}", self.state.ante);
        let ed = poll_edition(
            &mut self.lua_rng,
            &ed_key,
            1.0,
            self.state.edition_rate,
            false,
            false,
            trace,
        );
        let (eternal, perishable, rental) = self.roll_shop_joker_stickers(&spec, append);
        let sort_id = self.alloc_sort_id();
        let mut joker = make_joker_instance(
            &spec,
            sort_id,
            self.state.total_hands_played,
            ed,
            self.state.discount_percent,
            self.state.inflation,
            eternal,
            perishable,
            rental,
            true, // couponed -> $0!
        );
        self.apply_tag_store_joker_modify(&mut joker, events);
        events.push(make_event(
            EventStage::Shop,
            "tag_effect",
            format!("{label} spawned free {}", joker.name),
        ));
        Some(joker)
    }

    /// Apply `store_joker_modify` tags (`Foil`, `Holographic`, `Polychrome`, `Negative`) to a base shop Joker.
    pub(crate) fn apply_tag_store_joker_modify(
        &mut self,
        joker: &mut JokerInstance,
        events: &mut Vec<Event>,
    ) {
        if joker.edition.is_some() {
            return;
        }
        let mut applied_idx: Option<(usize, &'static str, &'static str)> = None;
        for (i, tag) in self.state.active_tags.iter().enumerate() {
            if tag.triggered {
                continue;
            }
            let ed = match tag.tag_id.as_str() {
                "tag_foil" => Some(("e_foil", "Foil Tag")),
                "tag_holo" => Some(("e_holo", "Holographic Tag")),
                "tag_polychrome" => Some(("e_polychrome", "Polychrome Tag")),
                "tag_negative" => Some(("e_negative", "Negative Tag")),
                _ => None,
            };
            if let Some((e, lbl)) = ed {
                applied_idx = Some((i, e, lbl));
                break;
            }
        }
        if let Some((i, ed, lbl)) = applied_idx {
            self.state.active_tags[i].triggered = true;
            self.state.active_tags.retain(|t| !t.triggered);
            joker.edition = Some(ed.to_string());
            joker.couponed = true;
            let (buy, sell) = crate::pools::compute_card_costs(
                joker.base_cost,
                joker.edition.as_deref(),
                self.state.discount_percent,
                self.state.inflation,
                joker.extra_sell_value,
                false,
                false,
                joker.rental,
                true,
            );
            joker.buy_cost = buy;
            joker.sell_value = sell;
            events.push(make_event(
                EventStage::Shop,
                "tag_effect",
                format!("{lbl} modified {} ({ed}, free)", joker.name),
            ));
        }
    }

    /// Apply `shop_final_pass` (`Coupon Tag`: makes initial shop cards & booster packs free).
    pub(crate) fn apply_tags_shop_final_pass(&mut self, events: &mut Vec<Event>) {
        if self.state.shop_free {
            return;
        }
        for tag in self.state.active_tags.iter_mut() {
            if !tag.triggered && tag.tag_id == "tag_coupon" {
                tag.triggered = true;
                self.state.shop_free = true;
                for sc in self.state.shop_cards.iter_mut() {
                    sc.set_couponed();
                }
                for pack in self.state.shop_packs.iter_mut() {
                    pack.couponed = true;
                    pack.cost = 0;
                }
                events.push(make_event(
                    EventStage::Shop,
                    "tag_effect",
                    "Coupon Tag made initial shop items and packs free",
                ));
                break;
            }
        }
        self.state.active_tags.retain(|t| !t.triggered);
    }

    /// Helper: wrap `apply_tag_store_joker_modify` for a `ShopCard`.
    pub(crate) fn apply_tag_modify_shop_card(&mut self, sc: &mut ShopCard, events: &mut Vec<Event>) {
        if let ShopItemKind::Joker(ref mut j) = sc.item {
            self.apply_tag_store_joker_modify(j, events);
        }
    }
}
