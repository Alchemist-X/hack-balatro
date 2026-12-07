//! Zero-hidden-info read-only preview & fast macro-step helpers for high-throughput RL / search.
//!
//! Strict information-parity contract:
//! - NO helper in this module exposes `state.deck` card ordering or face-down card identities.
//! - Only `deck_len()` (the visible remaining-deck count badge) and `master_deck` composition
//!   (unordered summary of full deck — players can inspect their own deck composition in Balatro!)
//!   are exposed.
//! - `preview_play` borrows `&self` immutably, NEVER touches `self.lua_rng`, and returns exact
//!   deterministic base score AND analytical expected score/money for stochastic procs
//!   (Lucky Card, Bloodstone, Business Card, Misprint, Space Joker, Reserved Parking).
//! - For face-down cards (`The Wheel`, `The House`, `The Mark`, `The Fish`), `preview_play` skips
//!   peeking at flipped cards when `respect_face_down = true`!

use crate::hand_eval::evaluate_hand;
use crate::jokers::resolve_copy_target;
use crate::pools::make_joker_instance;
use crate::types::{
    hand_key_to_idx, ActiveTag, BlindProgress, BlindSlot, BoosterPackInstance, BossEffect,
    CardInstance, ConsumableInstance, EngineError, JokerInstance, Phase, Rank, ShopCard, Suit,
    TransitionTrace, VoucherInstance, HAND_KEYS, HAND_NAMES, NUM_HAND_TYPES,
};
use crate::Engine;
use balatro_spec::RulesetBundle;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, Default)]
pub struct PlayPreview {
    pub slot_mask: u16,
    pub legal: bool,
    pub hand_debuffed: bool,
    pub hand_idx: u8,
    pub num_cards: u8,
    pub scoring_count: u8,
    pub debuffed_played: u8,
    pub glass_count: u8,
    pub lucky_count: u8,
    pub gold_held: u8,
    pub steel_held: u8,
    pub face_played: u8,
    pub face_down_played: u8,
    pub retrigger_total: u8,
    pub matches_todo: bool,
    pub chips: f64,
    pub mult: f64,
    pub det_score: f64,
    pub expected_score: f64,
    pub det_money: i32,
    pub expected_money: f64,
}

#[derive(Debug, Clone)]
pub struct RulesetIndex {
    pub joker_id_to_idx: BTreeMap<String, usize>,
    pub consumable_id_to_idx: BTreeMap<String, usize>,
    pub voucher_id_to_idx: BTreeMap<String, usize>,
    pub tag_id_to_idx: BTreeMap<String, usize>,
    pub booster_id_to_idx: BTreeMap<String, usize>,
}

impl RulesetIndex {
    pub fn from_bundle(bundle: &RulesetBundle) -> Self {
        let mut joker_id_to_idx = BTreeMap::new();
        for (i, j) in bundle.jokers.iter().enumerate() {
            joker_id_to_idx.insert(j.id.clone(), i);
        }
        let mut consumable_id_to_idx = BTreeMap::new();
        for (i, c) in bundle.consumables.iter().enumerate() {
            consumable_id_to_idx.insert(c.id.clone(), i);
        }
        let mut voucher_id_to_idx = BTreeMap::new();
        for (i, v) in bundle.vouchers.iter().enumerate() {
            voucher_id_to_idx.insert(v.id.clone(), i);
        }
        let mut tag_id_to_idx = BTreeMap::new();
        for (i, t) in bundle.tags.iter().enumerate() {
            tag_id_to_idx.insert(t.id.clone(), i);
        }
        let mut booster_id_to_idx = BTreeMap::new();
        for (i, b) in bundle.boosters.iter().enumerate() {
            booster_id_to_idx.insert(b.id.clone(), i);
        }
        Self {
            joker_id_to_idx,
            consumable_id_to_idx,
            voucher_id_to_idx,
            tag_id_to_idx,
            booster_id_to_idx,
        }
    }
}

fn lit_card(id: u32, rank: Rank, suit: Suit) -> CardInstance {
    CardInstance::new(id, rank, suit)
}

fn canonical_ref_hands() -> ([[CardInstance; 5]; 8], [[CardInstance; 5]; 4], [CardInstance; 3]) {
    let mains = [
        [
            lit_card(9001, Rank::Ace, Suit::Spades),
            lit_card(9002, Rank::King, Suit::Hearts),
            lit_card(9003, Rank::Queen, Suit::Diamonds),
            lit_card(9004, Rank::Jack, Suit::Clubs),
            lit_card(9005, Rank::Nine, Suit::Spades),
        ],
        [
            lit_card(9011, Rank::Ace, Suit::Spades),
            lit_card(9012, Rank::Ace, Suit::Hearts),
            lit_card(9013, Rank::King, Suit::Diamonds),
            lit_card(9014, Rank::Nine, Suit::Clubs),
            lit_card(9015, Rank::Five, Suit::Spades),
        ],
        [
            lit_card(9021, Rank::King, Suit::Spades),
            lit_card(9022, Rank::King, Suit::Hearts),
            lit_card(9023, Rank::Eight, Suit::Diamonds),
            lit_card(9024, Rank::Eight, Suit::Clubs),
            lit_card(9025, Rank::Four, Suit::Spades),
        ],
        [
            lit_card(9031, Rank::Jack, Suit::Spades),
            lit_card(9032, Rank::Jack, Suit::Hearts),
            lit_card(9033, Rank::Jack, Suit::Diamonds),
            lit_card(9034, Rank::Seven, Suit::Clubs),
            lit_card(9035, Rank::Three, Suit::Spades),
        ],
        [
            lit_card(9041, Rank::Ten, Suit::Spades),
            lit_card(9042, Rank::Nine, Suit::Hearts),
            lit_card(9043, Rank::Eight, Suit::Diamonds),
            lit_card(9044, Rank::Seven, Suit::Clubs),
            lit_card(9045, Rank::Six, Suit::Spades),
        ],
        [
            lit_card(9051, Rank::Ace, Suit::Hearts),
            lit_card(9052, Rank::King, Suit::Hearts),
            lit_card(9053, Rank::Ten, Suit::Hearts),
            lit_card(9054, Rank::Seven, Suit::Hearts),
            lit_card(9055, Rank::Three, Suit::Hearts),
        ],
        [
            lit_card(9061, Rank::Queen, Suit::Spades),
            lit_card(9062, Rank::Queen, Suit::Hearts),
            lit_card(9063, Rank::Queen, Suit::Diamonds),
            lit_card(9064, Rank::Six, Suit::Clubs),
            lit_card(9065, Rank::Six, Suit::Spades),
        ],
        [
            lit_card(9071, Rank::Ten, Suit::Spades),
            lit_card(9072, Rank::Ten, Suit::Hearts),
            lit_card(9073, Rank::Ten, Suit::Diamonds),
            lit_card(9074, Rank::Ten, Suit::Clubs),
            lit_card(9075, Rank::Two, Suit::Spades),
        ],
    ];
    let suits = [Suit::Spades, Suit::Hearts, Suit::Diamonds, Suit::Clubs];
    let flushes = std::array::from_fn(|si| {
        let s = suits[si];
        [
            lit_card(9100 + si as u32 * 5, Rank::Ace, s),
            lit_card(9101 + si as u32 * 5, Rank::King, s),
            lit_card(9102 + si as u32 * 5, Rank::Ten, s),
            lit_card(9103 + si as u32 * 5, Rank::Seven, s),
            lit_card(9104 + si as u32 * 5, Rank::Three, s),
        ]
    });
    let held = [
        lit_card(9201, Rank::King, Suit::Diamonds),
        lit_card(9202, Rank::Queen, Suit::Clubs),
        lit_card(9203, Rank::Five, Suit::Hearts),
    ];
    (mains, flushes, held)
}

impl Engine {
    // --- Read-only visible-information getters (NEVER exposes `state.deck` ordering!) ---

    #[inline]
    pub fn phase(&self) -> &Phase {
        &self.state.phase
    }
    #[inline]
    pub fn ante(&self) -> i32 {
        self.state.ante
    }
    #[inline]
    pub fn max_ante(&self) -> i32 {
        self.state.max_ante
    }
    #[inline]
    pub fn round(&self) -> i32 {
        self.state.round
    }
    #[inline]
    pub fn score_f64(&self) -> f64 {
        self.state.score_f64
    }
    #[inline]
    pub fn money(&self) -> i32 {
        self.state.money
    }
    #[inline]
    pub fn bankrupt_floor(&self) -> i32 {
        self.bankrupt_at()
    }
    #[inline]
    pub fn plays(&self) -> i32 {
        self.state.plays
    }
    #[inline]
    pub fn discards(&self) -> i32 {
        self.state.discards
    }
    #[inline]
    pub fn base_plays(&self) -> i32 {
        self.state.base_plays
    }
    #[inline]
    pub fn base_discards(&self) -> i32 {
        self.state.base_discards
    }
    #[inline]
    pub fn hand_size(&self) -> usize {
        self.state.hand_size
    }
    #[inline]
    pub fn joker_slot_limit_eff(&self) -> usize {
        self.effective_joker_slot_limit()
    }
    #[inline]
    pub fn consumable_slot_limit_eff(&self) -> usize {
        self.effective_consumable_slot_limit()
    }
    #[inline]
    pub fn won(&self) -> bool {
        self.state.won
    }
    #[inline]
    pub fn over(&self) -> bool {
        self.state.over
    }
    #[inline]
    pub fn interest_cap(&self) -> i32 {
        self.state.interest_cap
    }
    #[inline]
    pub fn blind_slot_idx(&self) -> u8 {
        match self.state.current_blind_slot {
            BlindSlot::Small => 0,
            BlindSlot::Big => 1,
            BlindSlot::Boss => 2,
        }
    }
    #[inline]
    pub fn blind_select_action_idx(&self) -> usize {
        self.state.current_blind_slot.action_index()
    }
    #[inline]
    pub fn boss_effect_idx(&self) -> u8 {
        if self.state.boss_blind_disabled {
            return 0;
        }
        self.state
            .active_boss_effect
            .or_else(|| BossEffect::from_blind_name(&self.state.boss_blind.name))
            .map(|e| e.index())
            .unwrap_or(0)
    }
    #[inline]
    pub fn active_boss_effect_pub(&self) -> Option<BossEffect> {
        if self.state.boss_blind_disabled {
            None
        } else {
            self.state.active_boss_effect
        }
    }
    #[inline]
    pub fn boss_forced_hand_idx(&self) -> Option<u8> {
        self.state
            .boss_forced_hand_type
            .as_deref()
            .map(|k| hand_key_to_idx(k) as u8)
    }
    #[inline]
    pub fn boss_hand_types_played_mask(&self) -> u16 {
        let mut m = 0_u16;
        for k in &self.state.boss_hand_types_played {
            m |= 1_u16 << hand_key_to_idx(k);
        }
        m
    }
    #[inline]
    pub fn available(&self) -> &[CardInstance] {
        &self.state.available
    }
    #[inline]
    pub fn discarded(&self) -> &[CardInstance] {
        &self.state.discarded
    }
    #[inline]
    pub fn deck_len(&self) -> usize {
        self.state.deck.len()
    }
    #[inline]
    pub fn master_deck_len(&self) -> usize {
        self.state.master_deck.len()
    }
    /// Unordered remaining-deck suit & rank histogram (computed strictly from visible `master_deck`
    /// minus visible face-up `available` & `discarded` cards — exact equivalent of Balatro's deck viewer!).
    pub fn remaining_deck_histogram(&self) -> ([u8; 4], [u8; 13], u8) {
        let mut suits = [0_i32; 4];
        let mut ranks = [0_i32; 13];
        let mut enh_count = 0_i32;
        for c in &self.state.master_deck {
            if !c.is_stone() {
                suits[c.suit_index()] += 1;
                ranks[c.rank_index()] += 1;
            }
            if c.enhancement.is_some() {
                enh_count += 1;
            }
        }
        for c in self.state.available.iter().chain(self.state.discarded.iter()) {
            if !c.face_down && !c.is_stone() {
                suits[c.suit_index()] -= 1;
                ranks[c.rank_index()] -= 1;
            }
        }
        let s = std::array::from_fn(|i| suits[i].clamp(0, 255) as u8);
        let r = std::array::from_fn(|i| ranks[i].clamp(0, 255) as u8);
        (s, r, enh_count.clamp(0, 255) as u8)
    }
    #[inline]
    pub fn jokers(&self) -> &[JokerInstance] {
        &self.state.jokers
    }
    #[inline]
    pub fn shop_cards(&self) -> &[ShopCard] {
        &self.state.shop_cards
    }
    #[inline]
    pub fn shop_vouchers(&self) -> &[VoucherInstance] {
        &self.state.shop_vouchers
    }
    #[inline]
    pub fn shop_packs(&self) -> &[BoosterPackInstance] {
        &self.state.shop_packs
    }
    #[inline]
    pub fn open_pack(&self) -> Option<&BoosterPackInstance> {
        self.state.open_pack.as_ref()
    }
    #[inline]
    pub fn pack_dealt_hand(&self) -> bool {
        self.state.pack_dealt_hand
    }
    #[inline]
    pub fn consumables(&self) -> &[ConsumableInstance] {
        &self.state.consumables
    }
    #[inline]
    pub fn active_tags(&self) -> &[ActiveTag] {
        &self.state.active_tags
    }
    #[inline]
    pub fn hand_level_by_idx(&self, idx: usize) -> i32 {
        self.state
            .hand_levels
            .get(HAND_KEYS[idx])
            .copied()
            .unwrap_or(1)
    }
    #[inline]
    pub fn hand_played_by_idx(&self, idx: usize) -> i32 {
        self.state
            .hand_stats
            .get(HAND_NAMES[idx])
            .map(|s| s.played)
            .unwrap_or(0)
    }
    #[inline]
    pub fn total_hands_played(&self) -> i32 {
        self.state.total_hands_played
    }
    #[inline]
    pub fn unused_discards(&self) -> i32 {
        self.state.unused_discards
    }
    #[inline]
    pub fn skipped_blind_count(&self) -> i32 {
        self.state.skipped_blind_count
    }
    #[inline]
    pub fn shop_current_reroll_cost(&self) -> i32 {
        self.state.shop_current_reroll_cost
    }
    #[inline]
    pub fn free_rerolls(&self) -> i32 {
        self.state.free_rerolls
    }
    #[inline]
    pub fn current_tag_id(&self) -> Option<&str> {
        match self.state.current_blind_slot {
            BlindSlot::Small => self.state.small_tag_id.as_deref(),
            BlindSlot::Big => self.state.big_tag_id.as_deref(),
            BlindSlot::Boss => None,
        }
    }
    #[inline]
    pub fn todo_list_target_idx(&self) -> Option<u8> {
        self.state
            .todo_list_target
            .as_deref()
            .map(|k| hand_key_to_idx(k) as u8)
    }
    #[inline]
    pub fn ancient_suit_idx(&self) -> u8 {
        self.state.ancient_suit.index() as u8
    }
    #[inline]
    pub fn castle_suit_idx(&self) -> u8 {
        self.state.castle_suit.index() as u8
    }
    #[inline]
    pub fn mail_rank_idx(&self) -> u8 {
        self.state.mail_rank.index() as u8
    }
    #[inline]
    pub fn boss_defeated(&self) -> bool {
        self.state.boss_progress == BlindProgress::Defeated
    }
    #[inline]
    pub fn can_reroll_boss(&self) -> bool {
        (self.state.used_vouchers.contains("v_retcon")
            || (self.state.used_vouchers.contains("v_directors_cut")
                && !self.state.boss_rerolled_this_ante))
            && self.state.money - 10 >= self.bankrupt_at()
    }
    #[inline]
    pub fn can_fit_joker_pub(&self, ed: Option<&str>) -> bool {
        self.can_fit_joker(ed)
    }
    #[inline]
    pub fn can_fit_consumable_pub(&self, ed: Option<&str>) -> bool {
        self.can_fit_consumable(ed)
    }
    #[inline]
    pub fn boss_blind_disabled(&self) -> bool {
        self.state.boss_blind_disabled
    }
    #[inline]
    pub fn boss_blind_id(&self) -> &str {
        &self.state.boss_blind.id
    }
    #[inline]
    pub fn has_voucher(&self, id: &str) -> bool {
        self.state.used_vouchers.contains(id)
    }
    #[inline]
    pub fn owned_voucher_count(&self) -> usize {
        self.state.used_vouchers.len()
    }
    #[inline]
    pub fn tarot_used_total(&self) -> i32 {
        self.state.tarot_used_total
    }
    #[inline]
    pub fn last_tarot_planet_id(&self) -> Option<&str> {
        self.state.last_tarot_planet.as_deref()
    }
    #[inline]
    pub fn shop_reroll_count(&self) -> i32 {
        self.state.shop_reroll_count
    }
    #[inline]
    pub fn no_interest(&self) -> bool {
        self.state.no_interest
    }
    #[inline]
    pub fn small_blind_score_f64(&self) -> f64 {
        self.required_score_for_slot(BlindSlot::Small)
    }
    #[inline]
    pub fn big_blind_score_f64(&self) -> f64 {
        self.required_score_for_slot(BlindSlot::Big)
    }
    #[inline]
    pub fn boss_blind_score_f64(&self) -> f64 {
        self.required_score_for_slot(BlindSlot::Boss)
    }
    #[inline]
    pub fn most_played_hand_idx(&self) -> usize {
        hand_key_to_idx(crate::types::hand_type_to_key(&self.state.most_played_poker_hand))
    }
    #[inline]
    pub fn hand_played_this_round_by_idx(&self, idx: usize) -> i32 {
        HAND_NAMES
            .get(idx)
            .and_then(|nm| self.state.hand_stats.get(*nm))
            .map(|st| st.played_this_round)
            .unwrap_or(0)
    }
    #[inline]
    pub fn has_active_joker_pub(&self, id: &str) -> bool {
        self.has_active_joker(id)
    }
    /// Unordered full-deck composition stats (visible via Balatro's "Deck Info" screen).
    /// Returns `(suit_counts[4], rank_counts[13], enhanced, glass, steel, gold, lucky, stone, seals, nines, twos, faces)`.
    pub fn master_deck_summary(&self) -> ([u16; 4], [u16; 13], [u16; 10]) {
        let mut suits = [0_u16; 4];
        let mut ranks = [0_u16; 13];
        let mut ex = [0_u16; 10];
        for c in &self.state.master_deck {
            if c.is_stone() {
                ex[5] += 1;
                ex[0] += 1;
            } else {
                suits[c.suit.index()] += 1;
                ranks[c.rank.index()] += 1;
                if let Some(ref e) = c.enhancement {
                    ex[0] += 1;
                    match e.as_str() {
                        "m_glass" => ex[1] += 1,
                        "m_steel" => ex[2] += 1,
                        "m_gold" => ex[3] += 1,
                        "m_lucky" => ex[4] += 1,
                        _ => {}
                    }
                }
                if c.rank == Rank::Nine {
                    ex[7] += 1;
                }
                if c.rank == Rank::Two {
                    ex[8] += 1;
                }
                if c.is_face_card() {
                    ex[9] += 1;
                }
            }
            if c.seal.is_some() {
                ex[6] += 1;
            }
        }
        (suits, ranks, ex)
    }
    #[inline]
    pub fn planet_target_hand_idx(&self, cons_id: &str) -> Option<usize> {
        let sp = self.pools.consumable_by_id.get(cons_id)?;
        let ht = sp.config.get("hand_type")?.as_str()?;
        Some(hand_key_to_idx(crate::types::hand_type_to_key(ht)))
    }
    /// Check if selling `slot` is legal in raw `Engine::step` (`0..8`, non-eternal).
    #[inline]
    pub fn sell_joker_raw_action(&self, slot: usize) -> Option<usize> {
        let j = self.state.jokers.get(slot)?;
        if j.eternal || slot >= 8 {
            return None;
        }
        Some(if slot < 5 { 80 + slot } else { 67 + (slot - 5) })
    }

    /// Pure, deterministic, zero-RNG visible-info preview of playing `slot_mask`.
    /// When `respect_face_down` is true and any selected card is `face_down`, it returns
    /// conservative face-up-only evaluation without peeking at flipped card identities!
    pub fn preview_play(&self, slot_mask: u16, respect_face_down: bool) -> PlayPreview {
        let mut out = PlayPreview {
            slot_mask,
            ..Default::default()
        };
        if self.state.phase != Phase::Blind || self.state.open_pack.is_some() || self.state.plays <= 0
        {
            return out;
        }
        let n = slot_mask.count_ones() as usize;
        if n == 0 || n > 5 || self.state.available.is_empty() {
            return out;
        }
        // Cerulean Bell: forced card must be included!
        if !self.state.boss_blind_disabled
            && self.state.active_boss_effect == Some(BossEffect::CeruleanBell)
        {
            if let Some(fp) = self.state.available.iter().position(|c| c.forced_selection) {
                if (slot_mask & (1_u16 << fp)) == 0 {
                    return out;
                }
            }
        }

        let mut played = Vec::with_capacity(n);
        let mut held = Vec::with_capacity(self.state.available.len().saturating_sub(n));
        let mut face_down_played = 0_u8;
        for (i, c) in self.state.available.iter().enumerate() {
            if i < 16 && (slot_mask & (1_u16 << i)) != 0 {
                if c.face_down {
                    face_down_played += 1;
                }
                if !(respect_face_down && c.face_down) {
                    played.push(c.clone());
                }
            } else if !(respect_face_down && c.face_down) {
                held.push(c.clone());
            }
        }
        out.legal = true;
        out.num_cards = n as u8;
        out.face_down_played = face_down_played;
        if played.is_empty() {
            // All selected cards are face-down: report conservative High Card estimate
            let (bc, bm) = self
                .state
                .hand_stats
                .get("High Card")
                .map(|s| (s.chips as f64, s.mult as f64))
                .unwrap_or((5.0, 1.0));
            out.chips = bc + 7.0;
            out.mult = bm;
            out.det_score = (out.chips * out.mult).floor();
            out.expected_score = out.det_score;
            return out;
        }

        let flags = self.hand_eval_flags();
        let eval = evaluate_hand(&played, &flags);
        let hand_idx = eval.top_hand;
        let hand_key = HAND_KEYS[hand_idx];
        let hand_name = HAND_NAMES[hand_idx];
        out.hand_idx = hand_idx as u8;
        out.scoring_count = eval.scoring_indices.len() as u8;

        // Check Boss debuff_hand (Psychic / Eye / Mouth)
        let mut arm_drop = false;
        let mut ox_wipe = false;
        let mut boss_triggered_local = false;
        if !self.state.boss_blind_disabled {
            match self.state.active_boss_effect {
                Some(BossEffect::ThePsychic) if n < 5 => {
                    out.hand_debuffed = true;
                    return out;
                }
                Some(BossEffect::TheEye) if self.state.boss_hand_types_played.contains(hand_key) => {
                    out.hand_debuffed = true;
                    return out;
                }
                Some(BossEffect::TheMouth) => {
                    if let Some(ref only) = self.state.boss_forced_hand_type {
                        if only != hand_key {
                            out.hand_debuffed = true;
                            return out;
                        }
                    }
                }
                Some(BossEffect::TheArm) => {
                    if self.state.hand_levels.get(hand_key).copied().unwrap_or(1) > 1 {
                        arm_drop = true;
                        boss_triggered_local = true;
                    }
                }
                Some(BossEffect::TheOx) if hand_name == self.state.most_played_poker_hand => {
                    ox_wipe = true;
                    boss_triggered_local = true;
                }
                Some(BossEffect::TheTooth) => {
                    boss_triggered_local = true;
                }
                _ => {}
            }
        }

        let hands_left_after = self.state.plays - 1;
        let probs = self.probabilities_normal();
        let pareidolia = self.has_active_joker("j_pareidolia");
        let smeared = self.has_active_joker("j_smeared");

        // Effective money after press_play (The Tooth) and The Ox
        let mut money = self.state.money;
        if !self.state.boss_blind_disabled
            && self.state.active_boss_effect == Some(BossEffect::TheTooth)
        {
            money -= n as i32;
        }
        if ox_wipe {
            money = 0;
        }
        let played_total_after = self.hand_played_by_idx(hand_idx) + 1;
        let played_round_after = self
            .state
            .hand_stats
            .get(hand_name)
            .map(|s| s.played_this_round + 1)
            .unwrap_or(1);

        // Clone minimal joker runtime state delta for `context.before` scaling preview
        let mut sim_jokers = self.state.jokers.clone();
        let mut extra_deck_copy = 0_usize;
        let mut space_triggers = 0_usize;
        for slot in 0..sim_jokers.len() {
            let Some((target, is_bp)) = resolve_copy_target(&sim_jokers, slot, |id| {
                self.is_joker_blueprint_compat(id)
            }) else {
                continue;
            };
            let jid = sim_jokers[target].joker_id.clone();
            match jid.as_str() {
                "j_trousers" if !is_bp && (eval.contains(2) || eval.contains(6)) => {
                    *sim_jokers[target].runtime_state.entry("mult".into()).or_insert(0.0) += 2.0;
                }
                "j_space" => space_triggers += 1,
                "j_square" if !is_bp && n == 4 => {
                    *sim_jokers[target].runtime_state.entry("chips".into()).or_insert(0.0) += 4.0;
                }
                "j_runner" if !is_bp && eval.contains(4) => {
                    *sim_jokers[target].runtime_state.entry("chips".into()).or_insert(0.0) += 15.0;
                }
                "j_midas_mask" if !is_bp => {
                    for &si in &eval.scoring_indices {
                        if played[si].is_face_with_pareidolia(pareidolia, false) {
                            played[si].enhancement = Some("m_gold".to_string());
                        }
                    }
                }
                "j_vampire" if !is_bp => {
                    let mut st = 0.0;
                    for &si in &eval.scoring_indices {
                        if played[si].enhancement.is_some() && !played[si].debuffed {
                            played[si].enhancement = None;
                            st += 1.0;
                        }
                    }
                    if st > 0.0 {
                        *sim_jokers[target].runtime_state.entry("x_mult".into()).or_insert(1.0) +=
                            0.1 * st;
                    }
                }
                "j_todo_list" if self.state.todo_list_target.as_deref() == Some(hand_key) => {
                    money += 4;
                    out.matches_todo = true;
                }
                "j_dna" if self.state.hands_played_this_round == 0 && n == 1 => {
                    held.push(played[0].clone());
                    extra_deck_copy += 1;
                }
                "j_ride_the_bus" if !is_bp => {
                    let any_face = eval
                        .scoring_indices
                        .iter()
                        .any(|&si| played[si].is_face_with_pareidolia(pareidolia, false));
                    let m = sim_jokers[target].runtime_state.entry("mult".into()).or_insert(0.0);
                    if any_face {
                        *m = 0.0;
                    } else {
                        *m += 1.0;
                    }
                }
                "j_obelisk" if !is_bp => {
                    let other_ge = self
                        .state
                        .hand_stats
                        .iter()
                        .any(|(nm, st)| nm != hand_name && st.visible && st.played >= played_total_after);
                    let xm = sim_jokers[target].runtime_state.entry("x_mult".into()).or_insert(1.0);
                    if !other_ge {
                        *xm = 1.0;
                    } else {
                        *xm += 0.2;
                    }
                }
                "j_green_joker" if !is_bp => {
                    *sim_jokers[target].runtime_state.entry("mult".into()).or_insert(0.0) += 1.0;
                }
                _ => {}
            }
        }

        // Base chips & mult (accounting for The Arm -1 level)
        let hspec = self
            .ruleset
            .hand_specs
            .iter()
            .find(|h| h.key == hand_key);
        let cur_lvl = self.hand_level_by_idx(hand_idx);
        let eff_lvl = if arm_drop { (cur_lvl - 1).max(1) } else { cur_lvl };
        let (mut chips, mut mult, lvl_c, lvl_m) = if let Some(sp) = hspec {
            let b = eff_lvl - 1;
            (
                (sp.base_chips + b * sp.level_chips).max(0) as f64,
                (sp.base_mult + b * sp.level_mult).max(1) as f64,
                sp.level_chips as f64,
                sp.level_mult as f64,
            )
        } else {
            (5.0, 1.0, 10.0, 1.0)
        };
        let mut exp_chips = chips + (space_triggers as f64) * (probs / 4.0).min(1.0) * lvl_c;
        let mut exp_mult = mult + (space_triggers as f64) * (probs / 4.0).min(1.0) * lvl_m;

        if !self.state.boss_blind_disabled
            && self.state.active_boss_effect == Some(BossEffect::TheFlint)
        {
            chips = (chips * 0.5 + 0.5).floor().max(0.0);
            mult = (mult * 0.5 + 0.5).floor().max(1.0);
            exp_chips = (exp_chips * 0.5 + 0.5).floor().max(0.0);
            exp_mult = (exp_mult * 0.5 + 0.5).floor().max(1.0);
            boss_triggered_local = true;
        }

        let first_face_id = eval
            .scoring_indices
            .iter()
            .map(|&si| &played[si])
            .find(|c| c.is_face_with_pareidolia(pareidolia, false))
            .map(|c| c.card_id);
        let first_scoring_id = eval.scoring_indices.first().map(|&si| played[si].card_id);
        let mut exp_extra_money = 0.0_f64;

        // Per-scoring-card pass
        for &si in &eval.scoring_indices {
            let c = &played[si];
            if c.is_face_with_pareidolia(pareidolia, false) {
                out.face_played = out.face_played.saturating_add(1);
            }
            if c.debuffed {
                out.debuffed_played = out.debuffed_played.saturating_add(1);
                continue;
            }
            let reps = self.card_play_retriggers(
                c,
                Some(c.card_id) == first_scoring_id,
                hands_left_after,
                pareidolia,
            );
            out.retrigger_total = out.retrigger_total.saturating_add(reps as u8);
            match c.enhancement.as_deref() {
                Some("m_glass") => out.glass_count += 1,
                Some("m_lucky") => out.lucky_count += 1,
                _ => {}
            }
            let mut perma = c.perma_bonus;
            let rid = c.effective_rank_id();
            let is_face = c.is_face_with_pareidolia(pareidolia, false);
            for _ in 0..(1 + reps) {
                let cv = (c.chip_value() + perma) as f64;
                chips += cv;
                exp_chips += cv;
                match c.enhancement.as_deref() {
                    Some("m_bonus") => {
                        chips += 30.0;
                        exp_chips += 30.0;
                    }
                    Some("m_mult") => {
                        mult += 4.0;
                        exp_mult += 4.0;
                    }
                    Some("m_glass") => {
                        mult *= 2.0;
                        exp_mult *= 2.0;
                    }
                    Some("m_stone") => {
                        chips += 50.0;
                        exp_chips += 50.0;
                    }
                    Some("m_lucky") => {
                        exp_mult += 20.0 * (probs / 5.0).min(1.0);
                        exp_extra_money += 20.0 * (probs / 15.0).min(1.0);
                    }
                    _ => {}
                }
                match c.edition.as_deref() {
                    Some("e_foil") => {
                        chips += 50.0;
                        exp_chips += 50.0;
                    }
                    Some("e_holo") => {
                        mult += 10.0;
                        exp_mult += 10.0;
                    }
                    Some("e_polychrome") => {
                        mult *= 1.5;
                        exp_mult *= 1.5;
                    }
                    _ => {}
                }
                if c.seal.as_deref() == Some("Gold") {
                    money += 3;
                }
                for slot in 0..sim_jokers.len() {
                    let Some((target, is_bp)) = resolve_copy_target(&sim_jokers, slot, |id| {
                        self.is_joker_blueprint_compat(id)
                    }) else {
                        continue;
                    };
                    let jid = sim_jokers[target].joker_id.as_str();
                    match jid {
                        "j_hiker" => perma += 5,
                        "j_wee" if rid == 2 && !is_bp => {
                            *sim_jokers[target].runtime_state.entry("chips".into()).or_insert(0.0) +=
                                8.0;
                        }
                        "j_photograph" if Some(c.card_id) == first_face_id => {
                            mult *= 2.0;
                            exp_mult *= 2.0;
                        }
                        "j_idol"
                            if rid == self.state.idol_rank.vanilla_id()
                                && c.matches_suit(self.state.idol_suit, smeared, false, false) =>
                        {
                            mult *= 2.0;
                            exp_mult *= 2.0;
                        }
                        "j_scary_face" if is_face => {
                            chips += 30.0;
                            exp_chips += 30.0;
                        }
                        "j_smiley" if is_face => {
                            mult += 5.0;
                            exp_mult += 5.0;
                        }
                        "j_ticket" if c.enhancement.as_deref() == Some("m_gold") => money += 4,
                        "j_scholar" if rid == 14 => {
                            chips += 20.0;
                            exp_chips += 20.0;
                            mult += 4.0;
                            exp_mult += 4.0;
                        }
                        "j_walkie_talkie" if rid == 10 || rid == 4 => {
                            chips += 10.0;
                            exp_chips += 10.0;
                            mult += 4.0;
                            exp_mult += 4.0;
                        }
                        "j_business" if is_face => {
                            exp_extra_money += 2.0 * (probs / 2.0).min(1.0);
                        }
                        "j_fibonacci" if matches!(rid, 2 | 3 | 5 | 8 | 14) => {
                            mult += 8.0;
                            exp_mult += 8.0;
                        }
                        "j_even_steven" if matches!(rid, 2 | 4 | 6 | 8 | 10) => {
                            mult += 4.0;
                            exp_mult += 4.0;
                        }
                        "j_odd_todd" if matches!(rid, 3 | 5 | 7 | 9 | 14) => {
                            chips += 31.0;
                            exp_chips += 31.0;
                        }
                        "j_greedy_joker"
                            if c.matches_suit(Suit::Diamonds, smeared, false, false) =>
                        {
                            mult += 3.0;
                            exp_mult += 3.0;
                        }
                        "j_lusty_joker" if c.matches_suit(Suit::Hearts, smeared, false, false) => {
                            mult += 3.0;
                            exp_mult += 3.0;
                        }
                        "j_wrathful_joker"
                            if c.matches_suit(Suit::Spades, smeared, false, false) =>
                        {
                            mult += 3.0;
                            exp_mult += 3.0;
                        }
                        "j_gluttenous_joker"
                            if c.matches_suit(Suit::Clubs, smeared, false, false) =>
                        {
                            mult += 3.0;
                            exp_mult += 3.0;
                        }
                        "j_rough_gem" if c.matches_suit(Suit::Diamonds, smeared, false, false) => {
                            money += 1;
                        }
                        "j_onyx_agate" if c.matches_suit(Suit::Clubs, smeared, false, false) => {
                            mult += 7.0;
                            exp_mult += 7.0;
                        }
                        "j_arrowhead" if c.matches_suit(Suit::Spades, smeared, false, false) => {
                            chips += 50.0;
                            exp_chips += 50.0;
                        }
                        "j_bloodstone" if c.matches_suit(Suit::Hearts, smeared, false, false) => {
                            let p = (probs / 2.0).min(1.0);
                            exp_mult *= 1.0 + 0.5 * p;
                        }
                        "j_ancient"
                            if c.matches_suit(self.state.ancient_suit, smeared, false, false) =>
                        {
                            mult *= 1.5;
                            exp_mult *= 1.5;
                        }
                        "j_triboulet" if rid == 12 || rid == 13 => {
                            mult *= 2.0;
                            exp_mult *= 2.0;
                        }
                        _ => {}
                    }
                }
            }
        }

        // Held-in-hand pass (note: if Boss is The Hook, 2 random held cards are discarded before scoring!)
        let mime_reps = self.count_effective_joker("j_mime");
        let raised_id = {
            let mut best = 15_i32;
            let mut ch = None;
            for c in &held {
                if !c.is_stone() && c.rank.vanilla_id() <= best {
                    best = c.rank.vanilla_id();
                    ch = Some(c.card_id);
                }
            }
            ch
        };
        for hc in &held {
            if !hc.debuffed && hc.enhancement.as_deref() == Some("m_steel") {
                out.steel_held += 1;
            }
            if !hc.debuffed && hc.enhancement.as_deref() == Some("m_gold") {
                out.gold_held += 1;
            }
            let red = usize::from(!hc.debuffed && hc.seal.as_deref() == Some("Red"));
            for _ in 0..(1 + red + mime_reps) {
                if !hc.debuffed && hc.enhancement.as_deref() == Some("m_steel") {
                    mult *= 1.5;
                    exp_mult *= 1.5;
                }
                let hrid = hc.effective_rank_id();
                let hf = hc.is_face_with_pareidolia(pareidolia, false);
                for slot in 0..sim_jokers.len() {
                    let Some((target, _)) = resolve_copy_target(&sim_jokers, slot, |id| {
                        self.is_joker_blueprint_compat(id)
                    }) else {
                        continue;
                    };
                    match sim_jokers[target].joker_id.as_str() {
                        "j_shoot_the_moon" if !hc.debuffed && hrid == 12 => {
                            mult += 13.0;
                            exp_mult += 13.0;
                        }
                        "j_baron" if !hc.debuffed && hrid == 13 => {
                            mult *= 1.5;
                            exp_mult *= 1.5;
                        }
                        "j_reserved_parking" if !hc.debuffed && hf => {
                            exp_extra_money += (probs / 2.0).min(1.0);
                        }
                        "j_raised_fist" if !hc.debuffed && Some(hc.card_id) == raised_id => {
                            let b = (2 * hc.chip_value()) as f64;
                            mult += b;
                            exp_mult += b;
                        }
                        _ => {}
                    }
                }
            }
        }

        // Joker pass (ONCE per Joker, exact left-to-right!)
        let baseball_count = self.count_effective_joker("j_baseball");
        let scoring_refs: Vec<&CardInstance> =
            eval.scoring_indices.iter().map(|&i| &played[i]).collect();
        let full_deck_len = self.state.master_deck.len() + extra_deck_copy;
        for slot in 0..sim_jokers.len() {
            if sim_jokers[slot].debuffed {
                continue;
            }
            match sim_jokers[slot].edition.as_deref() {
                Some("e_foil") => {
                    chips += 50.0;
                    exp_chips += 50.0;
                }
                Some("e_holo") => {
                    mult += 10.0;
                    exp_mult += 10.0;
                }
                _ => {}
            }
            if let Some((target, is_bp)) = resolve_copy_target(&sim_jokers, slot, |id| {
                self.is_joker_blueprint_compat(id)
            }) {
                let tj = &sim_jokers[target];
                let mis_det = if tj.joker_id == "j_misprint" {
                    Some(0.0)
                } else {
                    None
                };
                let (dc, dm, xm, mut dd, _) = self.compute_joker_main_effect(
                    tj,
                    is_bp,
                    &eval,
                    &played,
                    &scoring_refs,
                    &held,
                    money,
                    hands_left_after,
                    self.state.deck.len(),
                    full_deck_len,
                    mis_det,
                    played_total_after,
                    played_round_after,
                );
                if tj.joker_id == "j_matador" {
                    dd = if boss_triggered_local { 8 } else { 0 };
                }
                chips += dc;
                exp_chips += dc;
                mult += dm;
                exp_mult += if tj.joker_id == "j_misprint" { 11.5 } else { dm };
                mult *= xm;
                exp_mult *= xm;
                money += dd;
            }
            if sim_jokers[slot].edition.as_deref() == Some("e_polychrome") {
                mult *= 1.5;
                exp_mult *= 1.5;
            }
            if sim_jokers[slot].rarity == 2
                && sim_jokers[slot].joker_id != "j_baseball"
                && baseball_count > 0
            {
                let f = 1.5_f64.powi(baseball_count as i32);
                mult *= f;
                exp_mult *= f;
            }
        }

        if self.state.used_vouchers.contains("v_observatory") {
            for c in &self.state.consumables {
                if c.set == "Planet"
                    && c.config.get("hand_type").and_then(|v| v.as_str()) == Some(hand_name)
                {
                    mult *= 1.5;
                    exp_mult *= 1.5;
                }
            }
        }

        if self.config.deck_key == "plasma" {
            let h = ((chips + mult) / 2.0).floor();
            chips = h;
            mult = h;
            let eh = ((exp_chips + exp_mult) / 2.0).floor();
            exp_chips = eh;
            exp_mult = eh;
        }

        chips = chips.max(0.0);
        mult = mult.max(1.0);
        out.chips = chips;
        out.mult = mult;
        out.det_score = (chips * mult).floor();
        out.expected_score = (exp_chips.max(0.0) * exp_mult.max(1.0)).floor();
        out.det_money = money - self.state.money;
        out.expected_money = (out.det_money as f64) + exp_extra_money;
        out
    }

    /// Evaluate a static canonical lineup of Jokers across 8 constant literal hands
    /// (zero hidden info — purely summarizes Joker tooltip math relative to current hand levels & lineup).
    pub fn eval_lineup_ref_scores(&self, jokers: &[JokerInstance]) -> [f64; 8] {
        let (mains, flushes, held) = canonical_ref_hands();
        let has_j = |id: &str| jokers.iter().any(|j| !j.debuffed && j.joker_id == id);
        let flags = crate::hand_eval::HandEvalFlags {
            four_fingers: has_j("j_four_fingers"),
            shortcut: has_j("j_shortcut"),
            smeared: has_j("j_smeared"),
            splash: has_j("j_splash"),
        };
        let pareidolia = has_j("j_pareidolia");
        let smeared = flags.smeared;
        let eval_one = |played: &[CardInstance; 5]| -> f64 {
            let ev = evaluate_hand(played, &flags);
            let hname = HAND_NAMES[ev.top_hand];
            let (mut chips, mut mult) = self
                .state
                .hand_stats
                .get(hname)
                .map(|s| (s.chips as f64, s.mult as f64))
                .unwrap_or((5.0, 1.0));
            let first_face = ev
                .scoring_indices
                .iter()
                .map(|&i| &played[i])
                .find(|c| c.is_face_with_pareidolia(pareidolia, false))
                .map(|c| c.card_id);
            let first_sc = ev.scoring_indices.first().map(|&i| played[i].card_id);
            for &si in &ev.scoring_indices {
                let c = &played[si];
                let mut reps = 0_usize;
                let rid = c.effective_rank_id();
                let is_f = c.is_face_with_pareidolia(pareidolia, false);
                for slot in 0..jokers.len() {
                    if let Some((t, _)) =
                        resolve_copy_target(jokers, slot, |id| self.is_joker_blueprint_compat(id))
                    {
                        match jokers[t].joker_id.as_str() {
                            "j_sock_and_buskin" if is_f => reps += 1,
                            "j_hanging_chad" if Some(c.card_id) == first_sc => reps += 2,
                            "j_selzer" => reps += 1,
                            "j_hack" if matches!(rid, 2 | 3 | 4 | 5) => reps += 1,
                            _ => {}
                        }
                    }
                }
                for _ in 0..(1 + reps) {
                    chips += c.chip_value() as f64;
                    for slot in 0..jokers.len() {
                        if let Some((t, _)) = resolve_copy_target(jokers, slot, |id| {
                            self.is_joker_blueprint_compat(id)
                        }) {
                            match jokers[t].joker_id.as_str() {
                                "j_photograph" if Some(c.card_id) == first_face => mult *= 2.0,
                                "j_scary_face" if is_f => chips += 30.0,
                                "j_smiley" if is_f => mult += 5.0,
                                "j_scholar" if rid == 14 => {
                                    chips += 20.0;
                                    mult += 4.0;
                                }
                                "j_walkie_talkie" if rid == 10 || rid == 4 => {
                                    chips += 10.0;
                                    mult += 4.0;
                                }
                                "j_fibonacci" if matches!(rid, 2 | 3 | 5 | 8 | 14) => mult += 8.0,
                                "j_even_steven" if matches!(rid, 2 | 4 | 6 | 8 | 10) => mult += 4.0,
                                "j_odd_todd" if matches!(rid, 3 | 5 | 7 | 9 | 14) => chips += 31.0,
                                "j_greedy_joker"
                                    if c.matches_suit(Suit::Diamonds, smeared, false, false) =>
                                {
                                    mult += 3.0;
                                }
                                "j_lusty_joker"
                                    if c.matches_suit(Suit::Hearts, smeared, false, false) =>
                                {
                                    mult += 3.0;
                                }
                                "j_wrathful_joker"
                                    if c.matches_suit(Suit::Spades, smeared, false, false) =>
                                {
                                    mult += 3.0;
                                }
                                "j_gluttenous_joker"
                                    if c.matches_suit(Suit::Clubs, smeared, false, false) =>
                                {
                                    mult += 3.0;
                                }
                                "j_onyx_agate"
                                    if c.matches_suit(Suit::Clubs, smeared, false, false) =>
                                {
                                    mult += 7.0;
                                }
                                "j_arrowhead"
                                    if c.matches_suit(Suit::Spades, smeared, false, false) =>
                                {
                                    chips += 50.0;
                                }
                                "j_bloodstone"
                                    if c.matches_suit(Suit::Hearts, smeared, false, false) =>
                                {
                                    mult *= 1.25;
                                }
                                "j_ancient"
                                    if c.matches_suit(
                                        self.state.ancient_suit,
                                        smeared,
                                        false,
                                        false,
                                    ) =>
                                {
                                    mult *= 1.5;
                                }
                                "j_triboulet" if rid == 12 || rid == 13 => mult *= 2.0,
                                _ => {}
                            }
                        }
                    }
                }
            }
            let mime = jokers
                .iter()
                .filter(|j| !j.debuffed && j.joker_id == "j_mime")
                .count();
            for slot in 0..jokers.len() {
                if let Some((t, _)) =
                    resolve_copy_target(jokers, slot, |id| self.is_joker_blueprint_compat(id))
                {
                    for _ in 0..(1 + mime) {
                        match jokers[t].joker_id.as_str() {
                            "j_raised_fist" => mult += 10.0,
                            "j_baron" => mult *= 1.5,
                            "j_shoot_the_moon" => mult += 13.0,
                            _ => {}
                        }
                    }
                }
            }
            let baseball = jokers
                .iter()
                .filter(|j| !j.debuffed && j.joker_id == "j_baseball")
                .count();
            let srefs: Vec<&CardInstance> = ev.scoring_indices.iter().map(|&i| &played[i]).collect();
            for slot in 0..jokers.len() {
                if jokers[slot].debuffed {
                    continue;
                }
                match jokers[slot].edition.as_deref() {
                    Some("e_foil") => chips += 50.0,
                    Some("e_holo") => mult += 10.0,
                    _ => {}
                }
                if let Some((t, is_bp)) =
                    resolve_copy_target(jokers, slot, |id| self.is_joker_blueprint_compat(id))
                {
                    let (dc, dm, xm, _, _) = self.compute_joker_main_effect(
                        &jokers[t],
                        is_bp,
                        &ev,
                        played,
                        &srefs,
                        &held,
                        self.state.money.max(0),
                        1,
                        44,
                        self.state.master_deck.len(),
                        Some(11.5),
                        self.hand_played_by_idx(ev.top_hand).max(1),
                        1,
                    );
                    chips += dc;
                    mult += dm;
                    mult *= xm;
                }
                if jokers[slot].edition.as_deref() == Some("e_polychrome") {
                    mult *= 1.5;
                }
                if jokers[slot].rarity == 2
                    && jokers[slot].joker_id != "j_baseball"
                    && baseball > 0
                {
                    mult *= 1.5_f64.powi(baseball as i32);
                }
            }
            if self.config.deck_key == "plasma" {
                let h = (chips + mult) * 0.5;
                chips = h;
                mult = h;
            }
            (chips.max(0.0) * mult.max(1.0)).min(1e15)
        };
        let mut out = [0.0_f64; 8];
        for i in 0..8 {
            if i == 5 {
                out[i] = flushes.iter().map(eval_one).sum::<f64>() * 0.25;
            } else {
                out[i] = eval_one(&mains[i]);
            }
        }
        out
    }

    pub fn probe_joker_delta(
        &self,
        base_scores: &[f64; 8],
        add_joker: Option<&JokerInstance>,
        remove_slot: Option<usize>,
    ) -> [f32; 8] {
        let mut lineup = self.state.jokers.clone();
        if let Some(rm) = remove_slot {
            if rm < lineup.len() {
                lineup.remove(rm);
            }
        }
        if let Some(j) = add_joker {
            let mut cp = j.clone();
            cp.slot_index = lineup.len();
            lineup.push(cp);
        }
        let after = self.eval_lineup_ref_scores(&lineup);
        let mut delta = [0.0_f32; 8];
        for i in 0..8 {
            delta[i] = (((after[i] + 1.0) / (base_scores[i] + 1.0)).ln() as f32).clamp(-10.0, 10.0);
        }
        delta
    }

    pub fn make_probe_joker(&self, joker_id: &str) -> Option<JokerInstance> {
        let sp = self.pools.joker_by_id.get(joker_id)?;
        Some(make_joker_instance(
            sp,
            0,
            self.state.total_hands_played,
            None,
            0,
            0,
            false,
            false,
            false,
            false,
        ))
    }

    // --- Fast macro-step transitions (bit-identical to canonical `Engine::step` sequence!) ---

    pub fn fast_select_and_play(&mut self, slot_mask: u16) -> Result<(), EngineError> {
        if self.state.phase != Phase::Blind || self.state.open_pack.is_some() || self.state.plays <= 0
        {
            return Err(EngineError::IllegalAction(8));
        }
        self.state.selected_slots.clear();
        for i in 0..self.state.available.len().min(16) {
            if (slot_mask & (1_u16 << i)) != 0 {
                self.state.selected_slots.insert(i);
            }
        }
        let mut trace = TransitionTrace::default();
        let _ = self.execute_play_selected(&mut trace);
        Ok(())
    }

    pub fn fast_select_and_discard(&mut self, slot_mask: u16) -> Result<(), EngineError> {
        if self.state.phase != Phase::Blind
            || self.state.open_pack.is_some()
            || self.state.discards <= 0
        {
            return Err(EngineError::IllegalAction(9));
        }
        self.state.selected_slots.clear();
        for i in 0..self.state.available.len().min(16) {
            if (slot_mask & (1_u16 << i)) != 0 {
                self.state.selected_slots.insert(i);
            }
        }
        let mut trace = TransitionTrace::default();
        let _ = self.execute_discard_selected(&mut trace);
        Ok(())
    }

    pub fn fast_use_consumable(&mut self, slot: usize, target_mask: u16) -> Result<(), EngineError> {
        if self.state.open_pack.is_some() || slot >= self.state.consumables.len() {
            return Err(EngineError::IllegalAction(71 + slot));
        }
        if self.state.phase == Phase::Blind {
            self.state.selected_slots.clear();
            for i in 0..self.state.available.len().min(16) {
                if (target_mask & (1_u16 << i)) != 0 {
                    self.state.selected_slots.insert(i);
                }
            }
        }
        let mut trace = TransitionTrace::default();
        let _ = self.handle_use_consumable_slot(slot, &mut trace);
        if self.state.phase == Phase::Blind {
            self.state.selected_slots.clear();
        }
        Ok(())
    }

    pub fn fast_pick_pack(&mut self, choice_idx: usize, target_mask: u16) -> Result<(), EngineError> {
        if self.state.open_pack.is_none() || choice_idx >= 5 {
            return Err(EngineError::IllegalAction(31 + choice_idx));
        }
        if self.state.pack_dealt_hand {
            self.state.selected_slots.clear();
            for i in 0..self.state.available.len().min(16) {
                if (target_mask & (1_u16 << i)) != 0 {
                    self.state.selected_slots.insert(i);
                }
            }
        }
        let mut trace = TransitionTrace::default();
        let _ = self.apply_action(31 + choice_idx, &mut trace);
        Ok(())
    }

    pub fn fast_step_raw(&mut self, action_index: usize) -> Result<(), EngineError> {
        let mut trace = TransitionTrace::default();
        let _ = self.apply_action(action_index, &mut trace);
        Ok(())
    }

    /// Encode toggling `slot` into the exact canonical `Engine::step` action index (`0..=7` or `57..=64`).
    #[inline]
    pub fn slot_to_select_action(slot: usize) -> usize {
        if slot < 8 {
            slot
        } else {
            57 + (slot - 8)
        }
    }

    pub fn hand_types_count() -> usize {
        NUM_HAND_TYPES
    }
}
