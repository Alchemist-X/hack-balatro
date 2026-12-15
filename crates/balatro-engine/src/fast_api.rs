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

use crate::hand_eval::evaluate_hand_refs_mask;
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
use std::sync::OnceLock;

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

type RefHandsBundle = ([[CardInstance; 5]; 8], [[CardInstance; 5]; 4], [CardInstance; 3]);

fn canonical_ref_hands() -> &'static RefHandsBundle {
    static CACHE: OnceLock<RefHandsBundle> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mains = [
        [
            lit_card(9001, Rank::King, Suit::Spades),
            lit_card(9002, Rank::Ace, Suit::Hearts),
            lit_card(9003, Rank::Queen, Suit::Diamonds),
            lit_card(9004, Rank::Jack, Suit::Clubs),
            lit_card(9005, Rank::Two, Suit::Spades),
        ],
        [
            lit_card(9011, Rank::King, Suit::Spades),
            lit_card(9012, Rank::King, Suit::Hearts),
            lit_card(9013, Rank::Ace, Suit::Diamonds),
            lit_card(9014, Rank::Nine, Suit::Clubs),
            lit_card(9015, Rank::Two, Suit::Spades),
        ],
        [
            lit_card(9021, Rank::Ace, Suit::Spades),
            lit_card(9022, Rank::Ace, Suit::Hearts),
            lit_card(9023, Rank::Two, Suit::Diamonds),
            lit_card(9024, Rank::Two, Suit::Clubs),
            lit_card(9025, Rank::King, Suit::Spades),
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
    })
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
    pub fn stake(&self) -> i32 {
        self.state.stake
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
    pub fn hands_played_this_round(&self) -> i32 {
        self.state.hands_played_this_round
    }
    #[inline]
    pub fn discards_used_this_round(&self) -> i32 {
        self.state.discards_used_this_round
    }
    #[inline]
    pub fn can_afford_pub(&self, cost: i32) -> bool {
        self.can_afford(cost)
    }
    #[inline]
    pub fn any_joker_face_down(&self) -> bool {
        self.state.jokers.iter().any(|j| j.face_down)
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
    /// Strictly visible current-Ante upcoming (or active) Boss Blind effect.
    /// Matches `boss_effect_idx()` so `PreBlind` and `Shop` features observe the
    /// announced current-Ante boss without ever leaking future Antes.
    #[inline]
    pub fn upcoming_boss_effect_pub(&self) -> Option<BossEffect> {
        if self.state.boss_blind_disabled {
            return None;
        }
        self.state
            .active_boss_effect
            .or_else(|| BossEffect::from_blind_name(&self.state.boss_blind.name))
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
    /// Unordered remaining-deck suit & rank histogram plus total remaining cards
    /// (computed strictly from visible `master_deck` minus visible face-up `available` & `discarded`
    /// cards — exact equivalent of Balatro's deck viewer!).
    pub fn remaining_deck_histogram(&self) -> ([u8; 4], [u8; 13], u8) {
        let mut suits = [0_i32; 4];
        let mut ranks = [0_i32; 13];
        let mut rem_total = self.state.master_deck.len() as i32;
        for c in &self.state.master_deck {
            if !c.is_stone() {
                suits[c.suit_index()] += 1;
                ranks[c.rank_index()] += 1;
            }
        }
        for c in self.state.available.iter().chain(self.state.discarded.iter()) {
            if !c.face_down {
                rem_total -= 1;
                if !c.is_stone() {
                    suits[c.suit_index()] -= 1;
                    ranks[c.rank_index()] -= 1;
                }
            }
        }
        let s = std::array::from_fn(|i| suits[i].clamp(0, 255) as u8);
        let r = std::array::from_fn(|i| ranks[i].clamp(0, 255) as u8);
        (s, r, rem_total.clamp(0, 255) as u8)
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
    /// Live most-played hand index from `hand_stats` (unlike `most_played_hand_idx()` which stays
    /// frozen until Boss defeat for `The Ox`, vanilla `state_events.lua:129-138`).
    pub fn live_most_played_hand_idx(&self) -> usize {
        let mut best_idx = 0_usize;
        let mut best_played = -1_i32;
        let mut best_order = i32::MAX;
        for (i, nm) in HAND_NAMES.iter().enumerate() {
            if let Some(st) = self.state.hand_stats.get(*nm) {
                if !st.visible {
                    continue;
                }
                let ord = crate::types::balatro_hand_order_for_key(crate::types::HAND_KEYS[i]);
                if st.played > best_played || (st.played == best_played && ord < best_order) {
                    best_played = st.played;
                    best_order = ord;
                    best_idx = i;
                }
            }
        }
        best_idx
    }
    /// Exact vanilla `Obelisk` reset check (`scoring.rs:338-346`): returns `true` iff playing
    /// `hand_idx` next would make it strictly the most-played visible hand and reset `Obelisk`!
    pub fn would_reset_obelisk(&self, hand_idx: usize) -> bool {
        let Some(&target_name) = HAND_NAMES.get(hand_idx) else {
            return false;
        };
        let next_played = self
            .state
            .hand_stats
            .get(target_name)
            .map(|st| st.played)
            .unwrap_or(0)
            + 1;
        let other_ge = self
            .state
            .hand_stats
            .iter()
            .any(|(nm, st)| nm != target_name && st.visible && st.played >= next_played);
        !other_ge
    }
    /// Raw `Engine::step` action index for selling held consumable `slot` (`26..=27` or `96..=101`).
    #[inline]
    pub fn sell_consumable_raw_action(&self, slot: usize) -> Option<usize> {
        if slot >= self.state.consumables.len() || slot >= 8 {
            return None;
        }
        if slot < 2 {
            Some(26 + slot)
        } else {
            Some(96 + (slot - 2))
        }
    }
    /// True iff `sc` is a Shop consumable legally usable right now via `Buy & Use` (`86 + sc.slot`).
    #[inline]
    pub fn can_buy_and_use_shop_consumable(&self, sc: &crate::types::ShopCard) -> bool {
        if self.state.phase != Phase::Shop
            || self.state.open_pack.is_some()
            || sc.slot >= crate::SHOP_LIMIT
        {
            return false;
        }
        if !self.can_afford(sc.buy_cost()) {
            return false;
        }
        match &sc.item {
            crate::types::ShopItemKind::Consumable(c) => {
                self.can_use_consumable_id(&c.consumable_id, &c.set, false, false)
            }
            _ => false,
        }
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

    /// Unordered per-color seal counts `[Blue, Red, Purple, Gold]` in `master_deck` (strictly visible info).
    pub fn master_deck_seal_counts(&self) -> [u16; 4] {
        let mut sc = [0_u16; 4];
        for c in &self.state.master_deck {
            if let Some(ref s) = c.seal {
                match s.as_str() {
                    "Blue" => sc[0] += 1,
                    "Red" => sc[1] += 1,
                    "Purple" => sc[2] += 1,
                    "Gold" => sc[3] += 1,
                    _ => {}
                }
            }
        }
        sc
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

    /// Pure, deterministic, zero-RNG, zero-clone visible-info preview of playing `slot_mask`.
    /// When `respect_face_down` is true:
    /// - Flipped playing cards (`The Wheel`/`House`/`Mark`/`Fish`) are NEVER inspected.
    /// - Flipped Jokers (`Amber Acorn`) are evaluated in canonical `sort_id` order with
    ///   `Blueprint`/`Brainstorm` copy readout suppressed so hidden shuffle order never leaks!
    pub fn preview_play(&self, slot_mask: u16, respect_face_down: bool) -> PlayPreview {
        let out = PlayPreview {
            slot_mask,
            ..Default::default()
        };
        let avail = &self.state.available;
        let avail_len = avail.len();
        if self.state.phase != Phase::Blind
            || self.state.open_pack.is_some()
            || self.state.plays <= 0
            || avail_len == 0
        {
            return out;
        }
        let valid_bits: u16 = if avail_len >= 16 {
            u16::MAX
        } else {
            (1_u16 << avail_len) - 1
        };
        if (slot_mask & !valid_bits) != 0 {
            return out;
        }
        let n = slot_mask.count_ones() as usize;
        if n == 0 || n > 5 {
            return out;
        }
        // Cerulean Bell: forced card must be included!
        if !self.state.boss_blind_disabled
            && self.state.active_boss_effect == Some(BossEffect::CeruleanBell)
        {
            if let Some(fp) = avail.iter().position(|c| c.forced_selection) {
                if fp >= 16 || (slot_mask & (1_u16 << fp)) == 0 {
                    return out;
                }
            }
        }

        let mut played_slots = [0_usize; 5];
        let mut pn = 0_usize;
        let mut held_slots = [0_usize; 16];
        let mut hn = 0_usize;
        let mut total_held = 0_usize;
        let mut face_down_played = 0_u8;
        for (i, c) in avail.iter().enumerate().take(16) {
            if (slot_mask & (1_u16 << i)) != 0 {
                if c.face_down {
                    face_down_played += 1;
                }
                if !(respect_face_down && c.face_down) && pn < 5 {
                    played_slots[pn] = i;
                    pn += 1;
                }
            } else {
                total_held += 1;
                if !(respect_face_down && c.face_down) && hn < 16 {
                    held_slots[hn] = i;
                    hn += 1;
                }
            }
        }
        if avail_len > 16 {
            total_held += avail_len - 16;
        }
        self.preview_play_with_slot_orders(
            slot_mask,
            n,
            total_held,
            face_down_played,
            &played_slots[..pn],
            &held_slots[..hn],
            respect_face_down,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn preview_play_with_slot_orders(
        &self,
        slot_mask: u16,
        n: usize,
        total_held: usize,
        face_down_played: u8,
        played_slots: &[usize],
        held_slots: &[usize],
        respect_face_down: bool,
    ) -> PlayPreview {
        let mut out = PlayPreview {
            slot_mask,
            legal: true,
            num_cards: n as u8,
            face_down_played,
            ..Default::default()
        };
        let avail = &self.state.available;
        let pn = played_slots.len();
        if pn == 0 {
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

        let mut played_refs: [&CardInstance; 5] = [&avail[played_slots[0]]; 5];
        for i in 1..pn {
            played_refs[i] = &avail[played_slots[i]];
        }
        let flags = self.hand_eval_flags();
        let eval = evaluate_hand_refs_mask(&played_refs[..pn], &flags);
        let hand_idx = eval.top_hand as usize;
        let hand_key = HAND_KEYS[hand_idx];
        let hand_name = HAND_NAMES[hand_idx];
        out.hand_idx = hand_idx as u8;
        out.scoring_count = eval.scoring_mask.count_ones() as u8;

        // Amber Acorn anti-leak: canonicalize joker order by `sort_id` and suppress Blueprint/Brainstorm copying!
        const MAX_FJ: usize = 32;
        let jokers = &self.state.jokers;
        let nj = jokers.len().min(MAX_FJ);
        let hide_joker_order = respect_face_down && jokers.iter().any(|j| j.face_down);
        let mut j_order = [0_usize; MAX_FJ];
        for i in 0..nj {
            j_order[i] = i;
        }
        if hide_joker_order && nj > 1 {
            j_order[..nj].sort_unstable_by_key(|&i| jokers[i].sort_id);
        }

        let resolve_slot = |raw_slot: usize| -> Option<(usize, bool)> {
            if hide_joker_order {
                let j = jokers.get(raw_slot)?;
                if j.debuffed || matches!(j.joker_id.as_str(), "j_blueprint" | "j_brainstorm") {
                    return None;
                }
                Some((raw_slot, false))
            } else {
                resolve_copy_target(jokers, raw_slot, |id| self.is_joker_blueprint_compat(id))
            }
        };

        // Check Boss debuff_hand (Psychic / Eye / Mouth / Arm / Ox)
        let mut arm_drop = false;
        let mut ox_wipe = false;
        let mut boss_triggered_local = false;
        let active_boss = if self.state.boss_blind_disabled {
            None
        } else {
            self.state.active_boss_effect
        };
        let mut money = self.state.money;
        if active_boss == Some(BossEffect::TheTooth) {
            money -= n as i32;
        }
        match active_boss {
            Some(BossEffect::ThePsychic) if n < 5 => {
                out.hand_debuffed = true;
                let mats = (0..nj)
                    .filter(|&k| {
                        resolve_slot(j_order[k])
                            .is_some_and(|(t, _)| jokers[t].joker_id == "j_matador")
                    })
                    .count() as i32;
                out.det_money = (money + mats * 8) - self.state.money;
                out.expected_money = out.det_money as f64;
                return out;
            }
            Some(BossEffect::TheEye) if self.state.boss_hand_types_played.contains(hand_key) => {
                out.hand_debuffed = true;
                let mats = (0..nj)
                    .filter(|&k| {
                        resolve_slot(j_order[k])
                            .is_some_and(|(t, _)| jokers[t].joker_id == "j_matador")
                    })
                    .count() as i32;
                out.det_money = (money + mats * 8) - self.state.money;
                out.expected_money = out.det_money as f64;
                return out;
            }
            Some(BossEffect::TheMouth) => {
                if let Some(ref only) = self.state.boss_forced_hand_type {
                    if only != hand_key {
                        out.hand_debuffed = true;
                        let mats = (0..nj)
                            .filter(|&k| {
                                resolve_slot(j_order[k])
                                    .is_some_and(|(t, _)| jokers[t].joker_id == "j_matador")
                            })
                            .count() as i32;
                        out.det_money = (money + mats * 8) - self.state.money;
                        out.expected_money = out.det_money as f64;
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
            _ => {}
        }
        if ox_wipe {
            money = 0;
        }
        // Pre-scoring money for Vagabond (post-Tooth & post-Ox, before deferred scoring dollars!)
        let pre_scoring_money = money;

        let hands_left_after = self.state.plays - 1;
        let probs = self.probabilities_normal();
        let pareidolia = self.has_active_joker("j_pareidolia");
        let smeared = flags.smeared;
        let played_total_after = self.hand_played_by_idx(hand_idx) + 1;
        let played_round_after = self
            .state
            .hand_stats
            .get(hand_name)
            .map(|s| s.played_this_round + 1)
            .unwrap_or(1);

        // Zero-clone stack overrides for mutable joker stats `(chips, mult, x_mult)`.
        let mut sim_stats = [(0.0_f64, 0.0_f64, 1.0_f64); MAX_FJ];
        let mut has_deck_tally_joker = false;
        let mut has_enh_mutator = false;
        let mut has_lucky_cat = false;
        let mut ramen_eaten = [false; MAX_FJ];
        for i in 0..nj {
            let j = &jokers[i];
            match j.joker_id.as_str() {
                "j_wee" | "j_castle" | "j_square" | "j_runner" | "j_ice_cream" => {
                    sim_stats[i].0 = j.runtime_state.get("chips").copied().unwrap_or(0.0);
                }
                "j_ceremonial" | "j_trousers" | "j_ride_the_bus" | "j_flash" | "j_popcorn"
                | "j_green_joker" | "j_red_card" => {
                    sim_stats[i].1 = j.runtime_state.get("mult").copied().unwrap_or(0.0);
                }
                "j_constellation" | "j_madness" | "j_vampire" | "j_hologram" | "j_obelisk"
                | "j_lucky_cat" | "j_campfire" | "j_hit_the_road" | "j_glass" | "j_caino"
                | "j_yorick" | "j_ramen" => {
                    sim_stats[i].2 = j.runtime_state.get("x_mult").copied().unwrap_or(1.0);
                    if j.joker_id == "j_vampire" {
                        has_enh_mutator = true;
                    }
                    if j.joker_id == "j_lucky_cat" {
                        has_lucky_cat = true;
                    }
                }
                "j_midas_mask" => has_enh_mutator = true,
                "j_stone" | "j_steel_joker" | "j_drivers_license" => has_deck_tally_joker = true,
                _ => {}
            }
        }

        // The Hook deterministic `press_play` discard penalties (Green Joker -1, Ramen -0.01*k)
        if active_boss == Some(BossEffect::TheHook) && total_held > 0 {
            let hook_cnt = total_held.min(2);
            for i in 0..nj {
                if jokers[i].debuffed {
                    continue;
                }
                if jokers[i].joker_id == "j_green_joker" {
                    sim_stats[i].1 = (sim_stats[i].1 - 1.0).max(0.0);
                } else if jokers[i].joker_id == "j_ramen" {
                    let drop = 0.01 * (hook_cnt as f64);
                    if sim_stats[i].2 - drop <= 1.0 + 1e-9 {
                        sim_stats[i].2 = 1.0;
                        ramen_eaten[i] = true;
                    } else {
                        sim_stats[i].2 -= drop;
                    }
                }
            }
        }

        // Track card enhancement & debuff overrides on stack (0=original, 1=m_gold, 2=stripped)
        let mut enh_ov = [0_u8; 5];
        let mut debuff_ov = [false; 5];
        for i in 0..pn {
            debuff_ov[i] = played_refs[i].debuffed;
        }
        let eff_enh = |i: usize, ov: &[u8; 5]| -> Option<&str> {
            match ov[i] {
                1 => Some("m_gold"),
                2 => None,
                _ => played_refs[i].enhancement.as_deref(),
            }
        };

        let mut stone_delta = 0_i32;
        let mut steel_delta = 0_i32;
        let mut enh_delta = 0_i32;
        let mut dna_copies = 0_usize;
        let mut space_triggers = 0_usize;

        // `context.before` Jokers
        for k in 0..nj {
            let raw_slot = j_order[k];
            if ramen_eaten[raw_slot] {
                continue;
            }
            let Some((target, is_bp)) = resolve_slot(raw_slot) else {
                continue;
            };
            match jokers[target].joker_id.as_str() {
                "j_trousers" if !is_bp && (eval.contains(2) || eval.contains(6)) => {
                    sim_stats[target].1 += 2.0;
                }
                "j_space" => space_triggers += 1,
                "j_square" if !is_bp && n == 4 => {
                    sim_stats[target].0 += 4.0;
                }
                "j_runner" if !is_bp && eval.contains(4) => {
                    sim_stats[target].0 += 15.0;
                }
                "j_midas_mask" if !is_bp => {
                    let mut bits = eval.scoring_mask;
                    while bits != 0 {
                        let si = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let is_stone_now = eff_enh(si, &enh_ov) == Some("m_stone");
                        let is_face_now = !debuff_ov[si]
                            && (pareidolia || (!is_stone_now && played_refs[si].rank.is_face()));
                        if is_face_now {
                            let prev = eff_enh(si, &enh_ov);
                            if prev.is_none() {
                                enh_delta += 1;
                            }
                            if prev == Some("m_stone") {
                                stone_delta -= 1;
                            } else if prev == Some("m_steel") {
                                steel_delta -= 1;
                            }
                            enh_ov[si] = 1;
                            let mut tmp = played_refs[si].clone();
                            tmp.enhancement = Some("m_gold".to_string());
                            debuff_ov[si] = self.is_card_debuffed(&tmp);
                        }
                    }
                }
                "j_vampire" if !is_bp => {
                    let mut st = 0.0;
                    let mut bits = eval.scoring_mask;
                    while bits != 0 {
                        let si = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        if let Some(prev) = eff_enh(si, &enh_ov) {
                            if !debuff_ov[si] {
                                enh_delta -= 1;
                                if prev == "m_stone" {
                                    stone_delta -= 1;
                                } else if prev == "m_steel" {
                                    steel_delta -= 1;
                                }
                                enh_ov[si] = 2;
                                let mut tmp = played_refs[si].clone();
                                tmp.enhancement = None;
                                debuff_ov[si] = self.is_card_debuffed(&tmp);
                                st += 1.0;
                            }
                        }
                    }
                    if st > 0.0 {
                        sim_stats[target].2 += 0.1 * st;
                    }
                }
                "j_todo_list" if self.todo_target_for_joker(&jokers[target]) == Some(hand_key) => {
                    money += 4;
                    out.matches_todo = true;
                }
                "j_dna" if self.state.hands_played_this_round == 0 && n == 1 => {
                    dna_copies += 1;
                    let c0 = played_refs[0];
                    if let Some(e) = eff_enh(0, &enh_ov) {
                        enh_delta += 1;
                        if e == "m_stone" {
                            stone_delta += 1;
                        } else if e == "m_steel" {
                            steel_delta += 1;
                        }
                    } else if c0.enhancement.is_some() && enh_ov[0] == 0 {
                        // already covered above
                    }
                    for hi in 0..nj {
                        if !jokers[hi].debuffed && jokers[hi].joker_id == "j_hologram" {
                            sim_stats[hi].2 += 0.25;
                        }
                    }
                }
                "j_ride_the_bus" if !is_bp => {
                    let mut any_face = false;
                    let mut bits = eval.scoring_mask;
                    while bits != 0 {
                        let si = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let is_stone_now = eff_enh(si, &enh_ov) == Some("m_stone");
                        if !debuff_ov[si]
                            && (pareidolia || (!is_stone_now && played_refs[si].rank.is_face()))
                        {
                            any_face = true;
                            break;
                        }
                    }
                    if any_face {
                        sim_stats[target].1 = 0.0;
                    } else {
                        sim_stats[target].1 += 1.0;
                    }
                }
                "j_obelisk" if !is_bp => {
                    let other_ge = self
                        .state
                        .hand_stats
                        .iter()
                        .any(|(nm, st)| nm != hand_name && st.visible && st.played >= played_total_after);
                    if !other_ge {
                        sim_stats[target].2 = 1.0;
                    } else {
                        sim_stats[target].2 += 0.2;
                    }
                }
                "j_green_joker" if !is_bp => {
                    sim_stats[target].1 += 1.0;
                }
                _ => {}
            }
        }

        // Base chips & mult (accounting for The Arm -1 level & Space Joker!)
        let hspec = self.ruleset.hand_specs.iter().find(|h| h.key == hand_key);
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
        let p_space = (probs / 4.0).min(1.0);
        if space_triggers > 0 && p_space >= 1.0 {
            chips += (space_triggers as f64) * lvl_c;
            mult += (space_triggers as f64) * lvl_m;
        }
        let mut exp_chips = if p_space >= 1.0 {
            chips
        } else {
            chips + (space_triggers as f64) * p_space * lvl_c
        };
        let mut exp_mult = if p_space >= 1.0 {
            mult
        } else {
            mult + (space_triggers as f64) * p_space * lvl_m
        };

        if active_boss == Some(BossEffect::TheFlint) {
            chips = (chips * 0.5 + 0.5).floor().max(0.0);
            mult = (mult * 0.5 + 0.5).floor().max(1.0);
            exp_chips = (exp_chips * 0.5 + 0.5).floor().max(0.0);
            exp_mult = (exp_mult * 0.5 + 0.5).floor().max(1.0);
            boss_triggered_local = true;
        }

        let mut first_face_id: Option<u32> = None;
        let mut first_scoring_id: Option<u32> = None;
        {
            let mut bits = eval.scoring_mask;
            while bits != 0 {
                let si = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let c = played_refs[si];
                if first_scoring_id.is_none() {
                    first_scoring_id = Some(c.card_id);
                }
                if first_face_id.is_none() {
                    let is_st = eff_enh(si, &enh_ov) == Some("m_stone");
                    if !debuff_ov[si] && (pareidolia || (!is_st && c.rank.is_face())) {
                        first_face_id = Some(c.card_id);
                    }
                }
            }
        }
        let mut exp_extra_money = 0.0_f64;
        let mut exp_lucky_cat_add = 0.0_f64;
        let p_lucky_m = (probs / 5.0).min(1.0);
        let p_lucky_d = (probs / 15.0).min(1.0);
        let p_lucky_any = 1.0 - (1.0 - p_lucky_m) * (1.0 - p_lucky_d);
        let p_half = (probs / 2.0).min(1.0);

        // Per-scoring-card pass
        let mut bits = eval.scoring_mask;
        while bits != 0 {
            let si = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let c = played_refs[si];
            let enh = eff_enh(si, &enh_ov);
            let is_stone = enh == Some("m_stone");
            let is_wild = enh == Some("m_wild");
            let is_deb = debuff_ov[si];
            let is_face = !is_deb && (pareidolia || (!is_stone && c.rank.is_face()));
            if is_face {
                out.face_played = out.face_played.saturating_add(1);
            }
            if is_deb {
                boss_triggered_local = true;
                out.debuffed_played = out.debuffed_played.saturating_add(1);
                continue;
            }
            let rid = if is_stone {
                -(c.card_id as i32) - 100
            } else {
                c.rank.vanilla_id()
            };
            let is_first_sc = Some(c.card_id) == first_scoring_id;
            let mut reps = usize::from(c.seal.as_deref() == Some("Red"));
            for k in 0..nj {
                let raw_slot = j_order[k];
                if let Some((t, _)) = resolve_slot(raw_slot) {
                    match jokers[t].joker_id.as_str() {
                        "j_sock_and_buskin" if is_face => reps += 1,
                        "j_hanging_chad" if is_first_sc => reps += 2,
                        "j_dusk" if hands_left_after == 0 => reps += 1,
                        "j_selzer" => reps += 1,
                        "j_hack" if matches!(rid, 2 | 3 | 4 | 5) => reps += 1,
                        _ => {}
                    }
                }
            }
            out.retrigger_total = out.retrigger_total.saturating_add(reps as u8);
            match enh {
                Some("m_glass") => out.glass_count += 1,
                Some("m_lucky") => out.lucky_count += 1,
                _ => {}
            }
            let base_chip = if is_stone { 0 } else { c.rank.chip_value() };
            let mut perma = c.perma_bonus;
            let matches_suit_now = |target: Suit| -> bool {
                if is_stone {
                    return false;
                }
                if is_wild {
                    return true;
                }
                if smeared && c.suit.is_red() == target.is_red() {
                    return true;
                }
                c.suit == target
            };
            for _ in 0..(1 + reps) {
                let cv = (base_chip + perma) as f64;
                chips += cv;
                exp_chips += cv;
                let mut lucky_guaranteed = false;
                match enh {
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
                        if p_lucky_m >= 1.0 {
                            mult += 20.0;
                            exp_mult += 20.0;
                            lucky_guaranteed = true;
                        } else {
                            exp_mult += 20.0 * p_lucky_m;
                        }
                        if p_lucky_d >= 1.0 {
                            money += 20;
                            lucky_guaranteed = true;
                        } else {
                            exp_extra_money += 20.0 * p_lucky_d;
                        }
                        if has_lucky_cat && !lucky_guaranteed {
                            exp_lucky_cat_add += 0.25 * p_lucky_any;
                        }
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
                for k in 0..nj {
                    let raw_slot = j_order[k];
                    if ramen_eaten[raw_slot] {
                        continue;
                    }
                    let Some((target, is_bp)) = resolve_slot(raw_slot) else {
                        continue;
                    };
                    match jokers[target].joker_id.as_str() {
                        "j_hiker" => perma += 5,
                        "j_lucky_cat" if lucky_guaranteed && !is_bp => {
                            sim_stats[target].2 += 0.25;
                        }
                        "j_wee" if rid == 2 && !is_bp => {
                            sim_stats[target].0 += 8.0;
                        }
                        "j_photograph" if Some(c.card_id) == first_face_id => {
                            mult *= 2.0;
                            exp_mult *= 2.0;
                        }
                        "j_idol"
                            if rid == self.state.idol_rank.vanilla_id()
                                && matches_suit_now(self.state.idol_suit) =>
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
                        "j_ticket" if enh == Some("m_gold") => money += 4,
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
                            if p_half >= 1.0 {
                                money += 2;
                            } else {
                                exp_extra_money += 2.0 * p_half;
                            }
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
                        "j_greedy_joker" if matches_suit_now(Suit::Diamonds) => {
                            mult += 3.0;
                            exp_mult += 3.0;
                        }
                        "j_lusty_joker" if matches_suit_now(Suit::Hearts) => {
                            mult += 3.0;
                            exp_mult += 3.0;
                        }
                        "j_wrathful_joker" if matches_suit_now(Suit::Spades) => {
                            mult += 3.0;
                            exp_mult += 3.0;
                        }
                        "j_gluttenous_joker" if matches_suit_now(Suit::Clubs) => {
                            mult += 3.0;
                            exp_mult += 3.0;
                        }
                        "j_rough_gem" if matches_suit_now(Suit::Diamonds) => {
                            money += 1;
                        }
                        "j_onyx_agate" if matches_suit_now(Suit::Clubs) => {
                            mult += 7.0;
                            exp_mult += 7.0;
                        }
                        "j_arrowhead" if matches_suit_now(Suit::Spades) => {
                            chips += 50.0;
                            exp_chips += 50.0;
                        }
                        "j_bloodstone" if matches_suit_now(Suit::Hearts) => {
                            if p_half >= 1.0 {
                                mult *= 1.5;
                                exp_mult *= 1.5;
                            } else {
                                exp_mult *= 1.0 + 0.5 * p_half;
                            }
                        }
                        "j_ancient" if matches_suit_now(self.state.ancient_suit) => {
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

        // Held-in-hand pass (build zero-alloc ref slice + optional DNA synthetic copies sorted via vanilla sort!)
        let mut dna_cards: Vec<CardInstance> = Vec::new();
        let mut held_refs: Vec<&CardInstance> = Vec::with_capacity(held_slots.len() + dna_copies);
        for &hs in held_slots {
            held_refs.push(&avail[hs]);
        }
        if dna_copies > 0 {
            let by_suit = self.state.hand_sort_mode == crate::types::HandSortMode::SuitDesc;
            for d in 0..dna_copies {
                let mut cp = played_refs[0].clone();
                if enh_ov[0] == 1 {
                    cp.enhancement = Some("m_gold".to_string());
                } else if enh_ov[0] == 2 {
                    cp.enhancement = None;
                }
                cp.debuffed = debuff_ov[0];
                let synth_id = self.state.next_card_id.wrapping_add(d as u32);
                cp.card_id = synth_id;
                cp.sort_id = synth_id;
                dna_cards.push(cp);
            }
            for dc in &dna_cards {
                held_refs.push(dc);
            }
            held_refs.sort_by(|a, b| {
                b.vanilla_nominal(by_suit)
                    .total_cmp(&a.vanilla_nominal(by_suit))
            });
        }

        let mime_reps = (0..nj)
            .filter(|&k| {
                resolve_slot(j_order[k]).is_some_and(|(t, _)| jokers[t].joker_id == "j_mime")
            })
            .count();
        let raised_id = {
            let mut best = 15_i32;
            let mut ch = None;
            for c in &held_refs {
                if !c.is_stone() && c.rank.vanilla_id() <= best {
                    best = c.rank.vanilla_id();
                    ch = Some(c.card_id);
                }
            }
            ch
        };
        for hc in &held_refs {
            if !hc.debuffed && hc.enhancement.as_deref() == Some("m_steel") {
                out.steel_held += 1;
            }
            if !hc.debuffed && hc.enhancement.as_deref() == Some("m_gold") {
                out.gold_held += 1;
            }
            let red = usize::from(!hc.debuffed && hc.seal.as_deref() == Some("Red"));
            let passes = 1 + red + mime_reps;
            let hrid = hc.effective_rank_id();
            let hf = hc.is_face_with_pareidolia(pareidolia, false);
            for pass in 0..passes {
                let mut det_trig = false;
                if !hc.debuffed && hc.enhancement.as_deref() == Some("m_steel") {
                    mult *= 1.5;
                    exp_mult *= 1.5;
                    det_trig = true;
                }
                for k in 0..nj {
                    let raw_slot = j_order[k];
                    if ramen_eaten[raw_slot] {
                        continue;
                    }
                    let Some((target, _)) = resolve_slot(raw_slot) else {
                        continue;
                    };
                    match jokers[target].joker_id.as_str() {
                        "j_shoot_the_moon" if !hc.debuffed && hrid == 12 => {
                            mult += 13.0;
                            exp_mult += 13.0;
                            det_trig = true;
                        }
                        "j_baron" if !hc.debuffed && hrid == 13 => {
                            mult *= 1.5;
                            exp_mult *= 1.5;
                            det_trig = true;
                        }
                        "j_reserved_parking" if !hc.debuffed && hf => {
                            if p_half >= 1.0 {
                                money += 1;
                                det_trig = true;
                            } else if pass == 0 || det_trig {
                                exp_extra_money += p_half;
                            } else {
                                // Only retriggers if pass 0 hit (prob = p_half)
                                exp_extra_money += p_half * p_half;
                            }
                        }
                        "j_raised_fist" if !hc.debuffed && Some(hc.card_id) == raised_id => {
                            let b = (2 * hc.chip_value()) as f64;
                            mult += b;
                            exp_mult += b;
                            det_trig = true;
                        }
                        _ => {}
                    }
                }
                if pass == 0 && !det_trig && !(hf && !hc.debuffed) {
                    break;
                }
            }
        }

        // Optional deck tally override when `j_midas_mask`/`j_vampire`/`j_dna` mutated enhancements
        let deck_tallies = if has_deck_tally_joker && (has_enh_mutator || dna_copies > 0) {
            let mut st = 0_i32;
            let mut sl = 0_i32;
            let mut en = 0_i32;
            for mc in &self.state.master_deck {
                if let Some(ref e) = mc.enhancement {
                    en += 1;
                    if e == "m_stone" {
                        st += 1;
                    } else if e == "m_steel" {
                        sl += 1;
                    }
                }
            }
            Some((
                (st + stone_delta).max(0) as usize,
                (sl + steel_delta).max(0) as usize,
                (en + enh_delta).max(0) as usize,
            ))
        } else {
            None
        };

        // Joker pass (ONCE per Joker, exact left-to-right or sort_id under Amber Acorn!)
        let baseball_count = (0..nj)
            .filter(|&k| {
                resolve_slot(j_order[k]).is_some_and(|(t, _)| jokers[t].joker_id == "j_baseball")
            })
            .count();
        let mut modified_cards: Vec<CardInstance> = Vec::new();
        let mut scoring_refs: [&CardInstance; 5] = [played_refs[0]; 5];
        let mut sn = 0_usize;
        if has_enh_mutator && enh_ov.iter().any(|&v| v != 0) {
            let mut sb = eval.scoring_mask;
            while sb != 0 {
                let si = sb.trailing_zeros() as usize;
                sb &= sb - 1;
                let mut cp = played_refs[si].clone();
                if enh_ov[si] == 1 {
                    cp.enhancement = Some("m_gold".to_string());
                } else if enh_ov[si] == 2 {
                    cp.enhancement = None;
                }
                cp.debuffed = debuff_ov[si];
                modified_cards.push(cp);
            }
            for mc in &modified_cards {
                scoring_refs[sn] = mc;
                sn += 1;
            }
        } else {
            let mut sb = eval.scoring_mask;
            while sb != 0 {
                let si = sb.trailing_zeros() as usize;
                sb &= sb - 1;
                scoring_refs[sn] = played_refs[si];
                sn += 1;
            }
        }
        let full_deck_len = self.state.master_deck.len() + dna_copies;
        let j_limit = self.effective_joker_slot_limit();
        for k in 0..nj {
            let raw_slot = j_order[k];
            if ramen_eaten[raw_slot] {
                continue;
            }
            let own = &jokers[raw_slot];
            if !own.debuffed {
                match own.edition.as_deref() {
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
                if let Some((target, is_bp)) = resolve_slot(raw_slot) {
                    let tj = &jokers[target];
                    let mis_det = if tj.joker_id == "j_misprint" {
                        Some(0.0)
                    } else {
                        None
                    };
                    let (dc, dm, xm, mut dd, _) = self.compute_joker_main_effect(
                        tj,
                        is_bp,
                        jokers,
                        j_limit,
                        smeared,
                        self.state.discards,
                        Some(sim_stats[target]),
                        deck_tallies,
                        eval.contained_mask,
                        n,
                        &scoring_refs[..sn],
                        &held_refs,
                        money,
                        pre_scoring_money,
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
                    let exp_xm = if tj.joker_id == "j_lucky_cat" && exp_lucky_cat_add > 0.0 {
                        (xm + exp_lucky_cat_add).max(1.0)
                    } else {
                        xm
                    };
                    exp_mult *= exp_xm;
                    money += dd;
                }
                if own.edition.as_deref() == Some("e_polychrome") {
                    mult *= 1.5;
                    exp_mult *= 1.5;
                }
            }
            // Baseball Card triggers on Uncommon Jokers even when debuffed (`state_events.lua`).
            if own.rarity == 2 && own.joker_id != "j_baseball" && baseball_count > 0 {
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

    /// Compute the optimal **legal, visible-information-only** hand rearrangement before playing
    /// `slot_mask`. Never inspects or moves `face_down` playing cards, and respects `Amber Acorn`
    /// face-down Jokers via `preview_play(..., true)`.
    ///
    /// Returns `Some((perm, new_slot_mask, best_preview))` ONLY when reordering strictly improves
    /// `(expected_score, det_score, expected_money)` over the current hand order!
    pub fn compute_best_visible_hand_order_for_play(
        &self,
        slot_mask: u16,
    ) -> Option<(Vec<usize>, u16, PlayPreview)> {
        let avail = &self.state.available;
        let len = avail.len();
        if self.state.phase != Phase::Blind
            || self.state.open_pack.is_some()
            || self.state.plays <= 0
            || len <= 1
        {
            return None;
        }
        let n = slot_mask.count_ones() as usize;
        if n == 0 || n > 5 || len > 16 {
            return None;
        }
        let mut played_up = [0_usize; 5];
        let mut pn = 0_usize;
        let mut held_up = [0_usize; 16];
        let mut hn = 0_usize;
        let mut total_held = 0_usize;
        let mut fd_played = 0_u8;
        for (i, c) in avail.iter().enumerate() {
            if (slot_mask & (1_u16 << i)) != 0 {
                if c.face_down {
                    fd_played += 1;
                } else if pn < 5 {
                    played_up[pn] = i;
                    pn += 1;
                }
            } else {
                total_held += 1;
                if !c.face_down && hn < 16 {
                    held_up[hn] = i;
                    hn += 1;
                }
            }
        }
        let hide_jokers = self.state.jokers.iter().any(|j| j.face_down);
        let has_j = |id: &str| {
            self.state
                .jokers
                .iter()
                .any(|j| !j.debuffed && j.joker_id == id)
        };
        // Fast-path: check if played card order or held card order can possibly matter!
        let played_can_matter = pn >= 2
            && (played_up[..pn].iter().any(|&i| {
                let c = &avail[i];
                !c.debuffed
                    && (matches!(c.enhancement.as_deref(), Some("m_glass" | "m_mult" | "m_lucky"))
                        || c.edition.as_deref() == Some("e_polychrome")
                        || c.seal.as_deref() == Some("Gold"))
            }) || (!hide_jokers
                && (has_j("j_photograph")
                    || has_j("j_hanging_chad")
                    || has_j("j_triboulet")
                    || has_j("j_ancient")
                    || has_j("j_bloodstone")
                    || has_j("j_idol")
                    || has_j("j_vampire")
                    || has_j("j_midas_mask")
                    || has_j("j_hiker")
                    || has_j("j_ticket"))));

        let held_has_add = !hide_jokers && (has_j("j_shoot_the_moon") || has_j("j_raised_fist"));
        let held_has_mul = held_up[..hn]
            .iter()
            .any(|&i| !avail[i].debuffed && avail[i].enhancement.as_deref() == Some("m_steel"))
            || (!hide_jokers && has_j("j_baron"));
        let held_can_matter = hn >= 2
            && (held_has_add && held_has_mul || (!hide_jokers && has_j("j_raised_fist")));

        if !played_can_matter && !held_can_matter {
            return None;
        }

        let base = self.preview_play_with_slot_orders(
            slot_mask,
            n,
            total_held,
            fd_played,
            &played_up[..pn],
            &held_up[..hn],
            true,
        );
        if !base.legal || base.hand_debuffed {
            return None;
        }

        // 1. Optimal held order (deterministic: additive left, neutral middle, multiplicative right;
        //    for Raised Fist ties, place non-debuffed Red Seal card rightmost among tied lowest!).
        let mut best_held = held_up;
        if held_can_matter {
            let has_stm = !hide_jokers && has_j("j_shoot_the_moon");
            let has_baron = !hide_jokers && has_j("j_baron");
            let has_rf = !hide_jokers && has_j("j_raised_fist");
            let min_rank = if has_rf {
                held_up[..hn]
                    .iter()
                    .filter(|&&i| !avail[i].is_stone())
                    .map(|&i| avail[i].rank.vanilla_id())
                    .min()
                    .unwrap_or(99)
            } else {
                99
            };
            let held_bucket = |idx: usize| -> (u8, u8, usize) {
                let c = &avail[idx];
                if c.debuffed {
                    // Debuffed tied-lowest card must go LEFT of healthy tied-lowest so Raised Fist skips it!
                    let sub = if has_rf && !c.is_stone() && c.rank.vanilla_id() == min_rank {
                        0
                    } else {
                        1
                    };
                    return (0, sub, idx);
                }
                let is_steel = c.enhancement.as_deref() == Some("m_steel");
                let is_mul = is_steel || (has_baron && !c.is_stone() && c.rank == Rank::King);
                let is_rf_tie = has_rf && !c.is_stone() && c.rank.vanilla_id() == min_rank;
                let is_stm = has_stm && !c.is_stone() && c.rank == Rank::Queen;
                let red = u8::from(c.seal.as_deref() == Some("Red"));
                if is_rf_tie && !is_mul {
                    (1, red, idx)
                } else if is_stm && !is_mul {
                    (1, 2 + red, idx)
                } else if (is_stm || is_rf_tie) && is_mul {
                    // Both additive & multiplicative: after pure additive, before pure multiplicative!
                    (3, red, idx)
                } else if is_mul {
                    (4, red, idx)
                } else {
                    (2, 0, idx)
                }
            };
            best_held[..hn].sort_by_key(|&i| held_bucket(i));
        }

        // 2. Optimal played order via Heap's permutation algorithm over face-up played slots (<= 5! = 120).
        let is_better = |cand: &PlayPreview, cur: &PlayPreview| -> bool {
            if cand.expected_score > cur.expected_score + 0.5 {
                return true;
            }
            if (cand.expected_score - cur.expected_score).abs() <= 0.5 {
                if cand.det_score > cur.det_score + 0.5 {
                    return true;
                }
                if (cand.det_score - cur.det_score).abs() <= 0.5
                    && cand.expected_money > cur.expected_money + 1e-4
                {
                    return true;
                }
            }
            false
        };

        let mut best_played = played_up;
        let mut best_prev = if held_can_matter && best_held[..hn] != held_up[..hn] {
            let p = self.preview_play_with_slot_orders(
                slot_mask,
                n,
                total_held,
                fd_played,
                &played_up[..pn],
                &best_held[..hn],
                true,
            );
            if is_better(&p, &base) {
                p
            } else {
                best_held = held_up;
                base
            }
        } else {
            base
        };

        if played_can_matter {
            // Skip duplicate-effect permutations via quick fast check: only run full search if >=2 cards differ.
            let mut cur_p = played_up;
            let mut c_state = [0_usize; 5];
            let mut i = 0_usize;
            while i < pn {
                if c_state[i] < i {
                    if i % 2 == 0 {
                        cur_p.swap(0, i);
                    } else {
                        cur_p.swap(c_state[i], i);
                    }
                    let pv = self.preview_play_with_slot_orders(
                        slot_mask,
                        n,
                        total_held,
                        fd_played,
                        &cur_p[..pn],
                        &best_held[..hn],
                        true,
                    );
                    if is_better(&pv, &best_prev) {
                        best_prev = pv;
                        best_played = cur_p;
                    }
                    c_state[i] += 1;
                    i = 0;
                } else {
                    c_state[i] = 0;
                    i += 1;
                }
            }
        }

        if !is_better(&best_prev, &base) {
            return None;
        }

        // Reconstruct full hand permutation keeping every `face_down` card pinned at its original slot!
        // Face-up played slots are reassigned in `best_played` order (so relative left-to-right order matches!),
        // and face-up held slots are reassigned in `best_held` order — leaving `slot_mask` completely unchanged!
        let mut perm: Vec<usize> = (0..len).collect();
        for k in 0..pn {
            perm[played_up[k]] = best_played[k];
        }
        for k in 0..hn {
            perm[held_up[k]] = best_held[k];
        }
        best_prev.slot_mask = slot_mask;
        Some((perm, slot_mask, best_prev))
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
        let has_half = has_j("j_half");
        let hyp_neg = jokers
            .iter()
            .filter(|j| j.edition.as_deref() == Some("e_negative"))
            .count();
        let hyp_joker_limit = self.state.joker_slot_limit + hyp_neg;
        let held_refs: [&CardInstance; 3] = [&held[0], &held[1], &held[2]];
        let mime = (0..jokers.len())
            .filter(|&slot| {
                resolve_copy_target(jokers, slot, |id| self.is_joker_blueprint_compat(id))
                    .is_some_and(|(t, _)| jokers[t].joker_id == "j_mime")
            })
            .count();
        let baseball = (0..jokers.len())
            .filter(|&slot| {
                resolve_copy_target(jokers, slot, |id| self.is_joker_blueprint_compat(id))
                    .is_some_and(|(t, _)| jokers[t].joker_id == "j_baseball")
            })
            .count();

        let eval_one = |played: &[CardInstance; 5], allow_3card: bool| -> f64 {
            let plen = if has_half && allow_3card { 3 } else { 5 };
            let mut prefs: [&CardInstance; 5] = [&played[0]; 5];
            for i in 1..plen {
                prefs[i] = &played[i];
            }
            let ev = evaluate_hand_refs_mask(&prefs[..plen], &flags);
            let hname = HAND_NAMES[ev.top_hand as usize];
            let (mut chips, mut mult) = self
                .state
                .hand_stats
                .get(hname)
                .map(|s| (s.chips as f64, s.mult as f64))
                .unwrap_or((5.0, 1.0));
            let mut first_face = None;
            let mut first_sc = None;
            let mut srefs: [&CardInstance; 5] = [&played[0]; 5];
            let mut sn = 0_usize;
            {
                let mut sb = ev.scoring_mask;
                while sb != 0 {
                    let i = sb.trailing_zeros() as usize;
                    sb &= sb - 1;
                    let c = &played[i];
                    srefs[sn] = c;
                    sn += 1;
                    if first_sc.is_none() {
                        first_sc = Some(c.card_id);
                    }
                    if first_face.is_none() && c.is_face_with_pareidolia(pareidolia, false) {
                        first_face = Some(c.card_id);
                    }
                }
            }
            let mut sb = ev.scoring_mask;
            while sb != 0 {
                let si = sb.trailing_zeros() as usize;
                sb &= sb - 1;
                let c = &played[si];
                let mut reps = 0_usize;
                let mut dusk_cnt = 0_usize;
                let rid = c.effective_rank_id();
                let is_f = c.is_face_with_pareidolia(pareidolia, false);
                for slot in 0..jokers.len() {
                    if let Some((t, _)) =
                        resolve_copy_target(jokers, slot, |id| self.is_joker_blueprint_compat(id))
                    {
                        match jokers[t].joker_id.as_str() {
                            "j_sock_and_buskin" if is_f => reps += 1,
                            "j_hanging_chad" if Some(c.card_id) == first_sc => reps += 2,
                            "j_dusk" => dusk_cnt += 1,
                            "j_selzer" => reps += 1,
                            "j_hack" if matches!(rid, 2 | 3 | 4 | 5) => reps += 1,
                            _ => {}
                        }
                    }
                }
                // Give Dusk realistic final-hand credit (~1 extra trigger on last hand of blind)
                if dusk_cnt > 0 && self.state.plays <= 1 {
                    reps += dusk_cnt;
                }
                let mut perma = 0_i32;
                let before_c = chips;
                let before_m = mult;
                for _ in 0..(1 + reps) {
                    chips += (c.chip_value() + perma) as f64;
                    for slot in 0..jokers.len() {
                        if let Some((t, _)) = resolve_copy_target(jokers, slot, |id| {
                            self.is_joker_blueprint_compat(id)
                        }) {
                            match jokers[t].joker_id.as_str() {
                                "j_hiker" => {
                                    perma += 5;
                                    chips += 5.0; // credit permanent chip value
                                }
                                "j_photograph" if Some(c.card_id) == first_face => mult *= 2.0,
                                "j_idol"
                                    if rid == self.state.idol_rank.vanilla_id()
                                        && c.matches_suit(
                                            self.state.idol_suit,
                                            smeared,
                                            false,
                                            false,
                                        ) =>
                                {
                                    mult *= 2.0;
                                }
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
                // Fractional Dusk credit outside final hand (~30% of round hands benefit)
                if dusk_cnt > 0 && self.state.plays > 1 {
                    let frac = 0.3 * (dusk_cnt as f64) / ((1 + reps) as f64);
                    chips += (chips - before_c) * frac;
                    if before_m > 0.0 {
                        let m_ratio = (mult / before_m).max(1.0);
                        mult *= m_ratio.powf(frac);
                    }
                }
            }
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
            let eff_discards = if self.state.phase == Phase::Shop {
                self.state.base_discards
            } else {
                self.state.discards
            };
            let eff_hands_after = if self.state.phase == Phase::Blind && self.state.plays <= 1 {
                0
            } else {
                1
            };
            let repeat_hand = if matches!(ev.top_hand, 0 | 1 | 2 | 5) {
                2
            } else {
                1
            };
            for slot in 0..jokers.len() {
                if !jokers[slot].debuffed {
                    match jokers[slot].edition.as_deref() {
                        Some("e_foil") => chips += 50.0,
                        Some("e_holo") => mult += 10.0,
                        _ => {}
                    }
                    if let Some((t, is_bp)) =
                        resolve_copy_target(jokers, slot, |id| self.is_joker_blueprint_compat(id))
                    {
                        let tj = &jokers[t];
                        let (dc, mut dm, mut xm, _, _) = self.compute_joker_main_effect(
                            tj,
                            is_bp,
                            jokers,
                            hyp_joker_limit,
                            smeared,
                            eff_discards,
                            None,
                            None,
                            ev.contained_mask,
                            plen,
                            &srefs[..sn],
                            &held_refs,
                            self.state.money.max(0),
                            self.state.money.max(0),
                            eff_hands_after,
                            44,
                            self.state.master_deck.len(),
                            Some(11.5),
                            self.hand_played_by_idx(ev.top_hand as usize).max(1),
                            repeat_hand,
                        );
                        // Realistic fractional valuation for situational shop jokers when condition isn't currently exact
                        match tj.joker_id.as_str() {
                            "j_acrobat" if eff_hands_after > 0 => xm = 1.48, // ~3^(0.35)
                            "j_card_sharp" if repeat_hand <= 1 => xm = 1.5,
                            "j_mystic_summit" if eff_discards > 0 => dm = 7.5,
                            "j_blackboard" if xm <= 1.0 => xm = 1.4,
                            _ => {}
                        }
                        chips += dc;
                        mult += dm;
                        mult *= xm;
                    }
                    if jokers[slot].edition.as_deref() == Some("e_polychrome") {
                        mult *= 1.5;
                    }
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
                out[i] = flushes.iter().map(|f| eval_one(f, false)).sum::<f64>() * 0.25;
            } else {
                let allow_3 = matches!(i, 0 | 1 | 3);
                out[i] = eval_one(&mains[i], allow_3);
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
        let after = if let Some(j) = add_joker {
            let n = lineup.len();
            let mut best = [0.0_f64; 8];
            let mut best_sum = -1.0_f64;
            let mut try_lineup = |cand_lu: &mut Vec<JokerInstance>| {
                for (si, item) in cand_lu.iter_mut().enumerate() {
                    item.slot_index = si;
                }
                let sc = self.eval_lineup_ref_scores(cand_lu);
                let s: f64 = sc.iter().map(|v| (v + 1.0).ln()).sum();
                if s > best_sum {
                    best_sum = s;
                    best = sc;
                }
            };
            if j.joker_id == "j_blueprint" && n > 0 {
                for pos in 0..n {
                    let mut cand_lu = lineup.clone();
                    cand_lu.insert(pos, j.clone());
                    try_lineup(&mut cand_lu);
                }
            } else if j.joker_id == "j_brainstorm" && n > 0 {
                // Evaluate Brainstorm paired with the strongest owned Joker placed in slot 0.
                for lead in 0..n {
                    let mut cand_lu = lineup.clone();
                    let top = cand_lu.remove(lead);
                    cand_lu.insert(0, top);
                    cand_lu.push(j.clone());
                    try_lineup(&mut cand_lu);
                }
            } else {
                // Evaluate slot 0 (left of XMult for +Mult/Chips), rightmost slot (for XMult),
                // and slot 1 when Brainstorm occupies slot 0 or Blueprint can copy immediately right.
                let mut positions = [0_usize; 4];
                let mut np = 0_usize;
                let mut add_pos = |p: usize| {
                    let p = p.min(n);
                    if !positions[..np].contains(&p) && np < 4 {
                        positions[np] = p;
                        np += 1;
                    }
                };
                add_pos(n);
                add_pos(0);
                if let Some(bp) = lineup.iter().position(|x| x.joker_id == "j_blueprint") {
                    add_pos(bp + 1);
                }
                for &pos in &positions[..np] {
                    let mut cand_lu = lineup.clone();
                    cand_lu.insert(pos, j.clone());
                    try_lineup(&mut cand_lu);
                }
            }
            best
        } else {
            self.eval_lineup_ref_scores(&lineup)
        };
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
        if !self.state.boss_blind_disabled
            && self.state.active_boss_effect == Some(BossEffect::CeruleanBell)
        {
            if let Some(fp) = self.state.available.iter().position(|c| c.forced_selection) {
                if slot_mask != 0 && (fp >= 16 || (slot_mask & (1_u16 << fp)) == 0) {
                    return Err(EngineError::IllegalAction(9));
                }
            }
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
        if slot >= self.state.consumables.len() {
            return Err(EngineError::IllegalAction(71 + slot));
        }
        let in_hand = self.state.phase == Phase::Blind || self.state.pack_dealt_hand;
        if in_hand {
            self.state.selected_slots.clear();
            for i in 0..self.state.available.len().min(16) {
                if (target_mask & (1_u16 << i)) != 0 {
                    self.state.selected_slots.insert(i);
                }
            }
        }
        if !self.can_use_consumable(&self.state.consumables[slot], true) {
            if self.state.phase == Phase::Blind && self.state.open_pack.is_none() {
                self.reassert_cerulean_bell_selection();
            }
            return Err(EngineError::IllegalAction(71 + slot));
        }
        let mut trace = TransitionTrace::default();
        let _ = self.handle_use_consumable_slot(slot, &mut trace);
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
        if !self.can_pick_pack_choice(choice_idx, false) {
            return Err(EngineError::IllegalAction(31 + choice_idx));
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
