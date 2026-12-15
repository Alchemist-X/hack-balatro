//! High-fidelity Balatro 1.0.1o-FULL deterministic game engine.
//!
//! Modular architecture aligned directly with `vendor/balatro/steam-local/extracted/`:
//! - `lua_rng`: exact LuaJIT 2.1 Tausworthe TW223 PRNG + `pseudohash`/`pseudoseed`/`pseudoshuffle`
//! - `types`: public Snapshot, CardInstance, JokerInstance, ShopCard, ActionDescriptor, Events
//! - `hand_eval`: exact `evaluate_poker_hand` with scoring-card selection, Four Fingers/Shortcut/Smeared/Splash
//! - `pools`: exact vanilla pool orderings, Stake 1–8 scaling, cost formula, all 15 Decks, 32 Vouchers, 32 Boosters
//! - `bosses`: all 28/28 vanilla Boss Blinds (`blind.lua`)
//! - `tags`: all 24/24 vanilla Skip-Blind Tags (`tag.lua`, zero stubs)
//! - `consumables`: all 52/52 vanilla Consumables (22 Tarots + 12 Planets + 18 Spectrals)
//! - `jokers`: all 150/150 vanilla Jokers with full lifecycle contexts & Blueprint/Brainstorm copying
//! - `scoring`: exact left-to-right `f64` `evaluate_play` pipeline
//! - `fast_api`: zero-hidden-info read-only preview & fast macro-step helpers for RL / search

pub mod bosses;
pub mod consumables;
pub mod fast_api;
pub mod hand_eval;
pub mod jokers;
pub mod lua_rng;
pub mod pools;
pub mod scoring;
pub mod tags;
pub mod types;

pub use fast_api::{PlayPreview, RulesetIndex};
pub use types::{
    action_name, balatro_hand_order_for_key, balatro_seed_str_to_u64, f64_to_i32_sat,
    hand_key_to_idx, hand_type_to_key, stake_int_to_name, ActionDescriptor, ActiveTag, BlindKind,
    BoosterPackChoice, BoosterPackInstance, BossEffect, CardInstance, ConsumableInstance,
    EngineError, Event, EventStage, HandSortMode, HandStats, JokerInstance, JokerResolutionTrace,
    PackType, Phase, Rank, RngTraceEntry, RunConfig, ShopCard, ShopItemKind, ShopSlot, Snapshot,
    Suit, TagInfo, Transition, TransitionTrace, VoucherInstance, ACTION_DIM,
    CONSUMABLE_SLOT_LIMIT, HAND_KEYS, HAND_LIMIT, HAND_NAMES, JOKER_LIMIT, NUM_HAND_TYPES,
    SHOP_CONSUMABLE_SLOTS, SHOP_LIMIT,
};

use balatro_spec::{BlindSpec, JokerSpec, RulesetBundle};
use hand_eval::HandEvalFlags;
use lua_rng::{u64_to_seed_string, BalatroRng};
use pools::{
    build_starting_deck, compute_card_costs, get_blind_amount, make_booster_instance,
    make_consumable_instance, make_joker_instance, make_voucher_instance, pick_orbital_hand,
    poll_booster_spec, poll_boss_blind, poll_consumable_key, poll_edition, poll_enhancement,
    poll_joker_key, poll_standard_pack_seal, poll_tag_key, poll_voucher_key,
    random_playing_card_front, PoolQuery, StakeModifiers, VanillaPools,
};
use std::collections::{BTreeMap, BTreeSet};
use types::{make_event, BlindProgress, BlindSlot};

#[derive(Debug, Clone)]
pub struct Engine {
    pub(crate) ruleset: RulesetBundle,
    pub(crate) pools: VanillaPools,
    pub(crate) lua_rng: BalatroRng,
    pub(crate) state: EngineState,
    pub(crate) config: RunConfig,
}

#[derive(Debug, Clone)]
pub(crate) struct EngineState {
    pub phase: Phase,
    pub round: i32,
    pub ante: i32,
    pub stake: i32,
    pub max_ante: i32,
    pub blind: BlindKind,
    pub blind_name: String,
    pub boss_effect: String,
    pub current_blind_slot: BlindSlot,
    pub small_progress: BlindProgress,
    pub big_progress: BlindProgress,
    pub boss_progress: BlindProgress,
    pub boss_blind: BlindSpec,
    pub bosses_used: BTreeMap<String, i32>,
    pub boss_rerolled_this_ante: bool,

    pub score: i32,
    pub score_f64: f64,
    pub last_final_chips: f64,
    pub last_final_mult: f64,
    pub plays: i32,
    pub discards: i32,
    pub money: i32,
    pub reward: i32,
    pub saved_by_mr_bones: bool,

    // Economy & shop configuration
    pub shop_size: usize,
    pub shop_base_reroll_cost: i32,
    pub shop_reroll_increase: i32,
    pub shop_current_reroll_cost: i32,
    pub shop_reroll_count: i32,
    pub free_rerolls: i32,
    pub shop_temp_reroll_zero: bool,
    pub shop_d6ed: bool,
    pub shop_free: bool,
    pub first_shop_buffoon: bool,
    pub discount_percent: i32,
    pub inflation: i32,
    pub interest_cap: i32, // dollars cap: 25 default ($5 interest), 50 Seed Money, 100 Money Tree
    pub no_interest: bool,
    pub money_per_hand: i32,
    pub money_per_discard: i32,
    pub ante_scaling: f64,
    pub edition_rate: f64,
    pub joker_rate: f64,
    pub tarot_rate: f64,
    pub planet_rate: f64,
    pub playing_card_rate: f64,
    pub spectral_rate: f64,

    // Persistent run deck & active blind areas
    pub master_deck: Vec<CardInstance>,
    pub starting_deck_size: usize,
    pub deck: Vec<CardInstance>,
    pub available: Vec<CardInstance>,
    pub selected_slots: BTreeSet<usize>,
    pub discarded: Vec<CardInstance>,
    /// Current `CardArea:sort` mode for `available` (`RankDesc` default, matching `cardarea.lua:23`).
    pub hand_sort_mode: HandSortMode,
    /// Temporary backup of `available` while a pack deals a temporary hand during Shop/PreBlind.
    pub pack_dealt_hand: bool,
    pub saved_phase_before_pack: Option<Phase>,

    // Owned & shop collections
    pub jokers: Vec<JokerInstance>,
    pub shop_cards: Vec<ShopCard>,
    pub consumables: Vec<ConsumableInstance>,
    pub consumable_slot_limit: usize,
    pub owned_vouchers: Vec<String>,
    pub used_vouchers: BTreeSet<String>,
    pub shop_vouchers: Vec<VoucherInstance>,
    pub shop_voucher: Option<VoucherInstance>,
    pub current_ante_voucher_id: Option<String>,
    pub shop_packs: Vec<BoosterPackInstance>,
    pub open_pack: Option<BoosterPackInstance>,
    pub pending_free_packs: Vec<String>,

    // Hand stats & run counters
    pub hand_levels: BTreeMap<String, i32>,
    pub hand_stats: BTreeMap<String, HandStats>,
    pub most_played_poker_hand: String,
    pub last_hand_played: Option<String>,
    pub total_hands_played: i32,
    pub hands_played_this_round: i32,
    pub discards_used_this_round: i32,
    pub unused_discards: i32,
    pub skipped_blind_count: i32,
    pub tarot_used_total: i32,
    pub unique_planets_set: BTreeSet<String>,
    pub unique_planets_used: i32,
    pub last_tarot_planet: Option<String>,
    pub ecto_minus: usize,

    // Pool tracking (`G.GAME.pool_flags`, `G.GAME.banned_keys`, `G.GAME.used_jokers`)
    pub pool_flags: BTreeSet<String>,
    pub banned_keys: BTreeSet<String>,

    // Base limits
    pub base_plays: i32,
    pub base_discards: i32,
    pub hand_size: usize,
    pub joker_slot_limit: usize,

    // Boss state
    pub boss_blind_disabled: bool,
    pub active_boss_effect: Option<BossEffect>,
    pub debuffed_cards: BTreeSet<u32>,
    pub boss_hand_types_played: BTreeSet<String>,
    pub boss_forced_hand_type: Option<String>,
    pub boss_manacle_hand_size_reduced: bool,
    pub boss_prepped: bool,
    pub boss_triggered: bool,
    pub boss_discards_sub: i32,
    pub boss_hands_sub: i32,

    // Per-round random targets for Jokers
    pub todo_list_target: Option<String>,
    pub idol_suit: Suit,
    pub idol_rank: Rank,
    pub mail_rank: Rank,
    pub ancient_suit: Suit,
    pub castle_suit: Suit,

    // Skip-blind tags
    pub small_tag_id: Option<String>,
    pub small_tag_orbital: Option<String>,
    pub big_tag_id: Option<String>,
    pub big_tag_orbital: Option<String>,
    pub active_tags: Vec<ActiveTag>,
    pub active_juggle_hand_size: usize,

    // Monotonic IDs for vanilla `sort_id` and `card_id`
    pub next_card_id: u32,
    pub next_sort_id: u32,

    pub won: bool,
    pub over: bool,
}

impl Engine {
    pub fn new(seed: u64, ruleset: RulesetBundle, mut config: RunConfig) -> Self {
        let pools = VanillaPools::from_bundle(&ruleset);
        let seed_str = if config.seed_str.is_empty() {
            u64_to_seed_string(seed)
        } else {
            config.seed_str.clone()
        };
        config.seed_str = seed_str.clone();
        config.deck_key = normalize_deck_key(&config.deck_key);

        let dummy_boss = pools
            .blinds
            .iter()
            .find(|b| b.boss)
            .expect("boss blind in ruleset")
            .clone();

        let mut engine = Self {
            ruleset,
            pools,
            lua_rng: BalatroRng::new(seed_str),
            state: EngineState::blank(dummy_boss, &config),
            config,
        };
        engine.initialize_new_run();
        engine
    }

    pub fn new_from_str_seed(
        seed_str: &str,
        ruleset: RulesetBundle,
        mut config: RunConfig,
    ) -> Self {
        config.seed_str = seed_str.to_string();
        let seed_u64 = balatro_seed_str_to_u64(seed_str);
        Self::new(seed_u64, ruleset, config)
    }

    pub fn clone_seeded(&self, seed: Option<u64>) -> Self {
        let mut copy = self.clone();
        if let Some(s) = seed {
            let ss = u64_to_seed_string(s);
            copy.config.seed_str = ss.clone();
            copy.lua_rng = BalatroRng::new(ss);
        }
        copy
    }

    /// Re-initialize an existing `Engine` in place, reusing `ruleset` and `pools`
    /// with zero JSON/pool cloning. Bit-identical to `Engine::new`.
    pub fn reset_in_place(&mut self, seed: u64, mut config: RunConfig) {
        let seed_str = if config.seed_str.is_empty() {
            u64_to_seed_string(seed)
        } else {
            config.seed_str.clone()
        };
        config.seed_str = seed_str.clone();
        config.deck_key = normalize_deck_key(&config.deck_key);
        let dummy_boss = self
            .pools
            .blinds
            .iter()
            .find(|b| b.boss)
            .expect("boss blind in ruleset")
            .clone();
        self.lua_rng = BalatroRng::new(seed_str);
        self.state = EngineState::blank(dummy_boss, &config);
        self.config = config;
        self.initialize_new_run();
    }

    fn initialize_new_run(&mut self) {
        let mut trace = TransitionTrace::default();
        let stake_mods = StakeModifiers::from_stake(self.config.stake);
        self.state.base_discards = (self.state.base_discards + stake_mods.discard_delta).max(0);

        // Apply selected Deck (`back.lua`) BEFORE rolling voucher/tags/deck!
        let mut starting_vouchers: Vec<&'static str> = Vec::new();
        let mut starting_consumables: Vec<&'static str> = Vec::new();
        match self.config.deck_key.as_str() {
            "red" => self.state.base_discards += 1,
            "blue" => self.state.base_plays += 1,
            "yellow" => self.state.money += 10,
            "green" => {
                self.state.no_interest = true;
                self.state.money_per_hand = 2;
                self.state.money_per_discard = 1;
            }
            "black" => {
                self.state.base_plays = (self.state.base_plays - 1).max(1);
                self.state.joker_slot_limit += 1;
            }
            "magic" => {
                starting_vouchers.push("v_crystal_ball");
                starting_consumables.push("c_fool");
                starting_consumables.push("c_fool");
            }
            "nebula" => {
                starting_vouchers.push("v_telescope");
                self.state.consumable_slot_limit =
                    self.state.consumable_slot_limit.saturating_sub(1);
            }
            "ghost" => {
                self.state.spectral_rate = 2.0;
                starting_consumables.push("c_hex");
            }
            "zodiac" => {
                starting_vouchers.push("v_tarot_merchant");
                starting_vouchers.push("v_planet_merchant");
                starting_vouchers.push("v_overstock_norm");
            }
            "painted" => {
                self.state.hand_size += 2;
                self.state.joker_slot_limit = self.state.joker_slot_limit.saturating_sub(1).max(1);
            }
            "plasma" => {
                self.state.ante_scaling = 2.0;
            }
            // `abandoned`, `checkered`, `erratic`, `anaglyph`, `challenge` handled at deck build / boss defeat
            _ => {}
        }

        for vid in starting_vouchers {
            self.redeem_voucher_by_id(vid);
        }
        for cid in starting_consumables {
            if let Some(spec) = self.pools.consumable_by_id.get(cid).cloned() {
                let sid = self.alloc_sort_id();
                let inst = make_consumable_instance(&spec, sid, 0, 0, false, None);
                self.push_owned_consumable(inst);
            }
        }

        // Seed hand_levels & hand_stats (`Five of a Kind`, `Flush House`, `Flush Five` start invisible!)
        for spec in &self.ruleset.hand_specs {
            let visible = !matches!(
                spec.key.as_str(),
                "five_of_a_kind" | "flush_house" | "flush_five"
            );
            self.state.hand_stats.insert(
                spec.name.clone(),
                HandStats {
                    level: 1,
                    played: 0,
                    played_this_round: 0,
                    order: balatro_hand_order_for_key(&spec.key),
                    chips: spec.base_chips,
                    mult: spec.base_mult,
                    visible,
                },
            );
            self.state.hand_levels.insert(spec.key.clone(), 1);
        }
        self.state.most_played_poker_hand = "High Card".to_string();

        // Build persistent `master_deck` in exact vanilla sorted `suit..rank` order.
        let mut next_id = self.state.next_card_id;
        self.state.master_deck =
            build_starting_deck(&self.config.deck_key, &mut self.lua_rng, &mut next_id);
        self.state.next_card_id = next_id;
        self.state.starting_deck_size = self.state.master_deck.len();

        // Exact `Game:start_run` RNG call sequence:
        // 1. Boss blind (`get_new_boss`)
        // 2. Ante 1 voucher (`get_next_voucher_key`)
        // 3. Small blind tag (`get_next_tag_key`)
        // 4. Big blind tag (`get_next_tag_key`)
        self.state.boss_blind = poll_boss_blind(
            &self.pools,
            &mut self.lua_rng,
            self.state.ante,
            self.state.max_ante,
            &mut self.state.bosses_used,
            &self.state.banned_keys,
            &mut trace,
        );
        let q = self.pool_query();
        let vid = poll_voucher_key(&self.pools, &mut self.lua_rng, &q, false, &mut trace);
        self.state.current_ante_voucher_id = Some(vid);
        self.roll_ante_tags(&mut trace);

        // Initialize per-round joker targets (independent RNG streams: idol1/mail1/cas1/anc1)
        self.state.todo_list_target = Some("high_card".to_string());
        self.reset_per_round_target_cards(true);
        // Shuffle starting deck with `'shuffle'` (`Game:start_run`) so PreBlind tag packs draw authentically.
        self.state.deck = self.state.master_deck.clone();
        self.state.deck.sort_by_key(|c| c.sort_id);
        self.lua_rng.pseudoshuffle(&mut self.state.deck, "shuffle");
        self.prepare_preblind_state();
    }

    /// Re-sort `state.available` descending by exact vanilla `Card:get_nominal` (`cardarea.lua:577-590`),
    /// preserving `selected_slots` by `card_id`.
    pub(crate) fn sort_hand(&mut self) {
        if self.state.available.len() <= 1 {
            return;
        }
        let selected_ids: Vec<u32> = self
            .state
            .selected_slots
            .iter()
            .filter_map(|&s| self.state.available.get(s).map(|c| c.card_id))
            .collect();
        let by_suit = self.state.hand_sort_mode == HandSortMode::SuitDesc;
        self.state.available.sort_by(|a, b| {
            b.vanilla_nominal(by_suit)
                .total_cmp(&a.vanilla_nominal(by_suit))
        });
        if !selected_ids.is_empty() {
            self.state.selected_slots.clear();
            for (i, c) in self.state.available.iter().enumerate() {
                if selected_ids.contains(&c.card_id) {
                    self.state.selected_slots.insert(i);
                }
            }
        }
    }

    /// Clear `selected_slots` and re-highlight any surviving `Cerulean Bell` forced card.
    pub(crate) fn reassert_cerulean_bell_selection(&mut self) {
        self.state.selected_slots.clear();
        if !self.state.boss_blind_disabled
            && self.state.active_boss_effect == Some(BossEffect::CeruleanBell)
        {
            if let Some(fp) = self.state.available.iter().position(|c| c.forced_selection) {
                self.state.selected_slots.insert(fp);
            }
        }
    }

    #[inline]
    pub fn hand_sort_mode(&self) -> HandSortMode {
        self.state.hand_sort_mode
    }

    /// Toggle vanilla Rank/Suit hand sort button (`G.FUNCS.sort_hand_value` / `sort_hand_suit`).
    pub fn set_hand_sort_mode(&mut self, mode: HandSortMode) {
        self.state.hand_sort_mode = mode;
        if self.state.phase == Phase::Blind || self.state.pack_dealt_hand {
            self.sort_hand();
        }
    }

    /// Legally swap two hand card positions (equivalent to dragging a card in `G.hand`).
    pub fn swap_hand_slots(&mut self, a: usize, b: usize) -> Result<(), EngineError> {
        let in_hand = self.state.phase == Phase::Blind || self.state.pack_dealt_hand;
        let len = self.state.available.len();
        if !in_hand || a >= len || b >= len {
            return Err(EngineError::IllegalAction(0));
        }
        if a == b {
            return Ok(());
        }
        let sel_a = self.state.selected_slots.contains(&a);
        let sel_b = self.state.selected_slots.contains(&b);
        self.state.available.swap(a, b);
        self.state.selected_slots.remove(&a);
        self.state.selected_slots.remove(&b);
        if sel_a {
            self.state.selected_slots.insert(b);
        }
        if sel_b {
            self.state.selected_slots.insert(a);
        }
        Ok(())
    }

    /// Legally reorder `state.available` according to permutation `perm` (`new[i] = old[perm[i]]`),
    /// preserving `selected_slots` by `card_id`. Matches free manual dragging in vanilla Balatro.
    pub fn rearrange_hand(&mut self, perm: &[usize]) -> Result<(), EngineError> {
        let in_hand = self.state.phase == Phase::Blind || self.state.pack_dealt_hand;
        let len = self.state.available.len();
        if !in_hand || perm.len() != len {
            return Err(EngineError::IllegalAction(0));
        }
        if len <= 1 {
            return Ok(());
        }
        let mut seen = vec![false; len];
        for &p in perm {
            if p >= len || seen[p] {
                return Err(EngineError::IllegalAction(0));
            }
            seen[p] = true;
        }
        let is_identity = perm.iter().enumerate().all(|(i, &p)| i == p);
        if is_identity {
            return Ok(());
        }
        let old_selected: BTreeSet<usize> = self.state.selected_slots.clone();
        let old_cards = std::mem::take(&mut self.state.available);
        let mut slots: Vec<Option<CardInstance>> = old_cards.into_iter().map(Some).collect();
        let mut new_cards = Vec::with_capacity(len);
        self.state.selected_slots.clear();
        for (new_i, &old_i) in perm.iter().enumerate() {
            if let Some(c) = slots[old_i].take() {
                new_cards.push(c);
            }
            if old_selected.contains(&old_i) {
                self.state.selected_slots.insert(new_i);
            }
        }
        self.state.available = new_cards;
        Ok(())
    }

    #[inline]
    pub(crate) fn can_afford(&self, cost: i32) -> bool {
        cost <= 0 || self.state.money - cost >= self.bankrupt_at()
    }

    pub(crate) fn alloc_card_id(&mut self) -> u32 {
        let id = self.state.next_card_id;
        self.state.next_card_id += 1;
        id
    }

    pub(crate) fn alloc_sort_id(&mut self) -> u32 {
        let id = self.state.next_sort_id;
        self.state.next_sort_id += 1;
        id
    }

    pub(crate) fn reindex_jokers(&mut self) {
        for (i, j) in self.state.jokers.iter_mut().enumerate() {
            j.slot_index = i;
        }
    }

    pub(crate) fn reindex_consumables(&mut self) {
        for (i, c) in self.state.consumables.iter_mut().enumerate() {
            c.slot_index = i;
        }
    }

    pub(crate) fn reindex_shop_cards(&mut self) {
        for (i, sc) in self.state.shop_cards.iter_mut().enumerate() {
            sc.slot = i;
            match &mut sc.item {
                ShopItemKind::Joker(j) => j.slot_index = i,
                ShopItemKind::Consumable(c) => c.slot_index = i,
                ShopItemKind::PlayingCard { .. } => {}
            }
        }
    }

    pub(crate) fn sync_primary_voucher(&mut self) {
        self.state.shop_voucher = self.state.shop_vouchers.first().cloned();
    }

    #[inline]
    pub(crate) fn effective_joker_slot_limit(&self) -> usize {
        let neg = self
            .state
            .jokers
            .iter()
            .filter(|j| j.edition.as_deref() == Some("e_negative"))
            .count();
        self.state.joker_slot_limit + neg
    }

    #[inline]
    pub(crate) fn can_fit_joker(&self, edition: Option<&str>) -> bool {
        edition == Some("e_negative") || self.state.jokers.len() < self.effective_joker_slot_limit()
    }

    #[inline]
    pub(crate) fn effective_consumable_slot_limit(&self) -> usize {
        let neg = self
            .state
            .consumables
            .iter()
            .filter(|c| c.edition.as_deref() == Some("e_negative"))
            .count();
        self.state.consumable_slot_limit + neg
    }

    #[inline]
    pub(crate) fn can_fit_consumable(&self, edition: Option<&str>) -> bool {
        edition == Some("e_negative")
            || self.state.consumables.len() < self.effective_consumable_slot_limit()
    }

    pub(crate) fn push_owned_joker(&mut self, mut j: JokerInstance) {
        j.couponed = false;
        j.slot_index = self.state.jokers.len();
        let old_hs = self.state.hand_size;
        let is_debuffed = j.debuffed;
        let is_todo = j.joker_id == "j_todo_list";
        if !is_debuffed {
            self.apply_joker_add_to_deck(&j);
        }
        self.state.jokers.push(j);
        self.reindex_jokers();
        if is_todo {
            self.sync_todo_list_target();
        }
        self.refresh_all_card_debuffs();
        if self.state.hand_size > old_hs
            && self.state.phase == Phase::Blind
            && self.state.open_pack.is_none()
            && self.state.plays > 0
            && !self.state.available.is_empty()
        {
            let gain = self.state.hand_size - old_hs;
            self.draw_cards_to_hand(gain);
        }
    }

    pub(crate) fn remove_owned_joker(&mut self, idx: usize) -> JokerInstance {
        let old_hs = self.state.hand_size;
        let j = self.state.jokers.remove(idx);
        if !j.debuffed {
            self.apply_joker_remove_from_deck(&j);
        }
        self.reindex_jokers();
        if j.joker_id == "j_todo_list" {
            self.sync_todo_list_target();
        }
        self.refresh_all_card_debuffs();
        if self.state.hand_size > old_hs
            && self.state.phase == Phase::Blind
            && self.state.open_pack.is_none()
            && self.state.plays > 0
            && !self.state.available.is_empty()
        {
            let gain = self.state.hand_size - old_hs;
            self.draw_cards_to_hand(gain);
        }
        j
    }

    pub(crate) fn push_owned_consumable(&mut self, mut c: ConsumableInstance) {
        c.couponed = false;
        c.slot_index = self.state.consumables.len();
        self.state.consumables.push(c);
        self.reindex_consumables();
    }

    pub(crate) fn refresh_consumable_cost(&mut self, idx: usize) {
        let astro = self.has_active_joker("j_astronomer");
        if let Some(c) = self.state.consumables.get_mut(idx) {
            let (buy, sell) = compute_card_costs(
                c.cost,
                c.edition.as_deref(),
                self.state.discount_percent,
                self.state.inflation,
                c.extra_sell_value,
                c.set == "Planet",
                astro,
                false,
                c.couponed,
            );
            c.buy_cost = buy;
            c.sell_value = sell;
        }
    }

    pub(crate) fn refresh_joker_cost(&mut self, idx: usize) {
        if let Some(j) = self.state.jokers.get_mut(idx) {
            let (buy, sell) = compute_card_costs(
                j.base_cost,
                j.edition.as_deref(),
                self.state.discount_percent,
                self.state.inflation,
                j.extra_sell_value,
                false,
                false,
                j.rental,
                j.couponed,
            );
            j.buy_cost = buy;
            j.sell_value = sell;
        }
    }

    pub(crate) fn refresh_all_shop_costs(&mut self) {
        let disc = self.state.discount_percent;
        let infl = self.state.inflation;
        let astro = self.has_active_joker("j_astronomer");
        for sc in self.state.shop_cards.iter_mut() {
            match &mut sc.item {
                ShopItemKind::Joker(j) => {
                    let (b, s) = compute_card_costs(
                        j.base_cost,
                        j.edition.as_deref(),
                        disc,
                        infl,
                        j.extra_sell_value,
                        false,
                        false,
                        j.rental,
                        j.couponed,
                    );
                    j.buy_cost = b;
                    j.sell_value = s;
                }
                ShopItemKind::Consumable(c) => {
                    let (b, s) = compute_card_costs(
                        c.cost,
                        c.edition.as_deref(),
                        disc,
                        infl,
                        c.extra_sell_value,
                        c.set == "Planet",
                        astro,
                        false,
                        c.couponed,
                    );
                    c.buy_cost = b;
                    c.sell_value = s;
                }
                ShopItemKind::PlayingCard {
                    card,
                    buy_cost,
                    couponed,
                } => {
                    let (b, _) = compute_card_costs(
                        1,
                        card.edition.as_deref(),
                        disc,
                        infl,
                        0,
                        false,
                        false,
                        false,
                        *couponed,
                    );
                    *buy_cost = b;
                }
            }
        }
        for v in self.state.shop_vouchers.iter_mut() {
            let base = self
                .pools
                .voucher_by_id
                .get(&v.voucher_id)
                .map(|s| s.cost)
                .unwrap_or(10);
            let (b, _) = compute_card_costs(base, None, disc, infl, 0, false, false, false, false);
            v.cost = b;
        }
        for p in self.state.shop_packs.iter_mut() {
            let (b, _) = compute_card_costs(
                p.base_cost,
                None,
                disc,
                infl,
                0,
                p.kind == "Celestial",
                astro,
                false,
                p.couponed,
            );
            p.cost = b;
        }
        // Vanilla `card.lua:616-622, 1917-1924`: Clearance Sale / Liquidation / Astronomer
        // call `set_cost()` on ALL cards in `G.I.CARD` including owned Jokers & Consumables!
        for j in self.state.jokers.iter_mut() {
            let (b, s) = compute_card_costs(
                j.base_cost,
                j.edition.as_deref(),
                disc,
                infl,
                j.extra_sell_value,
                false,
                false,
                j.rental,
                j.couponed,
            );
            j.buy_cost = b;
            j.sell_value = s;
        }
        for c in self.state.consumables.iter_mut() {
            let (b, s) = compute_card_costs(
                c.cost,
                c.edition.as_deref(),
                disc,
                infl,
                c.extra_sell_value,
                c.set == "Planet",
                astro,
                false,
                c.couponed,
            );
            c.buy_cost = b;
            c.sell_value = s;
        }
        self.sync_primary_voucher();
    }

    pub(crate) fn recalculate_reroll_cost(&mut self) {
        if self.state.free_rerolls > 0 {
            self.state.shop_current_reroll_cost = 0;
        } else if self.state.shop_temp_reroll_zero {
            self.state.shop_current_reroll_cost = self.state.shop_reroll_increase.max(0);
        } else {
            self.state.shop_current_reroll_cost =
                (self.state.shop_base_reroll_cost + self.state.shop_reroll_increase).max(0);
        }
    }

    pub(crate) fn hand_eval_flags(&self) -> HandEvalFlags {
        HandEvalFlags {
            four_fingers: self.has_active_joker("j_four_fingers"),
            shortcut: self.has_active_joker("j_shortcut"),
            smeared: self.has_active_joker("j_smeared"),
            splash: self.has_active_joker("j_splash"),
        }
    }

    /// Compute the dynamic `used_jokers` set (matching vanilla `G.GAME.used_jokers`:
    /// keys currently owned, in `shop_cards`, or in `open_pack.choices`).
    fn compute_used_jokers(&self) -> BTreeSet<String> {
        let mut s = BTreeSet::new();
        for j in &self.state.jokers {
            s.insert(j.joker_id.clone());
        }
        for c in &self.state.consumables {
            s.insert(c.consumable_id.clone());
        }
        for sc in &self.state.shop_cards {
            match &sc.item {
                ShopItemKind::Joker(j) => {
                    s.insert(j.joker_id.clone());
                }
                ShopItemKind::Consumable(c) => {
                    s.insert(c.consumable_id.clone());
                }
                ShopItemKind::PlayingCard { .. } => {}
            }
        }
        if let Some(ref pack) = self.state.open_pack {
            for ch in &pack.choices {
                if let Some(ref jid) = ch.joker_id {
                    s.insert(jid.clone());
                }
                if let Some(ref cid) = ch.consumable_id {
                    s.insert(cid.clone());
                }
            }
        }
        s
    }

    fn compute_owned_enhancements(&self) -> BTreeSet<String> {
        let mut s = BTreeSet::new();
        for c in &self.state.master_deck {
            if let Some(ref e) = c.enhancement {
                s.insert(e.clone());
            }
        }
        s
    }

    fn compute_played_hand_names(&self) -> BTreeSet<String> {
        let mut s = BTreeSet::new();
        for (nm, st) in &self.state.hand_stats {
            if st.played > 0 {
                s.insert(nm.clone());
            }
        }
        s
    }

    pub(crate) fn pool_query_owned(&self) -> PoolQuery {
        PoolQuery {
            ante: self.state.ante,
            all_unlocked: self.config.all_unlocked,
            has_showman: self.has_active_joker("j_ring_master"),
            used_jokers: self.compute_used_jokers(),
            used_vouchers: self.state.used_vouchers.clone(),
            shop_voucher_ids: self
                .state
                .shop_vouchers
                .iter()
                .map(|v| v.voucher_id.clone())
                .collect(),
            banned_keys: self.state.banned_keys.clone(),
            pool_flags: self.state.pool_flags.clone(),
            owned_enhancements: self.compute_owned_enhancements(),
            played_hand_names: self.compute_played_hand_names(),
        }
    }

    pub(crate) fn pool_query(&self) -> PoolQuery {
        self.pool_query_owned()
    }

    pub(crate) fn roll_shop_joker_stickers(
        &mut self,
        spec: &JokerSpec,
        append: &str,
    ) -> (bool, bool, bool) {
        let mods = StakeModifiers::from_stake(self.config.stake);
        let ante = self.state.ante;
        let mut eternal = false;
        let mut perishable = false;
        if mods.enable_eternals || mods.enable_perishables {
            let key = format!(
                "{}{ante}",
                if append == "buf" {
                    "packetper"
                } else {
                    "etperpoll"
                }
            );
            let roll = self.lua_rng.pseudorandom(&key);
            if mods.enable_eternals && spec.eternal_compat && roll > 0.7 {
                eternal = true;
            } else if mods.enable_perishables
                && spec.perishable_compat
                && roll > 0.4
                && roll <= 0.7
            {
                perishable = true;
            }
        }
        let rental = if mods.enable_rentals {
            let key = format!(
                "{}{ante}",
                if append == "buf" { "packssjr" } else { "ssjr" }
            );
            self.lua_rng.pseudorandom(&key) > 0.7
        } else {
            false
        };
        (eternal, perishable, rental)
    }

    pub(crate) fn instantiate_joker(
        &mut self,
        joker_id: &str,
        edition_key_prefix: &str,
        allow_stickers: bool,
        couponed: bool,
        trace: &mut TransitionTrace,
    ) -> Option<JokerInstance> {
        let spec = self.pools.joker_by_id.get(joker_id)?.clone();
        let ed_key = format!("{edition_key_prefix}{}", self.state.ante);
        let ed = poll_edition(
            &mut self.lua_rng,
            &ed_key,
            1.0,
            self.state.edition_rate,
            false,
            false,
            trace,
        );
        let (eternal, perishable, rental) = if allow_stickers {
            let ap = if edition_key_prefix.contains("buf") {
                "buf"
            } else {
                "sho"
            };
            self.roll_shop_joker_stickers(&spec, ap)
        } else {
            (false, false, false)
        };
        let sid = self.alloc_sort_id();
        let mut inst = make_joker_instance(
            &spec,
            sid,
            self.state.total_hands_played,
            ed,
            self.state.discount_percent,
            self.state.inflation,
            eternal,
            perishable,
            rental,
            couponed,
        );
        if inst.joker_id == "j_todo_list" {
            let hidx = self.roll_todo_hand_idx(None);
            inst.runtime_state
                .insert("todo_hand_idx".into(), hidx as f64);
        }
        Some(inst)
    }

    pub(crate) fn roll_orbital_hand(&mut self) -> String {
        let vis: Vec<String> = self
            .state
            .hand_stats
            .iter()
            .filter(|(_, s)| s.visible)
            .map(|(k, _)| k.clone())
            .collect();
        let refs: Vec<&str> = vis.iter().map(|s| s.as_str()).collect();
        pick_orbital_hand(&mut self.lua_rng, &refs)
    }

    fn roll_ante_tags(&mut self, trace: &mut TransitionTrace) {
        let sm = poll_tag_key(
            &self.pools,
            &mut self.lua_rng,
            self.state.ante,
            "",
            &self.state.banned_keys,
            trace,
        );
        let bg = poll_tag_key(
            &self.pools,
            &mut self.lua_rng,
            self.state.ante,
            "",
            &self.state.banned_keys,
            trace,
        );
        self.state.small_tag_orbital = if sm == "tag_orbital" {
            Some(self.roll_orbital_hand())
        } else {
            None
        };
        self.state.big_tag_orbital = if bg == "tag_orbital" {
            Some(self.roll_orbital_hand())
        } else {
            None
        };
        self.state.small_tag_id = Some(sm);
        self.state.big_tag_id = Some(bg);
    }

    pub(crate) fn set_hand_level(&mut self, hand_key: &str, new_level: i32) {
        let level = new_level.max(1);
        self.state.hand_levels.insert(hand_key.to_string(), level);
        if let Some(spec) = self.ruleset.hand_specs.iter().find(|h| h.key == hand_key) {
            let bonus = level - 1;
            let entry = self
                .state
                .hand_stats
                .entry(spec.name.clone())
                .or_insert_with(|| HandStats {
                    level,
                    played: 0,
                    played_this_round: 0,
                    order: balatro_hand_order_for_key(hand_key),
                    chips: spec.base_chips,
                    mult: spec.base_mult,
                    visible: true,
                });
            entry.level = level;
            entry.chips = (spec.base_chips + bonus * spec.level_chips).max(0);
            entry.mult = (spec.base_mult + bonus * spec.level_mult).max(1);
        }
    }

    pub(crate) fn bump_hand_level(&mut self, hand_key: &str, delta: i32) -> i32 {
        let cur = self.state.hand_levels.get(hand_key).copied().unwrap_or(1);
        let next = (cur + delta).max(1);
        self.set_hand_level(hand_key, next);
        next
    }

    pub(crate) fn record_hand_played(&mut self, hand_key: &str) {
        if let Some(spec) = self.ruleset.hand_specs.iter().find(|h| h.key == hand_key) {
            let entry = self
                .state
                .hand_stats
                .entry(spec.name.clone())
                .or_insert_with(|| HandStats {
                    level: 1,
                    played: 0,
                    played_this_round: 0,
                    order: balatro_hand_order_for_key(hand_key),
                    chips: spec.base_chips,
                    mult: spec.base_mult,
                    visible: true,
                });
            entry.played += 1;
            entry.played_this_round += 1;
            entry.visible = true;
        }
    }

    /// Recompute `most_played_poker_hand` (used by `The Ox`) — vanilla `state_events.lua:129-138`
    /// locks this per Ante and updates it ONLY on Boss Blind defeat!
    pub(crate) fn recompute_most_played_poker_hand(&mut self) {
        let mut best_name = "High Card".to_string();
        let mut best_played = -1_i32;
        let mut best_order = 100_i32;
        for (nm, st) in &self.state.hand_stats {
            if st.played > best_played || (st.played == best_played && st.order < best_order) {
                best_played = st.played;
                best_order = st.order;
                best_name = nm.clone();
            }
        }
        self.state.most_played_poker_hand = best_name;
    }

    pub(crate) fn required_score_for_slot(&self, slot: BlindSlot) -> f64 {
        let mods = StakeModifiers::from_stake(self.config.stake);
        let base = match self.config.blind_scale_override {
            Some(lvl) if lvl > 0.0 => pools::get_blind_amount_continuous(self.state.ante, lvl),
            _ => get_blind_amount(self.state.ante, mods.scaling),
        };
        let mult = match slot {
            BlindSlot::Small => 1.0_f64,
            BlindSlot::Big => 1.5_f64,
            BlindSlot::Boss => {
                let raw_m = if self.state.boss_blind.mult > 0.0 {
                    self.state.boss_blind.mult as f64
                } else {
                    2.0
                };
                // Chicot / Luchador disabling The Wall (4x -> 2x) or Violet Vessel (6x -> 2x)
                if self.state.boss_blind_disabled
                    && matches!(
                        self.state.active_boss_effect,
                        Some(BossEffect::TheWall) | Some(BossEffect::VioletVessel)
                    )
                {
                    2.0
                } else {
                    raw_m
                }
            }
        };
        (base * mult * self.state.ante_scaling).round()
    }

    #[inline]
    pub fn required_score_f64(&self) -> f64 {
        self.required_score_for_slot(self.state.current_blind_slot)
    }

    #[inline]
    pub(crate) fn current_blind_dollar_reward(&self) -> i32 {
        let mods = StakeModifiers::from_stake(self.config.stake);
        match self.state.current_blind_slot {
            BlindSlot::Small => {
                if mods.no_small_blind_reward {
                    0
                } else {
                    3
                }
            }
            BlindSlot::Big => 4,
            BlindSlot::Boss => {
                if self.state.boss_blind.dollars > 0 {
                    self.state.boss_blind.dollars
                } else {
                    5
                }
            }
        }
    }

    pub(crate) fn sync_current_blind_descriptor(&mut self) {
        match self.state.current_blind_slot {
            BlindSlot::Small => {
                self.state.blind = BlindKind::Small;
                self.state.blind_name = "Small Blind".to_string();
                self.state.boss_effect = "None".to_string();
            }
            BlindSlot::Big => {
                self.state.blind = BlindKind::Big;
                self.state.blind_name = "Big Blind".to_string();
                self.state.boss_effect = "None".to_string();
            }
            BlindSlot::Boss => {
                self.state.blind = BlindKind::Boss(self.state.boss_blind.id.clone());
                self.state.blind_name = self.state.boss_blind.name.clone();
                self.state.boss_effect = self.state.boss_blind.name.clone();
            }
        }
    }

    fn set_active_preblind_progress(&mut self) {
        match self.state.current_blind_slot {
            BlindSlot::Small => self.state.small_progress = BlindProgress::Select,
            BlindSlot::Big => self.state.big_progress = BlindProgress::Select,
            BlindSlot::Boss => self.state.boss_progress = BlindProgress::Select,
        }
    }

    pub(crate) fn mark_current_blind_progress(&mut self, p: BlindProgress) {
        match self.state.current_blind_slot {
            BlindSlot::Small => self.state.small_progress = p,
            BlindSlot::Big => self.state.big_progress = p,
            BlindSlot::Boss => self.state.boss_progress = p,
        }
    }

    fn advance_to_next_blind_slot(&mut self) -> bool {
        if let Some(next) = self.state.current_blind_slot.next() {
            self.state.current_blind_slot = next;
            self.sync_current_blind_descriptor();
            true
        } else {
            false
        }
    }

    fn prepare_preblind_state(&mut self) {
        self.state.phase = Phase::PreBlind;
        self.state.score = 0;
        self.state.score_f64 = 0.0;
        self.state.plays = self.state.base_plays;
        self.state.discards = self.state.base_discards;
        self.state.hands_played_this_round = 0;
        self.state.discards_used_this_round = 0;
        self.state.reward = self.current_blind_dollar_reward();
        self.state.selected_slots.clear();
        self.state.discarded.clear();
        self.state.available.clear();
        if self.state.deck.is_empty() && !self.state.master_deck.is_empty() {
            self.state.deck = self.state.master_deck.clone();
        }
        self.state.shop_cards.clear();
        self.state.shop_packs.clear();
        self.state.shop_vouchers.clear();
        self.state.shop_voucher = None;
        self.sync_current_blind_descriptor();
        self.set_active_preblind_progress();
    }

    fn advance_ante_state(&mut self, trace: &mut TransitionTrace) {
        self.state.ante += 1;
        self.state.boss_rerolled_this_ante = false;
        // Clear `played_this_ante` for Boss `The Pillar` (`state_events.lua:end_round`).
        for c in self.state.master_deck.iter_mut() {
            c.played_this_ante = false;
        }
        if !self.config.endless && self.state.ante > self.state.max_ante {
            self.state.phase = Phase::End;
            self.state.over = true;
            self.state.won = true;
            return;
        }
        // `end_round` refreshes `current_round.voucher` after `ease_ante(1)`.
        let q = self.pool_query();
        let vid = poll_voucher_key(&self.pools, &mut self.lua_rng, &q, false, trace);
        self.state.current_ante_voucher_id = Some(vid);
        // `cash_out` rolls new Ante's Small/Big tags, then `reset_blinds()` resets
        // all three blind slots to `Upcoming` and rolls `get_new_boss()`.
        self.roll_ante_tags(trace);
        self.state.current_blind_slot = BlindSlot::Small;
        self.state.small_progress = BlindProgress::Upcoming;
        self.state.big_progress = BlindProgress::Upcoming;
        self.state.boss_progress = BlindProgress::Upcoming;
        self.state.boss_blind = poll_boss_blind(
            &self.pools,
            &mut self.lua_rng,
            self.state.ante,
            self.state.max_ante,
            &mut self.state.bosses_used,
            &self.state.banned_keys,
            trace,
        );
        self.sync_current_blind_descriptor();
    }

    fn advance_ante(&mut self, trace: &mut TransitionTrace) {
        self.advance_ante_state(trace);
        if !self.state.over {
            self.prepare_preblind_state();
        }
    }

    pub(crate) fn draw_cards_to_hand(&mut self, count: usize) {
        let mut drew = false;
        for _ in 0..count {
            if let Some(mut card) = self.state.deck.pop() {
                card.face_down = self.boss_should_flip_drawn_card(&card);
                card.forced_selection = false;
                self.state.available.push(card);
                drew = true;
            } else {
                break;
            }
        }
        if drew {
            self.sort_hand();
        }
    }

    pub(crate) fn draw_after_action(&mut self) {
        let is_serpent = !self.state.boss_blind_disabled
            && self.state.active_boss_effect == Some(BossEffect::TheSerpent)
            && (self.state.hands_played_this_round > 0 || self.state.discards_used_this_round > 0);
        let need = if is_serpent {
            3.min(self.state.deck.len())
        } else {
            self.state
                .hand_size
                .saturating_sub(self.state.available.len())
                .min(self.state.deck.len())
        };
        self.draw_cards_to_hand(need);
    }

    fn enter_current_blind(&mut self, trace: &mut TransitionTrace) -> Vec<Event> {
        let mut events = Vec::new();
        self.state.round += 1;
        self.state.phase = Phase::Blind;
        self.state.score = 0;
        self.state.score_f64 = 0.0;
        self.state.saved_by_mr_bones = false;
        self.state.plays = self.state.base_plays.max(1);
        self.state.discards = self.state.base_discards.max(0);
        self.state.hands_played_this_round = 0;
        self.state.discards_used_this_round = 0;
        self.state.shop_reroll_increase = 0;
        self.state.free_rerolls = self.count_active_joker("j_chaos") as i32;
        self.recalculate_reroll_cost();

        self.state.selected_slots.clear();
        self.state.discarded.clear();
        self.state.available.clear();
        self.state.shop_cards.clear();
        self.state.shop_packs.clear();
        self.state.shop_vouchers.clear();
        self.state.shop_voucher = None;
        self.state.boss_blind_disabled = false;
        self.state.active_boss_effect = None;
        self.state.boss_hand_types_played.clear();
        self.state.boss_forced_hand_type = None;
        self.state.boss_manacle_hand_size_reduced = false;
        for st in self.state.hand_stats.values_mut() {
            st.played_this_round = 0;
        }
        self.sync_current_blind_descriptor();
        self.mark_current_blind_progress(BlindProgress::Current);

        // Apply `round_start_bonus` tags (Juggle Tag +3 hand size for this blind only)
        self.apply_tags_round_start(&mut events);

        // Apply Boss Blind `set_blind` BEFORE `setting_blind` jokers so Chicot disables it properly!
        let is_boss = matches!(self.state.current_blind_slot, BlindSlot::Boss);
        if is_boss {
            self.apply_boss_set_blind(&mut events);
        } else {
            self.refresh_all_card_debuffs();
        }

        // `context.setting_blind` Jokers (Chicot, Madness, Burglar, Riff-raff, Cartomancer, Ceremonial, Marble)
        self.trigger_jokers_setting_blind(is_boss, &mut events, trace);

        // Amber Acorn flips & shuffles Jokers AFTER `setting_blind` (unless disabled by Chicot!).
        self.apply_amber_acorn_post_setting_blind();

        // Populate `deck` from persistent `master_deck`, sorted by `sort_id` ascending,
        // then `pseudoshuffle('nr' .. ante)` — matches `state_events.lua:new_round` 100%!
        self.state.deck = self.state.master_deck.clone();
        self.state.deck.sort_by_key(|c| c.sort_id);
        let shuf_key = format!("nr{}", self.state.ante);
        self.lua_rng.pseudoshuffle(&mut self.state.deck, &shuf_key);
        trace.add_rng_call(shuf_key, format!("len={}", self.state.deck.len()), vec![]);

        let initial_draw = self.state.hand_size.min(self.state.deck.len());
        self.draw_cards_to_hand(initial_draw);

        // `context.first_hand_drawn` (Certificate) & `Blind:drawn_to_hand` (Cerulean Bell / Crimson Heart)
        self.trigger_jokers_first_hand_drawn(&mut events);
        self.refresh_all_card_debuffs();
        self.apply_boss_drawn_to_hand(&mut events);

        events
    }

    fn enter_shop(&mut self, events: &mut Vec<Event>, trace: &mut TransitionTrace) {
        self.state.phase = Phase::Shop;
        self.state.shop_d6ed = false;
        self.state.shop_free = false;
        self.state.shop_temp_reroll_zero = false;
        self.state.shop_reroll_increase = 0;
        self.state.shop_reroll_count = 0;
        self.state.free_rerolls = self.count_active_joker("j_chaos") as i32;
        self.recalculate_reroll_cost();

        // 1. `shop_start` tags (D6 Tag)
        self.apply_tags_shop_start(events);

        // 2. Populate main `shop_cards` (`create_card_for_shop`, `shop_size` slots)
        self.state.shop_cards.clear();
        self.populate_shop_cards(events, trace);

        // 3. Populate `shop_vouchers` (once-per-Ante voucher persists until bought or Boss cleared!)
        self.state.shop_vouchers.clear();
        if let Some(ref vid) = self.state.current_ante_voucher_id.clone() {
            if !self.state.used_vouchers.contains(vid) {
                if let Some(spec) = self.pools.voucher_by_id.get(vid).cloned() {
                    self.state.shop_vouchers.push(make_voucher_instance(
                        &spec,
                        self.state.discount_percent,
                        self.state.inflation,
                    ));
                }
            }
        }
        // `voucher_add` tags (Voucher Tag adds extra voucher slot(s)!)
        self.apply_tags_voucher_add(events, trace);
        self.sync_primary_voucher();

        // 4. Populate `shop_packs` (2 booster packs per shop entry, NOT refreshed on reroll!)
        self.state.shop_packs.clear();
        let has_astro = self.has_active_joker("j_astronomer");
        for _ in 0..2 {
            let spec = poll_booster_spec(
                &self.pools,
                &mut self.lua_rng,
                self.state.ante,
                &mut self.state.first_shop_buffoon,
                "shop_pack",
                None,
                &self.state.banned_keys,
                trace,
            );
            self.state.shop_packs.push(make_booster_instance(
                &spec,
                self.state.discount_percent,
                self.state.inflation,
                has_astro,
                false,
            ));
        }

        // 5. `shop_final_pass` tags (Coupon Tag zeros initial shop cards & booster packs!)
        self.apply_tags_shop_final_pass(events);
    }

    fn populate_shop_cards(&mut self, events: &mut Vec<Event>, trace: &mut TransitionTrace) {
        self.state.shop_cards.clear();
        self.fill_shop_cards_to_size(events, trace);
    }

    /// Refill `state.shop_cards` up to `state.shop_size` (used by shop entry, reroll, and Overstock!).
    fn fill_shop_cards_to_size(&mut self, events: &mut Vec<Event>, trace: &mut TransitionTrace) {
        let slots = self.state.shop_size;
        let has_astro = self.has_active_joker("j_astronomer");
        let has_illusion = self.state.used_vouchers.contains("v_illusion");
        let ante = self.state.ante;

        while self.state.shop_cards.len() < slots {
            let slot = self.state.shop_cards.len();
            // Check `store_joker_create` tags first (Rare Tag / Uncommon Tag)
            if let Some(mut forced_joker) = self.try_tag_store_joker_create(events, trace) {
                forced_joker.slot_index = slot;
                self.state.shop_cards.push(ShopCard {
                    slot,
                    item: ShopItemKind::Joker(forced_joker),
                });
                continue;
            }

            let total_rate = self.state.joker_rate
                + self.state.tarot_rate
                + self.state.planet_rate
                + self.state.playing_card_rate
                + self.state.spectral_rate;
            let cdt_key = format!("cdt{ante}");
            let polled = self.lua_rng.pseudorandom(&cdt_key) * total_rate;
            trace.add_rng_call(cdt_key, format!("{polled:.6}"), vec![]);

            // NOTE: in vanilla `create_card_for_shop`, Lua evaluates the 4th table literal element's
            // `v_illusion` RNG check when building the inline table regardless of polled_rate!
            let card_type_enhanced =
                has_illusion && self.lua_rng.pseudorandom("illusion") > 0.6;

            let mut acc = self.state.joker_rate;
            let mut sc = if polled <= acc {
                let q = self.pool_query();
                let jid = poll_joker_key(
                    &self.pools,
                    &mut self.lua_rng,
                    &q,
                    None,
                    false,
                    "sho",
                    trace,
                );
                let mut joker = self
                    .instantiate_joker(&jid, "edisho", true, false, trace)
                    .unwrap_or_else(|| {
                        let sp = self.pools.joker_by_id.get("j_joker").unwrap();
                        make_joker_instance(sp, 0, 0, None, 0, 0, false, false, false, false)
                    });
                joker.slot_index = slot;
                ShopCard {
                    slot,
                    item: ShopItemKind::Joker(joker),
                }
            } else if {
                acc += self.state.tarot_rate;
                polled <= acc
            } {
                let q = self.pool_query();
                let cid = poll_consumable_key(
                    &self.pools,
                    &mut self.lua_rng,
                    &q,
                    "Tarot",
                    "sho",
                    false,
                    trace,
                );
                let spec = self.pools.consumable_by_id.get(&cid).cloned().unwrap();
                let sid = self.alloc_sort_id();
                let mut inst = make_consumable_instance(
                    &spec,
                    sid,
                    self.state.discount_percent,
                    self.state.inflation,
                    has_astro,
                    None,
                );
                inst.slot_index = slot;
                ShopCard {
                    slot,
                    item: ShopItemKind::Consumable(inst),
                }
            } else if {
                acc += self.state.planet_rate;
                polled <= acc
            } {
                let q = self.pool_query();
                let cid = poll_consumable_key(
                    &self.pools,
                    &mut self.lua_rng,
                    &q,
                    "Planet",
                    "sho",
                    false,
                    trace,
                );
                let spec = self.pools.consumable_by_id.get(&cid).cloned().unwrap();
                let sid = self.alloc_sort_id();
                let mut inst = make_consumable_instance(
                    &spec,
                    sid,
                    self.state.discount_percent,
                    self.state.inflation,
                    has_astro,
                    None,
                );
                inst.slot_index = slot;
                ShopCard {
                    slot,
                    item: ShopItemKind::Consumable(inst),
                }
            } else if {
                acc += self.state.playing_card_rate;
                polled <= acc
            } {
                let fkey = format!("frontsho{ante}");
                let (suit, rank) = random_playing_card_front(&mut self.lua_rng, &fkey);
                let cid = self.alloc_card_id();
                let mut card = CardInstance::new(cid, rank, suit);
                if card_type_enhanced {
                    card.enhancement =
                        Some(poll_enhancement(&mut self.lua_rng, &format!("Enhancedsho{ante}")));
                }
                if has_illusion && self.lua_rng.pseudorandom("illusion") > 0.8 {
                    let ep = self.lua_rng.pseudorandom("illusion");
                    card.edition = Some(
                        if ep > 0.85 {
                            "e_polychrome"
                        } else if ep > 0.5 {
                            "e_holo"
                        } else {
                            "e_foil"
                        }
                        .to_string(),
                    );
                }
                let (buy_cost, _) = compute_card_costs(
                    1,
                    card.edition.as_deref(),
                    self.state.discount_percent,
                    self.state.inflation,
                    0,
                    false,
                    false,
                    false,
                    false,
                );
                ShopCard {
                    slot,
                    item: ShopItemKind::PlayingCard {
                        card,
                        buy_cost,
                        couponed: false,
                    },
                }
            } else {
                let q = self.pool_query();
                let cid = poll_consumable_key(
                    &self.pools,
                    &mut self.lua_rng,
                    &q,
                    "Spectral",
                    "sho",
                    false,
                    trace,
                );
                let spec = self.pools.consumable_by_id.get(&cid).cloned().unwrap();
                let sid = self.alloc_sort_id();
                let mut inst = make_consumable_instance(
                    &spec,
                    sid,
                    self.state.discount_percent,
                    self.state.inflation,
                    has_astro,
                    None,
                );
                inst.slot_index = slot;
                ShopCard {
                    slot,
                    item: ShopItemKind::Consumable(inst),
                }
            };

            self.apply_tag_modify_shop_card(&mut sc, events);
            self.state.shop_cards.push(sc);
        }
    }

    pub(crate) fn redeem_voucher_by_id(&mut self, vid: &str) {
        if self.state.used_vouchers.contains(vid) {
            return;
        }
        self.state.used_vouchers.insert(vid.to_string());
        self.state.owned_vouchers.push(vid.to_string());
        match vid {
            "v_overstock_norm" | "v_overstock_plus" => self.state.shop_size += 1,
            "v_clearance_sale" => {
                self.state.discount_percent = 25;
                self.refresh_all_shop_costs();
            }
            "v_liquidation" => {
                self.state.discount_percent = 50;
                self.refresh_all_shop_costs();
            }
            "v_hone" => self.state.edition_rate = 2.0,
            "v_glow_up" => self.state.edition_rate = 4.0,
            "v_reroll_surplus" | "v_reroll_glut" => {
                self.state.shop_base_reroll_cost = (self.state.shop_base_reroll_cost - 2).max(0);
                self.recalculate_reroll_cost();
            }
            "v_crystal_ball" => self.state.consumable_slot_limit += 1,
            "v_grabber" | "v_nacho_tong" => {
                // Exact vanilla: BOTH Grabber AND Nacho Tong grant +1 hand!
                self.state.base_plays += 1;
                self.state.plays += 1;
            }
            "v_wasteful" | "v_recyclomancy" => {
                self.state.base_discards += 1;
                self.state.discards += 1;
            }
            "v_paint_brush" | "v_palette" => {
                self.state.hand_size += 1;
            }
            "v_tarot_merchant" => self.state.tarot_rate = 9.6,
            "v_tarot_tycoon" => self.state.tarot_rate = 32.0,
            "v_planet_merchant" => self.state.planet_rate = 9.6,
            "v_planet_tycoon" => self.state.planet_rate = 32.0,
            "v_seed_money" => self.state.interest_cap = 50,
            "v_money_tree" => self.state.interest_cap = 100,
            "v_antimatter" => self.state.joker_slot_limit += 1,
            "v_magic_trick" | "v_illusion" => self.state.playing_card_rate = 4.0,
            "v_hieroglyph" => {
                self.state.ante -= 1;
                self.state.base_plays = (self.state.base_plays - 1).max(1);
                self.state.plays = (self.state.plays - 1).max(1);
            }
            "v_petroglyph" => {
                self.state.ante -= 1;
                self.state.base_discards = (self.state.base_discards - 1).max(0);
                self.state.discards = (self.state.discards - 1).max(0);
            }
            // `v_blank`, `v_omen_globe`, `v_telescope`, `v_observatory`, `v_directors_cut`, `v_retcon`
            // are checked via `used_vouchers.contains(...)` at their trigger sites.
            _ => {}
        }
    }

    pub(crate) fn open_booster_pack(
        &mut self,
        mut pack: BoosterPackInstance,
        events: &mut Vec<Event>,
        trace: &mut TransitionTrace,
    ) {
        self.trigger_jokers_open_booster(events, trace);
        let count = pack.extra;
        let ante = self.state.ante;
        let has_omen_globe = self.state.used_vouchers.contains("v_omen_globe");
        let has_telescope = self.state.used_vouchers.contains("v_telescope");
        let mut choices = Vec::with_capacity(count);
        let mut temp_seen: BTreeSet<String> = BTreeSet::new();

        for i in 0..count {
            match pack.kind.as_str() {
                "Arcana" => {
                    let is_spectral =
                        has_omen_globe && self.lua_rng.pseudorandom("omen_globe") > 0.8;
                    let mut q = self.pool_query_owned();
                    q.used_jokers.extend(temp_seen.iter().cloned());
                    let cid = poll_consumable_key(
                        &self.pools,
                        &mut self.lua_rng,
                        &q.as_ref(),
                        if is_spectral { "Spectral" } else { "Tarot" },
                        if is_spectral { "ar2" } else { "ar1" },
                        true,
                        trace,
                    );
                    temp_seen.insert(cid.clone());
                    let name = self
                        .pools
                        .consumable_by_id
                        .get(&cid)
                        .map(|c| c.name.clone())
                        .unwrap_or_else(|| cid.clone());
                    choices.push(BoosterPackChoice {
                        index: i,
                        consumable_id: Some(cid),
                        joker_id: None,
                        joker: None,
                        card: None,
                        name,
                    });
                }
                "Celestial" => {
                    let telescope_hand: Option<String> = if has_telescope && i == 0 {
                        let mut best_name: Option<String> = None;
                        let mut best_played = 0_i32;
                        let mut best_order = 100_i32;
                        for (nm, st) in &self.state.hand_stats {
                            if st.visible
                                && (st.played > best_played
                                    || (st.played == best_played
                                        && best_played > 0
                                        && st.order < best_order))
                            {
                                best_played = st.played;
                                best_order = st.order;
                                best_name = Some(nm.clone());
                            }
                        }
                        best_name
                    } else {
                        None
                    };
                    let cid = if let Some(ref th) = telescope_hand {
                        self.pools
                            .planets
                            .iter()
                            .find(|p| {
                                p.config.get("hand_type").and_then(|v| v.as_str())
                                    == Some(th.as_str())
                            })
                            .map(|p| p.id.clone())
                            .unwrap_or_else(|| "c_pluto".to_string())
                    } else {
                        let mut q = self.pool_query_owned();
                        q.used_jokers.extend(temp_seen.iter().cloned());
                        poll_consumable_key(
                            &self.pools,
                            &mut self.lua_rng,
                            &q.as_ref(),
                            "Planet",
                            "pl1",
                            true,
                            trace,
                        )
                    };
                    temp_seen.insert(cid.clone());
                    let name = self
                        .pools
                        .consumable_by_id
                        .get(&cid)
                        .map(|c| c.name.clone())
                        .unwrap_or_else(|| cid.clone());
                    choices.push(BoosterPackChoice {
                        index: i,
                        consumable_id: Some(cid),
                        joker_id: None,
                        joker: None,
                        card: None,
                        name,
                    });
                }
                "Spectral" => {
                    let mut q = self.pool_query_owned();
                    q.used_jokers.extend(temp_seen.iter().cloned());
                    let cid = poll_consumable_key(
                        &self.pools,
                        &mut self.lua_rng,
                        &q.as_ref(),
                        "Spectral",
                        "spe",
                        true,
                        trace,
                    );
                    temp_seen.insert(cid.clone());
                    let name = self
                        .pools
                        .consumable_by_id
                        .get(&cid)
                        .map(|c| c.name.clone())
                        .unwrap_or_else(|| cid.clone());
                    choices.push(BoosterPackChoice {
                        index: i,
                        consumable_id: Some(cid),
                        joker_id: None,
                        joker: None,
                        card: None,
                        name,
                    });
                }
                "Standard" => {
                    let fkey = format!("frontsta{ante}");
                    let (suit, rank) = random_playing_card_front(&mut self.lua_rng, &fkey);
                    let cid = self.alloc_card_id();
                    let mut card = CardInstance::new(cid, rank, suit);
                    let e_roll = self.lua_rng.pseudorandom(&format!("stdset{ante}"));
                    if e_roll > 0.6 {
                        card.enhancement =
                            Some(poll_enhancement(&mut self.lua_rng, &format!("Enhancedsta{ante}")));
                    }
                    card.edition = poll_edition(
                        &mut self.lua_rng,
                        &format!("standard_edition{ante}"),
                        2.0,
                        self.state.edition_rate,
                        true,
                        false,
                        trace,
                    );
                    card.seal = poll_standard_pack_seal(&mut self.lua_rng, ante);
                    let name = card.key();
                    choices.push(BoosterPackChoice {
                        index: i,
                        consumable_id: None,
                        joker_id: None,
                        joker: None,
                        card: Some(card),
                        name,
                    });
                }
                "Buffoon" => {
                    let mut q = self.pool_query_owned();
                    q.used_jokers.extend(temp_seen.iter().cloned());
                    let jid = poll_joker_key(
                        &self.pools,
                        &mut self.lua_rng,
                        &q.as_ref(),
                        None,
                        false,
                        "buf",
                        trace,
                    );
                    temp_seen.insert(jid.clone());
                    let joker = self.instantiate_joker(&jid, "edibuf", true, false, trace);
                    let name = joker
                        .as_ref()
                        .map(|j| j.name.clone())
                        .unwrap_or_else(|| jid.clone());
                    choices.push(BoosterPackChoice {
                        index: i,
                        consumable_id: None,
                        joker_id: Some(jid),
                        joker,
                        card: None,
                        name,
                    });
                }
                _ => {}
            }
        }

        // For Arcana & Spectral packs, draw directly from `state.deck` (already shuffled on
        // `start_run` with `'shuffle'` or `cash_out` with `'cashout'..ante` — NEVER reshuffle `nr{ante}`!).
        if matches!(pack.kind.as_str(), "Arcana" | "Spectral") {
            self.state.available.clear();
            self.state.selected_slots.clear();
            let draw_n = self.state.hand_size.min(self.state.deck.len());
            for _ in 0..draw_n {
                if let Some(c) = self.state.deck.pop() {
                    self.state.available.push(c);
                }
            }
            self.sort_hand();
            self.state.pack_dealt_hand = true;
        }

        let pname = pack.pack_type.clone();
        pack.choices = choices;
        self.state.saved_phase_before_pack = Some(self.state.phase.clone());
        self.state.open_pack = Some(pack);
        events.push(make_event(
            EventStage::Shop,
            "buy_pack",
            format!("Opened {pname}"),
        ));
    }

    fn close_open_pack(&mut self, events: &mut Vec<Event>, trace: &mut TransitionTrace) {
        self.state.open_pack = None;
        if self.state.pack_dealt_hand {
            // Return surviving pack hand cards to `state.deck` without resetting shuffle order.
            self.state.deck.append(&mut self.state.available);
            self.state.selected_slots.clear();
            self.state.pack_dealt_hand = false;
        }
        if let Some(prev) = self.state.saved_phase_before_pack.take() {
            self.state.phase = prev;
        }
        // If Double Tag queued another free tag pack, open it right away!
        self.pop_next_pending_free_pack(events, trace);
    }

    /// Helper: is picking booster pack choice `cidx` currently legal (`button_callbacks.lua:2113` + `card.lua:1523`)?
    pub fn can_pick_pack_choice(&self, cidx: usize, ignore_highlight_count: bool) -> bool {
        let Some(ref pack) = self.state.open_pack else {
            return false;
        };
        let Some(ch) = pack.choices.get(cidx) else {
            return false;
        };
        if let Some(ref cid) = ch.consumable_id {
            let set = self
                .pools
                .consumable_by_id
                .get(cid)
                .map(|s| s.set.as_str())
                .unwrap_or("Tarot");
            self.can_use_consumable_id(cid, set, false, ignore_highlight_count)
        } else if let Some(ref j) = ch.joker {
            self.can_fit_joker(j.edition.as_deref())
        } else {
            ch.card.is_some()
        }
    }

    // --- Public step / action-space / snapshot API ---

    pub fn gen_action_space(&self) -> Vec<u8> {
        let mut mask = vec![0_u8; ACTION_DIM];

        if let Some(ref pack) = self.state.open_pack {
            // Allow highlighting dealt hand cards when an Arcana/Spectral pack is open!
            if self.state.pack_dealt_hand {
                for i in 0..self.state.available.len().min(8) {
                    mask[i] = 1;
                }
                for i in 8..self.state.available.len().min(16) {
                    mask[57 + (i - 8)] = 1;
                }
            }
            for i in 0..pack.choices.len().min(5) {
                if self.can_pick_pack_choice(i, false) {
                    mask[31 + i] = 1;
                }
            }
            mask[36] = 1; // skip_pack
            // Vanilla allows selling jokers/consumables, using held consumables, and reordering jokers inside open packs!
            self.fill_sell_joker_mask(&mut mask);
            self.fill_reorder_joker_mask(&mut mask);
            self.fill_sell_consumable_mask(&mut mask);
            for i in 0..self.state.consumables.len().min(8) {
                if self.can_use_consumable(&self.state.consumables[i], true) {
                    mask[71 + i] = 1;
                }
            }
            return mask;
        }

        match self.state.phase {
            Phase::PreBlind => {
                mask[self.state.current_blind_slot.action_index()] = 1;
                if self.state.current_blind_slot != BlindSlot::Boss {
                    mask[85] = 1;
                }
                // Director's Cut (1/ante) or Retcon (unlimited) boss reroll ($10)
                let can_reroll_boss = (self.state.used_vouchers.contains("v_retcon")
                    || (self.state.used_vouchers.contains("v_directors_cut")
                        && !self.state.boss_rerolled_this_ante))
                    && self.can_afford(10);
                if can_reroll_boss {
                    mask[65] = 1;
                }
                // Vanilla (`card.lua:1640-1653`): BLIND_SELECT allows selling/reordering jokers and using/selling consumables!
                self.fill_sell_joker_mask(&mut mask);
                self.fill_reorder_joker_mask(&mut mask);
                self.fill_sell_consumable_mask(&mut mask);
                for i in 0..self.state.consumables.len().min(8) {
                    if self.can_use_consumable(&self.state.consumables[i], true) {
                        mask[71 + i] = 1;
                    }
                }
            }
            Phase::Blind => {
                let avail = self.state.available.len();
                for i in 0..avail.min(8) {
                    mask[i] = 1;
                }
                // Extended slots 8..15 never collide with play (8) or discard (9)!
                for i in 8..avail.min(16) {
                    mask[57 + (i - 8)] = 1;
                }
                // Cerulean Bell: forced card must be included in BOTH play (8) and discard (9)!
                let forced_ok = if !self.state.boss_blind_disabled
                    && self.state.active_boss_effect == Some(BossEffect::CeruleanBell)
                {
                    self.state
                        .available
                        .iter()
                        .position(|c| c.forced_selection)
                        .map(|fp| {
                            self.state.selected_slots.is_empty()
                                || self.state.selected_slots.contains(&fp)
                        })
                        .unwrap_or(true)
                } else {
                    true
                };
                if self.state.plays > 0 && forced_ok && self.state.selected_slots.len() <= 5 {
                    mask[8] = 1;
                }
                if self.state.discards > 0 && forced_ok && self.state.selected_slots.len() <= 5 {
                    mask[9] = 1;
                }
                // Use held consumables during blind (exact `Card:can_use_consumeable`)
                for i in 0..self.state.consumables.len().min(8) {
                    if self.can_use_consumable(&self.state.consumables[i], true) {
                        mask[71 + i] = 1;
                    }
                }
                // Sell non-eternal Jokers during blind
                self.fill_sell_joker_mask(&mut mask);
                // Reorder Jokers during blind
                self.fill_reorder_joker_mask(&mut mask);
                // Sell held consumables during blind (vanilla allows freeing slots for Blue/Purple Seal, Vagabond, etc.)
                self.fill_sell_consumable_mask(&mut mask);
            }
            Phase::PostBlind => {
                mask[13] = 1;
            }
            Phase::Shop => {
                mask[70] = 1; // next_round
                if self.can_afford(self.state.shop_current_reroll_cost) {
                    mask[79] = 1;
                }
                let mut cons_compat_idx = 0_usize;
                for sc in &self.state.shop_cards {
                    let affordable = self.can_afford(sc.buy_cost());
                    if !affordable {
                        if matches!(sc.item, ShopItemKind::Consumable(_)) {
                            cons_compat_idx += 1;
                        }
                        continue;
                    }
                    let fits = match &sc.item {
                        ShopItemKind::Joker(j) => self.can_fit_joker(j.edition.as_deref()),
                        ShopItemKind::Consumable(c) => {
                            if sc.slot < SHOP_LIMIT
                                && self.can_use_consumable_id(&c.consumable_id, &c.set, false, false)
                            {
                                mask[86 + sc.slot] = 1;
                            }
                            let ok = self.can_fit_consumable(c.edition.as_deref());
                            if ok && cons_compat_idx < 2 {
                                mask[24 + cons_compat_idx] = 1;
                            }
                            cons_compat_idx += 1;
                            ok
                        }
                        ShopItemKind::PlayingCard { .. } => true,
                    };
                    if fits && sc.slot < SHOP_LIMIT {
                        mask[14 + sc.slot] = 1;
                    }
                }
                self.fill_sell_consumable_mask(&mut mask);
                if let Some(v0) = self.state.shop_vouchers.first() {
                    if self.can_afford(v0.cost) {
                        mask[28] = 1;
                    }
                }
                if let Some(v1) = self.state.shop_vouchers.get(1) {
                    if self.can_afford(v1.cost) {
                        mask[66] = 1;
                    }
                }
                for (i, p) in self.state.shop_packs.iter().enumerate().take(2) {
                    if self.can_afford(p.cost) {
                        mask[29 + i] = 1;
                    }
                }
                self.fill_sell_joker_mask(&mut mask);
                self.fill_reorder_joker_mask(&mut mask);
                for i in 0..self.state.consumables.len().min(8) {
                    if self.can_use_consumable(&self.state.consumables[i], true) {
                        mask[71 + i] = 1;
                    }
                }
            }
            Phase::CashOut => {
                mask[70] = 1;
            }
            Phase::End => {}
        }
        mask
    }

    fn fill_sell_consumable_mask(&self, mask: &mut [u8]) {
        for i in 0..self.state.consumables.len().min(8) {
            if i < 2 {
                mask[26 + i] = 1;
            } else {
                mask[96 + (i - 2)] = 1;
            }
        }
    }

    fn handle_sell_consumable(&mut self, slot: usize) -> Vec<Event> {
        let mut events = Vec::new();
        if slot < self.state.consumables.len() {
            let sold = self.state.consumables.remove(slot);
            self.reindex_consumables();
            self.state.money += sold.sell_value;
            self.trigger_jokers_selling_card();
            events.push(make_event(
                EventStage::Shop,
                "sell_consumable",
                format!("Sold {}", sold.name),
            ));
        }
        events
    }

    fn fill_sell_joker_mask(&self, mask: &mut [u8]) {
        for (i, j) in self.state.jokers.iter().enumerate() {
            if j.eternal {
                continue;
            }
            if i < 5 {
                mask[80 + i] = 1;
            } else if i < 8 {
                mask[67 + (i - 5)] = 1;
            }
        }
    }

    fn fill_reorder_joker_mask(&self, mask: &mut [u8]) {
        let n = self.state.jokers.len();
        if n <= 1 {
            return;
        }
        for i in 1..n.min(10) {
            mask[37 + i] = 1; // move_left_i
        }
        for i in 0..(n - 1).min(10) {
            mask[47 + i] = 1; // move_right_i
        }
    }

    pub fn legal_actions(&self) -> Vec<ActionDescriptor> {
        let mask = self.gen_action_space();
        mask.into_iter()
            .enumerate()
            .map(|(index, enabled)| ActionDescriptor {
                index,
                name: action_name(index),
                enabled: enabled != 0,
            })
            .collect()
    }

    pub fn step(&mut self, action_index: usize) -> Result<Transition, EngineError> {
        let before = self.snapshot();
        let legal_actions = self.legal_actions();
        let action = legal_actions
            .iter()
            .find(|c| c.index == action_index && c.enabled)
            .cloned()
            .ok_or(EngineError::IllegalAction(action_index))?;

        let mut trace = TransitionTrace::default();
        let events = self.apply_action(action_index, &mut trace);
        let after = self.snapshot();
        Ok(Transition {
            snapshot_before: before,
            action,
            events,
            trace,
            terminal: after.over,
            snapshot_after: after,
        })
    }

    pub(crate) fn apply_action(
        &mut self,
        action_index: usize,
        trace: &mut TransitionTrace,
    ) -> Vec<Event> {
        if self.state.open_pack.is_some() {
            return self.handle_pack_action(action_index, trace);
        }
        match self.state.phase {
            Phase::PreBlind => self.handle_preblind(action_index, trace),
            Phase::Blind => self.handle_blind(action_index, trace),
            Phase::PostBlind => self.handle_post_blind(trace),
            Phase::Shop => self.handle_shop(action_index, trace),
            Phase::CashOut => {
                trace.add_transient("NEW_ROUND");
                self.advance_ante(trace);
                vec![make_event(
                    EventStage::EndOfRound,
                    "next_round",
                    format!("Advanced to ante {}", self.state.ante),
                )]
            }
            Phase::End => Vec::new(),
        }
    }

    fn toggle_hand_slot(&mut self, slot: usize) -> Vec<Event> {
        if slot >= self.state.available.len() {
            return vec![];
        }
        if self.state.selected_slots.contains(&slot) {
            // Cerulean Bell prevents un-highlighting the forced card!
            if !self.state.available[slot].forced_selection {
                self.state.selected_slots.remove(&slot);
            }
        } else if self.state.selected_slots.len() < 5 {
            self.state.selected_slots.insert(slot);
        }
        vec![make_event(
            EventStage::OnPlayed,
            "selection_changed",
            format!("Toggled card slot {slot}"),
        )]
    }

    fn handle_preblind(&mut self, action_index: usize, trace: &mut TransitionTrace) -> Vec<Event> {
        if action_index == self.state.current_blind_slot.action_index() {
            trace.add_transient("NEW_ROUND");
            trace.add_transient("DRAW_TO_HAND");
            let blind_name = self.state.blind_name.clone();
            let mut events = vec![make_event(
                EventStage::BlindPrePlay,
                "blind_selected",
                format!("Selected {blind_name}"),
            )];
            let mut blind_ev = self.enter_current_blind(trace);
            events.append(&mut blind_ev);
            return events;
        }
        if action_index == 65 {
            // Director's Cut / Retcon boss reroll ($10)
            self.state.money -= 10;
            self.state.boss_rerolled_this_ante = true;
            let nb = poll_boss_blind(
                &self.pools,
                &mut self.lua_rng,
                self.state.ante,
                self.state.max_ante,
                &mut self.state.bosses_used,
                &self.state.banned_keys,
                trace,
            );
            let nm = nb.name.clone();
            self.state.boss_blind = nb;
            self.sync_current_blind_descriptor();
            return vec![make_event(
                EventStage::BlindPrePlay,
                "boss_rerolled",
                format!("Rerolled boss blind to {nm}"),
            )];
        }
        if action_index == 85 && self.state.current_blind_slot != BlindSlot::Boss {
            let skipped_name = self.state.blind_name.clone();
            let (tag_id, orb) = match self.state.current_blind_slot {
                BlindSlot::Small => (
                    self.state.small_tag_id.clone(),
                    self.state.small_tag_orbital.clone(),
                ),
                BlindSlot::Big => (
                    self.state.big_tag_id.clone(),
                    self.state.big_tag_orbital.clone(),
                ),
                BlindSlot::Boss => (None, None),
            };
            // Exact vanilla (`button_callbacks.lua:skip_blind`): increment `skips` BEFORE `add_tag`!
            self.state.skipped_blind_count += 1;
            self.mark_current_blind_progress(BlindProgress::Skipped);
            let mut events = vec![make_event(
                EventStage::BlindPrePlay,
                "blind_skipped",
                format!("Skipped {skipped_name}"),
            )];
            if self.advance_to_next_blind_slot() {
                self.prepare_preblind_state();
            }
            if let Some(tid) = tag_id.as_deref() {
                self.add_tag(tid, orb, &mut events, trace);
            }
            self.pop_next_pending_free_pack(&mut events, trace);
            return events;
        }
        if (71..=78).contains(&action_index) {
            return self.handle_use_consumable_slot(action_index - 71, trace);
        }
        if let Some(cslot) = decode_sell_consumable_action(action_index) {
            return self.handle_sell_consumable(cslot);
        }
        if let Some(jslot) = decode_sell_joker_action(action_index) {
            return self.handle_sell_joker(jslot, trace);
        }
        if let Some(ev) = self.try_handle_reorder_joker(action_index) {
            return ev;
        }
        Vec::new()
    }

    fn handle_blind(&mut self, action_index: usize, trace: &mut TransitionTrace) -> Vec<Event> {
        if action_index < 8 {
            return self.toggle_hand_slot(action_index);
        }
        if (57..=64).contains(&action_index) {
            return self.toggle_hand_slot(8 + (action_index - 57));
        }
        if action_index == 8 {
            return self.execute_play_selected(trace);
        }
        if action_index == 9 {
            return self.execute_discard_selected(trace);
        }
        if (71..=78).contains(&action_index) {
            return self.handle_use_consumable_slot(action_index - 71, trace);
        }
        if let Some(cslot) = decode_sell_consumable_action(action_index) {
            return self.handle_sell_consumable(cslot);
        }
        if let Some(jslot) = decode_sell_joker_action(action_index) {
            return self.handle_sell_joker(jslot, trace);
        }
        if let Some(ev) = self.try_handle_reorder_joker(action_index) {
            return ev;
        }
        Vec::new()
    }

    pub(crate) fn execute_discard_selected(&mut self, trace: &mut TransitionTrace) -> Vec<Event> {
        let mut events = Vec::new();
        if self.state.discards <= 0 || self.state.available.is_empty() {
            return events;
        }
        let mut chosen: Vec<usize> = self
            .state
            .selected_slots
            .iter()
            .copied()
            .filter(|&s| s < self.state.available.len())
            .take(5)
            .collect();
        chosen.sort_unstable();
        let cerulean_fpos = if !self.state.boss_blind_disabled
            && self.state.active_boss_effect == Some(BossEffect::CeruleanBell)
        {
            self.state.available.iter().position(|c| c.forced_selection)
        } else {
            None
        };
        if chosen.is_empty() {
            chosen.push(cerulean_fpos.unwrap_or(0));
        }
        if let Some(fpos) = cerulean_fpos {
            if !chosen.contains(&fpos) {
                if chosen.len() >= 5 {
                    chosen.pop();
                }
                chosen.push(fpos);
                chosen.sort_unstable();
            }
        }
        let mut removed = Vec::with_capacity(chosen.len());
        let mut remaining = Vec::with_capacity(self.state.available.len());
        for (i, mut c) in self.state.available.drain(..).enumerate() {
            if chosen.contains(&i) {
                c.forced_selection = false;
                c.face_down = false;
                removed.push(c);
            } else {
                remaining.push(c);
            }
        }
        self.state.available = remaining;
        self.state.selected_slots.clear();
        self.state.discards -= 1;

        let perm_removed = self.trigger_jokers_on_discard(&removed, false, &mut events);
        self.state.discards_used_this_round += 1;

        for c in removed {
            if !perm_removed.contains(&c.card_id) {
                self.state.discarded.push(c);
            }
        }
        trace.add_transient("DRAW_TO_HAND");
        self.draw_after_action();
        self.apply_boss_drawn_to_hand(&mut events);
        events.push(make_event(
            EventStage::EndOfHand,
            "discard",
            format!("Discarded {} card(s)", chosen.len()),
        ));
        // Empty hand + empty deck after discard -> Mr. Bones or GAME_OVER (no softlock!).
        if self.state.available.is_empty() {
            if self.try_mr_bones_save(&mut events) {
                self.finish_blind_cleared(true, &mut events, trace);
            } else {
                self.state.phase = Phase::End;
                self.state.over = true;
                self.state.won = false;
            }
        }
        events
    }

    fn handle_post_blind(&mut self, trace: &mut TransitionTrace) -> Vec<Event> {
        let mut events = Vec::new();
        let cleared_boss = matches!(self.state.current_blind_slot, BlindSlot::Boss);

        // If won on final Ante (non-endless), cashout ends the victorious run cleanly.
        if !self.config.endless && cleared_boss && self.state.ante >= self.state.max_ante {
            self.state.won = true;
            self.state.over = true;
            self.state.phase = Phase::End;
            self.clear_boss_on_round_end();
            events.push(make_event(
                EventStage::CashOut,
                "run_won",
                format!("Victory! Cleared Ante {} Boss Blind", self.state.ante),
            ));
            return events;
        }

        // Exact `G.FUNCS.evaluate_round` payout calculation:
        // 1. Blind reward (0 if saved by Mr. Bones or Red Stake Small Blind)
        let mut payout = self.state.reward;
        // 2. Unused hands bonus ($1/hand, $2/hand on Green Deck)
        if self.state.plays > 0 && self.state.money_per_hand > 0 {
            payout += self.state.plays * self.state.money_per_hand;
        }
        // 3. Unused discards bonus ($1/discard on Green Deck)
        if self.state.discards > 0 && self.state.money_per_discard > 0 {
            payout += self.state.discards * self.state.money_per_discard;
        }
        // 4. Held Gold Cards (+$3) & Rental (-$3) apply BEFORE interest (`state_events.lua:108,221-222,1191-1202`)!
        let (pre_interest_dollars, joker_cashout) =
            self.trigger_end_of_round_effects(cleared_boss, &mut events, trace);
        self.state.money += pre_interest_dollars;
        payout += joker_cashout;
        // 5. Investment Tag (+$25 on Boss defeat)
        if cleared_boss {
            payout += self.apply_tags_eval_boss(&mut events);
        }
        // 6. Interest: $1 per $5 held BEFORE cashout (AFTER Gold Cards & Rental!), capped at `interest_cap / 5`, plus +$1 per $5 per `To the Moon`!
        if !self.state.no_interest && self.state.money >= 5 {
            let per_5 = 1 + self.count_active_joker("j_to_the_moon") as i32;
            let capped_dollars = self.state.money.min(self.state.interest_cap);
            let interest = (capped_dollars / 5) * per_5;
            payout += interest;
        }
        self.state.money += payout;

        // Anaglyph Deck: gain a free Double Tag after defeating each Boss Blind!
        if cleared_boss && self.config.deck_key == "anaglyph" {
            self.add_tag("tag_double", None, &mut events, trace);
        }

        // Vanilla `state_events.lua:129-138`: update `most_played_poker_hand` ONLY on Boss defeat!
        if cleared_boss {
            self.recompute_most_played_poker_hand();
        }

        // Clear boss effects & restore Juggle Tag temp hand size
        self.clear_boss_on_round_end();
        if self.state.active_juggle_hand_size > 0 {
            self.state.hand_size = self
                .state
                .hand_size
                .saturating_sub(self.state.active_juggle_hand_size)
                .max(1);
            self.state.active_juggle_hand_size = 0;
        }
        self.state.available.clear();
        self.state.discarded.clear();
        self.state.selected_slots.clear();

        if cleared_boss {
            // Exact vanilla timing (`state_events.lua:end_round` + `button_callbacks.lua:cash_out`):
            // after beating a Boss Blind, `ante` increments BEFORE entering the post-Boss shop,
            // refreshing voucher, Small/Big tags, and the next Ante's Boss Blind!
            self.advance_ante_state(trace);
            if self.state.over {
                return events;
            }
        } else {
            self.advance_to_next_blind_slot();
            self.set_active_preblind_progress();
        }

        // Reset per-round targets (Idol/Mail/Castle/Ancient) AFTER `advance_ante_state`!
        self.reset_per_round_target_cards(false);

        // Vanilla `button_callbacks.lua:2918`: shuffle deck with `'cashout'..ante` on cash_out!
        self.state.deck = self.state.master_deck.clone();
        self.state.deck.sort_by_key(|c| c.sort_id);
        let ck = format!("cashout{}", self.state.ante);
        self.lua_rng.pseudoshuffle(&mut self.state.deck, &ck);

        // Enter Shop
        self.enter_shop(&mut events, trace);
        events.push(make_event(
            EventStage::CashOut,
            "cashout",
            format!(
                "Collected ${} and entered Shop",
                payout + pre_interest_dollars
            ),
        ));
        events
    }

    fn handle_shop(&mut self, action_index: usize, trace: &mut TransitionTrace) -> Vec<Event> {
        let mut events = Vec::new();

        // Buy main shop item `14..=23` (REMOVES item from `shop_cards`!)
        if (14..24).contains(&action_index) {
            let slot = action_index - 14;
            if let Some(pos) = self.state.shop_cards.iter().position(|sc| sc.slot == slot) {
                let cost = self.state.shop_cards[pos].buy_cost();
                let fits = match &self.state.shop_cards[pos].item {
                    ShopItemKind::Joker(j) => self.can_fit_joker(j.edition.as_deref()),
                    ShopItemKind::Consumable(c) => self.can_fit_consumable(c.edition.as_deref()),
                    ShopItemKind::PlayingCard { .. } => true,
                };
                if fits && self.can_afford(cost) {
                    let bought = self.state.shop_cards.remove(pos);
                    self.state.money -= cost;
                    self.reindex_shop_cards();
                    match bought.item {
                        ShopItemKind::Joker(j) => {
                            let nm = j.name.clone();
                            self.push_owned_joker(j);
                            events.push(make_event(
                                EventStage::Shop,
                                "buy_joker",
                                format!("Bought {nm}"),
                            ));
                        }
                        ShopItemKind::Consumable(c) => {
                            let nm = c.name.clone();
                            self.push_owned_consumable(c);
                            events.push(make_event(
                                EventStage::Shop,
                                "buy_consumable",
                                format!("Bought {nm}"),
                            ));
                        }
                        ShopItemKind::PlayingCard { card, .. } => {
                            let nm = card.key();
                            self.add_playing_cards_to_deck(vec![card], false);
                            events.push(make_event(
                                EventStage::Shop,
                                "buy_card",
                                format!("Bought playing card {nm}"),
                            ));
                        }
                    }
                }
            }
            return events;
        }

        // Backwards-compatible buy consumable index `24..=25`
        if (24..=25).contains(&action_index) {
            let target_ci = action_index - 24;
            let mut ci = 0;
            let mut pos_found = None;
            for (pos, sc) in self.state.shop_cards.iter().enumerate() {
                if matches!(sc.item, ShopItemKind::Consumable(_)) {
                    if ci == target_ci {
                        pos_found = Some(pos);
                        break;
                    }
                    ci += 1;
                }
            }
            if let Some(pos) = pos_found {
                let slot = self.state.shop_cards[pos].slot;
                return self.handle_shop(14 + slot, trace);
            }
            return events;
        }

        // Buy & Use main shop consumable `86..=95` (exact vanilla `UI_definitions.lua:826-873` + `button_callbacks.lua:2407-2475`:
        // bypasses consumable slot space check for Planets/Hermit/Temperance/Wheel/Judgement/Wraith/Hex/Ectoplasm/Ankh!)
        if (86..=95).contains(&action_index) {
            let slot = action_index - 86;
            if let Some(pos) = self.state.shop_cards.iter().position(|sc| sc.slot == slot) {
                let cost = self.state.shop_cards[pos].buy_cost();
                let can_use = match &self.state.shop_cards[pos].item {
                    ShopItemKind::Consumable(c) => {
                        self.can_use_consumable_id(&c.consumable_id, &c.set, false, false)
                    }
                    _ => false,
                };
                if can_use && self.can_afford(cost) {
                    let bought = self.state.shop_cards.remove(pos);
                    self.state.money -= cost;
                    self.reindex_shop_cards();
                    if let ShopItemKind::Consumable(c) = bought.item {
                        let nm = c.name.clone();
                        self.execute_consumable(&c, &mut events, trace);
                        events.push(make_event(
                            EventStage::Shop,
                            "buy_and_use_consumable",
                            format!("Bought and used {nm}"),
                        ));
                    }
                }
            }
            return events;
        }

        // Sell consumable `26..=27` (slots 0..1) and `96..=101` (slots 2..7)
        if let Some(cslot) = decode_sell_consumable_action(action_index) {
            return self.handle_sell_consumable(cslot);
        }

        // Buy voucher `28` (slot 0) or `66` (slot 1 from Voucher Tag)
        if action_index == 28 || action_index == 66 {
            let vslot = if action_index == 28 { 0 } else { 1 };
            if vslot < self.state.shop_vouchers.len() {
                let cost = self.state.shop_vouchers[vslot].cost;
                if self.can_afford(cost) {
                    let v = self.state.shop_vouchers.remove(vslot);
                    self.state.money -= cost;
                    // Vanilla quirk (`card.lua:redeem`): buying any shop voucher clears `current_round.voucher`.
                    self.state.current_ante_voucher_id = None;
                    self.redeem_voucher_by_id(&v.voucher_id);
                    if matches!(
                        v.voucher_id.as_str(),
                        "v_overstock_norm" | "v_overstock_plus"
                    ) {
                        self.fill_shop_cards_to_size(&mut events, trace);
                    }
                    self.sync_primary_voucher();
                    events.push(make_event(
                        EventStage::Shop,
                        "buy_voucher",
                        format!("Bought voucher: {}", v.name),
                    ));
                }
            }
            return events;
        }

        // Buy booster pack `29..=30`
        if (29..=30).contains(&action_index) {
            let pslot = action_index - 29;
            if pslot < self.state.shop_packs.len() {
                let cost = self.state.shop_packs[pslot].cost;
                if self.can_afford(cost) {
                    let pack = self.state.shop_packs.remove(pslot);
                    self.state.money -= cost;
                    self.open_booster_pack(pack, &mut events, trace);
                }
            }
            return events;
        }

        // Use held consumable `71..=78`
        if (71..=78).contains(&action_index) {
            return self.handle_use_consumable_slot(action_index - 71, trace);
        }

        // Reroll shop `79` (exact vanilla: +$1 per paid reroll, packs & vouchers untouched!)
        if action_index == 79 {
            let cost = self.state.shop_current_reroll_cost;
            if self.can_afford(cost) {
                self.state.money -= cost;
                let was_free = self.state.free_rerolls > 0;
                if was_free {
                    self.state.free_rerolls -= 1;
                } else {
                    self.state.shop_reroll_increase += 1;
                }
                self.state.shop_reroll_count += 1;
                self.recalculate_reroll_cost();
                self.trigger_jokers_reroll_shop();
                self.populate_shop_cards(&mut events, trace);
                events.push(make_event(
                    EventStage::Shop,
                    "reroll_shop",
                    format!("Rerolled shop (cost ${cost})"),
                ));
            }
            return events;
        }

        // Sell Joker `80..=84` / `67..=69`
        if let Some(jslot) = decode_sell_joker_action(action_index) {
            return self.handle_sell_joker(jslot, trace);
        }

        // Reorder Joker `37..=56`
        if let Some(ev) = self.try_handle_reorder_joker(action_index) {
            return ev;
        }

        // Leave shop (`70`: `next_round`)
        self.trigger_jokers_ending_shop(&mut events);
        self.state.shop_cards.clear();
        if self.state.boss_progress == BlindProgress::Defeated {
            trace.add_transient("NEW_ROUND");
            self.advance_ante(trace);
            events.push(make_event(
                EventStage::EndOfRound,
                "next_round",
                format!("Advanced to ante {}", self.state.ante),
            ));
        } else {
            self.prepare_preblind_state();
            events.push(make_event(
                EventStage::EndOfRound,
                "next_round",
                format!("Advanced to {}", self.state.blind_name),
            ));
        }
        events
    }

    fn handle_sell_joker(&mut self, slot: usize, trace: &mut TransitionTrace) -> Vec<Event> {
        let mut events = Vec::new();
        if slot >= self.state.jokers.len() || self.state.jokers[slot].eternal {
            return events;
        }
        // Vanilla: selling Blueprint/Brainstorm copying Luchador or Diet Cola triggers `selling_self`!
        let copied_target_id: Option<String> = crate::jokers::resolve_copy_target(
            &self.state.jokers,
            slot,
            |id| self.is_joker_blueprint_compat(id),
        )
        .and_then(|(t, is_bp)| {
            if is_bp {
                Some(self.state.jokers[t].joker_id.clone())
            } else {
                None
            }
        });
        let sold = self.remove_owned_joker(slot);
        self.state.money += sold.sell_value;
        // Verdant Leaf: selling ANY Joker disables the boss blind!
        if self.state.phase == Phase::Blind
            && !self.state.boss_blind_disabled
            && self.state.active_boss_effect == Some(BossEffect::VerdantLeaf)
        {
            self.disable_active_boss(&mut events);
        }
        self.trigger_joker_selling_self(&sold, copied_target_id.as_deref(), &mut events, trace);
        self.trigger_jokers_selling_card();
        events.push(make_event(
            EventStage::Shop,
            "sell_joker",
            format!("Sold {} (+${})", sold.name, sold.sell_value),
        ));
        events
    }

    fn try_handle_reorder_joker(&mut self, action_index: usize) -> Option<Vec<Event>> {
        if (37..=46).contains(&action_index) {
            let slot = action_index - 37;
            if slot > 0 && slot < self.state.jokers.len() {
                self.state.jokers.swap(slot - 1, slot);
                self.reindex_jokers();
                return Some(vec![make_event(
                    EventStage::Shop,
                    "reorder_joker",
                    format!("Moved joker slot {slot} left"),
                )]);
            }
            return Some(vec![]);
        }
        if (47..=56).contains(&action_index) {
            let slot = action_index - 47;
            if slot + 1 < self.state.jokers.len() {
                self.state.jokers.swap(slot, slot + 1);
                self.reindex_jokers();
                return Some(vec![make_event(
                    EventStage::Shop,
                    "reorder_joker",
                    format!("Moved joker slot {slot} right"),
                )]);
            }
            return Some(vec![]);
        }
        None
    }

    pub(crate) fn handle_use_consumable_slot(
        &mut self,
        slot: usize,
        trace: &mut TransitionTrace,
    ) -> Vec<Event> {
        let mut events = Vec::new();
        if slot >= self.state.consumables.len() {
            return events;
        }
        if !self.can_use_consumable(&self.state.consumables[slot], true) {
            return events;
        }
        let cons = self.state.consumables.remove(slot);
        self.reindex_consumables();
        self.execute_consumable(&cons, &mut events, trace);
        self.reassert_cerulean_bell_selection();
        // Empty hand mid-blind after card destruction (Hanged Man / Immolate): draw or trigger game over!
        if self.state.phase == Phase::Blind
            && self.state.open_pack.is_none()
            && self.state.available.is_empty()
        {
            if !self.state.deck.is_empty() {
                self.draw_after_action();
                self.apply_boss_drawn_to_hand(&mut events);
            }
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

    fn handle_pack_action(&mut self, action_index: usize, trace: &mut TransitionTrace) -> Vec<Event> {
        let mut events = Vec::new();
        // Allow toggling dealt hand cards inside Arcana / Spectral packs!
        if self.state.pack_dealt_hand {
            if action_index < 8 {
                return self.toggle_hand_slot(action_index);
            }
            if (57..=64).contains(&action_index) {
                return self.toggle_hand_slot(8 + (action_index - 57));
            }
        }
        // Vanilla allows selling Jokers, selling consumables, using held consumables, and reordering Jokers while a pack is open!
        if let Some(jslot) = decode_sell_joker_action(action_index) {
            return self.handle_sell_joker(jslot, trace);
        }
        if let Some(ev) = self.try_handle_reorder_joker(action_index) {
            return ev;
        }
        if let Some(cslot) = decode_sell_consumable_action(action_index) {
            return self.handle_sell_consumable(cslot);
        }
        if (71..=78).contains(&action_index) {
            return self.handle_use_consumable_slot(action_index - 71, trace);
        }
        if action_index == 36 {
            let pname = self
                .state
                .open_pack
                .as_ref()
                .map(|p| p.pack_type.clone())
                .unwrap_or_default();
            self.trigger_jokers_skip_booster(&mut events);
            events.push(make_event(
                EventStage::Shop,
                "skip_pack",
                format!("Skipped {pname}"),
            ));
            self.close_open_pack(&mut events, trace);
            return events;
        }
        if (31..=35).contains(&action_index) {
            let cidx = action_index - 31;
            if !self.can_pick_pack_choice(cidx, false) {
                return events;
            }
            let choice = match self.state.open_pack.as_ref().and_then(|p| p.choices.get(cidx)) {
                Some(c) => c.clone(),
                None => return events,
            };
            if let Some(ref cid) = choice.consumable_id {
                // Exact vanilla: Arcana / Celestial / Spectral pack picks USE the card immediately!
                if let Some(spec) = self.pools.consumable_by_id.get(cid).cloned() {
                    let sid = self.alloc_sort_id();
                    let inst = make_consumable_instance(
                        &spec,
                        sid,
                        self.state.discount_percent,
                        self.state.inflation,
                        self.has_active_joker("j_astronomer"),
                        None,
                    );
                    self.execute_consumable(&inst, &mut events, trace);
                    self.state.selected_slots.clear();
                    events.push(make_event(
                        EventStage::Shop,
                        "pack_pick",
                        format!("Used {} from pack", choice.name),
                    ));
                }
            } else if let Some(joker) = choice.joker {
                if self.can_fit_joker(joker.edition.as_deref()) {
                    let nm = joker.name.clone();
                    self.push_owned_joker(joker);
                    events.push(make_event(
                        EventStage::Shop,
                        "pack_pick",
                        format!("Picked {nm} from pack"),
                    ));
                } else {
                    events.push(make_event(
                        EventStage::Shop,
                        "pack_pick_full",
                        format!("No room for {}", choice.name),
                    ));
                }
            } else if let Some(card) = choice.card {
                let nm = card.key();
                self.add_playing_cards_to_deck(vec![card], false);
                events.push(make_event(
                    EventStage::Shop,
                    "pack_pick",
                    format!("Added {nm} to deck from Standard Pack"),
                ));
            }

            let done = if let Some(ref mut pack) = self.state.open_pack {
                if cidx < pack.choices.len() {
                    pack.choices.remove(cidx);
                }
                for (i, ch) in pack.choices.iter_mut().enumerate() {
                    ch.index = i;
                }
                pack.picks_remaining = pack.picks_remaining.saturating_sub(1);
                pack.picks_remaining == 0 || pack.choices.is_empty()
            } else {
                true
            };
            if done {
                self.close_open_pack(&mut events, trace);
            }
        }
        events
    }

    pub fn snapshot(&self) -> Snapshot {
        let mut blind_states = BTreeMap::new();
        blind_states.insert("Small".into(), self.state.small_progress.as_str().into());
        blind_states.insert("Big".into(), self.state.big_progress.as_str().into());
        blind_states.insert("Boss".into(), self.state.boss_progress.as_str().into());

        let selected_slots: Vec<usize> = self.state.selected_slots.iter().copied().collect();
        let selected: Vec<CardInstance> = selected_slots
            .iter()
            .filter_map(|&s| self.state.available.get(s).cloned())
            .collect();

        let shop_jokers: Vec<JokerInstance> = self
            .state
            .shop_cards
            .iter()
            .filter_map(|sc| match &sc.item {
                ShopItemKind::Joker(j) => Some(j.clone()),
                _ => None,
            })
            .collect();
        let shop_consumables: Vec<ConsumableInstance> = self
            .state
            .shop_cards
            .iter()
            .filter_map(|sc| match &sc.item {
                ShopItemKind::Consumable(c) => Some(c.clone()),
                _ => None,
            })
            .collect();

        let small_tag = self.state.small_tag_id.as_deref().and_then(|id| {
            self.pools
                .tag_by_id
                .get(id)
                .map(|sp| TagInfo::from_spec(sp, self.state.small_tag_orbital.clone()))
        });
        let big_tag = self.state.big_tag_id.as_deref().and_then(|id| {
            self.pools
                .tag_by_id
                .get(id)
                .map(|sp| TagInfo::from_spec(sp, self.state.big_tag_orbital.clone()))
        });

        let (pack_limit, pack_highlighted_limit) = if let Some(ref op) = self.state.open_pack {
            (Some(op.choices.len() as i32), Some(op.picks_remaining as i32))
        } else {
            (Some(2), Some(1))
        };

        let req_f64 = self.required_score_f64();
        let deck_out = if self.state.phase == Phase::Blind || self.state.pack_dealt_hand {
            self.state.deck.clone()
        } else {
            self.state.master_deck.clone()
        };

        Snapshot {
            phase: self.state.phase.clone(),
            stage: self.state.phase.as_stage_name().to_string(),
            lua_state: if self.state.open_pack.is_some() {
                match self
                    .state
                    .open_pack
                    .as_ref()
                    .map(|p| p.kind.as_str())
                    .unwrap_or("")
                {
                    "Arcana" => "TAROT_PACK".to_string(),
                    "Celestial" => "PLANET_PACK".to_string(),
                    "Spectral" => "SPECTRAL_PACK".to_string(),
                    "Standard" => "STANDARD_PACK".to_string(),
                    "Buffoon" => "BUFFOON_PACK".to_string(),
                    _ => "SMODS_BOOSTER_OPENED".to_string(),
                }
            } else {
                self.state.phase.as_lua_state_name().to_string()
            },
            round: self.state.round,
            ante: self.state.ante,
            stake: self.state.stake,
            blind_name: self.state.blind_name.clone(),
            boss_effect: self.state.boss_effect.clone(),
            boss_blind_name: self.state.boss_blind.name.clone(),
            boss_blind_id: self.state.boss_blind.id.clone(),
            boss_blind_disabled: self.state.boss_blind_disabled,
            score: self.state.score,
            required_score: f64_to_i32_sat(req_f64),
            score_f64: self.state.score_f64,
            required_score_f64: req_f64,
            last_final_chips: self.state.last_final_chips,
            last_final_mult: self.state.last_final_mult,
            plays: self.state.plays,
            discards: self.state.discards,
            hands_played_this_round: self.state.hands_played_this_round,
            discards_used_this_round: self.state.discards_used_this_round,
            money: self.state.money,
            shop_reroll_cost: self.state.shop_current_reroll_cost,
            shop_reroll_count: self.state.shop_reroll_count,
            free_rerolls: self.state.free_rerolls,
            reward: self.state.reward,
            deck: deck_out,
            available: self.state.available.clone(),
            selected,
            discarded: self.state.discarded.clone(),
            jokers: self.state.jokers.clone(),
            shop_jokers,
            consumables: self.state.consumables.clone(),
            shop_consumables,
            shop_cards: self.state.shop_cards.clone(),
            consumable_slot_limit: self.effective_consumable_slot_limit(),
            joker_slot_limit: self.effective_joker_slot_limit(),
            hand_size: self.state.hand_size,
            hand_levels: self.state.hand_levels.clone(),
            hand_stats: self.state.hand_stats.clone(),
            blind_states,
            selected_slots,
            owned_vouchers: self.state.owned_vouchers.clone(),
            shop_voucher: self.state.shop_voucher.clone(),
            shop_vouchers: self.state.shop_vouchers.clone(),
            shop_packs: self.state.shop_packs.clone(),
            open_pack: self.state.open_pack.clone(),
            active_tags: self.state.active_tags.clone(),
            won: self.state.won,
            over: self.state.over,
            seed_str: self.config.seed_str.clone(),
            deck_name: self.config.deck_key.clone(),
            stake_name: stake_int_to_name(self.config.stake).to_string(),
            deck_limit: self.state.master_deck.len() as i32,
            play_card_limit: 5,
            pack_limit,
            pack_highlighted_limit,
            small_tag,
            big_tag,
            boss_tag: None,
            unused_discards: self.state.unused_discards,
            skipped_blind_count: self.state.skipped_blind_count,
            small_blind_score: self.required_score_for_slot(BlindSlot::Small),
            big_blind_score: self.required_score_for_slot(BlindSlot::Big),
            boss_blind_score: self.required_score_for_slot(BlindSlot::Boss),
        }
    }
}

fn decode_sell_joker_action(action_index: usize) -> Option<usize> {
    if (80..=84).contains(&action_index) {
        Some(action_index - 80)
    } else if (67..=69).contains(&action_index) {
        Some(5 + (action_index - 67))
    } else {
        None
    }
}

fn decode_sell_consumable_action(action_index: usize) -> Option<usize> {
    if (26..=27).contains(&action_index) {
        Some(action_index - 26)
    } else if (96..=101).contains(&action_index) {
        Some(2 + (action_index - 96))
    } else {
        None
    }
}

fn normalize_deck_key(raw: &str) -> String {
    let lower = raw.trim().to_lowercase();
    let stripped = lower.strip_prefix("b_").unwrap_or(&lower);
    let stripped = stripped.strip_suffix(" deck").unwrap_or(stripped).trim();
    if stripped.is_empty() {
        "red".to_string()
    } else {
        stripped.to_string()
    }
}

impl EngineState {
    fn blank(initial_boss: BlindSpec, config: &RunConfig) -> Self {
        Self {
            phase: Phase::PreBlind,
            round: 0,
            ante: config.ante_start,
            stake: config.stake,
            max_ante: config.max_ante,
            blind: BlindKind::Small,
            blind_name: "Small Blind".to_string(),
            boss_effect: "None".to_string(),
            current_blind_slot: BlindSlot::Small,
            small_progress: BlindProgress::Select,
            big_progress: BlindProgress::Upcoming,
            boss_progress: BlindProgress::Upcoming,
            boss_blind: initial_boss,
            bosses_used: BTreeMap::new(),
            boss_rerolled_this_ante: false,
            score: 0,
            score_f64: 0.0,
            last_final_chips: 0.0,
            last_final_mult: 0.0,
            plays: 4,
            discards: 3,
            money: 4,
            reward: 3,
            saved_by_mr_bones: false,
            shop_size: 2,
            shop_base_reroll_cost: 5,
            shop_reroll_increase: 0,
            shop_current_reroll_cost: 5,
            shop_reroll_count: 0,
            free_rerolls: 0,
            shop_temp_reroll_zero: false,
            shop_d6ed: false,
            shop_free: false,
            first_shop_buffoon: false,
            discount_percent: 0,
            inflation: 0,
            interest_cap: 25,
            no_interest: false,
            money_per_hand: 1,
            money_per_discard: 0,
            ante_scaling: 1.0,
            edition_rate: 1.0,
            joker_rate: 20.0,
            tarot_rate: 4.0,
            planet_rate: 4.0,
            playing_card_rate: 0.0,
            spectral_rate: 0.0,
            master_deck: Vec::new(),
            starting_deck_size: 52,
            deck: Vec::new(),
            available: Vec::new(),
            selected_slots: BTreeSet::new(),
            discarded: Vec::new(),
            hand_sort_mode: HandSortMode::RankDesc,
            pack_dealt_hand: false,
            saved_phase_before_pack: None,
            jokers: Vec::new(),
            shop_cards: Vec::new(),
            consumables: Vec::new(),
            consumable_slot_limit: CONSUMABLE_SLOT_LIMIT,
            owned_vouchers: Vec::new(),
            used_vouchers: BTreeSet::new(),
            shop_vouchers: Vec::new(),
            shop_voucher: None,
            current_ante_voucher_id: None,
            shop_packs: Vec::new(),
            open_pack: None,
            pending_free_packs: Vec::new(),
            hand_levels: BTreeMap::new(),
            hand_stats: BTreeMap::new(),
            most_played_poker_hand: "High Card".to_string(),
            last_hand_played: None,
            total_hands_played: 0,
            hands_played_this_round: 0,
            discards_used_this_round: 0,
            unused_discards: 0,
            skipped_blind_count: 0,
            tarot_used_total: 0,
            unique_planets_set: BTreeSet::new(),
            unique_planets_used: 0,
            last_tarot_planet: None,
            ecto_minus: 1,
            pool_flags: BTreeSet::new(),
            banned_keys: BTreeSet::new(),
            base_plays: 4,
            base_discards: 3,
            hand_size: HAND_LIMIT,
            joker_slot_limit: JOKER_LIMIT,
            boss_blind_disabled: false,
            active_boss_effect: None,
            debuffed_cards: BTreeSet::new(),
            boss_hand_types_played: BTreeSet::new(),
            boss_forced_hand_type: None,
            boss_manacle_hand_size_reduced: false,
            boss_prepped: false,
            boss_triggered: false,
            boss_discards_sub: 0,
            boss_hands_sub: 0,
            todo_list_target: None,
            idol_suit: Suit::Spades,
            idol_rank: Rank::Ace,
            mail_rank: Rank::Ace,
            ancient_suit: Suit::Spades,
            castle_suit: Suit::Spades,
            small_tag_id: None,
            small_tag_orbital: None,
            big_tag_id: None,
            big_tag_orbital: None,
            active_tags: Vec::new(),
            active_juggle_hand_size: 0,
            next_card_id: 1,
            next_sort_id: 1,
            won: false,
            over: false,
        }
    }
}

#[cfg(test)]
mod tests_sim2real;
