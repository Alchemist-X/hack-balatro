//! Exact vanilla Balatro 1.0.1o pools, scaling, cost formula, decks, and stakes.
//!
//! Mirrors `game.lua:init_item_prototypes`, `functions/common_events.lua`,
//! `functions/misc_functions.lua:get_blind_amount`, `card.lua:set_cost`, and `back.lua`.

use crate::lua_rng::BalatroRng;
use crate::types::{
    BoosterPackInstance, CardInstance, ConsumableInstance, JokerInstance, Rank, Suit,
    TransitionTrace, VoucherInstance, HAND_NAMES,
};
use balatro_spec::{BlindSpec, BoosterSpec, ConsumableSpec, JokerSpec, RulesetBundle, TagSpec, VoucherSpec};
use std::collections::{BTreeMap, BTreeSet};

/// Exact port of `get_blind_amount(ante)` in `functions/misc_functions.lua` (Balatro 1.0.1o-FULL).
pub fn get_blind_amount(ante: i32, scaling: u8) -> f64 {
    if ante < 1 {
        return 100.0;
    }
    let amounts: [f64; 8] = match scaling {
        2 => [300.0, 900.0, 2600.0, 8000.0, 20000.0, 36000.0, 60000.0, 100000.0],
        3 => [300.0, 1000.0, 3200.0, 9000.0, 25000.0, 60000.0, 110000.0, 200000.0],
        _ => [300.0, 800.0, 2000.0, 5000.0, 11000.0, 20000.0, 35000.0, 50000.0],
    };
    if ante <= 8 {
        return amounts[(ante - 1) as usize];
    }
    let k = 0.75_f64;
    let a = amounts[7];
    let b = 1.6_f64;
    let c = (ante - 8) as f64;
    let d = 1.0 + 0.2 * c;
    let mut amount = (a * (b + (k * c).powf(d)).powf(c)).floor();
    if amount.is_finite() && amount >= 10.0 {
        let p = 10.0_f64.powf(amount.log10().floor() - 1.0);
        if p > 0.0 {
            amount -= amount % p;
        }
    }
    amount
}

/// Smooth continuous blind-base interpolation across vanilla stake tiers
/// (`scale_level`: `1.0` = White/Red `1x`, `2.0` = Green/Black/Blue `2x`, `3.0` = Purple/Orange/Gold `4x`).
/// Exact identity with `get_blind_amount` at integer levels `1.0`, `2.0`, `3.0`.
/// Used ONLY when `RunConfig.blind_scale_override` is explicitly set during RL training curricula.
pub fn get_blind_amount_continuous(ante: i32, scale_level: f64) -> f64 {
    let s = scale_level.clamp(1.0, 4.0);
    if (s - 1.0).abs() < 1e-9 {
        return get_blind_amount(ante, 1);
    }
    if (s - 2.0).abs() < 1e-9 {
        return get_blind_amount(ante, 2);
    }
    if (s - 3.0).abs() < 1e-9 {
        return get_blind_amount(ante, 3);
    }
    let raw = if s < 2.0 {
        let t = s - 1.0;
        let b1 = get_blind_amount(ante, 1);
        let b2 = get_blind_amount(ante, 2);
        b1.powf(1.0 - t) * b2.powf(t)
    } else if s < 3.0 {
        let t = s - 2.0;
        let b2 = get_blind_amount(ante, 2);
        let b3 = get_blind_amount(ante, 3);
        b2.powf(1.0 - t) * b3.powf(t)
    } else {
        let t = s - 3.0;
        get_blind_amount(ante, 3) * 2.0_f64.powf(t)
    };
    if ante <= 8 && raw >= 100.0 {
        (raw / 50.0).round() * 50.0
    } else {
        raw.round()
    }
}

/// Vanilla `Stake` modifiers (`game.lua:start_run`, Stakes 1..=8).
#[derive(Debug, Clone, Copy)]
pub struct StakeModifiers {
    pub no_small_blind_reward: bool,
    pub scaling: u8,
    pub enable_eternals: bool,
    pub discard_delta: i32,
    pub enable_perishables: bool,
    pub enable_rentals: bool,
}

impl StakeModifiers {
    pub fn from_stake(stake: i32) -> Self {
        Self {
            no_small_blind_reward: stake >= 2,
            scaling: if stake >= 6 {
                3
            } else if stake >= 3 {
                2
            } else {
                1
            },
            enable_eternals: stake >= 4,
            discard_delta: if stake >= 5 { -1 } else { 0 },
            enable_perishables: stake >= 7,
            enable_rentals: stake >= 8,
        }
    }
}

/// Vanilla `Card:set_cost()` formula (`card.lua:369-388`).
pub fn compute_card_costs(
    base_cost: i32,
    edition: Option<&str>,
    discount_percent: i32,
    inflation: i32,
    extra_sell_value: i32,
    is_planet_or_celestial: bool,
    has_astronomer: bool,
    rental: bool,
    couponed: bool,
) -> (i32, i32) {
    let edition_extra = match edition {
        Some("e_foil") => 2,
        Some("e_holo") => 3,
        Some("e_polychrome") => 5,
        Some("e_negative") => 5,
        _ => 0,
    };
    let extra_cost = inflation + edition_extra;
    let raw = ((base_cost + extra_cost) as f64 + 0.5) * ((100 - discount_percent) as f64) / 100.0;
    let mut cost = (raw.floor() as i32).max(1);
    if is_planet_or_celestial && has_astronomer {
        cost = 0;
    }
    if rental {
        cost = 1;
    }
    let sell_value = (cost / 2).max(1) + extra_sell_value;
    let buy_cost = if couponed { 0 } else { cost };
    (buy_cost, sell_value)
}

/// Pre-sorted vanilla pools mirroring `G.P_CENTER_POOLS` and `G.P_JOKER_RARITY_POOLS`.
#[derive(Debug, Clone)]
pub struct VanillaPools {
    pub jokers_by_rarity: [Vec<JokerSpec>; 4],
    pub joker_by_id: BTreeMap<String, JokerSpec>,
    pub tarots: Vec<ConsumableSpec>,
    pub planets: Vec<ConsumableSpec>,
    pub spectrals: Vec<ConsumableSpec>,
    pub consumable_by_id: BTreeMap<String, ConsumableSpec>,
    pub vouchers: Vec<VoucherSpec>,
    pub voucher_by_id: BTreeMap<String, VoucherSpec>,
    pub boosters: Vec<BoosterSpec>,
    pub booster_by_id: BTreeMap<String, BoosterSpec>,
    pub tags: Vec<TagSpec>,
    pub tag_by_id: BTreeMap<String, TagSpec>,
    pub blinds: Vec<BlindSpec>,
}

impl VanillaPools {
    pub fn from_bundle(bundle: &RulesetBundle) -> Self {
        let mut jokers = bundle.jokers.clone();
        jokers.sort_by_key(|j| j.order);
        let mut jokers_by_rarity: [Vec<JokerSpec>; 4] = Default::default();
        let mut joker_by_id = BTreeMap::new();
        for j in jokers {
            let bucket = (j.rarity.clamp(1, 4) - 1) as usize;
            jokers_by_rarity[bucket].push(j.clone());
            joker_by_id.insert(j.id.clone(), j);
        }

        let mut tarots = Vec::new();
        let mut planets = Vec::new();
        let mut spectrals = Vec::new();
        let mut consumable_by_id = BTreeMap::new();
        for c in &bundle.consumables {
            match c.set.as_str() {
                "Tarot" => {
                    tarots.push(c.clone());
                    consumable_by_id.insert(c.id.clone(), c.clone());
                }
                "Planet" => {
                    planets.push(c.clone());
                    consumable_by_id.insert(c.id.clone(), c.clone());
                }
                "Spectral" => {
                    spectrals.push(c.clone());
                    consumable_by_id.insert(c.id.clone(), c.clone());
                }
                _ => {}
            }
        }
        tarots.sort_by_key(|c| c.order);
        planets.sort_by_key(|c| c.order);
        spectrals.sort_by_key(|c| c.order);

        let mut vouchers = if bundle.vouchers.is_empty() {
            fallback_vouchers()
        } else {
            bundle.vouchers.clone()
        };
        vouchers.sort_by_key(|v| v.order);
        let mut voucher_by_id = BTreeMap::new();
        for v in &vouchers {
            voucher_by_id.insert(v.id.clone(), v.clone());
        }

        let mut boosters = if bundle.boosters.is_empty() {
            fallback_boosters()
        } else {
            bundle.boosters.clone()
        };
        boosters.sort_by_key(|b| b.order);
        let mut booster_by_id = BTreeMap::new();
        for b in &boosters {
            booster_by_id.insert(b.id.clone(), b.clone());
        }

        let mut tags = if bundle.tags.is_empty() {
            fallback_tags()
        } else {
            bundle.tags.clone()
        };
        tags.sort_by_key(|t| t.order);
        let mut tag_by_id = BTreeMap::new();
        for t in &tags {
            tag_by_id.insert(t.id.clone(), t.clone());
        }

        let mut blinds = bundle.blinds.clone();
        blinds.sort_by_key(|b| b.order);

        Self {
            jokers_by_rarity,
            joker_by_id,
            tarots,
            planets,
            spectrals,
            consumable_by_id,
            vouchers,
            voucher_by_id,
            boosters,
            booster_by_id,
            tags,
            tag_by_id,
            blinds,
        }
    }
}

/// Exact sorted 52 vanilla `G.P_CARDS` keys (`"C_2"`, `"C_3"`, ..., `"S_T"`).
pub fn all_p_cards_sorted() -> Vec<(Suit, Rank, String)> {
    let mut out = Vec::with_capacity(52);
    for suit in [Suit::Clubs, Suit::Diamonds, Suit::Hearts, Suit::Spades] {
        for rank in Rank::ALL {
            let k = format!("{}_{}", suit.code(), rank.code());
            out.push((suit, rank, k));
        }
    }
    out.sort_by(|a, b| a.2.cmp(&b.2));
    out
}

/// Pick a random playing card front (`pseudorandom_element(G.P_CARDS, pseudoseed(key))`).
pub fn random_playing_card_front(rng: &mut BalatroRng, key: &str) -> (Suit, Rank) {
    let all = all_p_cards_sorted();
    let idx = rng.pick_array_index(all.len(), key);
    (all[idx].0, all[idx].1)
}

/// Exact vanilla `poll_edition(_key, _mod, _no_neg, _guaranteed)` (`functions/common_events.lua`).
pub fn poll_edition(
    rng: &mut BalatroRng,
    key: &str,
    mod_mult: f64,
    edition_rate: f64,
    no_neg: bool,
    guaranteed: bool,
    trace: &mut TransitionTrace,
) -> Option<String> {
    let poll = rng.pseudorandom(key);
    let ed = if guaranteed {
        if poll > 1.0 - 0.003 * 25.0 && !no_neg {
            Some("e_negative".to_string())
        } else if poll > 1.0 - 0.006 * 25.0 {
            Some("e_polychrome".to_string())
        } else if poll > 1.0 - 0.02 * 25.0 {
            Some("e_holo".to_string())
        } else if poll > 1.0 - 0.04 * 25.0 {
            Some("e_foil".to_string())
        } else {
            None
        }
    } else if poll > 1.0 - 0.003 * mod_mult && !no_neg {
        Some("e_negative".to_string())
    } else if poll > 1.0 - 0.006 * edition_rate * mod_mult {
        Some("e_polychrome".to_string())
    } else if poll > 1.0 - 0.02 * edition_rate * mod_mult {
        Some("e_holo".to_string())
    } else if poll > 1.0 - 0.04 * edition_rate * mod_mult {
        Some("e_foil".to_string())
    } else {
        None
    };
    trace.add_rng_call(key, format!("{poll:.6}"), vec![]);
    ed
}

/// Exact vanilla `G.P_CENTER_POOLS.Enhanced` keys sorted by `order` (`1..=8`).
pub const ENHANCEMENT_KEYS: [&str; 8] = [
    "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold", "m_lucky",
];

pub fn poll_enhancement(rng: &mut BalatroRng, key: &str) -> String {
    let idx = rng.pick_array_index(ENHANCEMENT_KEYS.len(), key);
    ENHANCEMENT_KEYS[idx].to_string()
}

pub fn poll_standard_pack_seal(rng: &mut BalatroRng, ante: i32) -> Option<String> {
    let key = format!("stdseal{ante}");
    let poll = rng.pseudorandom(&key);
    if poll > 0.8 {
        let tkey = format!("stdsealtype{ante}");
        let tp = rng.pseudorandom(&tkey);
        if tp > 0.75 {
            Some("Red".to_string())
        } else if tp > 0.5 {
            Some("Blue".to_string())
        } else if tp > 0.25 {
            Some("Gold".to_string())
        } else {
            Some("Purple".to_string())
        }
    } else {
        None
    }
}

/// Context needed by `get_current_pool` for exact vanilla culling.
pub struct PoolQuery {
    pub ante: i32,
    pub all_unlocked: bool,
    pub has_showman: bool,
    pub used_jokers: BTreeSet<String>,
    pub used_vouchers: BTreeSet<String>,
    pub shop_voucher_ids: Vec<String>,
    pub banned_keys: BTreeSet<String>,
    pub pool_flags: BTreeSet<String>,
    pub owned_enhancements: BTreeSet<String>,
    pub played_hand_names: BTreeSet<String>,
}

impl PoolQuery {
    pub fn as_ref(&self) -> &Self {
        self
    }
}

pub fn poll_joker_key(
    pools: &VanillaPools,
    rng: &mut BalatroRng,
    query: &PoolQuery,
    forced_rarity: Option<f64>,
    legendary: bool,
    append: &str,
    trace: &mut TransitionTrace,
) -> String {
    let rarity: usize = if legendary {
        4
    } else {
        let r = match forced_rarity {
            Some(v) => v,
            None => {
                let rkey = format!("rarity{}{}", query.ante, append);
                let v = rng.pseudorandom(&rkey);
                trace.add_rng_call(rkey, format!("{v:.6}"), vec![]);
                v
            }
        };
        if r > 0.95 {
            3
        } else if r > 0.7 {
            2
        } else {
            1
        }
    };

    let starting = &pools.jokers_by_rarity[rarity - 1];
    let mut pool: Vec<&str> = Vec::with_capacity(starting.len());
    let mut count = 0_usize;
    for j in starting {
        let mut add = !(query.used_jokers.contains(&j.id) && !query.has_showman)
            && (query.all_unlocked || j.unlocked || j.rarity == 4);
        if add {
            if let Some(ref gate) = j.enhancement_gate {
                if !query.owned_enhancements.contains(gate) {
                    add = false;
                }
            }
        }
        if let Some(ref nf) = j.no_pool_flag {
            if query.pool_flags.contains(nf) {
                add = false;
            }
        }
        if let Some(ref yf) = j.yes_pool_flag {
            if !query.pool_flags.contains(yf) {
                add = false;
            }
        }
        if add && !query.banned_keys.contains(&j.id) {
            pool.push(j.id.as_str());
            count += 1;
        } else {
            pool.push("UNAVAILABLE");
        }
    }
    if count == 0 {
        pool.clear();
        pool.push("j_joker");
    }
    let pool_key = if legendary {
        format!("Joker{rarity}")
    } else {
        format!("Joker{rarity}{append}{}", query.ante)
    };
    let chosen = resample_pool(rng, &pool, &pool_key, trace);
    chosen.to_string()
}

pub fn poll_consumable_key(
    pools: &VanillaPools,
    rng: &mut BalatroRng,
    query: &PoolQuery,
    set: &str,
    append: &str,
    soulable: bool,
    trace: &mut TransitionTrace,
) -> String {
    if soulable && !query.banned_keys.contains("c_soul") {
        if (set == "Tarot" || set == "Spectral" || set == "Tarot_Planet")
            && !(query.used_jokers.contains("c_soul") && !query.has_showman)
        {
            let sk = format!("soul_{set}{}", query.ante);
            if rng.pseudorandom(&sk) > 0.997 {
                return "c_soul".to_string();
            }
        }
        if (set == "Planet" || set == "Spectral")
            && !(query.used_jokers.contains("c_black_hole") && !query.has_showman)
        {
            let sk = format!("soul_{set}{}", query.ante);
            if rng.pseudorandom(&sk) > 0.997 {
                return "c_black_hole".to_string();
            }
        }
    }

    let starting: &[ConsumableSpec] = match set {
        "Tarot" => &pools.tarots,
        "Planet" => &pools.planets,
        "Spectral" => &pools.spectrals,
        _ => &pools.tarots,
    };
    let mut pool: Vec<&str> = Vec::with_capacity(starting.len());
    let mut count = 0_usize;
    for c in starting {
        let mut add = !(query.used_jokers.contains(&c.id) && !query.has_showman)
            && (query.all_unlocked || c.unlocked);
        if add && c.set == "Planet" && c.softlock {
            let ht = c
                .config
                .get("hand_type")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            if !query.played_hand_names.contains(ht) {
                add = false;
            }
        }
        if c.name == "Black Hole" || c.name == "The Soul" {
            add = false;
        }
        if add && !query.banned_keys.contains(&c.id) {
            pool.push(c.id.as_str());
            count += 1;
        } else {
            pool.push("UNAVAILABLE");
        }
    }
    if count == 0 {
        pool.clear();
        pool.push(match set {
            "Planet" => "c_pluto",
            "Spectral" => "c_incantation",
            _ => "c_strength",
        });
    }
    let pool_key = format!("{set}{append}{}", query.ante);
    resample_pool(rng, &pool, &pool_key, trace).to_string()
}

pub fn poll_voucher_key(
    pools: &VanillaPools,
    rng: &mut BalatroRng,
    query: &PoolQuery,
    from_tag: bool,
    trace: &mut TransitionTrace,
) -> String {
    let mut pool: Vec<&str> = Vec::with_capacity(pools.vouchers.len());
    let mut count = 0_usize;
    for v in &pools.vouchers {
        let mut add = !(query.used_jokers.contains(&v.id) && !query.has_showman)
            && (query.all_unlocked || v.unlocked)
            && !query.used_vouchers.contains(&v.id)
            && !query.shop_voucher_ids.iter().any(|s| s == &v.id);
        if add {
            for req in &v.requires {
                if !query.used_vouchers.contains(req) {
                    add = false;
                    break;
                }
            }
        }
        if add && !query.banned_keys.contains(&v.id) {
            pool.push(v.id.as_str());
            count += 1;
        } else {
            pool.push("UNAVAILABLE");
        }
    }
    if count == 0 {
        pool.clear();
        pool.push("v_blank");
    }
    let pool_key = if from_tag {
        "Voucher_fromtag".to_string()
    } else {
        format!("Voucher{}", query.ante)
    };
    resample_pool(rng, &pool, &pool_key, trace).to_string()
}

pub fn poll_tag_key(
    pools: &VanillaPools,
    rng: &mut BalatroRng,
    ante: i32,
    append: &str,
    banned_keys: &BTreeSet<String>,
    trace: &mut TransitionTrace,
) -> String {
    let mut pool: Vec<&str> = Vec::with_capacity(pools.tags.len());
    let mut count = 0_usize;
    for t in &pools.tags {
        let ok_ante = t.min_ante.map(|m| m <= ante).unwrap_or(true);
        if ok_ante && !banned_keys.contains(&t.id) {
            pool.push(t.id.as_str());
            count += 1;
        } else {
            pool.push("UNAVAILABLE");
        }
    }
    if count == 0 {
        pool.clear();
        pool.push("tag_handy");
    }
    let pool_key = format!("Tag{append}{ante}");
    resample_pool(rng, &pool, &pool_key, trace).to_string()
}

/// Exact vanilla `get_new_boss()` (`functions/common_events.lua`).
pub fn poll_boss_blind(
    pools: &VanillaPools,
    rng: &mut BalatroRng,
    ante: i32,
    win_ante: i32,
    bosses_used: &mut BTreeMap<String, i32>,
    banned_keys: &BTreeSet<String>,
    trace: &mut TransitionTrace,
) -> BlindSpec {
    let win_ante = win_ante.max(1);
    let eff_ante = ante.max(1);
    let is_showdown_ante = ante >= 2 && (ante % win_ante == 0);

    let mut eligible: Vec<(&BlindSpec, i32)> = Vec::new();
    for b in &pools.blinds {
        if !b.boss || banned_keys.contains(&b.id) {
            continue;
        }
        let ok = if !b.showdown {
            b.min_ante.unwrap_or(1) <= eff_ante && (!is_showdown_ante || ante < 2)
        } else {
            is_showdown_ante
        };
        if ok {
            let used = bosses_used.get(&b.id).copied().unwrap_or(0);
            eligible.push((b, used));
        }
    }
    if eligible.is_empty() {
        for b in &pools.blinds {
            if b.boss {
                let used = bosses_used.get(&b.id).copied().unwrap_or(0);
                eligible.push((b, used));
            }
        }
    }
    let min_use = eligible.iter().map(|(_, u)| *u).min().unwrap_or(0);
    let mut keys: Vec<&str> = eligible
        .iter()
        .filter(|(_, u)| *u <= min_use)
        .map(|(b, _)| b.id.as_str())
        .collect();
    keys.sort_unstable();
    let chosen_id = rng.pick_sorted_key(&keys, "boss").to_string();
    *bosses_used.entry(chosen_id.clone()).or_insert(0) += 1;
    trace.add_rng_call("boss", chosen_id.clone(), vec![]);
    pools
        .blinds
        .iter()
        .find(|b| b.id == chosen_id)
        .cloned()
        .unwrap_or_else(|| pools.blinds.iter().find(|b| b.boss).unwrap().clone())
}

/// Exact vanilla `get_pack(_key, _type)` (`functions/common_events.lua`).
pub fn poll_booster_spec(
    pools: &VanillaPools,
    rng: &mut BalatroRng,
    ante: i32,
    first_shop_buffoon: &mut bool,
    key: &str,
    kind_filter: Option<&str>,
    banned_keys: &BTreeSet<String>,
    trace: &mut TransitionTrace,
) -> BoosterSpec {
    if !*first_shop_buffoon && !banned_keys.contains("p_buffoon_normal_1") && kind_filter.is_none() {
        *first_shop_buffoon = true;
        let which = rng.raw_random_range(1, 2);
        let id = format!("p_buffoon_normal_{which}");
        if let Some(spec) = pools.booster_by_id.get(&id) {
            trace.add_rng_call("first_shop_buffoon", id, vec![]);
            return spec.clone();
        }
    }
    let mut cume = 0.0_f64;
    for b in &pools.boosters {
        if (kind_filter.is_none() || kind_filter == Some(b.kind.as_str()))
            && !banned_keys.contains(&b.id)
        {
            cume += b.weight;
        }
    }
    let pkey = format!("{key}{ante}");
    let poll = rng.pseudorandom(&pkey) * cume;
    let mut it = 0.0_f64;
    for b in &pools.boosters {
        if (kind_filter.is_none() || kind_filter == Some(b.kind.as_str()))
            && !banned_keys.contains(&b.id)
        {
            it += b.weight;
            if it >= poll && it - b.weight <= poll {
                trace.add_rng_call(pkey, b.id.clone(), vec![]);
                return b.clone();
            }
        }
    }
    pools.boosters[0].clone()
}

pub fn make_booster_instance(
    spec: &BoosterSpec,
    discount_percent: i32,
    inflation: i32,
    has_astronomer: bool,
    from_tag: bool,
) -> BoosterPackInstance {
    let is_celestial = spec.kind == "Celestial";
    let (buy_cost, _) = compute_card_costs(
        spec.cost,
        None,
        discount_percent,
        inflation,
        0,
        is_celestial,
        has_astronomer,
        false,
        from_tag,
    );
    BoosterPackInstance {
        booster_id: spec.id.clone(),
        pack_type: spec.name.clone(),
        kind: spec.kind.clone(),
        cost: buy_cost,
        base_cost: spec.cost,
        extra: spec.extra,
        couponed: from_tag,
        from_tag,
        choices: Vec::new(),
        picks_remaining: spec.choose,
    }
}

pub fn make_voucher_instance(
    spec: &VoucherSpec,
    discount_percent: i32,
    inflation: i32,
) -> VoucherInstance {
    let (buy_cost, _) = compute_card_costs(
        spec.cost,
        None,
        discount_percent,
        inflation,
        0,
        false,
        false,
        false,
        false,
    );
    let extra = spec
        .config
        .get("extra")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    VoucherInstance {
        voucher_id: spec.id.clone(),
        name: spec.name.clone(),
        cost: buy_cost,
        effect_key: spec.effect_key.clone(),
        description: spec.description.clone(),
        extra,
    }
}

pub fn make_consumable_instance(
    spec: &ConsumableSpec,
    sort_id: u32,
    discount_percent: i32,
    inflation: i32,
    has_astronomer: bool,
    edition: Option<String>,
) -> ConsumableInstance {
    let is_planet = spec.set == "Planet";
    let (buy_cost, sell_value) = compute_card_costs(
        spec.cost,
        edition.as_deref(),
        discount_percent,
        inflation,
        0,
        is_planet,
        has_astronomer,
        false,
        false,
    );
    ConsumableInstance {
        consumable_id: spec.id.clone(),
        name: spec.name.clone(),
        set: spec.set.clone(),
        cost: spec.cost,
        buy_cost,
        sell_value,
        extra_sell_value: 0,
        slot_index: 0,
        config: spec.config.clone(),
        edition,
        couponed: false,
        sort_id,
    }
}

pub fn make_joker_instance(
    spec: &JokerSpec,
    sort_id: u32,
    hands_played_total: i32,
    edition: Option<String>,
    discount_percent: i32,
    inflation: i32,
    eternal: bool,
    perishable: bool,
    rental: bool,
    couponed: bool,
) -> JokerInstance {
    let (buy_cost, sell_value) = compute_card_costs(
        spec.cost,
        edition.as_deref(),
        discount_percent,
        inflation,
        0,
        false,
        false,
        rental,
        couponed,
    );
    let mut rt = BTreeMap::new();
    // Initialize exact vanilla mutable ability fields on runtime_state
    match spec.id.as_str() {
        "j_ice_cream" => {
            rt.insert("chips".into(), 100.0);
        }
        "j_runner" | "j_square" | "j_wee" | "j_castle" => {
            rt.insert("chips".into(), 0.0);
        }
        "j_popcorn" => {
            rt.insert("mult".into(), 20.0);
        }
        "j_ceremonial" | "j_ride_the_bus" | "j_green_joker" | "j_red_card" | "j_flash"
        | "j_trousers" => {
            rt.insert("mult".into(), 0.0);
        }
        "j_ramen" => {
            rt.insert("x_mult".into(), 2.0);
        }
        "j_constellation" | "j_madness" | "j_vampire" | "j_hologram" | "j_obelisk"
        | "j_lucky_cat" | "j_campfire" | "j_hit_the_road" | "j_glass" | "j_caino"
        | "j_yorick" => {
            rt.insert("x_mult".into(), 1.0);
        }
        "j_rocket" => {
            rt.insert("dollars".into(), 1.0);
        }
        "j_turtle_bean" => {
            rt.insert("h_size".into(), 5.0);
        }
        "j_invisible" => {
            rt.insert("invis_rounds".into(), 0.0);
        }
        "j_selzer" => {
            rt.insert("uses".into(), 10.0);
        }
        _ => {}
    }
    if spec.id == "j_yorick" {
        rt.insert("yorick_discards".into(), 23.0);
    }
    let remaining_uses = if spec.id == "j_selzer" {
        Some(10)
    } else {
        None
    };
    JokerInstance {
        joker_id: spec.id.clone(),
        name: spec.name.clone(),
        base_cost: spec.cost,
        cost: spec.cost,
        buy_cost,
        sell_value,
        extra_sell_value: 0,
        rarity: spec.rarity,
        edition,
        slot_index: 0,
        activation_class: spec.activation_class.clone(),
        wiki_effect_text_en: spec.wiki_effect_text_en.clone(),
        remaining_uses,
        runtime_state: rt,
        sort_id,
        debuffed: false,
        face_down: false,
        eternal,
        perishable_tally: if perishable { Some(5) } else { None },
        rental,
        couponed,
        hands_played_at_create: hands_played_total,
    }
}

/// Build the initial master deck matching `Game:start_run` + `back.lua`, sorted
/// lexicographically by `suit_code .. rank_code` (`C2..CA..CJ..CK..CQ..CT..S2..ST`).
pub fn build_starting_deck(deck_key: &str, rng: &mut BalatroRng, next_card_id: &mut u32) -> Vec<CardInstance> {
    let mut protos: Vec<(Suit, Rank)> = Vec::with_capacity(52);
    let all = all_p_cards_sorted();
    match deck_key {
        "erratic" => {
            for _ in 0..52 {
                let idx = rng.pick_array_index(all.len(), "erratic");
                protos.push((all[idx].0, all[idx].1));
            }
        }
        "abandoned" => {
            for (s, r, _) in &all {
                if !r.is_face() {
                    protos.push((*s, *r));
                }
            }
        }
        "checkered" => {
            for (s, r, _) in &all {
                let mapped = match s {
                    Suit::Clubs => Suit::Spades,
                    Suit::Diamonds => Suit::Hearts,
                    other => *other,
                };
                protos.push((mapped, *r));
            }
        }
        _ => {
            for (s, r, _) in &all {
                protos.push((*s, *r));
            }
        }
    }
    protos.sort_by(|a, b| {
        (a.0.code(), a.1.code()).cmp(&(b.0.code(), b.1.code()))
    });
    protos
        .into_iter()
        .map(|(suit, rank)| {
            let id = *next_card_id;
            *next_card_id += 1;
            CardInstance::new(id, rank, suit)
        })
        .collect()
}

pub fn pick_orbital_hand(rng: &mut BalatroRng, visible_hands: &[&str]) -> String {
    let mut keys: Vec<&str> = if visible_hands.is_empty() {
        HAND_NAMES[..9].to_vec()
    } else {
        visible_hands.to_vec()
    };
    keys.sort_unstable();
    rng.pick_sorted_key(&keys, "orbital").to_string()
}

fn resample_pool<'a>(
    rng: &mut BalatroRng,
    pool: &[&'a str],
    pool_key: &str,
    trace: &mut TransitionTrace,
) -> &'a str {
    let mut chosen = pool[rng.pick_array_index(pool.len(), pool_key)];
    let mut it = 1_usize;
    while chosen == "UNAVAILABLE" && it < 200 {
        it += 1;
        let rk = format!("{pool_key}_resample{it}");
        chosen = pool[rng.pick_array_index(pool.len(), &rk)];
    }
    if chosen == "UNAVAILABLE" {
        chosen = pool
            .iter()
            .copied()
            .find(|&s| s != "UNAVAILABLE")
            .unwrap_or("j_joker");
    }
    trace.add_rng_call(pool_key, chosen, vec![]);
    chosen
}

fn fallback_vouchers() -> Vec<VoucherSpec> {
    let raw: &[(&str, &str, i32, &str, f64)] = &[
        ("v_overstock_norm", "Overstock", 1, "", 1.0),
        ("v_overstock_plus", "Overstock Plus", 2, "v_overstock_norm", 1.0),
        ("v_clearance_sale", "Clearance Sale", 3, "", 25.0),
        ("v_liquidation", "Liquidation", 4, "v_clearance_sale", 50.0),
        ("v_hone", "Hone", 5, "", 2.0),
        ("v_glow_up", "Glow Up", 6, "v_hone", 4.0),
        ("v_reroll_surplus", "Reroll Surplus", 7, "", 2.0),
        ("v_reroll_glut", "Reroll Glut", 8, "v_reroll_surplus", 2.0),
        ("v_crystal_ball", "Crystal Ball", 9, "", 1.0),
        ("v_omen_globe", "Omen Globe", 10, "v_crystal_ball", 1.0),
        ("v_telescope", "Telescope", 11, "", 1.0),
        ("v_observatory", "Observatory", 12, "v_telescope", 1.5),
        ("v_grabber", "Grabber", 13, "", 1.0),
        ("v_nacho_tong", "Nacho Tong", 14, "v_grabber", 1.0),
        ("v_wasteful", "Wasteful", 15, "", 1.0),
        ("v_recyclomancy", "Recyclomancy", 16, "v_wasteful", 1.0),
        ("v_tarot_merchant", "Tarot Merchant", 17, "", 2.4),
        ("v_tarot_tycoon", "Tarot Tycoon", 18, "v_tarot_merchant", 8.0),
        ("v_planet_merchant", "Planet Merchant", 19, "", 2.4),
        ("v_planet_tycoon", "Planet Tycoon", 20, "v_planet_merchant", 8.0),
        ("v_seed_money", "Seed Money", 21, "", 50.0),
        ("v_money_tree", "Money Tree", 22, "v_seed_money", 100.0),
        ("v_blank", "Blank", 23, "", 1.0),
        ("v_antimatter", "Antimatter", 24, "v_blank", 1.0),
        ("v_magic_trick", "Magic Trick", 25, "", 4.0),
        ("v_illusion", "Illusion", 26, "v_magic_trick", 4.0),
        ("v_hieroglyph", "Hieroglyph", 27, "", 1.0),
        ("v_petroglyph", "Petroglyph", 28, "v_hieroglyph", 1.0),
        ("v_directors_cut", "Director's Cut", 29, "", 10.0),
        ("v_retcon", "Retcon", 30, "v_directors_cut", 10.0),
        ("v_paint_brush", "Paint Brush", 31, "", 1.0),
        ("v_palette", "Palette", 32, "v_paint_brush", 1.0),
    ];
    raw.iter()
        .map(|&(id, name, order, req, extra)| {
            let mut config = BTreeMap::new();
            config.insert("extra".into(), serde_json::json!(extra));
            VoucherSpec {
                id: id.into(),
                name: name.into(),
                order,
                cost: 10,
                unlocked: req.is_empty(),
                requires: if req.is_empty() { vec![] } else { vec![req.into()] },
                effect_key: id[2..].into(),
                description: name.into(),
                config,
            }
        })
        .collect()
}

fn fallback_boosters() -> Vec<BoosterSpec> {
    let mut v = Vec::new();
    let mut order = 1;
    let mut push = |id: &str, name: &str, kind: &str, weight: f64, cost: i32, extra: usize, choose: u32| {
        v.push(BoosterSpec {
            id: id.into(),
            name: name.into(),
            order,
            kind: kind.into(),
            weight,
            cost,
            extra,
            choose,
        });
        order += 1;
    };
    for i in 1..=4 { push(&format!("p_arcana_normal_{i}"), "Arcana Pack", "Arcana", 1.0, 4, 3, 1); }
    for i in 1..=2 { push(&format!("p_arcana_jumbo_{i}"), "Jumbo Arcana Pack", "Arcana", 1.0, 6, 5, 1); }
    for i in 1..=2 { push(&format!("p_arcana_mega_{i}"), "Mega Arcana Pack", "Arcana", 0.25, 8, 5, 2); }
    for i in 1..=4 { push(&format!("p_celestial_normal_{i}"), "Celestial Pack", "Celestial", 1.0, 4, 3, 1); }
    for i in 1..=2 { push(&format!("p_celestial_jumbo_{i}"), "Jumbo Celestial Pack", "Celestial", 1.0, 6, 5, 1); }
    for i in 1..=2 { push(&format!("p_celestial_mega_{i}"), "Mega Celestial Pack", "Celestial", 0.25, 8, 5, 2); }
    for i in 1..=4 { push(&format!("p_standard_normal_{i}"), "Standard Pack", "Standard", 1.0, 4, 3, 1); }
    for i in 1..=2 { push(&format!("p_standard_jumbo_{i}"), "Jumbo Standard Pack", "Standard", 1.0, 6, 5, 1); }
    for i in 1..=2 { push(&format!("p_standard_mega_{i}"), "Mega Standard Pack", "Standard", 0.25, 8, 5, 2); }
    for i in 1..=4 { push(&format!("p_buffoon_normal_{i}"), "Buffoon Pack", "Buffoon", 0.6, 4, 2, 1); }
    for i in 1..=2 { push(&format!("p_buffoon_jumbo_{i}"), "Jumbo Buffoon Pack", "Buffoon", 0.6, 6, 4, 1); }
    for i in 1..=2 { push(&format!("p_buffoon_mega_{i}"), "Mega Buffoon Pack", "Buffoon", 0.15, 8, 4, 2); }
    for i in 1..=2 { push(&format!("p_spectral_normal_{i}"), "Spectral Pack", "Spectral", 0.3, 4, 2, 1); }
    push("p_spectral_jumbo_1", "Jumbo Spectral Pack", "Spectral", 0.3, 6, 4, 1);
    push("p_spectral_mega_1", "Mega Spectral Pack", "Spectral", 0.07, 8, 4, 2);
    v
}

pub fn fallback_tags() -> Vec<TagSpec> {
    let raw: &[(&str, &str, i32, Option<i32>, &str)] = &[
        ("tag_uncommon", "Uncommon Tag", 1, None, "store_free_uncommon_joker"),
        ("tag_rare", "Rare Tag", 2, None, "store_free_rare_joker"),
        ("tag_negative", "Negative Tag", 3, Some(2), "negative_next_joker"),
        ("tag_foil", "Foil Tag", 4, None, "foil_next_joker"),
        ("tag_holo", "Holographic Tag", 5, None, "holo_next_joker"),
        ("tag_polychrome", "Polychrome Tag", 6, None, "polychrome_next_joker"),
        ("tag_investment", "Investment Tag", 7, None, "investment_25_after_boss"),
        ("tag_voucher", "Voucher Tag", 8, None, "voucher_next_shop"),
        ("tag_boss", "Boss Tag", 9, None, "reroll_boss_blind"),
        ("tag_standard", "Standard Tag", 10, Some(2), "free_mega_standard_pack"),
        ("tag_charm", "Charm Tag", 11, None, "free_mega_arcana_pack"),
        ("tag_meteor", "Meteor Tag", 12, Some(2), "free_mega_celestial_pack"),
        ("tag_buffoon", "Buffoon Tag", 13, Some(2), "free_mega_buffoon_pack"),
        ("tag_handy", "Handy Tag", 14, Some(2), "dollars_per_hand_played"),
        ("tag_garbage", "Garbage Tag", 15, Some(2), "dollars_per_unused_discard"),
        ("tag_ethereal", "Ethereal Tag", 16, Some(2), "free_spectral_pack"),
        ("tag_coupon", "Coupon Tag", 17, None, "coupon_next_shop"),
        ("tag_double", "Double Tag", 18, None, "duplicate_next_tag"),
        ("tag_juggle", "Juggle Tag", 19, None, "juggle_hand_size_next_round"),
        ("tag_d_six", "D6 Tag", 20, None, "d6_reroll_start_zero"),
        ("tag_top_up", "Top-up Tag", 21, Some(2), "spawn_two_common_jokers"),
        ("tag_skip", "Speed Tag", 22, None, "dollars_per_skip"),
        ("tag_orbital", "Orbital Tag", 23, Some(2), "level_up_random_hand_3"),
        ("tag_economy", "Economy Tag", 24, None, "economy_double_money"),
    ];
    raw.iter()
        .map(|&(id, name, order, min_ante, ek)| TagSpec {
            id: id.into(),
            name: name.into(),
            order,
            min_ante,
            requires: None,
            effect_key: ek.into(),
            description: name.into(),
        })
        .collect()
}
