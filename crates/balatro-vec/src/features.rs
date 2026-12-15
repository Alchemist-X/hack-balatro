//! Dense float32 + integer-ID observation and candidate feature encoders.
//! Strictly visible-info only; zero heuristic score leakage into model inputs.

use crate::candidates::{Candidate, MacroAction, VocabMap, MAX_CANDS};
use balatro_engine::{BossEffect, Engine, Phase, ShopItemKind};

pub const STATE_DIM: usize = 276;
pub const STATE_IDS_DIM: usize = 12; // 8 joker vocab ids + boss_idx + cur_tag_vocab + cons0 + cons1
pub const CAND_DIM: usize = 92;
pub const MAX_HAND_TOKENS: usize = 12;
pub const HAND_FEAT_DIM: usize = 24;

/// Strictly visible-info Shop / Boss readiness & danger estimator (`v3.2`).
fn compute_boss_danger(eng: &Engine, base_ref: &[f64; 8]) -> [f32; 8] {
    let mp = eng.live_most_played_hand_idx().min(7);
    let max_ref = base_ref.iter().copied().fold(0.0_f64, f64::max);
    let est_hand = base_ref[mp].max(base_ref[1]).max(0.65 * max_ref);
    let disabled = eng.boss_blind_disabled();
    // v4.0 FIX: resolve announced current-Ante boss in PreBlind & Shop too (active_boss_effect was None outside Blind!).
    let boss_eff = if disabled { None } else { eng.upcoming_boss_effect_pub() };
    let bslot = eng.blind_slot_idx();
    let is_boss_next = if bslot >= 2 { 1.0_f32 } else { 0.0_f32 };
    let is_scary = if matches!(
        boss_eff,
        Some(
            BossEffect::VioletVessel
                | BossEffect::TheWall
                | BossEffect::TheNeedle
                | BossEffect::TheFlint
                | BossEffect::CrimsonHeart
                | BossEffect::ThePlant
                | BossEffect::TheMouth
                | BossEffect::TheEye
                | BossEffect::TheWater
                | BossEffect::TheArm
                | BossEffect::AmberAcorn
        )
    ) {
        1.0_f32
    } else {
        0.0_f32
    };
    let base_plays = eng.base_plays().max(1) as f64;
    let boss_plays = if boss_eff == Some(BossEffect::TheNeedle) { 1.0 } else { base_plays };
    let boss_mult_adj = match boss_eff {
        Some(BossEffect::TheFlint) => 0.25,
        Some(BossEffect::TheEye | BossEffect::TheMouth) => 0.70,
        Some(BossEffect::TheWater) => 0.75,
        _ => 1.0,
    };
    let next_plays = if bslot >= 2 { boss_plays } else { base_plays };
    let next_mult_adj = if bslot >= 2 { boss_mult_adj } else { 1.0 };
    let est_next = est_hand * next_plays * next_mult_adj;
    let est_boss = est_hand * boss_plays * boss_mult_adj;
    let next_req = eng.required_score_f64().max(1.0);
    let boss_req = eng.boss_blind_score_f64().max(1.0);
    let small_req = eng.small_blind_score_f64().max(1.0);
    let lr_next = (((est_next + 1.0).ln() - (next_req + 1.0).ln()).clamp(-4.0, 4.0) / 4.0) as f32;
    let lr_boss = (((est_boss + 1.0).ln() - (boss_req + 1.0).ln()).clamp(-4.0, 4.0) / 4.0) as f32;
    let d_next = if est_next < next_req * 1.15 { 1.0_f32 } else { 0.0_f32 };
    let d_boss = if est_boss < boss_req * 1.15 { 1.0_f32 } else { 0.0_f32 };
    let boss_ratio = (boss_req / (small_req * 6.0)).clamp(0.0, 1.5) as f32;
    let has_cash_scaler = if eng.has_active_joker_pub("j_bull") || eng.has_active_joker_pub("j_bootstraps") {
        1.0_f32
    } else {
        0.0_f32
    };
    [lr_next, lr_boss, d_next, d_boss, is_boss_next, is_scary, boss_ratio, has_cash_scaler]
}

/// Encode up to `MAX_HAND_TOKENS` currently dealt playing cards (`Blind` or dealt `Pack` hand).
/// Strict zero-leak contract: any `face_down` card has ALL rank/suit/enhancement/edition/seal
/// features strictly zeroed (only `is_face_down=1.0`, `debuffed`, `forced`, and slot position).
pub fn encode_hand_tokens(eng: &Engine, out_f: &mut [f32], out_mask: &mut [u8]) {
    out_f.fill(0.0);
    out_mask.fill(0);
    let in_hand = (*eng.phase() == Phase::Blind && eng.open_pack().is_none()) || eng.pack_dealt_hand();
    if !in_hand {
        return;
    }
    for (i, c) in eng.available().iter().enumerate().take(MAX_HAND_TOKENS) {
        out_mask[i] = 1;
        let f = &mut out_f[i * HAND_FEAT_DIM..(i + 1) * HAND_FEAT_DIM];
        f[1] = if c.debuffed { 1.0 } else { 0.0 };
        f[2] = if c.forced_selection { 1.0 } else { 0.0 };
        f[3] = i as f32 / (MAX_HAND_TOKENS - 1) as f32;
        if c.face_down {
            f[0] = 1.0;
            continue;
        }
        let is_stone = c.is_stone();
        f[23] = if is_stone { 1.0 } else { 0.0 };
        if !is_stone {
            f[4] = (c.rank.index() as f32 + 1.0) / 13.0;
            let vid = c.rank.vanilla_id();
            f[5] = if matches!(vid, 11 | 12 | 13) { 1.0 } else { 0.0 };
            f[6] = if vid == 13 { 1.0 } else { 0.0 }; // King (Baron / Triboulet)
            if c.enhancement.as_deref() == Some("m_wild") {
                f[7] = 1.0;
                f[8] = 1.0;
                f[9] = 1.0;
                f[10] = 1.0;
            } else {
                let si = c.suit.index().min(3);
                f[7 + si] = 1.0;
            }
        }
        if let Some(ref e) = c.enhancement {
            match e.as_str() {
                "m_steel" => f[11] = 1.0,
                "m_glass" => f[12] = 1.0,
                "m_gold" => f[13] = 1.0,
                "m_lucky" => f[14] = 1.0,
                _ => f[15] = 1.0, // bonus / mult / wild / stone
            }
        }
        if let Some(ref ed) = c.edition {
            f[16] = match ed.as_str() {
                "e_foil" => 0.33,
                "e_holo" => 0.66,
                "e_polychrome" => 1.0,
                _ => 0.0,
            };
        }
        if let Some(ref seal) = c.seal {
            match seal.as_str() {
                "Red" => f[17] = 1.0,
                "Blue" => f[18] = 1.0,
                "Purple" => f[19] = 1.0,
                "Gold" => f[20] = 1.0,
                _ => {}
            }
        }
        f[21] = (c.perma_bonus as f32 / 100.0).clamp(0.0, 3.0);
        f[22] = if c.played_this_ante { 1.0 } else { 0.0 };
    }
}

#[inline]
fn perishable_norm(tally: Option<i32>) -> f32 {
    match tally {
        None => 0.0,
        Some(t) => ((t.clamp(0, 5) + 1) as f32) / 6.0, // 1/6 = expired (0 left), 6/6 = fresh (5 left)
    }
}

#[inline]
fn fill_joker_stickers(j: &balatro_engine::JokerInstance, s: &mut [f32]) {
    s[0] = if j.eternal { 1.0 } else { 0.0 };
    s[1] = if j.perishable_tally.is_some() { 1.0 } else { 0.0 };
    s[2] = match j.perishable_tally {
        Some(t) => (t.clamp(0, 5) as f32) / 5.0,
        None => 0.0,
    };
    s[3] = if j.rental { 1.0 } else { 0.0 };
}

pub fn is_econ_joker(id: &str) -> bool {
    matches!(
        id,
        "j_golden"
            | "j_cloud_9"
            | "j_rocket"
            | "j_satellite"
            | "j_delayed_grat"
            | "j_to_the_moon"
            | "j_mail"
            | "j_todo_list"
            | "j_faceless"
            | "j_business"
            | "j_reserved_parking"
            | "j_rough_gem"
            | "j_ticket"
            | "j_trading"
            | "j_egg"
            | "j_gift"
            | "j_chaos"
            | "j_vagabond"
            | "j_hallucination"
            | "j_cartomancer"
            | "j_riff_raff"
            | "j_matador"
            | "j_midas_mask"
            | "j_astronomer"
            | "j_credit_card"
            | "j_perkeo"
            | "j_certificate"
    )
}

pub fn is_scaling_joker(id: &str) -> bool {
    matches!(
        id,
        "j_green_joker"
            | "j_ride_the_bus"
            | "j_supernova"
            | "j_trousers"
            | "j_red_card"
            | "j_flash"
            | "j_fortune_teller"
            | "j_ceremonial"
            | "j_runner"
            | "j_square"
            | "j_wee"
            | "j_castle"
            | "j_hiker"
            | "j_constellation"
            | "j_hologram"
            | "j_vampire"
            | "j_campfire"
            | "j_lucky_cat"
            | "j_glass"
            | "j_obelisk"
            | "j_madness"
            | "j_caino"
            | "j_yorick"
            | "j_rocket"
            | "j_egg"
            | "j_throwback"
            | "j_steel_joker"
            | "j_stone"
            | "j_bull"
            | "j_bootstraps"
            | "j_erosion"
            | "j_swashbuckler"
    )
}

pub fn is_xmult_joker(id: &str) -> bool {
    matches!(
        id,
        "j_cavendish"
            | "j_constellation"
            | "j_hologram"
            | "j_vampire"
            | "j_campfire"
            | "j_card_sharp"
            | "j_acrobat"
            | "j_blackboard"
            | "j_drivers_license"
            | "j_stencil"
            | "j_duo"
            | "j_trio"
            | "j_family"
            | "j_order"
            | "j_tribe"
            | "j_throwback"
            | "j_ramen"
            | "j_lucky_cat"
            | "j_glass"
            | "j_steel_joker"
            | "j_obelisk"
            | "j_madness"
            | "j_hit_the_road"
            | "j_baseball"
            | "j_photograph"
            | "j_baron"
            | "j_ancient"
            | "j_bloodstone"
            | "j_idol"
            | "j_triboulet"
            | "j_caino"
            | "j_yorick"
            | "j_flower_pot"
            | "j_seeing_double"
            | "j_loyalty_card"
            | "j_blueprint"
            | "j_brainstorm"
    )
}

pub fn is_retrigger_joker(id: &str) -> bool {
    matches!(
        id,
        "j_hanging_chad"
            | "j_sock_and_buskin"
            | "j_hack"
            | "j_dusk"
            | "j_selzer"
            | "j_mime"
            | "j_blueprint"
            | "j_brainstorm"
    )
}

pub fn is_chips_joker(id: &str) -> bool {
    matches!(
        id,
        "j_stuntman"
            | "j_bull"
            | "j_blue_joker"
            | "j_banner"
            | "j_runner"
            | "j_square"
            | "j_wee"
            | "j_castle"
            | "j_ice_cream"
            | "j_stone"
            | "j_odd_todd"
            | "j_scary_face"
            | "j_arrowhead"
            | "j_hiker"
            | "j_sly"
            | "j_wily"
            | "j_clever"
            | "j_devious"
            | "j_crafty"
            | "j_scholar"
            | "j_walkie_talkie"
    )
}

#[inline]
fn log_norm(x: f64) -> f32 {
    (x.max(0.0) + 1.0).ln() as f32 / 14.0
}

#[inline]
fn is_final_ante8_boss_prep(eng: &Engine) -> bool {
    eng.ante() >= 8 && eng.blind_slot_idx() >= 2
}

#[inline]
fn interest_for_money(money: i32, cap: i32, no_interest: bool, to_the_moon_cnt: i32) -> i32 {
    if no_interest || money < 5 {
        return 0;
    }
    (money.min(cap) / 5) * (1 + to_the_moon_cnt)
}

pub fn encode_state(
    eng: &Engine,
    vocab: &VocabMap<'_>,
    base_ref: &[f64; 8],
    best_play_det: f64,
    out_f: &mut [f32],
    out_ids: &mut [i32],
) {
    debug_assert_eq!(out_f.len(), STATE_DIM);
    debug_assert_eq!(out_ids.len(), STATE_IDS_DIM);
    out_f.fill(0.0);
    out_ids.fill(0);

    // --- Integer IDs (`STATE_IDS_DIM = 12`) ---
    let jokers = eng.jokers();
    for (i, j) in jokers.iter().enumerate().take(8) {
        if !j.face_down {
            out_ids[i] = vocab.joker(&j.joker_id);
        }
    }
    out_ids[8] = (eng.boss_effect_idx() as i32).clamp(0, 28);
    out_ids[9] = eng.current_tag_id().map(|t| vocab.tag(t)).unwrap_or(0);
    for (i, c) in eng.consumables().iter().enumerate().take(2) {
        out_ids[10 + i] = vocab.cons(&c.consumable_id);
    }

    let mut k = 0_usize;
    // Phase one-hot (4)
    if eng.open_pack().is_some() {
        out_f[k + 3] = 1.0;
    } else {
        match eng.phase() {
            Phase::PreBlind => out_f[k] = 1.0,
            Phase::Blind => out_f[k + 1] = 1.0,
            Phase::Shop => out_f[k + 2] = 1.0,
            _ => {}
        }
    }
    k += 4;

    // Blind slot one-hot (3)
    let bslot = (eng.blind_slot_idx() as usize).min(2);
    out_f[k + bslot] = 1.0;
    k += 3;

    // Core scalars (37 dims -> offset 44)
    let score = eng.score_f64();
    let req = eng.required_score_f64().max(1.0);
    let rem = (req - score).max(0.0);
    let money = eng.money();
    let cap = eng.interest_cap();
    let is_final_a8 = is_final_ante8_boss_prep(eng);
    let no_int = eng.no_interest() || is_final_a8;
    let ttm = jokers.iter().filter(|j| !j.debuffed && j.joker_id == "j_to_the_moon").count() as i32;
    let cur_int = interest_for_money(money, cap, no_int, ttm);
    let j_lim = eng.joker_slot_limit_eff();
    let c_lim = eng.consumable_slot_limit_eff();
    let mlen = eng.master_deck_len().max(1) as f32;

    out_f[k] = eng.ante() as f32 / 8.0;
    out_f[k + 1] = eng.round() as f32 / 24.0;
    out_f[k + 2] = log_norm(score);
    out_f[k + 3] = log_norm(req);
    out_f[k + 4] = (score / req).clamp(0.0, 2.0) as f32;
    out_f[k + 5] = log_norm(rem);
    out_f[k + 6] = log_norm(eng.small_blind_score_f64());
    out_f[k + 7] = log_norm(eng.big_blind_score_f64());
    out_f[k + 8] = log_norm(eng.boss_blind_score_f64());
    out_f[k + 9] = eng.plays() as f32 / 6.0;
    out_f[k + 10] = eng.discards() as f32 / 6.0;
    out_f[k + 11] = eng.base_plays() as f32 / 6.0;
    out_f[k + 12] = eng.base_discards() as f32 / 6.0;
    out_f[k + 13] = eng.hand_size() as f32 / 12.0;
    out_f[k + 14] = (money as f32 / 50.0).clamp(-0.5, 4.0);
    out_f[k + 15] = ((money.max(0) as f32) + 1.0).ln() / 6.0;
    out_f[k + 16] = cur_int as f32 / 10.0;
    out_f[k + 17] = cap as f32 / 50.0;
    out_f[k + 18] = if money >= 0 { (money % 5) as f32 / 5.0 } else { 0.0 };
    out_f[k + 19] = jokers.len() as f32 / 8.0;
    out_f[k + 20] = j_lim as f32 / 8.0;
    out_f[k + 21] = j_lim.saturating_sub(jokers.len()) as f32 / 8.0;
    out_f[k + 22] = eng.consumables().len() as f32 / 4.0;
    out_f[k + 23] = c_lim as f32 / 4.0;
    out_f[k + 24] = eng.deck_len() as f32 / 52.0;
    out_f[k + 25] = mlen / 60.0;
    out_f[k + 26] = eng.skipped_blind_count() as f32 / 10.0;
    out_f[k + 27] = eng.total_hands_played() as f32 / 60.0;
    out_f[k + 28] = eng.unused_discards() as f32 / 40.0;
    out_f[k + 29] = eng.tarot_used_total() as f32 / 25.0;
    out_f[k + 30] = eng.shop_current_reroll_cost() as f32 / 15.0;
    out_f[k + 31] = eng.free_rerolls() as f32 / 4.0;
    out_f[k + 32] = eng.shop_reroll_count() as f32 / 10.0;
    out_f[k + 33] = eng.owned_voucher_count() as f32 / 16.0;
    out_f[k + 34] = if eng.boss_blind_disabled() { 1.0 } else { 0.0 };
    out_f[k + 35] = if eng.can_reroll_boss() { 1.0 } else { 0.0 };
    out_f[k + 36] = eng.active_tags().len().min(6) as f32 / 6.0;
    k += 37; // 44

    // Static ref lineup scores (8) + best play metrics (4) -> 56
    for i in 0..8 {
        out_f[k + i] = log_norm(base_ref[i]);
    }
    k += 8;
    out_f[k] = log_norm(best_play_det);
    out_f[k + 1] = if rem > 0.0 {
        (best_play_det / rem).clamp(0.0, 2.0) as f32
    } else {
        1.0
    };
    out_f[k + 2] = if best_play_det >= rem && rem > 0.0 { 1.0 } else { 0.0 };
    out_f[k + 3] = if best_play_det * (eng.plays().max(1) as f64) >= rem && rem > 0.0 {
        1.0
    } else {
        0.0
    };
    k += 4; // 56

    // Owned Joker runtime numeric features (8 slots * 6 = 48 dims -> 104)
    for (slot, j) in jokers.iter().enumerate().take(8) {
        let base = k + slot * 6;
        if j.face_down {
            out_f[base + 5] = -1.0;
            continue;
        }
        out_f[base] = j.rarity as f32 / 4.0;
        let chips_rt = j.runtime_state.get("chips").copied().unwrap_or(0.0);
        let mult_rt = j.runtime_state.get("mult").copied().unwrap_or(0.0);
        let xm_rt = j.runtime_state.get("x_mult").copied().unwrap_or(1.0);
        out_f[base + 1] = ((chips_rt.max(0.0) + 1.0).ln() / 6.0) as f32;
        out_f[base + 2] = ((mult_rt.max(0.0) + 1.0).ln() / 5.0) as f32;
        out_f[base + 3] = ((xm_rt.max(1.0) - 1.0) as f32 / 5.0).clamp(0.0, 4.0);
        out_f[base + 4] = j.sell_value as f32 / 10.0;
        let ed_code = match j.edition.as_deref() {
            Some("e_foil") => 0.25,
            Some("e_holo") => 0.5,
            Some("e_polychrome") => 0.75,
            Some("e_negative") => 1.0,
            _ => 0.0,
        };
        out_f[base + 5] = if j.debuffed { -0.5 } else { ed_code };
    }
    k += 48; // 104

    // Hand levels (12) + hand played counts (12) + boss-played mask (12) = 36 dims -> 140
    let boss_mask = eng.boss_hand_types_played_mask();
    for i in 0..12 {
        out_f[k + i] = ((eng.hand_level_by_idx(i) - 1).max(0) as f32 / 10.0).clamp(0.0, 3.0);
        out_f[k + 12 + i] = ((eng.hand_played_by_idx(i).max(0) as f32) + 1.0).ln() / 4.0;
        out_f[k + 24 + i] = if (boss_mask & (1_u16 << i)) != 0 {
            1.0
        } else if eng.hand_played_this_round_by_idx(i) > 0 {
            0.5
        } else {
            0.0
        };
    }
    k += 36; // 140

    // Visible current hand summary (24 dims -> 164): 4 suits, 13 ranks, face_down, debuffed, enh, glass, steel, gold, seals
    let hand = eng.available();
    for c in hand {
        if c.face_down {
            out_f[k + 17] += 1.0 / 8.0;
            continue;
        }
        if c.debuffed {
            out_f[k + 18] += 1.0 / 8.0;
        }
        if let Some(ref e) = c.enhancement {
            out_f[k + 19] += 1.0 / 8.0;
            match e.as_str() {
                "m_glass" => out_f[k + 20] += 1.0 / 8.0,
                "m_steel" => out_f[k + 21] += 1.0 / 8.0,
                "m_gold" => out_f[k + 22] += 1.0 / 8.0,
                _ => {}
            }
        }
        if c.seal.is_some() {
            out_f[k + 23] += 1.0 / 8.0;
        }
        if !c.is_stone() {
            out_f[k + c.suit.index()] += 1.0 / 8.0;
            out_f[k + 4 + c.rank.index()] += 1.0 / 4.0;
        }
    }
    k += 24; // 164

    // Visible unordered remaining-deck histogram (18 dims -> 182)
    let (rem_s, rem_r, rem_tot) = eng.remaining_deck_histogram();
    let rt = (rem_tot.max(1)) as f32;
    for si in 0..4 {
        out_f[k + si] = rem_s[si] as f32 / rt;
    }
    for ri in 0..13 {
        out_f[k + 4 + ri] = rem_r[ri] as f32 / rt;
    }
    out_f[k + 17] = rem_tot as f32 / 52.0;
    k += 18; // 182

    // Unordered master-deck composition (14 dims -> 196)
    let (m_s, m_r, m_ex) = eng.master_deck_summary();
    for si in 0..4 {
        out_f[k + si] = m_s[si] as f32 / mlen;
    }
    let max_sr = m_s.iter().copied().max().unwrap_or(0) as f32 / mlen;
    let max_rr = m_r.iter().copied().max().unwrap_or(0) as f32 / mlen;
    out_f[k + 4] = max_sr;
    out_f[k + 5] = max_rr;
    for i in 0..8 {
        out_f[k + 6 + i] = m_ex[i] as f32 / mlen;
    }
    k += 14; // 196

    // Joker archetype counts & synergy hints (12 dims -> 208)
    let (mut n_econ, mut n_scale, mut n_xm, mut n_chip, mut n_retr) = (0.0_f32, 0.0, 0.0, 0.0, 0.0);
    for j in jokers {
        if j.face_down || j.debuffed {
            continue;
        }
        let id = j.joker_id.as_str();
        if is_econ_joker(id) {
            n_econ += 0.25;
        }
        if is_scaling_joker(id) {
            n_scale += 0.25;
        }
        if is_xmult_joker(id) {
            n_xm += 0.25;
        }
        if is_chips_joker(id) {
            n_chip += 0.25;
        }
        if is_retrigger_joker(id) {
            n_retr += 0.25;
        }
    }
    out_f[k] = n_econ;
    out_f[k + 1] = n_scale;
    out_f[k + 2] = n_xm;
    out_f[k + 3] = n_chip;
    out_f[k + 4] = n_retr;
    out_f[k + 5] = eng.most_played_hand_idx() as f32 / 11.0;
    out_f[k + 6] = eng.todo_list_target_idx().map(|x| (x as f32 + 1.0) / 12.0).unwrap_or(0.0);
    out_f[k + 7] = eng.ancient_suit_idx() as f32 / 3.0;
    out_f[k + 8] = eng.castle_suit_idx() as f32 / 3.0;
    out_f[k + 9] = eng.mail_rank_idx() as f32 / 12.0;
    out_f[k + 10] = eng.boss_forced_hand_idx().map(|x| (x as f32 + 1.0) / 12.0).unwrap_or(0.0);
    out_f[k + 11] = if eng.last_tarot_planet_id().is_some() { 1.0 } else { 0.0 };
    k += 12; // 208

    // Key owned vouchers (16 dims -> 224)
    const KEY_VOUCHERS: [&str; 16] = [
        "v_overstock_norm",
        "v_overstock_plus",
        "v_clearance_sale",
        "v_liquidation",
        "v_reroll_surplus",
        "v_reroll_glut",
        "v_crystal_ball",
        "v_telescope",
        "v_observatory",
        "v_grabber",
        "v_nacho_tong",
        "v_wasteful",
        "v_recyclomancy",
        "v_seed_money",
        "v_money_tree",
        "v_paint_brush",
    ];
    for (i, vid) in KEY_VOUCHERS.iter().enumerate() {
        if eng.has_voucher(vid) {
            out_f[k + i] = 1.0;
        }
    }
    k += 16; // == 224

    // Stake & Joker sticker features (28 dims -> 252; ALL 0.0 on White Stake 1 for exact backward parity!)
    // Masks flipped Jokers (Amber Acorn) to maintain strict zero-leak information parity.
    let stake = eng.stake();
    out_f[k] = (stake - 1).max(0) as f32 / 7.0;
    out_f[k + 1] = if stake >= 2 { 1.0 } else { 0.0 };
    let (mut n_et, mut n_rent) = (0.0_f32, 0.0_f32);
    for (slot, j) in jokers.iter().enumerate().take(8) {
        if j.face_down {
            continue;
        }
        if j.eternal {
            n_et += 1.0;
        }
        if j.rental {
            n_rent += 1.0;
        }
        let sb = k + 4 + slot * 3;
        out_f[sb] = if j.eternal { 1.0 } else { 0.0 };
        out_f[sb + 1] = perishable_norm(j.perishable_tally);
        out_f[sb + 2] = if j.rental { 1.0 } else { 0.0 };
    }
    out_f[k + 2] = n_et / 8.0;
    out_f[k + 3] = n_rent / 8.0;

    // v3.2 zero-diff columns [252..268]: Shop/Boss danger alarms, Boss Reroll voucher bits, per-color Seals!
    let k32 = k + 28; // == 252
    let dm = compute_boss_danger(eng, base_ref);
    let has_dc = if eng.has_voucher("v_directors_cut") { 1.0_f32 } else { 0.0 };
    let has_ret = if eng.has_voucher("v_retcon") { 1.0_f32 } else { 0.0 };
    let cash_scale = if dm[7] > 0.5 { 0.25_f32 } else { 1.0_f32 };
    let eff_danger = if is_final_a8 { dm[2].max(dm[3]).max(0.85) } else { dm[2].max(dm[3]) };
    let unspent_danger = eff_danger * (money.clamp(0, 80) as f32 / 40.0) * cash_scale;
    let empty_afford = if jokers.len() < j_lim && money >= 6 { 1.0_f32 } else { 0.0 };
    let can_aff_br = if (has_dc > 0.5 || has_ret > 0.5) && eng.can_reroll_boss() && money >= 10 {
        1.0_f32
    } else {
        0.0
    };
    let seals = eng.master_deck_seal_counts();
    out_f[k32] = dm[0]; // log_ratio_next_blind
    out_f[k32 + 1] = dm[1]; // log_ratio_ante_boss
    out_f[k32 + 2] = dm[2]; // danger_next_flag
    out_f[k32 + 3] = dm[3]; // danger_boss_flag
    out_f[k32 + 4] = dm[4]; // is_boss_next
    out_f[k32 + 5] = unspent_danger;
    out_f[k32 + 6] = empty_afford;
    out_f[k32 + 7] = has_dc;
    out_f[k32 + 8] = has_ret;
    out_f[k32 + 9] = can_aff_br;
    out_f[k32 + 10] = dm[5]; // is_scary_boss
    out_f[k32 + 11] = (seals[0] as f32 / 6.0).clamp(0.0, 2.0); // Blue seals
    out_f[k32 + 12] = (seals[1] as f32 / 6.0).clamp(0.0, 2.0); // Red seals
    out_f[k32 + 13] = (seals[2] as f32 / 6.0).clamp(0.0, 2.0); // Purple seals
    out_f[k32 + 14] = (seals[3] as f32 / 6.0).clamp(0.0, 2.0); // Gold seals
    out_f[k32 + 15] = dm[7]; // has_bull_or_bootstraps

    // v4.0 zero-diff columns [268..276]: Twos, Faces, free consumable slot, The Fool value/type, total Joker sell value.
    let k40 = k32 + 16; // == 268
    let last_tp = eng.last_tarot_planet_id();
    let fool_econ = matches!(last_tp, Some("c_hermit" | "c_temperance" | "c_devil"));
    let fool_fix = matches!(last_tp, Some("c_death" | "c_chariot" | "c_justice" | "c_hanged_man" | "c_strength"));
    let fool_planet = last_tp.and_then(|cid| eng.planet_target_hand_idx(cid)).is_some();
    let fool_main_p = last_tp
        .and_then(|cid| eng.planet_target_hand_idx(cid))
        .map(|hi| hi == eng.live_most_played_hand_idx())
        .unwrap_or(false);
    let total_jsell: i32 = jokers.iter().map(|j| j.sell_value).sum();
    out_f[k40] = m_ex[8] as f32 / mlen; // Twos ratio (Wee / Hack)
    out_f[k40 + 1] = m_ex[9] as f32 / mlen; // Face cards ratio (Photograph / Triboulet / Baron / The Plant)
    out_f[k40 + 2] = if eng.consumables().len() < c_lim { 1.0 } else { 0.0 }; // free slot for Blue/Purple Seal
    out_f[k40 + 3] = if fool_econ || fool_fix || fool_main_p {
        1.0
    } else if fool_planet || matches!(last_tp, Some("c_empress" | "c_magician" | "c_high_priestess" | "c_emperor")) {
        0.5
    } else {
        0.0
    };
    out_f[k40 + 4] = if fool_econ { 1.0 } else { 0.0 };
    out_f[k40 + 5] = if fool_fix { 1.0 } else { 0.0 };
    out_f[k40 + 6] = if fool_planet { 1.0 } else { 0.0 };
    out_f[k40 + 7] = (total_jsell as f32 / 50.0).clamp(0.0, 2.0);
}

pub fn encode_candidates(
    eng: &Engine,
    cands: &[Candidate],
    base_ref: &[f64; 8],
    best_play_det: f64,
    out_f: &mut [f32],
    out_ids: &mut [i32],
    out_mask: &mut [u8],
) {
    debug_assert_eq!(out_f.len(), MAX_CANDS * CAND_DIM);
    debug_assert_eq!(out_ids.len(), MAX_CANDS);
    debug_assert_eq!(out_mask.len(), MAX_CANDS);
    out_f.fill(0.0);
    out_ids.fill(0);
    out_mask.fill(0);

    let dm = compute_boss_danger(eng, base_ref);
    let owned_xm_cnt = eng
        .jokers()
        .iter()
        .filter(|j| !j.face_down && !j.debuffed && is_xmult_joker(&j.joker_id))
        .count();
    let j_lim_cur = eng.joker_slot_limit_eff();
    let empty_afford = if eng.jokers().len() < j_lim_cur && eng.money() >= 6 { 1.0_f32 } else { 0.0 };
    let is_final_a8 = is_final_ante8_boss_prep(eng);
    let cash_scale = if dm[7] > 0.5 { 0.25_f32 } else { 1.0_f32 };
    let eff_danger = if is_final_a8 { dm[2].max(dm[3]).max(0.85) } else { dm[2].max(dm[3]) };
    let unspent_danger = eff_danger * (eng.money().clamp(0, 80) as f32 / 40.0) * cash_scale;
    let ante_cur = eng.ante();

    let rem_score = (eng.required_score_f64() - eng.score_f64()).max(1.0);
    let money = eng.money();
    let cap = eng.interest_cap();
    let no_int = eng.no_interest() || is_final_a8;
    let ttm = eng
        .jokers()
        .iter()
        .filter(|j| !j.debuffed && j.joker_id == "j_to_the_moon")
        .count() as i32;
    let cur_int = interest_for_money(money, cap, no_int, ttm);
    let most_played = eng.live_most_played_hand_idx();
    let log_best = (best_play_det.max(0.0) + 1.0).ln();
    let active_boss = eng.active_boss_effect_pub();
    let upcoming_boss = eng.upcoming_boss_effect_pub();
    let mouth_unlocked = active_boss == Some(BossEffect::TheMouth) && eng.boss_forced_hand_idx().is_none();
    let has_trousers = eng.has_active_joker_pub("j_trousers");
    let has_mr_bones = eng.has_active_joker_pub("j_mr_bones");
    let hand_slice = eng.available();
    let nh_tot = hand_slice.len().min(MAX_HAND_TOKENS);
    let any_no_bs_play = cands.iter().take(MAX_CANDS).any(|cc| {
        if let MacroAction::Play { mask, .. } = cc.action {
            !(0..nh_tot).any(|i| {
                (mask & (1_u16 << i)) != 0
                    && !hand_slice[i].face_down
                    && !hand_slice[i].debuffed
                    && hand_slice[i].seal.as_deref() == Some("Blue")
            })
        } else {
            false
        }
    });

    for (ci, cand) in cands.iter().enumerate().take(MAX_CANDS) {
        out_mask[ci] = 1;
        out_ids[ci] = cand.item_vocab_id;
        let f = &mut out_f[ci * CAND_DIM..(ci + 1) * CAND_DIM];
        let kind = cand.action.kind_idx();
        if kind < 17 {
            f[kind] = 1.0;
        }
        // Offset 17..42 (25 legacy payload floats), 42..48 (6 Stake 4-8 sticker floats; 0.0 on Stake 1)
        let (p_head, stk) = f[17..48].split_at_mut(25);
        let p = p_head;

        match &cand.action {
            MacroAction::Play { .. } => {
                if let Some(pv) = cand.preview {
                    p[0] = log_norm(pv.det_score);
                    p[1] = log_norm(pv.expected_score);
                    p[2] = (pv.det_score / rem_score).clamp(0.0, 2.5) as f32;
                    p[3] = (pv.expected_score / rem_score).clamp(0.0, 2.5) as f32;
                    p[4] = if pv.det_score >= rem_score { 1.0 } else { 0.0 };
                    p[5] = pv.hand_idx as f32 / 11.0;
                    p[6] = pv.num_cards as f32 / 5.0;
                    p[7] = pv.scoring_count as f32 / 5.0;
                    p[8] = if pv.hand_debuffed { 1.0 } else { 0.0 };
                    p[9] = pv.debuffed_played as f32 / 5.0;
                    p[10] = pv.glass_count as f32 / 5.0;
                    p[11] = pv.lucky_count as f32 / 5.0;
                    p[12] = pv.gold_held as f32 / 8.0;
                    p[13] = pv.steel_held as f32 / 8.0;
                    p[14] = pv.face_played as f32 / 5.0;
                    p[15] = pv.face_down_played as f32 / 5.0;
                    p[16] = pv.retrigger_total as f32 / 10.0;
                    p[17] = if pv.matches_todo { 1.0 } else { 0.0 };
                    p[18] = (pv.expected_money as f32 / 10.0).clamp(0.0, 3.0);
                    p[19] = (((pv.det_score.max(0.0) + 1.0).ln() - log_best) as f32 / 5.0)
                        .clamp(-2.0, 1.0);
                    p[20] = if pv.det_score >= rem_score {
                        ((pv.det_score / rem_score).ln() as f32 / 4.0).clamp(0.0, 2.0)
                    } else {
                        0.0
                    };
                    p[21] = (eng.hand_level_by_idx(pv.hand_idx as usize) - 1).max(0) as f32 / 10.0;
                    p[22] = if pv.hand_idx as usize == most_played { 1.0 } else { 0.0 };
                    p[23] = if pv.expected_score >= rem_score { 1.0 } else { 0.0 };
                }
            }
            MacroAction::Discard { .. } => {
                if let Some(d) = cand.discard_info {
                    p[0] = d.num_cards as f32 / 5.0;
                    p[1] = d.kept_max_suit as f32 / 5.0;
                    p[2] = d.kept_max_rank as f32 / 4.0;
                    p[3] = d.kept_straight_span;
                    p[4] = d.kept_hold_value as f32 / 8.0;
                    p[5] = d.disc_debuffed as f32 / 5.0;
                    p[6] = d.disc_face_down as f32 / 5.0;
                    p[7] = d.disc_purple_seal as f32 / 5.0;
                    p[8] = d.p_hit_flush;
                    p[9] = d.p_hit_pair_up;
                    p[10] = d.mail_matches as f32 / 5.0;
                    p[11] = d.castle_matches as f32 / 5.0;
                    p[12] = if d.hits_faceless { 1.0 } else { 0.0 };
                    p[13] = if d.hits_trading { 1.0 } else { 0.0 };
                    p[14] = d.jacks_disc as f32 / 4.0;
                    p[15] = d.avg_disc_rank;
                    p[16] = d.min_kept_rank;
                    p[17] = if eng.has_active_joker_pub("j_green_joker")
                        || eng.has_active_joker_pub("j_ramen")
                        || eng.has_active_joker_pub("j_delayed_grat")
                    {
                        1.0
                    } else {
                        0.0
                    };
                    p[18] = if eng.has_active_joker_pub("j_yorick") { 1.0 } else { 0.0 };
                    p[19] = if eng.has_active_joker_pub("j_burnt")
                        && eng.discards_used_this_round() == 0
                    {
                        1.0
                    } else {
                        0.0
                    };
                }
            }
            MacroAction::BuyShopCard { slot } | MacroAction::BuyAndUseShopCard { slot } => {
                let after_m = money - cand.cost;
                let after_int = interest_for_money(after_m, cap, no_int, ttm);
                p[0] = cand.cost as f32 / 20.0;
                p[1] = if money > 0 { (cand.cost as f32 / money as f32).clamp(0.0, 2.0) } else { 1.0 };
                p[2] = (cur_int - after_int).max(0) as f32 / 5.0;
                p[3] = after_int as f32 / 10.0;
                p[4] = if cand.cost == 0 { 1.0 } else { 0.0 };
                if let Some(sc) = eng.shop_cards().iter().find(|s| s.slot == *slot) {
                    match &sc.item {
                        ShopItemKind::Joker(j) => {
                            p[5] = 1.0; // is_joker
                            p[6] = j.rarity as f32 / 4.0;
                            p[7] = if j.edition.as_deref() == Some("e_foil") { 1.0 } else { 0.0 };
                            p[8] = if j.edition.as_deref() == Some("e_holo") { 1.0 } else { 0.0 };
                            p[9] = if j.edition.as_deref() == Some("e_polychrome") { 1.0 } else { 0.0 };
                            p[10] = if j.edition.as_deref() == Some("e_negative") { 1.0 } else { 0.0 };
                            for i in 0..8 {
                                p[11 + i] = (cand.joker_delta[i] / 5.0).clamp(-2.0, 2.0);
                            }
                            p[19] = (cand.weighted_delta / 5.0).clamp(-2.0, 2.0);
                            p[20] = if is_econ_joker(&j.joker_id) { 1.0 } else { 0.0 };
                            p[21] = if is_scaling_joker(&j.joker_id) { 1.0 } else { 0.0 };
                            p[22] = if is_xmult_joker(&j.joker_id) { 1.0 } else { 0.0 };
                            p[23] = if is_retrigger_joker(&j.joker_id) || is_chips_joker(&j.joker_id) {
                                1.0
                            } else {
                                0.0
                            };
                            fill_joker_stickers(j, stk);
                        }
                        ShopItemKind::Consumable(c) => {
                            p[5] = 0.5;
                            fill_cons_payload(eng, &c.consumable_id, &c.set, most_played, 0, &mut p[6..24]);
                        }
                        ShopItemKind::PlayingCard { card, .. } => {
                            p[5] = 0.25;
                            p[6] = card.rank.index() as f32 / 12.0;
                            p[7] = if card.enhancement.is_some() { 1.0 } else { 0.0 };
                            p[8] = if card.edition.is_some() { 1.0 } else { 0.0 };
                            p[9] = if card.seal.is_some() { 1.0 } else { 0.0 };
                            p[10] = if eng.has_active_joker_pub("j_hologram") { 1.0 } else { 0.0 };
                        }
                    }
                }
            }
            MacroAction::SellJoker { slot, .. } => {
                if let Some(j) = eng.jokers().get(*slot) {
                    p[0] = j.sell_value as f32 / 20.0;
                    if !j.face_down {
                        p[6] = j.rarity as f32 / 4.0;
                        for i in 0..8 {
                            p[11 + i] = (cand.joker_delta[i] / 5.0).clamp(-2.0, 2.0);
                        }
                        p[19] = (cand.weighted_delta / 5.0).clamp(-2.0, 2.0);
                        p[20] = if is_econ_joker(&j.joker_id) { 1.0 } else { 0.0 };
                        p[21] = if is_scaling_joker(&j.joker_id) { 1.0 } else { 0.0 };
                        p[22] = if is_xmult_joker(&j.joker_id) { 1.0 } else { 0.0 };
                        p[23] = if j.joker_id == "j_luchador"
                            || j.joker_id == "j_diet_cola"
                            || (j.joker_id == "j_invisible"
                                && j.runtime_state.get("invis_rounds").copied().unwrap_or(0.0) >= 2.0)
                        {
                            1.0
                        } else {
                            0.0
                        };
                        fill_joker_stickers(j, stk);
                    }
                }
            }
            MacroAction::UseConsumable {
                slot, target_mask, ..
            } => {
                if let Some(c) = eng.consumables().get(*slot) {
                    fill_cons_payload(
                        eng,
                        &c.consumable_id,
                        &c.set,
                        most_played,
                        target_mask.count_ones() as usize,
                        &mut p[6..24],
                    );
                }
            }
            MacroAction::SellConsumable { slot } => {
                if let Some(c) = eng.consumables().get(*slot) {
                    p[0] = c.sell_value as f32 / 10.0;
                }
            }
            MacroAction::BuyVoucher { idx } => {
                let after_m = money - cand.cost;
                let after_int = interest_for_money(after_m, cap, no_int, ttm);
                p[0] = cand.cost as f32 / 20.0;
                p[1] = if money > 0 { (cand.cost as f32 / money as f32).clamp(0.0, 2.0) } else { 1.0 };
                p[2] = (cur_int - after_int).max(0) as f32 / 5.0;
                p[3] = after_int as f32 / 10.0;
                if let Some(v) = eng.shop_vouchers().get(*idx) {
                    p[5] = match v.voucher_id.as_str() {
                        "v_seed_money" | "v_money_tree" | "v_grabber" | "v_nacho_tong"
                        | "v_clearance_sale" | "v_liquidation" | "v_overstock_norm"
                        | "v_overstock_plus" | "v_antimatter" | "v_paint_brush" | "v_palette"
                        | "v_wasteful" | "v_recyclomancy" | "v_telescope" | "v_observatory"
                        | "v_directors_cut" | "v_retcon" | "v_reroll_surplus" | "v_reroll_glut" => 1.0,
                        _ => 0.3,
                    };
                }
            }
            MacroAction::BuyPack { idx } => {
                let after_m = money - cand.cost;
                let after_int = interest_for_money(after_m, cap, no_int, ttm);
                p[0] = cand.cost as f32 / 20.0;
                p[1] = if money > 0 { (cand.cost as f32 / money as f32).clamp(0.0, 2.0) } else { 1.0 };
                p[2] = (cur_int - after_int).max(0) as f32 / 5.0;
                p[3] = after_int as f32 / 10.0;
                p[4] = if cand.cost == 0 { 1.0 } else { 0.0 };
                if let Some(pk) = eng.shop_packs().get(*idx) {
                    match pk.kind.as_str() {
                        "Buffoon" => p[5] = 1.0,
                        "Celestial" => p[6] = 1.0,
                        "Arcana" => p[7] = 1.0,
                        "Spectral" => p[8] = 1.0,
                        "Standard" => p[9] = 1.0,
                        _ => {}
                    }
                    p[10] = pk.extra as f32 / 5.0;
                    p[11] = pk.picks_remaining as f32 / 2.0;
                    p[12] = eng.joker_slot_limit_eff().saturating_sub(eng.jokers().len()) as f32 / 5.0;
                }
            }
            MacroAction::PickPack {
                choice_idx,
                target_mask,
                ..
            } => {
                if let Some(pk) = eng.open_pack() {
                    if let Some(ch) = pk.choices.get(*choice_idx) {
                        if let Some(ref j) = ch.joker {
                            p[5] = 1.0;
                            p[6] = j.rarity as f32 / 4.0;
                            p[7] = if j.edition.as_deref() == Some("e_foil") { 1.0 } else { 0.0 };
                            p[8] = if j.edition.as_deref() == Some("e_holo") { 1.0 } else { 0.0 };
                            p[9] = if j.edition.as_deref() == Some("e_polychrome") { 1.0 } else { 0.0 };
                            p[10] = if j.edition.as_deref() == Some("e_negative") { 1.0 } else { 0.0 };
                            for i in 0..8 {
                                p[11 + i] = (cand.joker_delta[i] / 5.0).clamp(-2.0, 2.0);
                            }
                            p[19] = (cand.weighted_delta / 5.0).clamp(-2.0, 2.0);
                            p[20] = if is_econ_joker(&j.joker_id) { 1.0 } else { 0.0 };
                            p[21] = if is_scaling_joker(&j.joker_id) { 1.0 } else { 0.0 };
                            p[22] = if is_xmult_joker(&j.joker_id) { 1.0 } else { 0.0 };
                            fill_joker_stickers(j, stk);
                        } else if let Some(ref cid) = ch.consumable_id {
                            p[5] = 0.5;
                            let set = if pk.kind == "Celestial" {
                                "Planet"
                            } else if pk.kind == "Spectral" {
                                "Spectral"
                            } else {
                                "Tarot"
                            };
                            fill_cons_payload(
                                eng,
                                cid,
                                set,
                                most_played,
                                target_mask.count_ones() as usize,
                                &mut p[6..24],
                            );
                        } else if let Some(ref card) = ch.card {
                            p[5] = 0.25;
                            p[6] = card.rank.index() as f32 / 12.0;
                            p[7] = if card.enhancement.is_some() { 1.0 } else { 0.0 };
                            p[8] = if card.edition.is_some() { 1.0 } else { 0.0 };
                            p[9] = if card.seal.is_some() { 1.0 } else { 0.0 };
                            p[10] = if card.seal.as_deref() == Some("Blue")
                                || card.seal.as_deref() == Some("Red")
                            {
                                1.0
                            } else {
                                0.0
                            };
                        }
                    }
                }
            }
            MacroAction::SkipPack => {
                p[0] = if eng.has_active_joker_pub("j_red_card") { 1.0 } else { 0.0 };
            }
            MacroAction::RerollShop => {
                let after_m = money - cand.cost;
                let after_int = interest_for_money(after_m, cap, no_int, ttm);
                p[0] = cand.cost as f32 / 15.0;
                p[1] = if cand.cost == 0 { 1.0 } else { 0.0 };
                p[2] = (cur_int - after_int).max(0) as f32 / 5.0;
                p[3] = after_int as f32 / 10.0;
                p[4] = if eng.has_active_joker_pub("j_flash") { 1.0 } else { 0.0 };
                p[5] = eng.shop_reroll_count() as f32 / 10.0;
            }
            MacroAction::SkipBlind => {
                p[0] = if eng.blind_slot_idx() == 1 { 1.0 } else { 0.0 };
                p[1] = if eng.has_active_joker_pub("j_throwback") { 1.0 } else { 0.0 };
                p[2] = eng.joker_slot_limit_eff().saturating_sub(eng.jokers().len()) as f32 / 5.0;
                if let Some(tid) = eng.current_tag_id() {
                    p[3] = match tid {
                        "tag_investment" | "tag_economy" | "tag_handy" | "tag_garbage" | "tag_skip" => 1.0,
                        _ => 0.0,
                    };
                    p[4] = match tid {
                        "tag_negative" | "tag_polychrome" | "tag_holo" | "tag_foil" | "tag_rare" | "tag_uncommon" => 1.0,
                        _ => 0.0,
                    };
                    p[5] = match tid {
                        "tag_coupon" | "tag_d_six" | "tag_voucher" => 1.0,
                        _ => 0.0,
                    };
                    p[6] = match tid {
                        "tag_charm" | "tag_buffoon" | "tag_meteor" | "tag_ethereal" | "tag_standard" => 1.0,
                        _ => 0.0,
                    };
                }
            }
            MacroAction::AutoReorder { log_gain, .. } => {
                p[0] = (*log_gain / 3.0).clamp(0.0, 2.0);
            }
            MacroAction::ReplaceJoker {
                sell_slot,
                buy_slot,
                ..
            } => {
                let after_m = money - cand.cost;
                let after_int = interest_for_money(after_m, cap, no_int, ttm);
                p[0] = cand.cost as f32 / 20.0;
                p[1] = if money > 0 { (cand.cost.max(0) as f32 / money as f32).clamp(0.0, 2.0) } else { 1.0 };
                p[2] = (cur_int - after_int).max(0) as f32 / 5.0;
                p[3] = after_int as f32 / 10.0;
                p[4] = (*sell_slot as f32) / 7.0;
                if let Some(sc) = eng.shop_cards().iter().find(|s| s.slot == *buy_slot) {
                    if let ShopItemKind::Joker(ref j) = sc.item {
                        p[5] = 1.0;
                        p[6] = j.rarity as f32 / 4.0;
                        p[7] = if j.edition.as_deref() == Some("e_foil") { 1.0 } else { 0.0 };
                        p[8] = if j.edition.as_deref() == Some("e_holo") { 1.0 } else { 0.0 };
                        p[9] = if j.edition.as_deref() == Some("e_polychrome") { 1.0 } else { 0.0 };
                        for i in 0..8 {
                            p[11 + i] = (cand.joker_delta[i] / 5.0).clamp(-2.0, 2.0);
                        }
                        p[19] = (cand.weighted_delta / 5.0).clamp(-2.0, 2.0);
                        p[20] = if is_econ_joker(&j.joker_id) { 1.0 } else { 0.0 };
                        p[21] = if is_scaling_joker(&j.joker_id) { 1.0 } else { 0.0 };
                        p[22] = if is_xmult_joker(&j.joker_id) { 1.0 } else { 0.0 };
                        fill_joker_stickers(j, stk);
                    }
                }
                if let Some(oj) = eng.jokers().get(*sell_slot) {
                    p[23] = if is_xmult_joker(&oj.joker_id) { 1.0 } else if is_econ_joker(&oj.joker_id) { -1.0 } else { 0.0 };
                    p[24] = oj.sell_value as f32 / 15.0;
                    if !oj.face_down {
                        stk[4] = perishable_norm(oj.perishable_tally);
                        stk[5] = if oj.rental { 1.0 } else { 0.0 };
                    }
                }
            }
            MacroAction::ReplaceJokerFromPack {
                sell_slot,
                choice_idx,
                ..
            } => {
                let after_m = money - cand.cost; // cand.cost == -sell_value (free pack pick!)
                let after_int = interest_for_money(after_m, cap, no_int, ttm);
                p[0] = cand.cost as f32 / 20.0;
                p[1] = 0.0;
                p[2] = 0.0;
                p[3] = after_int as f32 / 10.0;
                p[4] = (*sell_slot as f32) / 7.0;
                if let Some(pk) = eng.open_pack() {
                    if let Some(ch) = pk.choices.get(*choice_idx) {
                        if let Some(ref j) = ch.joker {
                            p[5] = 1.0;
                            p[6] = j.rarity as f32 / 4.0;
                            p[7] = if j.edition.as_deref() == Some("e_foil") { 1.0 } else { 0.0 };
                            p[8] = if j.edition.as_deref() == Some("e_holo") { 1.0 } else { 0.0 };
                            p[9] = if j.edition.as_deref() == Some("e_polychrome") { 1.0 } else { 0.0 };
                            for i in 0..8 {
                                p[11 + i] = (cand.joker_delta[i] / 5.0).clamp(-2.0, 2.0);
                            }
                            p[19] = (cand.weighted_delta / 5.0).clamp(-2.0, 2.0);
                            p[20] = if is_econ_joker(&j.joker_id) { 1.0 } else { 0.0 };
                            p[21] = if is_scaling_joker(&j.joker_id) { 1.0 } else { 0.0 };
                            p[22] = if is_xmult_joker(&j.joker_id) { 1.0 } else { 0.0 };
                            fill_joker_stickers(j, stk);
                        }
                    }
                }
                if let Some(oj) = eng.jokers().get(*sell_slot) {
                    p[23] = if is_xmult_joker(&oj.joker_id) { 1.0 } else if is_econ_joker(&oj.joker_id) { -1.0 } else { 0.0 };
                    p[24] = oj.sell_value as f32 / 15.0;
                    if !oj.face_down {
                        stk[4] = perishable_norm(oj.perishable_tally);
                        stk[5] = if oj.rental { 1.0 } else { 0.0 };
                    }
                }
            }
            MacroAction::SelectBlind(_) | MacroAction::RerollBoss | MacroAction::NextRound => {}
        }

        // v3.2 zero-diff candidate payload [48..60] (leaves [0..48] 100% bit-identical for zero-diff expansion!)
        let x = &mut f[48..60];
        let fill_cons_v32 = |cid: &str, x: &mut [f32]| {
            x[0] = if cid == "c_trance" { 1.0 } else { 0.0 }; // Blue Seal!
            x[1] = if cid == "c_deja_vu" { 1.0 } else { 0.0 }; // Red Seal!
            x[2] = if cid == "c_medium" { 1.0 } else { 0.0 }; // Purple Seal!
            x[3] = if cid == "c_talisman" { 1.0 } else { 0.0 }; // Gold Seal!
            x[4] = if cid == "c_justice" { 1.0 } else { 0.0 }; // Glass 2x!
            x[5] = if cid == "c_chariot" { 1.0 } else { 0.0 }; // Steel 1.5x!
            x[6] = if matches!(cid, "c_death" | "c_cryptid") { 1.0 } else { 0.0 }; // Clone best card!
            x[7] = if matches!(cid, "c_hanged_man" | "c_immolate") { 1.0 } else { 0.0 }; // Deck trim!
            let is_main_p = eng.planet_target_hand_idx(cid).map(|hi| hi == most_played).unwrap_or(false);
            x[8] = if is_main_p { 1.0 } else { 0.0 };
            x[9] = if matches!(cid, "c_mercury" | "c_pluto") { 1.0 } else { 0.0 }; // Pair / High Card planets
            x[10] = if matches!(cid, "c_hermit" | "c_temperance" | "c_devil") { 1.0 } else { 0.0 };
            x[11] = if (x[4] > 0.5 || x[5] > 0.5 || is_main_p) && dm[3] > 0.5 { 1.0 } else { 0.0 };
        };
        match &cand.action {
            MacroAction::PickPack { choice_idx, .. } => {
                if let Some(pk) = eng.open_pack() {
                    if let Some(ch) = pk.choices.get(*choice_idx) {
                        if let Some(ref card) = ch.card {
                            x[0] = if card.seal.as_deref() == Some("Blue") { 1.0 } else { 0.0 };
                            x[1] = if card.seal.as_deref() == Some("Red") { 1.0 } else { 0.0 };
                            x[2] = if card.seal.as_deref() == Some("Purple") { 1.0 } else { 0.0 };
                            x[3] = if card.seal.as_deref() == Some("Gold") { 1.0 } else { 0.0 };
                            x[4] = if card.enhancement.as_deref() == Some("m_glass") { 1.0 } else { 0.0 };
                            x[5] = if card.enhancement.as_deref() == Some("m_steel") { 1.0 } else { 0.0 };
                            x[6] = if card.enhancement.as_deref() == Some("m_gold") { 1.0 } else { 0.0 };
                            x[7] = if card.enhancement.as_deref() == Some("m_lucky") { 1.0 } else { 0.0 };
                            x[8] = match card.edition.as_deref() {
                                Some("e_polychrome") => 1.0,
                                Some("e_holo") => 0.66,
                                Some("e_foil") => 0.33,
                                _ => 0.0,
                            };
                            x[9] = if !card.is_stone() && card.rank.vanilla_id() == 13 { 1.0 } else { 0.0 };
                        } else if let Some(ref cid) = ch.consumable_id {
                            fill_cons_v32(cid, x);
                        }
                    }
                }
            }
            MacroAction::UseConsumable { slot, .. } => {
                if let Some(c) = eng.consumables().get(*slot) {
                    fill_cons_v32(&c.consumable_id, x);
                }
            }
            MacroAction::BuyShopCard { slot } | MacroAction::BuyAndUseShopCard { slot } => {
                if let Some(sc) = eng.shop_cards().iter().find(|s| s.slot == *slot) {
                    match &sc.item {
                        ShopItemKind::Consumable(c) => {
                            fill_cons_v32(&c.consumable_id, x);
                        }
                        ShopItemKind::Joker(j) => {
                            let bx = if is_xmult_joker(&j.joker_id) { 1.0_f32 } else { 0.0 };
                            x[0] = bx * dm[3];
                            x[1] = if ante_cur >= 4 && owned_xm_cnt < 2 && bx > 0.5 { 1.0 } else { 0.0 };
                            x[2] = empty_afford * dm[2];
                        }
                        ShopItemKind::PlayingCard { card, .. } => {
                            x[0] = if card.seal.as_deref() == Some("Blue") { 1.0 } else { 0.0 };
                            x[1] = if card.seal.as_deref() == Some("Red") { 1.0 } else { 0.0 };
                            x[4] = if card.enhancement.as_deref() == Some("m_glass") { 1.0 } else { 0.0 };
                            x[5] = if card.enhancement.as_deref() == Some("m_steel") { 1.0 } else { 0.0 };
                        }
                    }
                }
            }
            MacroAction::BuyVoucher { idx } => {
                if let Some(v) = eng.shop_vouchers().get(*idx) {
                    let vid = v.voucher_id.as_str();
                    let is_dc = matches!(vid, "v_directors_cut" | "v_retcon");
                    x[0] = if is_dc { 1.0 } else { 0.0 };
                    x[1] = if is_dc && (dm[3] > 0.5 || dm[5] > 0.5) { 1.0 } else { 0.0 };
                    x[2] = if matches!(vid, "v_telescope" | "v_observatory") { 1.0 } else { 0.0 };
                    x[3] = if matches!(vid, "v_grabber" | "v_nacho_tong" | "v_wasteful" | "v_recyclomancy") { 1.0 } else { 0.0 };
                }
            }
            MacroAction::RerollBoss => {
                x[0] = dm[5];
                x[1] = dm[3];
                x[2] = dm[6];
                x[3] = ((money - 10).max(0) as f32 / 50.0).clamp(0.0, 2.0);
                x[4] = dm[4];
            }
            MacroAction::NextRound => {
                x[0] = dm[2];
                x[1] = dm[3];
                x[2] = unspent_danger;
                x[3] = empty_afford;
                x[4] = dm[4];
                x[5] = if eng.shop_reroll_count() == 0
                    && (money >= 25 || (is_final_a8 && money >= eng.shop_current_reroll_cost()))
                {
                    1.0
                } else {
                    0.0
                };
            }
            MacroAction::RerollShop => {
                x[0] = dm[3];
                x[1] = unspent_danger;
                x[2] = empty_afford;
                x[3] = if is_final_a8 || money - cand.cost >= 25 { 1.0 } else { 0.0 };
                x[4] = if ante_cur >= 4 && owned_xm_cnt < 2 { 1.0 } else { 0.0 };
            }
            MacroAction::ReplaceJoker { sell_slot, buy_slot, .. } => {
                let sell_econ = eng.jokers().get(*sell_slot).map(|oj| !oj.face_down && is_econ_joker(&oj.joker_id)).unwrap_or(false);
                let buy_xm = eng.shop_cards().iter().find(|s| s.slot == *buy_slot).map(|s| match &s.item {
                    ShopItemKind::Joker(j) => is_xmult_joker(&j.joker_id),
                    _ => false,
                }).unwrap_or(false);
                x[0] = if sell_econ && buy_xm { 1.0 } else { 0.0 };
                x[1] = if sell_econ && buy_xm && ante_cur >= 4 { 1.0 } else { 0.0 };
                x[2] = if buy_xm { dm[3] } else { 0.0 };
                x[3] = if buy_xm && ante_cur >= 5 && owned_xm_cnt < 2 { 1.0 } else { 0.0 };
            }
            MacroAction::ReplaceJokerFromPack { sell_slot, choice_idx, .. } => {
                let sell_econ = eng.jokers().get(*sell_slot).map(|oj| !oj.face_down && is_econ_joker(&oj.joker_id)).unwrap_or(false);
                let buy_xm = eng.open_pack().and_then(|pk| pk.choices.get(*choice_idx)).and_then(|c| c.joker.as_ref()).map(|j| is_xmult_joker(&j.joker_id)).unwrap_or(false);
                x[0] = if sell_econ && buy_xm { 1.0 } else { 0.0 };
                x[1] = if sell_econ && buy_xm && ante_cur >= 4 { 1.0 } else { 0.0 };
                x[2] = if buy_xm { dm[3] } else { 0.0 };
                x[3] = if buy_xm && ante_cur >= 5 && owned_xm_cnt < 2 { 1.0 } else { 0.0 };
            }
            _ => {}
        }

        // v4.0 zero-diff candidate payload [60..78]:
        //   [60..72]: exact 12-slot visible hand card-selection bitmask (also drives hand_cross_attn additive bias!).
        //             For `c_death` (2 cards), left overwritten slot = -1.0 and right copied template slot = +1.0.
        //   [72..78]: action-specific high-EV signals (Play Blue/Red Seal & K/Q held, Burnt Joker discard hand,
        //             ReplaceJoker outgoing details, BuyVoucher explicit tier flags, SkipBlind exact payout, Fool/Trance).
        let hand_avail = eng.available();
        let nh = hand_avail.len().min(MAX_HAND_TOKENS);
        let free_cons = eng.consumables().len() < eng.consumable_slot_limit_eff();
        let write_sel_mask = |mask: u16, is_death: bool, swap_pair: Option<(usize, usize)>, dst: &mut [f32]| {
            let mut chosen = [0_usize; 12];
            let mut nc = 0_usize;
            for i in 0..nh {
                if (mask & (1_u16 << i)) != 0 {
                    dst[i] = 1.0;
                    chosen[nc] = i;
                    nc += 1;
                }
            }
            if is_death && nc == 2 {
                // In Balatro, Death turns the LEFT card into the RIGHT card (after optional swap_pair).
                if swap_pair.is_some() {
                    dst[chosen[0]] = 1.0;
                    dst[chosen[1]] = -1.0;
                } else {
                    dst[chosen[0]] = -1.0;
                    dst[chosen[1]] = 1.0;
                }
            }
        };
        let (cm12, v4) = f[60..78].split_at_mut(12);
        let last_tp = eng.last_tarot_planet_id();
        let fool_econ = matches!(last_tp, Some("c_hermit" | "c_temperance" | "c_devil"));
        let fool_fix = matches!(last_tp, Some("c_death" | "c_chariot" | "c_justice" | "c_hanged_man" | "c_strength"));
        let fool_planet = last_tp.and_then(|cid| eng.planet_target_hand_idx(cid)).is_some();
        match &cand.action {
            MacroAction::Play { mask, .. } => {
                write_sel_mask(*mask, false, None, cm12);
                let (mut bs_held, mut bs_play, mut rs_play, mut k_held, mut q_held) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                for (i, c) in hand_avail.iter().enumerate().take(nh) {
                    if c.face_down || c.debuffed {
                        continue;
                    }
                    let played = (mask & (1_u16 << i)) != 0;
                    if played {
                        if c.seal.as_deref() == Some("Blue") { bs_play += 1.0; }
                        if c.seal.as_deref() == Some("Red") { rs_play += 1.0; }
                    } else {
                        if c.seal.as_deref() == Some("Blue") { bs_held += 1.0; }
                        if !c.is_stone() {
                            match c.rank.vanilla_id() {
                                13 => k_held += 1.0,
                                12 => q_held += 1.0,
                                _ => {}
                            }
                        }
                    }
                }
                let is_lethal = cand.preview.map(|pv| pv.det_score >= rem_score).unwrap_or(false);
                v4[0] = (bs_held / 3.0).clamp(0.0, 2.0);
                v4[1] = (rs_play / 5.0).clamp(0.0, 1.5);
                v4[2] = (k_held / 5.0).clamp(0.0, 1.5);
                v4[3] = (q_held / 5.0).clamp(0.0, 1.5);
                v4[4] = if is_lethal && bs_held > 0.0 && free_cons { 1.0 } else { 0.0 };
                v4[5] = if bs_play > 0.0 { 1.0 } else { 0.0 };
            }
            MacroAction::Discard { mask } => {
                write_sel_mask(*mask, false, None, cm12);
                let (mut bs_toss, mut ps_toss, mut st_toss, mut kq_toss) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                let mut rcnt = [0_u8; 13];
                let mut scnt = [0_u8; 4];
                let mut nvis = 0_usize;
                for (i, c) in hand_avail.iter().enumerate().take(nh) {
                    if (mask & (1_u16 << i)) == 0 || c.face_down {
                        continue;
                    }
                    if c.seal.as_deref() == Some("Blue") { bs_toss += 1.0; }
                    if c.seal.as_deref() == Some("Purple") { ps_toss += 1.0; }
                    if c.enhancement.as_deref() == Some("m_steel") { st_toss += 1.0; }
                    if !c.is_stone() {
                        nvis += 1;
                        rcnt[c.rank.index().min(12)] += 1;
                        scnt[c.suit.index().min(3)] += 1;
                        if matches!(c.rank.vanilla_id(), 12 | 13) { kq_toss += 1.0; }
                    }
                }
                if eng.has_active_joker_pub("j_burnt") && eng.discards_used_this_round() == 0 && nvis > 0 {
                    let mut counts: Vec<u8> = rcnt.iter().copied().filter(|&x| x > 0).collect();
                    counts.sort_unstable_by(|a, b| b.cmp(a));
                    let is_fl = nvis == 5 && scnt.iter().any(|&s| s == 5);
                    let est_hi: usize = match counts.as_slice() {
                        [5, ..] => 9,
                        [4, ..] => 7,
                        [3, 2, ..] => 6,
                        _ if is_fl => 5,
                        [3, ..] => 3,
                        [2, 2, ..] => 2,
                        [2, ..] => 1,
                        _ => 0,
                    };
                    v4[0] = if est_hi == most_played { 1.0 } else { 0.0 };
                    v4[1] = if est_hi <= 1 { 1.0 } else { 0.0 };
                }
                v4[2] = (bs_toss / 2.0).clamp(0.0, 1.5);
                v4[3] = if ps_toss > 0.0 && free_cons { 1.0 } else { 0.0 };
                v4[4] = (st_toss / 3.0).clamp(0.0, 1.5);
                v4[5] = (kq_toss / 4.0).clamp(0.0, 1.5);
            }
            MacroAction::UseConsumable { slot, target_mask, swap_pair } => {
                if let Some(c) = eng.consumables().get(*slot) {
                    write_sel_mask(*target_mask, c.consumable_id == "c_death", *swap_pair, cm12);
                    if c.consumable_id == "c_fool" {
                        v4[0] = if fool_econ { 1.0 } else { 0.0 };
                        v4[1] = if fool_fix { 1.0 } else { 0.0 };
                        v4[2] = if fool_planet { 1.0 } else { 0.0 };
                    } else if c.consumable_id == "c_trance" {
                        let on_gem = (0..nh).any(|i| (target_mask & (1_u16 << i)) != 0 && !hand_avail[i].face_down && matches!(hand_avail[i].enhancement.as_deref(), Some("m_steel" | "m_gold")));
                        v4[3] = if on_gem { 1.0 } else { 0.0 };
                    }
                }
            }
            MacroAction::PickPack { choice_idx, target_mask, swap_pair } => {
                if let Some(cid) = eng.open_pack().and_then(|pk| pk.choices.get(*choice_idx)).and_then(|ch| ch.consumable_id.as_deref()) {
                    write_sel_mask(*target_mask, cid == "c_death", *swap_pair, cm12);
                    if cid == "c_fool" {
                        v4[0] = if fool_econ { 1.0 } else { 0.0 };
                        v4[1] = if fool_fix { 1.0 } else { 0.0 };
                        v4[2] = if fool_planet { 1.0 } else { 0.0 };
                    } else if cid == "c_trance" {
                        let on_gem = (0..nh).any(|i| (target_mask & (1_u16 << i)) != 0 && !hand_avail[i].face_down && matches!(hand_avail[i].enhancement.as_deref(), Some("m_steel" | "m_gold")));
                        v4[3] = if on_gem { 1.0 } else { 0.0 };
                    }
                }
            }
            MacroAction::ReplaceJoker { sell_slot, .. } | MacroAction::ReplaceJokerFromPack { sell_slot, .. } => {
                if let Some(oj) = eng.jokers().get(*sell_slot) {
                    if !oj.face_down {
                        v4[0] = if is_scaling_joker(&oj.joker_id) { 1.0 } else { 0.0 };
                        v4[1] = if is_chips_joker(&oj.joker_id) { 1.0 } else { 0.0 };
                        v4[2] = if is_retrigger_joker(&oj.joker_id) { 1.0 } else { 0.0 };
                        v4[3] = if matches!(oj.joker_id.as_str(), "j_blueprint" | "j_brainstorm") { 1.0 } else { 0.0 };
                        let oj_xm = oj.runtime_state.get("x_mult").copied().unwrap_or(1.0);
                        let oj_m = oj.runtime_state.get("mult").copied().unwrap_or(0.0);
                        v4[4] = ((oj_xm - 1.0).max(0.0) / 10.0).clamp(0.0, 2.0) as f32;
                        v4[5] = (oj_m.max(0.0) / 50.0).clamp(0.0, 2.0) as f32;
                    }
                }
            }
            MacroAction::BuyVoucher { idx } => {
                if let Some(v) = eng.shop_vouchers().get(*idx) {
                    match v.voucher_id.as_str() {
                        "v_directors_cut" | "v_retcon" => v4[0] = 1.0,
                        "v_telescope" | "v_observatory" => v4[1] = 1.0,
                        "v_grabber" | "v_nacho_tong" | "v_wasteful" | "v_recyclomancy" => v4[2] = 1.0,
                        "v_seed_money" | "v_money_tree" | "v_clearance_sale" | "v_liquidation" => v4[3] = 1.0,
                        "v_overstock_norm" | "v_overstock_plus" | "v_reroll_surplus" | "v_reroll_glut" => v4[4] = 1.0,
                        "v_antimatter" | "v_blank" | "v_paint_brush" | "v_palette" | "v_crystal_ball" | "v_omen_globe" => v4[5] = 1.0,
                        _ => {}
                    }
                }
            }
            MacroAction::SkipBlind => {
                if let Some(tid) = eng.current_tag_id() {
                    v4[0] = if ante_cur == 1 && tid == "tag_investment" { 1.0 } else { 0.0 };
                    let est_d = match tid {
                        "tag_investment" => 25.0_f32,
                        "tag_economy" => money.clamp(0, 40) as f32,
                        "tag_handy" => eng.total_hands_played() as f32,
                        "tag_garbage" => eng.unused_discards() as f32,
                        "tag_skip" => ((eng.skipped_blind_count() + 1) * 5) as f32,
                        _ => 0.0,
                    };
                    v4[1] = (est_d / 30.0).clamp(0.0, 2.0);
                    v4[2] = if matches!(tid, "tag_negative" | "tag_polychrome") { 1.0 } else { 0.0 };
                    v4[3] = if matches!(tid, "tag_coupon" | "tag_d_six" | "tag_charm" | "tag_ethereal") { 1.0 } else { 0.0 };
                    v4[4] = if tid == "tag_boss" && dm[5] > 0.5 { 1.0 } else { 0.0 };
                    v4[5] = if tid == "tag_double" { 1.0 } else { 0.0 };
                }
            }
            _ => {}
        }
        // v4.1 zero-diff candidate tail [78..84]: explicit boss-trap, last-hand discard, Blue/Purple seal safety, Pair vs Two Pair, and Director's Cut / RerollBoss indicators.
        let v41 = &mut f[78..84];
        match &cand.action {
            MacroAction::Play { mask, .. } => {
                if let Some(pv) = cand.preview {
                    let non_lethal = pv.det_score < rem_score && pv.expected_score < rem_score;
                    let bones_saves = has_mr_bones && (eng.score_f64() + pv.det_score) >= eng.required_score_f64() * 0.25;
                    v41[0] = if eng.plays() == 1 && eng.discards() > 0 && non_lethal && !bones_saves { 1.0 } else { 0.0 };
                    v41[1] = if mouth_unlocked && pv.det_score < rem_score && pv.hand_idx >= 2 { 1.0 } else { 0.0 };
                    v41[2] = if mouth_unlocked && (pv.hand_idx as usize == most_played || (pv.hand_idx <= 1 && eng.hand_level_by_idx(pv.hand_idx as usize) >= 2)) { 1.0 } else { 0.0 };
                    v41[3] = if pv.hand_idx <= 1 { 1.0 } else { 0.0 };
                    v41[4] = if active_boss == Some(BossEffect::TheEye) && eng.plays() >= 2 && pv.det_score < rem_score && pv.hand_idx as usize == most_played { 1.0 } else { 0.0 };
                    let plays_bs = (0..nh).any(|i| {
                        (mask & (1_u16 << i)) != 0
                            && !hand_avail[i].face_down
                            && !hand_avail[i].debuffed
                            && hand_avail[i].seal.as_deref() == Some("Blue")
                    });
                    v41[5] = if plays_bs && any_no_bs_play && pv.det_score < rem_score { 1.0 } else { 0.0 };
                }
            }
            MacroAction::Discard { mask } => {
                let mut bs_t = false;
                let mut ps_t = false;
                let mut st_t = false;
                for (i, c) in hand_avail.iter().enumerate().take(nh) {
                    if (mask & (1_u16 << i)) == 0 || c.face_down {
                        continue;
                    }
                    if c.seal.as_deref() == Some("Blue") { bs_t = true; }
                    if c.seal.as_deref() == Some("Purple") { ps_t = true; }
                    if c.enhancement.as_deref() == Some("m_steel") { st_t = true; }
                }
                let need_dig_boss = (active_boss == Some(BossEffect::TheNeedle) || mouth_unlocked || eng.plays() == 1) && best_play_det < rem_score;
                v41[0] = if need_dig_boss { 1.0 } else { 0.0 };
                v41[1] = if !bs_t && !st_t { 1.0 } else { 0.0 };
                v41[2] = if ps_t && free_cons && !bs_t { 1.0 } else { 0.0 };
            }
            MacroAction::BuyVoucher { idx } => {
                if let Some(v) = eng.shop_vouchers().get(*idx) {
                    let vid = v.voucher_id.as_str();
                    if matches!(vid, "v_directors_cut" | "v_retcon") {
                        v41[0] = if money >= 35 || dm[5] > 0.5 { 1.5 } else if money >= 20 { 1.0 } else { 0.25 };
                    }
                    let tier_s = matches!(
                        vid,
                        "v_directors_cut" | "v_retcon" | "v_telescope" | "v_observatory"
                            | "v_grabber" | "v_nacho_tong" | "v_wasteful" | "v_recyclomancy"
                            | "v_paint_brush" | "v_palette" | "v_blank" | "v_antimatter"
                            | "v_overstock_norm" | "v_overstock_plus" | "v_reroll_surplus" | "v_reroll_glut"
                    );
                    v41[1] = if money >= 35 && tier_s { 1.0 } else { 0.0 };
                    v41[2] = (ante_cur as f32 / 8.0).clamp(0.0, 1.5);
                }
            }
            MacroAction::RerollBoss => {
                v41[0] = if dm[5] > 0.5 || dm[3] > 0.5 { 1.0 } else { 0.0 };
                v41[1] = if upcoming_boss == Some(BossEffect::VioletVessel) { 1.0 } else { 0.0 };
                v41[2] = if matches!(upcoming_boss, Some(BossEffect::AmberAcorn | BossEffect::CrimsonHeart | BossEffect::TheNeedle | BossEffect::TheWall)) { 1.0 } else { 0.0 };
            }
            MacroAction::PickPack { choice_idx, .. } => {
                if let Some(cid) = eng.open_pack().and_then(|pk| pk.choices.get(*choice_idx)).and_then(|ch| ch.consumable_id.as_deref()) {
                    v41[0] = if matches!(cid, "c_mercury" | "c_pluto") { 1.0 } else { 0.0 };
                    v41[1] = if cid == "c_uranus" && !has_trousers { 1.0 } else { 0.0 };
                    v41[2] = if matches!(cid, "c_justice" | "c_chariot" | "c_death" | "c_trance") { 1.0 } else { 0.0 };
                }
            }
            MacroAction::BuyShopCard { slot } | MacroAction::BuyAndUseShopCard { slot } => {
                if let Some(sc) = eng.shop_cards().iter().find(|s| s.slot == *slot) {
                    if let ShopItemKind::Consumable(c) = &sc.item {
                        let cid = c.consumable_id.as_str();
                        v41[0] = if matches!(cid, "c_mercury" | "c_pluto") { 1.0 } else { 0.0 };
                        v41[1] = if cid == "c_uranus" && !has_trousers { 1.0 } else { 0.0 };
                        v41[2] = if matches!(cid, "c_justice" | "c_chariot" | "c_death" | "c_trance") { 1.0 } else { 0.0 };
                        v41[3] = if matches!(cid, "c_justice" | "c_chariot" | "c_strength" | "c_death") && money >= 15 && free_cons { 1.0 } else { 0.0 };
                    }
                }
            }
            _ => {}
        }

        // v6.1 zero-diff candidate tail [84..92]: BuyAndUse, Sell-to-Afford, BP/BS/Dagger reorder tag,
        // Shop sell-unblocks-item visibility, Blind tactical sell, OpenPack utility, and PreBlind prep!
        let in_pack = eng.open_pack().is_some();
        let cur_phase = eng.phase();
        let floor = eng.bankrupt_floor();
        let active_cc_cnt = eng
            .jokers()
            .iter()
            .filter(|j| !j.debuffed && j.joker_id == "j_credit_card")
            .count();
        let shop_unblock_signal = |sell_val: i32, is_cc_sole: bool, frees_j_slot: bool, frees_c_slot: bool| -> (f32, f32) {
            if in_pack || *cur_phase != Phase::Shop {
                return (0.0, 0.0);
            }
            let eff_floor = if is_cc_sole { floor + 20 } else { floor };
            let after_m = money + sell_val;
            let mut best_q = 0.0_f32;
            for sc in eng.shop_cards() {
                let c = sc.buy_cost();
                let was_aff = eng.can_afford_pub(c);
                let now_aff = c <= 0 || after_m - c >= eff_floor;
                if !now_aff {
                    continue;
                }
                match &sc.item {
                    ShopItemKind::Joker(j) => {
                        let was_fit = eng.can_fit_joker_pub(j.edition.as_deref());
                        let now_fit = was_fit || frees_j_slot;
                        if now_fit && (!was_aff || !was_fit) {
                            let q = if matches!(j.joker_id.as_str(), "j_blueprint" | "j_brainstorm") || is_xmult_joker(&j.joker_id) {
                                1.0
                            } else if is_scaling_joker(&j.joker_id) || j.rarity >= 3 {
                                0.8
                            } else {
                                0.55
                            };
                            if q > best_q { best_q = q; }
                        }
                    }
                    ShopItemKind::Consumable(c_item) => {
                        let was_fit = eng.can_fit_consumable_pub(c_item.edition.as_deref())
                            || eng.can_use_consumable_id(&c_item.consumable_id, &c_item.set, false, false);
                        let now_fit = was_fit || frees_c_slot;
                        if now_fit && (!was_aff || !was_fit) && 0.45 > best_q {
                            best_q = 0.45;
                        }
                    }
                    ShopItemKind::PlayingCard { .. } => {
                        if !was_aff && 0.3 > best_q {
                            best_q = 0.3;
                        }
                    }
                }
            }
            for v in eng.shop_vouchers().iter().take(2) {
                if !eng.can_afford_pub(v.cost) && (v.cost <= 0 || after_m - v.cost >= eff_floor) {
                    let q = if matches!(
                        v.voucher_id.as_str(),
                        "v_directors_cut" | "v_retcon" | "v_antimatter" | "v_grabber" | "v_nacho_tong"
                            | "v_paint_brush" | "v_palette" | "v_telescope" | "v_observatory"
                            | "v_overstock_norm" | "v_overstock_plus" | "v_seed_money" | "v_money_tree"
                    ) {
                        1.0
                    } else {
                        0.6
                    };
                    if q > best_q { best_q = q; }
                }
            }
            for pk in eng.shop_packs().iter().take(2) {
                if !eng.can_afford_pub(pk.cost) && (pk.cost <= 0 || after_m - pk.cost >= eff_floor) && 0.65 > best_q {
                    best_q = 0.65;
                }
            }
            (if best_q > 0.0 { 1.0 } else { 0.0 }, best_q)
        };

        let v61 = &mut f[84..92];
        match &cand.action {
            MacroAction::BuyAndUseShopCard { .. } => {
                v61[0] = 1.0;
            }
            MacroAction::ReplaceJoker { .. } => {
                if eng.can_fit_joker_pub(None) {
                    v61[1] = 1.0; // Sell-to-Afford with open slot!
                }
            }
            MacroAction::AutoReorder { tag, .. } => {
                v61[2] = match *tag {
                    1 => 1.0,    // Blueprint utility
                    -1 => -1.0,  // Brainstorm utility
                    2 => 0.5,    // Joint BP+BS 3x utility
                    -2 => -0.5,  // Ceremonial Dagger feed
                    _ => 0.0,
                };
                if !in_pack && *cur_phase == Phase::PreBlind {
                    v61[7] = 1.0;
                }
            }
            MacroAction::SellJoker { slot, .. } => {
                if let Some(j) = eng.jokers().get(*slot) {
                    let is_cc_sole = !j.face_down && !j.debuffed && j.joker_id == "j_credit_card" && active_cc_cnt == 1;
                    let frees_j = j.edition.as_deref() != Some("e_negative");
                    let (ub, bq) = shop_unblock_signal(j.sell_value, is_cc_sole, frees_j, false);
                    v61[3] = ub;
                    v61[4] = bq;
                    if !in_pack && *cur_phase == Phase::Blind {
                        let is_verdant = !eng.boss_blind_disabled() && active_boss == Some(BossEffect::VerdantLeaf);
                        let is_boss = eng.blind_slot_idx() == 2 && !eng.boss_blind_disabled();
                        let tactical = is_verdant
                            || (!j.face_down && (
                                (is_boss && j.joker_id == "j_luchador")
                                || j.joker_id == "j_diet_cola"
                                || (j.joker_id == "j_invisible" && j.runtime_state.get("invis_rounds").copied().unwrap_or(0.0) >= 2.0)
                                || (active_boss == Some(BossEffect::ThePlant) && !eng.boss_blind_disabled() && j.joker_id == "j_pareidolia")
                                || (j.rental && best_play_det >= rem_score)
                                || (matches!(j.joker_id.as_str(), "j_stuntman" | "j_merry_andy") && best_play_det < rem_score)
                                || eng.has_active_joker_pub("j_campfire")
                            ));
                        if tactical {
                            v61[5] = 1.0;
                        }
                    } else if in_pack {
                        let has_spec = eng.open_pack().map(|pk| {
                            pk.kind == "Buffoon"
                                || pk.choices.iter().any(|ch| {
                                    matches!(
                                        ch.consumable_id.as_deref(),
                                        Some("c_ankh" | "c_hex" | "c_ectoplasm" | "c_wheel_of_fortune" | "c_soul" | "c_judgement" | "c_wraith")
                                    )
                                })
                        }).unwrap_or(false);
                        if has_spec {
                            v61[6] = 0.5;
                        }
                    } else if *cur_phase == Phase::PreBlind {
                        v61[7] = 1.0;
                    }
                }
            }
            MacroAction::SellConsumable { slot } => {
                if let Some(c) = eng.consumables().get(*slot) {
                    let (ub, bq) = shop_unblock_signal(c.sell_value, false, false, true);
                    v61[3] = ub;
                    v61[4] = bq;
                    if !in_pack && *cur_phase == Phase::Blind {
                        let need_slot = !free_cons
                            && (hand_avail.iter().take(nh).any(|hc| !hc.face_down && matches!(hc.seal.as_deref(), Some("Blue" | "Purple")))
                                || eng.has_active_joker_pub("j_vagabond")
                                || eng.has_active_joker_pub("j_8_ball")
                                || eng.has_active_joker_pub("j_sixth_sense")
                                || eng.has_active_joker_pub("j_campfire"));
                        if need_slot {
                            v61[5] = 1.0;
                        }
                    } else if in_pack {
                        v61[6] = 0.5;
                    } else if *cur_phase == Phase::PreBlind {
                        v61[7] = 1.0;
                    }
                }
            }
            MacroAction::UseConsumable { .. } => {
                if in_pack {
                    v61[6] = 1.0;
                } else if *cur_phase == Phase::PreBlind {
                    v61[7] = 1.0;
                }
            }
            _ => {}
        }
    }
}

fn fill_cons_payload(
    eng: &Engine,
    cid: &str,
    set: &str,
    most_played: usize,
    target_count: usize,
    out: &mut [f32],
) {
    out[0] = if set == "Planet" || eng.planet_target_hand_idx(cid).is_some() { 1.0 } else { 0.0 };
    out[1] = if set == "Tarot" { 1.0 } else { 0.0 };
    out[2] = if set == "Spectral" { 1.0 } else { 0.0 };
    if let Some(hi) = eng.planet_target_hand_idx(cid) {
        out[3] = hi as f32 / 11.0;
        out[4] = (eng.hand_level_by_idx(hi) - 1).max(0) as f32 / 10.0;
        out[5] = (eng.hand_played_by_idx(hi) as f32 / 20.0).clamp(0.0, 2.0);
        out[6] = if hi == most_played { 1.0 } else { 0.0 };
    }
    let est_money = match cid {
        "c_hermit" => eng.money().clamp(0, 20) as f32,
        "c_temperance" => eng.jokers().iter().map(|j| j.sell_value).sum::<i32>().clamp(0, 50) as f32,
        "c_immolate" => 20.0,
        _ => 0.0,
    };
    out[7] = est_money / 25.0;
    out[8] = target_count as f32 / 3.0;
    out[9] = if matches!(
        cid,
        "c_soul" | "c_black_hole" | "c_trance" | "c_deja_vu" | "c_immolate" | "c_hermit" | "c_temperance"
    ) {
        1.0
    } else if matches!(
        cid,
        "c_justice" | "c_chariot" | "c_death" | "c_hanged_man" | "c_empress" | "c_magician" | "c_devil" | "c_strength"
    ) {
        0.6
    } else {
        0.2
    };
    out[10] = if cid == "c_fool"
        && matches!(eng.last_tarot_planet_id(), Some(k) if k != "c_fool")
    {
        1.0
    } else {
        0.0
    };
    out[11] = if eng.has_active_joker_pub("j_constellation") && out[0] > 0.5 {
        1.0
    } else if eng.has_active_joker_pub("j_fortune_teller") && out[1] > 0.5 {
        1.0
    } else {
        0.0
    };
}
