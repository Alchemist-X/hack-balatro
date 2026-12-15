//! Strict visible-info candidate macro-action generator + canonical raw `0..86` expansion.
//!
//! Information-parity contract:
//! - NEVER reads `state.deck` elements or ordering (only `deck_len()` and unordered
//!   `remaining_deck_histogram()` / `master_deck_summary()`).
//! - ALWAYS calls `preview_play(mask, true)` (`respect_face_down = true`) so flipped cards
//!   (`The Wheel`, `The House`, `The Mark`, `The Fish`) are never peeked at.
//! - Every `MacroAction` expands cleanly into a sequence of legal raw `0..86` `Engine::step()`
//!   actions whose final state is bit-identical to `execute_macro()`.

use balatro_engine::{
    BossEffect, CardInstance, Engine, EngineError, JokerInstance, Phase, PlayPreview,
    ShopItemKind, Suit,
};

pub const MAX_CANDS: usize = 64;

#[derive(Debug, Clone, PartialEq)]
pub enum MacroAction {
    SelectBlind(usize),                 // raw 10 / 11 / 12
    SkipBlind,                          // raw 85
    RerollBoss,                         // raw 65
    Play {
        mask: u16,
        hand_perm: Option<Vec<usize>>,
    }, // optional legal rearrange_hand -> toggle bits -> raw 8
    Discard { mask: u16 }, // toggle bits -> raw 9
    UseConsumable {
        slot: usize,
        target_mask: u16,
        swap_pair: Option<(usize, usize)>,
    }, // optional legal swap_hand_slots (Death) -> toggle bits -> raw 71 + slot
    SellConsumable { slot: usize },     // raw 26..=27 (slots 0..1) or 96..=101 (slots 2..7)
    BuyShopCard { slot: usize },        // raw 14 + slot
    BuyAndUseShopCard { slot: usize },  // raw 86 + slot (vanilla Shop Buy & Use!)
    BuyVoucher { idx: usize },          // raw 28 or 66
    BuyPack { idx: usize },             // raw 29 or 30
    PickPack {
        choice_idx: usize,
        target_mask: u16,
        swap_pair: Option<(usize, usize)>,
    }, // optional legal swap_hand_slots (Death) -> toggle bits -> raw 31 + choice_idx
    SkipPack,                           // raw 36
    RerollShop,                         // raw 79
    NextRound,                          // raw 70
    SellJoker { slot: usize, raw: usize }, // raw 80..=84 or 67..=69
    AutoReorder {
        swaps: Vec<usize>,
        log_gain: f32,
        /// 0 = scoring optimize, 1 = Blueprint utility, -1 = Brainstorm utility,
        /// 2 = Joint BP+BS 3x utility, -2 = Ceremonial Dagger fodder feed
        tag: i8,
    }, // sequence of raw 37..=46 (move_left)
    ReplaceJoker { sell_slot: usize, sell_raw: usize, buy_slot: usize }, // [sell_raw, 14 + buy_slot]
    ReplaceJokerFromPack { sell_slot: usize, sell_raw: usize, choice_idx: usize }, // [sell_raw, 31 + choice_idx]
}

#[derive(Debug, Clone)]
pub struct Candidate {
    pub action: MacroAction,
    pub preview: Option<PlayPreview>,
    pub discard_info: Option<DiscardInfo>,
    pub item_vocab_id: i32,
    pub cost: i32,
    pub joker_delta: [f32; 8],
    pub weighted_delta: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DiscardInfo {
    pub num_cards: u8,
    pub kept_max_suit: u8,
    pub kept_max_rank: u8,
    pub kept_straight_span: f32,
    pub kept_hold_value: u8, // steel / gold / blue seal / baron king
    pub disc_debuffed: u8,
    pub disc_face_down: u8,
    pub disc_purple_seal: u8,
    pub p_hit_flush: f32,
    pub p_hit_pair_up: f32,
    pub mail_matches: u8,
    pub castle_matches: u8,
    pub hits_faceless: bool,
    pub hits_trading: bool,
    pub jacks_disc: u8,
    pub avg_disc_rank: f32,
    pub min_kept_rank: f32,
}

impl MacroAction {
    /// Expand into exact canonical raw `0..86` `Engine::step()` action indices.
    pub fn to_raw_actions(&self, in_blind_or_pack_hand: bool) -> Vec<usize> {
        let mut out = Vec::with_capacity(8);
        match self {
            MacroAction::SelectBlind(raw) => out.push(*raw),
            MacroAction::SkipBlind => out.push(85),
            MacroAction::RerollBoss => out.push(65),
            MacroAction::Play { mask, .. } => {
                for s in 0..16 {
                    if (mask & (1_u16 << s)) != 0 {
                        out.push(Engine::slot_to_select_action(s));
                    }
                }
                out.push(8);
            }
            MacroAction::Discard { mask } => {
                for s in 0..16 {
                    if (mask & (1_u16 << s)) != 0 {
                        out.push(Engine::slot_to_select_action(s));
                    }
                }
                out.push(9);
            }
            MacroAction::UseConsumable {
                slot, target_mask, ..
            } => {
                if in_blind_or_pack_hand {
                    for s in 0..16 {
                        if (target_mask & (1_u16 << s)) != 0 {
                            out.push(Engine::slot_to_select_action(s));
                        }
                    }
                }
                out.push(71 + slot);
            }
            MacroAction::SellConsumable { slot } => {
                out.push(if *slot < 2 { 26 + slot } else { 96 + (slot - 2) });
            }
            MacroAction::BuyShopCard { slot } => out.push(14 + slot),
            MacroAction::BuyAndUseShopCard { slot } => out.push(86 + slot),
            MacroAction::BuyVoucher { idx } => out.push(if *idx == 0 { 28 } else { 66 }),
            MacroAction::BuyPack { idx } => out.push(29 + idx),
            MacroAction::PickPack {
                choice_idx,
                target_mask,
                ..
            } => {
                if in_blind_or_pack_hand {
                    for s in 0..16 {
                        if (target_mask & (1_u16 << s)) != 0 {
                            out.push(Engine::slot_to_select_action(s));
                        }
                    }
                }
                out.push(31 + choice_idx);
            }
            MacroAction::SkipPack => out.push(36),
            MacroAction::RerollShop => out.push(79),
            MacroAction::NextRound => out.push(70),
            MacroAction::SellJoker { raw, .. } => out.push(*raw),
            MacroAction::AutoReorder { swaps, .. } => out.extend_from_slice(swaps),
            MacroAction::ReplaceJoker {
                sell_raw, buy_slot, ..
            } => {
                out.push(*sell_raw);
                out.push(14 + buy_slot);
            }
            MacroAction::ReplaceJokerFromPack {
                sell_raw,
                choice_idx,
                ..
            } => {
                out.push(*sell_raw);
                out.push(31 + choice_idx);
            }
        }
        out
    }

    /// Execute via legal hand-reordering (`rearrange_hand`/`swap_hand_slots`) + canonical raw
    /// `0..86` `Engine::step()` calls. Returns count of raw `step()` calls executed.
    /// Note: accounts for any pre-highlighted `Cerulean Bell` forced card (so toggling it doesn't fail/deselect).
    pub fn apply_canonical(
        &self,
        eng: &mut Engine,
        in_blind_or_pack_hand: bool,
    ) -> Result<usize, EngineError> {
        match self {
            MacroAction::Play {
                hand_perm: Some(perm),
                ..
            } => eng.rearrange_hand(perm)?,
            MacroAction::UseConsumable {
                swap_pair: Some((a, b)),
                ..
            }
            | MacroAction::PickPack {
                swap_pair: Some((a, b)),
                ..
            } => eng.swap_hand_slots(*a, *b)?,
            _ => {}
        }
        // Snapshot currently highlighted slots (e.g., Cerulean Bell forced card stays highlighted!)
        let pre_sel: Vec<usize> = eng.snapshot().selected_slots;
        let toggle_diff = |eng: &mut Engine, want_mask: u16, count: &mut usize| -> Result<(), EngineError> {
            for &s in &pre_sel {
                if s < 16 && (want_mask & (1_u16 << s)) == 0 {
                    eng.step(Engine::slot_to_select_action(s))?;
                    *count += 1;
                }
            }
            for s in 0..16 {
                if (want_mask & (1_u16 << s)) != 0 && !pre_sel.contains(&s) {
                    eng.step(Engine::slot_to_select_action(s))?;
                    *count += 1;
                }
            }
            Ok(())
        };
        let mut cnt = 0_usize;
        match self {
            MacroAction::Play { mask, .. } => {
                toggle_diff(eng, *mask, &mut cnt)?;
                eng.step(8)?;
                cnt += 1;
            }
            MacroAction::Discard { mask } => {
                toggle_diff(eng, *mask, &mut cnt)?;
                eng.step(9)?;
                cnt += 1;
            }
            MacroAction::UseConsumable {
                slot, target_mask, ..
            } => {
                if in_blind_or_pack_hand {
                    toggle_diff(eng, *target_mask, &mut cnt)?;
                }
                eng.step(71 + slot)?;
                cnt += 1;
            }
            MacroAction::PickPack {
                choice_idx,
                target_mask,
                ..
            } => {
                if in_blind_or_pack_hand {
                    toggle_diff(eng, *target_mask, &mut cnt)?;
                }
                eng.step(31 + choice_idx)?;
                cnt += 1;
            }
            _ => {
                for r in self.to_raw_actions(in_blind_or_pack_hand) {
                    eng.step(r)?;
                    cnt += 1;
                }
            }
        }
        Ok(cnt)
    }

    pub fn kind_idx(&self) -> usize {
        match self {
            MacroAction::SelectBlind(_) => 0,
            MacroAction::SkipBlind => 1,
            MacroAction::RerollBoss => 2,
            MacroAction::Play { .. } => 3,
            MacroAction::Discard { .. } => 4,
            MacroAction::UseConsumable { .. } => 5,
            MacroAction::SellConsumable { .. } => 6,
            MacroAction::BuyShopCard { .. } | MacroAction::BuyAndUseShopCard { .. } => 7,
            MacroAction::BuyVoucher { .. } => 8,
            MacroAction::BuyPack { .. } => 9,
            MacroAction::PickPack { .. } => 10,
            MacroAction::SkipPack => 11,
            MacroAction::RerollShop => 12,
            MacroAction::NextRound => 13,
            MacroAction::SellJoker { .. } => 14,
            MacroAction::AutoReorder { .. } => 15,
            MacroAction::ReplaceJoker { .. } | MacroAction::ReplaceJokerFromPack { .. } => 16,
        }
    }
}

/// Execute macro action via fast engine methods (bit-identical to `apply_canonical`!).
pub fn execute_macro(eng: &mut Engine, act: &MacroAction) -> Result<(), EngineError> {
    match act {
        MacroAction::SelectBlind(raw) => eng.fast_step_raw(*raw),
        MacroAction::SkipBlind => eng.fast_step_raw(85),
        MacroAction::RerollBoss => eng.fast_step_raw(65),
        MacroAction::Play { mask, hand_perm } => {
            if let Some(ref p) = hand_perm {
                eng.rearrange_hand(p)?;
            }
            eng.fast_select_and_play(*mask)
        }
        MacroAction::Discard { mask } => eng.fast_select_and_discard(*mask),
        MacroAction::UseConsumable {
            slot,
            target_mask,
            swap_pair,
        } => {
            if let Some((a, b)) = swap_pair {
                eng.swap_hand_slots(*a, *b)?;
            }
            eng.fast_use_consumable(*slot, *target_mask)
        }
        MacroAction::SellConsumable { slot } => {
            eng.fast_step_raw(if *slot < 2 { 26 + slot } else { 96 + (slot - 2) })
        }
        MacroAction::BuyShopCard { slot } => eng.fast_step_raw(14 + slot),
        MacroAction::BuyAndUseShopCard { slot } => eng.fast_step_raw(86 + slot),
        MacroAction::BuyVoucher { idx } => eng.fast_step_raw(if *idx == 0 { 28 } else { 66 }),
        MacroAction::BuyPack { idx } => eng.fast_step_raw(29 + idx),
        MacroAction::PickPack {
            choice_idx,
            target_mask,
            swap_pair,
        } => {
            if let Some((a, b)) = swap_pair {
                eng.swap_hand_slots(*a, *b)?;
            }
            eng.fast_pick_pack(*choice_idx, *target_mask)
        }
        MacroAction::SkipPack => eng.fast_step_raw(36),
        MacroAction::RerollShop => eng.fast_step_raw(79),
        MacroAction::NextRound => eng.fast_step_raw(70),
        MacroAction::SellJoker { raw, .. } => eng.fast_step_raw(*raw),
        MacroAction::AutoReorder { swaps, .. } => {
            for &raw in swaps {
                eng.fast_step_raw(raw)?;
            }
            Ok(())
        }
        MacroAction::ReplaceJoker {
            sell_raw, buy_slot, ..
        } => {
            eng.fast_step_raw(*sell_raw)?;
            eng.fast_step_raw(14 + buy_slot)
        }
        MacroAction::ReplaceJokerFromPack {
            sell_raw,
            choice_idx,
            ..
        } => {
            eng.fast_step_raw(*sell_raw)?;
            eng.fast_pick_pack(*choice_idx, 0)
        }
    }
}

/// Compute hand-type weights for static lineup reference scoring `[HC, Pair, 2P, 3K, Str, Fl, FH, 4K]`
/// purely from visible hand levels & played counts.
pub fn ref_hand_weights(eng: &Engine) -> [f32; 8] {
    // Base prior reflecting realistic White Stake Red Deck play frequency
    let mut w = [0.06_f32, 0.14, 0.16, 0.11, 0.14, 0.22, 0.12, 0.05];
    for i in 0..8 {
        let lvl = (eng.hand_level_by_idx(i) - 1).max(0) as f32;
        let played = eng.hand_played_by_idx(i).max(0) as f32;
        w[i] += 0.10 * lvl + 0.03 * played.min(20.0);
    }
    let sum: f32 = w.iter().sum();
    if sum > 0.0 {
        for x in &mut w {
            *x /= sum;
        }
    }
    w
}

pub fn weighted_dot(delta: &[f32; 8], w: &[f32; 8]) -> f32 {
    let mut s = 0.0_f32;
    for i in 0..8 {
        s += delta[i] * w[i];
    }
    s
}

/// Static score for a permutation of owned jokers (log-weighted reference hand scores).
fn lineup_score(eng: &Engine, lineup: &[JokerInstance], w: &[f32; 8]) -> f64 {
    let sc = eng.eval_lineup_ref_scores(lineup);
    let mut tot = 0.0_f64;
    for i in 0..8 {
        tot += (w[i] as f64) * (sc[i] + 1.0).ln();
    }
    tot
}

/// Generate a bubble-sort sequence of `move_left(slot)` (`37 + slot`) raw actions turning
/// `[0..n]` into `target_perm` (where `target_perm[pos]` is the original slot index).
fn perm_to_move_left_swaps(target_perm: &[usize]) -> Vec<usize> {
    let n = target_perm.len();
    let mut cur: Vec<usize> = (0..n).collect();
    let mut swaps = Vec::new();
    for desired_pos in 0..n {
        let want = target_perm[desired_pos];
        if let Some(mut idx) = cur.iter().position(|&x| x == want) {
            while idx > desired_pos {
                cur.swap(idx - 1, idx);
                swaps.push(37 + idx); // move_left(idx)
                idx -= 1;
            }
        }
    }
    swaps
}

/// Compute strictly improving Joker ordering using only static canonical reference probe.
/// Exhaustive for `n <= 5` (at most 120 permutations, super fast!), greedy pairwise for `n >= 6`.
/// Note: never peeks at face-down jokers (`Amber Acorn`!) — skips when any joker is `face_down`.
pub fn compute_optimal_joker_reorder(
    eng: &Engine,
    w: &[f32; 8],
) -> Option<(Vec<usize>, f32)> {
    let jokers = eng.jokers();
    let n = jokers.len();
    if n <= 1 || n > 8 || jokers.iter().any(|j| j.face_down) {
        return None;
    }
    // Check if any joker order can even matter (need xmult, blueprint/brainstorm, polychrome, or ceremonial)
    let order_matters = jokers.iter().any(|j| {
        matches!(
            j.joker_id.as_str(),
            "j_blueprint"
                | "j_brainstorm"
                | "j_ceremonial"
                | "j_duo"
                | "j_trio"
                | "j_family"
                | "j_order"
                | "j_tribe"
                | "j_cavendish"
                | "j_constellation"
                | "j_hologram"
                | "j_vampire"
                | "j_campfire"
                | "j_card_sharp"
                | "j_acrobat"
                | "j_blackboard"
                | "j_drivers_license"
                | "j_stencil"
                | "j_throwback"
                | "j_ramen"
                | "j_lucky_cat"
                | "j_glass"
                | "j_steel_joker"
                | "j_obelisk"
                | "j_madness"
                | "j_hit_the_road"
                | "j_flower_pot"
                | "j_seeing_double"
                | "j_loyalty_card"
                | "j_caino"
                | "j_yorick"
                | "j_baseball"
                | "j_photograph"
                | "j_triboulet"
                | "j_ancient"
                | "j_bloodstone"
                | "j_idol"
                | "j_baron"
                | "j_midas_mask"
        ) || j.edition.as_deref() == Some("e_polychrome")
    });
    if !order_matters {
        return None;
    }

    let base_dagger_pen = if let Some(dp) = jokers.iter().position(|j| j.joker_id == "j_ceremonial") {
        if dp + 1 < n && !jokers[dp + 1].eternal { -0.5 } else { 0.0 }
    } else {
        0.0
    };
    let base = lineup_score(eng, jokers, w) + base_dagger_pen;
    let mut best_score = base;
    let mut best_perm: Vec<usize> = (0..n).collect();
    let mut buf: Vec<JokerInstance> = Vec::with_capacity(n);

    if n <= 5 {
        // Heap's algorithm over `0..n` (max 120 perms)
        let mut p: Vec<usize> = (0..n).collect();
        let mut c = vec![0_usize; n];
        let mut i = 0_usize;
        while i < n {
            if c[i] < i {
                if i % 2 == 0 {
                    p.swap(0, i);
                } else {
                    p.swap(c[i], i);
                }
                buf.clear();
                for &idx in &p {
                    buf.push(jokers[idx].clone());
                }
                // Keep Ceremonial Dagger away from non-eternal jokers (Eternal jokers are safe!)
                let dagger_penalty = if let Some(dp) = buf.iter().position(|j| j.joker_id == "j_ceremonial") {
                    if dp + 1 < n && !buf[dp + 1].eternal { -0.5 } else { 0.0 }
                } else {
                    0.0
                };
                let sc = lineup_score(eng, &buf, w) + dagger_penalty;
                if sc > best_score + 1e-4 {
                    best_score = sc;
                    best_perm = p.clone();
                }
                c[i] += 1;
                i = 0;
            } else {
                c[i] = 0;
                i += 1;
            }
        }
    } else {
        // Greedy hill-climb with pairwise swaps (max 2 passes)
        let mut cur_perm: Vec<usize> = (0..n).collect();
        for _ in 0..2 {
            let mut improved = false;
            for a in 0..n {
                for b in (a + 1)..n {
                    cur_perm.swap(a, b);
                    buf.clear();
                    for &idx in &cur_perm {
                        buf.push(jokers[idx].clone());
                    }
                    let dagger_penalty = if let Some(dp) = buf.iter().position(|j| j.joker_id == "j_ceremonial") {
                        if dp + 1 < n && !buf[dp + 1].eternal { -0.5 } else { 0.0 }
                    } else {
                        0.0
                    };
                    let sc = lineup_score(eng, &buf, w) + dagger_penalty;
                    if sc > best_score + 1e-4 {
                        best_score = sc;
                        best_perm = cur_perm.clone();
                        improved = true;
                    } else {
                        cur_perm.swap(a, b);
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }

    let gain = (best_score - base) as f32;
    if gain > 1e-3 {
        let swaps = perm_to_move_left_swaps(&best_perm);
        if !swaps.is_empty() {
            return Some((swaps, gain));
        }
    }
    None
}

/// Emit legal `AutoReorder` actions that point `Blueprint` / `Brainstorm` (individually or jointly 3x!)
/// at compatible non-scoring utility Jokers, plus optional `Ceremonial Dagger` fodder feeding in Shop/PreBlind.
/// Strict Amber Acorn anti-leak: emits nothing if any Joker is flipped `face_down`.
fn push_utility_copier_reorders(
    eng: &Engine,
    vocab: &VocabMap<'_>,
    in_prep_phase: bool, // Shop or PreBlind
    out: &mut Vec<Candidate>,
) {
    let jokers = eng.jokers();
    let n = jokers.len();
    if n < 2 || n > 10 || out.len() >= MAX_CANDS {
        return;
    }
    if jokers.iter().any(|j| j.face_down) {
        return;
    }
    let mut emitted = 0_usize;
    let mut seen_swaps: Vec<Vec<usize>> = Vec::new();
    let mut try_push = |perm: Vec<usize>, tag: i8, vid: i32, out: &mut Vec<Candidate>, emitted_ref: &mut usize| {
        if *emitted_ref >= 5 || out.len() >= MAX_CANDS {
            return;
        }
        let swaps = perm_to_move_left_swaps(&perm);
        if swaps.is_empty() || seen_swaps.contains(&swaps) {
            return;
        }
        let dup = out.iter().any(|c| match &c.action {
            MacroAction::AutoReorder { swaps: s, .. } => s == &swaps,
            _ => false,
        });
        if !dup {
            seen_swaps.push(swaps.clone());
            out.push(Candidate {
                action: MacroAction::AutoReorder {
                    swaps,
                    log_gain: 0.0,
                    tag,
                },
                preview: None,
                discard_info: None,
                item_vocab_id: vid,
                cost: 0,
                joker_delta: [0.0; 8],
                weighted_delta: 0.0,
            });
            *emitted_ref += 1;
        }
    };

    // Optional Ceremonial Dagger intentional feed (Shop / PreBlind): place Dagger left of cheapest non-eternal fodder!
    if in_prep_phase {
        if let Some(dp) = jokers
            .iter()
            .position(|j| !j.debuffed && j.joker_id == "j_ceremonial")
        {
            if let Some((fi, fj)) = jokers
                .iter()
                .enumerate()
                .filter(|&(i, j)| i != dp && !j.eternal && !matches!(j.joker_id.as_str(), "j_blueprint" | "j_brainstorm"))
                .min_by_key(|&(_, j)| (j.rarity, j.sell_value))
            {
                if dp + 1 != fi {
                    let mut perm: Vec<usize> = (0..n).filter(|&i| i != dp).collect();
                    if let Some(fpos) = perm.iter().position(|&i| i == fi) {
                        perm.insert(fpos, dp);
                        try_push(perm, -2, vocab.joker(&fj.joker_id), out, &mut emitted);
                    }
                }
            }
        }
    }

    let bp_slot = jokers
        .iter()
        .position(|j| !j.debuffed && j.joker_id == "j_blueprint");
    let bs_slot = jokers
        .iter()
        .position(|j| !j.debuffed && j.joker_id == "j_brainstorm");
    if bp_slot.is_none() && bs_slot.is_none() {
        return;
    }

    // Strictly vanilla Blueprint/Brainstorm-compatible utility Jokers (no non-copiable no-ops!)
    let is_utility_target = |id: &str| -> bool {
        if in_prep_phase {
            matches!(
                id,
                "j_perkeo"
                    | "j_hallucination"
                    | "j_burglar"
                    | "j_cartomancer"
                    | "j_certificate"
                    | "j_marble"
                    | "j_riff_raff"
                    | "j_dna"
                    | "j_burnt"
            )
        } else {
            let has_disc = eng.discards() > 0;
            let first_hand = eng.hands_played_this_round() == 0;
            let disc_hit = has_disc && matches!(id, "j_burnt" | "j_mail" | "j_faceless");
            let fh_hit = first_hand && matches!(id, "j_dna");
            let play_hit = matches!(
                id,
                "j_mime"
                    | "j_space"
                    | "j_ticket"
                    | "j_rough_gem"
                    | "j_reserved_parking"
                    | "j_business"
                    | "j_hiker"
                    | "j_vagabond"
                    | "j_todo_list"
                    | "j_8_ball"
                    | "j_superposition"
                    | "j_seance"
                    | "j_matador"
            );
            disc_hit || fh_hit || play_hit
        }
    };

    for (ti, tj) in jokers.iter().enumerate() {
        if emitted >= 5 || out.len() >= MAX_CANDS {
            break;
        }
        if tj.debuffed || !is_utility_target(&tj.joker_id) {
            continue;
        }
        let vid = vocab.joker(&tj.joker_id);
        // Joint BP+BS 3x atomic reorder: `[bp, ti, ...rest]` -> slot 0 = BP -> copies ti, BS -> copies slot 0 (BP) -> copies ti!
        if let (Some(bp), Some(bs)) = (bp_slot, bs_slot) {
            if n >= 3 && bp != ti && bs != ti && !(jokers[0].joker_id == "j_blueprint" && ti == 1) {
                let mut perm: Vec<usize> = Vec::with_capacity(n);
                perm.push(bp);
                perm.push(ti);
                for i in 0..n {
                    if i != bp && i != ti {
                        perm.push(i);
                    }
                }
                try_push(perm, 2, vid, out, &mut emitted);
            }
        }
        if let Some(bp) = bp_slot {
            if bp != ti && bp + 1 != ti && emitted < 5 {
                let mut perm: Vec<usize> = (0..n).filter(|&i| i != bp).collect();
                if let Some(tpos) = perm.iter().position(|&i| i == ti) {
                    perm.insert(tpos, bp);
                    try_push(perm, 1, vid, out, &mut emitted);
                }
            }
        }
        if let Some(bs) = bs_slot {
            if bs != ti && ti != 0 && emitted < 5 {
                let mut perm: Vec<usize> = (0..n).filter(|&i| i != ti).collect();
                perm.insert(0, ti);
                try_push(perm, -1, vid, out, &mut emitted);
            }
        }
    }
}

/// Value of a visible card for CLONING (`Death`, `Cryptid`, `DNA`): rewards both best hold gems and best play gems.
fn card_clone_score(c: &CardInstance, dom_suit: usize, eng: &Engine) -> f32 {
    if c.face_down {
        return 0.0;
    }
    let mut s = c.rank.index() as f32 * 0.5;
    if c.is_stone() {
        return 4.0;
    }
    if c.suit.index() == dom_suit {
        s += 2.5;
    }
    if let Some(ref e) = c.enhancement {
        s += match e.as_str() {
            "m_glass" => 10.0,
            "m_steel" => 9.5,
            "m_gold" => 7.0,
            "m_lucky" => 6.0,
            "m_mult" => 5.0,
            "m_bonus" => 4.5,
            "m_wild" => 4.0,
            _ => 3.0,
        };
    }
    if let Some(ref ed) = c.edition {
        s += match ed.as_str() {
            "e_polychrome" => 13.0,
            "e_holo" => 8.0,
            "e_foil" => 6.0,
            _ => 0.0,
        };
    }
    if let Some(ref seal) = c.seal {
        s += match seal.as_str() {
            "Blue" => 15.0,
            "Red" => 12.5,
            "Purple" => 7.5,
            "Gold" => 7.0,
            _ => 0.0,
        };
    }
    if c.perma_bonus > 0 {
        s += (c.perma_bonus as f32) * 0.1;
    }
    let rid = c.rank.vanilla_id();
    if rid == 13 && eng.has_active_joker_pub("j_baron") {
        s += 9.0;
    }
    if rid == 12 && eng.has_active_joker_pub("j_shoot_the_moon") {
        s += 6.0;
    }
    if (rid == 13 || rid == 12) && eng.has_active_joker_pub("j_triboulet") {
        s += 8.0;
    }
    if rid == 2 && eng.has_active_joker_pub("j_wee") {
        s += 8.0;
    }
    if matches!(rid, 2..=5) && eng.has_active_joker_pub("j_hack") {
        s += 5.0;
    }
    if matches!(rid, 2 | 3 | 5 | 8 | 14) && eng.has_active_joker_pub("j_fibonacci") {
        s += 4.0;
    }
    if rid == 14 && eng.has_active_joker_pub("j_scholar") {
        s += 4.5;
    }
    if rid == 9 && eng.has_active_joker_pub("j_cloud_9") {
        s += 4.0;
    }
    if (rid == 4 || rid == 10) && eng.has_active_joker_pub("j_walkie_talkie") {
        s += 3.5;
    }
    if c.is_face_card()
        && (eng.has_active_joker_pub("j_photograph")
            || eng.has_active_joker_pub("j_sock_and_buskin")
            || eng.has_active_joker_pub("j_scary_face")
            || eng.has_active_joker_pub("j_smiley"))
    {
        s += 4.5;
    }
    s
}

/// Value of a visible card for PLAY-SCORING enhancements (`Aura`, `Justice`/Glass, `Magician`/Lucky,
/// `Empress`/Mult, `Heirophant`/Bonus, `Lovers`/Wild, `Talisman`/Gold Seal).
/// Explicitly penalizes hold-in-hand gems (`Blue Seal`, `Steel`, `Baron King`, `Purple Seal`) so
/// scoring buffs never ruin hold cards!
fn card_play_score(c: &CardInstance, dom_suit: usize, eng: &Engine) -> f32 {
    if c.face_down {
        return -20.0;
    }
    if c.is_stone() {
        return 1.0;
    }
    let mut s = c.rank.index() as f32 * 0.6;
    if c.suit.index() == dom_suit {
        s += 3.0;
    }
    if let Some(ref seal) = c.seal {
        s += match seal.as_str() {
            "Red" => 12.0,    // Retrigger Glass/Lucky/Poly!
            "Gold" => 4.0,
            "Blue" => -12.0,  // Hold in hand for Planets — never put Glass/Aura/Mult on Blue Seal!
            "Purple" => -10.0, // Discard fodder!
            _ => 0.0,
        };
    }
    if let Some(ref e) = c.enhancement {
        s += match e.as_str() {
            "m_steel" => -10.0, // Hold-in-hand gem!
            "m_gold" => -6.0,   // Hold-in-hand gem!
            "m_glass" => 6.0,
            "m_lucky" => 4.0,
            _ => 1.5,
        };
    }
    if let Some(ref ed) = c.edition {
        s += match ed.as_str() {
            "e_polychrome" => 10.0,
            "e_holo" => 6.0,
            "e_foil" => 4.0,
            _ => 0.0,
        };
    }
    if c.perma_bonus > 0 {
        s += (c.perma_bonus as f32) * 0.1;
    }
    let rid = c.rank.vanilla_id();
    if rid == 13 && eng.has_active_joker_pub("j_baron") {
        s -= 8.0; // Baron Kings want Steel/Red, not Glass/Lucky!
    }
    if rid == 12 && eng.has_active_joker_pub("j_shoot_the_moon") {
        s -= 5.0; // STM Queens stay in hand!
    }
    if (rid == 13 || rid == 12) && eng.has_active_joker_pub("j_triboulet") {
        s += 9.0;
    }
    if rid == 2 && eng.has_active_joker_pub("j_wee") {
        s += 8.0;
    }
    if matches!(rid, 2..=5) && eng.has_active_joker_pub("j_hack") {
        s += 6.0;
    }
    if matches!(rid, 2 | 3 | 5 | 8 | 14) && eng.has_active_joker_pub("j_fibonacci") {
        s += 4.5;
    }
    if rid == 14 && eng.has_active_joker_pub("j_scholar") {
        s += 5.0;
    }
    if c.is_face_card()
        && (eng.has_active_joker_pub("j_photograph")
            || eng.has_active_joker_pub("j_sock_and_buskin")
            || eng.has_active_joker_pub("j_scary_face")
            || eng.has_active_joker_pub("j_smiley"))
    {
        s += 5.5;
    }
    s
}

/// Higher = more desirable to DESTROY with `Hanged Man`.
fn card_trim_score(c: &CardInstance, dom_suit: usize, eng: &Engine) -> f32 {
    if c.face_down {
        return -5.0;
    }
    // Special synergy destruction overrides (Canio face destroy, Glass Joker, Ride the Bus!)
    let mut s = 8.0 - c.rank.index() as f32 * 0.5;
    if c.is_stone() {
        s = 2.0;
    } else if c.suit.index() != dom_suit {
        s += 2.0;
    }
    if c.debuffed {
        s += 4.0;
    }
    if eng.has_active_joker_pub("j_caino") && c.is_face_card() && c.seal.is_none() && c.edition.is_none() {
        s += 20.0;
    }
    if eng.has_active_joker_pub("j_ride_the_bus") && c.is_face_card() && c.seal.is_none() && c.edition.is_none() {
        s += 12.0;
    }
    if eng.has_active_joker_pub("j_glass") && c.enhancement.as_deref() == Some("m_glass") && c.seal.is_none() {
        s += 14.0;
    }
    // Strongly protect all gems!
    if c.seal.is_some() {
        s -= 25.0;
    }
    if c.edition.is_some() {
        s -= 22.0;
    }
    if matches!(c.enhancement.as_deref(), Some("m_steel" | "m_gold" | "m_lucky"))
        || (c.enhancement.as_deref() == Some("m_glass") && !eng.has_active_joker_pub("j_glass"))
    {
        s -= 18.0;
    }
    let rid = c.rank.vanilla_id();
    if rid == 13 && eng.has_active_joker_pub("j_baron") {
        s -= 20.0;
    }
    if rid == 2 && eng.has_active_joker_pub("j_wee") {
        s -= 18.0;
    }
    s
}

/// Choose a strong, deterministic, strictly visible-info target mask (plus optional legal
/// `swap_hand_slots` pair for `c_death` when `auto_hand_order == true`) for a Tarot/Spectral consumable.
pub fn smart_consumable_target_mask(
    eng: &Engine,
    cons_id: &str,
    auto_hand_order: bool,
) -> Option<(u16, Option<(usize, usize)>)> {
    let (min_t, max_t) = Engine::consumable_target_limits(cons_id);
    if min_t == 0 && max_t == 0 {
        return Some((0, None));
    }
    let hand = eng.available();
    let n = hand.len().min(16);
    if n < min_t {
        return None;
    }
    // Note: when Cerulean Bell has a forced card during Blind (not pack), a consumable can only be
    // executed via canonical `Engine::step()` if the forced card is included (cannot deselect forced card!).
    let forced_pos = if eng.open_pack().is_none()
        && *eng.phase() == Phase::Blind
        && !eng.boss_blind_disabled()
        && eng.active_boss_effect_pub() == Some(BossEffect::CeruleanBell)
    {
        hand[..n].iter().position(|c| c.forced_selection)
    } else {
        None
    };

    let (m_suits, _, _) = eng.master_deck_summary();
    let dom_suit = m_suits
        .iter()
        .enumerate()
        .max_by_key(|&(_, &c)| c)
        .map(|(i, _)| i)
        .unwrap_or(0);

    let clone_vals: Vec<f32> = hand[..n]
        .iter()
        .map(|c| card_clone_score(c, dom_suit, eng))
        .collect();
    let play_vals: Vec<f32> = hand[..n]
        .iter()
        .map(|c| card_play_score(c, dom_suit, eng))
        .collect();
    let trim_vals: Vec<f32> = hand[..n]
        .iter()
        .map(|c| card_trim_score(c, dom_suit, eng))
        .collect();

    let force_include = |mut mask: u16| -> u16 {
        if let Some(fp) = forced_pos {
            if (mask & (1_u16 << fp)) == 0 {
                if (mask.count_ones() as usize) >= max_t {
                    // Drop the highest set bit
                    let drop_b = 15 - mask.leading_zeros();
                    mask &= !(1_u16 << drop_b);
                }
                mask |= 1_u16 << fp;
            }
        }
        mask
    };

    match cons_id {
        "c_death" => {
            if n < 2 {
                return None;
            }
            if auto_hand_order {
                // Allow dragging junk to LEFT of target via a single legal swap_hand_slots!
                let mut best: Option<(usize, usize)> = None;
                let mut best_diff = -1e9_f32;
                for junk in 0..n {
                    for target in 0..n {
                        if junk == target || hand[junk].face_down || hand[target].face_down {
                            continue;
                        }
                        if let Some(fp) = forced_pos {
                            if junk != fp && target != fp {
                                continue;
                            }
                        }
                        let d = clone_vals[target] - clone_vals[junk];
                        if d > best_diff {
                            best_diff = d;
                            best = Some((junk, target));
                        }
                    }
                }
                let (junk, target) = best.unwrap_or_else(|| {
                    if let Some(fp) = forced_pos {
                        (fp, if fp == 0 { 1 } else { 0 })
                    } else {
                        (0, 1)
                    }
                });
                let swap = if junk > target {
                    Some((target, junk))
                } else {
                    None
                };
                return Some(((1_u16 << junk) | (1_u16 << target), swap));
            }
            // Strict no-drag order: left slot (`l < r`) turns into copy of right slot
            let mut best: Option<(usize, usize)> = None;
            let mut best_diff = -1e9_f32;
            for l in 0..n {
                for r in (l + 1)..n {
                    if hand[l].face_down || hand[r].face_down {
                        continue;
                    }
                    if let Some(fp) = forced_pos {
                        if l != fp && r != fp {
                            continue;
                        }
                    }
                    let d = clone_vals[r] - clone_vals[l];
                    if d > best_diff {
                        best_diff = d;
                        best = Some((l, r));
                    }
                }
            }
            let (l, r) = best.unwrap_or_else(|| {
                if let Some(fp) = forced_pos {
                    let o = if fp == 0 { 1 } else { 0 };
                    (fp.min(o), fp.max(o))
                } else {
                    (0, 1)
                }
            });
            Some(((1_u16 << l) | (1_u16 << r), None))
        }
        "c_aura" => {
            // Vanilla `card.lua:1545`: Aura requires exactly 1 editionless card (prefer PLAY cards, never Blue Seal/Steel!)
            let mut cands: Vec<usize> = (0..n)
                .filter(|&i| !hand[i].face_down && hand[i].edition.is_none())
                .filter(|&i| forced_pos.map(|fp| fp == i).unwrap_or(true))
                .collect();
            cands.sort_by(|&a, &b| play_vals[b].partial_cmp(&play_vals[a]).unwrap_or(std::cmp::Ordering::Equal));
            cands.first().map(|&i| (1_u16 << i, None))
        }
        "c_hanged_man" => {
            // Destroy highest trim-score cards (Canio/Bus faces, Glass Joker, low junk; avoid destroying a gem as 2nd card!)
            let mut idxs: Vec<usize> = (0..n).collect();
            idxs.sort_by(|&a, &b| trim_vals[b].partial_cmp(&trim_vals[a]).unwrap_or(std::cmp::Ordering::Equal));
            let mut mask = 0_u16;
            let mut chosen = 0_usize;
            for &i in idxs.iter().take(max_t) {
                if chosen >= 1 && trim_vals[i] < -5.0 {
                    break; // Keep 1-card trim instead of destroying a Seal/Edition/Steel gem!
                }
                mask |= 1_u16 << i;
                chosen += 1;
            }
            Some((force_include(mask), None))
        }
        "c_star" | "c_moon" | "c_sun" | "c_world" => {
            let target_suit = match cons_id {
                "c_star" => Suit::Diamonds,
                "c_moon" => Suit::Clubs,
                "c_sun" => Suit::Hearts,
                _ => Suit::Spades,
            };
            let bb_dark = eng.has_active_joker_pub("j_blackboard")
                && matches!(target_suit, Suit::Spades | Suit::Clubs);
            // Prefer converting debuffed cards (suit-debuff bosses!) and red cards for Blackboard, then high play value!
            let mut cands: Vec<usize> = (0..n)
                .filter(|&i| !hand[i].face_down && !hand[i].is_stone() && hand[i].suit != target_suit)
                .collect();
            cands.sort_by(|&a, &b| {
                let sc = |i: usize| -> f32 {
                    let c = &hand[i];
                    let mut v = c.rank.index() as f32 + play_vals[i] * 0.25;
                    if c.debuffed {
                        v += 25.0; // Un-debuff suit-boss cards!
                    }
                    if bb_dark && matches!(c.suit, Suit::Hearts | Suit::Diamonds) {
                        v += 18.0; // Convert red cards to dark for Blackboard 3x!
                    }
                    v
                };
                sc(b).partial_cmp(&sc(a)).unwrap_or(std::cmp::Ordering::Equal)
            });
            if cands.is_empty() {
                cands.push(forced_pos.unwrap_or(0));
            }
            let mut mask = 0_u16;
            for &i in cands.iter().take(max_t) {
                mask |= 1_u16 << i;
            }
            Some((force_include(mask), None))
        }
        "c_strength" => {
            let mut rcnt = [0_u8; 13];
            for c in &hand[..n] {
                if !c.face_down && !c.is_stone() {
                    rcnt[c.rank.index()] += 1;
                }
            }
            let mut idxs: Vec<usize> = (0..n).collect();
            idxs.sort_by(|&a, &b| {
                let score = |i: usize| -> f32 {
                    let c = &hand[i];
                    if c.face_down || c.is_stone() {
                        return -10.0;
                    }
                    let nxt = (c.rank.index() + 1) % 13;
                    let mut sc = rcnt[nxt] as f32 * 5.0 + nxt as f32 * 0.4;
                    if c.rank.vanilla_id() == 14 {
                        if eng.has_active_joker_pub("j_wee") {
                            sc += 12.0; // Wrap Ace -> 2 for Wee Joker!
                        } else {
                            sc -= 15.0; // don't wrap Ace -> 2 unless Wee Joker!
                        }
                    }
                    if c.rank.vanilla_id() == 12 && eng.has_active_joker_pub("j_baron") {
                        sc += 10.0;
                    }
                    sc
                };
                score(b).partial_cmp(&score(a)).unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut mask = 0_u16;
            for &i in idxs.iter().take(max_t) {
                mask |= 1_u16 << i;
            }
            Some((force_include(mask), None))
        }
        "c_chariot" | "c_devil" | "c_trance" | "c_medium" | "c_tower" => {
            // Hold-in-hand / discard-fodder enhancements prefer low off-suit unenhanced cards
            // (except Baron Kings for Steel!)
            let mut idxs: Vec<usize> = (0..n).collect();
            idxs.sort_by(|&a, &b| {
                let score = |i: usize| -> f32 {
                    let c = &hand[i];
                    if c.face_down {
                        return -20.0;
                    }
                    let mut sc = -(c.rank.index() as f32) * 0.4;
                    if c.suit.index() != dom_suit {
                        sc += 2.0;
                    }
                    if c.enhancement.is_some() && matches!(cons_id, "c_chariot" | "c_devil" | "c_tower") {
                        sc -= 8.0;
                    }
                    if c.seal.is_some() && matches!(cons_id, "c_trance" | "c_medium") {
                        sc -= 10.0;
                    }
                    if cons_id == "c_trance"
                        && c.seal.is_none()
                        && matches!(c.enhancement.as_deref(), Some("m_steel") | Some("m_gold"))
                    {
                        sc += 12.0; // God-tier hold-in-hand combo: Blue Seal on Steel/Gold!
                    }
                    if matches!(cons_id, "c_chariot" | "c_devil") && c.enhancement.is_none() {
                        match c.seal.as_deref() {
                            Some("Blue") => sc += 14.0,   // Turn Blue Seal card into Steel/Gold hold gem!
                            Some("Red") => sc += 11.0,    // Retrigger Steel (2.25x) or Gold ($6)!
                            Some("Purple") => sc -= 12.0, // Purple Seal wants to be discarded, not held!
                            _ => {}
                        }
                    }
                    if cons_id == "c_chariot"
                        && !c.is_stone()
                        && c.rank.vanilla_id() == 13
                        && eng.has_active_joker_pub("j_baron")
                    {
                        sc += 20.0;
                    }
                    sc
                };
                score(b).partial_cmp(&score(a)).unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut mask = 0_u16;
            for &i in idxs.iter().take(max_t) {
                mask |= 1_u16 << i;
            }
            Some((force_include(mask), None))
        }
        _ => {
            // Play-scoring enhancements / Talisman (Gold Seal) use `play_vals` (never ruin Blue Seal/Steel!);
            // Cryptid & Deja Vu (Red Seal — amazing on BOTH Glass and Steel/Baron K!) use `clone_vals`!
            let mut idxs: Vec<usize> = (0..n).collect();
            let prefers_unenhanced = matches!(
                cons_id,
                "c_magician" | "c_empress" | "c_heirophant" | "c_lovers" | "c_justice"
            );
            let use_clone = matches!(cons_id, "c_cryptid" | "c_deja_vu");
            idxs.sort_by(|&a, &b| {
                let score = |i: usize| -> f32 {
                    let c = &hand[i];
                    if c.face_down {
                        return -20.0;
                    }
                    let mut sc = if use_clone { clone_vals[i] } else { play_vals[i] };
                    if prefers_unenhanced && c.enhancement.is_some() {
                        sc -= 8.0;
                    }
                    if matches!(cons_id, "c_deja_vu" | "c_talisman") && c.seal.is_some() {
                        sc -= 14.0;
                    }
                    sc
                };
                score(b).partial_cmp(&score(a)).unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut mask = 0_u16;
            for &i in idxs.iter().take(max_t) {
                mask |= 1_u16 << i;
            }
            Some((force_include(mask), None))
        }
    }
}

/// Is using consumable `cons_id` strictly vanilla-legal AND meaningful right now?
pub fn consumable_is_usable_now(eng: &Engine, cons_id: &str, set: &str, from_inventory: bool) -> bool {
    if !eng.can_use_consumable_id(cons_id, set, from_inventory, true) {
        return false;
    }
    if eng.has_active_joker_pub("j_fortune_teller") && set == "Tarot" {
        return true; // Even $0 Hermit/Temperance scales Fortune Teller +1 Mult!
    }
    match cons_id {
        "c_temperance" if from_inventory => {
            eng.jokers().iter().map(|j| j.sell_value).sum::<i32>() > 0
        }
        "c_hermit" if from_inventory => eng.money() > 0,
        _ => true,
    }
}

/// Approximate hypergeometric probability of drawing `>= need` successes from `n_total` cards
/// containing `k_succ` successes when drawing `draws` cards without replacement.
fn prob_at_least(n_total: u32, k_succ: u32, draws: u32, need: u32) -> f32 {
    if need == 0 {
        return 1.0;
    }
    if draws < need || k_succ < need || n_total == 0 {
        return 0.0;
    }
    let d = draws.min(n_total);
    let k = k_succ.min(n_total);
    if n_total - k < d {
        // Guaranteed some hits
        let min_hits = d - (n_total - k);
        if min_hits >= need {
            return 1.0;
        }
    }
    // Sum P(X = x) for x in 0..need using stable ratio formula
    let mut p_miss = 0.0_f64;
    let nf = n_total as f64;
    let kf = k as f64;
    let n_minus_k = (n_total - k) as f64;
    for x in 0..need {
        if d - x > n_total - k {
            continue;
        }
        // C(k, x) * C(n-k, d-x) / C(n, d)
        let mut lp = 0.0_f64;
        for i in 0..x {
            lp += (kf - i as f64).ln() - ((i + 1) as f64).ln();
        }
        for i in 0..(d - x) {
            lp += (n_minus_k - i as f64).ln() - ((i + 1) as f64).ln();
        }
        for i in 0..d {
            lp -= (nf - i as f64).ln() - ((i + 1) as f64).ln();
        }
        p_miss += lp.exp();
    }
    (1.0 - p_miss).clamp(0.0, 1.0) as f32
}

fn eval_discard_info(
    eng: &Engine,
    mask: u16,
    rem_suits: &[u8; 4],
    rem_ranks: &[u8; 13],
    rem_total: u32,
) -> DiscardInfo {
    let hand = eng.available();
    let n = hand.len().min(16);
    let mail_r = eng.mail_rank_idx() as usize;
    let castle_s = eng.castle_suit_idx() as usize;
    let has_baron = eng.has_active_joker_pub("j_baron");
    let has_four_fingers = eng.has_active_joker_pub("j_four_fingers");
    let smeared = eng.has_active_joker_pub("j_smeared");
    let pareidolia = eng.has_active_joker_pub("j_pareidolia");

    let mut info = DiscardInfo::default();
    let mut kept_suits = [0_u8; 4];
    let mut kept_ranks = [0_u8; 13];
    let mut disc_faces = 0_u8;
    let mut disc_rank_sum = 0_u32;
    let mut min_kr = 13_u8;

    for i in 0..n {
        let c = &hand[i];
        let is_disc = (mask & (1_u16 << i)) != 0;
        if is_disc {
            info.num_cards += 1;
            if c.face_down {
                info.disc_face_down += 1;
            } else {
                if c.debuffed {
                    info.disc_debuffed += 1;
                }
                if c.seal.as_deref() == Some("Purple") {
                    info.disc_purple_seal += 1;
                }
                if c.is_face_with_pareidolia(pareidolia, false) {
                    disc_faces += 1;
                }
                if !c.is_stone() {
                    let ri = c.rank.index();
                    let si = c.suit.index();
                    disc_rank_sum += (ri + 1) as u32;
                    if ri == mail_r {
                        info.mail_matches += 1;
                    }
                    if si == castle_s || (smeared && ((si == 0 && castle_s == 3) || (si == 3 && castle_s == 0) || (si == 1 && castle_s == 2) || (si == 2 && castle_s == 1))) {
                        info.castle_matches += 1;
                    }
                    if c.rank.vanilla_id() == 11 {
                        info.jacks_disc += 1;
                    }
                }
            }
        } else if !c.face_down {
            if matches!(c.enhancement.as_deref(), Some("m_steel") | Some("m_gold"))
                || c.seal.as_deref() == Some("Blue")
                || (has_baron && !c.is_stone() && c.rank.vanilla_id() == 13)
            {
                info.kept_hold_value += 1;
            }
            if !c.is_stone() {
                let si = c.suit.index();
                let ri = c.rank.index();
                kept_suits[si] += 1;
                kept_ranks[ri] += 1;
                if (ri as u8) < min_kr {
                    min_kr = ri as u8;
                }
            }
        }
    }

    let draws = info.num_cards as u32;
    let flush_need = if has_four_fingers { 4_u32 } else { 5_u32 };
    let mut best_p_flush = 0.0_f32;
    for si in 0..4 {
        let (have, k_rem) = if smeared {
            let mate = match si {
                0 => 3,
                3 => 0,
                1 => 2,
                _ => 1,
            };
            (
                (kept_suits[si] + kept_suits[mate]) as u32,
                (rem_suits[si] + rem_suits[mate]) as u32,
            )
        } else {
            (kept_suits[si] as u32, rem_suits[si] as u32)
        };
        let need = flush_need.saturating_sub(have);
        let p = prob_at_least(rem_total, k_rem, draws, need);
        if p > best_p_flush {
            best_p_flush = p;
        }
        if have as u8 > info.kept_max_suit {
            info.kept_max_suit = have as u8;
        }
    }
    info.p_hit_flush = best_p_flush;

    let mut best_p_pair = 0.0_f32;
    for ri in 0..13 {
        let h = kept_ranks[ri];
        if h > info.kept_max_rank {
            info.kept_max_rank = h;
        }
        if h >= 1 && h < 4 {
            let p = prob_at_least(rem_total, rem_ranks[ri] as u32, draws, 1);
            let weighted = p * (if h >= 3 { 1.0 } else if h == 2 { 0.85 } else { 0.45 });
            if weighted > best_p_pair {
                best_p_pair = weighted;
            }
        }
    }
    info.p_hit_pair_up = best_p_pair;

    // Best 5-rank straight window coverage among kept cards (A-2-3-4-5 + 2..A)
    let mut best_win = 0_u8;
    for start in 0..=9 {
        let mut hits = 0_u8;
        for off in 0..5 {
            let ri = if start == 0 && off == 0 {
                12 // Ace low
            } else if start == 0 {
                off - 1
            } else {
                start - 1 + off
            };
            if kept_ranks[ri] > 0 {
                hits += 1;
            }
        }
        if hits > best_win {
            best_win = hits;
        }
    }
    info.kept_straight_span = (best_win as f32) / 5.0;
    info.hits_faceless = disc_faces >= 3 && eng.has_active_joker_pub("j_faceless");
    info.hits_trading = info.num_cards == 1
        && eng.has_active_joker_pub("j_trading")
        && eng.discards_used_this_round() == 0;
    info.avg_disc_rank = if info.num_cards > 0 {
        (disc_rank_sum as f32) / (info.num_cards as f32 * 13.0)
    } else {
        0.0
    };
    info.min_kept_rank = if min_kr < 13 {
        (min_kr as f32) / 12.0
    } else {
        0.0
    };
    info
}

/// Unified vocabulary index (`0 = none`, `1..=150 = joker`, `151..=234 = cons`,
/// `235..=266 = voucher`, `267..=290 = tag`, `291..=322 = booster`).
pub const VOCAB_SIZE: usize = 324;

pub struct VocabMap<'a> {
    pub idx: &'a balatro_engine::RulesetIndex,
}

impl<'a> VocabMap<'a> {
    pub fn joker(&self, id: &str) -> i32 {
        self.idx
            .joker_id_to_idx
            .get(id)
            .map(|&i| (1 + i).min(150) as i32)
            .unwrap_or(0)
    }
    pub fn cons(&self, id: &str) -> i32 {
        self.idx
            .consumable_id_to_idx
            .get(id)
            .map(|&i| (151 + i).min(234) as i32)
            .unwrap_or(0)
    }
    pub fn voucher(&self, id: &str) -> i32 {
        self.idx
            .voucher_id_to_idx
            .get(id)
            .map(|&i| (235 + i).min(266) as i32)
            .unwrap_or(0)
    }
    pub fn tag(&self, id: &str) -> i32 {
        self.idx
            .tag_id_to_idx
            .get(id)
            .map(|&i| (267 + i).min(290) as i32)
            .unwrap_or(0)
    }
    pub fn booster(&self, id: &str) -> i32 {
        self.idx
            .booster_id_to_idx
            .get(id)
            .map(|&i| (291 + i).min(322) as i32)
            .unwrap_or(0)
    }
}

/// Generate up to `MAX_CANDS` legal, deduplicated, strictly visible-info macro candidates
/// for the current engine state. Also returns `(base_ref_scores, best_play_det_score)`.
pub fn generate_candidates(
    eng: &Engine,
    vocab: &VocabMap<'_>,
) -> (Vec<Candidate>, [f64; 8], f64) {
    generate_candidates_ex(eng, vocab, true, None)
}

/// Extended candidate generator supporting `auto_hand_order` toggle (zero-loop legal
/// visible-info hand rearrangement on `Play` and `c_death`) and per-slot `base_ref` cache.
pub fn generate_candidates_ex(
    eng: &Engine,
    vocab: &VocabMap<'_>,
    auto_hand_order: bool,
    cached_base_ref: Option<[f64; 8]>,
) -> (Vec<Candidate>, [f64; 8], f64) {
    let mut out: Vec<Candidate> = Vec::with_capacity(MAX_CANDS);
    let any_j_fd = eng.any_joker_face_down();
    let base_ref = if let Some(br) = cached_base_ref {
        br
    } else if any_j_fd {
        // Amber Acorn anti-leak: canonicalize by `sort_id` and suppress Blueprint/Brainstorm copying!
        let mut canon: Vec<JokerInstance> = eng
            .jokers()
            .iter()
            .filter(|j| !matches!(j.joker_id.as_str(), "j_blueprint" | "j_brainstorm"))
            .cloned()
            .collect();
        canon.sort_by_key(|j| j.sort_id);
        eng.eval_lineup_ref_scores(&canon)
    } else {
        eng.eval_lineup_ref_scores(eng.jokers())
    };
    let w = ref_hand_weights(eng);
    let mut best_play_det = 0.0_f64;

    if eng.over() {
        return (out, base_ref, 0.0);
    }

    // 1. Open booster pack
    if let Some(pack) = eng.open_pack() {
        let dealt = eng.pack_dealt_hand();
        let mut want_joker_room = false;
        for (i, ch) in pack.choices.iter().enumerate().take(5) {
            if let Some(ref j) = ch.joker {
                if eng.can_fit_joker_pub(j.edition.as_deref()) {
                    let delta = eng.probe_joker_delta(&base_ref, Some(j), None);
                    let wd = weighted_dot(&delta, &w);
                    out.push(Candidate {
                        action: MacroAction::PickPack {
                            choice_idx: i,
                            target_mask: 0,
                            swap_pair: None,
                        },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: vocab.joker(&j.joker_id),
                        cost: 0,
                        joker_delta: delta,
                        weighted_delta: wd,
                    });
                } else {
                    want_joker_room = true;
                }
            } else if let Some(ref cid) = ch.consumable_id {
                if matches!(cid.as_str(), "c_judgement" | "c_soul" | "c_wraith" | "c_ankh")
                    && !eng.can_fit_joker_pub(None)
                {
                    want_joker_room = true;
                }
                if !eng.can_pick_pack_choice(i, true) {
                    continue;
                }
                let target_res = if dealt {
                    smart_consumable_target_mask(eng, cid, auto_hand_order)
                } else {
                    Some((0, None))
                };
                if let Some((tmask, swap_pair)) = target_res {
                    out.push(Candidate {
                        action: MacroAction::PickPack {
                            choice_idx: i,
                            target_mask: tmask,
                            swap_pair,
                        },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: vocab.cons(cid),
                        cost: 0,
                        joker_delta: [0.0; 8],
                        weighted_delta: 0.0,
                    });
                }
            } else if ch.card.is_some() {
                out.push(Candidate {
                    action: MacroAction::PickPack {
                        choice_idx: i,
                        target_mask: 0,
                        swap_pair: None,
                    },
                    preview: None,
                    discard_info: None,
                    item_vocab_id: 0,
                    cost: 0,
                    joker_delta: [0.0; 8],
                    weighted_delta: 0.0,
                });
            }
        }
        // Atomic `ReplaceJokerFromPack` inside full Buffoon packs (`[sell_raw, 31 + choice_idx]`)!
        if pack.kind == "Buffoon"
            && want_joker_room
            && !any_j_fd
            && eng.jokers().len() == eng.joker_slot_limit_eff()
        {
            for (i, ch) in pack.choices.iter().enumerate().take(5) {
                if let Some(ref pj) = ch.joker {
                    if pj.edition.as_deref() == Some("e_negative") {
                        continue;
                    }
                    for (jslot, owned_j) in eng.jokers().iter().enumerate().take(8) {
                        if out.len() + 1 >= MAX_CANDS {
                            break;
                        }
                        if owned_j.edition.as_deref() == Some("e_negative")
                            || (owned_j.joker_id == "j_invisible"
                                && owned_j
                                    .runtime_state
                                    .get("invis_rounds")
                                    .copied()
                                    .unwrap_or(0.0)
                                    >= 2.0
                                && eng.jokers().len() >= 2)
                        {
                            continue;
                        }
                        if let Some(sell_raw) = eng.sell_joker_raw_action(jslot) {
                            let delta = eng.probe_joker_delta(&base_ref, Some(pj), Some(jslot));
                            let wd = weighted_dot(&delta, &w);
                            out.push(Candidate {
                                action: MacroAction::ReplaceJokerFromPack {
                                    sell_slot: jslot,
                                    sell_raw,
                                    choice_idx: i,
                                },
                                preview: None,
                                discard_info: None,
                                item_vocab_id: vocab.joker(&pj.joker_id),
                                cost: -owned_j.sell_value,
                                joker_delta: delta,
                                weighted_delta: wd,
                            });
                        }
                    }
                }
            }
        }
        // Allow selling any non-eternal Joker inside ANY open pack (Buffoon ready Invisible,
        // >limit recovery via Negative Invisible, Ankh solo-carry prep, Hex/Ectoplasm/Wheel targeting, Campfire/Hermit!)
        for (jslot, oj) in eng.jokers().iter().enumerate().take(8) {
            if out.len() + 1 >= MAX_CANDS {
                break;
            }
            if let Some(raw) = eng.sell_joker_raw_action(jslot) {
                let (delta, wd, vid) = if oj.face_down || any_j_fd {
                    ([0.0; 8], 0.0, 0)
                } else {
                    let d = eng.probe_joker_delta(&base_ref, None, Some(jslot));
                    (d, weighted_dot(&d, &w), vocab.joker(&oj.joker_id))
                };
                out.push(Candidate {
                    action: MacroAction::SellJoker { slot: jslot, raw },
                    preview: None,
                    discard_info: None,
                    item_vocab_id: vid,
                    cost: -oj.sell_value,
                    joker_delta: delta,
                    weighted_delta: wd,
                });
            }
        }
        // P0-2: Allow using ANY usable held consumable inside open packs (Fool before overwrite,
        // Tarot/Spectral combos on dealt pack hand, Judgement/Wraith/Soul, freeing slots for Emperor/Priestess!)
        for (cslot, oc) in eng.consumables().iter().enumerate().take(8) {
            if out.len() + 1 >= MAX_CANDS {
                break;
            }
            if consumable_is_usable_now(eng, &oc.consumable_id, &oc.set, true) {
                let target_res = if dealt {
                    smart_consumable_target_mask(eng, &oc.consumable_id, auto_hand_order)
                } else {
                    Some((0, None))
                };
                if let Some((tmask, swap_pair)) = target_res {
                    out.push(Candidate {
                        action: MacroAction::UseConsumable {
                            slot: cslot,
                            target_mask: tmask,
                            swap_pair,
                        },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: vocab.cons(&oc.consumable_id),
                        cost: 0,
                        joker_delta: [0.0; 8],
                        weighted_delta: 0.0,
                    });
                }
            }
        }
        // P0-5: Allow selling ANY held consumable (`0..8`) inside open packs (Emperor/Priestess 2-slot room, Campfire, Hermit)
        for (cslot, oc) in eng.consumables().iter().enumerate().take(8) {
            if out.len() + 1 >= MAX_CANDS {
                break;
            }
            out.push(Candidate {
                action: MacroAction::SellConsumable { slot: cslot },
                preview: None,
                discard_info: None,
                item_vocab_id: vocab.cons(&oc.consumable_id),
                cost: -oc.sell_value,
                joker_delta: [0.0; 8],
                weighted_delta: 0.0,
            });
        }
        out.push(Candidate {
            action: MacroAction::SkipPack,
            preview: None,
            discard_info: None,
            item_vocab_id: 0,
            cost: 0,
            joker_delta: [0.0; 8],
            weighted_delta: 0.0,
        });
        return (out, base_ref, 0.0);
    }

    match eng.phase() {
        Phase::PreBlind => {
            let sel_raw = eng.blind_select_action_idx();
            out.push(Candidate {
                action: MacroAction::SelectBlind(sel_raw),
                preview: None,
                discard_info: None,
                item_vocab_id: 0,
                cost: 0,
                joker_delta: [0.0; 8],
                weighted_delta: 0.0,
            });
            // Small (0) and Big (1) blinds can be skipped
            if eng.blind_slot_idx() < 2 {
                let tid = eng.current_tag_id().map(|t| vocab.tag(t)).unwrap_or(0);
                out.push(Candidate {
                    action: MacroAction::SkipBlind,
                    preview: None,
                    discard_info: None,
                    item_vocab_id: tid,
                    cost: 0,
                    joker_delta: [0.0; 8],
                    weighted_delta: 0.0,
                });
            }
            if eng.can_reroll_boss() {
                out.push(Candidate {
                    action: MacroAction::RerollBoss,
                    preview: None,
                    discard_info: None,
                    item_vocab_id: 0,
                    cost: 10,
                    joker_delta: [0.0; 8],
                    weighted_delta: 0.0,
                });
            }
            // P0-4: Vanilla BLIND_SELECT allows using/selling consumables and reordering/selling Jokers!
            for (cslot, c) in eng.consumables().iter().enumerate().take(8) {
                if out.len() >= MAX_CANDS {
                    break;
                }
                if consumable_is_usable_now(eng, &c.consumable_id, &c.set, true) {
                    out.push(Candidate {
                        action: MacroAction::UseConsumable {
                            slot: cslot,
                            target_mask: 0,
                            swap_pair: None,
                        },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: vocab.cons(&c.consumable_id),
                        cost: 0,
                        joker_delta: [0.0; 8],
                        weighted_delta: 0.0,
                    });
                }
            }
            if out.len() < MAX_CANDS {
                if let Some((swaps, gain)) = compute_optimal_joker_reorder(eng, &w) {
                    out.push(Candidate {
                        action: MacroAction::AutoReorder {
                            swaps,
                            log_gain: gain,
                            tag: 0,
                        },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: 0,
                        cost: 0,
                        joker_delta: [0.0; 8],
                        weighted_delta: gain,
                    });
                }
            }
            push_utility_copier_reorders(eng, vocab, true, &mut out);
            for (jslot, j) in eng.jokers().iter().enumerate().take(8) {
                if out.len() >= MAX_CANDS {
                    break;
                }
                if let Some(raw) = eng.sell_joker_raw_action(jslot) {
                    let (delta, wd, vid) = if j.face_down || any_j_fd {
                        ([0.0; 8], 0.0, 0)
                    } else {
                        let d = eng.probe_joker_delta(&base_ref, None, Some(jslot));
                        (d, weighted_dot(&d, &w), vocab.joker(&j.joker_id))
                    };
                    out.push(Candidate {
                        action: MacroAction::SellJoker { slot: jslot, raw },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: vid,
                        cost: -j.sell_value,
                        joker_delta: delta,
                        weighted_delta: wd,
                    });
                }
            }
            for (cslot, c) in eng.consumables().iter().enumerate().take(8) {
                if out.len() >= MAX_CANDS {
                    break;
                }
                out.push(Candidate {
                    action: MacroAction::SellConsumable { slot: cslot },
                    preview: None,
                    discard_info: None,
                    item_vocab_id: vocab.cons(&c.consumable_id),
                    cost: -c.sell_value,
                    joker_delta: [0.0; 8],
                    weighted_delta: 0.0,
                });
            }
        }
        Phase::Blind => {
            let hand = eng.available();
            let n = hand.len().min(16);
            let rem_score = (eng.required_score_f64() - eng.score_f64()).max(0.0);
            let forced_pos = if !eng.boss_blind_disabled()
                && eng.active_boss_effect_pub() == Some(BossEffect::CeruleanBell)
            {
                hand[..n].iter().position(|c| c.forced_selection)
            } else {
                None
            };

            // Enumerate all 1..=5 subsets (for n <= 12, C(12,<=5)=1585; fast! If n > 11, restrict to top 11 cards + forced)
            let mut active_slots: Vec<usize> = (0..n).collect();
            if n > 11 {
                // P1-4: Preserve Flush suit clusters, Pair/Trips/Quads rank clusters, Wee 2s, Baron Ks, STM Qs, and forced card!
                let mut suit_c = [0_u8; 4];
                let mut rank_c = [0_u8; 13];
                for c in &hand[..n] {
                    if !c.face_down && !c.is_stone() {
                        suit_c[c.suit.index()] += 1;
                        rank_c[c.rank.index()] += 1;
                    }
                }
                let has_wee = eng.has_active_joker_pub("j_wee");
                let has_baron = eng.has_active_joker_pub("j_baron");
                let has_stm = eng.has_active_joker_pub("j_shoot_the_moon");
                let mut sc: Vec<(usize, i32)> = (0..n)
                    .map(|i| {
                        let c = &hand[i];
                        if Some(i) == forced_pos {
                            return (i, 1000);
                        }
                        if c.face_down {
                            return (i, -100);
                        }
                        let mut v = if c.is_stone() {
                            10
                        } else {
                            let mut rv = c.rank.index() as i32 * 2;
                            if suit_c[c.suit.index()] >= 4 {
                                rv += 8;
                            }
                            if rank_c[c.rank.index()] >= 2 {
                                rv += 10 * (rank_c[c.rank.index()] as i32 - 1);
                            }
                            let rid = c.rank.vanilla_id();
                            if has_wee && rid == 2 {
                                rv += 20;
                            }
                            if has_baron && rid == 13 {
                                rv += 12;
                            }
                            if has_stm && rid == 12 {
                                rv += 10;
                            }
                            rv
                        };
                        if c.enhancement.is_some() {
                            v += 12;
                        }
                        if c.edition.is_some() {
                            v += 15;
                        }
                        if c.seal.is_some() {
                            v += 14;
                        }
                        (i, v)
                    })
                    .collect();
                sc.sort_by(|a, b| b.1.cmp(&a.1));
                active_slots = sc.into_iter().take(11).map(|x| x.0).collect();
                active_slots.sort_unstable();
            }
            let m = active_slots.len();

            if eng.plays() > 0 && m > 0 {
                let mut all_plays: Vec<PlayPreview> = Vec::with_capacity(256);
                let mut push_mask = |mask: u16| {
                    if let Some(fp) = forced_pos {
                        if (mask & (1_u16 << fp)) == 0 {
                            return;
                        }
                    }
                    let pv = eng.preview_play(mask, true);
                    if pv.legal {
                        all_plays.push(pv);
                    }
                };
                for a in 0..m {
                    let ma = 1_u16 << active_slots[a];
                    push_mask(ma);
                    for b in (a + 1)..m {
                        let mb = ma | (1_u16 << active_slots[b]);
                        push_mask(mb);
                        for c in (b + 1)..m {
                            let mc = mb | (1_u16 << active_slots[c]);
                            push_mask(mc);
                            for d in (c + 1)..m {
                                let md = mc | (1_u16 << active_slots[d]);
                                push_mask(md);
                                for e in (d + 1)..m {
                                    push_mask(md | (1_u16 << active_slots[e]));
                                }
                            }
                        }
                    }
                }

                // Fallback in case every subset got filtered
                if all_plays.is_empty() && n > 0 {
                    let fm = 1_u16 << forced_pos.unwrap_or(0);
                    all_plays.push(eng.preview_play(fm, true));
                }

                // Sort by (det_score, expected_score, -glass_count, gold_held)
                let sort_plays = |plays: &mut Vec<PlayPreview>| {
                    plays.sort_by(|a, b| {
                        b.det_score
                            .partial_cmp(&a.det_score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| {
                                b.expected_score
                                    .partial_cmp(&a.expected_score)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .then_with(|| a.glass_count.cmp(&b.glass_count))
                            .then_with(|| b.gold_held.cmp(&a.gold_held))
                    });
                };
                sort_plays(&mut all_plays);

                // P1-3: Pre-filter visible hand-order optimization for Hanging Chad / Photograph / Glass+Mult / STM+Steel!
                // Re-scores top-24 + best per hand_type BEFORE Top-6 / best_lethal selection so 2x-16x Chad+Photo hands are never missed!
                let mut pre_opt: std::collections::HashMap<u16, (Vec<usize>, u16, PlayPreview)> =
                    std::collections::HashMap::new();
                if auto_hand_order {
                    let order_sensitive = eng.has_active_joker_pub("j_hanging_chad")
                        || eng.has_active_joker_pub("j_photograph")
                        || eng.has_active_joker_pub("j_dusk")
                        || eng.has_active_joker_pub("j_shoot_the_moon")
                        || eng.has_active_joker_pub("j_raised_fist")
                        || eng.has_active_joker_pub("j_baron")
                        || hand.iter().take(n).any(|c| {
                            !c.face_down
                                && (matches!(c.enhancement.as_deref(), Some("m_glass" | "m_steel" | "m_mult"))
                                    || c.edition.as_deref() == Some("e_polychrome"))
                        });
                    if order_sensitive {
                        let mut eval_idxs: Vec<usize> = (0..all_plays.len().min(24)).collect();
                        let mut seen_h = 0_u16;
                        for (idx, pv) in all_plays.iter().enumerate() {
                            let bit = 1_u16 << (pv.hand_idx.min(15));
                            if (seen_h & bit) == 0 {
                                seen_h |= bit;
                                if idx >= 24 {
                                    eval_idxs.push(idx);
                                }
                            }
                        }
                        for idx in eval_idxs {
                            let orig_m = all_plays[idx].slot_mask;
                            if let Some((perm, new_mask, opt_pv)) =
                                eng.compute_best_visible_hand_order_for_play(orig_m)
                            {
                                let mut pv_rank = opt_pv;
                                pv_rank.slot_mask = orig_m; // keep original mask as lookup key for pre_opt
                                all_plays[idx] = pv_rank;
                                pre_opt.insert(orig_m, (perm, new_mask, opt_pv));
                            }
                        }
                        sort_plays(&mut all_plays);
                    }
                }

                best_play_det = all_plays.first().map(|p| p.det_score).unwrap_or(0.0);
                let raw_best_det = best_play_det;
                let mut seen_masks: Vec<u16> = Vec::with_capacity(28);
                let mut add_play = |mut pv: PlayPreview, out: &mut Vec<Candidate>| {
                    let orig_mask = pv.slot_mask;
                    if seen_masks.len() >= 26 || seen_masks.contains(&orig_mask) {
                        return;
                    }
                    seen_masks.push(orig_mask);
                    let hand_perm = if auto_hand_order {
                        if let Some((perm, new_mask, opt_pv)) = pre_opt.get(&orig_mask) {
                            pv = *opt_pv;
                            pv.slot_mask = *new_mask;
                            if pv.det_score > best_play_det {
                                best_play_det = pv.det_score;
                            }
                            Some(perm.clone())
                        } else if let Some((perm, new_mask, opt_pv)) =
                            eng.compute_best_visible_hand_order_for_play(orig_mask)
                        {
                            pv = opt_pv;
                            pv.slot_mask = new_mask;
                            if pv.det_score > best_play_det {
                                best_play_det = pv.det_score;
                            }
                            Some(perm)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    out.push(Candidate {
                        action: MacroAction::Play {
                            mask: pv.slot_mask,
                            hand_perm,
                        },
                        preview: Some(pv),
                        discard_info: None,
                        item_vocab_id: 0,
                        cost: 0,
                        joker_delta: [0.0; 8],
                        weighted_delta: 0.0,
                    });
                };

                // Helper: count visible Blue Seal cards kept in hand (unplayed) for a candidate play mask
                let blue_seal_held_cnt = |mask: u16| -> u8 {
                    let mut cnt = 0_u8;
                    for (ci, c) in hand.iter().enumerate().take(n) {
                        if (mask & (1_u16 << ci)) == 0
                            && !c.face_down
                            && !c.debuffed
                            && c.seal.as_deref() == Some("Blue")
                        {
                            cnt += 1;
                        }
                    }
                    cnt
                };
                let top_blue = blue_seal_held_cnt(all_plays[0].slot_mask);
                // Best 5-card kicker-dig variant matching top play's det_score without tossing Blue Seal / Steel / Gold!
                if n >= 5 && eng.plays() > 1 && raw_best_det > 0.0 && raw_best_det < rem_score {
                    if let Some(dig_top) = all_plays
                        .iter()
                        .filter(|p| {
                            p.num_cards == 5
                                && p.det_score >= raw_best_det * 0.999
                                && p.gold_held == all_plays[0].gold_held
                                && p.steel_held == all_plays[0].steel_held
                                && blue_seal_held_cnt(p.slot_mask) >= top_blue
                        })
                        .min_by_key(|p| p.glass_count)
                    {
                        add_play(*dig_top, &mut out);
                    }
                }
                // Dedicated highest-scoring play preserving ALL visible Blue Seal cards in hand
                if hand.iter().take(n).any(|c| !c.face_down && !c.debuffed && c.seal.as_deref() == Some("Blue")) {
                    if let Some(keep_bs) = all_plays
                        .iter()
                        .max_by(|a, b| {
                            blue_seal_held_cnt(a.slot_mask)
                                .cmp(&blue_seal_held_cnt(b.slot_mask))
                                .then_with(|| a.det_score.partial_cmp(&b.det_score).unwrap_or(std::cmp::Ordering::Equal))
                        })
                    {
                        add_play(*keep_bs, &mut out);
                    }
                }
                // Top 6 by det_score (prefer 5-card when tied without Half Joker / Tooth)
                for pv in all_plays.iter().take(6) {
                    add_play(*pv, &mut out);
                }
                // Best lethal play conserving Glass & keeping Blue Seal / Gold held in hand (lowest overkill >= rem_score)
                if let Some(best_lethal) = all_plays
                    .iter()
                    .filter(|p| p.det_score >= rem_score && rem_score > 0.0)
                    .min_by(|a, b| {
                        a.glass_count
                            .cmp(&b.glass_count)
                            .then_with(|| blue_seal_held_cnt(b.slot_mask).cmp(&blue_seal_held_cnt(a.slot_mask)))
                            .then_with(|| b.gold_held.cmp(&a.gold_held))
                            .then_with(|| {
                                b.expected_money
                                    .partial_cmp(&a.expected_money)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .then_with(|| {
                                a.det_score
                                    .partial_cmp(&b.det_score)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                    })
                {
                    add_play(*best_lethal, &mut out);
                }
                // Deliberate non-lethal scaling/farming hand when plays >= 2 (farm Green/Bus/Square/Supernova/Trousers/Space/econ!)
                let has_farm_joker = !any_j_fd
                    && eng.plays() >= 2
                    && rem_score > 0.0
                    && raw_best_det >= rem_score * 0.25
                    && eng.jokers().iter().any(|j| {
                        !j.debuffed
                            && matches!(
                                j.joker_id.as_str(),
                                "j_green_joker"
                                    | "j_ride_the_bus"
                                    | "j_square"
                                    | "j_supernova"
                                    | "j_trousers"
                                    | "j_runner"
                                    | "j_wee"
                                    | "j_card_sharp"
                                    | "j_space"
                                    | "j_hiker"
                                    | "j_vagabond"
                                    | "j_reserved_parking"
                                    | "j_ticket"
                                    | "j_business"
                                    | "j_midas_mask"
                                    | "j_obelisk"
                            )
                    });
                if has_farm_joker {
                    let want_no_face = eng.has_active_joker_pub("j_ride_the_bus");
                    let want_four = eng.has_active_joker_pub("j_square");
                    let has_obelisk = eng.has_active_joker_pub("j_obelisk");
                    let want_mp = eng.has_active_joker_pub("j_supernova") || eng.has_active_joker_pub("j_card_sharp");
                    let want_tp = eng.has_active_joker_pub("j_trousers");
                    let want_st = eng.has_active_joker_pub("j_runner");
                    let want_wee = eng.has_active_joker_pub("j_wee");
                    let mp_idx = eng.live_most_played_hand_idx() as u8;
                    let has_two = |mask: u16| -> u8 {
                        (0..n).filter(|&ci| (mask & (1_u16 << ci)) != 0 && !hand[ci].face_down && !hand[ci].is_stone() && hand[ci].rank.vanilla_id() == 2).count() as u8
                    };
                    if let Some(farm_pv) = all_plays
                        .iter()
                        .filter(|p| {
                            p.det_score < rem_score
                                && p.glass_count == 0
                                && (!has_obelisk || !eng.would_reset_obelisk(p.hand_idx as usize))
                        })
                        .max_by(|a, b| {
                            let trig = |p: &PlayPreview| -> i32 {
                                let mut t = 0;
                                if want_no_face && p.face_played == 0 { t += 4; }
                                if want_four && p.num_cards == 4 { t += 4; }
                                if want_mp && !has_obelisk && p.hand_idx == mp_idx { t += 4; }
                                if want_tp && matches!(p.hand_idx, 2 | 6) { t += 4; }
                                if want_st && matches!(p.hand_idx, 4 | 8) { t += 4; }
                                if want_wee { t += (has_two(p.slot_mask) as i32) * 3; }
                                t
                            };
                            trig(a)
                                .cmp(&trig(b))
                                .then_with(|| blue_seal_held_cnt(a.slot_mask).cmp(&blue_seal_held_cnt(b.slot_mask)))
                                .then_with(|| (a.steel_held + a.gold_held).cmp(&(b.steel_held + b.gold_held)))
                                .then_with(|| {
                                    a.expected_money
                                        .partial_cmp(&b.expected_money)
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .then_with(|| {
                                    // Prefer lowest non-lethal score so we leave room for another farm hand!
                                    b.det_score
                                        .partial_cmp(&a.det_score)
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                })
                        })
                    {
                        add_play(*farm_pv, &mut out);
                    }
                }
                // Best by expected_score (Lucky/Bloodstone/Misprint)
                if let Some(best_exp) = all_plays.iter().max_by(|a, b| {
                    a.expected_score
                        .partial_cmp(&b.expected_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                }) {
                    add_play(*best_exp, &mut out);
                }
                // Best by expected_money (To Do List / Rough Gem / Business / Golden Ticket / Lucky / Reserved Parking)
                if let Some(best_mon) = all_plays.iter().filter(|p| p.expected_money > 0.0).max_by(|a, b| {
                    a.expected_money
                        .partial_cmp(&b.expected_money)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| {
                            a.det_score
                                .partial_cmp(&b.det_score)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                }) {
                    add_play(*best_mon, &mut out);
                }
                // Best non-Glass play
                if let Some(safe) = all_plays.iter().find(|p| p.glass_count == 0 && p.det_score > 0.0) {
                    add_play(*safe, &mut out);
                }
                // Best non-face play (for Ride the Bus!)
                if eng.has_active_joker_pub("j_ride_the_bus") {
                    if let Some(nf) = all_plays.iter().find(|p| p.face_played == 0 && p.det_score > 0.0) {
                        add_play(*nf, &mut out);
                    }
                }
                // Best 4-card play (for Square Joker!)
                if eng.has_active_joker_pub("j_square") {
                    if let Some(sq) = all_plays.iter().find(|p| p.num_cards == 4) {
                        add_play(*sq, &mut out);
                    }
                }
                // Best single-6 play on first hand (for Sixth Sense! Pick LEAST valuable 6, never destroy Polychrome/Red Seal 6!)
                if eng.has_active_joker_pub("j_sixth_sense") && eng.hands_played_this_round() == 0 {
                    let (ms, _, _) = eng.master_deck_summary();
                    let ds = ms.iter().enumerate().max_by_key(|&(_, &c)| c).map(|(i, _)| i).unwrap_or(0);
                    if let Some(s6) = (0..n)
                        .filter(|&i| {
                            !hand[i].face_down
                                && !hand[i].is_stone()
                                && hand[i].rank.vanilla_id() == 6
                                && forced_pos.map(|fp| fp == i).unwrap_or(true)
                        })
                        .min_by(|&a, &b| {
                            card_clone_score(&hand[a], ds, eng)
                                .partial_cmp(&card_clone_score(&hand[b], ds, eng))
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                    {
                        add_play(eng.preview_play(1_u16 << s6, true), &mut out);
                    }
                }
                // Best single card for DNA on first hand!
                if eng.has_active_joker_pub("j_dna") && eng.hands_played_this_round() == 0 {
                    let (ms, _, _) = eng.master_deck_summary();
                    let ds = ms.iter().enumerate().max_by_key(|&(_, &c)| c).map(|(i, _)| i).unwrap_or(0);
                    if let Some(best_s) = (0..n)
                        .filter(|&i| forced_pos.map(|fp| fp == i).unwrap_or(true))
                        .max_by(|&a, &b| {
                            card_clone_score(&hand[a], ds, eng)
                                .partial_cmp(&card_clone_score(&hand[b], ds, eng))
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                    {
                        add_play(eng.preview_play(1_u16 << best_s, true), &mut out);
                    }
                }
                // P1-6: 1-card dig play on The Serpent (playing 1 junk card draws 3 cards -> net +2 hand size!)
                if !eng.boss_blind_disabled()
                    && eng.active_boss_effect_pub() == Some(BossEffect::TheSerpent)
                    && eng.plays() > 1
                {
                    if let Some(low1) = (0..n)
                        .filter(|&i| forced_pos.map(|fp| fp == i).unwrap_or(true))
                        .min_by_key(|&i| {
                            let c = &hand[i];
                            if c.face_down { -10 } else {
                                let gem = matches!(c.enhancement.as_deref(), Some("m_steel" | "m_gold")) || c.seal.as_deref() == Some("Blue");
                                (if gem { 100 } else { 0 }) + c.rank.index() as i32
                            }
                        })
                    {
                        let pv = eng.preview_play(1_u16 << low1, true);
                        if pv.legal {
                            add_play(pv, &mut out);
                        }
                    }
                }
                // Best per distinct hand_type (helps Obelisk, To Do List, scaling Spare Trousers / Runner / Supernova!)
                let mut seen_ht = 0_u16;
                for pv in &all_plays {
                    let bit = 1_u16 << (pv.hand_idx.min(15));
                    if (seen_ht & bit) == 0 {
                        seen_ht |= bit;
                        add_play(*pv, &mut out);
                    }
                }
                // 5-card junk dig play (when out of discards or digging for Flush/Full House!)
                if n >= 5 {
                    let mut lowest: Vec<usize> = (0..n).collect();
                    lowest.sort_by_key(|&i| {
                        let c = &hand[i];
                        if Some(i) == forced_pos {
                            -1000
                        } else if c.face_down {
                            -50
                        } else {
                            c.rank.index() as i32
                                + if matches!(c.enhancement.as_deref(), Some("m_steel") | Some("m_gold"))
                                    || c.seal.as_deref() == Some("Blue")
                                {
                                    50
                                } else {
                                    0
                                }
                        }
                    });
                    let mut dm = 0_u16;
                    for &i in lowest.iter().take(5) {
                        dm |= 1_u16 << i;
                    }
                    let pv = eng.preview_play(dm, true);
                    if pv.legal {
                        add_play(pv, &mut out);
                    }
                }
                // Best 5-card flush-dig (dump off-suit cards) when plays > 1
                if n >= 5 && eng.plays() > 1 {
                    let mut sc = [0_u8; 4];
                    for c in &hand[..n] {
                        if !c.face_down && !c.is_stone() {
                            sc[c.suit.index()] += 1;
                        }
                    }
                    if let Some((best_s, &cnt)) = sc.iter().enumerate().max_by_key(|&(_, &c)| c) {
                        if cnt >= 3 && cnt < 5 {
                            let mut off: Vec<usize> = (0..n)
                                .filter(|&i| hand[i].face_down || hand[i].is_stone() || hand[i].suit.index() != best_s)
                                .collect();
                            // v4.1: sort forced card first and push Blue Seal / Steel / Gold hold-gems to the back so flush-dig never dumps them unnecessarily.
                            off.sort_by_key(|&i| {
                                if Some(i) == forced_pos {
                                    -1000
                                } else if hand[i].face_down {
                                    -50
                                } else {
                                    let c = &hand[i];
                                    let gem = matches!(c.enhancement.as_deref(), Some("m_steel" | "m_gold"))
                                        || c.seal.as_deref() == Some("Blue");
                                    (if gem { 100 } else { 0 }) + c.rank.index() as i32
                                }
                            });
                            if let Some(fp) = forced_pos {
                                if !off.contains(&fp) {
                                    off.insert(0, fp);
                                }
                            }
                            off.truncate(5);
                            if !off.is_empty() {
                                let mut dm = 0_u16;
                                for &i in &off {
                                    dm |= 1_u16 << i;
                                }
                                let pv = eng.preview_play(dm, true);
                                if pv.legal {
                                    add_play(pv, &mut out);
                                }
                            }
                        }
                    }
                }
            }

            // Smart Discard candidates (up to 18 deduplicated subsets)
            if eng.discards() > 0 && n > 0 {
                let (rem_suits, rem_ranks, rem_tot_u8) = eng.remaining_deck_histogram();
                let rem_tot = rem_tot_u8 as u32;
                let mut disc_masks: Vec<u16> = Vec::with_capacity(18);
                let mut add_disc = |mut mask: u16| {
                    if let Some(fp) = forced_pos {
                        if mask != 0 && (mask & (1_u16 << fp)) == 0 {
                            if mask.count_ones() >= 5 {
                                let drop_b = 15 - mask.leading_zeros();
                                mask &= !(1_u16 << drop_b);
                            }
                            mask |= 1_u16 << fp;
                        }
                    }
                    let cnt = mask.count_ones();
                    if cnt == 0 || cnt > 5 || disc_masks.len() >= 18 || disc_masks.contains(&mask) {
                        return;
                    }
                    disc_masks.push(mask);
                };

                let is_hold_gem = |c: &CardInstance| -> bool {
                    !c.face_down
                        && (matches!(c.enhancement.as_deref(), Some("m_steel" | "m_gold" | "m_glass"))
                            || matches!(c.seal.as_deref(), Some("Blue" | "Red"))
                            || c.edition.as_deref() == Some("e_polychrome")
                            || (eng.has_active_joker_pub("j_baron")
                                && !c.is_stone()
                                && c.rank.vanilla_id() == 13)
                            || (eng.has_active_joker_pub("j_shoot_the_moon")
                                && !c.is_stone()
                                && c.rank.vanilla_id() == 12)
                            || (eng.has_active_joker_pub("j_wee")
                                && !c.is_stone()
                                && c.rank.vanilla_id() == 2))
                };
                let make_keep_mask = |keep: &[bool]| -> u16 {
                    let mut cands: Vec<usize> = (0..n)
                        .filter(|&i| !keep[i] || Some(i) == forced_pos)
                        .collect();
                    // Prefer discarding forced card (Cerulean Bell), visible purple seals, debuffed, non-gems, low ranks first
                    // NEVER inspect rank/seal/debuff of `face_down` cards!
                    cands.sort_by_key(|&i| {
                        if Some(i) == forced_pos {
                            return -1000;
                        }
                        let c = &hand[i];
                        if c.face_down {
                            return -10;
                        }
                        let mut k = if c.is_stone() { 4 } else { c.rank.index() as i32 };
                        if c.seal.as_deref() == Some("Purple") {
                            k -= 40;
                        }
                        if c.debuffed {
                            k -= 20;
                        }
                        if is_hold_gem(c) {
                            k += 60;
                        }
                        k
                    });
                    let mut mask = 0_u16;
                    for &i in cands.iter().take(5) {
                        mask |= 1_u16 << i;
                    }
                    mask
                };

                // (a) Keep each suit with >= 2 cards in hand (chase Flush!)
                let smeared = eng.has_active_joker_pub("j_smeared");
                for si in 0..4 {
                    let mut keep = vec![false; n];
                    let mut cnt = 0;
                    for i in 0..n {
                        let c = &hand[i];
                        if !c.face_down && !c.is_stone() {
                            let ok = c.suit.index() == si
                                || (smeared
                                    && matches!(
                                        (c.suit.index(), si),
                                        (0, 3) | (3, 0) | (1, 2) | (2, 1)
                                    ))
                                || c.is_wild();
                            if ok {
                                keep[i] = true;
                                cnt += 1;
                            }
                        }
                    }
                    if cnt >= 2 {
                        add_disc(make_keep_mask(&keep));
                    }
                }
                // (b) Keep paired/trips/quads (chase Full House / 4oak / 3oak / Two Pair)
                let mut rcnt = [0_u8; 13];
                for c in &hand[..n] {
                    if !c.face_down && !c.is_stone() {
                        rcnt[c.rank.index()] += 1;
                    }
                }
                {
                    let keep: Vec<bool> = (0..n)
                        .map(|i| !hand[i].face_down && !hand[i].is_stone() && rcnt[hand[i].rank.index()] >= 2)
                        .collect();
                    if keep.iter().any(|&k| k) {
                        add_disc(make_keep_mask(&keep));
                    }
                }
                // Keep ONLY highest multiplicity rank (chase 4oak/3oak)
                if let Some((top_r, &cnt)) = rcnt
                    .iter()
                    .enumerate()
                    .max_by_key(|&(ri, &c)| (c, ri))
                {
                    if cnt >= 2 {
                        let keep: Vec<bool> = (0..n)
                            .map(|i| !hand[i].face_down && !hand[i].is_stone() && hand[i].rank.index() == top_r)
                            .collect();
                        add_disc(make_keep_mask(&keep));
                    }
                }
                // (c) Keep best straight window (supports Shortcut gaps & Four Fingers 4-card straights!)
                let has_shortcut = eng.has_active_joker_pub("j_shortcut");
                let has_four_fingers = eng.has_active_joker_pub("j_four_fingers");
                let win_span: usize = if has_shortcut { 7 } else { 5 };
                let min_hits: u8 = if has_four_fingers { 2 } else { 2 };
                let mut best_win_start = None;
                let mut best_win_hits = min_hits;
                let max_start = 13usize.saturating_sub(win_span) + 1;
                for start in (0..=max_start).rev() {
                    let mut hits = 0_u8;
                    for off in 0..win_span {
                        let ri = if start == 0 && off == 0 {
                            12
                        } else if start == 0 {
                            off - 1
                        } else {
                            start - 1 + off
                        };
                        if ri < 13 && rcnt[ri] > 0 {
                            hits += 1;
                        }
                    }
                    if hits > best_win_hits {
                        best_win_hits = hits;
                        best_win_start = Some(start);
                    }
                }
                if let Some(start) = best_win_start {
                    let mut used_r = [false; 13];
                    let mut keep = vec![false; n];
                    for i in 0..n {
                        if hand[i].face_down || hand[i].is_stone() {
                            continue;
                        }
                        let ri = hand[i].rank.index();
                        let in_win = (0..win_span).any(|off| {
                            let wri = if start == 0 && off == 0 {
                                12
                            } else if start == 0 {
                                off - 1
                            } else {
                                start - 1 + off
                            };
                            wri == ri
                        });
                        if in_win && !used_r[ri] {
                            keep[i] = true;
                            used_r[ri] = true;
                        }
                    }
                    add_disc(make_keep_mask(&keep));
                }
                // (c2) Blackboard discard: dump Hearts/Diamonds so remaining hand is pure Spades/Clubs (3x Mult!)
                if eng.has_active_joker_pub("j_blackboard") {
                    let mut dm = 0_u16;
                    let mut k = 0;
                    for i in 0..n {
                        if !hand[i].face_down
                            && !hand[i].is_stone()
                            && matches!(hand[i].suit, Suit::Hearts | Suit::Diamonds)
                            && !hand[i].is_wild()
                            && k < 5
                        {
                            dm |= 1_u16 << i;
                            k += 1;
                        }
                    }
                    add_disc(dm);
                }
                // (d) Discard all debuffed / face-down cards (up to 5)
                {
                    let mut dm = 0_u16;
                    let mut k = 0;
                    for i in 0..n {
                        if (hand[i].debuffed || hand[i].face_down) && k < 5 {
                            dm |= 1_u16 << i;
                            k += 1;
                        }
                    }
                    add_disc(dm);
                }
                // Helper: pad trigger discards up to 5 with lowest-value non-gem junk for free digging
                let pad_disc_junk = |mut dm: u16| -> u16 {
                    let mut cnt = dm.count_ones() as usize;
                    if cnt >= 5 || cnt == 0 {
                        return dm;
                    }
                    let mut fillers: Vec<usize> = (0..n)
                        .filter(|&i| (dm & (1_u16 << i)) == 0 && !is_hold_gem(&hand[i]) && hand[i].seal.as_deref() != Some("Purple"))
                        .collect();
                    fillers.sort_by_key(|&i| if hand[i].face_down { -10 } else { hand[i].rank.index() as i32 });
                    for i in fillers {
                        if cnt >= 5 {
                            break;
                        }
                        dm |= 1_u16 << i;
                        cnt += 1;
                    }
                    dm
                };
                // (e) Discard Purple Seal cards (both bare and padded to 5 with low junk for extra dig)
                {
                    let mut ps: Vec<usize> = (0..n)
                        .filter(|&i| !hand[i].face_down && hand[i].seal.as_deref() == Some("Purple"))
                        .collect();
                    if !ps.is_empty() {
                        ps.truncate(5);
                        let mut dm = 0_u16;
                        for &i in &ps {
                            dm |= 1_u16 << i;
                        }
                        add_disc(pad_disc_junk(dm));
                        add_disc(dm);
                    }
                }
                // (e2) Burnt Joker first-discard targeting: upgrade Pair / Two Pair / 3oaK / 4oaK / Full House / Straight / Flush / High Card!
                if eng.has_active_joker_pub("j_burnt") && eng.discards_used_this_round() == 0 {
                    let mut by_rank: [Vec<usize>; 13] = std::array::from_fn(|_| Vec::new());
                    let mut by_suit: [Vec<usize>; 4] = std::array::from_fn(|_| Vec::new());
                    for i in 0..n {
                        let c = &hand[i];
                        if !c.face_down && !c.is_stone() {
                            by_rank[c.rank.index().min(12)].push(i);
                            if smeared {
                                let si = c.suit.index();
                                by_suit[si].push(i);
                                let mate = match si { 0 => 3, 3 => 0, 1 => 2, _ => 1 };
                                by_suit[mate].push(i);
                            } else if c.is_wild() {
                                for s_v in &mut by_suit {
                                    s_v.push(i);
                                }
                            } else {
                                by_suit[c.suit.index().min(3)].push(i);
                            }
                        }
                    }
                    for v in &mut by_rank {
                        v.sort_by_key(|&i| (is_hold_gem(&hand[i]) as i32) * 100);
                    }
                    let mut pairs: Vec<(usize, [usize; 2])> = Vec::new();
                    let mut trips: Option<(usize, [usize; 3])> = None;
                    let mut quads: Option<[usize; 4]> = None;
                    for ri in 0..13 {
                        if by_rank[ri].len() >= 2 {
                            pairs.push((ri, [by_rank[ri][0], by_rank[ri][1]]));
                        }
                        if trips.is_none() && by_rank[ri].len() >= 3 {
                            trips = Some((ri, [by_rank[ri][0], by_rank[ri][1], by_rank[ri][2]]));
                        }
                        if quads.is_none() && by_rank[ri].len() >= 4 {
                            quads = Some([by_rank[ri][0], by_rank[ri][1], by_rank[ri][2], by_rank[ri][3]]);
                        }
                    }
                    pairs.sort_by_key(|&(ri, [a, b])| ((is_hold_gem(&hand[a]) as i32 + is_hold_gem(&hand[b]) as i32) * 100) + ri as i32);
                    if let Some(&(_, [a, b])) = pairs.first() {
                        add_disc((1_u16 << a) | (1_u16 << b));
                    }
                    if pairs.len() >= 2 {
                        let [a, b] = pairs[0].1;
                        let [c, d] = pairs[1].1;
                        add_disc((1_u16 << a) | (1_u16 << b) | (1_u16 << c) | (1_u16 << d));
                    }
                    if let Some((tri_r, [a, b, c])) = trips {
                        add_disc((1_u16 << a) | (1_u16 << b) | (1_u16 << c));
                        if let Some(&(_, [d, e])) = pairs.iter().find(|&&(pr, _)| pr != tri_r) {
                            add_disc((1_u16 << a) | (1_u16 << b) | (1_u16 << c) | (1_u16 << d) | (1_u16 << e));
                        }
                    }
                    if let Some([a, b, c, d]) = quads {
                        add_disc((1_u16 << a) | (1_u16 << b) | (1_u16 << c) | (1_u16 << d));
                    }
                    let fl_need = if has_four_fingers { 4 } else { 5 };
                    if let Some(sv) = by_suit.iter().find(|v| v.len() >= fl_need) {
                        let mut dm = 0_u16;
                        for &i in sv.iter().take(fl_need) {
                            dm |= 1_u16 << i;
                        }
                        add_disc(dm);
                    }
                    // Straight discard for Burnt Joker (5 consecutive ranks, or 4 with Four Fingers)
                    let st_need = if has_four_fingers { 4_usize } else { 5_usize };
                    'st_burnt: for start in 0..=(13 - st_need + 1) {
                        let mut dm = 0_u16;
                        let mut ok = true;
                        for off in 0..st_need {
                            let ri = if start == 0 && off == 0 { 12 } else if start == 0 { off - 1 } else { start - 1 + off };
                            if let Some(&slot_i) = by_rank.get(ri).and_then(|v| v.first()) {
                                dm |= 1_u16 << slot_i;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            add_disc(dm);
                            break 'st_burnt;
                        }
                    }
                }
                // (f) Discard Mail-In Rebate / Castle / Hit the Road / Faceless triggers (BOTH bare & padded to 5!)
                if eng.has_active_joker_pub("j_mail") {
                    let mr = eng.mail_rank_idx() as usize;
                    let mut dm = 0_u16;
                    let mut k = 0;
                    for i in 0..n {
                        if !hand[i].face_down && !hand[i].is_stone() && hand[i].rank.index() == mr && k < 5 {
                            dm |= 1_u16 << i;
                            k += 1;
                        }
                    }
                    add_disc(pad_disc_junk(dm));
                    add_disc(dm); // bare (preserves made hands & Serpent hand growth!)
                }
                if eng.has_active_joker_pub("j_castle") {
                    let cs = eng.castle_suit_idx() as usize;
                    let mut dm = 0_u16;
                    let mut k = 0;
                    for i in 0..n {
                        if !hand[i].face_down && !hand[i].is_stone() && k < 5 {
                            let si = hand[i].suit.index();
                            let hit = si == cs
                                || hand[i].is_wild()
                                || (smeared && matches!((si, cs), (0, 3) | (3, 0) | (1, 2) | (2, 1)));
                            if hit {
                                dm |= 1_u16 << i;
                                k += 1;
                            }
                        }
                    }
                    add_disc(pad_disc_junk(dm));
                    add_disc(dm);
                }
                if eng.has_active_joker_pub("j_hit_the_road") {
                    let mut dm = 0_u16;
                    let mut k = 0;
                    for i in 0..n {
                        if !hand[i].face_down && !hand[i].is_stone() && hand[i].rank.vanilla_id() == 11 && k < 5 {
                            dm |= 1_u16 << i;
                            k += 1;
                        }
                    }
                    add_disc(pad_disc_junk(dm));
                    add_disc(dm);
                }
                if eng.has_active_joker_pub("j_faceless") {
                    let pareidolia = eng.has_active_joker_pub("j_pareidolia");
                    let faces: Vec<usize> = (0..n)
                        .filter(|&i| {
                            !hand[i].face_down && hand[i].is_face_with_pareidolia(pareidolia, false)
                        })
                        .collect();
                    if faces.len() >= 3 {
                        let mut dm = 0_u16;
                        for &i in faces.iter().take(5) {
                            dm |= 1_u16 << i;
                        }
                        add_disc(dm);
                    }
                }
                // (g) Discard 5 lowest non-gem cards, 3 lowest, and 1 lowest (great for Trading Card!)
                let mut low: Vec<usize> = (0..n).collect();
                low.sort_by_key(|&i| {
                    let c = &hand[i];
                    (is_hold_gem(c) as i32) * 100
                        + if c.face_down { -10 } else { c.rank.index() as i32 }
                });
                for take_k in [5_usize, 3, 1] {
                    if n >= take_k {
                        let mut dm = 0_u16;
                        for &i in low.iter().take(take_k) {
                            dm |= 1_u16 << i;
                        }
                        add_disc(dm);
                    }
                }
                // (h) Keep highest visible cards (e.g. A/K/Q + hold gems; NEVER peek at face_down!)
                if n >= 4 {
                    let keep: Vec<bool> = (0..n)
                        .map(|i| {
                            is_hold_gem(&hand[i])
                                || (!hand[i].face_down
                                    && !hand[i].is_stone()
                                    && hand[i].rank.vanilla_id() >= 12)
                        })
                        .collect();
                    add_disc(make_keep_mask(&keep));
                }

                for mask in disc_masks {
                    let dinfo = eval_discard_info(eng, mask, &rem_suits, &rem_ranks, rem_tot);
                    out.push(Candidate {
                        action: MacroAction::Discard { mask },
                        preview: None,
                        discard_info: Some(dinfo),
                        item_vocab_id: 0,
                        cost: 0,
                        joker_delta: [0.0; 8],
                        weighted_delta: 0.0,
                    });
                }
            }

            // Held consumables usable in Blind (`0..8`)
            for (slot, cons) in eng.consumables().iter().enumerate().take(8) {
                if out.len() >= MAX_CANDS {
                    break;
                }
                if consumable_is_usable_now(eng, &cons.consumable_id, &cons.set, true) {
                    if let Some((tmask, swap_pair)) =
                        smart_consumable_target_mask(eng, &cons.consumable_id, auto_hand_order)
                    {
                        out.push(Candidate {
                            action: MacroAction::UseConsumable {
                                slot,
                                target_mask: tmask,
                                swap_pair,
                            },
                            preview: None,
                            discard_info: None,
                            item_vocab_id: vocab.cons(&cons.consumable_id),
                            cost: 0,
                            joker_delta: [0.0; 8],
                            weighted_delta: 0.0,
                        });
                    }
                }
            }

            // P0-5: Sell held consumables during Blind (`0..8`) to free slots for Blue/Purple Seal, Vagabond, 8 Ball, Sixth Sense, Campfire!
            for (slot, cons) in eng.consumables().iter().enumerate().take(8) {
                if out.len() >= MAX_CANDS {
                    break;
                }
                out.push(Candidate {
                    action: MacroAction::SellConsumable { slot },
                    preview: None,
                    discard_info: None,
                    item_vocab_id: vocab.cons(&cons.consumable_id),
                    cost: -cons.sell_value,
                    joker_delta: [0.0; 8],
                    weighted_delta: 0.0,
                });
            }

            // P0-8: Optimal joker reorder macro anytime in Blind (handles mid-Blind spawns, Crimson Heart debuffs, and BP/BS!)
            let has_visible_copier = !any_j_fd
                && eng.jokers().iter().any(|j| {
                    !j.debuffed && matches!(j.joker_id.as_str(), "j_blueprint" | "j_brainstorm")
                });
            if out.len() < MAX_CANDS && !any_j_fd && eng.jokers().len() >= 2 {
                if let Some((swaps, gain)) = compute_optimal_joker_reorder(eng, &w) {
                    out.push(Candidate {
                        action: MacroAction::AutoReorder {
                            swaps,
                            log_gain: gain,
                            tag: 0,
                        },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: 0,
                        cost: 0,
                        joker_delta: [0.0; 8],
                        weighted_delta: gain,
                    });
                }
            }
            if has_visible_copier {
                push_utility_copier_reorders(eng, vocab, false, &mut out);
            }

            // P0-6: Unlock selling ANY non-eternal Joker during Blind (Pareidolia vs The Plant, Gold Stake Rentals,
            // Stuntman/Merry Andy immediate draw, Campfire/Stencil/Bull/Bootstraps, Luchador, Verdant Leaf, Cola, Invisible!)
            // Amber Acorn anti-leak: NEVER inspect `j.joker_id` on a `face_down` Joker!
            for (slot, j) in eng.jokers().iter().enumerate().take(8) {
                if out.len() >= MAX_CANDS {
                    break;
                }
                if let Some(raw) = eng.sell_joker_raw_action(slot) {
                    let (delta, wd, vid) = if j.face_down || any_j_fd {
                        ([0.0; 8], 0.0, 0)
                    } else {
                        let d = eng.probe_joker_delta(&base_ref, None, Some(slot));
                        (d, weighted_dot(&d, &w), vocab.joker(&j.joker_id))
                    };
                    out.push(Candidate {
                        action: MacroAction::SellJoker { slot, raw },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: vid,
                        cost: -j.sell_value,
                        joker_delta: delta,
                        weighted_delta: wd,
                    });
                }
            }
        }
        Phase::Shop => {
            let money = eng.money();
            let floor = eng.bankrupt_floor();

            // Always allow leaving shop
            out.push(Candidate {
                action: MacroAction::NextRound,
                preview: None,
                discard_info: None,
                item_vocab_id: 0,
                cost: 0,
                joker_delta: [0.0; 8],
                weighted_delta: 0.0,
            });

            // Reroll shop ($0 free rerolls always allowed even if money < bankrupt_floor!)
            let rcost = eng.shop_current_reroll_cost();
            if eng.can_afford_pub(rcost) {
                out.push(Candidate {
                    action: MacroAction::RerollShop,
                    preview: None,
                    discard_info: None,
                    item_vocab_id: 0,
                    cost: rcost,
                    joker_delta: [0.0; 8],
                    weighted_delta: 0.0,
                });
            }

            // Main shop cards (`14 + sc.slot`)
            for sc in eng.shop_cards() {
                if out.len() >= MAX_CANDS || sc.slot >= 10 {
                    break;
                }
                let cost = sc.buy_cost();
                if !eng.can_afford_pub(cost) {
                    continue;
                }
                match &sc.item {
                    ShopItemKind::Joker(j) => {
                        if eng.can_fit_joker_pub(j.edition.as_deref()) {
                            let delta = eng.probe_joker_delta(&base_ref, Some(j), None);
                            let wd = weighted_dot(&delta, &w);
                            out.push(Candidate {
                                action: MacroAction::BuyShopCard { slot: sc.slot },
                                preview: None,
                                discard_info: None,
                                item_vocab_id: vocab.joker(&j.joker_id),
                                cost,
                                joker_delta: delta,
                                weighted_delta: wd,
                            });
                        }
                    }
                    ShopItemKind::Consumable(c) => {
                        if eng.can_fit_consumable_pub(c.edition.as_deref()) {
                            out.push(Candidate {
                                action: MacroAction::BuyShopCard { slot: sc.slot },
                                preview: None,
                                discard_info: None,
                                item_vocab_id: vocab.cons(&c.consumable_id),
                                cost,
                                joker_delta: [0.0; 8],
                                weighted_delta: 0.0,
                            });
                        }
                        // P0-1: Vanilla Shop `Buy & Use` (`86 + slot`), works even at 2/2 full consumable slots!
                        if out.len() < MAX_CANDS && eng.can_buy_and_use_shop_consumable(sc) {
                            out.push(Candidate {
                                action: MacroAction::BuyAndUseShopCard { slot: sc.slot },
                                preview: None,
                                discard_info: None,
                                item_vocab_id: vocab.cons(&c.consumable_id),
                                cost,
                                joker_delta: [0.0; 8],
                                weighted_delta: 0.0,
                            });
                        }
                    }
                    ShopItemKind::PlayingCard { .. } => {
                        out.push(Candidate {
                            action: MacroAction::BuyShopCard { slot: sc.slot },
                            preview: None,
                            discard_info: None,
                            item_vocab_id: 0,
                            cost,
                            joker_delta: [0.0; 8],
                            weighted_delta: 0.0,
                        });
                    }
                }
            }

            // Vouchers (`28`, `66`)
            for (idx, v) in eng.shop_vouchers().iter().enumerate().take(2) {
                if out.len() >= MAX_CANDS {
                    break;
                }
                if eng.can_afford_pub(v.cost) {
                    out.push(Candidate {
                        action: MacroAction::BuyVoucher { idx },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: vocab.voucher(&v.voucher_id),
                        cost: v.cost,
                        joker_delta: [0.0; 8],
                        weighted_delta: 0.0,
                    });
                }
            }

            // Booster packs (`29`, `30`)
            for (idx, p) in eng.shop_packs().iter().enumerate().take(2) {
                if out.len() >= MAX_CANDS {
                    break;
                }
                if eng.can_afford_pub(p.cost) {
                    out.push(Candidate {
                        action: MacroAction::BuyPack { idx },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: vocab.booster(&p.booster_id),
                        cost: p.cost,
                        joker_delta: [0.0; 8],
                        weighted_delta: 0.0,
                    });
                }
            }

            // Use held consumables usable in Shop (`0..8`)
            for (slot, c) in eng.consumables().iter().enumerate().take(8) {
                if out.len() >= MAX_CANDS {
                    break;
                }
                if consumable_is_usable_now(eng, &c.consumable_id, &c.set, true) {
                    out.push(Candidate {
                        action: MacroAction::UseConsumable {
                            slot,
                            target_mask: 0,
                            swap_pair: None,
                        },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: vocab.cons(&c.consumable_id),
                        cost: 0,
                        joker_delta: [0.0; 8],
                        weighted_delta: 0.0,
                    });
                }
            }

            // Sell held consumables (`0..8`: slots 0..1 -> raw 26..=27, slots 2..7 -> raw 96..=101)
            for (slot, c) in eng.consumables().iter().enumerate().take(8) {
                if out.len() >= MAX_CANDS {
                    break;
                }
                out.push(Candidate {
                    action: MacroAction::SellConsumable { slot },
                    preview: None,
                    discard_info: None,
                    item_vocab_id: vocab.cons(&c.consumable_id),
                    cost: -c.sell_value,
                    joker_delta: [0.0; 8],
                    weighted_delta: 0.0,
                });
            }

            // Optimal joker reorder macro + utility Blueprint/Brainstorm targets (Perkeo/Hallucination/Burglar/etc.)
            if out.len() < MAX_CANDS {
                if let Some((swaps, gain)) = compute_optimal_joker_reorder(eng, &w) {
                    out.push(Candidate {
                        action: MacroAction::AutoReorder {
                            swaps,
                            log_gain: gain,
                            tag: 0,
                        },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: 0,
                        cost: 0,
                        joker_delta: [0.0; 8],
                        weighted_delta: gain,
                    });
                }
            }
            push_utility_copier_reorders(eng, vocab, true, &mut out);

            // Sell owned non-eternal Jokers (`80..=84`, `67..=69`)
            for (slot, j) in eng.jokers().iter().enumerate().take(8) {
                if out.len() >= MAX_CANDS {
                    break;
                }
                if let Some(raw) = eng.sell_joker_raw_action(slot) {
                    let delta = eng.probe_joker_delta(&base_ref, None, Some(slot));
                    let wd = weighted_dot(&delta, &w);
                    out.push(Candidate {
                        action: MacroAction::SellJoker { slot, raw },
                        preview: None,
                        discard_info: None,
                        item_vocab_id: vocab.joker(&j.joker_id),
                        cost: -j.sell_value,
                        joker_delta: delta,
                        weighted_delta: wd,
                    });
                }
            }

            // Atomic `ReplaceJoker` (`[sell_raw, 14 + buy_slot]`):
            // (a) When Joker slots are exactly full (direct 1-step swap for any shop Joker);
            // (b) P0-7: ALSO when slots are NOT full if shop Joker is currently UNAFFORDABLE (`!can_afford`)
            //     but selling an owned Joker makes it affordable (so Blueprint/XMult are never invisible!)
            let slots_full = !eng.can_fit_joker_pub(None)
                && !eng.jokers().is_empty()
                && eng.jokers().len() == eng.joker_slot_limit_eff();
            let slots_open_with_jokers =
                eng.can_fit_joker_pub(None) && !eng.jokers().is_empty();
            if slots_full || slots_open_with_jokers {
                let active_cc_cnt = eng
                    .jokers()
                    .iter()
                    .filter(|j| !j.debuffed && j.joker_id == "j_credit_card")
                    .count();
                let mut extra_sell_afford: Vec<Candidate> = Vec::new();
                for sc in eng.shop_cards() {
                    if sc.slot >= 10 {
                        break;
                    }
                    if let ShopItemKind::Joker(ref shop_j) = sc.item {
                        let bcost = sc.buy_cost();
                        let is_neg = shop_j.edition.as_deref() == Some("e_negative");
                        if slots_full {
                            if is_neg && eng.can_afford_pub(bcost) {
                                continue; // already emitted as BuyShopCard!
                            }
                        } else {
                            // Open slots: only emit ReplaceJoker when currently UNAFFORDABLE!
                            if eng.can_afford_pub(bcost) {
                                continue;
                            }
                        }
                        for (jslot, owned_j) in eng.jokers().iter().enumerate().take(8) {
                            if slots_full && out.len() >= MAX_CANDS {
                                break;
                            }
                            if slots_full && !is_neg {
                                // Selling a Negative joker frees 0 slots; ready Invisible duplicates into the freed slot!
                                if owned_j.edition.as_deref() == Some("e_negative")
                                    || (owned_j.joker_id == "j_invisible"
                                        && owned_j.runtime_state.get("invis_rounds").copied().unwrap_or(0.0) >= 2.0
                                        && eng.jokers().len() >= 2)
                                {
                                    continue;
                                }
                            }
                            if let Some(sell_raw) = eng.sell_joker_raw_action(jslot) {
                                let net_cost = bcost - owned_j.sell_value;
                                // Only raise floor if selling the sole active (non-debuffed!) Credit Card!
                                let eff_floor = if !owned_j.debuffed
                                    && owned_j.joker_id == "j_credit_card"
                                    && active_cc_cnt == 1
                                {
                                    floor + 20
                                } else {
                                    floor
                                };
                                if bcost <= 0 || money - net_cost >= eff_floor {
                                    let delta = eng.probe_joker_delta(&base_ref, Some(shop_j), Some(jslot));
                                    let wd = weighted_dot(&delta, &w);
                                    let cand = Candidate {
                                        action: MacroAction::ReplaceJoker {
                                            sell_slot: jslot,
                                            sell_raw,
                                            buy_slot: sc.slot,
                                        },
                                        preview: None,
                                        discard_info: None,
                                        item_vocab_id: vocab.joker(&shop_j.joker_id),
                                        cost: net_cost,
                                        joker_delta: delta,
                                        weighted_delta: wd,
                                    };
                                    if slots_full {
                                        out.push(cand);
                                    } else {
                                        extra_sell_afford.push(cand);
                                    }
                                }
                            }
                        }
                    }
                }
                if !extra_sell_afford.is_empty() {
                    extra_sell_afford.sort_by(|a, b| {
                        b.weighted_delta
                            .partial_cmp(&a.weighted_delta)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    for c in extra_sell_afford.into_iter().take(8) {
                        if out.len() >= MAX_CANDS {
                            break;
                        }
                        out.push(c);
                    }
                }
            }
        }
        Phase::PostBlind | Phase::CashOut | Phase::End => {}
    }

    (out, base_ref, best_play_det)
}
