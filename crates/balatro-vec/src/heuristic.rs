//! Clean, strictly visible-info heuristic baseline policy for White Stake Red Deck.
//! Used both for benchmark evaluation (`eval_baseline`) and optional BC warm-start.

use crate::candidates::{Candidate, MacroAction};
use crate::features::{is_chips_joker, is_econ_joker, is_retrigger_joker, is_scaling_joker, is_xmult_joker};
use balatro_engine::{BossEffect, Engine, JokerInstance, ShopItemKind};

fn joker_archetype_bonus(eng: &Engine, j: &JokerInstance, weighted_delta: f32) -> f32 {
    let id = j.joker_id.as_str();
    let ante = eng.ante();
    let n_econ = eng.jokers().iter().filter(|x| is_econ_joker(&x.joker_id)).count();
    let n_xm = eng.jokers().iter().filter(|x| is_xmult_joker(&x.joker_id)).count();
    let n_chip = eng.jokers().iter().filter(|x| is_chips_joker(&x.joker_id)).count();

    let mut v = weighted_delta * 12.0;

    // Edition intrinsic value
    v += match j.edition.as_deref() {
        Some("e_negative") => 18.0, // free slot!
        Some("e_polychrome") => 14.0,
        Some("e_holo") => 9.0,
        Some("e_foil") => 6.0,
        _ => 0.0,
    };

    // High-impact S/A tier Jokers that static 1-hand probe undervalues (scaling / econ / copy / retrigger)
    v += match id {
        "j_blueprint" | "j_brainstorm" => 26.0,
        "j_triboulet" | "j_yorick" | "j_caino" | "j_perkeo" => 26.0,
        "j_chicot" => 12.0,
        "j_cavendish" => 25.0,
        "j_hologram" | "j_constellation" => if ante <= 6 { 22.0 } else { 10.0 },
        "j_vampire" => if ante <= 5 { 16.0 } else { 6.0 },
        "j_campfire" => if ante >= 4 { 15.0 } else { 9.0 },
        "j_card_sharp" => 19.0,
        "j_acrobat" => 13.0,
        "j_blackboard" => 16.0,
        "j_duo" | "j_trio" | "j_order" | "j_tribe" | "j_family" => 14.0,
        "j_drivers_license" => {
            let (_, _, ex) = eng.master_deck_summary();
            if ex[0] >= 12 { 19.0 } else if ex[0] >= 8 && ante <= 5 { 11.0 } else { 3.0 }
        }
        "j_baseball" => {
            let unc = eng.jokers().iter().filter(|x| x.rarity == 2).count();
            4.0 + (unc as f32) * 8.0
        }
        "j_hanging_chad" => 14.0 + if eng.has_active_joker_pub("j_photograph") { 18.0 } else { 0.0 },
        "j_photograph" => 11.0 + if eng.has_active_joker_pub("j_hanging_chad") { 20.0 } else { 0.0 },
        "j_sock_and_buskin" | "j_hack" | "j_mime" | "j_selzer" | "j_dusk" => 9.0,
        "j_baron" => if ante <= 6 { 12.0 } else { 7.0 },
        "j_ancient" | "j_bloodstone" => 14.0,
        "j_steel_joker" => {
            let (_, _, ex) = eng.master_deck_summary();
            4.0 + (ex[2] as f32) * 3.0
        }
        "j_glass" => {
            let (_, _, ex) = eng.master_deck_summary();
            4.0 + (ex[1] as f32) * 3.5
        }
        "j_lucky_cat" => {
            let (_, _, ex) = eng.master_deck_summary();
            5.0 + (ex[4] as f32) * 3.0
        }
        "j_throwback" => 4.0 + (eng.skipped_blind_count() as f32) * 3.5,
        "j_ramen" => 12.0,
        "j_stencil" => if eng.jokers().len() <= 2 { 14.0 } else { 2.0 },
        "j_obelisk" => if ante <= 4 { 7.0 } else { 3.0 },
        "j_seeing_double" | "j_flower_pot" => 8.0,
        "j_loyalty_card" => 6.0,

        // Elite scaling +Mult
        "j_green_joker" | "j_ride_the_bus" => if ante <= 4 { 15.0 } else { 4.0 },
        "j_supernova" | "j_trousers" | "j_red_card" | "j_flash" | "j_fortune_teller" => {
            if ante <= 5 { 14.0 } else { 5.0 }
        }
        "j_swashbuckler" => {
            let sv: i32 = eng.jokers().iter().map(|x| x.sell_value).sum();
            4.0 + (sv as f32) * 0.5
        }
        "j_bootstraps" => (eng.money().max(0) / 5) as f32 * 1.4,
        "j_gros_michel" => if ante <= 4 { 15.0 } else { 8.0 }, // unlocks Cavendish!
        "j_abstract" | "j_half" | "j_mystic_summit" | "j_popcorn" => {
            if ante <= 3 { 11.0 } else { 3.0 }
        }
        "j_fibonacci" | "j_smiley" | "j_onyx_agate" | "j_walkie_talkie" | "j_scholar"
        | "j_even_steven" | "j_raised_fist" | "j_shoot_the_moon" => {
            if ante <= 4 { 10.0 } else { 5.0 }
        }
        "j_greedy_joker" | "j_lusty_joker" | "j_wrathful_joker" | "j_gluttenous_joker" => {
            if ante <= 3 { 8.0 } else { 3.0 }
        }
        "j_joker" => if ante <= 2 && eng.jokers().is_empty() { 5.5 } else { 1.0 },
        "j_misprint" => if ante <= 3 { 8.5 } else { 2.0 },

        // Chips
        "j_stuntman" => 15.0,
        "j_bull" => 5.0 + (eng.money().max(0) as f32) * 0.25,
        "j_blue_joker" | "j_banner" | "j_odd_todd" | "j_scary_face" | "j_arrowhead" => {
            if n_chip == 0 { 11.0 } else { 5.0 }
        }
        "j_runner" | "j_square" | "j_wee" | "j_castle" => {
            if ante <= 4 && n_chip == 0 { 13.0 } else { 4.0 }
        }
        "j_ice_cream" => if ante <= 2 { 10.0 } else { 2.0 },
        "j_hiker" => if ante <= 4 { 9.0 } else { 2.0 },

        // Econ (huge early, drop late)
        "j_rocket" | "j_mail" | "j_golden" | "j_todo_list" | "j_cloud_9" | "j_satellite"
        | "j_to_the_moon" | "j_delayed_grat" | "j_business" | "j_reserved_parking"
        | "j_rough_gem" | "j_trading" | "j_faceless" | "j_egg" | "j_gift" | "j_chaos" => {
            if ante <= 4 && n_econ == 0 {
                14.5
            } else if ante <= 5 && n_econ <= 1 {
                8.0
            } else {
                0.0
            }
        }
        "j_vagabond" | "j_cartomancer" | "j_hallucination" | "j_riff_raff" | "j_certificate" => {
            if ante <= 4 && n_econ <= 1 { 11.0 } else { 2.0 }
        }
        "j_burglar" => 10.0,
        "j_dna" => if ante <= 5 { 9.0 } else { 3.0 },
        "j_burnt" => if ante <= 6 { 16.0 } else { 5.0 },
        "j_space" => if ante <= 5 { 10.0 } else { 3.0 },
        "j_invisible" => if ante <= 6 && eng.jokers().len() >= 2 { 13.0 } else { 1.0 },
        "j_shortcut" | "j_four_fingers" | "j_smeared" => if ante <= 4 { 7.0 } else { 3.0 },
        "j_ceremonial" => 1.0, // risky to eat own jokers in simple heuristic
        "j_madness" => -4.0,   // destroys non-eternal jokers!
        "j_mr_bones" => if ante >= 7 { 10.0 } else { 1.0 },
        "j_luchador" => if ante >= 6 { 7.0 } else { 1.0 },
        "j_diet_cola" => if ante <= 5 { 4.0 } else { 1.0 },
        _ => 2.0,
    };

    // Scale with already-accumulated runtime stats (for owned joker sell valuation!)
    let rt_ch = j.runtime_state.get("chips").copied().unwrap_or(0.0) as f32;
    let rt_m = j.runtime_state.get("mult").copied().unwrap_or(0.0) as f32;
    let rt_xm = j.runtime_state.get("x_mult").copied().unwrap_or(1.0) as f32;
    v += rt_ch * 0.08 + rt_m * 0.45 + (rt_xm - 1.0).max(0.0) * 14.0;

    if is_xmult_joker(id) && n_xm < 2 && ante >= 4 {
        v += 5.0;
    }
    if is_scaling_joker(id) && ante <= 3 {
        v += 2.5;
    }
    if is_retrigger_joker(id) && eng.jokers().len() >= 2 {
        v += 2.0;
    }
    v
}

/// Choose a strong heuristic candidate index in `0..cands.len()`.
pub fn pick_heuristic_action(eng: &Engine, cands: &[Candidate]) -> usize {
    if cands.len() <= 1 {
        return 0;
    }

    // 1. Always take strictly beneficial Joker AutoReorder first!
    for (i, c) in cands.iter().enumerate() {
        if let MacroAction::AutoReorder { log_gain, .. } = c.action {
            if log_gain > 0.02 {
                return i;
            }
        }
    }

    let ante = eng.ante();
    let money = eng.money();
    let rem_score = (eng.required_score_f64() - eng.score_f64()).max(0.0);
    let cap = eng.interest_cap();
    let interest_floor = if ante <= 1 {
        5
    } else if ante == 2 {
        10
    } else if ante <= 6 {
        cap.min(25)
    } else {
        5
    };
    let most_played = eng.live_most_played_hand_idx();

    // Handle open booster pack
    if let Some(pack) = eng.open_pack() {
        let has_red_card = eng.has_active_joker_pub("j_red_card");
        let mut best_i = cands.len() - 1; // SkipPack default
        let mut best_v = if has_red_card { 8.0_f32 } else { 0.5_f32 };
        for (i, c) in cands.iter().enumerate() {
            if let MacroAction::PickPack { choice_idx, .. } = c.action {
                if let Some(ch) = pack.choices.get(choice_idx) {
                    let v = if let Some(ref j) = ch.joker {
                        joker_archetype_bonus(eng, j, c.weighted_delta)
                    } else if let Some(ref cid) = ch.consumable_id {
                        score_consumable_value(eng, cid, most_played, true)
                    } else if let Some(ref card) = ch.card {
                        let mut cv = -1.0_f32;
                        if eng.has_active_joker_pub("j_hologram") {
                            cv += 12.0;
                        }
                        if matches!(card.seal.as_deref(), Some("Blue") | Some("Red") | Some("Purple")) {
                            cv += 10.0;
                        }
                        if card.edition.is_some() {
                            cv += 7.0;
                        }
                        if matches!(card.enhancement.as_deref(), Some("m_glass") | Some("m_steel") | Some("m_gold") | Some("m_lucky")) {
                            cv += 5.0;
                        }
                        cv
                    } else {
                        0.0
                    };
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
            } else if let MacroAction::ReplaceJokerFromPack {
                sell_slot,
                choice_idx,
                ..
            } = c.action
            {
                if let (Some(ch), Some(oj)) = (pack.choices.get(choice_idx), eng.jokers().get(sell_slot)) {
                    if let Some(ref nj) = ch.joker {
                        let new_v = joker_archetype_bonus(eng, nj, c.weighted_delta.max(0.0));
                        let old_v = joker_archetype_bonus(eng, oj, 0.0);
                        let gain = new_v - old_v;
                        if gain > 5.0 && gain > best_v {
                            best_v = gain;
                            best_i = i;
                        }
                    }
                }
            }
        }
        return best_i;
    }

    match eng.phase() {
        balatro_engine::Phase::PreBlind => {
            // Check RerollBoss against deadly late bosses (`The Plant` with face jokers, `The Needle` weak, etc.)
            if let Some(ri) = cands.iter().position(|c| matches!(c.action, MacroAction::RerollBoss)) {
                if eng.blind_slot_idx() == 2 && money >= 20 {
                    let bid = eng.boss_blind_id();
                    let deadly = (bid == "bl_plant"
                        && (eng.has_active_joker_pub("j_photograph")
                            || eng.has_active_joker_pub("j_baron")
                            || eng.has_active_joker_pub("j_triboulet")
                            || eng.has_active_joker_pub("j_sock_and_buskin")))
                        || (bid == "bl_final_vessel" && ante == 8);
                    if deadly {
                        return ri;
                    }
                }
            }
            // SkipBlind only for top-tier A1 Small Blind Investment/Coupon or strong late Negative/Throwback
            if let Some(si) = cands.iter().position(|c| matches!(c.action, MacroAction::SkipBlind)) {
                if let Some(tid) = eng.current_tag_id() {
                    let slot = eng.blind_slot_idx();
                    let worth = match tid {
                        "tag_investment" if ante == 1 && slot == 0 => true,
                        "tag_investment" if ante == 2 && !eng.jokers().is_empty() => true,
                        "tag_negative" if (3..=6).contains(&ante) && eng.jokers().len() >= 4 => true,
                        _ => false,
                    };
                    if worth {
                        return si;
                    }
                }
            }
            0 // SelectBlind
        }
        balatro_engine::Phase::Blind => {
            // Sell Luchador on dangerous Boss, or weakest joker on Verdant Leaf if we can't one-shot!
            let is_verdant = !eng.boss_blind_disabled()
                && eng.active_boss_effect_pub() == Some(BossEffect::VerdantLeaf);
            let is_boss = eng.blind_slot_idx() == 2 && !eng.boss_blind_disabled();
            if is_boss {
                if let Some(li) = cands.iter().position(|c| {
                    if let MacroAction::SellJoker { slot, .. } = c.action {
                        eng.jokers()
                            .get(slot)
                            .map(|j| !j.face_down && j.joker_id == "j_luchador")
                            .unwrap_or(false)
                    } else {
                        false
                    }
                }) {
                    if ante >= 5 || is_verdant {
                        return li;
                    }
                }
            }
            // Check best play first
            let best_play = cands
                .iter()
                .enumerate()
                .filter_map(|(i, c)| c.preview.map(|pv| (i, pv)))
                .max_by(|a, b| {
                    a.1.det_score
                        .partial_cmp(&b.1.det_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| {
                            a.1.expected_score
                                .partial_cmp(&b.1.expected_score)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                });
            let best_det = best_play.map(|x| x.1.det_score).unwrap_or(0.0);

            if is_verdant && best_det * (eng.plays().max(1) as f64) < rem_score && eng.jokers().len() >= 2 {
                if let Some((wi, _)) = cands
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| matches!(c.action, MacroAction::SellJoker { .. }))
                    .min_by(|a, b| {
                        let va = if let MacroAction::SellJoker { slot, .. } = a.1.action {
                            joker_archetype_bonus(eng, &eng.jokers()[slot], -a.1.weighted_delta)
                        } else { 1e9 };
                        let vb = if let MacroAction::SellJoker { slot, .. } = b.1.action {
                            joker_archetype_bonus(eng, &eng.jokers()[slot], -b.1.weighted_delta)
                        } else { 1e9 };
                        va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
                    })
                {
                    return wi;
                }
            }

            // Use helpful held consumables in Blind (Tarots/Planets/Spectrals)
            for (i, c) in cands.iter().enumerate() {
                if let MacroAction::UseConsumable { slot, .. } = c.action {
                    if let Some(cons) = eng.consumables().get(slot) {
                        let keep_obs = eng.has_voucher("v_observatory") && cons.set == "Planet";
                        if !keep_obs && score_consumable_value(eng, &cons.consumable_id, most_played, true) >= 5.0 {
                            return i;
                        }
                    }
                }
            }

            // If we have a LETHAL deterministic play, take the cleanest lethal play (least Glass, most Gold held, most money)!
            if let Some((li, _)) = cands
                .iter()
                .enumerate()
                .filter_map(|(i, c)| c.preview.map(|pv| (i, pv)))
                .filter(|(_, pv)| pv.det_score >= rem_score && rem_score > 0.0)
                .min_by(|a, b| {
                    a.1.glass_count
                        .cmp(&b.1.glass_count)
                        .then_with(|| b.1.gold_held.cmp(&a.1.gold_held))
                        .then_with(|| {
                            b.1.expected_money
                                .partial_cmp(&a.1.expected_money)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .then_with(|| {
                            a.1.det_score
                                .partial_cmp(&b.1.det_score)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                })
            {
                // Still grab a free Purple Seal / Mail-In Rebate / Trading Card discard if safe? No, keep unused discard for Delayed Grat / Banner!
                return li;
            }

            let plays_left = eng.plays().max(1) as f64;
            let avg_need = rem_score / plays_left;
            let punish_discard = eng.has_active_joker_pub("j_green_joker")
                || eng.has_active_joker_pub("j_ramen")
                || eng.has_active_joker_pub("j_delayed_grat")
                || eng.has_active_joker_pub("j_banner");

            // Count face-down cards in hand (critical for The House, The Fish, The Mark, The Wheel!)
            let fd_count = eng.available().iter().filter(|c| c.face_down).count();

            // Consider discarding if current best play is weak relative to remaining target,
            // OR when trapped with many face-down cards (The House / The Fish)!
            let want_discard = eng.discards() > 0
                && ((!punish_discard
                    && (best_det < avg_need * 1.15
                        || (ante == 1 && best_det < rem_score && best_det < 290.0)
                        || (best_play.map(|x| x.1.hand_idx <= 2).unwrap_or(true) && best_det < rem_score * 0.72)))
                    || (fd_count >= 4 && best_det < avg_need));

            if want_discard {
                if let Some((di, dv)) = cands
                    .iter()
                    .enumerate()
                    .filter_map(|(i, c)| c.discard_info.map(|d| (i, d)))
                    .map(|(i, d)| {
                        let mut s = d.p_hit_flush * 13.0
                            + d.p_hit_pair_up * 8.5
                            + if d.kept_straight_span >= 0.79 { 7.0 } else { 0.0 }
                            + (d.kept_hold_value as f32) * 1.4
                            + (d.disc_debuffed as f32) * 1.5
                            + (d.disc_face_down as f32) * 3.8
                            + (d.disc_purple_seal as f32) * 4.5
                            + (d.mail_matches as f32) * 3.5
                            + (d.castle_matches as f32) * 1.8
                            + if d.hits_faceless { 4.5 } else { 0.0 }
                            + if d.hits_trading { 3.5 } else { 0.0 }
                            + (d.jacks_disc as f32) * if eng.has_active_joker_pub("j_hit_the_road") { 4.0 } else { 0.0 }
                            + (d.num_cards as f32) * 0.55
                            - d.avg_disc_rank * 1.2;
                        if eng.hand_level_by_idx(5) > eng.hand_level_by_idx(6) {
                            s += d.p_hit_flush * 3.0;
                        }
                        if fd_count >= 4 && d.disc_face_down == 5 {
                            s += 10.0;
                        }
                        (i, s)
                    })
                    .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                {
                    if dv > 3.5 || (fd_count >= 4 && dv > 0.0) {
                        return di;
                    }
                }
            }

            // Pick best Play considering expected score, Ride the Bus, Glass preservation, and To Do List money
            cands
                .iter()
                .enumerate()
                .filter_map(|(i, c)| c.preview.map(|pv| (i, pv)))
                .max_by(|a, b| {
                    let score_fn = |pv: &balatro_engine::PlayPreview| -> f64 {
                        let mut s = pv.expected_score.max(pv.det_score);
                        if pv.hand_debuffed {
                            s = -1e6;
                        }
                        if eng.plays() > 1 && pv.glass_count > 0 && pv.det_score < rem_score {
                            s *= 0.78;
                        }
                        if eng.has_active_joker_pub("j_ride_the_bus") && pv.face_played > 0 && pv.det_score < rem_score {
                            s *= 0.55;
                        }
                        if pv.matches_todo && eng.plays() > 1 && best_det * (plays_left - 1.0) >= rem_score * 0.8 {
                            s += rem_score * 0.35;
                        }
                        if eng.has_active_joker_pub("j_square") && pv.num_cards == 4 && eng.plays() > 1 {
                            s *= 1.15;
                        }
                        if eng.has_active_joker_pub("j_trousers") && (pv.hand_idx == 2 || pv.hand_idx == 6) {
                            s *= 1.18;
                        }
                        // Prefer 5-card kicker-dig variant when tied in score (free card draw, avoiding The Tooth/Half Joker)
                        let is_tooth = !eng.boss_blind_disabled()
                            && eng.active_boss_effect_pub() == Some(BossEffect::TheTooth);
                        let is_mouth = !eng.boss_blind_disabled()
                            && eng.active_boss_effect_pub() == Some(BossEffect::TheMouth);
                        if !is_tooth && eng.plays() > 1 && pv.det_score < rem_score && pv.num_cards == 5 && pv.glass_count == 0 {
                            s += 1.0;
                        }
                        // When out of discards with a weak hand (cannot win at current pace), dig 5 cards (NEVER on The Mouth!)
                        if !is_mouth
                            && !is_tooth
                            && eng.discards() == 0
                            && eng.plays() >= 2
                            && best_det * plays_left < rem_score * 0.85
                            && pv.hand_idx <= 1
                            && pv.num_cards == 5
                        {
                            s += best_det * 0.45;
                        }
                        s + pv.expected_money * (rem_score * 0.02)
                    };
                    score_fn(&a.1)
                        .partial_cmp(&score_fn(&b.1))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|x| x.0)
                .unwrap_or(0)
        }
        balatro_engine::Phase::Shop => {
            // 1. Immediately use held economy/Planet/free-value consumables in shop (unless Observatory wants to hold Planet)
            for (i, c) in cands.iter().enumerate() {
                if let MacroAction::UseConsumable { slot, .. } = c.action {
                    if let Some(cons) = eng.consumables().get(slot) {
                        let keep_obs = eng.has_voucher("v_observatory") && cons.set == "Planet";
                        if !keep_obs && score_consumable_value(eng, &cons.consumable_id, most_played, false) >= 5.0 {
                            return i;
                        }
                    }
                }
            }
            // Sell ready Invisible Joker or Diet Cola!
            for (i, c) in cands.iter().enumerate() {
                if let MacroAction::SellJoker { slot, .. } = c.action {
                    if let Some(j) = eng.jokers().get(slot) {
                        if j.joker_id == "j_invisible"
                            && j.runtime_state.get("invis_rounds").copied().unwrap_or(0.0) >= 2.0
                            && eng.jokers().len() >= 2
                        {
                            return i;
                        }
                        if j.joker_id == "j_diet_cola" {
                            return i;
                        }
                    }
                }
            }

            let j_cnt = eng.jokers().len();
            let j_lim = eng.joker_slot_limit_eff();
            let need_jokers = j_cnt < j_lim;

            // Helper: net buy value of a shop joker assuming we have an open slot
            let eval_buy_joker = |j: &JokerInstance, wd: f32, cost: i32, cur_j_cnt: usize, cur_money: i32| -> f32 {
                let jv = joker_archetype_bonus(eng, j, wd);
                let after_m = cur_money - cost;
                let broke_int = if after_m < interest_floor && cost > 0 {
                    ((interest_floor - after_m) as f32) * 0.45
                } else {
                    0.0
                };
                let thresh = if cur_j_cnt == 0 {
                    2.5
                } else if cur_j_cnt < 2 {
                    4.5
                } else if cur_j_cnt < 4 {
                    7.0
                } else {
                    9.5
                };
                let free_boost = if cost == 0 { 10.0 } else { 0.0 };
                let int_w = if cur_j_cnt < 2 { 0.1 } else { 0.65 };
                jv + free_boost - thresh - (cost as f32) * 0.32 - broke_int * int_w
            };

            // 2. Score all Buy candidates (shop cards, vouchers, packs)
            let mut best_buy: Option<(usize, f32)> = None;
            for (i, c) in cands.iter().enumerate() {
                let after_m = money - c.cost;
                let broke_int = if after_m < interest_floor && c.cost > 0 {
                    ((interest_floor - after_m) as f32) * 0.45
                } else {
                    0.0
                };
                let val = match c.action {
                    MacroAction::BuyShopCard { slot } | MacroAction::BuyAndUseShopCard { slot } => {
                        if let Some(sc) = eng.shop_cards().iter().find(|s| s.slot == slot) {
                            match &sc.item {
                                ShopItemKind::Joker(j) => {
                                    eval_buy_joker(j, c.weighted_delta, c.cost, j_cnt, money)
                                }
                                ShopItemKind::Consumable(cons) => {
                                    let cv = score_consumable_value(eng, &cons.consumable_id, most_played, true);
                                    cv - 7.5 - (c.cost as f32) * 0.5 - broke_int * 0.8
                                }
                                ShopItemKind::PlayingCard { card, .. } => {
                                    if eng.has_active_joker_pub("j_hologram") && c.cost <= 3 {
                                        4.5 - broke_int
                                    } else if matches!(card.seal.as_deref(), Some("Blue") | Some("Red")) && money >= interest_floor + c.cost {
                                        3.0
                                    } else {
                                        -10.0
                                    }
                                }
                            }
                        } else {
                            -10.0
                        }
                    }
                    MacroAction::BuyVoucher { idx } => {
                        if let Some(v) = eng.shop_vouchers().get(idx) {
                            let vv = match v.voucher_id.as_str() {
                                "v_antimatter" => 30.0,
                                "v_grabber" | "v_nacho_tong" => 17.0,
                                "v_seed_money" | "v_money_tree" if ante <= 5 => 16.0,
                                "v_clearance_sale" | "v_liquidation" if ante <= 6 => 15.0,
                                "v_overstock_norm" | "v_overstock_plus" if ante <= 6 => 14.0,
                                "v_paint_brush" | "v_palette" => 14.0,
                                "v_wasteful" | "v_recyclomancy" => 12.0,
                                "v_telescope" | "v_observatory" if ante <= 6 => 13.0,
                                "v_reroll_surplus" | "v_reroll_glut" if ante <= 6 => 12.0,
                                "v_directors_cut" | "v_retcon" if ante >= 4 => 11.0,
                                "v_crystal_ball" | "v_hone" | "v_glow_up" if ante <= 5 => 9.0,
                                "v_blank" if ante <= 4 && money >= 30 => 9.0,
                                _ => 0.0,
                            };
                            vv - 8.5 - broke_int * if ante <= 2 { 1.0 } else { 0.45 }
                        } else {
                            -10.0
                        }
                    }
                    MacroAction::BuyPack { idx } => {
                        if let Some(pk) = eng.shop_packs().get(idx) {
                            let pv = match pk.kind.as_str() {
                                "Buffoon" if need_jokers => {
                                    if j_cnt < 3 { 14.5 } else { 10.5 }
                                }
                                "Spectral" if ante <= 7 => 10.5,
                                "Celestial" => {
                                    9.5 + if eng.has_active_joker_pub("j_constellation") { 5.0 } else { 0.0 }
                                        + if eng.has_voucher("v_telescope") { 4.0 } else { 0.0 }
                                }
                                "Arcana" => {
                                    9.5 + if eng.has_active_joker_pub("j_fortune_teller") { 3.5 } else { 0.0 }
                                }
                                "Standard" if eng.has_active_joker_pub("j_hologram") => 11.5,
                                _ => 1.0,
                            };
                            let free_boost = if c.cost == 0 { 12.0 } else { 0.0 };
                            pv + free_boost - 7.0 - (c.cost as f32) * 0.35 - broke_int * if pk.kind == "Buffoon" && j_cnt < 2 { 0.2 } else { 0.75 }
                        } else {
                            -10.0
                        }
                    }
                    _ => -100.0,
                };
                if val > 0.0 && best_buy.map(|b| val > b.1).unwrap_or(true) {
                    best_buy = Some((i, val));
                }
            }
            if let Some((bi, _)) = best_buy {
                return bi;
            }

            // 3. Atomic `ReplaceJoker` when slots are full: swap weakest for a clearly stronger shop Joker!
            if !need_jokers && j_cnt > 0 {
                let mut best_rep: Option<(usize, f32)> = None;
                for (i, c) in cands.iter().enumerate() {
                    if let MacroAction::ReplaceJoker {
                        sell_slot,
                        buy_slot,
                        ..
                    } = c.action
                    {
                        if let (Some(oj), Some(sc)) = (
                            eng.jokers().get(sell_slot),
                            eng.shop_cards().iter().find(|s| s.slot == buy_slot),
                        ) {
                            if let ShopItemKind::Joker(ref sj) = sc.item {
                                let after_m = money - c.cost;
                                let broke_int = if after_m < interest_floor && c.cost > 0 {
                                    ((interest_floor - after_m) as f32) * 0.35
                                } else {
                                    0.0
                                };
                                let sj_v = joker_archetype_bonus(eng, sj, 0.0);
                                let oj_v = joker_archetype_bonus(eng, oj, 0.0);
                                let gain = (sj_v - oj_v) + c.weighted_delta * 12.0 - (c.cost.max(0) as f32) * 0.25 - broke_int;
                                if gain > 4.0 && best_rep.map(|b| gain > b.1).unwrap_or(true) {
                                    best_rep = Some((i, gain));
                                }
                            }
                        }
                    }
                }
                if let Some((ri, _)) = best_rep {
                    return ri;
                }
            }

            // 4. Reroll conservatively to preserve $25 interest cap (push harder Ante 6-8!)
            if let Some(ri) = cands.iter().position(|c| matches!(c.action, MacroAction::RerollShop)) {
                let rcost = eng.shop_current_reroll_cost();
                let rcnt = eng.shop_reroll_count();
                let n_xm = eng.jokers().iter().filter(|x| is_xmult_joker(&x.joker_id)).count();
                let should_reroll = rcost == 0
                    || (ante == 1 && j_cnt == 0 && money - rcost >= 5 && rcnt < 1)
                    || (ante >= 7 && money - rcost >= 6 && rcnt < 6)
                    || (ante >= 6 && n_xm < 2 && money - rcost >= 18 && rcnt < 4)
                    || (money - rcost >= cap.max(25) + 5 && rcnt < 5);
                if should_reroll {
                    return ri;
                }
            }

            0 // NextRound
        }
        _ => 0,
    }
}

fn score_consumable_value(eng: &Engine, cid: &str, most_played: usize, has_hand: bool) -> f32 {
    if let Some(hi) = eng.planet_target_hand_idx(cid) {
        let mut s = 5.0_f32;
        if hi == most_played {
            s += 7.0;
        }
        s += (eng.hand_played_by_idx(hi).min(15) as f32) * 0.45;
        if matches!(hi, 5 | 4 | 6 | 2 | 1 | 3) {
            s += 2.0; // Flush/Straight/FH/2P/Pair/3K
        }
        if eng.has_active_joker_pub("j_constellation") {
            s += 6.0;
        }
        return s;
    }
    match cid {
        "c_soul" => if eng.can_fit_joker_pub(None) { 30.0 } else { 0.0 },
        "c_black_hole" => 24.0,
        "c_hermit" => {
            let gain = eng.money().clamp(0, 20) as f32;
            if gain >= 6.0 { 6.0 + gain * 0.85 } else { 2.0 }
        }
        "c_temperance" => {
            let gain = eng.jokers().iter().map(|j| j.sell_value).sum::<i32>().clamp(0, 50) as f32;
            if gain >= 6.0 { 6.0 + gain * 0.8 } else { 2.0 }
        }
        "c_immolate" if has_hand => 18.0,
        "c_trance" if has_hand => 17.0,   // Blue Seal!
        "c_deja_vu" if has_hand => 16.0,  // Red Seal!
        "c_medium" if has_hand => 11.0,   // Purple Seal
        "c_talisman" if has_hand => 10.0, // Gold Seal
        "c_aura" if has_hand => 13.0,
        "c_cryptid" if has_hand => 12.0,
        "c_ectoplasm" => if eng.hand_size() >= 7 && eng.jokers().iter().any(|j| j.edition.is_none()) { 12.0 } else { -2.0 },
        "c_hex" => if eng.jokers().len() == 1 && eng.jokers()[0].edition.is_none() { 14.0 } else { -5.0 },
        "c_ankh" => if eng.jokers().len() == 1 { 15.0 } else { -5.0 },
        "c_wraith" => if eng.can_fit_joker_pub(None) && eng.money() <= 8 { 13.0 } else { -5.0 },
        "c_judgement" => if eng.can_fit_joker_pub(None) && eng.jokers().len() < 4 { 11.0 } else { 1.0 },
        "c_emperor" | "c_high_priestess" => 11.5,
        "c_fool" => match eng.last_tarot_planet_id() {
            Some("c_hermit") | Some("c_temperance") => 16.0,
            Some(prev) if prev != "c_fool" => 9.0,
            _ => 0.0,
        },
        "c_wheel_of_fortune" => if eng.jokers().iter().any(|j| j.edition.is_none()) { 8.5 } else { 0.0 },
        "c_justice" if has_hand => 12.5,    // Glass Card (X2!)
        "c_chariot" if has_hand => 12.0,    // Steel Card (X1.5 held!)
        "c_death" if has_hand => 11.5,
        "c_hanged_man" if has_hand => 11.0,
        "c_devil" if has_hand => 10.0,      // Gold Card (+$3/round!)
        "c_empress" if has_hand => 9.5,     // Mult Card
        "c_magician" if has_hand => 9.5,    // Lucky Card
        "c_heirophant" if has_hand => 8.5,  // Bonus Card
        "c_strength" if has_hand => 8.0,
        "c_star" | "c_moon" | "c_sun" | "c_world" if has_hand => {
            let (ms, _, _) = eng.master_deck_summary();
            let ti = match cid {
                "c_world" => 0,
                "c_sun" => 1,
                "c_star" => 2,
                _ => 3,
            };
            let dom = ms.iter().enumerate().max_by_key(|&(_, &c)| c).map(|(i, _)| i).unwrap_or(0);
            if ti == dom { 9.5 } else { 4.5 }
        }
        "c_lovers" if has_hand => 6.0,
        "c_tower" if has_hand => if eng.has_active_joker_pub("j_stone") { 10.0 } else { 4.0 },
        "c_sigil" | "c_familiar" | "c_grim" | "c_incantation" if has_hand => 6.5,
        _ => 1.0,
    }
}
