use super::*;
use std::path::PathBuf;

fn load_bundle() -> RulesetBundle {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/ruleset/balatro-1.0.1o-full.json");
    RulesetBundle::load_from_path(p).expect("load fixture ruleset bundle")
}

fn joker_by_id(e: &mut Engine, id: &str) -> JokerInstance {
    let sp = e.pools.joker_by_id.get(id).expect("known joker").clone();
    let sid = e.alloc_sort_id();
    pools::make_joker_instance(&sp, sid, 0, None, 0, 0, false, false, false, false)
}

#[test]
fn real_client_round2_u4cvjvie_exact_replay() {
    // Authoritative Steam Balatro 1.0.1o-FULL recording:
    // results/real-client-trajectories/round2/snapshots/tick-000900..001450.json
    let bundle = load_bundle();
    let mut e = Engine::new_from_str_seed(
        "U4CVJVIE",
        bundle,
        RunConfig {
            deck_key: "abandoned".to_string(),
            stake: 2, // RED stake
            all_unlocked: true,
            ..RunConfig::default()
        },
    );

    let s0 = e.snapshot();
    assert_eq!(s0.seed_str, "U4CVJVIE");
    assert_eq!(s0.deck_name, "abandoned");
    assert_eq!(s0.stake_name, "RED");
    assert_eq!(s0.deck_limit, 40);
    assert_eq!(s0.boss_blind_name, "The Goad");
    assert_eq!(s0.small_tag.as_ref().unwrap().name, "Juggle Tag");
    assert_eq!(s0.big_tag.as_ref().unwrap().name, "Economy Tag");
    assert_eq!(s0.money, 4);

    // Enter Small Blind (A1 R1)
    e.step(10).unwrap();
    let s1 = e.snapshot();
    assert_eq!(s1.round, 1);
    assert_eq!(s1.deck.len(), 32);
    let mut h1: Vec<String> = s1.available.iter().map(|c| c.key()).collect();
    h1.sort();
    assert_eq!(
        h1,
        vec!["C_5", "C_6", "C_8", "C_9", "D_9", "D_A", "S_9", "S_T"]
    );

    // Play 1: Three of a Kind (9s: C_9, D_9, S_9) -> exact 171 chips!
    for (i, c) in s1.available.iter().enumerate() {
        if matches!(c.key().as_str(), "C_9" | "D_9" | "S_9") {
            e.step(i).unwrap();
        }
    }
    e.step(8).unwrap();
    let s2 = e.snapshot();
    assert_eq!(s2.score, 171);
    assert_eq!(s2.deck.len(), 29);
    let mut h2: Vec<String> = s2.available.iter().map(|c| c.key()).collect();
    h2.sort();
    assert_eq!(
        h2,
        vec!["C_3", "C_5", "C_6", "C_8", "C_T", "D_A", "S_4", "S_T"]
    );

    // Play 2: Club Flush (C_3, C_5, C_6, C_8, C_T) -> +268 = exact 439 chips!
    for (i, c) in s2.available.iter().enumerate() {
        if c.suit == Suit::Clubs {
            e.step(i).unwrap();
        }
    }
    e.step(8).unwrap();
    let s3 = e.snapshot();
    assert_eq!(s3.score, 439);
    assert_eq!(s3.phase, Phase::PostBlind);

    // Cashout -> Red Stake Small Blind = $0 + 2 unused hands ($2) + $0 interest = $6!
    e.step(13).unwrap();
    let shop1 = e.snapshot();
    assert_eq!(shop1.phase, Phase::Shop);
    assert_eq!(shop1.money, 6);
    assert_eq!(shop1.deck.len(), 40);
    let shop_keys: Vec<String> = shop1.shop_cards.iter().map(|sc| sc.key()).collect();
    assert_eq!(shop_keys, vec!["c_justice", "j_walkie_talkie"]);
    assert_eq!(shop1.shop_voucher.as_ref().unwrap().voucher_id, "v_blank");
    assert_eq!(shop1.shop_packs.len(), 2);
    assert!(shop1.shop_packs[0].booster_id.starts_with("p_buffoon_normal_"));
    assert_eq!(shop1.shop_packs[1].booster_id, "p_arcana_jumbo_1");

    // Buy Walkie Talkie ($4) -> $2, slot REMOVED from shop!
    e.step(14 + 1).unwrap();
    let after_buy = e.snapshot();
    assert_eq!(after_buy.money, 2);
    assert_eq!(after_buy.jokers.len(), 1);
    assert_eq!(after_buy.jokers[0].joker_id, "j_walkie_talkie");
    assert_eq!(after_buy.shop_cards.len(), 1); // c_justice only; no duplicate-buy!

    // Leave R1 shop -> enter R2 Big Blind
    e.step(70).unwrap();
    e.step(11).unwrap();
    let r2 = e.snapshot();
    assert_eq!(r2.round, 2);
    let mut r2_hand: Vec<String> = r2.available.iter().map(|c| c.key()).collect();
    r2_hand.sort();
    assert_eq!(
        r2_hand,
        vec!["C_6", "C_8", "C_A", "D_7", "S_2", "S_8", "S_9", "S_A"]
    );

    // Play exact R2 Big Blind sequence (discard 4, Spade Flush 284, Straight 764)
    let select_keys = |e: &mut Engine, keys: &[&str]| {
        let av = e.snapshot().available;
        for (i, c) in av.iter().enumerate() {
            if keys.contains(&c.key().as_str()) {
                e.step(i).unwrap();
            }
        }
    };
    select_keys(&mut e, &["C_6", "C_8", "C_A", "D_7"]);
    e.step(9).unwrap(); // discard
    select_keys(&mut e, &["S_2", "S_6", "S_8", "S_9", "S_A"]);
    e.step(8).unwrap(); // play Spade Flush -> exact 284 chips!
    assert_eq!(e.snapshot().score, 284);
    select_keys(&mut e, &["C_4", "D_6", "H_2", "S_3", "S_5"]);
    e.step(8).unwrap(); // play Straight (with Walkie Talkie on C_4!) -> exact 764 chips!
    assert_eq!(e.snapshot().score, 764);
    e.step(13).unwrap();
    let shop2 = e.snapshot();
    assert_eq!(shop2.money, 8);
    let shop2_keys: Vec<String> = shop2.shop_cards.iter().map(|sc| sc.key()).collect();
    assert_eq!(shop2_keys, vec!["j_ice_cream", "j_crazy"]);
    assert_eq!(shop2.shop_voucher.as_ref().unwrap().voucher_id, "v_blank");
    let pack2_ids: Vec<&str> = shop2
        .shop_packs
        .iter()
        .map(|p| p.booster_id.as_str())
        .collect();
    assert_eq!(pack2_ids, vec!["p_arcana_normal_2", "p_celestial_normal_1"]);

    // Leave R2 shop -> enter R3 Boss Blind (`The Goad`, 600, all Spades debuffed)
    e.step(70).unwrap();
    e.step(12).unwrap();
    let mut r3_hand: Vec<String> = e.snapshot().available.iter().map(|c| c.key()).collect();
    r3_hand.sort();
    assert_eq!(
        r3_hand,
        vec!["C_3", "C_5", "C_6", "C_8", "D_4", "D_T", "H_5", "H_6"]
    );
    select_keys(&mut e, &["C_5", "C_6", "H_5", "H_6"]);
    e.step(8).unwrap();
    assert_eq!(e.snapshot().score, 84);
    // Two Pair 3s & 10s with S_3 & S_T debuffed by The Goad, D_T triggers Walkie Talkie -> exact 342!
    select_keys(&mut e, &["C_3", "D_T", "S_3", "S_T"]);
    e.step(8).unwrap();
    assert_eq!(e.snapshot().score, 342);
    let mut r3_h2: Vec<String> = e.snapshot().available.iter().map(|c| c.key()).collect();
    r3_h2.sort();
    assert_eq!(
        r3_h2,
        vec!["C_2", "C_7", "C_8", "C_A", "D_4", "D_6", "D_A", "S_7"]
    );
    select_keys(&mut e, &["D_4", "D_6", "D_A", "S_7"]);
    e.step(9).unwrap();
    select_keys(&mut e, &["C_2", "C_7", "C_8", "C_9", "C_A"]);
    e.step(8).unwrap();
    assert_eq!(e.snapshot().score, 630);
    assert_eq!(e.snapshot().phase, Phase::PostBlind);

    // Cashout after Boss: ante immediately advances 1 -> 2 before post-Boss shop (`A2R3`)!
    e.step(13).unwrap();
    let shop3 = e.snapshot();
    assert_eq!(shop3.ante, 2);
    assert_eq!(shop3.round, 3);
    assert_eq!(shop3.money, 15);
    assert_eq!(shop3.boss_blind_name, "The Window");
    assert_eq!(shop3.boss_blind_score, 1600.0);
    assert_eq!(shop3.small_tag.as_ref().unwrap().name, "D6 Tag");
    assert_eq!(shop3.big_tag.as_ref().unwrap().name, "Uncommon Tag");
    assert_eq!(
        shop3.shop_cards.iter().map(|sc| sc.key()).collect::<Vec<_>>(),
        vec!["c_saturn", "j_clever"]
    );
    assert_eq!(
        shop3.shop_packs.iter().map(|p| p.booster_id.as_str()).collect::<Vec<_>>(),
        vec!["p_buffoon_normal_2", "p_celestial_jumbo_2"]
    );
    assert_eq!(shop3.shop_voucher.as_ref().unwrap().voucher_id, "v_blank");

    // Buy Buffoon Pack ($4 -> $11), pick `j_todo_list`, enter A2R4 Small Blind
    e.step(29).unwrap();
    let open = e.snapshot();
    assert_eq!(open.money, 11);
    let choice_ids: Vec<&str> = open
        .open_pack
        .as_ref()
        .unwrap()
        .choices
        .iter()
        .map(|c| c.joker_id.as_deref().unwrap_or(""))
        .collect();
    assert_eq!(choice_ids, vec!["j_greedy_joker", "j_todo_list"]);
    e.step(32).unwrap(); // pick j_todo_list
    e.step(70).unwrap(); // leave shop
    e.step(10).unwrap(); // select A2 Small Blind (R4)
    let mut r4_hand: Vec<String> = e.snapshot().available.iter().map(|c| c.key()).collect();
    r4_hand.sort();
    assert_eq!(
        r4_hand,
        vec!["C_5", "D_3", "D_6", "D_T", "H_9", "S_2", "S_3", "S_5"]
    );

    // Verify all remaining Ante 3..8 bosses, target scores, tags, and vouchers against real `round2`!
    let expected: &[(i32, &str, f64, &str, &str, Option<&str>, Option<&str>)] = &[
        (3, "The Hook", 4000.0, "Voucher Tag", "Charm Tag", Some("v_telescope"), Some("v_telescope")),
        (4, "The Head", 10000.0, "Skip Tag", "Coupon Tag", Some("v_overstock_norm"), Some("v_overstock_norm")),
        (5, "The Needle", 11000.0, "Handy Tag", "Orbital Tag", Some("v_clearance_sale"), None),
        (6, "The House", 40000.0, "Foil Tag", "Economy Tag", Some("v_blank"), None),
        (7, "The Club", 70000.0, "Meteor Tag", "Standard Tag", Some("v_wasteful"), Some("v_wasteful")),
        (8, "Verdant Leaf", 100000.0, "Polychrome Tag", "Handy Tag", None, None),
    ];
    let mut tr = TransitionTrace::default();
    for &(ante, boss_name, boss_score, stag, btag, exp_v, buy_v) in expected {
        e.advance_ante(&mut tr);
        let sn = e.snapshot();
        assert_eq!(sn.ante, ante);
        assert_eq!(sn.boss_blind_name, boss_name, "ante {ante} boss");
        assert_eq!(sn.boss_blind_score, boss_score, "ante {ante} boss score");
        assert_eq!(sn.small_tag.as_ref().unwrap().name, stag, "ante {ante} small tag");
        assert_eq!(sn.big_tag.as_ref().unwrap().name, btag, "ante {ante} big tag");
        if let Some(v) = exp_v {
            assert_eq!(e.state.current_ante_voucher_id.as_deref(), Some(v), "ante {ante} voucher");
        }
        if let Some(bv) = buy_v {
            e.state.used_vouchers.insert(bv.to_string());
        }
    }
}

#[test]
fn real_client_observer_4wax5m4d_ante1_and_ante2_exact() {
    // Authoritative Steam Balatro 1.0.1o-FULL recording:
    // results/real-client-trajectories/observer-20260420T223706/snapshots/tick-000010.json
    let bundle = load_bundle();
    let mut e = Engine::new_from_str_seed(
        "4WAX5M4D",
        bundle,
        RunConfig {
            deck_key: "red".to_string(),
            stake: 1, // WHITE stake
            all_unlocked: true,
            ..RunConfig::default()
        },
    );
    let s1 = e.snapshot();
    assert_eq!(s1.deck_limit, 52);
    assert_eq!(s1.plays, 4);
    assert_eq!(s1.discards, 4); // Red Deck = +1 discard!
    assert_eq!(s1.boss_blind_id, "bl_window");
    assert_eq!(s1.small_tag.as_ref().unwrap().id, "tag_coupon");
    assert_eq!(s1.big_tag.as_ref().unwrap().id, "tag_d_six");

    let mut tr = TransitionTrace::default();
    e.advance_ante(&mut tr);
    let s2 = e.snapshot();
    assert_eq!(s2.ante, 2);
    assert_eq!(s2.boss_blind_name, "The Water");
    assert_eq!(s2.small_tag.as_ref().unwrap().name, "Negative Tag");
    assert_eq!(s2.big_tag.as_ref().unwrap().name, "Voucher Tag");
    assert_eq!(s2.small_blind_score, 800.0);
    assert_eq!(s2.big_blind_score, 1200.0);
    assert_eq!(s2.boss_blind_score, 1600.0);
}

#[test]
fn scoring_pair_excludes_kickers_and_joker_order_matters() {
    let bundle = load_bundle();
    // Base pair of Aces with 3 junk kickers: (10 + 11 + 11) * 2 = 64 (NOT +7+4+2!)
    let mut e = Engine::new_from_str_seed("TEST1234", bundle.clone(), RunConfig::default());
    e.step(10).unwrap();
    e.state.available = vec![
        CardInstance::new(1, Rank::Ace, Suit::Spades),
        CardInstance::new(2, Rank::Ace, Suit::Hearts),
        CardInstance::new(3, Rank::Seven, Suit::Diamonds),
        CardInstance::new(4, Rank::Four, Suit::Clubs),
        CardInstance::new(5, Rank::Two, Suit::Spades),
    ];
    let prev = e.preview_play(0b1_1111, true);
    assert_eq!(prev.det_score, 64.0);
    e.fast_select_and_play(0b1_1111).unwrap();
    assert_eq!(e.score_f64(), 64.0);

    // Order sensitivity: [+4 Mult (Joker), X3 Mult (Cavendish)] vs [X3 Mult, +4 Mult]
    // Order A: mult = (2 + 4) * 3 = 18 -> 32 * 18 = 576 (joker fires ONCE, not 5x!)
    let mut ea = Engine::new_from_str_seed("TEST1234", bundle.clone(), RunConfig::default());
    let j_plus = joker_by_id(&mut ea, "j_joker");
    let j_x3 = joker_by_id(&mut ea, "j_cavendish");
    ea.push_owned_joker(j_plus);
    ea.push_owned_joker(j_x3);
    ea.step(10).unwrap();
    ea.state.available = vec![
        CardInstance::new(1, Rank::Ace, Suit::Spades),
        CardInstance::new(2, Rank::Ace, Suit::Hearts),
    ];
    ea.fast_select_and_play(0b11).unwrap();
    assert_eq!(ea.score_f64(), 576.0);

    // Order B: mult = (2 * 3) + 4 = 10 -> 32 * 10 = 320!
    let mut eb = Engine::new_from_str_seed("TEST1234", bundle, RunConfig::default());
    let j_x3 = joker_by_id(&mut eb, "j_cavendish");
    let j_plus = joker_by_id(&mut eb, "j_joker");
    eb.push_owned_joker(j_x3);
    eb.push_owned_joker(j_plus);
    eb.step(10).unwrap();
    eb.state.available = vec![
        CardInstance::new(1, Rank::Ace, Suit::Spades),
        CardInstance::new(2, Rank::Ace, Suit::Hearts),
    ];
    eb.fast_select_and_play(0b11).unwrap();
    assert_eq!(eb.score_f64(), 320.0);
}

#[test]
fn blueprint_hanging_chad_raised_fist_and_gold_card_fidelity() {
    let bundle = load_bundle();
    let mut e = Engine::new_from_str_seed("BPCHAD99", bundle, RunConfig::default());
    let bp = joker_by_id(&mut e, "j_blueprint");
    let chad = joker_by_id(&mut e, "j_hanging_chad");
    let rf = joker_by_id(&mut e, "j_raised_fist");
    e.push_owned_joker(bp);
    e.push_owned_joker(chad);
    e.push_owned_joker(rf);
    e.step(10).unwrap();
    let mut gold_held = CardInstance::new(2, Rank::Five, Suit::Hearts);
    gold_held.enhancement = Some("m_gold".into());
    e.state.available = vec![
        CardInstance::new(1, Rank::Ace, Suit::Spades),
        gold_held,
    ];
    // Blueprint + Hanging Chad = 1 + 2 + 2 = 5 scoring passes on Ace!
    // chips = 5 (high card) + 5 * 11 = 60; mult = 1 + 2*5 (Raised Fist = 2x lowest!) = 11 -> 660!
    let prev = e.preview_play(0b01, true);
    assert_eq!(prev.det_score, 660.0);
    let m_before = e.money();
    e.fast_select_and_play(0b01).unwrap();
    assert_eq!(e.score_f64(), 660.0);
    assert_eq!(e.money(), m_before); // Gold card did NOT pay during play!
    // Cleared Small Blind (300): cashout pays $3 blind + $3 unused hands + $3 held Gold Card = +$9!
    e.step(13).unwrap();
    assert_eq!(e.money(), m_before + 9);
}

#[test]
fn economy_interest_reroll_and_coupon_no_exploit() {
    let bundle = load_bundle();
    let mut e = Engine::new_from_str_seed("ECON7777", bundle, RunConfig::default());
    e.state.money = 30; // Default cap = $25 -> $5 interest!
    e.step(10).unwrap();
    e.state.score_f64 = 300.0;
    let mut tr = TransitionTrace::default();
    let mut ev = Vec::new();
    e.finish_blind_cleared(false, &mut ev, &mut tr);
    e.step(13).unwrap();
    // $30 + $3 (small) + $4 (4 unused hands) + $5 (interest cap) = $42
    assert_eq!(e.money(), 42);
    assert_eq!(e.shop_current_reroll_cost(), 5);
    e.step(79).unwrap(); // reroll costs $5 -> next costs $6 (NOT $10!)
    assert_eq!(e.money(), 37);
    assert_eq!(e.shop_current_reroll_cost(), 6);
    e.step(79).unwrap(); // reroll costs $6 -> next costs $7
    assert_eq!(e.money(), 31);
    assert_eq!(e.shop_current_reroll_cost(), 7);

    // Coupon Tag cannot produce infinite money because buying removes the item from shop_cards!
    let mut e2 = Engine::new_from_str_seed("4WAX5M4D", load_bundle(), RunConfig::default());
    e2.step(85).unwrap(); // skip Small Blind -> tag_coupon!
    e2.step(11).unwrap(); // enter Big Blind
    e2.state.score_f64 = 1000.0;
    e2.finish_blind_cleared(false, &mut ev, &mut tr);
    e2.step(13).unwrap();
    let n_before = e2.state.shop_cards.len();
    assert!(n_before == 2);
    assert!(e2.state.shop_cards.iter().all(|sc| sc.buy_cost() == 0));
    assert!(e2.state.shop_packs.iter().all(|p| p.cost == 0));
    e2.step(14).unwrap();
    assert_eq!(e2.state.shop_cards.len(), 1);
}

#[test]
fn all_24_tags_have_zero_unimplemented_stubs() {
    let bundle = load_bundle();
    let tag_ids: Vec<String> = bundle.tags.iter().map(|t| t.id.clone()).collect();
    assert_eq!(tag_ids.len(), 24);
    for tid in &tag_ids {
        let mut e = Engine::new_from_str_seed("TAGS2026", bundle.clone(), RunConfig::default());
        e.state.money = 15;
        e.state.total_hands_played = 7;
        e.state.unused_discards = 9;
        e.state.skipped_blind_count = 1;
        let mut ev = Vec::new();
        let mut tr = TransitionTrace::default();
        e.add_tag(tid, None, &mut ev, &mut tr);
        assert!(
            !ev.iter().any(|x| x.kind == "unimplemented_tag"),
            "tag {tid} emitted unimplemented_tag!"
        );
    }
    // Verify Double Tag duplicates Economy Tag
    let mut e = Engine::new_from_str_seed("DBLTAG11", bundle, RunConfig::default());
    e.state.money = 10;
    let mut ev = Vec::new();
    let mut tr = TransitionTrace::default();
    e.add_tag("tag_double", None, &mut ev, &mut tr);
    assert_eq!(e.state.active_tags.len(), 1);
    e.add_tag("tag_economy", None, &mut ev, &mut tr);
    // $10 -> doubled to $20 -> duplicated Economy doubles $20 to $40!
    assert_eq!(e.money(), 40);
    assert!(e.state.active_tags.is_empty());
}

#[test]
fn all_28_boss_blinds_implemented_and_no_panic() {
    let bundle = load_bundle();
    let bosses: Vec<_> = bundle.blinds.iter().filter(|b| b.boss).cloned().collect();
    assert_eq!(bosses.len(), 28);
    for boss in &bosses {
        assert!(
            BossEffect::from_blind_name(&boss.name).is_some(),
            "missing BossEffect for {}",
            boss.name
        );
        let mut e = Engine::new_from_str_seed("BOSS2828", bundle.clone(), RunConfig::default());
        let j1 = joker_by_id(&mut e, "j_joker");
        let j2 = joker_by_id(&mut e, "j_banner");
        e.push_owned_joker(j1);
        e.push_owned_joker(j2);
        e.state.current_blind_slot = BlindSlot::Boss;
        e.state.boss_blind = boss.clone();
        e.prepare_preblind_state();
        e.step(12).unwrap();
        assert_eq!(e.state.phase, Phase::Blind);
        // Verify Verdant Leaf disables when selling a Joker
        if boss.name == "Verdant Leaf" {
            assert!(e.state.available.iter().all(|c| c.debuffed));
            e.step(80).unwrap(); // sell slot 0 joker during blind!
            assert!(e.state.boss_blind_disabled);
            assert!(e.state.available.iter().all(|c| !c.debuffed));
        }
        // Verify The Serpent draws strictly 3 cards after discard
        if boss.name == "The Serpent" {
            e.fast_select_and_discard(0b1_1111).unwrap(); // discard 5 from 8 -> 3 left -> draw 3 = 6!
            assert_eq!(e.state.available.len(), 6);
        }
        // Verify Cerulean Bell forces 1 selected card
        if boss.name == "Cerulean Bell" {
            assert_eq!(
                e.state.available.iter().filter(|c| c.forced_selection).count(),
                1
            );
        }
        // Verify Crimson Heart disables 1 joker
        if boss.name == "Crimson Heart" {
            assert_eq!(e.state.jokers.iter().filter(|j| j.debuffed).count(), 1);
        }
    }
}

#[test]
fn hand_size_over_8_never_collides_with_play_or_discard() {
    let bundle = load_bundle();
    let mut e = Engine::new_from_str_seed("BIGHD999", bundle, RunConfig::default());
    e.redeem_voucher_by_id("v_paint_brush");
    e.redeem_voucher_by_id("v_palette");
    assert_eq!(e.hand_size(), 10);
    e.step(10).unwrap();
    assert_eq!(e.available().len(), 10);
    // Toggle slot 9 via action 57 + 1 = 58, then play via action 8!
    let mask = e.gen_action_space();
    assert_eq!(mask[58], 1);
    assert_eq!(mask[8], 1);
    assert_eq!(mask[9], 1);
    e.step(58).unwrap();
    assert_eq!(e.state.selected_slots.len(), 1);
    let plays_before = e.plays();
    e.step(8).unwrap();
    assert_eq!(e.plays(), plays_before - 1); // Actually played, NOT toggled slot 8!
}

#[test]
fn master_deck_persists_across_blinds_and_mr_bones_saves() {
    let bundle = load_bundle();
    let mut e = Engine::new_from_str_seed("PERSIST1", bundle, RunConfig::default());
    let bones = joker_by_id(&mut e, "j_mr_bones");
    e.push_owned_joker(bones);
    e.step(10).unwrap();
    // Enhance slot 0 card with m_glass and destroy slot 1 card
    let c0_id = e.state.available[0].card_id;
    let c1_id = e.state.available[1].card_id;
    let mut ev = Vec::new();
    e.destroy_playing_cards(&[c1_id], false, &mut ev);
    for mc in e.state.master_deck.iter_mut() {
        if mc.card_id == c0_id {
            mc.enhancement = Some("m_glass".into());
        }
    }
    assert_eq!(e.state.master_deck.len(), 51);
    // Trigger Mr. Bones at score = 100 / 300 (>= 25%) on last hand
    e.state.score_f64 = 100.0;
    e.state.plays = 1;
    e.fast_select_and_play(0b1).unwrap();
    assert_eq!(e.state.phase, Phase::PostBlind);
    assert!(!e.over());
    assert!(e.state.jokers.is_empty()); // Mr. Bones consumed!
    e.step(13).unwrap();
    e.step(70).unwrap();
    e.step(11).unwrap(); // Next blind still has 51 cards and preserved Glass card!
    assert_eq!(e.state.master_deck.len(), 51);
    assert!(e
        .state
        .master_deck
        .iter()
        .any(|c| c.card_id == c0_id && c.enhancement.as_deref() == Some("m_glass")));
}

#[test]
fn all_32_vouchers_and_nacho_tong_hands_bonus() {
    let bundle = load_bundle();
    assert_eq!(bundle.vouchers.len(), 32);
    let mut e = Engine::new_from_str_seed("VOUCH321", bundle.clone(), RunConfig::default());
    let base_p = e.base_plays();
    let base_h = e.hand_size();
    e.redeem_voucher_by_id("v_grabber");
    e.redeem_voucher_by_id("v_nacho_tong");
    assert_eq!(e.base_plays(), base_p + 2);
    assert_eq!(e.hand_size(), base_h); // Nacho Tong does NOT change hand_size!
    for v in &bundle.vouchers {
        e.redeem_voucher_by_id(&v.id);
    }
    assert_eq!(e.state.owned_vouchers.len(), 32);
    assert_eq!(e.state.interest_cap, 100);
    assert_eq!(e.state.discount_percent, 50);
    assert_eq!(e.state.shop_size, 4);
    assert_eq!(e.state.joker_slot_limit, 6);
}

#[test]
fn f64_large_score_never_overflows_i32() {
    let bundle = load_bundle();
    let mut e = Engine::new_from_str_seed("BIGSC0RE", bundle, RunConfig::default());
    for _ in 0..5 {
        let mut t = joker_by_id(&mut e, "j_triboulet");
        t.edition = Some("e_polychrome".into());
        e.push_owned_joker(t);
    }
    e.step(10).unwrap();
    e.state.available = (1..=5)
        .map(|i| {
            let mut c = CardInstance::new(i, Rank::King, Suit::Hearts);
            c.enhancement = Some("m_glass".into());
            c.seal = Some("Red".into());
            c
        })
        .collect();
    let prev = e.preview_play(0b1_1111, true);
    assert!(prev.det_score > 1e12, "got {}", prev.det_score);
    e.fast_select_and_play(0b1_1111).unwrap();
    assert!(e.score_f64() > 1e12);
    assert_eq!(e.snapshot().score, i32::MAX); // Saturates positively, never wraps negative!
}

#[test]
fn preview_and_fast_step_match_canonical_across_100_seeds() {
    let bundle = load_bundle();
    for seed in 1..=100_u64 {
        let mut e = Engine::new(seed, bundle.clone(), RunConfig::default());
        // Add a deterministic combo of Jokers
        let j1 = joker_by_id(&mut e, "j_scholar");
        let j2 = joker_by_id(&mut e, "j_green_joker");
        let j3 = joker_by_id(&mut e, "j_duo");
        let j4 = joker_by_id(&mut e, "j_hanging_chad");
        e.push_owned_joker(j1);
        e.push_owned_joker(j2);
        e.push_owned_joker(j3);
        e.push_owned_joker(j4);
        e.step(10).unwrap();
        let mask: u16 = 0b0001_1111;
        let prev = e.preview_play(mask, true);
        let mut canon = e.clone();
        for bit in 0..5 {
            canon.step(bit).unwrap();
        }
        canon.step(8).unwrap();
        e.fast_select_and_play(mask).unwrap();
        assert_eq!(
            prev.det_score,
            canon.score_f64(),
            "seed {seed} preview mismatch"
        );
        assert_eq!(
            serde_json::to_string(&e.snapshot()).unwrap(),
            serde_json::to_string(&canon.snapshot()).unwrap(),
            "seed {seed} fast vs canon mismatch"
        );
    }
}

#[test]
fn reset_in_place_and_random_rollouts_never_panic() {
    let bundle = load_bundle();
    let mut e = Engine::new(1, bundle.clone(), RunConfig::default());
    e.step(10).unwrap();
    e.step(8).unwrap();
    e.reset_in_place(777, RunConfig::default());
    let fresh = Engine::new(777, bundle.clone(), RunConfig::default());
    assert_eq!(
        serde_json::to_string(&e.snapshot()).unwrap(),
        serde_json::to_string(&fresh.snapshot()).unwrap()
    );

    // 100 random macro games across varied stakes & decks
    let decks = ["red", "blue", "yellow", "green", "black", "abandoned", "checkered", "plasma"];
    for seed in 1..=100_u64 {
        let cfg = RunConfig {
            deck_key: decks[(seed as usize) % decks.len()].to_string(),
            stake: ((seed % 8) + 1) as i32,
            ..RunConfig::default()
        };
        e.reset_in_place(seed, cfg);
        let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        for _ in 0..300 {
            if e.over() {
                break;
            }
            let m = e.gen_action_space();
            let legal: Vec<usize> = m
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v != 0)
                .map(|(i, _)| i)
                .collect();
            assert!(!legal.is_empty(), "seed {seed} deadlocked in {:?}", e.phase());
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let act = legal[((x >> 33) as usize) % legal.len()];
            e.step(act).unwrap();
        }
    }
}
