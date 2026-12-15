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
    // Cleared Small Blind (300): Gold Card (+$3) applies BEFORE interest ($4+$3=$7 -> +$1 interest!),
    // plus $3 blind + $3 unused hands = +$10 total ($14)!
    e.step(13).unwrap();
    assert_eq!(e.money(), m_before + 10);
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

#[test]
fn vanilla_hand_sort_matches_real_round2_exact_slots_and_edge_cases() {
    let bundle = load_bundle();
    let mut e = Engine::new_from_str_seed(
        "U4CVJVIE",
        bundle.clone(),
        RunConfig {
            deck_key: "abandoned".to_string(),
            stake: 2,
            all_unlocked: true,
            ..RunConfig::default()
        },
    );
    // tick-000900 (A1 R1 initial draw, RankDesc)
    e.step(10).unwrap();
    let h1: Vec<String> = e.available().iter().map(|c| c.key()).collect();
    assert_eq!(h1, vec!["D_A", "S_T", "S_9", "C_9", "D_9", "C_8", "C_6", "C_5"]);

    // Play 9s -> tick-000950 (RankDesc)
    for &idx in &[2, 3, 4] {
        e.step(idx).unwrap();
    }
    e.step(8).unwrap();
    let h2: Vec<String> = e.available().iter().map(|c| c.key()).collect();
    assert_eq!(h2, vec!["D_A", "S_T", "C_T", "C_8", "C_6", "C_5", "S_4", "C_3"]);

    // Flush clears R1 -> shop -> buy Walkie Talkie -> R2 Big Blind
    let clubs: Vec<usize> = e
        .available()
        .iter()
        .enumerate()
        .filter(|(_, c)| c.suit == Suit::Clubs)
        .map(|(i, _)| i)
        .collect();
    for i in clubs {
        e.step(i).unwrap();
    }
    e.step(8).unwrap();
    e.step(13).unwrap();
    e.step(15).unwrap();
    e.step(70).unwrap();
    // Toggle SuitDesc -> matches tick-001150 exact slot order!
    e.set_hand_sort_mode(HandSortMode::SuitDesc);
    e.step(11).unwrap();
    let r2: Vec<String> = e.available().iter().map(|c| c.key()).collect();
    assert_eq!(r2, vec!["S_A", "S_9", "S_8", "S_2", "C_A", "C_8", "C_6", "D_7"]);

    // Finish R2 and toggle back to RankDesc -> tick-001500 exact slot order!
    let sel_keys = |eng: &mut Engine, keys: &[&str]| {
        let av = eng.available().to_vec();
        for (i, c) in av.iter().enumerate() {
            if keys.contains(&c.key().as_str()) {
                eng.step(i).unwrap();
            }
        }
    };
    sel_keys(&mut e, &["C_6", "C_8", "C_A", "D_7"]);
    e.step(9).unwrap();
    sel_keys(&mut e, &["S_2", "S_6", "S_8", "S_9", "S_A"]);
    e.step(8).unwrap();
    sel_keys(&mut e, &["C_4", "D_6", "H_2", "S_3", "S_5"]);
    e.step(8).unwrap();
    e.step(13).unwrap();
    e.step(70).unwrap();
    e.set_hand_sort_mode(HandSortMode::RankDesc);
    e.step(12).unwrap();
    let r3: Vec<String> = e.available().iter().map(|c| c.key()).collect();
    assert_eq!(r3, vec!["D_T", "C_8", "H_6", "C_6", "H_5", "C_5", "D_4", "C_3"]);

    // Verify suit_nominal_original preserved after c_star AND Stone Cards pushed far right (D > C > H > S)!
    let mut e2 = Engine::new_from_str_seed("SORTEDGE", bundle, RunConfig::default());
    e2.step(10).unwrap();
    let mut s_stone = CardInstance::new(10, Rank::Ace, Suit::Spades);
    s_stone.enhancement = Some("m_stone".into());
    let mut d_stone = CardInstance::new(11, Rank::Two, Suit::Diamonds);
    d_stone.enhancement = Some("m_stone".into());
    let mut conv_from_spade = CardInstance::new(12, Rank::King, Suit::Spades);
    conv_from_spade.suit = Suit::Diamonds; // original_suit stays Spades (0.004 > 0.001)!
    let orig_diamond = CardInstance::new(13, Rank::King, Suit::Diamonds);
    e2.state.available = vec![s_stone, orig_diamond, d_stone, conv_from_spade];
    e2.sort_hand();
    let ids: Vec<u32> = e2.available().iter().map(|c| c.card_id).collect();
    assert_eq!(ids, vec![12, 13, 11, 10]); // conv_from_spade > orig_diamond > D_stone > S_stone!
}

#[test]
fn arcana_pack_uses_cashout_deck_and_preserves_nr_rng() {
    let bundle = load_bundle();
    // Same seed: one opens an Arcana pack in R1 shop & skips; the other does NOT open it.
    // Because Arcana pack draws from `cashout1`-shuffled deck (NEVER `nr1`!), both must draw
    // the EXACT SAME initial hand in R2 Big Blind!
    let mut a = Engine::new_from_str_seed("PACKRNG1", bundle.clone(), RunConfig::default());
    let mut b = Engine::new_from_str_seed("PACKRNG1", bundle, RunConfig::default());
    for eng in [&mut a, &mut b] {
        eng.step(10).unwrap();
        eng.state.score_f64 = 500.0;
        let mut ev = Vec::new();
        let mut tr = TransitionTrace::default();
        eng.finish_blind_cleared(false, &mut ev, &mut tr);
        eng.step(13).unwrap();
    }
    let spec = a.pools.booster_by_id.get("p_arcana_normal_1").unwrap().clone();
    let pack = pools::make_booster_instance(&spec, 0, 0, false, true);
    let mut ev = Vec::new();
    let mut tr = TransitionTrace::default();
    a.open_booster_pack(pack, &mut ev, &mut tr);
    assert_eq!(a.available().len(), 8);
    assert_eq!(a.deck_len(), 44);
    a.step(36).unwrap(); // skip pack -> returns 8 cards to deck
    assert_eq!(a.deck_len(), 52);

    a.step(70).unwrap();
    a.step(11).unwrap();
    b.step(70).unwrap();
    b.step(11).unwrap();
    let ha: Vec<String> = a.available().iter().map(|c| c.key()).collect();
    let hb: Vec<String> = b.available().iter().map(|c| c.key()).collect();
    assert_eq!(ha, hb);
}

#[test]
fn order_sensitivity_and_zero_leak_hand_reordering() {
    let bundle = load_bundle();

    // 1. Mult + Glass play order: Pair of Aces (Mult left of Glass beats Glass left of Mult!)
    let mut e = Engine::new_from_str_seed("ORDTEST1", bundle.clone(), RunConfig::default());
    e.step(10).unwrap();
    let mut a_glass = CardInstance::new(1, Rank::Ace, Suit::Spades);
    a_glass.enhancement = Some("m_glass".into());
    let mut a_mult = CardInstance::new(2, Rank::Ace, Suit::Hearts);
    a_mult.enhancement = Some("m_mult".into());
    e.state.available = vec![a_glass, a_mult];
    let p_bad = e.preview_play(0b11, true);
    // Glass first: (2*2)+4 = 8 mult -> 32*8 = 256
    assert_eq!(p_bad.det_score, 256.0);
    let (perm, new_mask, p_opt) = e.compute_best_visible_hand_order_for_play(0b11).unwrap();
    // Mult first: (2+4)*2 = 12 mult -> 32*12 = 384 (+50% score!)
    assert_eq!(p_opt.det_score, 384.0);
    assert_eq!(new_mask, 0b11);
    e.rearrange_hand(&perm).unwrap();
    e.fast_select_and_play(new_mask).unwrap();
    assert_eq!(e.score_f64(), 384.0);

    // 2. Photo + Chad: K left of A in a Flush triggers Photograph 3 times instead of 1!
    let mut e2 = Engine::new_from_str_seed("ORDTEST2", bundle.clone(), RunConfig::default());
    let photo = joker_by_id(&mut e2, "j_photograph");
    let chad = joker_by_id(&mut e2, "j_hanging_chad");
    e2.push_owned_joker(photo);
    e2.push_owned_joker(chad);
    e2.step(10).unwrap();
    e2.state.available = vec![
        CardInstance::new(1, Rank::Ace, Suit::Hearts),
        CardInstance::new(2, Rank::King, Suit::Hearts),
        CardInstance::new(3, Rank::Nine, Suit::Hearts),
        CardInstance::new(4, Rank::Five, Suit::Hearts),
        CardInstance::new(5, Rank::Two, Suit::Hearts),
    ];
    let p_before = e2.preview_play(0b1_1111, true).det_score;
    let (perm2, _, p_after) = e2.compute_best_visible_hand_order_for_play(0b1_1111).unwrap();
    assert!(p_after.det_score > p_before * 3.5, "before={p_before} after={}", p_after.det_score);
    e2.rearrange_hand(&perm2).unwrap();
    assert_eq!(e2.available()[0].rank, Rank::King);
    e2.fast_select_and_play(0b1_1111).unwrap();
    assert_eq!(e2.score_f64(), p_after.det_score);

    // 3. Held order: Shoot the Moon Queen LEFT of Baron Steel King!
    let mut e3 = Engine::new_from_str_seed("ORDTEST3", bundle.clone(), RunConfig::default());
    let stm = joker_by_id(&mut e3, "j_shoot_the_moon");
    let baron = joker_by_id(&mut e3, "j_baron");
    e3.push_owned_joker(stm);
    e3.push_owned_joker(baron);
    e3.step(10).unwrap();
    let mut k_steel = CardInstance::new(2, Rank::King, Suit::Spades);
    k_steel.enhancement = Some("m_steel".into());
    e3.state.available = vec![
        CardInstance::new(1, Rank::Ace, Suit::Clubs), // played
        k_steel,                                       // default RankDesc puts King left of Queen!
        CardInstance::new(3, Rank::Queen, Suit::Hearts),
    ];
    let bad_h = e3.preview_play(0b001, true).det_score;
    let (perm3, _, opt_h) = e3.compute_best_visible_hand_order_for_play(0b001).unwrap();
    // Default: (1 * 1.5 * 1.5) + 13 = 15.25 -> 16*15.25 = 244
    // Reordered (Q left of K): (1 + 13) * 1.5 * 1.5 = 31.5 -> 16*31.5 = 504!
    assert_eq!(bad_h, 244.0);
    assert_eq!(opt_h.det_score, 504.0);
    e3.rearrange_hand(&perm3).unwrap();
    e3.fast_select_and_play(0b001).unwrap();
    assert_eq!(e3.score_f64(), 504.0);

    // 4. Death Tarot with swap_hand_slots converts junk (originally right) into target (originally left)!
    let mut e4 = Engine::new_from_str_seed("ORDTEST4", bundle.clone(), RunConfig::default());
    let death_spec = e4.pools.consumable_by_id.get("c_death").unwrap().clone();
    let sid = e4.alloc_sort_id();
    e4.push_owned_consumable(pools::make_consumable_instance(&death_spec, sid, 0, 0, false, None));
    e4.step(10).unwrap();
    let mut target_king = CardInstance::new(1, Rank::King, Suit::Hearts);
    target_king.enhancement = Some("m_steel".into());
    target_king.seal = Some("Red".into());
    let junk_two = CardInstance::new(2, Rank::Two, Suit::Clubs);
    e4.state.available = vec![target_king, junk_two];
    e4.swap_hand_slots(0, 1).unwrap();
    e4.fast_use_consumable(0, 0b11).unwrap();
    assert_eq!(e4.available()[0].rank, Rank::King);
    assert_eq!(e4.available()[0].enhancement.as_deref(), Some("m_steel"));
    assert_eq!(e4.available()[0].seal.as_deref(), Some("Red"));
    assert_eq!(e4.available()[0].original_suit, Some(Suit::Clubs)); // preserved!

    // 5. Amber Acorn anti-leak: `preview_play(..., true)` MUST NOT depend on hidden Joker permutation!
    let mut e5 = Engine::new_from_str_seed("ACORNLEAK", bundle, RunConfig::default());
    let mut j_plus = joker_by_id(&mut e5, "j_joker");
    let mut j_x3 = joker_by_id(&mut e5, "j_cavendish");
    let mut j_bp = joker_by_id(&mut e5, "j_blueprint");
    j_plus.face_down = true;
    j_x3.face_down = true;
    j_bp.face_down = true;
    e5.push_owned_joker(j_plus.clone());
    e5.push_owned_joker(j_x3.clone());
    e5.push_owned_joker(j_bp.clone());
    e5.step(10).unwrap();
    e5.state.available = vec![
        CardInstance::new(1, Rank::Ace, Suit::Spades),
        CardInstance::new(2, Rank::Ace, Suit::Hearts),
    ];
    let p_a = e5.preview_play(0b11, true).det_score;
    e5.state.jokers = vec![j_bp, j_x3, j_plus];
    let p_b = e5.preview_play(0b11, true).det_score;
    assert_eq!(p_a, p_b, "Amber Acorn face-down joker order leaked into preview_play!");
}

#[test]
fn sim2real_v2_p0_p1_regressions() {
    let bundle = load_bundle();

    // Flush Five level_mult == 3 (P0 #19)
    let ff = bundle.hand_specs.iter().find(|h| h.key == "flush_five").unwrap();
    assert_eq!(ff.level_mult, 3);

    // Pareidolia + Stone Card counts as face card (P1 #11)
    let mut st = CardInstance::new(1, Rank::Two, Suit::Clubs);
    st.enhancement = Some("m_stone".into());
    assert!(!st.is_face_with_pareidolia(false, false));
    assert!(st.is_face_with_pareidolia(true, false));

    // remaining_deck_histogram 3rd element == actual remaining deck total (NOT enh_count 0!)
    let mut eh = Engine::new_from_str_seed("HIST1234", bundle.clone(), RunConfig::default());
    eh.step(10).unwrap();
    let (suits, ranks, rem_tot) = eh.remaining_deck_histogram();
    assert_eq!(rem_tot, 44);
    assert_eq!(suits.iter().map(|&x| x as u32).sum::<u32>(), 44);
    assert_eq!(ranks.iter().map(|&x| x as u32).sum::<u32>(), 44);

    // Loyalty Card fires X4 on EXACT 6th hand (not 5th!) and matches preview_play on all 12 hands (P0 #7)
    let mut el = Engine::new_from_str_seed("LOYAL666", bundle.clone(), RunConfig::default());
    let lc = joker_by_id(&mut el, "j_loyalty_card");
    el.push_owned_joker(lc);
    el.step(10).unwrap();
    el.state.plays = 20;
    for hand_num in 1..=12 {
        el.state.score_f64 = 0.0;
        if el.state.deck.len() < 10 {
            el.state.deck = el.state.master_deck.clone();
        }
        el.state.available = vec![CardInstance::new(hand_num, Rank::Two, Suit::Clubs)];
        let pv = el.preview_play(0b1, false);
        let expected = if hand_num == 6 || hand_num == 12 { 28.0 } else { 7.0 };
        assert_eq!(pv.det_score, expected, "hand {hand_num} preview");
        el.fast_select_and_play(0b1).unwrap();
        assert_eq!(el.score_f64(), expected, "hand {hand_num} actual");
    }

    // Blueprint does NOT copy debuffed target or through debuffed intermediate copycat (P0 #6)
    let mut eb = Engine::new_from_str_seed("BPDEBUF1", bundle.clone(), RunConfig::default());
    let bp1 = joker_by_id(&mut eb, "j_blueprint");
    let mut bp2 = joker_by_id(&mut eb, "j_blueprint");
    let mut target = joker_by_id(&mut eb, "j_joker");
    target.debuffed = true;
    eb.state.jokers = vec![bp1.clone(), target.clone()];
    assert_eq!(jokers::resolve_copy_target(&eb.state.jokers, 0, |_| true), None);
    target.debuffed = false;
    bp2.debuffed = true;
    eb.state.jokers = vec![bp1, bp2, target];
    assert_eq!(jokers::resolve_copy_target(&eb.state.jokers, 0, |_| true), None);

    // Cerulean Bell enforced on discard & empty play plays [fpos] (P0 #3)
    let mut ec = Engine::new_from_str_seed("CBELL999", bundle.clone(), RunConfig::default());
    let bell = bundle.blinds.iter().find(|b| b.id == "bl_final_bell").unwrap().clone();
    ec.state.current_blind_slot = BlindSlot::Boss;
    ec.state.boss_blind = bell;
    ec.prepare_preblind_state();
    ec.step(12).unwrap();
    let fpos = ec.available().iter().position(|c| c.forced_selection).unwrap();
    let other = if fpos == 0 { 1 } else { 0 };
    assert!(ec.fast_select_and_discard(1_u16 << other).is_err());
    ec.state.selected_slots.clear();
    ec.state.selected_slots.insert(other);
    let m = ec.gen_action_space();
    assert_eq!(m[8], 0);
    assert_eq!(m[9], 0);
    // Empty selection plays ONLY [fpos] (1 card!)
    ec.state.selected_slots.clear();
    let fid = ec.available()[fpos].card_id;
    ec.step(8).unwrap();
    assert!(ec.discarded().iter().any(|c| c.card_id == fid));
    assert_eq!(ec.discarded().len(), 1);

    // Matador pays +$8 on debuffed scoring card (The Goad) and NOT on The Tooth (P0 #5)
    let mut em = Engine::new_from_str_seed("MATADOR1", bundle.clone(), RunConfig::default());
    let mat = joker_by_id(&mut em, "j_matador");
    em.push_owned_joker(mat);
    let goad = bundle.blinds.iter().find(|b| b.id == "bl_goad").unwrap().clone();
    em.state.current_blind_slot = BlindSlot::Boss;
    em.state.boss_blind = goad;
    em.prepare_preblind_state();
    em.step(12).unwrap();
    let mut sp_ace = CardInstance::new(1, Rank::Ace, Suit::Spades);
    sp_ace.debuffed = true;
    em.state.available = vec![sp_ace];
    let pv_m = em.preview_play(0b1, false);
    assert_eq!(pv_m.det_money, 8);
    let m0 = em.money();
    em.fast_select_and_play(0b1).unwrap();
    assert_eq!(em.money(), m0 + 8);

    // Shop Immolate exploit blocked, The Fool cannot double-chain (P0 #8, #15)
    let mut es = Engine::new_from_str_seed("SHOPEXP1", bundle.clone(), RunConfig::default());
    es.state.phase = Phase::Shop;
    let imm = es.pools.consumable_by_id.get("c_immolate").unwrap().clone();
    let sid = es.alloc_sort_id();
    es.push_owned_consumable(pools::make_consumable_instance(&imm, sid, 0, 0, false, None));
    assert_eq!(es.gen_action_space()[71], 0); // cannot use Immolate in Shop!
    assert!(es.fast_use_consumable(0, 0).is_err());

    es.state.consumables.clear();
    es.state.last_tarot_planet = Some("c_hermit".into());
    let fool = es.pools.consumable_by_id.get("c_fool").unwrap().clone();
    let s1 = es.alloc_sort_id();
    let s2 = es.alloc_sort_id();
    es.push_owned_consumable(pools::make_consumable_instance(&fool, s1, 0, 0, false, None));
    es.push_owned_consumable(pools::make_consumable_instance(&fool, s2, 0, 0, false, None));
    assert_eq!(es.gen_action_space()[71], 1);
    es.step(71).unwrap(); // first Fool spawns Hermit & sets last_tarot_planet = "c_fool"!
    assert_eq!(es.last_tarot_planet_id(), Some("c_fool"));
    assert_eq!(es.gen_action_space()[71], 0); // second Fool blocked!

    // Overstock immediately refills current shop + Clearance Sale updates owned sell_value (P0 #10, #11)
    let mut eo = Engine::new_from_str_seed("OVERSTK1", bundle.clone(), RunConfig::default());
    let cav = joker_by_id(&mut eo, "j_cavendish"); // base cost 4 -> sell 2
    eo.push_owned_joker(cav);
    let j_high = joker_by_id(&mut eo, "j_blueprint"); // base cost 10 -> sell 5 -> with 50% liquidation sell 2
    eo.push_owned_joker(j_high);
    assert_eq!(eo.jokers()[1].sell_value, 5);
    eo.state.money = 100;
    eo.state.phase = Phase::Shop;
    let mut ev = Vec::new();
    let mut tr = TransitionTrace::default();
    eo.enter_shop(&mut ev, &mut tr);
    assert_eq!(eo.shop_cards().len(), 2);
    let os_spec = eo.pools.voucher_by_id.get("v_overstock_norm").unwrap().clone();
    eo.state.shop_vouchers = vec![pools::make_voucher_instance(&os_spec, 0, 0)];
    eo.step(28).unwrap();
    assert_eq!(eo.shop_cards().len(), 3); // immediately refilled!
    eo.redeem_voucher_by_id("v_liquidation");
    assert_eq!(eo.jokers()[1].sell_value, 2); // refreshed!

    // Open Buffoon pack at 5/5 blocks pick until player sells a joker while pack is open! (P0 #8, #9)
    let mut ep = Engine::new_from_str_seed("PACKSEL1", bundle.clone(), RunConfig::default());
    for _ in 0..5 {
        let j = joker_by_id(&mut ep, "j_joker");
        ep.push_owned_joker(j);
    }
    ep.state.phase = Phase::Shop;
    let bspec = ep.pools.booster_by_id.get("p_buffoon_normal_1").unwrap().clone();
    let bpack = pools::make_booster_instance(&bspec, 0, 0, false, true);
    ep.open_booster_pack(bpack, &mut ev, &mut tr);
    // Ensure choice 0 is non-negative for deterministic assertion
    if let Some(ref mut op) = ep.state.open_pack {
        if let Some(ref mut j) = op.choices[0].joker {
            j.edition = None;
        }
    }
    let pm = ep.gen_action_space();
    assert_eq!(pm[31], 0); // cannot pick non-negative joker at 5/5!
    assert_eq!(pm[80], 1); // CAN sell joker slot 0 inside open pack!
    ep.step(80).unwrap();
    assert_eq!(ep.jokers().len(), 4);
    assert_eq!(ep.gen_action_space()[31], 1); // now pickable!
    ep.step(31).unwrap();
    assert_eq!(ep.jokers().len(), 5);

    // Disabling The Wall mid-blind immediately clears blind if score >= new required score (P0 #12)
    let mut ew = Engine::new_from_str_seed("WALLDIS1", bundle.clone(), RunConfig::default());
    let luch = joker_by_id(&mut ew, "j_luchador");
    ew.push_owned_joker(luch);
    let wall = bundle.blinds.iter().find(|b| b.id == "bl_wall").unwrap().clone();
    ew.state.current_blind_slot = BlindSlot::Boss;
    ew.state.boss_blind = wall;
    ew.prepare_preblind_state();
    ew.step(12).unwrap();
    assert_eq!(ew.required_score_f64(), 1200.0); // Ante 1 300 * 4
    ew.state.score_f64 = 700.0; // >= 600 (300 * 2)!
    ew.step(80).unwrap(); // sell Luchador -> disables The Wall -> instant clear!
    assert_eq!(*ew.phase(), Phase::PostBlind);

    // context.after (Ice Cream -5) ticks even on debuffed hand (The Psychic) (P0 #17)
    let mut ei = Engine::new_from_str_seed("ICEDEBF1", bundle.clone(), RunConfig::default());
    let ic = joker_by_id(&mut ei, "j_ice_cream");
    ei.push_owned_joker(ic);
    let psy = bundle.blinds.iter().find(|b| b.id == "bl_psychic").unwrap().clone();
    ei.state.current_blind_slot = BlindSlot::Boss;
    ei.state.boss_blind = psy;
    ei.prepare_preblind_state();
    ei.step(12).unwrap();
    ei.fast_select_and_play(0b1).unwrap(); // 1 card < 5 -> debuffed!
    assert_eq!(ei.score_f64(), 0.0);
    assert_eq!(ei.jokers()[0].runtime_state.get("chips").copied(), Some(95.0));

    // The Ox locks `most_played_poker_hand` until Boss Blind defeat (P0 #4)
    let mut ex = Engine::new_from_str_seed("OXHANDS1", bundle, RunConfig::default());
    ex.step(10).unwrap();
    assert_eq!(ex.state.most_played_poker_hand, "High Card");
    ex.state.available = vec![
        CardInstance::new(1, Rank::Ace, Suit::Spades),
        CardInstance::new(2, Rank::Ace, Suit::Hearts),
    ];
    ex.fast_select_and_play(0b11).unwrap(); // played Pair 1 time
    assert_eq!(ex.state.most_played_poker_hand, "High Card"); // still locked!
}

#[test]
fn preview_play_1000_random_state_fuzz_exact_parity() {
    let bundle = load_bundle();
    // Pool of strictly deterministic Jokers covering every scoring stage (before, individual, held, joker_main, other_joker, retrigger, copycat)
    let det_jokers = [
        "j_joker",
        "j_greedy_joker",
        "j_lusty_joker",
        "j_wrathful_joker",
        "j_gluttenous_joker",
        "j_jolly",
        "j_zany",
        "j_mad",
        "j_crazy",
        "j_droll",
        "j_sly",
        "j_wily",
        "j_clever",
        "j_devious",
        "j_crafty",
        "j_half",
        "j_stencil",
        "j_four_fingers",
        "j_mime",
        "j_banner",
        "j_mystic_summit",
        "j_loyalty_card",
        "j_dusk",
        "j_raised_fist",
        "j_fibonacci",
        "j_steel_joker",
        "j_scary_face",
        "j_abstract",
        "j_hack",
        "j_pareidolia",
        "j_gros_michel",
        "j_even_steven",
        "j_odd_todd",
        "j_scholar",
        "j_supernova",
        "j_ride_the_bus",
        "j_runner",
        "j_ice_cream",
        "j_dna",
        "j_splash",
        "j_blue_joker",
        "j_green_joker",
        "j_hiker",
        "j_square",
        "j_vampire",
        "j_shortcut",
        "j_hologram",
        "j_baron",
        "j_midas_mask",
        "j_photograph",
        "j_stone",
        "j_bull",
        "j_baseball",
        "j_selzer",
        "j_smiley",
        "j_ticket",
        "j_swashbuckler",
        "j_trousers",
        "j_ancient",
        "j_ramen",
        "j_walkie_talkie",
        "j_hanging_chad",
        "j_rough_gem",
        "j_onyx_agate",
        "j_arrowhead",
        "j_flower_pot",
        "j_blueprint",
        "j_wee",
        "j_idol",
        "j_seeing_double",
        "j_matador",
        "j_duo",
        "j_trio",
        "j_family",
        "j_order",
        "j_tribe",
        "j_stuntman",
        "j_brainstorm",
        "j_shoot_the_moon",
        "j_drivers_license",
        "j_bootstraps",
        "j_triboulet",
        "j_cavendish",
        "j_card_sharp",
        "j_smeared",
        "j_sock_and_buskin",
        "j_acrobat",
        "j_blackboard",
        "j_obelisk",
        "j_todo_list",
    ];
    let det_bosses = [
        None,
        Some("bl_goad"),
        Some("bl_head"),
        Some("bl_club"),
        Some("bl_window"),
        Some("bl_plant"),
        Some("bl_psychic"),
        Some("bl_flint"),
        Some("bl_eye"),
        Some("bl_mouth"),
        Some("bl_ox"),
        Some("bl_tooth"),
        Some("bl_arm"),
        Some("bl_pillar"),
        Some("bl_final_leaf"),
        Some("bl_final_heart"),
        Some("bl_final_bell"),
        Some("bl_final_acorn"),
    ];
    let enhs: [Option<&str>; 7] = [
        None,
        Some("m_bonus"),
        Some("m_mult"),
        Some("m_wild"),
        Some("m_glass"),
        Some("m_steel"),
        Some("m_gold"),
    ];
    let eds: [Option<&str>; 4] = [None, Some("e_foil"), Some("e_holo"), Some("e_polychrome")];
    let seals: [Option<&str>; 3] = [None, Some("Red"), Some("Gold")];

    let mut rng_s: u64 = 0xDEAD_BEEF_CAFE_1234;
    let mut next_u = || -> usize {
        rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng_s >> 33) as usize
    };

    let mut base_e = Engine::new(1, bundle.clone(), RunConfig::default());
    for trial in 0..1000_usize {
        let deck_key = if trial % 10 == 0 { "plasma" } else { "red" };
        base_e.reset_in_place(
            1000 + trial as u64,
            RunConfig {
                deck_key: deck_key.into(),
                ..RunConfig::default()
            },
        );
        base_e.state.money = (next_u() % 45) as i32;
        base_e.state.total_hands_played = (next_u() % 18) as i32;
        base_e.state.tarot_used_total = (next_u() % 12) as i32;
        let nj = 1 + (next_u() % 5);
        for _ in 0..nj {
            let jid = det_jokers[next_u() % det_jokers.len()];
            let mut j = joker_by_id(&mut base_e, jid);
            j.edition = eds[next_u() % eds.len()].map(str::to_string);
            if jid == "j_todo_list" {
                let ti = next_u() % 9;
                j.runtime_state.insert("todo_hand_idx".into(), ti as f64);
            }
            if next_u() % 12 == 0 {
                j.debuffed = true;
            }
            base_e.push_owned_joker(j);
        }
        // Randomly enhance/edit/seal some master_deck cards (no m_lucky since stochastic!)
        for c in base_e.state.master_deck.iter_mut() {
            if next_u() % 5 == 0 {
                c.enhancement = enhs[next_u() % enhs.len()].map(str::to_string);
            }
            if next_u() % 10 == 0 {
                c.enhancement = Some("m_stone".into());
            }
            if next_u() % 8 == 0 {
                c.edition = eds[next_u() % eds.len()].map(str::to_string);
            }
            if next_u() % 8 == 0 {
                c.seal = seals[next_u() % seals.len()].map(str::to_string);
            }
            if next_u() % 6 == 0 {
                c.played_this_ante = true;
            }
        }
        if let Some(bid) = det_bosses[next_u() % det_bosses.len()] {
            let bspec = bundle.blinds.iter().find(|b| b.id == bid).unwrap().clone();
            base_e.state.current_blind_slot = BlindSlot::Boss;
            base_e.state.boss_blind = bspec;
            base_e.prepare_preblind_state();
            base_e.step(12).unwrap();
        } else {
            base_e.step(10).unwrap();
        }
        if base_e.available().is_empty() {
            continue;
        }
        if next_u() % 3 == 0 {
            base_e.state.plays = 1; // exercise Dusk & Acrobat
        }
        if next_u() % 3 == 0 {
            base_e.state.discards = 0; // exercise Mystic Summit & Banner
        }
        let alen = base_e.available().len().min(12);
        let pick_n = 1 + (next_u() % 5.min(alen));
        let mut mask = 0_u16;
        if let Some(fp) = base_e.available().iter().position(|c| c.forced_selection) {
            mask |= 1_u16 << fp;
        }
        let mut guard = 0;
        while (mask.count_ones() as usize) < pick_n && guard < 40 {
            guard += 1;
            mask |= 1_u16 << (next_u() % alen);
        }
        let m_before = base_e.money();
        let pv = base_e.preview_play(mask, false);
        assert!(pv.legal, "trial {trial} mask {mask:#b} not legal");
        base_e.fast_select_and_play(mask).unwrap();
        assert_eq!(
            pv.det_score,
            base_e.score_f64(),
            "trial {trial} score mismatch! boss={:?} jokers={:?}",
            base_e.state.boss_blind.id,
            base_e.jokers().iter().map(|j| &j.joker_id).collect::<Vec<_>>()
        );
        assert_eq!(
            pv.det_money,
            base_e.money() - m_before,
            "trial {trial} money mismatch! boss={:?} jokers={:?}",
            base_e.state.boss_blind.id,
            base_e.jokers().iter().map(|j| &j.joker_id).collect::<Vec<_>>()
        );
    }
}

#[test]
fn v61_legal_actions_buy_and_use_preblind_sell_cons_and_obelisk() {
    let bundle = load_bundle();
    let cfg = RunConfig {
        deck_key: "red".to_string(),
        stake: 1,
        all_unlocked: true,
        ..RunConfig::default()
    };
    let mut eng = Engine::new(2026061, bundle, cfg);

    // 1. PreBlind: SellJoker, ReorderJoker, UseConsumable, SellConsumable (0..8)
    let j0 = joker_by_id(&mut eng, "j_joker");
    let j1 = joker_by_id(&mut eng, "j_blueprint");
    eng.push_owned_joker(j0);
    eng.push_owned_joker(j1);
    let c_pluto = make_consumable_instance(
        eng.pools.consumable_by_id.get("c_pluto").unwrap(),
        901,
        0,
        0,
        false,
        None,
    );
    let c_hermit = make_consumable_instance(
        eng.pools.consumable_by_id.get("c_hermit").unwrap(),
        902,
        0,
        0,
        false,
        None,
    );
    let c_justice = make_consumable_instance(
        eng.pools.consumable_by_id.get("c_justice").unwrap(),
        903,
        0,
        0,
        false,
        None,
    );
    eng.state.consumable_slot_limit = 3; // Crystal Ball
    eng.push_owned_consumable(c_pluto.clone());
    eng.push_owned_consumable(c_hermit.clone());
    eng.push_owned_consumable(c_justice.clone());
    eng.state.money = 10;

    let mask_pb = eng.gen_action_space();
    assert_eq!(mask_pb.len(), ACTION_DIM);
    assert_eq!(mask_pb[71], 1, "PreBlind must allow using Planet (slot 0)");
    assert_eq!(mask_pb[72], 1, "PreBlind must allow using Hermit (slot 1)");
    assert_eq!(mask_pb[73], 0, "PreBlind must NOT allow hand-targeting Justice");
    assert_eq!(mask_pb[96], 1, "PreBlind must allow selling consumable slot 2 (raw 96)");
    assert_eq!(mask_pb[80], 1, "PreBlind must allow selling Joker slot 0");
    assert_eq!(mask_pb[38], 1, "PreBlind must allow reordering Joker slot 1 left");

    // Reorder in PreBlind, use Pluto in PreBlind, sell slot 1 (Justice after Pluto shifted) in PreBlind
    eng.step(38).unwrap();
    assert_eq!(eng.state.jokers[0].joker_id, "j_blueprint");
    let hc_lvl0 = eng.hand_level_by_idx(0);
    eng.step(71).unwrap();
    assert_eq!(eng.hand_level_by_idx(0), hc_lvl0 + 1);
    // Sell slot 1 (Justice) via raw 27
    let m_pre = eng.money();
    eng.step(27).unwrap();
    assert!(eng.money() >= m_pre);

    // 2. Blind: SellConsumable (raw 26..=27 and 96..=101)
    eng.push_owned_consumable(c_justice.clone());
    eng.push_owned_consumable(c_pluto.clone()); // 3 consumables now!
    eng.step(10).unwrap(); // enter Small Blind
    assert_eq!(eng.state.phase, Phase::Blind);
    let mask_bl = eng.gen_action_space();
    assert_eq!(mask_bl[26], 1, "Blind must allow selling consumable slot 0");
    assert_eq!(mask_bl[96], 1, "Blind must allow selling consumable slot 2 (raw 96)");
    let c_len_b = eng.state.consumables.len();
    eng.step(96).unwrap();
    assert_eq!(eng.state.consumables.len(), c_len_b - 1);

    // 3. Shop Buy & Use at FULL 2/2 consumable slots!
    eng.state.phase = Phase::Shop;
    eng.state.consumable_slot_limit = 2;
    eng.state.consumables.truncate(2);
    assert_eq!(eng.state.consumables.len(), 2);
    eng.state.money = 30;
    eng.state.shop_cards.clear();
    let shop_mercury = make_consumable_instance(
        eng.pools.consumable_by_id.get("c_mercury").unwrap(),
        910,
        0,
        0,
        false,
        None,
    );
    let shop_emperor = make_consumable_instance(
        eng.pools.consumable_by_id.get("c_emperor").unwrap(),
        911,
        0,
        0,
        false,
        None,
    );
    let shop_justice = make_consumable_instance(
        eng.pools.consumable_by_id.get("c_justice").unwrap(),
        912,
        0,
        0,
        false,
        None,
    );
    eng.state.shop_cards.push(ShopCard {
        slot: 0,
        item: ShopItemKind::Consumable(shop_mercury),
    });
    eng.state.shop_cards.push(ShopCard {
        slot: 1,
        item: ShopItemKind::Consumable(shop_emperor),
    });
    eng.state.shop_cards.push(ShopCard {
        slot: 2,
        item: ShopItemKind::Consumable(shop_justice),
    });
    let mask_sh = eng.gen_action_space();
    assert_eq!(mask_sh[14], 0, "Regular buy into full 2/2 slots must be blocked");
    assert_eq!(mask_sh[86], 1, "Buy & Use Planet at full 2/2 slots MUST be legal!");
    assert_eq!(mask_sh[87], 0, "Buy & Use Emperor at full 2/2 slots MUST stay blocked (vanilla!)");
    assert_eq!(mask_sh[88], 0, "Buy & Use hand-targeting Justice in Shop MUST be blocked");

    let pair_lvl0 = eng.hand_level_by_idx(1);
    let m0 = eng.money();
    eng.step(86).unwrap();
    assert_eq!(eng.hand_level_by_idx(1), pair_lvl0 + 1, "Buy & Use Mercury must level Pair!");
    assert!(eng.money() < m0, "Buy & Use must deduct shop cost!");
    assert_eq!(eng.state.consumables.len(), 2, "Held consumables untouched!");

    // 4. Obelisk live most-played vs frozen Ox `most_played_poker_hand`
    eng.state.most_played_poker_hand = "High Card".to_string();
    eng.state.hand_stats.get_mut("Pair").unwrap().played = 5;
    eng.state.hand_stats.get_mut("High Card").unwrap().played = 2;
    assert_eq!(eng.most_played_hand_idx(), 0, "Ox field stays frozen until Boss defeat");
    assert_eq!(eng.live_most_played_hand_idx(), 1, "Live most played must be Pair!");
    assert!(eng.would_reset_obelisk(1), "Playing Pair (5->6) must reset Obelisk!");
    assert!(!eng.would_reset_obelisk(0), "Playing High Card (2->3 <= 5) must NOT reset Obelisk!");
}
