//! Exact vanilla Balatro 1.0.1o poker hand evaluator (`functions/misc_functions.lua`).
//!
//! Handles:
//! - Exact scoring-card extraction (only cards forming the hand score, plus Stone cards,
//!   plus ALL played cards when `Splash` is owned).
//! - Full `contained_mask` (e.g. Full House contains Pair, Two Pair, Three of a Kind, High Card;
//!   Straight Flush contains Straight & Flush; Four of a Kind contains Three of a Kind & Pair).
//! - `Four Fingers` (4-card Flush & 4-card Straight; Straight Flush when both exist).
//! - `Shortcut` (rank gaps up to 2 in Straights, including wrapped wheel `A-2-3-4-5` / `A-2-3-5` / `A-3-4-5`).
//! - `Smeared Joker` (Hearts↔Diamonds, Spades↔Clubs).
//! - `Wild Card` (`m_wild` matches all suits unless debuffed).
//! - `Stone Card` (no rank/suit, never matches pairs/straights/flushes, always scores).

use crate::types::{CardInstance, Suit};

#[derive(Debug, Clone, Default)]
pub struct HandEvalFlags {
    pub four_fingers: bool,
    pub shortcut: bool,
    pub smeared: bool,
    pub splash: bool,
}

#[derive(Debug, Clone, Default)]
pub struct HandEvalResult {
    /// Index in `HAND_KEYS` (`0 = high_card` .. `11 = flush_five`).
    pub top_hand: usize,
    /// Bitmask of all poker hands contained in the played hand (`1 << idx`).
    pub contained_mask: u16,
    /// Sorted indices into `played` for the scoring cards (`scoring_hand`).
    pub scoring_indices: Vec<usize>,
}

impl HandEvalResult {
    #[inline]
    pub fn contains(&self, hand_idx: usize) -> bool {
        (self.contained_mask & (1_u16 << hand_idx)) != 0
    }
}

/// Find groups of cards sharing the same rank (`get_X_same(num, hand)` in `misc_functions.lua`).
/// Stone cards are excluded because they have no rank.
/// Returns groups ordered by descending rank id (matching vanilla `for i = 14, 2, -1`).
fn get_x_same(num: usize, hand: &[CardInstance], or_more: bool) -> Vec<Vec<usize>> {
    let mut by_rank: [Vec<usize>; 13] = Default::default();
    for (i, c) in hand.iter().enumerate() {
        if !c.is_stone() {
            by_rank[c.rank_index()].push(i);
        }
    }
    let mut out = Vec::new();
    for r in (0..13).rev() {
        let len = by_rank[r].len();
        if (or_more && len >= num) || (!or_more && len == num) {
            out.push(by_rank[r].clone());
        }
    }
    out
}

/// Vanilla `get_flush(hand)` supporting `Four Fingers`, `Smeared Joker`, `Wild Card`.
fn get_flush(hand: &[CardInstance], flags: &HandEvalFlags) -> Option<Vec<usize>> {
    let min_cards = if flags.four_fingers { 4 } else { 5 };
    if hand.len() < min_cards {
        return None;
    }
    for suit in [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds] {
        let mut idxs = Vec::with_capacity(hand.len());
        for (i, c) in hand.iter().enumerate() {
            if c.matches_suit(suit, flags.smeared, false, true) {
                idxs.push(i);
            }
        }
        if idxs.len() >= min_cards {
            return Some(idxs);
        }
    }
    None
}

/// Vanilla `get_straight(hand)` supporting `Four Fingers` (4-card) and `Shortcut` (gaps of 1 skipped rank).
fn get_straight(hand: &[CardInstance], flags: &HandEvalFlags) -> Option<Vec<usize>> {
    let min_len = if flags.four_fingers { 4 } else { 5 };
    if hand.len() < min_len {
        return None;
    }
    // Group card indices by vanilla id `2..=14` (index `0..=12`), ignoring Stone cards.
    let mut by_id: [Vec<usize>; 15] = Default::default();
    for (i, c) in hand.iter().enumerate() {
        if !c.is_stone() {
            let id = c.rank.vanilla_id() as usize; // 2..=14
            by_id[id].push(i);
        }
    }
    let mut best: Option<Vec<usize>> = None;
    let max_step = if flags.shortcut { 2 } else { 1 };

    // Walk descending from Ace (14) down to low Ace (1 -> id 14), matching `misc_functions.lua`.
    let mut straight_len = 0_usize;
    let mut skipped = false;
    let mut cur: Vec<usize> = Vec::new();
    let mut rank = 14_i32;
    while rank >= 1 {
        let id = if rank == 1 { 14 } else { rank as usize };
        if !by_id[id].is_empty() {
            // Avoid counting Ace twice in one straight if both high & low visited
            if rank == 1 && cur.iter().any(|&idx| hand[idx].rank.vanilla_id() == 14) {
                break;
            }
            straight_len += 1;
            skipped = false;
            cur.extend_from_slice(&by_id[id]);
        } else if max_step == 2 && straight_len > 0 && !skipped {
            skipped = true;
        } else {
            if straight_len >= min_len && best.is_none() {
                best = Some(cur.clone());
            }
            straight_len = 0;
            skipped = false;
            cur.clear();
        }
        rank -= 1;
    }
    if straight_len >= min_len && best.is_none() {
        best = Some(cur);
    }
    best.map(|mut v| {
        v.sort_unstable();
        v.dedup();
        v
    })
}

/// Vanilla `get_highest(hand)` — single highest-rank non-stone card (first leftmost on tie).
fn get_highest(hand: &[CardInstance]) -> Vec<usize> {
    let mut best: Option<(usize, i32)> = None;
    for (i, c) in hand.iter().enumerate() {
        if c.is_stone() {
            continue;
        }
        let val = c.rank.vanilla_id();
        if best.map(|(_, bv)| val > bv).unwrap_or(true) {
            best = Some((i, val));
        }
    }
    best.map(|(i, _)| vec![i]).unwrap_or_default()
}

fn union_sorted(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = a.to_vec();
    for &x in b {
        if !out.contains(&x) {
            out.push(x);
        }
    }
    out.sort_unstable();
    out
}

/// Zero-allocation stack-only hand evaluation result (for up to 16 played cards).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HandEvalMask {
    /// Index in `HAND_KEYS` (`0 = high_card` .. `11 = flush_five`).
    pub top_hand: u8,
    /// Bitmask of all poker hands contained in the played hand (`1 << idx`).
    pub contained_mask: u16,
    /// Bitmask of indices into `played` that score (`1 << i`).
    pub scoring_mask: u16,
}

impl HandEvalMask {
    #[inline]
    pub fn contains(self, hand_idx: usize) -> bool {
        (self.contained_mask & (1_u16 << hand_idx)) != 0
    }
}

/// Pure-stack, zero-allocation port of `evaluate_poker_hand` + `Splash`/`Stone Card`
/// scoring-hand augmentation for slices of up to 16 cards (`&[&CardInstance]`).
#[inline]
pub fn evaluate_hand_refs_mask(played: &[&CardInstance], flags: &HandEvalFlags) -> HandEvalMask {
    let n = played.len().min(16);
    if n == 0 {
        return HandEvalMask::default();
    }

    let mut rank_masks = [0_u16; 13];
    let mut stone_mask = 0_u16;
    let mut suit_masks = [0_u16; 4]; // [Spades, Hearts, Clubs, Diamonds]
    let min_sf = if flags.four_fingers { 4 } else { 5 };
    let check_flush = n >= min_sf;

    for i in 0..n {
        let c = played[i];
        let bit = 1_u16 << i;
        if c.is_stone() {
            stone_mask |= bit;
        } else {
            rank_masks[c.rank_index()] |= bit;
            if check_flush {
                if c.is_wild() && !c.debuffed {
                    suit_masks[0] |= bit;
                    suit_masks[1] |= bit;
                    suit_masks[2] |= bit;
                    suit_masks[3] |= bit;
                } else if flags.smeared {
                    if c.suit.is_black() {
                        suit_masks[0] |= bit;
                        suit_masks[2] |= bit;
                    } else {
                        suit_masks[1] |= bit;
                        suit_masks[3] |= bit;
                    }
                } else {
                    match c.suit {
                        Suit::Spades => suit_masks[0] |= bit,
                        Suit::Hearts => suit_masks[1] |= bit,
                        Suit::Clubs => suit_masks[2] |= bit,
                        Suit::Diamonds => suit_masks[3] |= bit,
                    }
                }
            }
        }
    }

    let mut p5 = 0_u16;
    let mut p4 = 0_u16;
    let mut p3 = 0_u16;
    let mut p2_exact = 0_u16;
    let mut p2_first = 0_u16;
    let mut p2_second = 0_u16;
    let mut highest = 0_u16;

    let mut r = 13_usize;
    while r > 0 {
        r -= 1;
        let m = rank_masks[r];
        if m == 0 {
            continue;
        }
        if highest == 0 {
            highest = 1_u16 << m.trailing_zeros();
        }
        let cnt = m.count_ones();
        if cnt >= 5 && p5 == 0 {
            p5 = m;
        }
        if cnt >= 4 && p4 == 0 {
            p4 = m;
        }
        if cnt >= 3 && p3 == 0 {
            p3 = m;
        }
        if cnt == 2 && p2_exact == 0 {
            p2_exact = m;
        }
        if cnt >= 2 {
            if p2_first == 0 {
                p2_first = m;
            } else if p2_second == 0 {
                p2_second = m;
            }
        }
    }

    let mut flush = 0_u16;
    if check_flush {
        for sm in suit_masks {
            if sm.count_ones() as usize >= min_sf {
                flush = sm;
                break;
            }
        }
    }

    let mut straight = 0_u16;
    if check_flush {
        let mut slen = 0_usize;
        let mut skipped = false;
        let mut cur = 0_u16;
        let mut rank = 14_i32;
        while rank >= 1 {
            let ri = if rank == 1 { 12 } else { (rank - 2) as usize };
            let rm = rank_masks[ri];
            if rm != 0 {
                if rank == 1 && (cur & rank_masks[12]) != 0 {
                    break;
                }
                slen += 1;
                skipped = false;
                cur |= rm;
            } else if flags.shortcut && slen > 0 && !skipped {
                skipped = true;
            } else {
                if slen >= min_sf && straight == 0 {
                    straight = cur;
                }
                slen = 0;
                skipped = false;
                cur = 0;
            }
            rank -= 1;
        }
        if slen >= min_sf && straight == 0 {
            straight = cur;
        }
    }

    let mut mask = 0_u16;
    let mut top = 255_u8;
    let mut scoring = 0_u16;

    if p5 != 0 && flush != 0 {
        mask |= 1 << 11;
        if top == 255 {
            top = 11;
            scoring = p5;
        }
    }
    if p3 != 0 && p2_exact != 0 && flush != 0 {
        mask |= 1 << 10;
        if top == 255 {
            top = 10;
            scoring = p3 | p2_exact;
        }
    }
    if p5 != 0 {
        mask |= 1 << 9;
        if top == 255 {
            top = 9;
            scoring = p5;
        }
    }
    if flush != 0 && straight != 0 {
        mask |= 1 << 8;
        if top == 255 {
            top = 8;
            scoring = flush | straight;
        }
    }
    if p4 != 0 {
        mask |= 1 << 7;
        if top == 255 {
            top = 7;
            scoring = p4;
        }
    }
    if p3 != 0 && p2_exact != 0 {
        mask |= 1 << 6;
        if top == 255 {
            top = 6;
            scoring = p3 | p2_exact;
        }
    }
    if flush != 0 {
        mask |= 1 << 5;
        if top == 255 {
            top = 5;
            scoring = flush;
        }
    }
    if straight != 0 {
        mask |= 1 << 4;
        if top == 255 {
            top = 4;
            scoring = straight;
        }
    }
    if p3 != 0 {
        mask |= 1 << 3;
        if top == 255 {
            top = 3;
            scoring = p3;
        }
    }
    if p2_second != 0 {
        mask |= 1 << 2;
        if top == 255 {
            top = 2;
            scoring = p2_first | p2_second;
        }
    }
    if p2_first != 0 {
        mask |= 1 << 1;
        if top == 255 {
            top = 1;
            scoring = p2_first;
        }
    }
    if highest != 0 || top == 255 {
        mask |= 1 << 0;
        if top == 255 {
            top = 0;
            scoring = highest;
        }
    }

    if flags.splash {
        scoring = if n >= 16 { u16::MAX } else { (1_u16 << n) - 1 };
    } else {
        scoring |= stone_mask;
    }

    HandEvalMask {
        top_hand: if top == 255 { 0 } else { top },
        contained_mask: mask,
        scoring_mask: scoring,
    }
}

/// Pure-stack, zero-allocation hand evaluation on a contiguous slice (`played.len() <= 16`).
#[inline]
pub fn evaluate_hand_mask(played: &[CardInstance], flags: &HandEvalFlags) -> HandEvalMask {
    let n = played.len().min(16);
    if n == 0 {
        return HandEvalMask::default();
    }
    let mut refs: [&CardInstance; 16] = [&played[0]; 16];
    for i in 1..n {
        refs[i] = &played[i];
    }
    evaluate_hand_refs_mask(&refs[..n], flags)
}

/// Exact port of `evaluate_poker_hand` + `Splash`/`Stone Card` scoring-hand augmentation
/// from `functions/misc_functions.lua` and `functions/state_events.lua`.
pub fn evaluate_hand(played: &[CardInstance], flags: &HandEvalFlags) -> HandEvalResult {
    if played.is_empty() {
        return HandEvalResult::default();
    }
    if played.len() <= 16 {
        let m = evaluate_hand_mask(played, flags);
        let mut scoring = Vec::with_capacity(m.scoring_mask.count_ones() as usize);
        let mut bits = m.scoring_mask;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            scoring.push(idx);
            bits &= bits - 1;
        }
        return HandEvalResult {
            top_hand: m.top_hand as usize,
            contained_mask: m.contained_mask,
            scoring_indices: scoring,
        };
    }

    let p5 = get_x_same(5, played, true);
    let p4 = get_x_same(4, played, true);
    let p3 = get_x_same(3, played, true);
    let p2_exact = get_x_same(2, played, false);
    let p2_any = get_x_same(2, played, true);
    let flush = get_flush(played, flags);
    let straight = get_straight(played, flags);
    let highest = get_highest(played);

    let mut mask: u16 = 0;
    let mut top_hand: Option<(usize, Vec<usize>)> = None;

    // 11: Flush Five
    if !p5.is_empty() && flush.is_some() {
        mask |= 1 << 11;
        top_hand.get_or_insert_with(|| (11, p5[0].clone()));
    }
    // 10: Flush House (3-of-a-kind + distinct exact pair + flush)
    if !p3.is_empty() && !p2_exact.is_empty() && flush.is_some() {
        mask |= 1 << 10;
        let fh = union_sorted(&p3[0], &p2_exact[0]);
        top_hand.get_or_insert((10, fh));
    }
    // 9: Five of a Kind
    if !p5.is_empty() {
        mask |= 1 << 9;
        top_hand.get_or_insert_with(|| (9, p5[0].clone()));
    }
    // 8: Straight Flush (vanilla `misc_functions.lua` merges `_flush` + `_straight` for Four Fingers!)
    if let (Some(ref fl), Some(ref st)) = (&flush, &straight) {
        mask |= 1 << 8;
        let sf = union_sorted(fl, st);
        top_hand.get_or_insert((8, sf));
    }
    // 7: Four of a Kind
    if !p4.is_empty() {
        mask |= 1 << 7;
        top_hand.get_or_insert_with(|| (7, p4[0].clone()));
    }
    // 6: Full House
    if !p3.is_empty() && !p2_exact.is_empty() {
        mask |= 1 << 6;
        let fh = union_sorted(&p3[0], &p2_exact[0]);
        top_hand.get_or_insert((6, fh));
    }
    // 5: Flush
    if let Some(ref fl) = flush {
        mask |= 1 << 5;
        top_hand.get_or_insert_with(|| (5, fl.clone()));
    }
    // 4: Straight
    if let Some(ref st) = straight {
        mask |= 1 << 4;
        top_hand.get_or_insert_with(|| (4, st.clone()));
    }
    // 3: Three of a Kind (vanilla `get_X_same(3)` includes 3, 4, 5 of a kind)
    if !p3.is_empty() {
        mask |= 1 << 3;
        top_hand.get_or_insert_with(|| (3, p3[0].clone()));
    }
    // 2: Two Pair (in vanilla `Two Pair` triggers when `#_2 == 2` OR (`#_3 == 1 && #_2 == 1`) i.e. 2+ distinct ranks with count >= 2!)
    if p2_any.len() >= 2 {
        mask |= 1 << 2;
        let tp = union_sorted(&p2_any[0], &p2_any[1]);
        top_hand.get_or_insert((2, tp));
    }
    // 1: Pair (any rank with count >= 2)
    if !p2_any.is_empty() {
        mask |= 1 << 1;
        top_hand.get_or_insert_with(|| (1, p2_any[0].clone()));
    }
    // 0: High Card
    if !highest.is_empty() || top_hand.is_none() {
        mask |= 1 << 0;
        top_hand.get_or_insert_with(|| (0, highest));
    }

    let (hand_idx, mut scoring) = top_hand.unwrap_or((0, Vec::new()));

    // Splash: ALL played cards score. Otherwise add Stone cards to scoring_hand.
    if flags.splash {
        scoring = (0..played.len()).collect();
    } else {
        for (i, c) in played.iter().enumerate() {
            if c.is_stone() && !scoring.contains(&i) {
                scoring.push(i);
            }
        }
        scoring.sort_unstable();
        scoring.dedup();
    }

    HandEvalResult {
        top_hand: hand_idx,
        contained_mask: mask,
        scoring_indices: scoring,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Rank;

    fn c(id: u32, r: Rank, s: Suit) -> CardInstance {
        CardInstance::new(id, r, s)
    }

    #[test]
    fn pair_scores_only_paired_cards_unless_splash_or_stone() {
        let mut stone = c(5, Rank::Two, Suit::Clubs);
        stone.enhancement = Some("m_stone".to_string());
        let hand = [
            c(1, Rank::Ace, Suit::Spades),
            c(2, Rank::Seven, Suit::Diamonds),
            c(3, Rank::Ace, Suit::Hearts),
            c(4, Rank::Four, Suit::Clubs),
            stone,
        ];
        let res = evaluate_hand(&hand, &HandEvalFlags::default());
        assert_eq!(res.top_hand, 1); // pair
        assert_eq!(res.scoring_indices, vec![0, 2, 4]); // two aces + stone card!
        assert!(res.contains(1) && res.contains(0) && !res.contains(2));

        let res_splash = evaluate_hand(
            &hand,
            &HandEvalFlags {
                splash: true,
                ..Default::default()
            },
        );
        assert_eq!(res_splash.scoring_indices, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn full_house_contains_three_two_pair_and_pair() {
        let hand = [
            c(1, Rank::King, Suit::Spades),
            c(2, Rank::King, Suit::Hearts),
            c(3, Rank::King, Suit::Diamonds),
            c(4, Rank::Five, Suit::Clubs),
            c(5, Rank::Five, Suit::Spades),
        ];
        let res = evaluate_hand(&hand, &HandEvalFlags::default());
        assert_eq!(res.top_hand, 6);
        assert!(res.contains(6) && res.contains(3) && res.contains(2) && res.contains(1));
        assert_eq!(res.scoring_indices, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn four_fingers_shortcut_and_smeared() {
        // 4 hearts + 1 spade, with gap: A-Q-J-9? Wait: 10-8-7-5 has 2 gaps (9 and 6), allowed by Shortcut!
        let hand = [
            c(1, Rank::Ten, Suit::Hearts),
            c(2, Rank::Eight, Suit::Diamonds),
            c(3, Rank::Seven, Suit::Hearts),
            c(4, Rank::Five, Suit::Diamonds),
            c(5, Rank::Two, Suit::Spades),
        ];
        let flags = HandEvalFlags {
            four_fingers: true,
            shortcut: true,
            smeared: true,
            splash: false,
        };
        let res = evaluate_hand(&hand, &flags);
        assert_eq!(res.top_hand, 8); // Straight Flush (4 red cards + 4-card shortcut straight!)
        assert_eq!(res.scoring_indices, vec![0, 1, 2, 3]);
    }
}
