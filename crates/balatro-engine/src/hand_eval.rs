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

/// Exact port of `evaluate_poker_hand` + `Splash`/`Stone Card` scoring-hand augmentation
/// from `functions/misc_functions.lua` and `functions/state_events.lua`.
pub fn evaluate_hand(played: &[CardInstance], flags: &HandEvalFlags) -> HandEvalResult {
    if played.is_empty() {
        return HandEvalResult::default();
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
