# Sim2Real v2 Audit & Resolution Report (`Balatro 1.0.1o-FULL`)

Authoritative reference: `vendor/balatro/steam-local/extracted/` (Steam `1.0.1o-FULL`, LuaJIT 2.1.1700008891) plus real client trajectories `round2` (`U4CVJVIE`) and `observer-20260420T223706` (`4WAX5M4D`).

## Verified Already 100% Aligned
- All 150 Joker IDs & metadata (`0` diffs vs `game.lua`), 30 blinds (`0` diffs), 24 tags (`0` diffs), 32 vouchers, 32 boosters, 52 consumables (except `flush_five.level_mult`, fixed below).
- `hand_eval.rs`: exhaustive check of all 4- and 5-card rank multisets across all 4 `(four_fingers, shortcut)` combinations = `0` diffs vs `misc_functions.lua:548-590`. Upgraded to zero-allocation pure-stack bitmask `evaluate_hand_refs_mask`.
- Edition keys consistent everywhere (`"e_foil"`, `"e_holo"`, `"e_polychrome"`, `"e_negative"`).
- `4WAX5M4D` (all 21 snapshots) & `U4CVJVIE` (`A1R1..A3R9`) scoring, tags, bosses, vouchers, and cashout verified exact to the chip.

## Fixed P0 Critical Discrepancies (19 / 19)
1. **Exact vanilla `CardArea:sort` hand ordering + legal reordering API** (`types.rs`, `lib.rs`, `balatro-py`): Added `original_suit` (`base.suit_nominal_original`), `CardInstance::vanilla_nominal(sort_by_suit)` (`card.lua:122-141, 950-955`, pushing `Stone Card` far right with `mult = -1000`), `HandSortMode::{RankDesc, SuitDesc}`, `sort_hand()` on draw/pack/add-to-hand (NOT on in-place suit conversions like `c_star`), plus legal `rearrange_hand(perm)`, `swap_hand_slots(a, b)`, and `set_hand_sort_mode(mode)`. Verified exact slot-by-slot match against `round2` `tick-000900`, `000950`, `001150` (`SuitDesc`), and `001500` (`RankDesc`).
2. **Arcana/Spectral pack deck shuffle isolation** (`lib.rs`): Shuffles deck with `'shuffle'` on `start_run` and `'cashout'..ante` on `cash_out` (`button_callbacks.lua:2918`); Arcana/Spectral packs draw directly from `state.deck` without corrupting `nr{ante}` blind PRNG and return unconsumed cards on close.
3. **`Cerulean Bell` forced-selection enforcement** (`lib.rs`, `scoring.rs`, `consumables.rs`, `fast_api.rs`): Enforced on discard (`action 9` and `fast_select_and_discard`), re-highlighted after consumable use / card destruction (`reassert_cerulean_bell_selection`), empty-play uses `[fpos]` (1 card), cleared on discard.
4. **`The Ox` `most_played_poker_hand` locking** (`lib.rs`, `scoring.rs`): Updates **only** on Boss Blind defeat (`state_events.lua:129-138`), not every hand.
5. **`Matador` on debuffed scoring cards** (`scoring.rs`, `fast_api.rs`): Sets `boss_triggered = true` when a scoring card is debuffed (`state_events.lua:655-656`); removed false `The Tooth` trigger in `preview_play`.
6. **`Blueprint`/`Brainstorm` debuff check per hop** (`jokers.rs`): `resolve_copy_target` rejects debuffed intermediate copycats and debuffed final targets.
7. **`Loyalty Card` timing** (`scoring.rs`): Moved `total_hands_played += 1` to **after** scoring (`state_events.lua:512, 523`), firing `X4` on exact hands 6, 12, 18, ... in both live play and `preview_play`.
8. **Strict `Card:can_use_consumeable` + `Buffoon` pack legality** (`consumables.rs`, `lib.rs`, `fast_api.rs`): Literal port of `card.lua:1523-1588` (blocks Shop `Immolate` exploit, `Aura` on editioned card, `Fool` without valid `last_tarot_planet`, `Wheel`/`Hex`/`Ectoplasm` without editionless joker, `Judgement`/`Soul`/`Wraith` at full slots, `Ankh` at full slots, non-Negative `Buffoon` pick when full).
9. **Open booster pack management actions** (`lib.rs`, `fast_api.rs`): Allows selling Jokers, selling consumables, using legal inventory consumables, and reordering Jokers while `open_pack.is_some()`.
10. **`Overstock` / `Overstock Plus` immediate shop refill** (`lib.rs`): Spawns new shop cards immediately to `shop_size` on redemption.
11. **`Clearance Sale` / `Liquidation` / `Astronomer` owned `sell_value` refresh** (`lib.rs`): Refreshes owned Jokers and consumables alongside shop cards (`card.lua:1917-1924`).
12. **Mid-blind disabling of `The Wall` / `Violet Vessel`** (`bosses.rs`): Immediately clears the blind if `score_f64 >= required_score_f64()` after lowering the target (`blind.lua:397-406`).
13. **Held `Gold Card` (`+$3`) and `Rental` (`-$3`) before interest** (`jokers.rs`, `lib.rs`): Applied to `state.money` prior to interest calculation (`state_events.lua:108, 221-222, 1191-1202`).
14. **Per-instance `To Do List`** (`jokers.rs`, `lib.rs`, `scoring.rs`, `fast_api.rs`): Rolled per instance via `pseudoseed("to_do")` on creation and end of round (`card.lua:311-323`).
15. **`The Fool` double-chain prevention** (`consumables.rs`): Updates `last_tarot_planet = Some("c_fool")` after spawning Fool's copy.
16. **Negative `Invisible Joker` & Negative `Fool`/`Emperor`/`High Priestess` at full slots** (`jokers.rs`, `consumables.rs`): Supports exact vanilla overflow/spawn semantics.
17. **`context.after` (`Ice Cream` `-5`, `Seltzer` `-1`) on debuffed hands** (`scoring.rs`): Executed outside `if !hand_debuffed`.
18. **`reset_per_round_target_cards` at run start & post-Boss** (`lib.rs`, `jokers.rs`): Called in `initialize_new_run` (all 4 suits for initial `Ancient Joker`) and after `advance_ante_state` on Boss defeat.
19. **`Flush Five` `level_mult`** (`fixtures/ruleset/balatro-1.0.1o-full.json`): Fixed `4` → `3` (`game.lua:2002`).

## Fixed High-Impact P1 Bugs
- `Pareidolia + Stone Card` (`types.rs`): returns `true` for `is_face_with_pareidolia` (`card.lua:964-970`).
- `Baseball Card` (`scoring.rs`, `fast_api.rs`): triggers on debuffed Uncommon Jokers.
- `Superposition` (`jokers.rs`): counts debuffed Aces in `scoring_hand`.
- `Vagabond` (`scoring.rs`, `jokers.rs`, `fast_api.rs`): checks pre-scoring money (post-`Tooth`/`Ox`, before deferred scoring dollars).
- `Mime`/`Red Seal` + `Reserved Parking` (`scoring.rs`, `fast_api.rs`): retriggers only when pass 1 produced an effect.
- `Midas Mask`/`Vampire` (`scoring.rs`, `fast_api.rs`): recomputes card debuffs after mid-hand enhancement mutation.
- `DNA`/`Death` (`scoring.rs`, `consumables.rs`): preserves `played_this_ante` (`The Pillar`) and `original_suit`.
- `Glass Joker` (`consumables.rs`): scales `+X0.75` on any destroyed `m_glass` card (`Hanged Man`, `Sixth Sense`, `Trading Card`, `Immolate`, `Familiar`, `Grim`, `Incantation`, glass shatter).
- `Crimson Heart` / `Perishable` (`bosses.rs`, `jokers.rs`, `lib.rs`): balanced `add_to_deck`/`remove_from_deck` on debuff toggle (`set_joker_debuffed`); Perishable ticks during `Crimson Heart` and expires before dollar payout; `Rocket` grows `+$2` before payout.
- `Amber Acorn` (`bosses.rs`, `lib.rs`): shuffles Jokers **after** `context.setting_blind`.
- Empty hand + empty deck after discard or card-destroying consumable (`lib.rs`): resolves `Mr. Bones` / `GAME_OVER` instead of softlocking.
- `$0` free shop items/packs/rerolls (`lib.rs`): affordable even when `money < bankrupt_at` (`can_afford`).
- `Telescope` (`lib.rs`): scans live visible `hand_stats` (`played > 0`), polls soulable Planet when none played.
- `Omen Globe` (`lib.rs`): uses `"ar2"` for Spectral polls.
- `Familiar`/`Grim`/`Incantation`/`Immolate`/`Sigil` (`consumables.rs`): exact RNG keys, non-Stone enhancement pool, single `pseudoshuffle` for `Immolate`, `[S, H, D, C]` for `Sigil`, `sort_id`-ordered element picks across jokers/consumables.
- `Chicot` in `add_to_deck`, `Trading Card` allowed on `The Hook`, selling `Blueprint`/`Brainstorm` copying `Luchador`/`Diet Cola`, `Troubadour` edits `base_plays` only, cost refresh on `Perkeo` Negative & stripped `Ankh`/`Invisible`, mid-blind `+hand_size` draw.
- `Top-up Tag` (`"editop"`), `Boss Tag` sets `boss_rerolled_this_ante`, bonus voucher clears `current_ante_voucher_id`, `Rare Tag` `"NOPE"` does not block subsequent `Uncommon Tag`.

## Fixed `fast_api.rs` & `balatro-vec` Parity, Hidden-Info Leaks & Speed
- **`remaining_deck_histogram`**: 3rd tuple element now returns true remaining deck count (previously returned `enh_count`, which was `0` all early game and zeroed `p_hit_flush`/`p_hit_pair_up`!).
- **Strict zero hidden-info leaks**:
  - `Amber Acorn`: `preview_play(..., true)` sorts face-down Jokers by `sort_id` and suppresses `Blueprint`/`Brainstorm` copy readout; `balatro-vec` never inspects `j.joker_id` on face-down Jokers.
  - Playing cards (`The Wheel`/`House`/`Mark`/`Fish`): `face_down` cards are never read during `n > 11` pruning, `make_keep_mask`, discard rule `(h)`, or `compute_best_visible_hand_order_for_play` (pinned at original slots).
- **`preview_play` parity**: Verified **1,000 / 1,000** random deterministic multi-Joker/multi-Boss states bit-exact (`det_score` AND `det_money`), plus `j_oops` guaranteed procs, `j_lucky_cat` expectation, `j_dna` + `j_hologram`, `The Hook` deterministic `Green`/`Ramen` decay, `deck_tallies`, and mask out-of-range bit rejection.
- **CPU speedup**: Zero-alloc `evaluate_hand_refs_mask`, zero-clone stack `sim_stats` in `preview_play`, `OnceLock` `canonical_ref_hands()`, and per-slot `base_ref` cache in `balatro-vec`.
- **Legal zero-loop hand reordering**: `compute_best_visible_hand_order_for_play` folds optimal legal `[rearrange_hand, play]` (gated by `auto_hand_order: bool`, C ABI `bvec_set_auto_hand_order`) and `[swap_hand_slots, use(c_death)]`, plus open-pack `SellJoker` / `ReplaceJokerFromPack`.
