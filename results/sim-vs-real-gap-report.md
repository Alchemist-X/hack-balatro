# Simulator vs Real-Client — Schema Alignment Report

- **real source**: `results/real-client-trajectories/round2/snapshots/tick-000900.json`
- **sim build**: seed=0 stake=2
- **total fields compared**: 151

## Summary

| Status | Count | % |
|---|---:|---:|
| `aligned` | 123 | 81.5% |
| `value_mismatch` | 1 | 0.7% |
| `missing_in_sim` | 12 | 7.9% |
| `missing_in_real` | 15 | 9.9% |
| `shape_mismatch` | 0 | 0.0% |

## Value mismatches (same field, different value) — 1

| Path | Real | Sim |
|---|---|---|
| `blinds.boss.effect` | `'所有黑桃牌 都被削弱'` | `'None'` |

## Missing in simulator (real has it, sim doesn't) — 12

| Path | Real | Sim |
|---|---|---|
| `hands.Five of a Kind.example` | `[['S_A', True], ['H_A', True], ['H_A', True], ['C_A', True]…` | `None` |
| `hands.Flush.example` | `[['H_A', True], ['H_K', True], ['H_T', True], ['H_5', True]…` | `None` |
| `hands.Flush Five.example` | `[['S_A', True], ['S_A', True], ['S_A', True], ['S_A', True]…` | `None` |
| `hands.Flush House.example` | `[['D_7', True], ['D_7', True], ['D_7', True], ['D_4', True]…` | `None` |
| `hands.Four of a Kind.example` | `[['S_J', True], ['H_J', True], ['C_J', True], ['D_J', True]…` | `None` |
| `hands.Full House.example` | `[['H_K', True], ['C_K', True], ['D_K', True], ['S_2', True]…` | `None` |
| `hands.High Card.example` | `[['S_A', True], ['D_Q', False], ['D_9', False], ['C_4', Fal…` | `None` |
| `hands.Pair.example` | `[['S_K', False], ['S_9', True], ['D_9', True], ['H_6', Fals…` | `None` |
| `hands.Straight.example` | `[['D_J', True], ['C_T', True], ['C_9', True], ['S_8', True]…` | `None` |
| `hands.Straight Flush.example` | `[['S_Q', True], ['S_J', True], ['S_T', True], ['S_9', True]…` | `None` |
| `hands.Three of a Kind.example` | `[['S_T', True], ['C_T', True], ['D_T', True], ['H_6', False…` | `None` |
| `hands.Two Pair.example` | `[['H_A', True], ['D_A', True], ['C_Q', False], ['H_4', True…` | `None` |

## Missing in real (sim-only extension) — 15

| Path | Real | Sim |
|---|---|---|
| `hands.Five of a Kind.visible` | `None` | `False` |
| `hands.Flush.visible` | `None` | `True` |
| `hands.Flush Five.visible` | `None` | `False` |
| `hands.Flush House.visible` | `None` | `False` |
| `hands.Four of a Kind.visible` | `None` | `True` |
| `hands.Full House.visible` | `None` | `True` |
| `hands.High Card.visible` | `None` | `True` |
| `hands.Pair.visible` | `None` | `True` |
| `hands.Straight.visible` | `None` | `True` |
| `hands.Straight Flush.visible` | `None` | `True` |
| `hands.Three of a Kind.visible` | `None` | `True` |
| `hands.Two Pair.visible` | `None` | `True` |
| `packs` | `None` | `{'cards': [], 'count': 0, 'limit': 2, 'highlighted_limit': …` |
| `shop` | `None` | `{'cards': [], 'count': 0, 'limit': 2, 'highlighted_limit': …` |
| `vouchers` | `None` | `{'cards': [], 'count': 0, 'limit': 1, 'highlighted_limit': …` |

## Shape mismatches (type differs) — 0

_none_

## Aligned (for reference)

- `ante_num`
- `blinds.big.effect`
- `blinds.big.name`
- `blinds.big.score`
- `blinds.big.status`
- `blinds.big.tag_effect`
- `blinds.big.tag_name`
- `blinds.big.type`
- `blinds.boss.name`
- `blinds.boss.score`
- `blinds.boss.status`
- `blinds.boss.tag_effect`
- `blinds.boss.tag_name`
- `blinds.boss.type`
- `blinds.small.effect`
- `blinds.small.name`
- `blinds.small.score`
- `blinds.small.status`
- `blinds.small.tag_effect`
- `blinds.small.tag_name`
- `blinds.small.type`
- `cards.cards`
- `cards.count`
- `cards.highlighted_limit`
- `cards.limit`
- `consumables.cards`
- `consumables.count`
- `consumables.highlighted_limit`
- `consumables.limit`
- `deck`
- `hand.cards`
- `hand.count`
- `hand.highlighted_limit`
- `hand.limit`
- `hands.Five of a Kind.chips`
- `hands.Five of a Kind.level`
- `hands.Five of a Kind.mult`
- `hands.Five of a Kind.order`
- `hands.Five of a Kind.played`
- `hands.Five of a Kind.played_this_round`
- … and 83 more
