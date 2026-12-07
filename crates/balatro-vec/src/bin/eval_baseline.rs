//! Fast parallel benchmark for Random Legal Macro vs Smart Heuristic baseline on held-out seeds.

use balatro_vec::candidates::MAX_CANDS;
use balatro_vec::features::{CAND_DIM, STATE_DIM, STATE_IDS_DIM};
use balatro_vec::{BalatroVecEnv, INFO_DIM};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

fn run_eval(
    ruleset: &str,
    mode: &str,
    num_seeds: usize,
    seed_offset: u64,
    num_threads: usize,
    deck: &str,
    stake: i32,
    auto_hand_order: bool,
) {
    let batch = num_seeds.min(256);
    let mut vec = BalatroVecEnv::new(ruleset, batch, num_threads, seed_offset, deck, stake, false)
        .expect("create vec env");
    vec.set_auto_hand_order(auto_hand_order);
    let mut sf = vec![0.0_f32; batch * STATE_DIM];
    let mut si = vec![0_i32; batch * STATE_IDS_DIM];
    let mut cf = vec![0.0_f32; batch * MAX_CANDS * CAND_DIM];
    let mut ci = vec![0_i32; batch * MAX_CANDS];
    let mut cm = vec![0_u8; batch * MAX_CANDS];
    let mut acts = vec![0_i32; batch];
    let mut rew = vec![0.0_f32; batch];
    let mut done = vec![0_u8; batch];
    let mut info = vec![0.0_f32; batch * INFO_DIM];

    let mut wins = 0_usize;
    let mut truncs = 0_usize;
    let mut ante_sum = 0.0_f64;
    let mut round_sum = 0.0_f64;
    let mut step_sum = 0_usize;
    let mut ante_hist: [usize; 10] = [0; 10];
    let mut boss_losses: BTreeMap<usize, usize> = BTreeMap::new();
    let mut rng_state: u64 = 0x9e3779b97f4a7c15;

    let t0 = Instant::now();
    let mut completed = 0_usize;
    while completed < num_seeds {
        let cur_n = (num_seeds - completed).min(batch);
        let seeds: Vec<u64> = (0..batch)
            .map(|i| seed_offset + (completed + i.min(cur_n - 1)) as u64)
            .collect();
        vec.reset(Some(&seeds), &mut sf, &mut si, &mut cf, &mut ci, &mut cm);
        let mut finished = vec![false; batch];
        let mut active = cur_n;
        for f in finished.iter_mut().skip(cur_n) {
            *f = true;
        }

        while active > 0 {
            if mode == "heuristic" {
                vec.heuristic_actions(&mut acts);
            } else {
                for e in 0..batch {
                    let m = &cm[e * MAX_CANDS..(e + 1) * MAX_CANDS];
                    let cnt = m.iter().filter(|&&v| v != 0).count().max(1);
                    rng_state ^= rng_state << 13;
                    rng_state ^= rng_state >> 7;
                    rng_state ^= rng_state << 17;
                    acts[e] = (rng_state as usize % cnt) as i32;
                }
            }
            vec.step(&acts, &mut sf, &mut si, &mut cf, &mut ci, &mut cm, &mut rew, &mut done, &mut info);
            for e in 0..cur_n {
                if finished[e] {
                    continue;
                }
                step_sum += 1;
                if done[e] != 0 {
                    finished[e] = true;
                    active -= 1;
                    let inf = &info[e * INFO_DIM..(e + 1) * INFO_DIM];
                    let ante = (inf[0].round() as usize).min(9);
                    let round = inf[1] as f64;
                    let won = inf[4] > 0.5;
                    let trunc = inf[7] > 0.5;
                    let boss_idx = inf[6].round() as usize;
                    if won {
                        wins += 1;
                        ante_hist[9] += 1;
                    } else {
                        ante_hist[ante] += 1;
                        *boss_losses.entry(boss_idx).or_insert(0) += 1;
                    }
                    if trunc {
                        truncs += 1;
                    }
                    ante_sum += inf[0] as f64;
                    round_sum += round;
                }
            }
        }
        completed += cur_n;
    }

    let dt = t0.elapsed().as_secs_f64();
    let wr = wins as f64 / num_seeds as f64;
    let z = 1.96_f64;
    let n = num_seeds as f64;
    let denom = 1.0 + z * z / n;
    let center = (wr + z * z / (2.0 * n)) / denom;
    let half = z * ((wr * (1.0 - wr) + z * z / (4.0 * n)) / n).sqrt() / denom;

    println!(
        "[{mode:9}] drag={auto_hand_order} seeds={num_seeds} deck={deck} stake={stake} | win_rate={wr:.4} ({wins}/{num_seeds}, 95% CI [{:.4}, {:.4}]) | mean_ante={:.2} mean_round={:.2} | trunc={truncs} | steps={step_sum} in {dt:.2}s ({:.0} macro-steps/s)",
        (center - half).max(0.0),
        (center + half).min(1.0),
        ante_sum / n,
        round_sum / n,
        step_sum as f64 / dt.max(1e-6),
    );
    print!("  loss_by_ante:");
    for a in 1..=8 {
        print!(" A{a}:{}", ante_hist[a]);
    }
    println!(" | WIN:{}", ante_hist[9]);
    let mut bl: Vec<(usize, usize)> = boss_losses.into_iter().collect();
    bl.sort_by(|a, b| b.1.cmp(&a.1));
    println!("  top_loss_boss_idx: {:?}", &bl[..bl.len().min(6)]);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let num_seeds: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let num_threads: usize = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8));
    let seed_offset: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(900_000);
    let deck = args.get(4).map(|s| s.as_str()).unwrap_or("red");
    let stake: i32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);

    let ruleset = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/ruleset/balatro-1.0.1o-full.json");
    let rpath = ruleset.to_str().unwrap();

    run_eval(rpath, "random", num_seeds.min(256), seed_offset, num_threads, deck, stake, true);
    run_eval(rpath, "heuristic", num_seeds, seed_offset, num_threads, deck, stake, false);
    run_eval(rpath, "heuristic", num_seeds, seed_offset, num_threads, deck, stake, true);
}
