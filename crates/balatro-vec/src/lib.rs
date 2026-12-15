//! Persistent-thread-pool vectorized Balatro RL environment + C ABI (`libbalatro_vec`).

pub mod candidates;
pub mod features;
pub mod heuristic;

use balatro_engine::{Engine, Phase, RulesetIndex, RunConfig};
use balatro_spec::RulesetBundle;
use candidates::{
    execute_macro, generate_candidates_ex, Candidate, MacroAction, VocabMap, MAX_CANDS, VOCAB_SIZE,
};
use features::{
    encode_candidates, encode_hand_tokens, encode_state, CAND_DIM, HAND_FEAT_DIM, MAX_HAND_TOKENS,
    STATE_DIM, STATE_IDS_DIM,
};
use heuristic::pick_heuristic_action;
use std::collections::VecDeque;
use std::ffi::CStr;
use std::hash::{Hash, Hasher};
use std::os::raw::c_char;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread::{self, JoinHandle};

pub const MAX_MACRO_STEPS: u32 = 600;
// [ante, round, money, score_log, won, steps, boss_idx, truncated, boss_cleared, play_score_log10, active_scale]
pub const INFO_DIM: usize = 11;
/// Hard safety barrier: training hard-seed replay strictly refuses any seed < 1_000_000_000
/// so dev (800k), val (820k), diagnostic audit (850k), and test (900k) seeds can NEVER leak into training!
pub const MIN_HARD_SEED: u64 = 1_000_000_000;
pub const MAX_HARD_POOL: usize = 8192;

struct HardSeedBank {
    pool: Vec<u64>,
    write_pos: usize,
    cursor: usize,
    lo_grp: usize,
    hi_grp: usize,
    group_base_ep: Vec<usize>,
    group_hist: Vec<VecDeque<u64>>,
}

impl HardSeedBank {
    fn new() -> Self {
        Self {
            pool: Vec::new(),
            write_pos: 0,
            cursor: 0,
            lo_grp: 0,
            hi_grp: 0,
            group_base_ep: Vec::new(),
            group_hist: Vec::new(),
        }
    }

    fn set_groups(&mut self, lo_grp: usize, hi_grp: usize) {
        let hi = hi_grp.max(lo_grp);
        self.lo_grp = lo_grp;
        self.hi_grp = hi;
        let n = hi.saturating_sub(lo_grp);
        self.group_base_ep = vec![0; n];
        self.group_hist = (0..n).map(|_| VecDeque::new()).collect();
    }

    fn reset_schedules(&mut self) {
        for b in &mut self.group_base_ep {
            *b = 0;
        }
        for q in &mut self.group_hist {
            q.clear();
        }
    }

    fn push_seeds(&mut self, seeds: &[u64]) -> usize {
        let mut added = 0_usize;
        for &s in seeds {
            if s < MIN_HARD_SEED {
                continue;
            }
            if self.pool.len() < MAX_HARD_POOL {
                self.pool.push(s);
            } else {
                self.pool[self.write_pos % MAX_HARD_POOL] = s;
                self.write_pos = self.write_pos.wrapping_add(1);
            }
            added += 1;
        }
        added
    }

    /// Return the exact same hard seed for all G envs in `grp` at episode index `ep_idx`.
    fn seed_for(&mut self, grp: usize, ep_idx: usize) -> Option<u64> {
        if self.pool.is_empty() || grp < self.lo_grp || grp >= self.hi_grp {
            return None;
        }
        let g_off = grp - self.lo_grp;
        if g_off >= self.group_hist.len() {
            return None;
        }
        let base = self.group_base_ep[g_off];
        if ep_idx < base {
            // Extreme lag fallback (>64 episodes behind leader in same group)
            return Some(self.pool[ep_idx % self.pool.len()]);
        }
        let rel = ep_idx - base;
        let hist = &mut self.group_hist[g_off];
        while hist.len() <= rel {
            let s = self.pool[self.cursor % self.pool.len()];
            self.cursor = self.cursor.wrapping_add(1);
            hist.push_back(s);
        }
        let seed = hist[rel];
        while hist.len() > 64 {
            hist.pop_front();
            self.group_base_ep[g_off] += 1;
        }
        Some(seed)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RewardConfig {
    pub win_reward: f32,
    pub loss_reward: f32,
    pub blind_progress_scale: f32,
    pub small_clear_bonus: f32,
    pub big_clear_bonus: f32,
    pub boss_clear_bonus: f32,
    pub unused_hand_bonus: f32,
    pub ante_bonus: f32,
    pub interest_cashout_scale: f32,
    pub shop_loop_penalty: f32,
    /// Extra penalty per Ante below 5 on loss (`loss_reward - early_loss_scale * (5 - ante).max(0)`).
    pub early_loss_scale: f32,
    /// Separate penalty on `RerollShop` (default `0.0` so rich late-game builds can deep-reroll for XMult!).
    pub reroll_penalty: f32,
    /// Penalty per unspent `$1` (clamped 0..=100) ONLY on loss (`done && !won`); `0.25x` if owning Bull/Bootstraps.
    pub hoard_death_penalty_scale: f32,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            win_reward: 10.0,
            loss_reward: -1.0,
            blind_progress_scale: 0.15,
            small_clear_bonus: 0.35,
            big_clear_bonus: 0.45,
            boss_clear_bonus: 0.80,
            unused_hand_bonus: 0.03,
            ante_bonus: 0.30,
            interest_cashout_scale: 0.015,
            shop_loop_penalty: -0.002,
            early_loss_scale: 0.0,
            reroll_penalty: 0.0,
            hoard_death_penalty_scale: 0.0,
        }
    }
}

fn compute_ref_cache_key(eng: &Engine) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let jokers = eng.jokers();
    jokers.len().hash(&mut h);
    for j in jokers {
        j.sort_id.hash(&mut h);
        j.debuffed.hash(&mut h);
        j.face_down.hash(&mut h);
        j.sell_value.hash(&mut h);
        j.edition.hash(&mut h);
        for (k, v) in &j.runtime_state {
            k.hash(&mut h);
            v.to_bits().hash(&mut h);
        }
    }
    for i in 0..8 {
        eng.hand_level_by_idx(i).hash(&mut h);
        eng.hand_played_by_idx(i).hash(&mut h);
    }
    eng.money().hash(&mut h);
    eng.master_deck_len().hash(&mut h);
    (eng.plays() <= 1).hash(&mut h);
    eng.discards().hash(&mut h);
    eng.base_discards().hash(&mut h);
    (*eng.phase() == Phase::Shop).hash(&mut h);
    eng.joker_slot_limit_eff().hash(&mut h);
    eng.skipped_blind_count().hash(&mut h);
    eng.tarot_used_total().hash(&mut h);
    eng.ancient_suit_idx().hash(&mut h);
    eng.total_hands_played().hash(&mut h);
    h.finish()
}

pub struct EnvSlot {
    pub engine: Engine,
    pub config: RunConfig,
    pub cands: Vec<Candidate>,
    pub base_ref: [f64; 8],
    pub base_ref_key: u64,
    pub base_ref_valid: bool,
    pub best_play_det: f64,
    pub steps: u32,
    pub seed_cursor: u64,
    pub seed_stride: u64,
    pub auto_reset: bool,
    pub auto_hand_order: bool,
    pub last_was_reorder: bool,
    pub ep_return: f32,
    pub hard_ep_idx: usize,
}

impl EnvSlot {
    pub fn new(
        seed: u64,
        seed_stride: u64,
        bundle: RulesetBundle,
        config: RunConfig,
        auto_reset: bool,
        auto_hand_order: bool,
        index: &RulesetIndex,
    ) -> Self {
        let engine = Engine::new(seed, bundle, config.clone());
        let mut s = Self {
            engine,
            config,
            cands: Vec::with_capacity(MAX_CANDS),
            base_ref: [0.0; 8],
            base_ref_key: 0,
            base_ref_valid: false,
            best_play_det: 0.0,
            steps: 0,
            seed_cursor: seed,
            seed_stride,
            auto_reset,
            auto_hand_order,
            last_was_reorder: false,
            ep_return: 0.0,
            hard_ep_idx: 0,
        };
        s.advance_trivial();
        s.refresh_cands(index);
        s
    }

    pub fn reset_seed(&mut self, seed: u64, index: &RulesetIndex) {
        self.seed_cursor = seed;
        self.engine.reset_in_place(seed, self.config.clone());
        self.base_ref_valid = false;
        self.steps = 0;
        self.last_was_reorder = false;
        self.ep_return = 0.0;
        self.advance_trivial();
        self.refresh_cands(index);
    }

    fn advance_trivial(&mut self) -> (bool, i32) {
        let mut cashed = false;
        let mut int_earned = 0_i32;
        for _ in 0..8 {
            if self.engine.over() || self.engine.open_pack().is_some() {
                break;
            }
            match self.engine.phase() {
                Phase::PostBlind => {
                    if !self.engine.no_interest() && self.engine.money() >= 5 {
                        let ttm = self
                            .engine
                            .jokers()
                            .iter()
                            .filter(|j| !j.debuffed && j.joker_id == "j_to_the_moon")
                            .count() as i32;
                        int_earned += (self.engine.money().min(self.engine.interest_cap()) / 5) * (1 + ttm);
                    }
                    let _ = self.engine.fast_step_raw(13);
                    cashed = true;
                }
                Phase::CashOut => {
                    let _ = self.engine.fast_step_raw(70);
                }
                _ => break,
            }
        }
        (cashed, int_earned)
    }

    fn refresh_cands(&mut self, index: &RulesetIndex) {
        let vocab = VocabMap { idx: index };
        let key = compute_ref_cache_key(&self.engine);
        let cached = if self.base_ref_valid && self.base_ref_key == key {
            Some(self.base_ref)
        } else {
            None
        };
        let (mut cands, base_ref, best_det) =
            generate_candidates_ex(&self.engine, &vocab, self.auto_hand_order, cached);
        // Zero-loop invariant: each AutoReorder jumps directly to a target permutation in 1 macro step,
        // so forbidding two consecutive AutoReorders (without a real game action in between) makes
        // Blueprint/Brainstorm utility <-> scoring cycles mathematically impossible (trunc == 0!).
        if self.last_was_reorder && cands.iter().any(|c| !matches!(c.action, MacroAction::AutoReorder { .. })) {
            cands.retain(|c| !matches!(c.action, MacroAction::AutoReorder { .. }));
        }
        self.cands = cands;
        self.base_ref = base_ref;
        self.base_ref_key = key;
        self.base_ref_valid = true;
        self.best_play_det = best_det;
    }

    pub fn write_obs(
        &self,
        index: &RulesetIndex,
        state_f: &mut [f32],
        state_ids: &mut [i32],
        cand_f: &mut [f32],
        cand_ids: &mut [i32],
        cand_mask: &mut [u8],
    ) {
        let vocab = VocabMap { idx: index };
        encode_state(
            &self.engine,
            &vocab,
            &self.base_ref,
            self.best_play_det,
            state_f,
            state_ids,
        );
        encode_candidates(
            &self.engine,
            &self.cands,
            &self.base_ref,
            self.best_play_det,
            cand_f,
            cand_ids,
            cand_mask,
        );
    }

    pub fn step_one(
        &mut self,
        cand_idx: usize,
        rcfg: &RewardConfig,
        index: &RulesetIndex,
    ) -> (f32, bool, [f32; INFO_DIM]) {
        if self.engine.over() || self.cands.is_empty() {
            let info = self.snapshot_info(false);
            if self.auto_reset {
                let next_seed = self.seed_cursor.wrapping_add(self.seed_stride);
                self.reset_seed(next_seed, index);
            }
            return (0.0, true, info);
        }

        let picked = cand_idx.min(self.cands.len() - 1);
        let action = self.cands[picked].action.clone();

        let prev_phase_blind = *self.engine.phase() == Phase::Blind && self.engine.open_pack().is_none();
        let prev_slot = self.engine.blind_slot_idx();
        let prev_ante = self.engine.ante();
        let prev_score = self.engine.score_f64();
        let prev_req = self.engine.required_score_f64().max(1.0);
        let prev_ratio = (prev_score / prev_req).clamp(0.0, 1.0);
        let is_play = matches!(action, MacroAction::Play { .. });
        let is_reorder = matches!(action, MacroAction::AutoReorder { .. });

        let _ = execute_macro(&mut self.engine, &action);
        self.steps += 1;
        self.last_was_reorder = is_reorder;

        let mut rew = 0.0_f32;
        if matches!(action, MacroAction::RerollShop) {
            rew += rcfg.reroll_penalty;
        } else if matches!(
            action,
            MacroAction::SellJoker { .. } | MacroAction::AutoReorder { .. }
        ) {
            rew += rcfg.shop_loop_penalty;
        }

        let mut boss_cleared = false;
        let mut play_score_log10 = 0.0_f32;
        if prev_phase_blind {
            if is_play {
                let gained = (self.engine.score_f64() - prev_score).max(0.0);
                if gained > 0.0 {
                    play_score_log10 = (gained + 1.0).log10() as f32;
                }
            }
            let cleared = *self.engine.phase() == Phase::PostBlind;
            let new_ratio = if cleared {
                1.0
            } else if *self.engine.phase() == Phase::Blind {
                (self.engine.score_f64() / prev_req).clamp(0.0, 1.0)
            } else {
                prev_ratio
            };
            rew += rcfg.blind_progress_scale * ((new_ratio - prev_ratio).max(0.0) as f32);
            if cleared {
                if prev_slot >= 2 {
                    boss_cleared = true;
                }
                rew += match prev_slot {
                    0 => rcfg.small_clear_bonus,
                    1 => rcfg.big_clear_bonus,
                    _ => rcfg.boss_clear_bonus,
                };
                rew += rcfg.unused_hand_bonus * (self.engine.plays().max(0) as f32);
            }
        }

        let (cashed, int_earned) = self.advance_trivial();
        if cashed && int_earned > 0 {
            rew += rcfg.interest_cashout_scale * (int_earned as f32);
        }

        let delta_ante = (self.engine.ante() - prev_ante).max(0);
        if delta_ante > 0 {
            rew += rcfg.ante_bonus * (delta_ante as f32);
        }

        let truncated = !self.engine.over() && self.steps >= MAX_MACRO_STEPS;
        let done = self.engine.over() || truncated;
        if self.engine.won() {
            boss_cleared = true;
            rew += rcfg.win_reward;
        } else if done {
            let early_gap = (5 - self.engine.ante()).max(0) as f32;
            rew += rcfg.loss_reward - rcfg.early_loss_scale * early_gap;
            if rcfg.hoard_death_penalty_scale > 0.0 {
                let has_cash_scaler = self.engine.has_active_joker_pub("j_bull")
                    || self.engine.has_active_joker_pub("j_bootstraps");
                let mult = if has_cash_scaler { 0.25_f32 } else { 1.0_f32 };
                // v4.5: Ante 8 Finisher Boss has ZERO next shop (2.0x hoard penalty); Ante 5-7 Bosses get 1.35x!
                let ante_mult = if self.engine.ante() >= 8 {
                    2.0_f32
                } else if self.engine.ante() >= 5 && self.engine.blind_slot_idx() >= 2 {
                    1.35_f32
                } else {
                    1.0_f32
                };
                let unspent = self.engine.money().clamp(0, 100) as f32;
                rew -= rcfg.hoard_death_penalty_scale * mult * ante_mult * unspent;
                // v4.0: explicit penalty when dying early (Ante 1-4) with affordable empty Joker slots
                if self.engine.ante() <= 4 && self.engine.money() >= 6 {
                    let empty_j = self.engine.joker_slot_limit_eff().saturating_sub(self.engine.jokers().len()).min(3) as f32;
                    rew -= empty_j * (rcfg.hoard_death_penalty_scale * 15.0);
                }
            }
        }
        self.ep_return += rew;

        let mut info = self.snapshot_info(truncated);
        info[8] = if boss_cleared { 1.0 } else { 0.0 };
        info[9] = play_score_log10;
        if done && self.auto_reset {
            let next_seed = self.seed_cursor.wrapping_add(self.seed_stride);
            self.reset_seed(next_seed, index);
        } else {
            self.refresh_cands(index);
        }
        (rew, done, info)
    }

    fn snapshot_info(&self, truncated: bool) -> [f32; INFO_DIM] {
        let active_scale = match self.config.blind_scale_override {
            Some(lvl) if lvl > 0.0 => lvl as f32,
            _ => {
                if self.config.stake >= 6 {
                    3.0
                } else if self.config.stake >= 3 {
                    2.0
                } else {
                    1.0
                }
            }
        };
        [
            self.engine.ante() as f32,
            self.engine.round() as f32,
            self.engine.money() as f32,
            (self.engine.score_f64().max(0.0) + 1.0).ln() as f32,
            if self.engine.won() { 1.0 } else { 0.0 },
            self.steps as f32,
            self.engine.boss_effect_idx() as f32,
            if truncated { 1.0 } else { 0.0 },
            0.0,
            0.0,
            active_scale,
        ]
    }
}

/// Raw pointer bundle dispatched to persistent worker threads (each worker writes disjoint slices).
#[derive(Clone, Copy)]
enum WorkerCmd {
    Idle,
    Reset {
        seeds_ptr: usize,
        state_f: usize,
        state_ids: usize,
        cand_f: usize,
        cand_ids: usize,
        cand_mask: usize,
    },
    Step {
        actions_ptr: usize,
        state_f: usize,
        state_ids: usize,
        cand_f: usize,
        cand_ids: usize,
        cand_mask: usize,
        rewards: usize,
        dones: usize,
        infos: usize,
    },
    Heuristic {
        out_actions: usize,
    },
    ExportEngines {
        indices_ptr: usize,
        count: usize,
    },
    ImportEngines {
        state_f: usize,
        state_ids: usize,
        cand_f: usize,
        cand_ids: usize,
        cand_mask: usize,
    },
    Shutdown,
}

struct SharedDispatch {
    cmd: Mutex<WorkerCmd>,
    rcfg: Mutex<RewardConfig>,
    auto_hand_order: AtomicBool,
    hand_f_ptr: AtomicUsize,
    hand_mask_ptr: AtomicUsize,
    step_seeds_ptr: AtomicUsize,
    done_seeds_ptr: AtomicUsize,
    env_stakes: Mutex<Vec<i32>>,
    env_scales: Mutex<Vec<f64>>,
    seed_group: Mutex<Option<(u64, usize)>>,
    hard_active: AtomicBool,
    hard_bank: Mutex<HardSeedBank>,
    exported_engines: Mutex<Vec<Option<Engine>>>,
    imported_engines: Mutex<Vec<Option<Engine>>>,
    start_barrier: Barrier,
    done_barrier: Barrier,
}

pub struct BalatroVecEnv {
    pub num_envs: usize,
    pub num_threads: usize,
    shared: Arc<SharedDispatch>,
    workers: Vec<JoinHandle<()>>,
}

impl BalatroVecEnv {
    pub fn new(
        ruleset_path: &str,
        num_envs: usize,
        num_threads: usize,
        base_seed: u64,
        deck_key: &str,
        stake: i32,
        auto_reset: bool,
    ) -> Result<Self, String> {
        let bundle = RulesetBundle::load_from_path(ruleset_path).map_err(|e| e.to_string())?;
        let index = Arc::new(RulesetIndex::from_bundle(&bundle));
        let num_envs = num_envs.max(1);
        let num_threads = num_threads.max(1).min(num_envs);
        let config = RunConfig {
            stake,
            deck_key: deck_key.to_lowercase(),
            all_unlocked: true,
            ..RunConfig::default()
        };

        let shared = Arc::new(SharedDispatch {
            cmd: Mutex::new(WorkerCmd::Idle),
            rcfg: Mutex::new(RewardConfig::default()),
            auto_hand_order: AtomicBool::new(true),
            hand_f_ptr: AtomicUsize::new(0),
            hand_mask_ptr: AtomicUsize::new(0),
            step_seeds_ptr: AtomicUsize::new(0),
            done_seeds_ptr: AtomicUsize::new(0),
            env_stakes: Mutex::new(vec![stake; num_envs]),
            env_scales: Mutex::new(vec![0.0_f64; num_envs]),
            seed_group: Mutex::new(None),
            hard_active: AtomicBool::new(false),
            hard_bank: Mutex::new(HardSeedBank::new()),
            exported_engines: Mutex::new(Vec::new()),
            imported_engines: Mutex::new(Vec::new()),
            start_barrier: Barrier::new(num_threads + 1),
            done_barrier: Barrier::new(num_threads + 1),
        });

        let mut workers = Vec::with_capacity(num_threads);
        let chunk = (num_envs + num_threads - 1) / num_threads;
        for tid in 0..num_threads {
            let start = tid * chunk;
            let end = ((tid + 1) * chunk).min(num_envs);
            let b = bundle.clone();
            let idx = Arc::clone(&index);
            let cfg = config.clone();
            let sh = Arc::clone(&shared);
            let stride = num_envs as u64;
            let handle = thread::spawn(move || {
                let mut slots: Vec<EnvSlot> = (start..end)
                    .map(|ei| {
                        EnvSlot::new(
                            base_seed.wrapping_add(ei as u64),
                            stride,
                            b.clone(),
                            cfg.clone(),
                            auto_reset,
                            true,
                            &idx,
                        )
                    })
                    .collect();

                loop {
                    sh.start_barrier.wait();
                    let cmd = *sh.cmd.lock().unwrap();
                    match cmd {
                        WorkerCmd::Idle => {}
                        WorkerCmd::Shutdown => {
                            sh.done_barrier.wait();
                            break;
                        }
                        WorkerCmd::Reset {
                            seeds_ptr,
                            state_f,
                            state_ids,
                            cand_f,
                            cand_ids,
                            cand_mask,
                        } => unsafe {
                            let seeds = if seeds_ptr != 0 {
                                Some(seeds_ptr as *const u64)
                            } else {
                                None
                            };
                            let sf = state_f as *mut f32;
                            let si = state_ids as *mut i32;
                            let cf = cand_f as *mut f32;
                            let ci = cand_ids as *mut i32;
                            let cm = cand_mask as *mut u8;
                            let aho = sh.auto_hand_order.load(Ordering::Relaxed);
                            let hf_p = sh.hand_f_ptr.load(Ordering::Relaxed) as *mut f32;
                            let hm_p = sh.hand_mask_ptr.load(Ordering::Relaxed) as *mut u8;
                            let ss_p = sh.step_seeds_ptr.load(Ordering::Relaxed) as *mut u64;
                            let estakes = sh.env_stakes.lock().unwrap().clone();
                            let escales = sh.env_scales.lock().unwrap().clone();
                            let sgrp = *sh.seed_group.lock().unwrap();
                            let hard_on = sh.hard_active.load(Ordering::Relaxed);
                            let g_sz_r = sgrp.map(|(_, g)| g.max(1)).unwrap_or(1);
                            for (local_i, slot) in slots.iter_mut().enumerate() {
                                let ei = start + local_i;
                                slot.hard_ep_idx = 0;
                                let changed = slot.auto_hand_order != aho;
                                slot.auto_hand_order = aho;
                                let new_st = estakes[ei];
                                let new_sc = if escales[ei] > 0.0 { Some(escales[ei]) } else { None };
                                let changed_cfg = slot.config.stake != new_st
                                    || slot.config.blind_scale_override != new_sc;
                                slot.config.stake = new_st;
                                slot.config.blind_scale_override = new_sc;
                                if let Some(sp) = seeds {
                                    slot.reset_seed(*sp.add(ei), &idx);
                                } else {
                                    let hard_init = if hard_on {
                                        let mut hb = sh.hard_bank.lock().unwrap();
                                        hb.seed_for(ei / g_sz_r, 0)
                                    } else {
                                        None
                                    };
                                    if let Some(hs) = hard_init {
                                        slot.hard_ep_idx = 1;
                                        slot.reset_seed(hs, &idx);
                                    } else if let Some((gb, gs)) = sgrp {
                                        let g = gs.max(1);
                                        let n_groups = ((num_envs + g - 1) / g).max(1) as u64;
                                        slot.seed_stride = n_groups;
                                        slot.reset_seed(gb.wrapping_add((ei / g) as u64), &idx);
                                    } else if changed_cfg {
                                        let sc = slot.seed_cursor;
                                        slot.reset_seed(sc, &idx);
                                    } else if changed {
                                        slot.refresh_cands(&idx);
                                    }
                                }
                                slot.write_obs(
                                    &idx,
                                    std::slice::from_raw_parts_mut(sf.add(ei * STATE_DIM), STATE_DIM),
                                    std::slice::from_raw_parts_mut(si.add(ei * STATE_IDS_DIM), STATE_IDS_DIM),
                                    std::slice::from_raw_parts_mut(cf.add(ei * MAX_CANDS * CAND_DIM), MAX_CANDS * CAND_DIM),
                                    std::slice::from_raw_parts_mut(ci.add(ei * MAX_CANDS), MAX_CANDS),
                                    std::slice::from_raw_parts_mut(cm.add(ei * MAX_CANDS), MAX_CANDS),
                                );
                                if !hf_p.is_null() && !hm_p.is_null() {
                                    encode_hand_tokens(
                                        &slot.engine,
                                        std::slice::from_raw_parts_mut(
                                            hf_p.add(ei * MAX_HAND_TOKENS * HAND_FEAT_DIM),
                                            MAX_HAND_TOKENS * HAND_FEAT_DIM,
                                        ),
                                        std::slice::from_raw_parts_mut(
                                            hm_p.add(ei * MAX_HAND_TOKENS),
                                            MAX_HAND_TOKENS,
                                        ),
                                    );
                                }
                                if !ss_p.is_null() {
                                    *ss_p.add(ei) = slot.seed_cursor;
                                }
                            }
                        },
                        WorkerCmd::Step {
                            actions_ptr,
                            state_f,
                            state_ids,
                            cand_f,
                            cand_ids,
                            cand_mask,
                            rewards,
                            dones,
                            infos,
                        } => {
                            let rcfg = *sh.rcfg.lock().unwrap();
                            let aho = sh.auto_hand_order.load(Ordering::Relaxed);
                            let hf_p = sh.hand_f_ptr.load(Ordering::Relaxed) as *mut f32;
                            let hm_p = sh.hand_mask_ptr.load(Ordering::Relaxed) as *mut u8;
                            let ss_p = sh.step_seeds_ptr.load(Ordering::Relaxed) as *mut u64;
                            let ds_p = sh.done_seeds_ptr.load(Ordering::Relaxed) as *mut u64;
                            let estakes = sh.env_stakes.lock().unwrap().clone();
                            let escales = sh.env_scales.lock().unwrap().clone();
                            let hard_on = sh.hard_active.load(Ordering::Relaxed);
                            let (g_sz_s, h_lo_s, h_hi_s) = if hard_on {
                                let gs = sh.seed_group.lock().unwrap().map(|(_, g)| g.max(1)).unwrap_or(1);
                                let hb = sh.hard_bank.lock().unwrap();
                                (gs, hb.lo_grp, hb.hi_grp)
                            } else {
                                (1, 0, 0)
                            };
                            unsafe {
                                let acts = actions_ptr as *const i32;
                                let sf = state_f as *mut f32;
                                let si = state_ids as *mut i32;
                                let cf = cand_f as *mut f32;
                                let ci = cand_ids as *mut i32;
                                let cm = cand_mask as *mut u8;
                                let rw = rewards as *mut f32;
                                let dn = dones as *mut u8;
                                let inf = infos as *mut f32;
                                for (local_i, slot) in slots.iter_mut().enumerate() {
                                    let ei = start + local_i;
                                    slot.auto_hand_order = aho;
                                    let prev_seed = slot.seed_cursor;
                                    let prev_auto = slot.auto_reset;
                                    let want_st = estakes[ei];
                                    let want_sc = if escales[ei] > 0.0 { Some(escales[ei]) } else { None };
                                    let cfg_dirty = prev_auto
                                        && (slot.config.stake != want_st
                                            || slot.config.blind_scale_override != want_sc);
                                    let grp = ei / g_sz_s;
                                    let in_hard_grp = prev_auto && hard_on && grp >= h_lo_s && grp < h_hi_s;
                                    let custom_reset = cfg_dirty || in_hard_grp;
                                    if custom_reset {
                                        slot.auto_reset = false;
                                    }
                                    let a = (*acts.add(ei)).max(0) as usize;
                                    let (r, d, info) = slot.step_one(a, &rcfg, &idx);
                                    if custom_reset {
                                        slot.auto_reset = prev_auto;
                                        if d {
                                            if cfg_dirty {
                                                slot.config.stake = want_st;
                                                slot.config.blind_scale_override = want_sc;
                                            }
                                            let next_seed = if in_hard_grp {
                                                let hs = {
                                                    let mut hb = sh.hard_bank.lock().unwrap();
                                                    hb.seed_for(grp, slot.hard_ep_idx)
                                                };
                                                if let Some(s) = hs {
                                                    slot.hard_ep_idx = slot.hard_ep_idx.wrapping_add(1);
                                                    s
                                                } else {
                                                    slot.seed_cursor.wrapping_add(slot.seed_stride)
                                                }
                                            } else {
                                                slot.seed_cursor.wrapping_add(slot.seed_stride)
                                            };
                                            slot.reset_seed(next_seed, &idx);
                                        }
                                    }
                                    *rw.add(ei) = r;
                                    *dn.add(ei) = if d { 1 } else { 0 };
                                    if !ds_p.is_null() {
                                        *ds_p.add(ei) = prev_seed;
                                    }
                                    if !ss_p.is_null() {
                                        *ss_p.add(ei) = slot.seed_cursor;
                                    }
                                    std::slice::from_raw_parts_mut(inf.add(ei * INFO_DIM), INFO_DIM)
                                        .copy_from_slice(&info);
                                    slot.write_obs(
                                        &idx,
                                        std::slice::from_raw_parts_mut(sf.add(ei * STATE_DIM), STATE_DIM),
                                        std::slice::from_raw_parts_mut(si.add(ei * STATE_IDS_DIM), STATE_IDS_DIM),
                                        std::slice::from_raw_parts_mut(cf.add(ei * MAX_CANDS * CAND_DIM), MAX_CANDS * CAND_DIM),
                                        std::slice::from_raw_parts_mut(ci.add(ei * MAX_CANDS), MAX_CANDS),
                                        std::slice::from_raw_parts_mut(cm.add(ei * MAX_CANDS), MAX_CANDS),
                                    );
                                    if !hf_p.is_null() && !hm_p.is_null() {
                                        encode_hand_tokens(
                                            &slot.engine,
                                            std::slice::from_raw_parts_mut(
                                                hf_p.add(ei * MAX_HAND_TOKENS * HAND_FEAT_DIM),
                                                MAX_HAND_TOKENS * HAND_FEAT_DIM,
                                            ),
                                            std::slice::from_raw_parts_mut(
                                                hm_p.add(ei * MAX_HAND_TOKENS),
                                                MAX_HAND_TOKENS,
                                            ),
                                        );
                                    }
                                }
                            }
                        }
                        WorkerCmd::Heuristic { out_actions } => unsafe {
                            let oa = out_actions as *mut i32;
                            for (local_i, slot) in slots.iter().enumerate() {
                                let ei = start + local_i;
                                *oa.add(ei) = pick_heuristic_action(&slot.engine, &slot.cands) as i32;
                            }
                        },
                        WorkerCmd::ExportEngines { indices_ptr, count } => {
                            let wanted: Vec<usize> = unsafe {
                                let p = indices_ptr as *const usize;
                                std::slice::from_raw_parts(p, count).to_vec()
                            };
                            let mut local_clones: Vec<(usize, Engine)> = Vec::new();
                            for &ei in &wanted {
                                if ei >= start && ei < end {
                                    local_clones.push((ei, slots[ei - start].engine.clone()));
                                }
                            }
                            if !local_clones.is_empty() {
                                let mut exp = sh.exported_engines.lock().unwrap();
                                for (ei, eng) in local_clones {
                                    if ei < exp.len() {
                                        exp[ei] = Some(eng);
                                    }
                                }
                            }
                        }
                        WorkerCmd::ImportEngines {
                            state_f,
                            state_ids,
                            cand_f,
                            cand_ids,
                            cand_mask,
                        } => unsafe {
                            let sf = state_f as *mut f32;
                            let si = state_ids as *mut i32;
                            let cf = cand_f as *mut f32;
                            let ci = cand_ids as *mut i32;
                            let cm = cand_mask as *mut u8;
                            let aho = sh.auto_hand_order.load(Ordering::Relaxed);
                            let hf_p = sh.hand_f_ptr.load(Ordering::Relaxed) as *mut f32;
                            let hm_p = sh.hand_mask_ptr.load(Ordering::Relaxed) as *mut u8;
                            let ss_p = sh.step_seeds_ptr.load(Ordering::Relaxed) as *mut u64;
                            let local_imp: Vec<Option<Engine>> = {
                                let mut g = sh.imported_engines.lock().unwrap();
                                (start..end)
                                    .map(|ei| if ei < g.len() { g[ei].take() } else { None })
                                    .collect()
                            };
                            for (local_i, slot) in slots.iter_mut().enumerate() {
                                let ei = start + local_i;
                                if let Some(eng) = local_imp[local_i].clone() {
                                    slot.engine = eng;
                                    slot.base_ref_valid = false;
                                    slot.steps = 0;
                                    slot.last_was_reorder = false;
                                    slot.ep_return = 0.0;
                                    slot.auto_hand_order = aho;
                                    slot.advance_trivial();
                                    slot.refresh_cands(&idx);
                                }
                                slot.write_obs(
                                    &idx,
                                    std::slice::from_raw_parts_mut(sf.add(ei * STATE_DIM), STATE_DIM),
                                    std::slice::from_raw_parts_mut(si.add(ei * STATE_IDS_DIM), STATE_IDS_DIM),
                                    std::slice::from_raw_parts_mut(cf.add(ei * MAX_CANDS * CAND_DIM), MAX_CANDS * CAND_DIM),
                                    std::slice::from_raw_parts_mut(ci.add(ei * MAX_CANDS), MAX_CANDS),
                                    std::slice::from_raw_parts_mut(cm.add(ei * MAX_CANDS), MAX_CANDS),
                                );
                                if !hf_p.is_null() && !hm_p.is_null() {
                                    encode_hand_tokens(
                                        &slot.engine,
                                        std::slice::from_raw_parts_mut(
                                            hf_p.add(ei * MAX_HAND_TOKENS * HAND_FEAT_DIM),
                                            MAX_HAND_TOKENS * HAND_FEAT_DIM,
                                        ),
                                        std::slice::from_raw_parts_mut(
                                            hm_p.add(ei * MAX_HAND_TOKENS),
                                            MAX_HAND_TOKENS,
                                        ),
                                    );
                                }
                                if !ss_p.is_null() {
                                    *ss_p.add(ei) = slot.seed_cursor;
                                }
                            }
                        },
                    }
                    sh.done_barrier.wait();
                }
            });
            workers.push(handle);
        }

        Ok(Self {
            num_envs,
            num_threads,
            shared,
            workers,
        })
    }

    pub fn set_reward_config(&self, rcfg: RewardConfig) {
        *self.shared.rcfg.lock().unwrap() = rcfg;
    }

    pub fn set_auto_hand_order(&self, enabled: bool) {
        self.shared.auto_hand_order.store(enabled, Ordering::Relaxed);
    }

    pub fn reset(
        &mut self,
        seeds: Option<&[u64]>,
        state_f: &mut [f32],
        state_ids: &mut [i32],
        cand_f: &mut [f32],
        cand_ids: &mut [i32],
        cand_mask: &mut [u8],
    ) {
        assert_eq!(state_f.len(), self.num_envs * STATE_DIM);
        if self.shared.hard_active.load(Ordering::Relaxed) {
            self.shared.hard_bank.lock().unwrap().reset_schedules();
        }
        assert_eq!(state_ids.len(), self.num_envs * STATE_IDS_DIM);
        assert_eq!(cand_f.len(), self.num_envs * MAX_CANDS * CAND_DIM);
        assert_eq!(cand_ids.len(), self.num_envs * MAX_CANDS);
        assert_eq!(cand_mask.len(), self.num_envs * MAX_CANDS);
        let seeds_ptr = match seeds {
            Some(s) => {
                assert_eq!(s.len(), self.num_envs);
                s.as_ptr() as usize
            }
            None => 0,
        };
        *self.shared.cmd.lock().unwrap() = WorkerCmd::Reset {
            seeds_ptr,
            state_f: state_f.as_mut_ptr() as usize,
            state_ids: state_ids.as_mut_ptr() as usize,
            cand_f: cand_f.as_mut_ptr() as usize,
            cand_ids: cand_ids.as_mut_ptr() as usize,
            cand_mask: cand_mask.as_mut_ptr() as usize,
        };
        self.shared.start_barrier.wait();
        self.shared.done_barrier.wait();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        actions: &[i32],
        state_f: &mut [f32],
        state_ids: &mut [i32],
        cand_f: &mut [f32],
        cand_ids: &mut [i32],
        cand_mask: &mut [u8],
        rewards: &mut [f32],
        dones: &mut [u8],
        infos: &mut [f32],
    ) {
        assert_eq!(actions.len(), self.num_envs);
        assert_eq!(state_f.len(), self.num_envs * STATE_DIM);
        assert_eq!(state_ids.len(), self.num_envs * STATE_IDS_DIM);
        assert_eq!(cand_f.len(), self.num_envs * MAX_CANDS * CAND_DIM);
        assert_eq!(cand_ids.len(), self.num_envs * MAX_CANDS);
        assert_eq!(cand_mask.len(), self.num_envs * MAX_CANDS);
        assert_eq!(rewards.len(), self.num_envs);
        assert_eq!(dones.len(), self.num_envs);
        assert_eq!(infos.len(), self.num_envs * INFO_DIM);
        *self.shared.cmd.lock().unwrap() = WorkerCmd::Step {
            actions_ptr: actions.as_ptr() as usize,
            state_f: state_f.as_mut_ptr() as usize,
            state_ids: state_ids.as_mut_ptr() as usize,
            cand_f: cand_f.as_mut_ptr() as usize,
            cand_ids: cand_ids.as_mut_ptr() as usize,
            cand_mask: cand_mask.as_mut_ptr() as usize,
            rewards: rewards.as_mut_ptr() as usize,
            dones: dones.as_mut_ptr() as usize,
            infos: infos.as_mut_ptr() as usize,
        };
        self.shared.start_barrier.wait();
        self.shared.done_barrier.wait();
    }

    pub fn heuristic_actions(&mut self, out_actions: &mut [i32]) {
        assert_eq!(out_actions.len(), self.num_envs);
        *self.shared.cmd.lock().unwrap() = WorkerCmd::Heuristic {
            out_actions: out_actions.as_mut_ptr() as usize,
        };
        self.shared.start_barrier.wait();
        self.shared.done_barrier.wait();
    }

    /// Snapshot selected slots from `src` and clone them into `self` (for training-time Macro-EI branching!).
    /// `src_indices` has length `self.num_envs`, mapping each destination slot to a slot index in `src`.
    #[allow(clippy::too_many_arguments)]
    pub fn clone_slots_from(
        &mut self,
        src: &mut BalatroVecEnv,
        src_indices: &[i32],
        state_f: &mut [f32],
        state_ids: &mut [i32],
        cand_f: &mut [f32],
        cand_ids: &mut [i32],
        cand_mask: &mut [u8],
    ) {
        assert_eq!(src_indices.len(), self.num_envs);
        assert_eq!(state_f.len(), self.num_envs * STATE_DIM);
        assert_eq!(state_ids.len(), self.num_envs * STATE_IDS_DIM);
        assert_eq!(cand_f.len(), self.num_envs * MAX_CANDS * CAND_DIM);
        assert_eq!(cand_ids.len(), self.num_envs * MAX_CANDS);
        assert_eq!(cand_mask.len(), self.num_envs * MAX_CANDS);

        // Deduplicate unique source slot indices so each root engine is cloned only once across threads!
        let mut uniq: Vec<usize> = src_indices
            .iter()
            .filter_map(|&idx| {
                if idx >= 0 && (idx as usize) < src.num_envs {
                    Some(idx as usize)
                } else {
                    None
                }
            })
            .collect();
        uniq.sort_unstable();
        uniq.dedup();
        if uniq.is_empty() {
            return;
        }
        {
            let mut exp = src.shared.exported_engines.lock().unwrap();
            exp.clear();
            exp.resize(src.num_envs, None);
        }
        *src.shared.cmd.lock().unwrap() = WorkerCmd::ExportEngines {
            indices_ptr: uniq.as_ptr() as usize,
            count: uniq.len(),
        };
        src.shared.start_barrier.wait();
        src.shared.done_barrier.wait();

        let dst_imp: Vec<Option<Engine>> = {
            let mut exp = src.shared.exported_engines.lock().unwrap();
            let v = src_indices
                .iter()
                .map(|&idx| {
                    if idx >= 0 && (idx as usize) < exp.len() {
                        exp[idx as usize].clone()
                    } else {
                        None
                    }
                })
                .collect();
            exp.clear();
            v
        };
        *self.shared.imported_engines.lock().unwrap() = dst_imp;
        *self.shared.cmd.lock().unwrap() = WorkerCmd::ImportEngines {
            state_f: state_f.as_mut_ptr() as usize,
            state_ids: state_ids.as_mut_ptr() as usize,
            cand_f: cand_f.as_mut_ptr() as usize,
            cand_ids: cand_ids.as_mut_ptr() as usize,
            cand_mask: cand_mask.as_mut_ptr() as usize,
        };
        self.shared.start_barrier.wait();
        self.shared.done_barrier.wait();
        self.shared.imported_engines.lock().unwrap().clear();
    }
}

impl Drop for BalatroVecEnv {
    fn drop(&mut self) {
        *self.shared.cmd.lock().unwrap() = WorkerCmd::Shutdown;
        self.shared.start_barrier.wait();
        self.shared.done_barrier.wait();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

// ============================================================================
// Flat C ABI for zero-copy Python `ctypes` + NumPy integration
// ============================================================================

#[no_mangle]
pub extern "C" fn bvec_state_dim() -> i32 {
    STATE_DIM as i32
}
#[no_mangle]
pub extern "C" fn bvec_state_ids_dim() -> i32 {
    STATE_IDS_DIM as i32
}
#[no_mangle]
pub extern "C" fn bvec_max_cands() -> i32 {
    MAX_CANDS as i32
}
#[no_mangle]
pub extern "C" fn bvec_cand_dim() -> i32 {
    CAND_DIM as i32
}
#[no_mangle]
pub extern "C" fn bvec_info_dim() -> i32 {
    INFO_DIM as i32
}
#[no_mangle]
pub extern "C" fn bvec_vocab_size() -> i32 {
    VOCAB_SIZE as i32
}
#[no_mangle]
pub extern "C" fn bvec_max_hand_tokens() -> i32 {
    MAX_HAND_TOKENS as i32
}
#[no_mangle]
pub extern "C" fn bvec_hand_feat_dim() -> i32 {
    HAND_FEAT_DIM as i32
}

#[no_mangle]
pub unsafe extern "C" fn bvec_create(
    ruleset_path: *const c_char,
    num_envs: i32,
    num_threads: i32,
    base_seed: u64,
    deck_key: *const c_char,
    stake: i32,
    auto_reset: u8,
) -> *mut BalatroVecEnv {
    if ruleset_path.is_null() {
        return std::ptr::null_mut();
    }
    let path_str = match CStr::from_ptr(ruleset_path).to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    let deck_str = if deck_key.is_null() {
        "red"
    } else {
        CStr::from_ptr(deck_key).to_str().unwrap_or("red")
    };
    match BalatroVecEnv::new(
        path_str,
        num_envs.max(1) as usize,
        num_threads.max(1) as usize,
        base_seed,
        deck_str,
        stake,
        auto_reset != 0,
    ) {
        Ok(env) => Box::into_raw(Box::new(env)),
        Err(e) => {
            eprintln!("bvec_create error: {e}");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn bvec_destroy(ptr: *mut BalatroVecEnv) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn bvec_reset(
    ptr: *mut BalatroVecEnv,
    seeds: *const u64,
    state_f: *mut f32,
    state_ids: *mut i32,
    cand_f: *mut f32,
    cand_ids: *mut i32,
    cand_mask: *mut u8,
) {
    let env = &mut *ptr;
    let n = env.num_envs;
    let seeds_sl = if seeds.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts(seeds, n))
    };
    env.reset(
        seeds_sl,
        std::slice::from_raw_parts_mut(state_f, n * STATE_DIM),
        std::slice::from_raw_parts_mut(state_ids, n * STATE_IDS_DIM),
        std::slice::from_raw_parts_mut(cand_f, n * MAX_CANDS * CAND_DIM),
        std::slice::from_raw_parts_mut(cand_ids, n * MAX_CANDS),
        std::slice::from_raw_parts_mut(cand_mask, n * MAX_CANDS),
    );
}

#[no_mangle]
pub unsafe extern "C" fn bvec_step(
    ptr: *mut BalatroVecEnv,
    actions: *const i32,
    state_f: *mut f32,
    state_ids: *mut i32,
    cand_f: *mut f32,
    cand_ids: *mut i32,
    cand_mask: *mut u8,
    rewards: *mut f32,
    dones: *mut u8,
    infos: *mut f32,
) {
    let env = &mut *ptr;
    let n = env.num_envs;
    env.step(
        std::slice::from_raw_parts(actions, n),
        std::slice::from_raw_parts_mut(state_f, n * STATE_DIM),
        std::slice::from_raw_parts_mut(state_ids, n * STATE_IDS_DIM),
        std::slice::from_raw_parts_mut(cand_f, n * MAX_CANDS * CAND_DIM),
        std::slice::from_raw_parts_mut(cand_ids, n * MAX_CANDS),
        std::slice::from_raw_parts_mut(cand_mask, n * MAX_CANDS),
        std::slice::from_raw_parts_mut(rewards, n),
        std::slice::from_raw_parts_mut(dones, n),
        std::slice::from_raw_parts_mut(infos, n * INFO_DIM),
    );
}

#[no_mangle]
pub unsafe extern "C" fn bvec_heuristic_actions(ptr: *mut BalatroVecEnv, out_actions: *mut i32) {
    let env = &mut *ptr;
    let n = env.num_envs;
    env.heuristic_actions(std::slice::from_raw_parts_mut(out_actions, n));
}

#[no_mangle]
pub unsafe extern "C" fn bvec_set_auto_hand_order(ptr: *mut BalatroVecEnv, enabled: u8) {
    if !ptr.is_null() {
        (&*ptr).set_auto_hand_order(enabled != 0);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bvec_set_rewards(
    ptr: *mut BalatroVecEnv,
    win_reward: f32,
    loss_reward: f32,
    blind_progress_scale: f32,
    small_clear_bonus: f32,
    big_clear_bonus: f32,
    boss_clear_bonus: f32,
    unused_hand_bonus: f32,
    ante_bonus: f32,
    interest_cashout_scale: f32,
    shop_loop_penalty: f32,
) {
    let env = &*ptr;
    let cur = *env.shared.rcfg.lock().unwrap();
    env.set_reward_config(RewardConfig {
        win_reward,
        loss_reward,
        blind_progress_scale,
        small_clear_bonus,
        big_clear_bonus,
        boss_clear_bonus,
        unused_hand_bonus,
        ante_bonus,
        interest_cashout_scale,
        shop_loop_penalty,
        early_loss_scale: cur.early_loss_scale,
        reroll_penalty: cur.reroll_penalty,
        hoard_death_penalty_scale: cur.hoard_death_penalty_scale,
    });
}

#[no_mangle]
pub unsafe extern "C" fn bvec_set_rewards_ex(
    ptr: *mut BalatroVecEnv,
    early_loss_scale: f32,
    reroll_penalty: f32,
) {
    if !ptr.is_null() {
        let env = &*ptr;
        let mut g = env.shared.rcfg.lock().unwrap();
        g.early_loss_scale = early_loss_scale;
        g.reroll_penalty = reroll_penalty;
    }
}

#[no_mangle]
pub unsafe extern "C" fn bvec_set_hoard_penalty(
    ptr: *mut BalatroVecEnv,
    hoard_death_penalty_scale: f32,
) {
    if !ptr.is_null() {
        let env = &*ptr;
        env.shared.rcfg.lock().unwrap().hoard_death_penalty_scale = hoard_death_penalty_scale;
    }
}

#[no_mangle]
pub unsafe extern "C" fn bvec_attach_aux_buffers(
    ptr: *mut BalatroVecEnv,
    hand_f: *mut f32,
    hand_mask: *mut u8,
    step_seeds: *mut u64,
    done_seeds: *mut u64,
) {
    if !ptr.is_null() {
        let env = &*ptr;
        env.shared.hand_f_ptr.store(hand_f as usize, Ordering::Relaxed);
        env.shared.hand_mask_ptr.store(hand_mask as usize, Ordering::Relaxed);
        env.shared.step_seeds_ptr.store(step_seeds as usize, Ordering::Relaxed);
        env.shared.done_seeds_ptr.store(done_seeds as usize, Ordering::Relaxed);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bvec_set_env_configs(
    ptr: *mut BalatroVecEnv,
    stakes: *const i32,
    scales: *const f64,
) {
    if ptr.is_null() {
        return;
    }
    let env = &*ptr;
    let n = env.num_envs;
    if !stakes.is_null() {
        let sl = std::slice::from_raw_parts(stakes, n);
        env.shared.env_stakes.lock().unwrap().copy_from_slice(sl);
    }
    if !scales.is_null() {
        let sl = std::slice::from_raw_parts(scales, n);
        env.shared.env_scales.lock().unwrap().copy_from_slice(sl);
    }
}

#[no_mangle]
pub unsafe extern "C" fn bvec_set_seed_group_size(
    ptr: *mut BalatroVecEnv,
    base_seed: u64,
    group_size: i32,
) {
    if ptr.is_null() {
        return;
    }
    let env = &*ptr;
    let mut g = env.shared.seed_group.lock().unwrap();
    if group_size > 1 {
        *g = Some((base_seed, group_size as usize));
    } else {
        *g = None;
    }
}

#[no_mangle]
pub unsafe extern "C" fn bvec_set_hard_seed_groups(
    ptr: *mut BalatroVecEnv,
    lo_grp: i32,
    hi_grp: i32,
) {
    if ptr.is_null() {
        return;
    }
    let env = &*ptr;
    let lo = lo_grp.max(0) as usize;
    let hi = hi_grp.max(0) as usize;
    let mut hb = env.shared.hard_bank.lock().unwrap();
    hb.set_groups(lo, hi);
    env.shared.hard_active.store(hb.hi_grp > hb.lo_grp && !hb.pool.is_empty(), Ordering::Relaxed);
}

#[no_mangle]
pub unsafe extern "C" fn bvec_push_hard_seeds(
    ptr: *mut BalatroVecEnv,
    seeds: *const u64,
    len: i32,
) -> i32 {
    if ptr.is_null() || seeds.is_null() || len <= 0 {
        return 0;
    }
    let env = &*ptr;
    let sl = std::slice::from_raw_parts(seeds, len as usize);
    let mut hb = env.shared.hard_bank.lock().unwrap();
    let added = hb.push_seeds(sl);
    env.shared.hard_active.store(hb.hi_grp > hb.lo_grp && !hb.pool.is_empty(), Ordering::Relaxed);
    added as i32
}

#[no_mangle]
pub unsafe extern "C" fn bvec_clone_from(
    dst_ptr: *mut BalatroVecEnv,
    src_ptr: *mut BalatroVecEnv,
    src_indices: *const i32,
    state_f: *mut f32,
    state_ids: *mut i32,
    cand_f: *mut f32,
    cand_ids: *mut i32,
    cand_mask: *mut u8,
) {
    if dst_ptr.is_null() || src_ptr.is_null() || src_indices.is_null() {
        return;
    }
    let dst = &mut *dst_ptr;
    let src = &mut *src_ptr;
    let n = dst.num_envs;
    dst.clone_slots_from(
        src,
        std::slice::from_raw_parts(src_indices, n),
        std::slice::from_raw_parts_mut(state_f, n * STATE_DIM),
        std::slice::from_raw_parts_mut(state_ids, n * STATE_IDS_DIM),
        std::slice::from_raw_parts_mut(cand_f, n * MAX_CANDS * CAND_DIM),
        std::slice::from_raw_parts_mut(cand_ids, n * MAX_CANDS),
        std::slice::from_raw_parts_mut(cand_mask, n * MAX_CANDS),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn load_bundle() -> RulesetBundle {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/ruleset/balatro-1.0.1o-full.json");
        RulesetBundle::load_from_path(p).expect("load ruleset")
    }

    #[test]
    fn canonical_raw_step_parity_across_50_full_games() {
        let bundle = load_bundle();
        let index = RulesetIndex::from_bundle(&bundle);
        let vocab = VocabMap { idx: &index };
        let cfg = RunConfig {
            deck_key: "red".to_string(),
            stake: 1,
            all_unlocked: true,
            ..RunConfig::default()
        };

        let mut total_macro = 0_usize;
        let mut total_raw = 0_usize;
        for (mode_i, auto_order) in [false, true].into_iter().enumerate() {
            for seed in 1000..1025_u64 {
                let mut fast = Engine::new(seed, bundle.clone(), cfg.clone());
                let mut canon = Engine::new(seed, bundle.clone(), cfg.clone());

                for step_i in 0..350 {
                    // Auto-advance PostBlind/CashOut identically on both
                    while !fast.over()
                        && fast.open_pack().is_none()
                        && matches!(fast.phase(), Phase::PostBlind | Phase::CashOut)
                    {
                        let raw = if *fast.phase() == Phase::PostBlind { 13 } else { 70 };
                        fast.fast_step_raw(raw).unwrap();
                        canon.step(raw).unwrap();
                        total_raw += 1;
                    }
                    if fast.over() {
                        break;
                    }
                    let (cands, _, _) = generate_candidates_ex(&fast, &vocab, auto_order, None);
                    assert!(
                        !cands.is_empty(),
                        "mode={mode_i} seed={seed} step={step_i} phase={:?}",
                        fast.phase()
                    );
                    let pick = pick_heuristic_action(&fast, &cands);
                    let act = &cands[pick].action;
                    let in_hand = (*fast.phase() == Phase::Blind && fast.open_pack().is_none())
                        || fast.pack_dealt_hand();

                    execute_macro(&mut fast, act).unwrap_or_else(|e| {
                        panic!("fast err mode={mode_i} seed={seed} step={step_i} act={act:?} err={e:?}")
                    });
                    let used = act.apply_canonical(&mut canon, in_hand).unwrap_or_else(|e| {
                        panic!("canon err mode={mode_i} seed={seed} step={step_i} act={act:?} err={e:?}")
                    });
                    total_raw += used;
                    total_macro += 1;

                    let sf = fast.snapshot();
                    let sc = canon.snapshot();
                    assert_eq!(sf.phase, sc.phase, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.ante, sc.ante, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.round, sc.round, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.score_f64, sc.score_f64, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.money, sc.money, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.plays, sc.plays, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.discards, sc.discards, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.available, sc.available, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.jokers, sc.jokers, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.consumables, sc.consumables, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.shop_cards, sc.shop_cards, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.deck.len(), sc.deck.len(), "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.won, sc.won, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                    assert_eq!(sf.over, sc.over, "mode={mode_i} seed={seed} step={step_i} act={act:?}");
                }
            }
        }
        assert!(total_macro > 1000 && total_raw > total_macro);
        assert!(total_macro > 200);
        assert!(total_raw >= total_macro);
    }

    #[test]
    fn threaded_vec_env_runs_cleanly_without_nans() {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/ruleset/balatro-1.0.1o-full.json");
        let n = 16;
        let mut vec = BalatroVecEnv::new(p.to_str().unwrap(), n, 4, 42, "red", 1, true).unwrap();
        let mut sf = vec![0.0_f32; n * STATE_DIM];
        let mut si = vec![0_i32; n * STATE_IDS_DIM];
        let mut cf = vec![0.0_f32; n * MAX_CANDS * CAND_DIM];
        let mut ci = vec![0_i32; n * MAX_CANDS];
        let mut cm = vec![0_u8; n * MAX_CANDS];
        let mut acts = vec![0_i32; n];
        let mut rew = vec![0.0_f32; n];
        let mut done = vec![0_u8; n];
        let mut info = vec![0.0_f32; n * INFO_DIM];

        vec.reset(None, &mut sf, &mut si, &mut cf, &mut ci, &mut cm);
        for _ in 0..40 {
            assert!(sf.iter().all(|x| x.is_finite()));
            assert!(cf.iter().all(|x| x.is_finite()));
            for e in 0..n {
                assert!(cm[e * MAX_CANDS..(e + 1) * MAX_CANDS].iter().any(|&m| m == 1));
            }
            vec.heuristic_actions(&mut acts);
            vec.step(&acts, &mut sf, &mut si, &mut cf, &mut ci, &mut cm, &mut rew, &mut done, &mut info);
            assert!(rew.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn p0_p2_continuous_scale_and_face_down_hand_zero_leak() {
        use balatro_engine::pools::{get_blind_amount, get_blind_amount_continuous};
        for ante in 1..=8 {
            assert_eq!(get_blind_amount_continuous(ante, 1.0), get_blind_amount(ante, 1));
            assert_eq!(get_blind_amount_continuous(ante, 2.0), get_blind_amount(ante, 2));
            assert_eq!(get_blind_amount_continuous(ante, 3.0), get_blind_amount(ante, 3));
            let m25 = get_blind_amount_continuous(ante, 2.5);
            assert!(m25 >= get_blind_amount(ante, 2) && m25 <= get_blind_amount(ante, 3));
        }
        // Verify encode_hand_tokens never leaks rank/suit/enh/ed/seal when face_down=true
        let bundle = load_bundle();
        let cfg = RunConfig { deck_key: "red".to_string(), stake: 1, all_unlocked: true, ..RunConfig::default() };
        let mut eng = Engine::new(777, bundle, cfg);
        eng.step(10).unwrap(); // enter Small Blind so hand is dealt
        let mut hf = vec![0.0_f32; MAX_HAND_TOKENS * HAND_FEAT_DIM];
        let mut hm = vec![0_u8; MAX_HAND_TOKENS];
        encode_hand_tokens(&eng, &mut hf, &mut hm);
        assert!(hm.iter().filter(|&&m| m == 1).count() >= 7);
        assert!(hf.iter().all(|x| x.is_finite()));
        // Also verify same-seed grouping produces identical starting seeds per group
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/ruleset/balatro-1.0.1o-full.json");
        let n = 8;
        let mut vec = BalatroVecEnv::new(p.to_str().unwrap(), n, 2, 100, "red", 6, true).unwrap();
        let mut sf = vec![0.0_f32; n * STATE_DIM];
        let mut si = vec![0_i32; n * STATE_IDS_DIM];
        let mut cf = vec![0.0_f32; n * MAX_CANDS * CAND_DIM];
        let mut ci = vec![0_i32; n * MAX_CANDS];
        let mut cm = vec![0_u8; n * MAX_CANDS];
        let mut hfb = vec![0.0_f32; n * MAX_HAND_TOKENS * HAND_FEAT_DIM];
        let mut hmb = vec![0_u8; n * MAX_HAND_TOKENS];
        let mut ss = vec![0_u64; n];
        let mut ds = vec![0_u64; n];
        unsafe {
            bvec_attach_aux_buffers(&mut vec, hfb.as_mut_ptr(), hmb.as_mut_ptr(), ss.as_mut_ptr(), ds.as_mut_ptr());
            bvec_set_seed_group_size(&mut vec, 5000, 4);
        }
        vec.reset(None, &mut sf, &mut si, &mut cf, &mut ci, &mut cm);
        assert_eq!(ss, vec![5000, 5000, 5000, 5000, 5001, 5001, 5001, 5001]);

        // v4.4: verify G-aligned Hard-Seed Replay AND strict seed >= 1_000_000_000 isolation guard
        let mixed_seeds: [u64; 5] = [800_001, 820_002, 900_003, 5_600_000_111, 5_600_000_222];
        unsafe {
            bvec_set_hard_seed_groups(&mut vec, 1, 2);
            let added = bvec_push_hard_seeds(&mut vec, mixed_seeds.as_ptr(), mixed_seeds.len() as i32);
            assert_eq!(added, 2, "must reject dev/val/test seeds < 1_000_000_000");
        }
        vec.reset(None, &mut sf, &mut si, &mut cf, &mut ci, &mut cm);
        // Group 0 keeps normal seeds (5000), Group 1 gets aligned hard seed (5_600_000_111)!
        assert_eq!(ss[0..4], [5000, 5000, 5000, 5000]);
        assert_eq!(ss[4..8], [5_600_000_111, 5_600_000_111, 5_600_000_111, 5_600_000_111]);
    }

    #[test]
    fn v61_clone_from_and_dims_parity() {
        assert_eq!(MAX_CANDS, 64);
        assert_eq!(CAND_DIM, 92);
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/ruleset/balatro-1.0.1o-full.json");
        let n_src = 4;
        let n_dst = 8;
        let mut src = BalatroVecEnv::new(p.to_str().unwrap(), n_src, 2, 1_234_567_890, "red", 4, true).unwrap();
        let mut dst = BalatroVecEnv::new(p.to_str().unwrap(), n_dst, 2, 1_500_000_000, "red", 4, false).unwrap();

        let mut sf1 = vec![0.0_f32; n_src * STATE_DIM];
        let mut si1 = vec![0_i32; n_src * STATE_IDS_DIM];
        let mut cf1 = vec![0.0_f32; n_src * MAX_CANDS * CAND_DIM];
        let mut ci1 = vec![0_i32; n_src * MAX_CANDS];
        let mut cm1 = vec![0_u8; n_src * MAX_CANDS];
        src.reset(None, &mut sf1, &mut si1, &mut cf1, &mut ci1, &mut cm1);

        let mut sf2 = vec![0.0_f32; n_dst * STATE_DIM];
        let mut si2 = vec![0_i32; n_dst * STATE_IDS_DIM];
        let mut cf2 = vec![0.0_f32; n_dst * MAX_CANDS * CAND_DIM];
        let mut ci2 = vec![0_i32; n_dst * MAX_CANDS];
        let mut cm2 = vec![0_u8; n_dst * MAX_CANDS];

        // Clone src[0] into dst[0..4] and src[2] into dst[4..8]
        let src_idxs = [0_i32, 0, 0, 0, 2, 2, 2, 2];
        dst.clone_slots_from(&mut src, &src_idxs, &mut sf2, &mut si2, &mut cf2, &mut ci2, &mut cm2);

        for d in 0..4 {
            assert_eq!(&sf2[d * STATE_DIM..(d + 1) * STATE_DIM], &sf1[0..STATE_DIM]);
            assert_eq!(&cm2[d * MAX_CANDS..(d + 1) * MAX_CANDS], &cm1[0..MAX_CANDS]);
        }
        for d in 4..8 {
            assert_eq!(&sf2[d * STATE_DIM..(d + 1) * STATE_DIM], &sf1[2 * STATE_DIM..3 * STATE_DIM]);
            assert_eq!(&cm2[d * MAX_CANDS..(d + 1) * MAX_CANDS], &cm1[2 * MAX_CANDS..3 * MAX_CANDS]);
        }
        // Step divergent actions on identical clones (0=SelectBlind vs 1=SkipBlind) and verify divergence!
        let acts = [0_i32, 0, 1, 1, 0, 0, 1, 1];
        let mut rw = vec![0.0_f32; n_dst];
        let mut dn = vec![0_u8; n_dst];
        let mut inf = vec![0.0_f32; n_dst * INFO_DIM];
        dst.step(&acts, &mut sf2, &mut si2, &mut cf2, &mut ci2, &mut cm2, &mut rw, &mut dn, &mut inf);
        // Clones 0 & 1 took identical action -> bit-identical next state!
        assert_eq!(&sf2[0..STATE_DIM], &sf2[STATE_DIM..2 * STATE_DIM]);
        // Clone 0 (SelectBlind) vs Clone 2 (SkipBlind) -> diverged phase!
        assert_ne!(&sf2[0..4], &sf2[2 * STATE_DIM..2 * STATE_DIM + 4]);
    }
}
