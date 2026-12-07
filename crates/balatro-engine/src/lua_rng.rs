//! Exact LuaJIT 2.1 Tausworthe PRNG (TW223) + Balatro 1.0.1o seeded RNG.
//!
//! Mirrors `lj_prng` / `math.randomseed` / `math.random` from LuaJIT 2.1
//! (`lj_lib_math.c`) and `pseudohash` / `pseudoseed` / `pseudorandom` /
//! `pseudoshuffle` / `pseudorandom_element` from `functions/misc_functions.lua`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Exact LuaJIT 2.1 Tausworthe 223-bit PRNG (`PRNGState` in `lj_def.h` / `lj_prng.c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LuaJitPrng {
    u: [u64; 4],
}

#[inline]
const fn tw223_step(z: u64, k: u32, q: u32, s: u32) -> u64 {
    let r = ((z << q) ^ z) >> (k - s);
    let mask = u64::MAX << (64 - k);
    ((z & mask) << s) ^ r
}

impl LuaJitPrng {
    /// Matches LuaJIT's `random_init(rs, d)` called by `math.randomseed(d)`.
    pub fn from_seed_f64(mut d: f64) -> Self {
        let mut r: u32 = 0x1109_0601;
        let mut u = [0_u64; 4];
        for slot in &mut u {
            let m: u64 = 1_u64 << (r & 255);
            r >>= 8;
            d = d * 3.141_592_653_589_793_238_46_f64 + 2.718_281_828_459_045_235_4_f64;
            let mut bits = d.to_bits();
            if bits < m {
                bits = bits.wrapping_add(m);
            }
            *slot = bits;
        }
        let mut prng = Self { u };
        for _ in 0..10 {
            prng.step_u64();
        }
        prng
    }

    /// Raw 64-bit Tausworthe step (`lj_prng_u64`).
    #[inline]
    pub fn step_u64(&mut self) -> u64 {
        let mut z = self.u[0];
        z = tw223_step(z, 63, 31, 18);
        self.u[0] = z;
        let mut r = z;

        z = self.u[1];
        z = tw223_step(z, 58, 19, 28);
        self.u[1] = z;
        r ^= z;

        z = self.u[2];
        z = tw223_step(z, 55, 24, 7);
        self.u[2] = z;
        r ^= z;

        z = self.u[3];
        z = tw223_step(z, 47, 21, 8);
        self.u[3] = z;
        r ^= z;

        r
    }

    /// Matches LuaJIT's `math.random()` — uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let r = self.step_u64();
        let bits = (r & 0x000f_ffff_ffff_ffff_u64) | 0x3ff0_0000_0000_0000_u64;
        f64::from_bits(bits) - 1.0
    }

    /// Matches LuaJIT's `math.random(lo, hi)` (inclusive on both ends).
    #[inline]
    pub fn next_range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        debug_assert!(lo <= hi);
        let span = (hi - lo) as f64 + 1.0;
        let d = (self.next_f64() * span).floor();
        d as i64 + lo
    }

    /// Matches LuaJIT's `math.random(n)` returning `0..n` (0-indexed equivalent of `1..=n`).
    #[inline]
    pub fn next_index(&mut self, len: usize) -> usize {
        debug_assert!(len > 0);
        let idx1 = self.next_range_i64(1, len as i64);
        (idx1 - 1).clamp(0, (len - 1) as i64) as usize
    }
}

/// Lua's `% 1` operator (`a - math.floor(a)`), unlike Rust's `%` for negative values.
#[inline]
fn lua_mod1(x: f64) -> f64 {
    x - x.floor()
}

/// Balatro's `tonumber(string.format("%.13f", x))` rounding helper.
/// Matches C `snprintf("%.13f", x)` / IEEE round-half-to-even used by LuaJIT.
#[inline]
fn round13(x: f64) -> f64 {
    // Rust's `format!("{:.13}", x)` implements exact IEEE-754 shortest/round-half-to-even
    // decimal formatting matching glibc/macOS libc `%.13f` for values in [0, 1].
    let s = format!("{:.13}", x);
    s.parse::<f64>().unwrap_or(x).abs()
}

/// Exact port of Balatro's `pseudohash(str)` (`functions/misc_functions.lua`).
pub fn pseudohash(s: &str) -> f64 {
    let bytes = s.as_bytes();
    let mut num = 1.0_f64;
    let pi = std::f64::consts::PI;
    for i in (1..=bytes.len()).rev() {
        let b = bytes[i - 1] as f64;
        num = lua_mod1((1.123_928_502_3_f64 / num) * b * pi + pi * (i as f64));
    }
    if num.is_nan() {
        return f64::NAN;
    }
    num
}

/// Generate a deterministic 8-character uppercase Balatro seed string (characters
/// matching `random_string(8)` in `misc_functions.lua`: `1-9`, `A-N`, `P-Z`, no `0`/`O`)
/// from a `u64` numeric seed so `Engine::new(seed_u64, ...)` maps cleanly onto string seeds.
pub fn u64_to_seed_string(mut n: u64) -> String {
    const ALPHABET: &[u8] = b"123456789ABCDEFGHIJKLMNPQRSTUVWXYZ";
    // SplitMix64 mix so sequential seeds 1, 2, 3 produce well-separated Balatro seed strings.
    n = n.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = [0_u8; 8];
    for byte in &mut out {
        let mut z = n;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        *byte = ALPHABET[(z as usize) % ALPHABET.len()];
        n = n.wrapping_add(0x9e37_79b9_7f4a_7c15);
    }
    String::from_utf8(out.to_vec()).expect("ascii seed")
}

/// Balatro's `G.GAME.pseudorandom` state table + shared LuaJIT global PRNG instance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BalatroRng {
    pub seed: String,
    pub hashed_seed: f64,
    pub nodes: BTreeMap<String, f64>,
    pub prng: LuaJitPrng,
}

impl BalatroRng {
    /// Initialize from an exact Balatro seed string (e.g. `"U4CVJVIE"`, `"4WAX5M4D"`).
    /// Matches `Game:start_run` + `Game:init_game_object` (pre-hashed `0` nodes don't change
    /// values because `pseudoseed(key)` lazily initializes missing keys to `pseudohash(key..seed)`).
    pub fn new(seed: impl Into<String>) -> Self {
        let seed = seed.into();
        let hashed_seed = pseudohash(&seed);
        let prng = LuaJitPrng::from_seed_f64(hashed_seed);
        Self {
            seed,
            hashed_seed,
            nodes: BTreeMap::new(),
            prng,
        }
    }

    /// Exact port of `pseudoseed(key)`.
    pub fn pseudoseed(&mut self, key: &str) -> f64 {
        if key == "seed" {
            return self.prng.next_f64();
        }
        let cur = if let Some(&v) = self.nodes.get(key) {
            v
        } else {
            let mut buf = String::with_capacity(key.len() + self.seed.len());
            buf.push_str(key);
            buf.push_str(&self.seed);
            let init = pseudohash(&buf);
            self.nodes.insert(key.to_string(), init);
            init
        };
        let next = round13(lua_mod1(2.134_453_429_141_f64 + cur * 1.724_312_34_f64));
        self.nodes.insert(key.to_string(), next);
        (next + self.hashed_seed) / 2.0
    }

    /// Exact port of `pseudoseed(key, predict_seed)` (does not mutate `self.nodes`).
    pub fn pseudoseed_predict(key: &str, predict_seed: &str) -> f64 {
        let mut buf = String::with_capacity(key.len() + predict_seed.len());
        buf.push_str(key);
        buf.push_str(predict_seed);
        let p = pseudohash(&buf);
        let p = round13(lua_mod1(2.134_453_429_141_f64 + p * 1.724_312_34_f64));
        (p + pseudohash(predict_seed)) / 2.0
    }

    /// Seed the underlying LuaJIT PRNG (`math.randomseed(seed)`).
    #[inline]
    pub fn randomseed(&mut self, seed: f64) {
        self.prng = LuaJitPrng::from_seed_f64(seed);
    }

    /// Exact port of `pseudorandom(key)` returning `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn pseudorandom(&mut self, key: &str) -> f64 {
        let s = self.pseudoseed(key);
        self.randomseed(s);
        self.prng.next_f64()
    }

    /// Exact port of `pseudorandom(seed_f64)` returning `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn pseudorandom_seeded(&mut self, seed: f64) -> f64 {
        self.randomseed(seed);
        self.prng.next_f64()
    }

    /// Exact port of `pseudorandom(key, min, max)` (inclusive).
    #[inline]
    pub fn pseudorandom_range(&mut self, key: &str, min: i64, max: i64) -> i64 {
        let s = self.pseudoseed(key);
        self.randomseed(s);
        self.prng.next_range_i64(min, max)
    }

    /// Exact port of `math.random(min, max)` using current global PRNG state (e.g. `first_shop_buffoon`).
    #[inline]
    pub fn raw_random_range(&mut self, min: i64, max: i64) -> i64 {
        self.prng.next_range_i64(min, max)
    }

    /// Exact port of `pseudorandom_element(array, pseudoseed(key))` for 1-indexed array pools
    /// (where Lua integer keys `1..=n` sort numerically ascending).
    #[inline]
    pub fn pick_array_index(&mut self, len: usize, key: &str) -> usize {
        debug_assert!(len > 0);
        let s = self.pseudoseed(key);
        self.randomseed(s);
        self.prng.next_index(len)
    }

    /// Exact port of `pseudorandom_element(map, pseudoseed(key))` where keys are sorted
    /// lexicographically ascending (e.g. `eligible_bosses` map keys).
    pub fn pick_sorted_key<'a>(&mut self, sorted_keys: &'a [&str], key: &str) -> &'a str {
        let idx = self.pick_array_index(sorted_keys.len(), key);
        sorted_keys[idx]
    }

    /// Exact port of `pseudoshuffle(list, pseudoseed(key))` — caller must ensure `list` is
    /// pre-sorted by `sort_id` ascending if elements carry `sort_id`.
    pub fn pseudoshuffle<T>(&mut self, list: &mut [T], key: &str) {
        let s = self.pseudoseed(key);
        self.randomseed(s);
        let n = list.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            // Lua: for i = #list, 2, -1 do local j = math.random(i); swap(list[i], list[j]) end
            let j = self.prng.next_index(i + 1);
            list.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn luajit_21_tw223_exact_vectors() {
        // Verified directly against Balatro.app bundled LuaJIT 2.1.1700008891 (arm64).
        let mut p = LuaJitPrng::from_seed_f64(0.5);
        let expected_f = [
            0.09657393438653461_f64,
            0.96226945770684003_f64,
            0.52150907845154126_f64,
            0.15322304181447155_f64,
            0.66536134256176127_f64,
        ];
        for (i, &exp) in expected_f.iter().enumerate() {
            let got = p.next_f64();
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "f64[{i}] mismatch: got {got:.17} expected {exp:.17}"
            );
        }
        let expected_i = [5_i64, 49, 19, 11, 49];
        for (i, &exp) in expected_i.iter().enumerate() {
            assert_eq!(p.next_range_i64(1, 52), exp, "int[{i}] mismatch");
        }

        let mut p2 = LuaJitPrng::from_seed_f64(0.1234567890123);
        let expected_b = [
            0.77347985379631168_f64,
            0.6946301297167532_f64,
            0.068855695607456413_f64,
        ];
        for (i, &exp) in expected_b.iter().enumerate() {
            let got = p2.next_f64();
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "b[{i}] mismatch: got {got:.17} expected {exp:.17}"
            );
        }
    }

    #[test]
    fn seed_u4cvjvie_matches_real_steam_client_round2() {
        // Real Steam client run: results/real-client-trajectories/round2/
        // Seed: U4CVJVIE, Deck: ABANDONED (40 cards, no J/Q/K), Stake: RED
        let mut rng = BalatroRng::new("U4CVJVIE");

        // Ante 1 Boss (lexicographically sorted eligible keys with min_ante <= 1)
        let mut b1 = [
            "bl_club",
            "bl_goad",
            "bl_head",
            "bl_hook",
            "bl_manacle",
            "bl_pillar",
            "bl_psychic",
            "bl_window",
        ];
        b1.sort_unstable();
        assert_eq!(rng.pick_sorted_key(&b1, "boss"), "bl_goad");

        // Ante 1 Tags (24 tags in order 1..=24; min_ante > 1 marked UNAVAILABLE)
        let tag_pool = [
            "tag_uncommon",
            "tag_rare",
            "UNAVAILABLE",
            "tag_foil",
            "tag_holo",
            "tag_polychrome",
            "tag_investment",
            "tag_voucher",
            "tag_boss",
            "UNAVAILABLE",
            "tag_charm",
            "UNAVAILABLE",
            "UNAVAILABLE",
            "UNAVAILABLE",
            "UNAVAILABLE",
            "UNAVAILABLE",
            "tag_coupon",
            "tag_double",
            "tag_juggle",
            "tag_d_six",
            "UNAVAILABLE",
            "tag_skip",
            "UNAVAILABLE",
            "tag_economy",
        ];
        let pick_tag = |rng: &mut BalatroRng| -> &'static str {
            let mut t = tag_pool[rng.pick_array_index(tag_pool.len(), "Tag1")];
            let mut it = 1;
            while t == "UNAVAILABLE" {
                it += 1;
                let k = format!("Tag1_resample{it}");
                t = tag_pool[rng.pick_array_index(tag_pool.len(), &k)];
            }
            t
        };
        assert_eq!(pick_tag(&mut rng), "tag_juggle");
        assert_eq!(pick_tag(&mut rng), "tag_economy");

        // Abandoned Deck R1 initial 8-card hand + next 3 draws + R2 initial 8-card hand
        let mut protos: Vec<String> = Vec::new();
        for s in ["C", "D", "H", "S"] {
            for r in ["2", "3", "4", "5", "6", "7", "8", "9", "A", "T"] {
                protos.push(format!("{s}_{r}"));
            }
        }
        protos.sort_by(|a, b| a.replace('_', "").cmp(&b.replace('_', "")));

        let mut d1 = protos.clone();
        rng.pseudoshuffle(&mut d1, "nr1");
        let mut h1: Vec<&str> = d1[d1.len() - 8..].iter().map(|s| s.as_str()).collect();
        h1.sort_unstable();
        assert_eq!(h1, ["C_5", "C_6", "C_8", "C_9", "D_9", "D_A", "S_9", "S_T"]);
        assert_eq!(
            [d1[d1.len() - 9].as_str(), d1[d1.len() - 10].as_str(), d1[d1.len() - 11].as_str()],
            ["C_3", "S_4", "C_T"]
        );

        let mut d2 = protos.clone();
        rng.pseudoshuffle(&mut d2, "nr1");
        let mut h2: Vec<&str> = d2[d2.len() - 8..].iter().map(|s| s.as_str()).collect();
        h2.sort_unstable();
        assert_eq!(h2, ["C_6", "C_8", "C_A", "D_7", "S_2", "S_8", "S_9", "S_A"]);
    }
}
