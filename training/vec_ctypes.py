"""Zero-copy ctypes + NumPy wrapper around Rust `libbalatro_vec`."""
from __future__ import annotations

import ctypes
import platform
from pathlib import Path
from typing import Optional, Sequence

import numpy as np


def default_lib_path(repo_root: Optional[Path] = None) -> Path:
    root = repo_root or Path(__file__).resolve().parent.parent
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        fname = "libbalatro_vec.dylib"
    elif sys_name == "windows":
        fname = "balatro_vec.dll"
    else:
        fname = "libbalatro_vec.so"
    rel = root / "target" / "release" / fname
    if rel.exists():
        return rel
    dbg = root / "target" / "debug" / fname
    if dbg.exists():
        return dbg
    raise FileNotFoundError(
        f"Could not find {fname} in {root / 'target'}. Run `cargo build --release -p balatro-vec`."
    )


def default_ruleset_path(repo_root: Optional[Path] = None) -> Path:
    root = repo_root or Path(__file__).resolve().parent.parent
    return root / "fixtures" / "ruleset" / "balatro-1.0.1o-full.json"


class BalatroVecEnv:
    """High-throughput parallel candidate-action Balatro environment."""

    def __init__(
        self,
        num_envs: int,
        num_threads: int = 8,
        base_seed: int = 1,
        deck: str = "red",
        stake: int = 1,
        auto_reset: bool = True,
        lib_path: Optional[Path] = None,
        ruleset_path: Optional[Path] = None,
    ) -> None:
        self.lib_path = Path(lib_path) if lib_path else default_lib_path()
        self.ruleset_path = Path(ruleset_path) if ruleset_path else default_ruleset_path()
        lib = ctypes.CDLL(str(self.lib_path))
        self._lib = lib

        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_vp = ctypes.c_void_p

        for fn in (
            "bvec_state_dim",
            "bvec_state_ids_dim",
            "bvec_max_cands",
            "bvec_cand_dim",
            "bvec_info_dim",
            "bvec_vocab_size",
        ):
            getattr(lib, fn).argtypes = []
            getattr(lib, fn).restype = ctypes.c_int32

        lib.bvec_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_uint8,
        ]
        lib.bvec_create.restype = c_vp
        lib.bvec_destroy.argtypes = [c_vp]
        lib.bvec_destroy.restype = None

        lib.bvec_reset.argtypes = [c_vp, c_u64_p, c_f32_p, c_i32_p, c_f32_p, c_i32_p, c_u8_p]
        lib.bvec_reset.restype = None

        lib.bvec_step.argtypes = [
            c_vp,
            c_i32_p,
            c_f32_p,
            c_i32_p,
            c_f32_p,
            c_i32_p,
            c_u8_p,
            c_f32_p,
            c_u8_p,
            c_f32_p,
        ]
        lib.bvec_step.restype = None

        lib.bvec_heuristic_actions.argtypes = [c_vp, c_i32_p]
        lib.bvec_heuristic_actions.restype = None

        lib.bvec_set_rewards.argtypes = [c_vp] + [ctypes.c_float] * 10
        lib.bvec_set_rewards.restype = None

        lib.bvec_set_auto_hand_order.argtypes = [c_vp, ctypes.c_uint8]
        lib.bvec_set_auto_hand_order.restype = None

        self._has_v3_abi = hasattr(lib, "bvec_attach_aux_buffers")
        if self._has_v3_abi:
            lib.bvec_max_hand_tokens.argtypes = []
            lib.bvec_max_hand_tokens.restype = ctypes.c_int32
            lib.bvec_hand_feat_dim.argtypes = []
            lib.bvec_hand_feat_dim.restype = ctypes.c_int32
            lib.bvec_set_rewards_ex.argtypes = [c_vp, ctypes.c_float, ctypes.c_float]
            lib.bvec_set_rewards_ex.restype = None
            if hasattr(lib, "bvec_set_hoard_penalty"):
                lib.bvec_set_hoard_penalty.argtypes = [c_vp, ctypes.c_float]
                lib.bvec_set_hoard_penalty.restype = None
            lib.bvec_attach_aux_buffers.argtypes = [c_vp, c_f32_p, c_u8_p, c_u64_p, c_u64_p]
            lib.bvec_attach_aux_buffers.restype = None
            lib.bvec_set_env_configs.argtypes = [c_vp, c_i32_p, ctypes.POINTER(ctypes.c_double)]
            lib.bvec_set_env_configs.restype = None
            lib.bvec_set_seed_group_size.argtypes = [c_vp, ctypes.c_uint64, ctypes.c_int32]
            lib.bvec_set_seed_group_size.restype = None
            self._has_hard_seed_abi = hasattr(lib, "bvec_set_hard_seed_groups") and hasattr(lib, "bvec_push_hard_seeds")
            if self._has_hard_seed_abi:
                lib.bvec_set_hard_seed_groups.argtypes = [c_vp, ctypes.c_int32, ctypes.c_int32]
                lib.bvec_set_hard_seed_groups.restype = None
                lib.bvec_push_hard_seeds.argtypes = [c_vp, c_u64_p, ctypes.c_int32]
                lib.bvec_push_hard_seeds.restype = ctypes.c_int32
            self._has_clone_abi = hasattr(lib, "bvec_clone_from")
            if self._has_clone_abi:
                lib.bvec_clone_from.argtypes = [
                    c_vp,
                    c_vp,
                    c_i32_p,
                    c_f32_p,
                    c_i32_p,
                    c_f32_p,
                    c_i32_p,
                    c_u8_p,
                ]
                lib.bvec_clone_from.restype = None
        else:
            self._has_hard_seed_abi = False
            self._has_clone_abi = False

        self.state_dim = int(lib.bvec_state_dim())
        self.state_ids_dim = int(lib.bvec_state_ids_dim())
        self.max_cands = int(lib.bvec_max_cands())
        self.cand_dim = int(lib.bvec_cand_dim())
        self.info_dim = int(lib.bvec_info_dim())
        self.vocab_size = int(lib.bvec_vocab_size())
        self.max_hand_tokens = int(lib.bvec_max_hand_tokens()) if self._has_v3_abi else 12
        self.hand_feat_dim = int(lib.bvec_hand_feat_dim()) if self._has_v3_abi else 24
        self.num_envs = int(num_envs)

        self._handle = lib.bvec_create(
            str(self.ruleset_path).encode("utf-8"),
            ctypes.c_int32(self.num_envs),
            ctypes.c_int32(num_threads),
            ctypes.c_uint64(base_seed),
            deck.encode("utf-8"),
            ctypes.c_int32(stake),
            ctypes.c_uint8(1 if auto_reset else 0),
        )
        if not self._handle:
            raise RuntimeError(f"bvec_create failed for ruleset={self.ruleset_path}")

        # Preallocated contiguous NumPy buffers
        self.state_f = np.zeros((self.num_envs, self.state_dim), dtype=np.float32)
        self.state_ids = np.zeros((self.num_envs, self.state_ids_dim), dtype=np.int32)
        self.cand_f = np.zeros((self.num_envs, self.max_cands, self.cand_dim), dtype=np.float32)
        self.cand_ids = np.zeros((self.num_envs, self.max_cands), dtype=np.int32)
        self.cand_mask = np.zeros((self.num_envs, self.max_cands), dtype=np.uint8)
        self.rewards = np.zeros((self.num_envs,), dtype=np.float32)
        self.dones = np.zeros((self.num_envs,), dtype=np.uint8)
        self.infos = np.zeros((self.num_envs, self.info_dim), dtype=np.float32)
        self.hand_f = np.zeros((self.num_envs, self.max_hand_tokens, self.hand_feat_dim), dtype=np.float32)
        self.hand_mask = np.zeros((self.num_envs, self.max_hand_tokens), dtype=np.uint8)
        self.step_seeds = np.zeros((self.num_envs,), dtype=np.uint64)
        self.done_seeds = np.zeros((self.num_envs,), dtype=np.uint64)
        self._heur_buf = np.zeros((self.num_envs,), dtype=np.int32)

        self._sf_p = self.state_f.ctypes.data_as(c_f32_p)
        self._si_p = self.state_ids.ctypes.data_as(c_i32_p)
        self._cf_p = self.cand_f.ctypes.data_as(c_f32_p)
        self._ci_p = self.cand_ids.ctypes.data_as(c_i32_p)
        self._cm_p = self.cand_mask.ctypes.data_as(c_u8_p)
        self._rw_p = self.rewards.ctypes.data_as(c_f32_p)
        self._dn_p = self.dones.ctypes.data_as(c_u8_p)
        self._inf_p = self.infos.ctypes.data_as(c_f32_p)
        self._hf_p = self.hand_f.ctypes.data_as(c_f32_p)
        self._hm_p = self.hand_mask.ctypes.data_as(c_u8_p)
        self._ss_p = self.step_seeds.ctypes.data_as(c_u64_p)
        self._ds_p = self.done_seeds.ctypes.data_as(c_u64_p)
        self._hb_p = self._heur_buf.ctypes.data_as(c_i32_p)
        if self._has_v3_abi:
            lib.bvec_attach_aux_buffers(self._handle, self._hf_p, self._hm_p, self._ss_p, self._ds_p)

    def set_rewards(
        self,
        win_reward: float = 10.0,
        loss_reward: float = -1.0,
        blind_progress_scale: float = 0.15,
        small_clear_bonus: float = 0.35,
        big_clear_bonus: float = 0.45,
        boss_clear_bonus: float = 0.80,
        unused_hand_bonus: float = 0.03,
        ante_bonus: float = 0.30,
        interest_cashout_scale: float = 0.015,
        shop_loop_penalty: float = -0.002,
        early_loss_scale: float = 0.0,
        reroll_penalty: float = 0.0,
        hoard_death_penalty_scale: float = 0.0,
    ) -> None:
        self._lib.bvec_set_rewards(
            self._handle,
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
        )
        if self._has_v3_abi:
            self._lib.bvec_set_rewards_ex(self._handle, early_loss_scale, reroll_penalty)
            if hasattr(self._lib, "bvec_set_hoard_penalty"):
                self._lib.bvec_set_hoard_penalty(self._handle, hoard_death_penalty_scale)

    def set_env_configs(
        self,
        stakes: Optional[np.ndarray] = None,
        scales: Optional[np.ndarray] = None,
    ) -> None:
        """Set per-env `(stake, blind_scale_override)` for training curriculum / replay mixing.
        `scale <= 0.0` uses exact vanilla `1.0.1o-FULL` scaling. Applied on reset / next auto-reset."""
        if not self._has_v3_abi:
            return
        stp = ctypes.POINTER(ctypes.c_int32)()
        scp = ctypes.POINTER(ctypes.c_double)()
        if stakes is not None:
            st = np.ascontiguousarray(stakes, dtype=np.int32)
            assert st.shape == (self.num_envs,)
            stp = st.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        if scales is not None:
            sc = np.ascontiguousarray(scales, dtype=np.float64)
            assert sc.shape == (self.num_envs,)
            scp = sc.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self._lib.bvec_set_env_configs(self._handle, stp, scp)

    def set_seed_group_size(self, base_seed: int, group_size: int) -> None:
        """Enable same-seed parallel env groups (`G=group_size`) for GRPO / RLOO variance reduction."""
        if self._has_v3_abi:
            self._lib.bvec_set_seed_group_size(
                self._handle, ctypes.c_uint64(int(base_seed)), ctypes.c_int32(int(group_size))
            )

    def set_hard_seed_groups(self, lo_grp: int, hi_grp: int) -> None:
        """Assign seed-group range `[lo_grp, hi_grp)` to replay hard training seeds (>= 1e9)."""
        if self._has_hard_seed_abi:
            self._lib.bvec_set_hard_seed_groups(
                self._handle, ctypes.c_int32(int(lo_grp)), ctypes.c_int32(int(hi_grp))
            )

    def push_hard_seeds(self, seeds: Sequence[int] | np.ndarray) -> int:
        """Append training-only hard seeds (>= 1_000_000_000) to the Rust hard-seed bank."""
        if not self._has_hard_seed_abi:
            return 0
        arr = np.ascontiguousarray(seeds, dtype=np.uint64)
        if arr.size == 0:
            return 0
        return int(
            self._lib.bvec_push_hard_seeds(
                self._handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.c_int32(int(arr.size))
            )
        )

    def set_auto_hand_order(self, enabled: bool) -> None:
        self._lib.bvec_set_auto_hand_order(self._handle, ctypes.c_uint8(1 if enabled else 0))

    def reset(self, seeds: Optional[np.ndarray] = None) -> None:
        if seeds is not None:
            s = np.ascontiguousarray(seeds, dtype=np.uint64)
            assert s.shape == (self.num_envs,)
            sp = s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        else:
            sp = ctypes.POINTER(ctypes.c_uint64)()
        self._lib.bvec_reset(
            self._handle,
            sp,
            self._sf_p,
            self._si_p,
            self._cf_p,
            self._ci_p,
            self._cm_p,
        )

    def step(self, actions: np.ndarray) -> None:
        a = np.ascontiguousarray(actions, dtype=np.int32)
        assert a.shape == (self.num_envs,)
        self._lib.bvec_step(
            self._handle,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._sf_p,
            self._si_p,
            self._cf_p,
            self._ci_p,
            self._cm_p,
            self._rw_p,
            self._dn_p,
            self._inf_p,
        )

    def clone_from(self, src_env: "BalatroVecEnv", src_indices: Sequence[int] | np.ndarray) -> None:
        """Clone live engines from `src_env[src_indices[i]]` into `self[i]` and refresh obs (for Macro-EI)."""
        if not self._has_clone_abi:
            raise RuntimeError("bvec_clone_from not present in libbalatro_vec; rebuild balatro-vec.")
        idx = np.ascontiguousarray(src_indices, dtype=np.int32)
        assert idx.shape == (self.num_envs,)
        self._lib.bvec_clone_from(
            self._handle,
            src_env._handle,
            idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._sf_p,
            self._si_p,
            self._cf_p,
            self._ci_p,
            self._cm_p,
        )

    def heuristic_actions(self) -> np.ndarray:
        self._lib.bvec_heuristic_actions(self._handle, self._hb_p)
        return self._heur_buf

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.bvec_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
