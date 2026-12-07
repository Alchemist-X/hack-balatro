"""Zero-copy ctypes + NumPy wrapper around Rust `libbalatro_vec`."""
from __future__ import annotations

import ctypes
import platform
from pathlib import Path
from typing import Optional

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

        self.state_dim = int(lib.bvec_state_dim())
        self.state_ids_dim = int(lib.bvec_state_ids_dim())
        self.max_cands = int(lib.bvec_max_cands())
        self.cand_dim = int(lib.bvec_cand_dim())
        self.info_dim = int(lib.bvec_info_dim())
        self.vocab_size = int(lib.bvec_vocab_size())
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
        self._heur_buf = np.zeros((self.num_envs,), dtype=np.int32)

        self._sf_p = self.state_f.ctypes.data_as(c_f32_p)
        self._si_p = self.state_ids.ctypes.data_as(c_i32_p)
        self._cf_p = self.cand_f.ctypes.data_as(c_f32_p)
        self._ci_p = self.cand_ids.ctypes.data_as(c_i32_p)
        self._cm_p = self.cand_mask.ctypes.data_as(c_u8_p)
        self._rw_p = self.rewards.ctypes.data_as(c_f32_p)
        self._dn_p = self.dones.ctypes.data_as(c_u8_p)
        self._inf_p = self.infos.ctypes.data_as(c_f32_p)
        self._hb_p = self._heur_buf.ctypes.data_as(c_i32_p)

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
        shop_loop_penalty: float = -0.005,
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

    def heuristic_actions(self) -> np.ndarray:
        self._lib.bvec_heuristic_actions(self._handle, self._hb_p)
        return self._heur_buf

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.bvec_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
