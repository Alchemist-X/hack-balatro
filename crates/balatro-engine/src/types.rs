//! Core public types for the Balatro 1.0.1o-FULL high-fidelity engine.

use balatro_spec::{Seal, TagSpec};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

pub const ACTION_DIM: usize = 102;
pub const HAND_LIMIT: usize = 8;
pub const JOKER_LIMIT: usize = 5;
pub const SHOP_LIMIT: usize = 10;
pub const CONSUMABLE_SLOT_LIMIT: usize = 2;
pub const SHOP_CONSUMABLE_SLOTS: usize = 2;
pub const NUM_HAND_TYPES: usize = 12;

pub const HAND_KEYS: [&str; NUM_HAND_TYPES] = [
    "high_card",
    "pair",
    "two_pair",
    "three_of_kind",
    "straight",
    "flush",
    "full_house",
    "four_of_a_kind",
    "straight_flush",
    "five_of_a_kind",
    "flush_house",
    "flush_five",
];

pub const HAND_NAMES: [&str; NUM_HAND_TYPES] = [
    "High Card",
    "Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
    "Five of a Kind",
    "Flush House",
    "Flush Five",
];

#[inline]
pub fn hand_key_to_idx(key: &str) -> usize {
    match key {
        "high_card" => 0,
        "pair" => 1,
        "two_pair" => 2,
        "three_of_kind" => 3,
        "straight" => 4,
        "flush" => 5,
        "full_house" => 6,
        "four_of_a_kind" => 7,
        "straight_flush" => 8,
        "five_of_a_kind" => 9,
        "flush_house" => 10,
        "flush_five" => 11,
        _ => 0,
    }
}

#[inline]
pub fn hand_type_to_key(name: &str) -> &'static str {
    match name {
        "High Card" | "high_card" => "high_card",
        "Pair" | "pair" => "pair",
        "Two Pair" | "two_pair" => "two_pair",
        "Three of a Kind" | "three_of_kind" => "three_of_kind",
        "Straight" | "straight" => "straight",
        "Flush" | "flush" => "flush",
        "Full House" | "full_house" => "full_house",
        "Four of a Kind" | "four_of_a_kind" => "four_of_a_kind",
        "Straight Flush" | "Royal Flush" | "straight_flush" => "straight_flush",
        "Five of a Kind" | "five_of_a_kind" => "five_of_a_kind",
        "Flush House" | "flush_house" => "flush_house",
        "Flush Five" | "flush_five" => "flush_five",
        _ => "high_card",
    }
}

#[inline]
pub fn balatro_hand_order_for_key(key: &str) -> i32 {
    match key {
        "flush_five" => 1,
        "flush_house" => 2,
        "five_of_a_kind" => 3,
        "straight_flush" => 4,
        "four_of_a_kind" => 5,
        "full_house" => 6,
        "flush" => 7,
        "straight" => 8,
        "three_of_kind" => 9,
        "two_pair" => 10,
        "pair" => 11,
        "high_card" => 12,
        _ => 99,
    }
}

#[inline]
pub fn f64_to_i32_sat(v: f64) -> i32 {
    if !v.is_finite() {
        if v.is_sign_negative() {
            i32::MIN
        } else {
            i32::MAX
        }
    } else {
        v.round().clamp(i32::MIN as f64, i32::MAX as f64) as i32
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum Phase {
    PreBlind,
    Blind,
    PostBlind,
    Shop,
    CashOut,
    End,
}

impl Phase {
    pub fn as_stage_name(&self) -> &'static str {
        match self {
            Self::PreBlind => "Stage_PreBlind",
            Self::Blind => "Stage_Blind",
            Self::PostBlind => "Stage_PostBlind",
            Self::Shop => "Stage_Shop",
            Self::CashOut => "Stage_CashOut",
            Self::End => "Stage_End",
        }
    }

    pub fn as_lua_state_name(&self) -> &'static str {
        match self {
            Self::PreBlind => "BLIND_SELECT",
            Self::Blind => "SELECTING_HAND",
            Self::PostBlind => "ROUND_EVAL",
            Self::Shop => "SHOP",
            Self::CashOut => "CASH_OUT",
            Self::End => "GAME_OVER",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum BlindKind {
    Small,
    Big,
    Boss(String),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum BlindSlot {
    Small,
    Big,
    Boss,
}

impl BlindSlot {
    pub(crate) fn action_index(self) -> usize {
        match self {
            Self::Small => 10,
            Self::Big => 11,
            Self::Boss => 12,
        }
    }

    pub(crate) fn next(self) -> Option<Self> {
        match self {
            Self::Small => Some(Self::Big),
            Self::Big => Some(Self::Boss),
            Self::Boss => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) enum BlindProgress {
    Select,
    Upcoming,
    Current,
    Skipped,
    Defeated,
}

impl BlindProgress {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Select => "Select",
            Self::Upcoming => "Upcoming",
            Self::Current => "Current",
            Self::Skipped => "Skipped",
            Self::Defeated => "Defeated",
        }
    }
}

/// All 28 vanilla Boss Blinds (`blind.lua` + `game.lua:P_BLINDS`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum BossEffect {
    TheGoad,
    TheHead,
    TheClub,
    TheWindow,
    ThePlant,
    ThePsychic,
    TheNeedle,
    TheWater,
    TheWall,
    TheFlint,
    TheEye,
    TheMouth,
    TheHook,
    TheOx,
    TheTooth,
    TheManacle,
    TheArm,
    TheSerpent,
    ThePillar,
    TheWheel,
    TheHouse,
    TheMark,
    TheFish,
    VioletVessel,
    CeruleanBell,
    AmberAcorn,
    VerdantLeaf,
    CrimsonHeart,
}

impl BossEffect {
    pub fn from_blind_name(name: &str) -> Option<Self> {
        match name {
            "The Goad" | "bl_goad" => Some(Self::TheGoad),
            "The Head" | "bl_head" => Some(Self::TheHead),
            "The Club" | "bl_club" => Some(Self::TheClub),
            "The Window" | "bl_window" => Some(Self::TheWindow),
            "The Plant" | "bl_plant" => Some(Self::ThePlant),
            "The Psychic" | "bl_psychic" => Some(Self::ThePsychic),
            "The Needle" | "bl_needle" => Some(Self::TheNeedle),
            "The Water" | "bl_water" => Some(Self::TheWater),
            "The Wall" | "bl_wall" => Some(Self::TheWall),
            "The Flint" | "bl_flint" => Some(Self::TheFlint),
            "The Eye" | "bl_eye" => Some(Self::TheEye),
            "The Mouth" | "bl_mouth" => Some(Self::TheMouth),
            "The Hook" | "bl_hook" => Some(Self::TheHook),
            "The Ox" | "bl_ox" => Some(Self::TheOx),
            "The Tooth" | "bl_tooth" => Some(Self::TheTooth),
            "The Manacle" | "bl_manacle" => Some(Self::TheManacle),
            "The Arm" | "bl_arm" => Some(Self::TheArm),
            "The Serpent" | "bl_serpent" => Some(Self::TheSerpent),
            "The Pillar" | "bl_pillar" => Some(Self::ThePillar),
            "The Wheel" | "bl_wheel" => Some(Self::TheWheel),
            "The House" | "bl_house" => Some(Self::TheHouse),
            "The Mark" | "bl_mark" => Some(Self::TheMark),
            "The Fish" | "bl_fish" => Some(Self::TheFish),
            "Violet Vessel" | "bl_final_vessel" => Some(Self::VioletVessel),
            "Cerulean Bell" | "bl_final_bell" => Some(Self::CeruleanBell),
            "Amber Acorn" | "bl_final_acorn" => Some(Self::AmberAcorn),
            "Verdant Leaf" | "bl_final_leaf" => Some(Self::VerdantLeaf),
            "Crimson Heart" | "bl_final_heart" => Some(Self::CrimsonHeart),
            _ => None,
        }
    }

    pub fn index(self) -> u8 {
        match self {
            Self::TheGoad => 1,
            Self::TheHead => 2,
            Self::TheClub => 3,
            Self::TheWindow => 4,
            Self::ThePlant => 5,
            Self::ThePsychic => 6,
            Self::TheNeedle => 7,
            Self::TheWater => 8,
            Self::TheWall => 9,
            Self::TheFlint => 10,
            Self::TheEye => 11,
            Self::TheMouth => 12,
            Self::TheHook => 13,
            Self::TheOx => 14,
            Self::TheTooth => 15,
            Self::TheManacle => 16,
            Self::TheArm => 17,
            Self::TheSerpent => 18,
            Self::ThePillar => 19,
            Self::TheWheel => 20,
            Self::TheHouse => 21,
            Self::TheMark => 22,
            Self::TheFish => 23,
            Self::VioletVessel => 24,
            Self::CeruleanBell => 25,
            Self::AmberAcorn => 26,
            Self::VerdantLeaf => 27,
            Self::CrimsonHeart => 28,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum Suit {
    Spades,
    Hearts,
    Diamonds,
    Clubs,
}

impl Suit {
    #[inline]
    pub fn index(self) -> usize {
        match self {
            Self::Spades => 0,
            Self::Hearts => 1,
            Self::Diamonds => 2,
            Self::Clubs => 3,
        }
    }

    #[inline]
    pub fn from_index(i: usize) -> Self {
        match i % 4 {
            0 => Self::Spades,
            1 => Self::Hearts,
            2 => Self::Diamonds,
            _ => Self::Clubs,
        }
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Spades => "Spades",
            Self::Hearts => "Hearts",
            Self::Diamonds => "Diamonds",
            Self::Clubs => "Clubs",
        }
    }

    #[inline]
    pub fn code(self) -> char {
        match self {
            Self::Spades => 'S',
            Self::Hearts => 'H',
            Self::Diamonds => 'D',
            Self::Clubs => 'C',
        }
    }

    #[inline]
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s {
            "Spades" | "S" => Some(Self::Spades),
            "Hearts" | "H" => Some(Self::Hearts),
            "Diamonds" | "D" => Some(Self::Diamonds),
            "Clubs" | "C" => Some(Self::Clubs),
            _ => None,
        }
    }

    #[inline]
    pub fn is_red(self) -> bool {
        matches!(self, Self::Hearts | Self::Diamonds)
    }

    #[inline]
    pub fn is_black(self) -> bool {
        matches!(self, Self::Spades | Self::Clubs)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Rank {
    Two,
    Three,
    Four,
    Five,
    Six,
    Seven,
    Eight,
    Nine,
    Ten,
    Jack,
    Queen,
    King,
    Ace,
}

impl Rank {
    pub const ALL: [Rank; 13] = [
        Rank::Two,
        Rank::Three,
        Rank::Four,
        Rank::Five,
        Rank::Six,
        Rank::Seven,
        Rank::Eight,
        Rank::Nine,
        Rank::Ten,
        Rank::Jack,
        Rank::Queen,
        Rank::King,
        Rank::Ace,
    ];

    #[inline]
    pub fn index(self) -> usize {
        match self {
            Self::Two => 0,
            Self::Three => 1,
            Self::Four => 2,
            Self::Five => 3,
            Self::Six => 4,
            Self::Seven => 5,
            Self::Eight => 6,
            Self::Nine => 7,
            Self::Ten => 8,
            Self::Jack => 9,
            Self::Queen => 10,
            Self::King => 11,
            Self::Ace => 12,
        }
    }

    /// Vanilla Balatro `card:get_id()`: Two=2 .. Ten=10, Jack=11, Queen=12, King=13, Ace=14.
    #[inline]
    pub fn vanilla_id(self) -> i32 {
        self.index() as i32 + 2
    }

    #[inline]
    pub fn from_index(i: usize) -> Self {
        Self::ALL[i % 13]
    }

    #[inline]
    pub fn from_code(c: char) -> Option<Self> {
        match c {
            '2' => Some(Self::Two),
            '3' => Some(Self::Three),
            '4' => Some(Self::Four),
            '5' => Some(Self::Five),
            '6' => Some(Self::Six),
            '7' => Some(Self::Seven),
            '8' => Some(Self::Eight),
            '9' => Some(Self::Nine),
            'T' => Some(Self::Ten),
            'J' => Some(Self::Jack),
            'Q' => Some(Self::Queen),
            'K' => Some(Self::King),
            'A' => Some(Self::Ace),
            _ => None,
        }
    }

    #[inline]
    pub fn code(self) -> char {
        match self {
            Self::Two => '2',
            Self::Three => '3',
            Self::Four => '4',
            Self::Five => '5',
            Self::Six => '6',
            Self::Seven => '7',
            Self::Eight => '8',
            Self::Nine => '9',
            Self::Ten => 'T',
            Self::Jack => 'J',
            Self::Queen => 'Q',
            Self::King => 'K',
            Self::Ace => 'A',
        }
    }

    #[inline]
    pub fn chip_value(self) -> i32 {
        match self {
            Self::Two => 2,
            Self::Three => 3,
            Self::Four => 4,
            Self::Five => 5,
            Self::Six => 6,
            Self::Seven => 7,
            Self::Eight => 8,
            Self::Nine => 9,
            Self::Ten | Self::Jack | Self::Queen | Self::King => 10,
            Self::Ace => 11,
        }
    }

    #[inline]
    pub fn is_face(self) -> bool {
        matches!(self, Self::Jack | Self::Queen | Self::King)
    }

    #[inline]
    pub fn rank_up(self) -> Self {
        Self::from_index((self.index() + 1) % 13)
    }
}

/// Vanilla `CardArea` hand sorting mode (`cardarea.lua:23,577-590`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum HandSortMode {
    #[default]
    RankDesc,
    SuitDesc,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CardInstance {
    pub card_id: u32,
    pub rank: Rank,
    pub suit: Suit,
    /// Original suit before any suit-conversion Tarot/Spectral (`base.suit_nominal_original` in `card.lua:138-141`).
    #[serde(default)]
    pub original_suit: Option<Suit>,
    pub enhancement: Option<String>,
    pub edition: Option<String>,
    pub seal: Option<String>,
    /// Permanent chip bonus (e.g. from Hiker).
    #[serde(default)]
    pub perma_bonus: i32,
    /// Vanilla `card.sort_id` used by `pseudoshuffle` before shuffling deck.
    #[serde(default)]
    pub sort_id: u32,
    /// Set to `true` when played this Ante (used by Boss `The Pillar`).
    #[serde(default)]
    pub played_this_ante: bool,
    /// Whether this card is currently debuffed by active Boss Blind.
    #[serde(default)]
    pub debuffed: bool,
    /// Whether this card is currently flipped face-down (`The Wheel`/`House`/`Mark`/`Fish`).
    #[serde(default)]
    pub face_down: bool,
    /// Whether this card is forcibly highlighted (`Cerulean Bell`).
    #[serde(default)]
    pub forced_selection: bool,
}

impl CardInstance {
    pub fn new(card_id: u32, rank: Rank, suit: Suit) -> Self {
        Self {
            card_id,
            rank,
            suit,
            original_suit: Some(suit),
            enhancement: None,
            edition: None,
            seal: None,
            perma_bonus: 0,
            sort_id: card_id,
            played_this_ante: false,
            debuffed: false,
            face_down: false,
            forced_selection: false,
        }
    }

    /// Exact port of vanilla `Card:get_nominal(mod)` (`card.lua:122-141, 950-955`).
    /// Used by `CardArea:sort('desc' | 'suit desc')` descending.
    #[inline]
    pub fn vanilla_nominal(&self, sort_by_suit: bool) -> f64 {
        let base_nominal = self.rank.chip_value() as f64;
        let face_nominal = match self.rank {
            Rank::Jack => 0.1,
            Rank::Queen => 0.2,
            Rank::King => 0.3,
            Rank::Ace => 0.4,
            _ => 0.0,
        };
        let suit_nom = |s: Suit| -> f64 {
            match s {
                Suit::Diamonds => 0.01,
                Suit::Clubs => 0.02,
                Suit::Hearts => 0.03,
                Suit::Spades => 0.04,
            }
        };
        let suit_nominal = suit_nom(self.suit);
        let suit_nominal_original = suit_nom(self.original_suit.unwrap_or(self.suit)) * 0.1;
        let mult = if self.is_stone() {
            -1000.0
        } else if sort_by_suit {
            1000.0
        } else {
            1.0
        };
        let unique_val = 1.0 - (self.card_id as f64) / 1_603_301.0;
        base_nominal
            + suit_nominal * mult
            + suit_nominal_original * 0.0001 * mult
            + face_nominal
            + 0.000001 * unique_val
    }

    /// Key format matching real BalatroBot client (`"S_A"`, `"D_T"`, `"C_9"`).
    pub fn key(&self) -> String {
        format!("{}_{}", self.suit.code(), self.rank.code())
    }

    #[inline]
    pub fn rank_index(&self) -> usize {
        self.rank.index()
    }

    #[inline]
    pub fn suit_index(&self) -> usize {
        self.suit.index()
    }

    #[inline]
    pub fn is_stone(&self) -> bool {
        self.enhancement.as_deref() == Some("m_stone")
    }

    #[inline]
    pub fn is_wild(&self) -> bool {
        self.enhancement.as_deref() == Some("m_wild")
    }

    /// Vanilla `card:get_id()` — returns a unique negative id for Stone cards so they never pair.
    #[inline]
    pub fn effective_rank_id(&self) -> i32 {
        if self.is_stone() {
            -(self.card_id as i32) - 100
        } else {
            self.rank.vanilla_id()
        }
    }

    /// Base chip value of the card (Stone cards contribute 0 base nominal + 50 enhancement chips).
    #[inline]
    pub fn chip_value(&self) -> i32 {
        if self.is_stone() {
            0
        } else {
            self.rank.chip_value()
        }
    }

    #[inline]
    pub fn is_face_card(&self) -> bool {
        !self.is_stone() && self.rank.is_face()
    }

    /// Exact port of vanilla `Card:is_face(from_boss)` (`card.lua:964-970`):
    /// with `Pareidolia`, even Stone Cards count as face cards!
    #[inline]
    pub fn is_face_with_pareidolia(&self, pareidolia: bool, from_boss: bool) -> bool {
        if self.debuffed && !from_boss {
            return false;
        }
        pareidolia || (!self.is_stone() && self.rank.is_face())
    }

    /// Vanilla `Card:is_suit(suit, bypass_debuff, flush_calc)`.
    #[inline]
    pub fn matches_suit(&self, target: Suit, smeared: bool, bypass_debuff: bool, flush_calc: bool) -> bool {
        if self.is_stone() {
            return false;
        }
        if flush_calc {
            if self.is_wild() && !self.debuffed {
                return true;
            }
            if smeared && self.suit.is_red() == target.is_red() {
                return true;
            }
            return self.suit == target;
        }
        if self.debuffed && !bypass_debuff {
            return false;
        }
        if self.is_wild() {
            return true;
        }
        if smeared && self.suit.is_red() == target.is_red() {
            return true;
        }
        self.suit == target
    }

    #[inline]
    pub fn typed_seal(&self) -> Seal {
        Seal::from_opt_string(&self.seal)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct JokerInstance {
    pub joker_id: String,
    pub name: String,
    pub base_cost: i32,
    pub cost: i32,
    pub buy_cost: i32,
    pub sell_value: i32,
    pub extra_sell_value: i32,
    pub rarity: i32,
    pub edition: Option<String>,
    pub slot_index: usize,
    pub activation_class: String,
    pub wiki_effect_text_en: String,
    #[serde(default)]
    pub remaining_uses: Option<u32>,
    #[serde(default)]
    pub runtime_state: BTreeMap<String, f64>,
    #[serde(default)]
    pub sort_id: u32,
    #[serde(default)]
    pub debuffed: bool,
    #[serde(default)]
    pub face_down: bool,
    #[serde(default)]
    pub eternal: bool,
    #[serde(default)]
    pub perishable_tally: Option<i32>,
    #[serde(default)]
    pub rental: bool,
    #[serde(default)]
    pub couponed: bool,
    /// `G.GAME.hands_played` when this Joker was created (for Loyalty Card).
    #[serde(default)]
    pub hands_played_at_create: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ShopSlot {
    pub slot: usize,
    pub joker: JokerInstance,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ShopItemKind {
    Joker(JokerInstance),
    Consumable(ConsumableInstance),
    PlayingCard {
        card: CardInstance,
        buy_cost: i32,
        couponed: bool,
    },
}

/// Ordered entry inside vanilla `G.shop_jokers` (holds Jokers, Tarots, Planets,
/// Spectrals on Ghost Deck, and Playing Cards with Magic Trick / Illusion).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ShopCard {
    pub slot: usize,
    pub item: ShopItemKind,
}

impl ShopCard {
    pub fn buy_cost(&self) -> i32 {
        match &self.item {
            ShopItemKind::Joker(j) => j.buy_cost,
            ShopItemKind::Consumable(c) => c.buy_cost,
            ShopItemKind::PlayingCard { buy_cost, .. } => *buy_cost,
        }
    }

    pub fn set_couponed(&mut self) {
        match &mut self.item {
            ShopItemKind::Joker(j) => {
                j.couponed = true;
                j.buy_cost = 0;
            }
            ShopItemKind::Consumable(c) => {
                c.couponed = true;
                c.buy_cost = 0;
            }
            ShopItemKind::PlayingCard { buy_cost, couponed, .. } => {
                *couponed = true;
                *buy_cost = 0;
            }
        }
    }

    pub fn key(&self) -> String {
        match &self.item {
            ShopItemKind::Joker(j) => j.joker_id.clone(),
            ShopItemKind::Consumable(c) => c.consumable_id.clone(),
            ShopItemKind::PlayingCard { card, .. } => card.key(),
        }
    }

    pub fn name(&self) -> String {
        match &self.item {
            ShopItemKind::Joker(j) => j.name.clone(),
            ShopItemKind::Consumable(c) => c.name.clone(),
            ShopItemKind::PlayingCard { card, .. } => card.key(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConsumableInstance {
    pub consumable_id: String,
    pub name: String,
    pub set: String,
    pub cost: i32,
    pub buy_cost: i32,
    pub sell_value: i32,
    #[serde(default)]
    pub extra_sell_value: i32,
    pub slot_index: usize,
    pub config: BTreeMap<String, serde_json::Value>,
    /// `"e_negative"` for Perkeo copies (adds +1 effective consumable slot).
    #[serde(default)]
    pub edition: Option<String>,
    #[serde(default)]
    pub couponed: bool,
    #[serde(default)]
    pub sort_id: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VoucherInstance {
    pub voucher_id: String,
    pub name: String,
    pub cost: i32,
    pub effect_key: String,
    pub description: String,
    #[serde(default)]
    pub extra: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TagInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub orbital_hand: Option<String>,
}

impl TagInfo {
    pub fn from_spec(spec: &TagSpec, orbital_hand: Option<String>) -> Self {
        Self {
            id: spec.id.clone(),
            name: spec.name.clone(),
            description: spec.description.clone(),
            orbital_hand,
        }
    }
}

/// An unconsumed Skip-Blind Tag sitting in `G.GAME.tags`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActiveTag {
    pub tag_id: String,
    pub name: String,
    pub orbital_hand: Option<String>,
    pub triggered: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum PackType {
    Arcana,
    Celestial,
    Spectral,
    Standard,
    Buffoon,
    MegaArcana,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BoosterPackChoice {
    pub index: usize,
    pub consumable_id: Option<String>,
    pub joker_id: Option<String>,
    pub joker: Option<JokerInstance>,
    pub card: Option<CardInstance>,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BoosterPackInstance {
    #[serde(default)]
    pub booster_id: String,
    pub pack_type: String,
    #[serde(default)]
    pub kind: String,
    pub cost: i32,
    #[serde(default)]
    pub base_cost: i32,
    #[serde(default)]
    pub extra: usize,
    #[serde(default)]
    pub couponed: bool,
    #[serde(default)]
    pub from_tag: bool,
    pub choices: Vec<BoosterPackChoice>,
    pub picks_remaining: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RngTraceEntry {
    pub index: usize,
    pub domain: String,
    pub value: String,
    pub candidates: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct JokerResolutionTrace {
    pub order: usize,
    pub joker_id: String,
    pub joker_name: String,
    pub slot_index: usize,
    pub stage: String,
    pub supported: bool,
    pub matched: bool,
    pub retrigger_count: i32,
    pub effect_key: Option<String>,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct TransitionTrace {
    pub transient_lua_states: Vec<String>,
    pub rng_calls: Vec<RngTraceEntry>,
    pub joker_resolution: Vec<JokerResolutionTrace>,
    pub retrigger_supported: bool,
    pub notes: Vec<String>,
    #[serde(default)]
    pub final_chips: Option<f64>,
    #[serde(default)]
    pub final_mult: Option<f64>,
    #[serde(default)]
    pub hand_score: Option<f64>,
}

impl TransitionTrace {
    pub fn add_transient(&mut self, lua_state: impl Into<String>) {
        let name = lua_state.into();
        if !self.transient_lua_states.contains(&name) {
            self.transient_lua_states.push(name);
        }
    }

    pub fn add_note(&mut self, note: impl Into<String>) {
        self.notes.push(note.into());
    }

    pub fn add_rng_call(
        &mut self,
        domain: impl Into<String>,
        value: impl Into<String>,
        candidates: Vec<String>,
    ) {
        let index = self.rng_calls.len();
        self.rng_calls.push(RngTraceEntry {
            index,
            domain: domain.into(),
            value: value.into(),
            candidates,
        });
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct HandStats {
    pub level: i32,
    pub played: i32,
    pub played_this_round: i32,
    pub order: i32,
    pub chips: i32,
    pub mult: i32,
    #[serde(default = "default_visible")]
    pub visible: bool,
}

fn default_visible() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Snapshot {
    pub phase: Phase,
    pub stage: String,
    pub lua_state: String,
    pub round: i32,
    pub ante: i32,
    pub stake: i32,
    pub blind_name: String,
    pub boss_effect: String,
    #[serde(default)]
    pub boss_blind_name: String,
    #[serde(default)]
    pub boss_blind_id: String,
    #[serde(default)]
    pub boss_blind_disabled: bool,
    pub score: i32,
    pub required_score: i32,
    #[serde(default)]
    pub score_f64: f64,
    #[serde(default)]
    pub required_score_f64: f64,
    #[serde(default)]
    pub last_final_chips: f64,
    #[serde(default)]
    pub last_final_mult: f64,
    pub plays: i32,
    pub discards: i32,
    #[serde(default)]
    pub hands_played_this_round: i32,
    #[serde(default)]
    pub discards_used_this_round: i32,
    pub money: i32,
    pub shop_reroll_cost: i32,
    pub shop_reroll_count: i32,
    #[serde(default)]
    pub free_rerolls: i32,
    pub reward: i32,
    pub deck: Vec<CardInstance>,
    pub available: Vec<CardInstance>,
    pub selected: Vec<CardInstance>,
    pub discarded: Vec<CardInstance>,
    pub jokers: Vec<JokerInstance>,
    pub shop_jokers: Vec<JokerInstance>,
    pub consumables: Vec<ConsumableInstance>,
    pub shop_consumables: Vec<ConsumableInstance>,
    #[serde(default)]
    pub shop_cards: Vec<ShopCard>,
    pub consumable_slot_limit: usize,
    #[serde(default)]
    pub joker_slot_limit: usize,
    #[serde(default)]
    pub hand_size: usize,
    pub hand_levels: BTreeMap<String, i32>,
    #[serde(default)]
    pub hand_stats: BTreeMap<String, HandStats>,
    pub blind_states: BTreeMap<String, String>,
    pub selected_slots: Vec<usize>,
    pub owned_vouchers: Vec<String>,
    pub shop_voucher: Option<VoucherInstance>,
    #[serde(default)]
    pub shop_vouchers: Vec<VoucherInstance>,
    pub shop_packs: Vec<BoosterPackInstance>,
    pub open_pack: Option<BoosterPackInstance>,
    #[serde(default)]
    pub active_tags: Vec<ActiveTag>,
    pub won: bool,
    pub over: bool,
    #[serde(default)]
    pub seed_str: String,
    #[serde(default)]
    pub deck_name: String,
    #[serde(default)]
    pub stake_name: String,
    #[serde(default)]
    pub deck_limit: i32,
    #[serde(default)]
    pub play_card_limit: i32,
    #[serde(default)]
    pub pack_limit: Option<i32>,
    #[serde(default)]
    pub pack_highlighted_limit: Option<i32>,
    #[serde(default)]
    pub small_tag: Option<TagInfo>,
    #[serde(default)]
    pub big_tag: Option<TagInfo>,
    #[serde(default)]
    pub boss_tag: Option<TagInfo>,
    #[serde(default)]
    pub unused_discards: i32,
    #[serde(default)]
    pub skipped_blind_count: i32,
    #[serde(default)]
    pub small_blind_score: f64,
    #[serde(default)]
    pub big_blind_score: f64,
    #[serde(default)]
    pub boss_blind_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActionDescriptor {
    pub index: usize,
    pub name: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum EventStage {
    BlindPrePlay,
    OnPlayed,
    CardScored,
    HeldInHand,
    JokerPostScore,
    EndOfHand,
    EndOfRound,
    CashOut,
    Shop,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Event {
    pub stage: EventStage,
    pub kind: String,
    pub summary: String,
    pub activation_stage: Option<String>,
    pub joker_slot: Option<usize>,
    pub joker_id: Option<String>,
    pub source_card_slot: Option<usize>,
    pub effect_text_en: Option<String>,
    pub chips_delta: Option<i32>,
    pub mult_delta: Option<f64>,
    pub xmult_delta: Option<f64>,
    pub money_delta: Option<i32>,
    pub state_delta: BTreeMap<String, serde_json::Value>,
    pub payload: BTreeMap<String, serde_json::Value>,
}

pub fn make_event(stage: EventStage, kind: impl Into<String>, summary: impl Into<String>) -> Event {
    Event {
        stage,
        kind: kind.into(),
        summary: summary.into(),
        activation_stage: None,
        joker_slot: None,
        joker_id: None,
        source_card_slot: None,
        effect_text_en: None,
        chips_delta: None,
        mult_delta: None,
        xmult_delta: None,
        money_delta: None,
        state_delta: BTreeMap::new(),
        payload: BTreeMap::new(),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn make_event_details(
    stage: EventStage,
    kind: impl Into<String>,
    summary: impl Into<String>,
    joker_slot: Option<usize>,
    joker_id: Option<&str>,
    source_card_slot: Option<usize>,
    mult_delta: Option<f64>,
    xmult_delta: Option<f64>,
    money_delta: Option<i32>,
) -> Event {
    let mut ev = make_event(stage, kind, summary);
    ev.joker_slot = joker_slot;
    ev.joker_id = joker_id.map(str::to_string);
    ev.source_card_slot = source_card_slot;
    ev.mult_delta = mult_delta;
    ev.xmult_delta = xmult_delta;
    ev.money_delta = money_delta;
    ev
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Transition {
    pub snapshot_before: Snapshot,
    pub action: ActionDescriptor,
    pub events: Vec<Event>,
    pub trace: TransitionTrace,
    pub terminal: bool,
    pub snapshot_after: Snapshot,
}

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub ante_start: i32,
    pub stake: i32,
    pub max_ante: i32,
    /// Lowercase deck key: `"red"`, `"blue"`, `"yellow"`, `"green"`, `"black"`,
    /// `"magic"`, `"nebula"`, `"ghost"`, `"abandoned"`, `"checkered"`, `"zodiac"`,
    /// `"painted"`, `"anaglyph"`, `"plasma"`, `"erratic"`.
    pub deck_key: String,
    /// Authoritative Balatro seed string (e.g. `"U4CVJVIE"`, `"4WAX5M4D"`).
    /// When empty, `Engine::new` derives a deterministic 8-char Balatro seed string from `seed: u64`.
    pub seed_str: String,
    /// Treat all collection items (Jokers, Vouchers, Tags) as unlocked/discovered (`true` = standard full-unlock profile).
    pub all_unlocked: bool,
    /// Allow endless mode past `max_ante` instead of ending immediately with `won = true` on Ante 8 Boss clear.
    pub endless: bool,
    /// Optional continuous training-curriculum blind scale level (`1.0`=1x, `2.0`=2x, `3.0`=4x).
    /// `None` uses exact vanilla `1.0.1o-FULL` stake scaling (always `None` in eval/test!).
    pub blind_scale_override: Option<f64>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            ante_start: 1,
            stake: 1,
            max_ante: 8,
            deck_key: "red".to_string(),
            seed_str: String::new(),
            all_unlocked: true,
            endless: false,
            blind_scale_override: None,
        }
    }
}

pub fn stake_int_to_name(stake: i32) -> &'static str {
    match stake {
        1 => "WHITE",
        2 => "RED",
        3 => "GREEN",
        4 => "BLACK",
        5 => "BLUE",
        6 => "PURPLE",
        7 => "ORANGE",
        8 => "GOLD",
        _ => "WHITE",
    }
}

pub fn balatro_seed_str_to_u64(seed_str: &str) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    seed_str.hash(&mut h);
    h.finish()
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum EngineError {
    #[error("illegal action index {0}")]
    IllegalAction(usize),
}

pub fn action_name(index: usize) -> String {
    match index {
        0..=7 => format!("select_card_{index}"),
        8 => "play".to_string(),
        9 => "discard".to_string(),
        10..=12 => format!("select_blind_{}", index - 10),
        13 => "cashout".to_string(),
        14..=23 => format!("buy_shop_item_{}", index - 14),
        24..=25 => format!("buy_consumable_{}", index - 24),
        26..=27 => format!("sell_consumable_{}", index - 26),
        28 => "buy_voucher".to_string(),
        29..=30 => format!("buy_pack_{}", index - 29),
        31..=35 => format!("pick_pack_{}", index - 31),
        36 => "skip_pack".to_string(),
        37..=46 => format!("move_left_{}", index - 37),
        47..=56 => format!("move_right_{}", index - 47),
        57..=64 => format!("select_card_{}", index - 57 + 8),
        65 => "reroll_boss".to_string(),
        66 => "buy_voucher_1".to_string(),
        67..=69 => format!("sell_joker_{}", index - 67 + 5),
        70 => "next_round".to_string(),
        71..=78 => format!("use_consumable_{}", index - 71),
        79 => "reroll_shop".to_string(),
        80..=84 => format!("sell_joker_{}", index - 80),
        85 => "skip_blind".to_string(),
        86..=95 => format!("buy_and_use_shop_item_{}", index - 86),
        96..=101 => format!("sell_consumable_{}", index - 96 + 2),
        _ => format!("unknown_{index}"),
    }
}
