use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Seal applied to a playing card. Red Seal triggers a retrigger; other seals
/// have effects outside scoring (Gold = money, Blue = planet, Purple = tarot).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
pub enum Seal {
    #[default]
    None,
    Gold,
    Red,
    Blue,
    Purple,
}

impl Seal {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Gold => "Gold",
            Self::Red => "Red",
            Self::Blue => "Blue",
            Self::Purple => "Purple",
        }
    }

    pub fn from_opt_string(value: &Option<String>) -> Self {
        match value.as_deref() {
            Some("Red") => Self::Red,
            Some("Gold") => Self::Gold,
            Some("Blue") => Self::Blue,
            Some("Purple") => Self::Purple,
            _ => Self::None,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum BundleError {
    #[error("failed to read bundle from {path}: {source}")]
    Read {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse bundle json from {path}: {source}")]
    Parse {
        path: String,
        #[source]
        source: serde_json::Error,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SourceHashes {
    pub game_lua_sha256: String,
    pub wiki_jokers_sha256: String,
    pub love_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SourcePaths {
    pub love_path: String,
    pub game_lua_entry: String,
    pub wiki_jokers_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BundleMetadata {
    pub version: String,
    pub generated_at: String,
    pub source_hashes: SourceHashes,
    pub source_paths: SourcePaths,
    pub sprite_defaults: BTreeMap<String, SpriteDefaults>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpriteDefaults {
    pub atlas: String,
    pub frame_w: u32,
    pub frame_h: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpriteRef {
    pub atlas: String,
    pub x: i32,
    pub y: i32,
    pub frame_w: u32,
    pub frame_h: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HandSpec {
    pub key: String,
    pub name: String,
    pub base_chips: i32,
    pub base_mult: i32,
    pub level_chips: i32,
    pub level_mult: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BlindSpec {
    pub id: String,
    pub name: String,
    pub order: i32,
    pub dollars: i32,
    pub mult: f32,
    pub boss: bool,
    pub showdown: bool,
    pub min_ante: Option<i32>,
    pub max_ante: Option<i32>,
    pub debuff: BTreeMap<String, serde_json::Value>,
    pub sprite: Option<SpriteRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StakeSpec {
    pub id: String,
    pub name: String,
    pub order: i32,
    pub stake_level: i32,
    pub unlocked: bool,
    pub sprite: Option<SpriteRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConsumableSpec {
    pub id: String,
    pub name: String,
    pub set: String,
    pub order: i32,
    pub cost: i32,
    #[serde(default = "default_true")]
    pub unlocked: bool,
    #[serde(default)]
    pub softlock: bool,
    #[serde(default)]
    pub effect: Option<String>,
    pub config: BTreeMap<String, serde_json::Value>,
    pub sprite: Option<SpriteRef>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct JokerSpec {
    pub id: String,
    pub order: i32,
    pub name: String,
    pub set: String,
    #[serde(default)]
    pub base_cost: i32,
    pub cost: i32,
    pub rarity: i32,
    pub effect: Option<String>,
    pub config: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub wiki_effect_text_en: String,
    #[serde(default)]
    pub activation_class: String,
    #[serde(default)]
    pub source_refs: BTreeMap<String, String>,
    pub unlocked: bool,
    pub blueprint_compat: bool,
    pub perishable_compat: bool,
    pub eternal_compat: bool,
    #[serde(default)]
    pub enhancement_gate: Option<String>,
    #[serde(default)]
    pub no_pool_flag: Option<String>,
    #[serde(default)]
    pub yes_pool_flag: Option<String>,
    pub sprite: Option<SpriteRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VoucherSpec {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub order: i32,
    pub cost: i32,
    #[serde(default = "default_true")]
    pub unlocked: bool,
    #[serde(default)]
    pub requires: Vec<String>,
    pub effect_key: String,
    pub description: String,
    #[serde(default)]
    pub config: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BoosterSpec {
    pub id: String,
    pub name: String,
    pub order: i32,
    pub kind: String,
    pub weight: f64,
    pub cost: i32,
    pub extra: usize,
    pub choose: u32,
}

/// Skip-blind tag metadata. Mirrors the vanilla Balatro `G.P_TAGS` entries
/// (see `vendor/balatro/steam-local/extracted/game.lua:224-249`).
///
/// `effect_key` is a short stable handle (e.g. `"negative_next_joker"`) that
/// the engine matches on to dispatch the actual run-time effect. `description`
/// is the display string surfaced on the snapshot; it matches the real-client
/// Chinese format (`{C:...}` tags stripped, lines joined with spaces) so
/// sim ↔ real-client diffs compare equal by intent.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TagSpec {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub order: i32,
    #[serde(default)]
    pub min_ante: Option<i32>,
    #[serde(default)]
    pub requires: Option<String>,
    pub effect_key: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ShopWeights {
    pub common: f32,
    pub uncommon: f32,
    pub rare: f32,
    pub legendary: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RulesetBundle {
    pub metadata: BundleMetadata,
    pub hand_specs: Vec<HandSpec>,
    pub ante_base_scores: Vec<i32>,
    pub blinds: Vec<BlindSpec>,
    pub stakes: Vec<StakeSpec>,
    pub jokers: Vec<JokerSpec>,
    pub consumables: Vec<ConsumableSpec>,
    pub sprite_manifest: BTreeMap<String, String>,
    pub shop_weights: ShopWeights,
    #[serde(default)]
    pub vouchers: Vec<VoucherSpec>,
    #[serde(default)]
    pub boosters: Vec<BoosterSpec>,
    /// Skip-blind tag catalog. Optional on disk; engines fall back to a
    /// hand-written default pool (24 vanilla tags) when absent so existing
    /// bundle JSONs keep working.
    #[serde(default)]
    pub tags: Vec<TagSpec>,
}

impl RulesetBundle {
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, BundleError> {
        let path = path.as_ref();
        let raw = fs::read_to_string(path).map_err(|source| BundleError::Read {
            path: path.display().to_string(),
            source,
        })?;
        serde_json::from_str(&raw).map_err(|source| BundleError::Parse {
            path: path.display().to_string(),
            source,
        })
    }

    pub fn stake_by_level(&self, level: i32) -> Option<&StakeSpec> {
        self.stakes.iter().find(|stake| stake.stake_level == level)
    }

    pub fn blind_by_id(&self, blind_id: &str) -> Option<&BlindSpec> {
        self.blinds.iter().find(|blind| blind.id == blind_id)
    }

    pub fn joker_by_id(&self, joker_id: &str) -> Option<&JokerSpec> {
        self.jokers.iter().find(|joker| joker.id == joker_id)
    }

    pub fn consumable_by_id(&self, consumable_id: &str) -> Option<&ConsumableSpec> {
        self.consumables.iter().find(|c| c.id == consumable_id)
    }

    pub fn tag_by_id(&self, tag_id: &str) -> Option<&TagSpec> {
        self.tags.iter().find(|t| t.id == tag_id)
    }
}

#[cfg(test)]
mod tests {
    use super::RulesetBundle;
    use std::path::PathBuf;

    fn fixture_bundle() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/ruleset/balatro-1.0.1o-full.json")
    }

    #[test]
    fn bundle_fixture_loads() {
        let bundle = RulesetBundle::load_from_path(fixture_bundle()).expect("fixture bundle");
        assert_eq!(bundle.metadata.version, "1.0.1o-FULL");
        assert!(bundle.jokers.len() >= 150);
        assert!(bundle
            .jokers
            .iter()
            .all(|joker| joker.base_cost > 0 && !joker.wiki_effect_text_en.is_empty()));
        assert!(bundle.blinds.len() >= 30);
        assert_eq!(bundle.stakes.len(), 8);
        assert_eq!(bundle.ante_base_scores.len(), 8);
    }
}
