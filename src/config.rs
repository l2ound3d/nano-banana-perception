use crate::prompts::{DepthPreset, NormalGlassMode, NormalPreset, PerceptionPass};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImageResolution {
    #[serde(rename = "1K")]
    R1K,
    #[serde(rename = "2K")]
    R2K,
    #[serde(rename = "4K")]
    R4K,
    #[serde(rename = "8K")]
    R8K,
}

impl ImageResolution {
    pub const ALL: [Self; 4] = [Self::R1K, Self::R2K, Self::R4K, Self::R8K];

    pub fn api_str(self) -> &'static str {
        match self {
            Self::R1K => "1K",
            Self::R2K => "2K",
            Self::R4K => "4K",
            Self::R8K => "8K",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::R1K => "1K (~1024px)",
            Self::R2K => "2K (~2048px)",
            Self::R4K => "4K (~4096px)",
            Self::R8K => "8K (~8192px)",
        }
    }

    /// Standard API output image price in USD ($30 per 1M output image tokens).
    pub fn standard_usd_per_image(self) -> f64 {
        match self {
            Self::R1K => 0.0336,
            Self::R2K => 0.0504,
            Self::R4K => 0.1134,
            Self::R8K => 0.3402,
        }
    }

    /// Batch API output image price in USD (50% discount: $15 per 1M output image tokens).
    pub fn batch_usd_per_image(self) -> f64 {
        self.standard_usd_per_image() * 0.5
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThinkingLevel {
    #[serde(rename = "minimal")]
    Minimal,
    #[serde(rename = "medium")]
    Medium,
    #[serde(rename = "high")]
    High,
}

impl ThinkingLevel {
    pub fn api_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Minimal => "Minimal (Fast)",
            Self::Medium => "Medium",
            Self::High => "High (Best Geometry)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputLayout {
    SubfolderPerImage,
    BesideSource,
}

impl OutputLayout {
    pub fn label(self) -> &'static str {
        match self {
            Self::SubfolderPerImage => "Subfolder per photo (<name>_maps/)",
            Self::BesideSource => "Right beside source photo",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub api_key: String,
    pub model: String,
    pub resolution: ImageResolution,
    pub thinking_level: ThinkingLevel,
    pub output_layout: OutputLayout,

    // Enabled passes
    pub pass_normal: bool,
    pub pass_depth_first: bool,
    pub pass_depth_through: bool,
    pub pass_albedo: bool,
    pub pass_mask: bool,

    // Mask target object description
    pub mask_target: String,

    // Prompt presets & modes
    pub normal_preset: NormalPreset,
    pub normal_glass_mode: NormalGlassMode,
    pub depth_preset: DepthPreset,

    // Post-processing options
    pub resize_to_source: bool,
    pub export_opengl_normal: bool,
    pub export_16bit_depth: bool,
    pub invert_16bit_depth_near_white: bool,
    pub depth_clip_max_meters: f32,
    pub export_binary_mask: bool,
    pub export_rgba_cutout: bool,
    pub skip_existing_outputs: bool,

    // Optional prompt overrides (empty = use built-in official prompt)
    pub custom_normal_prompt: String,
    pub custom_depth_first_prompt: String,
    pub custom_depth_through_prompt: String,
    pub custom_albedo_prompt: String,
    pub custom_mask_prompt: String,
}

impl Default for AppConfig {
    fn default() -> Self {
        let env_key = std::env::var("GEMINI_API_KEY")
            .or_else(|_| std::env::var("GOOGLE_API_KEY"))
            .unwrap_or_default();

        Self {
            api_key: env_key,
            model: "gemini-nano-banana-3".to_string(),
            resolution: ImageResolution::R2K,
            thinking_level: ThinkingLevel::High,
            output_layout: OutputLayout::SubfolderPerImage,

            pass_normal: true,
            pass_depth_first: true,
            pass_depth_through: true,
            pass_albedo: true,
            pass_mask: true,

            mask_target: "the car".to_string(),

            normal_preset: NormalPreset::Structural9Anchor,
            normal_glass_mode: NormalGlassMode::FirstSurface,
            depth_preset: DepthPreset::DefaultCalibrated,

            resize_to_source: true,
            export_opengl_normal: true,
            export_16bit_depth: true,
            invert_16bit_depth_near_white: true,
            depth_clip_max_meters: 25.0,
            export_binary_mask: true,
            export_rgba_cutout: true,
            skip_existing_outputs: false,

            custom_normal_prompt: String::new(),
            custom_depth_first_prompt: String::new(),
            custom_depth_through_prompt: String::new(),
            custom_albedo_prompt: String::new(),
            custom_mask_prompt: String::new(),
        }
    }
}

impl AppConfig {
    /// Resolves the project-local data directory (`<project_root>/local_data/`).
    /// Never writes to `C:\Users\...\AppData` or OS system temp folders.
    pub fn local_data_dir() -> PathBuf {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                if let Some(parent_name) = exe_dir.file_name().and_then(|s| s.to_str()) {
                    if matches!(parent_name, "release" | "debug" | "deps") {
                        for ancestor in exe_dir.ancestors() {
                            if ancestor.join("Cargo.toml").is_file() {
                                return ancestor.join("local_data");
                            }
                        }
                    }
                }
                return exe_dir.join("local_data");
            }
        }
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join("local_data")
    }

    pub fn temp_dir() -> PathBuf {
        Self::local_data_dir().join("temp")
    }

    pub fn config_path() -> PathBuf {
        Self::local_data_dir().join("config.json")
    }

    pub fn batch_store_path() -> PathBuf {
        Self::local_data_dir().join("batch_jobs.json")
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        match fs::read_to_string(&path) {
            Ok(contents) => match serde_json::from_str::<AppConfig>(&contents) {
                Ok(mut cfg) => {
                    if cfg.api_key.trim().is_empty() {
                        if let Ok(env_key) = std::env::var("GEMINI_API_KEY")
                            .or_else(|_| std::env::var("GOOGLE_API_KEY"))
                        {
                            cfg.api_key = env_key;
                        }
                    }
                    if cfg.model.trim().is_empty() {
                        cfg.model = "gemini-nano-banana-3".to_string();
                    }
                    if cfg.mask_target.trim().is_empty() {
                        cfg.mask_target = "the car".to_string();
                    }
                    if cfg.depth_clip_max_meters <= 0.1 {
                        cfg.depth_clip_max_meters = 25.0;
                    }
                    cfg
                }
                Err(_) => Self::default(),
            },
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json)?;
        Ok(())
    }

    pub fn enabled_passes(&self) -> Vec<PerceptionPass> {
        let mut out = Vec::new();
        if self.pass_normal {
            out.push(PerceptionPass::Normal);
        }
        if self.pass_depth_first {
            out.push(PerceptionPass::DepthFirstSurface);
        }
        if self.pass_depth_through {
            out.push(PerceptionPass::DepthThroughGlass);
        }
        if self.pass_albedo {
            out.push(PerceptionPass::Albedo);
        }
        if self.pass_mask {
            out.push(PerceptionPass::ObjectMask);
        }
        out
    }

    pub fn custom_prompt_for(&self, pass: PerceptionPass) -> &str {
        match pass {
            PerceptionPass::Normal => &self.custom_normal_prompt,
            PerceptionPass::DepthFirstSurface => &self.custom_depth_first_prompt,
            PerceptionPass::DepthThroughGlass => &self.custom_depth_through_prompt,
            PerceptionPass::Albedo => &self.custom_albedo_prompt,
            PerceptionPass::ObjectMask => &self.custom_mask_prompt,
        }
    }

    pub fn custom_prompt_mut(&mut self, pass: PerceptionPass) -> &mut String {
        match pass {
            PerceptionPass::Normal => &mut self.custom_normal_prompt,
            PerceptionPass::DepthFirstSurface => &mut self.custom_depth_first_prompt,
            PerceptionPass::DepthThroughGlass => &mut self.custom_depth_through_prompt,
            PerceptionPass::Albedo => &mut self.custom_albedo_prompt,
            PerceptionPass::ObjectMask => &mut self.custom_mask_prompt,
        }
    }
}
