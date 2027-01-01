use crate::config::AppConfig;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PerceptionPass {
    Normal,
    DepthFirstSurface,
    DepthThroughGlass,
    Albedo,
    ObjectMask,
}

impl PerceptionPass {
    pub const ALL: [Self; 5] = [
        Self::Normal,
        Self::DepthFirstSurface,
        Self::DepthThroughGlass,
        Self::Albedo,
        Self::ObjectMask,
    ];

    pub fn key(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::DepthFirstSurface => "depth_first",
            Self::DepthThroughGlass => "depth_through",
            Self::Albedo => "albedo",
            Self::ObjectMask => "mask",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::DepthFirstSurface => "Depth (1st Surface)",
            Self::DepthThroughGlass => "Depth (Through-Glass)",
            Self::Albedo => "Flat Albedo",
            Self::ObjectMask => "Object Mask",
        }
    }

    pub fn display_title(self) -> &'static str {
        match self {
            Self::Normal => "Surface Normal Map",
            Self::DepthFirstSurface => "Metric Depth — First Surface (Glass Opaque)",
            Self::DepthThroughGlass => "Metric Depth — Through-Glass (Scene Behind)",
            Self::Albedo => "Flat Albedo (Unlit Diffuse Color)",
            Self::ObjectMask => "Object Segmentation Mask",
        }
    }

    pub fn raw_file_suffix(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::DepthFirstSurface => "depth_first_rgb",
            Self::DepthThroughGlass => "depth_through_rgb",
            Self::Albedo => "albedo",
            Self::ObjectMask => "mask",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormalPreset {
    Structural9Anchor,
    Default8Anchor,
    AntiWallDrift,
}

impl NormalPreset {
    pub const ALL: [Self; 3] = [
        Self::Structural9Anchor,
        Self::Default8Anchor,
        Self::AntiWallDrift,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Structural9Anchor => "Structural 9-Anchor (Recommended)",
            Self::Default8Anchor => "Default 8-Anchor (Benchmark)",
            Self::AntiWallDrift => "Anti-Wall-Drift (Strict +Z)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormalGlassMode {
    FirstSurface,
    ThroughReflection,
    Standard,
}

impl NormalGlassMode {
    pub const ALL: [Self; 3] = [Self::FirstSurface, Self::ThroughReflection, Self::Standard];

    pub fn label(self) -> &'static str {
        match self {
            Self::FirstSurface => "First Surface (Glass/Paint Shell)",
            Self::ThroughReflection => "Through Reflection (Mirrored Scene)",
            Self::Standard => "Standard (Model Default)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DepthPreset {
    DefaultCalibrated,
    SceneCalibratedStrict,
    FarScene10x500m,
}

impl DepthPreset {
    pub const ALL: [Self; 3] = [
        Self::DefaultCalibrated,
        Self::SceneCalibratedStrict,
        Self::FarScene10x500m,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::DefaultCalibrated => "Default Calibrated (0–50m, Recommended)",
            Self::SceneCalibratedStrict => "Scene-Calibrated Strict (0–50m)",
            Self::FarScene10x500m => "Far Scene 10× (0–500m Outdoor)",
        }
    }

    pub fn depth_scale(self) -> f32 {
        match self {
            Self::FarScene10x500m => 10.0,
            _ => 1.0,
        }
    }
}

/// Official Google Nano Banana 3 Visual Perception prompt templates.
pub fn default_prompt_for(pass: PerceptionPass, cfg: &AppConfig) -> String {
    match pass {
        PerceptionPass::Normal => {
            let base = match cfg.normal_preset {
                NormalPreset::Structural9Anchor => {
                    "[TASK: SURFACE_NORMAL_ESTIMATION] Generate a camera-space 3D surface normal map aligned 1:1 with every pixel of this image (+x right, +y up, +z toward viewer; R = (1 - nx)/2 * 255, G = (1 + ny)/2 * 255, B = (1 + nz)/2 * 255): camera-facing (+Z) is light blue (128, 128, 255), left-facing (-X) is pinkish red (255, 128, 128), right-facing (+X) is teal (0, 128, 128), upward-facing (+Y) is light green (128, 255, 128), downward-facing (-Y) is purple (128, 0, 128), tilted up+camera is pale cyan (128, 218, 218), tilted down+camera is indigo-violet (128, 37, 218), tilted left+camera is orchid pink (218, 128, 218), and tilted right+camera is medium blue (37, 128, 218). Preserve flat planes, smooth curved surfaces, thin structures, and sharp orientation boundaries while stripping away all lighting, shadows, and textures."
                }
                NormalPreset::Default8Anchor => {
                    "Generate a camera-space 3D surface normal map aligned 1:1 with every pixel of this image (+x right, +y up, +z toward viewer; R = (1 - nx)/2 * 255, G = (1 + ny)/2 * 255, B = (1 + nz)/2 * 255): camera-facing (+Z) is light blue (128, 128, 255), left-facing (-X) is pinkish red (255, 128, 128), right-facing (+X) is teal (0, 128, 128), upward-facing (+Y) is light green (128, 255, 128), downward-facing (-Y) is purple (128, 0, 128), tilted up+camera is pale cyan (128, 218, 218), tilted left+camera is orchid pink (218, 128, 218), and tilted right+camera is medium blue (37, 128, 218), blending smoothly across curves while stripping away all lighting, shadows, and textures."
                }
                NormalPreset::AntiWallDrift => {
                    "[TASK: SURFACE_NORMAL_ESTIMATION] Generate a camera-space 3D surface normal map aligned 1:1 with every pixel of this image (+x right, +y up, +z toward viewer; R = (1 - nx)/2 * 255, G = (1 + ny)/2 * 255, B = (1 + nz)/2 * 255): camera-facing (+Z) is light blue (128, 128, 255), left-facing (-X) is pinkish red (255, 128, 128), right-facing (+X) is teal (0, 128, 128), upward-facing (+Y) is light green (128, 255, 128), downward-facing (-Y) is purple (128, 0, 128), tilted up+camera is pale cyan (128, 218, 218), tilted down+camera is indigo-violet (128, 37, 218), tilted left+camera is orchid pink (218, 128, 218), and tilted right+camera is medium blue (37, 128, 218). Surfaces facing directly toward the camera (+Z) must be solid, uniform light blue (128, 128, 255), not pink, purple, violet, or magenta. Strip away all lighting, shadows, and textures."
                }
            };
            let suffix = match cfg.normal_glass_mode {
                NormalGlassMode::FirstSurface => {
                    " In the case of reflective or transparent surfaces (e.g. glass, windows, windshields, glossy clearcoat paint, mirrors), predict the surface normals of the first outer surface itself, ignoring everything reflected in or visible behind it."
                }
                NormalGlassMode::ThroughReflection => {
                    " In the case of reflections (e.g. through a mirror), do not predict the surface normal of the mirror surface; instead estimate the surface normals of the objects reflected through the mirror."
                }
                NormalGlassMode::Standard => "",
            };
            format!("{base}{suffix}")
        }
        PerceptionPass::DepthFirstSurface => {
            let base = depth_base_prompt(cfg.depth_preset);
            format!(
                "{base} In the case of transparent surfaces (e.g. glass, windows, windshields, headlight lenses), treat the glass as opaque and predict the depth of the first surface itself, ignoring what is behind it."
            )
        }
        PerceptionPass::DepthThroughGlass => {
            let base = depth_base_prompt(cfg.depth_preset);
            format!(
                "{base} In the case of transparent surfaces (e.g. glass, windows, windshields, headlight lenses), ignore them and predict the depth of the scene and interior surfaces visible through these transparent objects."
            )
        }
        PerceptionPass::Albedo => {
            "Generate a pure flat diffuse albedo (base color) map aligned 1:1 with every pixel of this image. Completely remove all directional lighting, shading gradients, cast shadows, contact shadows, ambient occlusion, specular highlights, glossy clearcoat glare, and environment reflections from paint, glass, metal, and chrome. Render every surface, panel, trim piece, badge, tire, and background element in its true, uniform, evenly lit flat base color while preserving exact pixel-for-pixel silhouette, panel seams, decals, and texture detail."
                .to_string()
        }
        PerceptionPass::ObjectMask => {
            let target = cfg.mask_target.trim();
            let target = if target.is_empty() { "the car" } else { target };
            format!(
                "[TASK: REFERRING_SEGMENTATION] Generate an image of the segmentation mask aligned 1:1 with every pixel of this image where only the exact concrete visible object(s) or part(s) described as \"{target}\" are filled with solid pure white (#FFFFFF) and all other pixels—including background visible through interior holes, gaps, wheel spokes, or openings—are filled with solid pure black (#000000). No gradients, no borders, no shading, just crisp solid black and white."
            )
        }
    }
}

fn depth_base_prompt(preset: DepthPreset) -> &'static str {
    match preset {
        DepthPreset::DefaultCalibrated => {
            "[TASK: MONOCULAR_METRIC_DEPTH] Produce a metric depth visualization for this image using strictly this continuous rainbow color gradient in meters (do not use any other colormap): black at 0m, dark red at 0.38m, red at 0.80m, orange at 1.28m, yellow at 1.83m, yellow-green at 2.47m, green at 3.23m, aquamarine at 4.14m, cyan at 5.28m, sky blue at 6.73m, blue at 8.71m, violet at 11.6m, magenta at 16.5m, pink at 27.4m, pale pink at 50m, and white at infinity. Along receding ground planes, start at the true physical distance of the bottom image border (~1m on close-ups, ~2m in rooms, ~5-7m cyan/sky blue in street scenes) and blend smoothly without original colors, textures, or shadows."
        }
        DepthPreset::SceneCalibratedStrict => {
            "[TASK: MONOCULAR_METRIC_DEPTH] Produce a pixel-aligned metric depth map registered 1:1 to this image, using a continuous rainbow color gradient for true distance in meters: black at 0m, dark red at 0.38m, red at 0.80m, orange at 1.28m, yellow at 1.83m, yellow-green at 2.47m, green at 3.23m, aquamarine at 4.14m, cyan at 5.28m, sky blue at 6.73m, blue at 8.71m, violet at 11.6m, magenta at 16.5m, pink at 27.4m, pale pink at 50m, and white at infinity. Calibrate foreground ground distance to camera geometry (close-ups ~0.5-2m, indoor rooms ~1.5-8m, large halls ~2.5-20m, outdoor streets starting around ~5-7m cyan/sky blue at the bottom border and receding to 30-80m+ pale pink and white sky) with sharp silhouettes and smooth planar gradients, zero textures, original colors, or shadows."
        }
        DepthPreset::FarScene10x500m => {
            "[TASK: MONOCULAR_METRIC_DEPTH] Produce a metric depth visualization for this wide outdoor or aerial scene using strictly this continuous 10x-scaled rainbow color gradient in meters (do not use any other colormap): black at 0m, dark red at 3.8m, red at 8.0m, orange at 12.8m, yellow at 18.3m, yellow-green at 24.7m, green at 32.3m, aquamarine at 41.4m, cyan at 52.8m, sky blue at 67.3m, blue at 87.1m, violet at 116m, magenta at 165m, pink at 274m, pale pink at 500m, and white at infinity. Blend smoothly across receding terrain and structures without original colors, textures, or shadows."
        }
    }
}

/// Returns the effective prompt for a pass (custom override if non-empty, else official default).
pub fn effective_prompt_for(pass: PerceptionPass, cfg: &AppConfig) -> String {
    let custom = cfg.custom_prompt_for(pass).trim();
    if !custom.is_empty() {
        custom.to_string()
    } else {
        default_prompt_for(pass, cfg)
    }
}
