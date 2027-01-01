use crate::config::{AppConfig, OutputLayout};
use crate::prompts::PerceptionPass;
use anyhow::{Context, Result};
use image::{DynamicImage, GenericImageView, ImageBuffer, ImageFormat, Luma, Rgb, Rgba, imageops};
use std::fs;
use std::path::{Path, PathBuf};

/// 8 control points defining Google's Hilbert rainbow metric depth curve in normalized RGB [0, 1].
const HILBERT_CONTROLS: [[f32; 3]; 8] = [
    [0.0, 0.0, 0.0], // Black (0.00 m)
    [1.0, 0.0, 0.0], // Red (0.80 m)
    [1.0, 1.0, 0.0], // Yellow (1.83 m)
    [0.0, 1.0, 0.0], // Green (3.23 m)
    [0.0, 1.0, 1.0], // Cyan (5.28 m)
    [0.0, 0.0, 1.0], // Blue (8.71 m)
    [1.0, 0.0, 1.0], // Magenta (16.46 m)
    [1.0, 1.0, 1.0], // White (infinity)
];

struct HilbertGeometry {
    radius: f32,
    starts: [[f32; 3]; 7],
    seg_lens: [f32; 7],
    seg_dirs: [[f32; 3]; 7],
    arc_centers: [[f32; 3]; 6],
    arc_u: [[f32; 3]; 6],
    arc_v: [[f32; 3]; 6],
    cum_seg_lens: [f32; 7],
    cum_arc_lens: [f32; 6],
}

impl HilbertGeometry {
    fn new(corner_radius: f32) -> Self {
        let r = corner_radius.clamp(0.0, 0.5);
        let mut unit_dirs = [[0.0f32; 3]; 7];
        for i in 0..7 {
            unit_dirs[i] = sub3(HILBERT_CONTROLS[i + 1], HILBERT_CONTROLS[i]);
        }

        let mut starts = [[0.0f32; 3]; 7];
        let mut ends = [[0.0f32; 3]; 7];
        for i in 0..7 {
            starts[i] = HILBERT_CONTROLS[i];
            ends[i] = HILBERT_CONTROLS[i + 1];
            if i > 0 {
                starts[i] = add3(starts[i], scale3(unit_dirs[i], r));
            }
            if i < 6 {
                ends[i] = sub3(ends[i], scale3(unit_dirs[i], r));
            }
        }

        let mut seg_lens = [0.0f32; 7];
        let mut seg_dirs = [[0.0f32; 3]; 7];
        for i in 0..7 {
            let v = sub3(ends[i], starts[i]);
            let len = norm3(v);
            seg_lens[i] = len;
            if len > 0.0 {
                seg_dirs[i] = scale3(v, 1.0 / len);
            }
        }

        let mut arc_centers = [[0.0f32; 3]; 6];
        let mut arc_u = [[0.0f32; 3]; 6];
        let mut arc_v = [[0.0f32; 3]; 6];
        for i in 0..6 {
            let corner = HILBERT_CONTROLS[i + 1];
            let d_in = unit_dirs[i];
            let d_out = unit_dirs[i + 1];
            arc_u[i] = scale3(d_out, -1.0);
            arc_v[i] = d_in;
            arc_centers[i] = add3(sub3(corner, scale3(d_in, r)), scale3(d_out, r));
        }

        let mut piece_lens = [0.0f32; 13];
        piece_lens[0] = seg_lens[0];
        for i in 0..6 {
            piece_lens[1 + i * 2] = 2.0 * r;
            piece_lens[2 + i * 2] = seg_lens[i + 1];
        }

        let mut cum = [0.0f32; 13];
        for i in 1..13 {
            cum[i] = cum[i - 1] + piece_lens[i - 1];
        }

        let mut cum_seg_lens = [0.0f32; 7];
        let mut cum_arc_lens = [0.0f32; 6];
        for i in 0..7 {
            cum_seg_lens[i] = cum[i * 2];
        }
        for i in 0..6 {
            cum_arc_lens[i] = cum[i * 2 + 1];
        }

        Self {
            radius: r,
            starts,
            seg_lens,
            seg_dirs,
            arc_centers,
            arc_u,
            arc_v,
            cum_seg_lens,
            cum_arc_lens,
        }
    }

    /// Projects a normalized RGB color onto the 7-segment + 6-arc rounded Hilbert curve.
    /// Returns normalized progress `w` in `[0.0, 1.0]`.
    fn project_rgb(&self, rgb: [f32; 3]) -> f32 {
        let total_len = 7.0f32;
        let half_pi = std::f32::consts::FRAC_PI_2;
        let two_pi = std::f32::consts::TAU;
        let three_half_pi = 1.5 * std::f32::consts::PI;

        let mut best_dist = f32::INFINITY;
        let mut best_w = 0.0f32;

        // 7 line segments
        for i in 0..7 {
            let diff = sub3(rgb, self.starts[i]);
            let t = dot3(diff, self.seg_dirs[i]).clamp(0.0, self.seg_lens[i]);
            let proj = add3(self.starts[i], scale3(self.seg_dirs[i], t));
            let d2 = dist_sq3(rgb, proj);
            if d2 < best_dist {
                best_dist = d2;
                best_w = (self.cum_seg_lens[i] + t) / total_len;
            }
        }

        // 6 quarter-circle corner arcs
        for i in 0..6 {
            let delta = sub3(rgb, self.arc_centers[i]);
            let u = dot3(delta, self.arc_u[i]);
            let v = dot3(delta, self.arc_v[i]);
            let theta = v.atan2(u);

            let best_theta = if (0.0..=half_pi).contains(&theta) {
                theta
            } else {
                let d0 = theta.abs().min((theta - two_pi).abs());
                let dpi2 = (theta - half_pi).abs().min((theta + three_half_pi).abs());
                if d0 < dpi2 { 0.0 } else { half_pi }
            };

            let pu = self.radius * best_theta.cos();
            let pv = self.radius * best_theta.sin();
            let proj = add3(
                add3(self.arc_centers[i], scale3(self.arc_u[i], pu)),
                scale3(self.arc_v[i], pv),
            );
            let d2 = dist_sq3(rgb, proj);
            if d2 < best_dist {
                best_dist = d2;
                let t_arc = self.radius * (1.0 + best_theta.sin() - best_theta.cos());
                best_w = (self.cum_arc_lens[i] + t_arc) / total_len;
            }
        }

        best_w.clamp(0.0, 1.0)
    }
}

/// Exact inverse Barron Power Transform from Google's `decode_hilbert_depth`.
/// Maps `w` in `[0, 1)` to metric depth in meters (`scale = 0.3`, `p = -3.0`).
pub fn inverse_barron_power_transform(w_rel: f32, scale: f32, p: f32) -> f32 {
    let w = w_rel.clamp(0.0, 0.999_999);
    let exponent = 1.0 / (p + 1.0); // -0.5 for p = -3.0
    let factor = -p / scale; // 10.0 for p = -3.0, scale = 0.3
    factor * ((1.0 - w).powf(exponent) - 1.0)
}

/// Decodes a Nano Banana 3 Hilbert rainbow RGB depth map into metric depth (meters)
/// and renders a normalized 16-bit grayscale PNG ready for Blender / Unreal / compositing.
pub fn decode_hilbert_depth_to_u16(
    rgb_img: &ImageBuffer<Rgb<u8>, Vec<u8>>,
    depth_scale: f32,
    clip_max_m: f32,
    near_white: bool,
) -> ImageBuffer<Luma<u16>, Vec<u16>> {
    let geom = HilbertGeometry::new(10.0 / 255.0);
    let (w, h) = rgb_img.dimensions();
    let max_m = (clip_max_m * depth_scale).max(0.5);

    let mut out = ImageBuffer::<Luma<u16>, Vec<u16>>::new(w, h);
    for (x, y, px) in rgb_img.enumerate_pixels() {
        let rgb_f = [
            px[0] as f32 / 255.0,
            px[1] as f32 / 255.0,
            px[2] as f32 / 255.0,
        ];
        let w_rel = geom.project_rgb(rgb_f);
        let meters =
            (inverse_barron_power_transform(w_rel, 0.3, -3.0) * depth_scale).clamp(0.0, max_m);
        let norm = (meters / max_m).clamp(0.0, 1.0);
        let val = if near_white { 1.0 - norm } else { norm };
        out.put_pixel(x, y, Luma([(val * 65535.0).round() as u16]));
    }
    out
}

/// Converts Nano Banana 3's camera-space normal encoding (`R = (1 - nx)/2`, `G = (1 + ny)/2`, `B = (1 + nz)/2`)
/// into standard OpenGL `+X right, +Y up, +Z out` unit-normalized RGB (`R = (1 + nx)/2`) for Blender/3D pipelines.
pub fn convert_normal_to_opengl(
    rgb_img: &ImageBuffer<Rgb<u8>, Vec<u8>>,
) -> ImageBuffer<Rgb<u8>, Vec<u8>> {
    let (w, h) = rgb_img.dimensions();
    let mut out = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(w, h);
    for (x, y, px) in rgb_img.enumerate_pixels() {
        let vx = (px[0] as f32 / 255.0) * 2.0 - 1.0;
        let vy = (px[1] as f32 / 255.0) * 2.0 - 1.0;
        let vz = (px[2] as f32 / 255.0) * 2.0 - 1.0;
        let len = (vx * vx + vy * vy + vz * vz).sqrt().max(1e-6);
        // Negate X so +X right maps to R=255 (standard OpenGL normal map)
        let nx = -vx / len;
        let ny = vy / len;
        let nz = vz / len;

        let r = ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        let g = ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        let b = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
        out.put_pixel(x, y, Rgb([r, g, b]));
    }
    out
}

/// Thresholds an RGB mask at luminance > 127 (Google cookbook binary mask spec).
pub fn binarize_mask(rgb_img: &ImageBuffer<Rgb<u8>, Vec<u8>>) -> ImageBuffer<Luma<u8>, Vec<u8>> {
    let (w, h) = rgb_img.dimensions();
    let mut out = ImageBuffer::<Luma<u8>, Vec<u8>>::new(w, h);
    for (x, y, px) in rgb_img.enumerate_pixels() {
        let avg = ((px[0] as u16) + (px[1] as u16) + (px[2] as u16)) / 3;
        out.put_pixel(x, y, Luma([if avg > 127 { 255 } else { 0 }]));
    }
    out
}

/// Applies the generated mask as an alpha channel onto the original source photo,
/// producing an isolated transparent RGBA cutout PNG.
pub fn compose_rgba_cutout(
    source_rgb: &ImageBuffer<Rgb<u8>, Vec<u8>>,
    mask_rgb: &ImageBuffer<Rgb<u8>, Vec<u8>>,
) -> ImageBuffer<Rgba<u8>, Vec<u8>> {
    let (sw, sh) = source_rgb.dimensions();
    let aligned_mask = if mask_rgb.dimensions() != (sw, sh) {
        imageops::resize(mask_rgb, sw, sh, imageops::FilterType::Triangle)
    } else {
        mask_rgb.clone()
    };

    let mut out = ImageBuffer::<Rgba<u8>, Vec<u8>>::new(sw, sh);
    for (x, y, src_px) in source_rgb.enumerate_pixels() {
        let m_px = aligned_mask.get_pixel(x, y);
        let alpha = (((m_px[0] as u16) + (m_px[1] as u16) + (m_px[2] as u16)) / 3) as u8;
        out.put_pixel(x, y, Rgba([src_px[0], src_px[1], src_px[2], alpha]));
    }
    out
}

#[derive(Debug, Clone)]
pub struct SavedPassOutputs {
    pub primary_path: PathBuf,
    pub extra_paths: Vec<(String, PathBuf)>,
}

/// Computes the output folder and base filename stem for a given source photo.
pub fn output_dir_and_stem(source_path: &Path, layout: OutputLayout) -> (PathBuf, String) {
    let parent = source_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let stem = source_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("image")
        .to_string();

    let dir = match layout {
        OutputLayout::SubfolderPerImage => parent.join(format!("{stem}_maps")),
        OutputLayout::BesideSource => parent,
    };
    (dir, stem)
}

pub fn primary_output_path(
    source_path: &Path,
    pass: PerceptionPass,
    layout: OutputLayout,
) -> PathBuf {
    let (dir, stem) = output_dir_and_stem(source_path, layout);
    dir.join(format!("{stem}_{}.png", pass.raw_file_suffix()))
}

/// Decodes returned image bytes from Nano Banana 3, aligns to source dimensions if enabled,
/// saves the primary lossless PNG, and generates requested derived maps (16-bit depth, OpenGL normal,
/// binary mask, and RGBA cutout).
pub fn save_pass_outputs(
    source_path: &Path,
    pass: PerceptionPass,
    raw_bytes: &[u8],
    cfg: &AppConfig,
) -> Result<SavedPassOutputs> {
    let (out_dir, stem) = output_dir_and_stem(source_path, cfg.output_layout);
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("Failed to create output directory '{}'", out_dir.display()))?;

    let decoded = image::load_from_memory(raw_bytes)
        .context("Failed to decode generated image returned by Nano Banana 3")?;
    let mut rgb = decoded.to_rgb8();

    // Load source image once if needed for 1:1 resizing or RGBA cutout
    let source_img: Option<DynamicImage> = if cfg.resize_to_source
        || (pass == PerceptionPass::ObjectMask && cfg.export_rgba_cutout)
    {
        image::open(source_path).ok()
    } else {
        None
    };

    if cfg.resize_to_source {
        if let Some(ref src) = source_img {
            let (sw, sh) = src.dimensions();
            if rgb.dimensions() != (sw, sh) {
                let filter = match pass {
                    // Nearest avoids blending rainbow depth transitions into bogus intermediate colors
                    PerceptionPass::DepthFirstSurface | PerceptionPass::DepthThroughGlass => {
                        imageops::FilterType::Nearest
                    }
                    _ => imageops::FilterType::Triangle,
                };
                rgb = imageops::resize(&rgb, sw, sh, filter);
            }
        }
    }

    let primary_path = out_dir.join(format!("{stem}_{}.png", pass.raw_file_suffix()));
    rgb.save_with_format(&primary_path, ImageFormat::Png)
        .with_context(|| format!("Failed to write '{}'", primary_path.display()))?;

    let mut extra_paths = Vec::new();

    match pass {
        PerceptionPass::Normal => {
            if cfg.export_opengl_normal {
                let opengl = convert_normal_to_opengl(&rgb);
                let p = out_dir.join(format!("{stem}_normal_opengl.png"));
                opengl
                    .save_with_format(&p, ImageFormat::Png)
                    .with_context(|| format!("Failed to write '{}'", p.display()))?;
                extra_paths.push(("Normal (OpenGL +X)".to_string(), p));
            }
        }
        PerceptionPass::DepthFirstSurface | PerceptionPass::DepthThroughGlass => {
            if cfg.export_16bit_depth {
                let depth16 = decode_hilbert_depth_to_u16(
                    &rgb,
                    cfg.depth_preset.depth_scale(),
                    cfg.depth_clip_max_meters,
                    cfg.invert_16bit_depth_near_white,
                );
                let suffix = match pass {
                    PerceptionPass::DepthFirstSurface => "depth_first_16bit",
                    PerceptionPass::DepthThroughGlass => "depth_through_16bit",
                    _ => unreachable!(),
                };
                let label = match pass {
                    PerceptionPass::DepthFirstSurface => "Depth 1st (16-bit)",
                    PerceptionPass::DepthThroughGlass => "Depth Thru (16-bit)",
                    _ => unreachable!(),
                };
                let p = out_dir.join(format!("{stem}_{suffix}.png"));
                depth16
                    .save_with_format(&p, ImageFormat::Png)
                    .with_context(|| format!("Failed to write '{}'", p.display()))?;
                extra_paths.push((label.to_string(), p));
            }
        }
        PerceptionPass::ObjectMask => {
            if cfg.export_binary_mask {
                let bin = binarize_mask(&rgb);
                let p = out_dir.join(format!("{stem}_mask_bin.png"));
                bin.save_with_format(&p, ImageFormat::Png)
                    .with_context(|| format!("Failed to write '{}'", p.display()))?;
                extra_paths.push(("Mask (Binary)".to_string(), p));
            }
            if cfg.export_rgba_cutout {
                if let Some(ref src) = source_img {
                    let src_rgb = src.to_rgb8();
                    let cutout = compose_rgba_cutout(&src_rgb, &rgb);
                    let p = out_dir.join(format!("{stem}_cutout.png"));
                    cutout
                        .save_with_format(&p, ImageFormat::Png)
                        .with_context(|| format!("Failed to write '{}'", p.display()))?;
                    extra_paths.push(("Cutout (RGBA)".to_string(), p));
                }
            }
        }
        PerceptionPass::Albedo => {}
    }

    Ok(SavedPassOutputs {
        primary_path,
        extra_paths,
    })
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn dist_sq3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    dot3(d, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hilbert_depth_matches_google_stops() {
        let geom = HilbertGeometry::new(10.0 / 255.0);
        let stops = [
            ([0.0, 0.0, 0.0], 0.00f32),   // Black
            ([1.0, 0.0, 0.0], 0.80f32),   // Red
            ([1.0, 1.0, 0.0], 1.83f32),   // Yellow
            ([0.0, 1.0, 0.0], 3.23f32),   // Green
            ([0.0, 1.0, 1.0], 5.28f32),   // Cyan
            ([0.0, 0.0, 1.0], 8.71f32),   // Blue
            ([1.0, 0.0, 1.0], 16.46f32),  // Magenta
        ];
        for (rgb, expected_m) in stops {
            let w = geom.project_rgb(rgb);
            let m = inverse_barron_power_transform(w, 0.3, -3.0);
            assert!(
                (m - expected_m).abs() < 0.15,
                "RGB {:?}: got {:.3}m, expected {:.3}m",
                rgb,
                m,
                expected_m
            );
        }
    }

    #[test]
    fn opengl_normal_flips_x_channel() {
        // Right-facing (+X) in Nano Banana 3 is teal (0, 128, 128)
        let mut img = ImageBuffer::new(1, 1);
        img.put_pixel(0, 0, Rgb([0, 128, 128]));
        let ogl = convert_normal_to_opengl(&img);
        let px = ogl.get_pixel(0, 0);
        // In OpenGL, +X right should be R ~ 255, G ~ 128, B ~ 128
        assert!(px[0] > 250, "Expected R near 255, got {}", px[0]);
        assert!((px[1] as i16 - 128).abs() <= 2);
        assert!((px[2] as i16 - 128).abs() <= 2);
    }
}
