use crate::batch_store::BatchStore;
use crate::config::{AppConfig, ImageResolution, OutputLayout, ThinkingLevel};
use crate::decoders;
use crate::icon;
use crate::pipeline::{self, ImmediateQueueItem, WorkerEvent};
use crate::prompts::{self, DepthPreset, NormalGlassMode, NormalPreset, PerceptionPass};
use chrono::Local;
use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, FontId, Frame, Layout, Margin, Pos2, Rect,
    RichText, ScrollArea, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Vec2,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};

// ---------------------------------------------------------------------------
// Obsidian Cinema (Blue) Color Palette — Matte Carbon + Surgical Cinema Blue
// ---------------------------------------------------------------------------
const BG_VOID: Color32 = Color32::from_rgb(10, 11, 14);      // #0A0B0E
const BG_PANEL: Color32 = Color32::from_rgb(17, 19, 24);     // #111318
const BG_PANEL_2: Color32 = Color32::from_rgb(22, 25, 32);   // #161920
const BG_WELL: Color32 = Color32::from_rgb(8, 9, 12);        // #08090C

const BORDER_SUBTLE: Color32 = Color32::from_rgb(28, 31, 38);
const BORDER_STRONG: Color32 = Color32::from_rgb(46, 51, 62);

const TEXT_PRIMARY: Color32 = Color32::from_rgb(242, 243, 245);   // #F2F3F5
const TEXT_SECONDARY: Color32 = Color32::from_rgb(166, 172, 184); // #A6ACB8
const TEXT_MUTED: Color32 = Color32::from_rgb(101, 108, 122);     // #656C7A

const ACCENT_BLUE: Color32 = Color32::from_rgb(94, 180, 255);     // #5EB4FF
const STATUS_GREEN: Color32 = Color32::from_rgb(52, 211, 153);    // #34D399
const STATUS_AMBER: Color32 = Color32::from_rgb(251, 191, 36);    // #FBBF24
const STATUS_RED: Color32 = Color32::from_rgb(248, 113, 113);     // #F87171

const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkspaceTab {
    Viewport,
    CloudBatches,
    Prompts,
    Log,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompareMode {
    Wipe,
    Split,
    Solo,
}

#[derive(Debug, Clone, Copy)]
enum VectorIcon {
    Play,
    Stop,
    Plus,
    Folder,
    Settings,
    Cloud,
    Download,
    Refresh,
    Copy,
    Check,
    Close,
    Spark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueueItemState {
    Queued,
    Running,
    Done,
    PartialError,
    Failed,
}

#[derive(Debug, Clone)]
struct ImageQueueJob {
    id: usize,
    source_path: PathBuf,
    dimensions: Option<(u32, u32)>,
    state: QueueItemState,
    status_detail: String,
    active_pass_index: usize,
    active_total_passes: usize,
    completed_passes: HashSet<PerceptionPass>,
    failed_passes: HashMap<PerceptionPass, String>,
    outputs: BTreeMap<String, PathBuf>,
    cost_usd: f64,
}

impl ImageQueueJob {
    fn new(id: usize, source_path: PathBuf, layout: OutputLayout) -> Self {
        let dimensions = image::image_dimensions(&source_path).ok();
        let mut job = Self {
            id,
            source_path,
            dimensions,
            state: QueueItemState::Queued,
            status_detail: "Queued".to_string(),
            active_pass_index: 0,
            active_total_passes: 0,
            completed_passes: HashSet::new(),
            failed_passes: HashMap::new(),
            outputs: BTreeMap::new(),
            cost_usd: 0.0,
        };
        job.scan_existing_outputs(layout);
        if job.completed_passes.len() >= 5 {
            job.state = QueueItemState::Done;
            job.status_detail = "5/5 maps on disk".to_string();
        }
        job
    }

    fn file_name(&self) -> String {
        self.source_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("photo")
            .to_string()
    }

    fn folder_name(&self) -> String {
        self.source_path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("Folder")
            .to_string()
    }

    fn folder_full_path(&self) -> String {
        self.source_path
            .parent()
            .map(|p| p.display().to_string())
            .unwrap_or_default()
    }

    fn output_folder(&self, layout: OutputLayout) -> PathBuf {
        decoders::output_dir_and_stem(&self.source_path, layout).0
    }

    fn scan_existing_outputs(&mut self, layout: OutputLayout) {
        let (dir, stem) = decoders::output_dir_and_stem(&self.source_path, layout);
        let candidates = [
            (PerceptionPass::Normal, "Surface Normal", format!("{stem}_normal.png")),
            (
                PerceptionPass::Normal,
                "Normal (OpenGL +X)",
                format!("{stem}_normal_opengl.png"),
            ),
            (
                PerceptionPass::DepthFirstSurface,
                "Depth · 1st Surface",
                format!("{stem}_depth_first_rgb.png"),
            ),
            (
                PerceptionPass::DepthFirstSurface,
                "Depth 1st (16-bit)",
                format!("{stem}_depth_first_16bit.png"),
            ),
            (
                PerceptionPass::DepthThroughGlass,
                "Depth · Through-Glass",
                format!("{stem}_depth_through_rgb.png"),
            ),
            (
                PerceptionPass::DepthThroughGlass,
                "Depth Thru (16-bit)",
                format!("{stem}_depth_through_16bit.png"),
            ),
            (
                PerceptionPass::Albedo,
                "Flat Albedo",
                format!("{stem}_albedo.png"),
            ),
            (
                PerceptionPass::ObjectMask,
                "Object Mask",
                format!("{stem}_mask.png"),
            ),
            (
                PerceptionPass::ObjectMask,
                "Mask (Binary)",
                format!("{stem}_mask_bin.png"),
            ),
            (
                PerceptionPass::ObjectMask,
                "Cutout (RGBA)",
                format!("{stem}_cutout.png"),
            ),
        ];

        for (pass, label, fname) in candidates {
            let p = dir.join(fname);
            if p.is_file() {
                self.outputs.insert(label.to_string(), p);
                if matches!(
                    label,
                    "Surface Normal"
                        | "Depth · 1st Surface"
                        | "Depth · Through-Glass"
                        | "Flat Albedo"
                        | "Object Mask"
                ) {
                    self.completed_passes.insert(pass);
                }
            }
        }
    }
}

pub struct PerceptionApp {
    config: AppConfig,
    batch_store: BatchStore,
    brand_texture: TextureHandle,
    queue: Vec<ImageQueueJob>,
    next_job_id: usize,
    selected_job_id: Option<usize>,

    active_tab: WorkspaceTab,
    selected_preview_key: String,
    compare_mode: CompareMode,
    wipe_fraction: f32,

    // Worker channels
    tx: Sender<WorkerEvent>,
    rx: Receiver<WorkerEvent>,
    is_running_immediate: bool,
    stop_flag: Arc<AtomicBool>,

    is_submitting_batch: bool,
    batch_submit_status: String,
    is_refreshing_batches: bool,
    downloading_batches: HashMap<String, String>,

    // Settings modal & API key verification
    show_settings: bool,
    show_api_key: bool,
    api_test_busy: bool,
    api_test_message: Option<(bool, String)>,

    // Logs & floating toast
    logs: Vec<String>,
    toast: Option<(String, f64)>,

    // Separate caches for full previews and tiny left-bin thumbnails
    preview_cache: HashMap<PathBuf, TextureHandle>,
    thumb_cache: HashMap<PathBuf, TextureHandle>,
}

impl PerceptionApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        configure_obsidian_theme(&cc.egui_ctx);
        let brand_texture = cc.egui_ctx.load_texture(
            "nb3_obsidian_brand",
            icon::brand_color_image(128),
            TextureOptions::LINEAR,
        );
        let config = AppConfig::load();
        let batch_store = BatchStore::load();
        let (tx, rx) = mpsc::channel();

        let mut logs = Vec::new();
        logs.push(format!(
            "[{}] Nano Banana 3 — Visual Perception Studio ready ({})",
            Local::now().format("%H:%M:%S"),
            AppConfig::local_data_dir().display()
        ));
        if !batch_store.jobs.is_empty() {
            logs.push(format!(
                "[{}] Restored {} saved Cloud Batch job(s) from local_data/batch_jobs.json",
                Local::now().format("%H:%M:%S"),
                batch_store.jobs.len()
            ));
        }

        Self {
            config,
            batch_store,
            brand_texture,
            queue: Vec::new(),
            next_job_id: 1,
            selected_job_id: None,
            active_tab: WorkspaceTab::Viewport,
            selected_preview_key: "Surface Normal".to_string(),
            compare_mode: CompareMode::Wipe,
            wipe_fraction: 0.52,
            tx,
            rx,
            is_running_immediate: false,
            stop_flag: Arc::new(AtomicBool::new(false)),
            is_submitting_batch: false,
            batch_submit_status: String::new(),
            is_refreshing_batches: false,
            downloading_batches: HashMap::new(),
            show_settings: false,
            show_api_key: false,
            api_test_busy: false,
            api_test_message: None,
            logs,
            toast: None,
            preview_cache: HashMap::new(),
            thumb_cache: HashMap::new(),
        }
    }

    fn set_toast(&mut self, ctx: &egui::Context, msg: impl Into<String>) {
        let now = ctx.input(|i| i.time);
        self.toast = Some((msg.into(), now + 3.8));
    }

    fn log(&mut self, msg: impl Into<String>) {
        let entry = format!("[{}] {}", Local::now().format("%H:%M:%S"), msg.into());
        self.logs.push(entry);
        if self.logs.len() > 600 {
            let drain = self.logs.len() - 600;
            self.logs.drain(0..drain);
        }
    }

    fn save_config(&mut self) {
        if let Err(e) = self.config.save() {
            self.log(format!("Warning: failed saving config: {e}"));
        }
    }

    fn save_batches(&mut self) {
        if let Err(e) = self.batch_store.save() {
            self.log(format!("Warning: failed saving batch_jobs.json: {e}"));
        }
    }

    fn open_photos_dialog(&mut self, ctx: &egui::Context) {
        if let Some(files) = rfd::FileDialog::new()
            .add_filter("Images", IMAGE_EXTENSIONS)
            .pick_files()
        {
            self.add_paths(ctx, files);
        }
    }

    fn open_folder_dialog(&mut self, ctx: &egui::Context) {
        if let Some(folder) = rfd::FileDialog::new().pick_folder() {
            self.add_paths(ctx, vec![folder]);
        }
    }

    fn add_paths(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        let mut discovered = Vec::new();
        for p in paths {
            if p.is_dir() {
                collect_images_recursively(&p, &mut discovered);
            } else if is_supported_image(&p) {
                discovered.push(p);
            }
        }

        let existing: HashSet<PathBuf> = self
            .queue
            .iter()
            .map(|j| j.source_path.clone())
            .collect();

        let mut added = 0usize;
        for path in discovered {
            if existing.contains(&path) {
                continue;
            }
            let id = self.next_job_id;
            self.next_job_id += 1;
            let job = ImageQueueJob::new(id, path, self.config.output_layout);
            if self.selected_job_id.is_none() {
                self.selected_job_id = Some(id);
            }
            self.queue.push(job);
            added += 1;
        }

        if added > 0 {
            self.active_tab = WorkspaceTab::Viewport;
            self.log(format!("Added {added} photo(s) to Photo Bin."));
            self.set_toast(ctx, format!("Added {added} photo(s) to Photo Bin"));
        }
    }

    fn start_immediate(&mut self, ctx: &egui::Context, only_job_id: Option<usize>) {
        if self.is_running_immediate {
            return;
        }
        if self.config.api_key.trim().is_empty() {
            self.show_settings = true;
            self.set_toast(ctx, "Add your Gemini API key in Settings first.");
            return;
        }
        if self.config.enabled_passes().is_empty() {
            self.set_toast(ctx, "Toggle at least one perception pass on the right.");
            return;
        }

        let items: Vec<ImmediateQueueItem> = self
            .queue
            .iter_mut()
            .filter(|j| match only_job_id {
                Some(target) => j.id == target,
                None => !matches!(j.state, QueueItemState::Done),
            })
            .map(|j| {
                j.state = QueueItemState::Queued;
                j.status_detail = "Waiting...".to_string();
                j.failed_passes.clear();
                ImmediateQueueItem {
                    job_id: j.id,
                    source_path: j.source_path.clone(),
                }
            })
            .collect();

        if items.is_empty() {
            self.set_toast(ctx, "No pending photos to process.");
            return;
        }

        self.save_config();
        self.stop_flag.store(false, Ordering::Relaxed);
        self.is_running_immediate = true;
        self.log(format!(
            "Immediate run started: {} photo(s) × {} pass(es) @ {}",
            items.len(),
            self.config.enabled_passes().len(),
            self.config.resolution.api_str()
        ));

        pipeline::spawn_immediate_run(
            items,
            self.config.clone(),
            Arc::clone(&self.stop_flag),
            self.tx.clone(),
            ctx.clone(),
        );
    }

    fn start_batch_submit(&mut self, ctx: &egui::Context) {
        if self.is_submitting_batch {
            return;
        }
        if self.config.api_key.trim().is_empty() {
            self.show_settings = true;
            self.set_toast(ctx, "Add your Gemini API key in Settings first.");
            return;
        }
        let passes = self.config.enabled_passes();
        if passes.is_empty() {
            self.set_toast(ctx, "Toggle at least one perception pass first.");
            return;
        }
        let paths: Vec<PathBuf> = self
            .queue
            .iter()
            .filter(|j| !matches!(j.state, QueueItemState::Done))
            .map(|j| j.source_path.clone())
            .collect();
        if paths.is_empty() {
            self.set_toast(ctx, "Add pending photos before submitting a Batch API job.");
            return;
        }

        self.save_config();
        self.is_submitting_batch = true;
        self.batch_submit_status = "Uploading photos & building batch JSONL...".to_string();
        self.active_tab = WorkspaceTab::CloudBatches;
        self.log(format!(
            "Submitting Cloud Batch (50% off): {} photo(s) × {} pass(es) = {} calls @ {}",
            paths.len(),
            passes.len(),
            paths.len() * passes.len(),
            self.config.resolution.api_str()
        ));

        pipeline::spawn_batch_submit(paths, self.config.clone(), self.tx.clone(), ctx.clone());
    }

    fn refresh_batches(&mut self, ctx: &egui::Context, include_cloud_list: bool) {
        if self.is_refreshing_batches {
            return;
        }
        if self.config.api_key.trim().is_empty() {
            self.show_settings = true;
            return;
        }
        let names: Vec<String> = self
            .batch_store
            .jobs
            .iter()
            .filter(|j| !j.downloaded)
            .map(|j| j.batch_name.clone())
            .collect();
        if names.is_empty() && !include_cloud_list {
            self.set_toast(ctx, "No active cloud batches to refresh.");
            return;
        }
        self.is_refreshing_batches = true;
        pipeline::spawn_batch_refresh(
            self.config.api_key.clone(),
            names,
            include_cloud_list,
            self.tx.clone(),
            ctx.clone(),
        );
    }

    fn poll_worker_events(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                WorkerEvent::Log(msg) => self.log(msg),
                WorkerEvent::ApiTestFinished(res) => {
                    self.api_test_busy = false;
                    match res {
                        Ok(models) => {
                            let has_nb3 = models.iter().any(|m| m.contains("nano-banana-3"));
                            let msg = if has_nb3 {
                                format!(
                                    "Connected! Verified gemini-nano-banana-3 ({} models).",
                                    models.len()
                                )
                            } else {
                                format!(
                                    "Connected ({} models). Ready for gemini-nano-banana-3.",
                                    models.len()
                                )
                            };
                            self.log(msg.clone());
                            self.api_test_message = Some((true, msg));
                        }
                        Err(err) => {
                            self.log(format!("ERROR: API test failed: {err}"));
                            self.api_test_message = Some((false, err));
                        }
                    }
                }
                WorkerEvent::ImageStarted {
                    job_id,
                    total_passes,
                } => {
                    if let Some(j) = self.queue.iter_mut().find(|q| q.id == job_id) {
                        j.state = QueueItemState::Running;
                        j.active_pass_index = 0;
                        j.active_total_passes = total_passes;
                        j.status_detail = "Encoding PNG...".to_string();
                    }
                }
                WorkerEvent::PassProgress {
                    job_id,
                    pass_index,
                    total_passes,
                    detail,
                } => {
                    if let Some(j) = self.queue.iter_mut().find(|q| q.id == job_id) {
                        j.active_pass_index = pass_index;
                        j.active_total_passes = total_passes;
                        j.status_detail = detail;
                    }
                }
                WorkerEvent::PassCompleted {
                    job_id,
                    pass,
                    primary_path,
                    extra_paths,
                    cost_usd,
                } => {
                    self.preview_cache.remove(&primary_path);
                    for (_, ep) in &extra_paths {
                        self.preview_cache.remove(ep);
                    }
                    if let Some(j) = self.queue.iter_mut().find(|q| q.id == job_id) {
                        j.completed_passes.insert(pass);
                        j.failed_passes.remove(&pass);
                        j.cost_usd += cost_usd;
                        let primary_label = primary_preview_label(pass);
                        j.outputs.insert(primary_label.to_string(), primary_path);
                        for (label, path) in extra_paths {
                            j.outputs.insert(label, path);
                        }
                        if self.selected_job_id == Some(job_id) {
                            self.selected_preview_key = primary_label.to_string();
                        }
                    }
                }
                WorkerEvent::PassFailed {
                    job_id,
                    pass,
                    error,
                } => {
                    if let Some(j) = self.queue.iter_mut().find(|q| q.id == job_id) {
                        j.failed_passes.insert(pass, error);
                    }
                }
                WorkerEvent::ImageFinished {
                    job_id,
                    succeeded,
                    failed,
                    total_cost_usd,
                } => {
                    if let Some(j) = self.queue.iter_mut().find(|q| q.id == job_id) {
                        j.state = if failed == 0 {
                            QueueItemState::Done
                        } else if succeeded > 0 {
                            QueueItemState::PartialError
                        } else {
                            QueueItemState::Failed
                        };
                        j.status_detail = if failed == 0 {
                            format!("{succeeded} map(s) saved")
                        } else {
                            format!("{succeeded} ok · {failed} failed")
                        };
                        j.cost_usd = total_cost_usd;
                    }
                }
                WorkerEvent::ImmediateRunFinished { stopped_early } => {
                    self.is_running_immediate = false;
                    let msg = if stopped_early {
                        "Stopped after current pass."
                    } else {
                        "Immediate perception run complete."
                    };
                    self.log(msg);
                    self.set_toast(ctx, msg);
                }
                WorkerEvent::BatchSubmitProgress(status) => {
                    self.batch_submit_status = status;
                }
                WorkerEvent::BatchSubmitted(res) => {
                    self.is_submitting_batch = false;
                    self.batch_submit_status.clear();
                    match res {
                        Ok(job) => {
                            let msg = format!(
                                "Batch submitted ({} calls, ~${:.2}). Safe to close app or PC.",
                                job.total_requests, job.estimated_cost_usd
                            );
                            self.log(format!("Saved batch {}: {msg}", job.batch_name));
                            self.set_toast(ctx, msg);
                            self.batch_store.upsert(job);
                            self.save_batches();
                        }
                        Err(err) => {
                            self.log(format!("ERROR: Batch submit failed: {err}"));
                            self.set_toast(ctx, format!("Batch submit failed: {err}"));
                        }
                    }
                }
                WorkerEvent::BatchRefreshFinished(res) => {
                    self.is_refreshing_batches = false;
                    match res {
                        Ok(statuses) => {
                            let mut ready_count = 0usize;
                            for st in statuses {
                                if let Some(existing) = self
                                    .batch_store
                                    .jobs
                                    .iter_mut()
                                    .find(|j| j.batch_name == st.name)
                                {
                                    existing.apply_remote_status(&st);
                                    if existing.is_succeeded() && !existing.downloaded {
                                        ready_count += 1;
                                    }
                                } else {
                                    let job = crate::batch_store::PersistedBatchJob {
                                        batch_name: st.name.clone(),
                                        display_name: st.display_name.clone(),
                                        created_at: "Recovered from Cloud".to_string(),
                                        model: self.config.model.clone(),
                                        resolution: self.config.resolution,
                                        thinking_level: self.config.thinking_level,
                                        state: st.state.clone(),
                                        done: st.done,
                                        responses_file: st.responses_file.clone(),
                                        total_requests: st.total_requests,
                                        succeeded_requests: st.succeeded_requests,
                                        failed_requests: st.failed_requests,
                                        error_message: st.error_message.clone(),
                                        downloaded: false,
                                        extracted_count: 0,
                                        estimated_cost_usd: 0.0,
                                        uploaded_file_names: Vec::new(),
                                        entries: Vec::new(),
                                    };
                                    if job.is_succeeded() {
                                        ready_count += 1;
                                    }
                                    self.batch_store.upsert(job);
                                }
                            }
                            self.save_batches();
                            let msg = if ready_count > 0 {
                                format!("{ready_count} cloud batch job(s) ready to download!")
                            } else {
                                "Cloud batch statuses updated.".to_string()
                            };
                            self.log(msg.clone());
                            self.set_toast(ctx, msg);
                        }
                        Err(err) => {
                            self.log(format!("ERROR: Batch refresh failed: {err}"));
                            self.set_toast(ctx, format!("Refresh failed: {err}"));
                        }
                    }
                }
                WorkerEvent::BatchDownloadProgress { batch_name, detail } => {
                    self.downloading_batches.insert(batch_name, detail);
                }
                WorkerEvent::BatchDownloaded { batch_name, result } => {
                    self.downloading_batches.remove(&batch_name);
                    match result {
                        Ok(summary) => {
                            for (src_path, pass, primary_path, extra_paths) in summary.saved_files {
                                self.preview_cache.remove(&primary_path);
                                for (_, ep) in &extra_paths {
                                    self.preview_cache.remove(ep);
                                }
                                if let Some(q) = self
                                    .queue
                                    .iter_mut()
                                    .find(|item| item.source_path == src_path)
                                {
                                    q.completed_passes.insert(pass);
                                    q.outputs.insert(
                                        primary_preview_label(pass).to_string(),
                                        primary_path,
                                    );
                                    for (lbl, p) in extra_paths {
                                        q.outputs.insert(lbl, p);
                                    }
                                    q.state = QueueItemState::Done;
                                    q.status_detail = "Extracted from Batch".to_string();
                                }
                            }
                            if let Some(j) = self
                                .batch_store
                                .jobs
                                .iter_mut()
                                .find(|j| j.batch_name == batch_name)
                            {
                                j.downloaded = true;
                                j.extracted_count = summary.extracted_count;
                                if summary.total_cost_usd > 0.0 {
                                    j.estimated_cost_usd = summary.total_cost_usd;
                                }
                            }
                            self.save_batches();
                            let msg = if summary.failed_count > 0 {
                                format!(
                                    "Extracted {} map(s) ({} failed, ~${:.3})",
                                    summary.extracted_count,
                                    summary.failed_count,
                                    summary.total_cost_usd
                                )
                            } else {
                                format!(
                                    "Extracted {} map(s) from batch (~${:.3})",
                                    summary.extracted_count, summary.total_cost_usd
                                )
                            };
                            self.log(format!("Saved batch {batch_name}: {msg}"));
                            self.set_toast(ctx, msg);
                        }
                        Err(err) => {
                            self.log(format!("ERROR: Batch download failed ({batch_name}): {err}"));
                            self.set_toast(ctx, format!("Download failed: {err}"));
                        }
                    }
                }
                WorkerEvent::BatchCancelled { batch_name, result } => match result {
                    Ok(()) => {
                        if let Some(j) = self
                            .batch_store
                            .jobs
                            .iter_mut()
                            .find(|j| j.batch_name == batch_name)
                        {
                            j.state = "JOB_STATE_CANCELLED".to_string();
                            j.done = true;
                        }
                        self.save_batches();
                        self.log(format!("Cancelled batch {batch_name}."));
                        self.set_toast(ctx, "Batch job cancelled.");
                    }
                    Err(err) => {
                        self.log(format!("ERROR: Cancel failed ({batch_name}): {err}"));
                        self.set_toast(ctx, format!("Cancel failed: {err}"));
                    }
                },
            }
        }
    }

    fn load_preview_texture(&mut self, ctx: &egui::Context, path: &Path) -> Option<TextureHandle> {
        if let Some(tex) = self.preview_cache.get(path) {
            return Some(tex.clone());
        }
        let img = image::open(path).ok()?;
        let preview = if img.width() > 1600 || img.height() > 1600 {
            img.thumbnail(1600, 1600)
        } else {
            img
        };
        let rgba = preview.to_rgba8();
        let size = [rgba.width() as usize, rgba.height() as usize];
        let color_image = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
        let handle = ctx.load_texture(
            format!("prev_{}", path.display()),
            color_image,
            TextureOptions::LINEAR,
        );
        if self.preview_cache.len() > 20 {
            self.preview_cache.clear();
        }
        self.preview_cache.insert(path.to_path_buf(), handle.clone());
        Some(handle)
    }

    fn load_thumb_texture(&mut self, ctx: &egui::Context, path: &Path) -> Option<TextureHandle> {
        if let Some(tex) = self.thumb_cache.get(path) {
            return Some(tex.clone());
        }
        let img = image::open(path).ok()?;
        let thumb = img.thumbnail(120, 90);
        let rgba = thumb.to_rgba8();
        let size = [rgba.width() as usize, rgba.height() as usize];
        let color_image = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
        let handle = ctx.load_texture(
            format!("thumb_{}", path.display()),
            color_image,
            TextureOptions::LINEAR,
        );
        if self.thumb_cache.len() > 120 {
            self.thumb_cache.clear();
        }
        self.thumb_cache.insert(path.to_path_buf(), handle.clone());
        Some(handle)
    }

    // -----------------------------------------------------------------------
    // 1. Frameless 52px Studio Title Bar — Draggable, Zero Overlap, Window Controls
    // -----------------------------------------------------------------------
    fn render_top_bar(&mut self, ctx: &egui::Context) {
        let active_batches = self.batch_store.active_count();
        let total_batches = self.batch_store.jobs.len();
        let is_maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));

        egui::TopBottomPanel::top("obsidian_topbar")
            .exact_height(52.0)
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(14, 0))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                // Background drag area covering the entire top bar so any empty space drags the window
                let bar_rect = ui.max_rect();
                let drag_resp = ui.interact(
                    bar_rect,
                    ui.make_persistent_id("obsidian_titlebar_drag"),
                    Sense::click_and_drag(),
                );
                if drag_resp.drag_started_by(egui::PointerButton::Primary) {
                    ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                }
                if drag_resp.double_clicked_by(egui::PointerButton::Primary) {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!is_maximized));
                }

                ui.horizontal_centered(|ui| {
                    // Left: Brand Icon + Title
                    ui.add(
                        egui::Image::new(&self.brand_texture)
                            .fit_to_exact_size(Vec2::splat(28.0))
                            .corner_radius(CornerRadius::same(7)),
                    );
                    ui.add_space(2.0);
                    ui.vertical(|ui| {
                        ui.add_space(9.0);
                        ui.spacing_mut().item_spacing.y = 0.0;
                        ui.label(
                            RichText::new("Nano Banana 3")
                                .size(14.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new("Visual Perception Studio")
                                .size(10.5)
                                .color(TEXT_MUTED),
                        );
                    });

                    ui.add_space(18.0);

                    // Center: Segmented Mode Tabs inside dark well
                    Frame::new()
                        .fill(BG_WELL)
                        .corner_radius(CornerRadius::same(9))
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                        .inner_margin(Margin::same(3))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 3.0;
                                nav_seg_tab(
                                    ui,
                                    "Viewport",
                                    None,
                                    self.active_tab == WorkspaceTab::Viewport,
                                    || self.active_tab = WorkspaceTab::Viewport,
                                );
                                let badge = if active_batches > 0 {
                                    Some(active_batches)
                                } else if total_batches > 0 {
                                    Some(total_batches)
                                } else {
                                    None
                                };
                                nav_seg_tab(
                                    ui,
                                    "Cloud Batches",
                                    badge,
                                    self.active_tab == WorkspaceTab::CloudBatches,
                                    || self.active_tab = WorkspaceTab::CloudBatches,
                                );
                                nav_seg_tab(
                                    ui,
                                    "Prompts",
                                    None,
                                    self.active_tab == WorkspaceTab::Prompts,
                                    || self.active_tab = WorkspaceTab::Prompts,
                                );
                                nav_seg_tab(
                                    ui,
                                    "Log",
                                    None,
                                    self.active_tab == WorkspaceTab::Log,
                                    || self.active_tab = WorkspaceTab::Log,
                                );
                            });
                        });

                    // Right: Window Controls + Settings + API Status Dot
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;

                        // Custom Frameless Window Controls (Close / Maximize / Minimize)
                        if window_chrome_btn(ui, WindowControl::Close, false).clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                        if window_chrome_btn(ui, WindowControl::Maximize, is_maximized).clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!is_maximized));
                        }
                        if window_chrome_btn(ui, WindowControl::Minimize, false).clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
                        }

                        // Subtle vertical divider between app actions and window controls
                        ui.add_space(4.0);
                        let (div_r, _) =
                            ui.allocate_exact_size(Vec2::new(1.0, 22.0), Sense::hover());
                        ui.painter().rect_filled(div_r, 0.0, BORDER_SUBTLE);
                        ui.add_space(4.0);

                        if obsidian_ghost_icon_btn(
                            ui,
                            "Settings",
                            VectorIcon::Settings,
                            if self.show_settings {
                                ACCENT_BLUE
                            } else {
                                TEXT_SECONDARY
                            },
                            Vec2::new(88.0, 30.0),
                        )
                        .clicked()
                        {
                            self.show_settings = !self.show_settings;
                        }

                        let (dot_col, status_txt) = if self.config.api_key.trim().is_empty() {
                            (STATUS_AMBER, "API Key Needed")
                        } else if self.is_running_immediate {
                            (ACCENT_BLUE, "Processing...")
                        } else if active_batches > 0 {
                            (ACCENT_BLUE, "Cloud Active")
                        } else {
                            (STATUS_GREEN, "Pro API Ready")
                        };

                        if api_status_chip(ui, status_txt, dot_col).clicked() {
                            self.show_settings = true;
                        }
                    });
                });
            });
    }

    // -----------------------------------------------------------------------
    // 2. Left Panel — Photo Bin with Real GPU Thumbnails (252px)
    // -----------------------------------------------------------------------
    fn render_left_bin(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("obsidian_photo_bin")
            .exact_width(254.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .inner_margin(Margin::ZERO),
            )
            .show(ctx, |ui| {
                // Header row
                Frame::new()
                    .inner_margin(Margin::symmetric(14, 11))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!("PHOTO BIN · {}", self.queue.len()))
                                    .size(10.5)
                                    .strong()
                                    .color(TEXT_MUTED),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                if !self.is_running_immediate && !self.queue.is_empty() {
                                    if ui
                                        .add(
                                            egui::Label::new(
                                                RichText::new("Clear All")
                                                    .size(11.0)
                                                    .color(TEXT_MUTED),
                                            )
                                            .sense(Sense::click()),
                                        )
                                        .clicked()
                                    {
                                        self.queue.clear();
                                        self.selected_job_id = None;
                                    }
                                    let has_done = self
                                        .queue
                                        .iter()
                                        .any(|j| j.state == QueueItemState::Done);
                                    if has_done
                                        && ui
                                            .add(
                                                egui::Label::new(
                                                    RichText::new("Clear Done")
                                                        .size(11.0)
                                                        .color(TEXT_SECONDARY),
                                                )
                                                .sense(Sense::click()),
                                            )
                                            .clicked()
                                    {
                                        self.queue.retain(|j| j.state != QueueItemState::Done);
                                        if let Some(sel) = self.selected_job_id {
                                            if !self.queue.iter().any(|j| j.id == sel) {
                                                self.selected_job_id =
                                                    self.queue.first().map(|j| j.id);
                                            }
                                        }
                                    }
                                }
                            });
                        });
                    });

                hairline_h(ui);

                // + Photos / + Folder buttons
                Frame::new()
                    .inner_margin(Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        let btn_w = (ui.available_width() - 6.0) * 0.5;
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            if obsidian_ghost_icon_btn(
                                ui,
                                "Photos",
                                VectorIcon::Plus,
                                ACCENT_BLUE,
                                Vec2::new(btn_w, 29.0),
                            )
                            .clicked()
                            {
                                self.open_photos_dialog(ctx);
                            }
                            if obsidian_ghost_icon_btn(
                                ui,
                                "Folder",
                                VectorIcon::Folder,
                                TEXT_SECONDARY,
                                Vec2::new(btn_w, 29.0),
                            )
                            .clicked()
                            {
                                self.open_folder_dialog(ctx);
                            }
                        });
                    });

                hairline_h(ui);

                // Scrollable photo cards
                if self.queue.is_empty() {
                    ui.add_space(36.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new("No photos loaded")
                                .size(12.5)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new("Drag & drop car photos\nor folders anywhere")
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                    });
                    return;
                }

                // Pre-load thumbnails cleanly before borrowing self.queue
                let paths_for_thumbs: Vec<PathBuf> = self
                    .queue
                    .iter()
                    .map(|j| j.source_path.clone())
                    .collect();
                for p in &paths_for_thumbs {
                    let _ = self.load_thumb_texture(ctx, p);
                }

                let mut folder_counts: Vec<(String, usize)> = Vec::new();
                for job in &self.queue {
                    let key = job.folder_full_path();
                    if let Some(last) = folder_counts.last_mut() {
                        if last.0 == key {
                            last.1 += 1;
                            continue;
                        }
                    }
                    folder_counts.push((key, 1));
                }

                let mut remove_id: Option<usize> = None;
                let mut select_id: Option<usize> = None;
                let mut last_folder = String::new();
                let mut group_idx = 0usize;

                ScrollArea::vertical()
                    .id_salt("obsidian_bin_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        Frame::new()
                            .inner_margin(Margin::symmetric(10, 10))
                            .show(ui, |ui| {
                                for job in &self.queue {
                                    let cur_folder = job.folder_full_path();
                                    if cur_folder != last_folder {
                                        let cnt = folder_counts
                                            .get(group_idx)
                                            .map(|(_, c)| *c)
                                            .unwrap_or(1);
                                        group_idx += 1;
                                        if !last_folder.is_empty() {
                                            ui.add_space(6.0);
                                        }
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(format!("{}/", job.folder_name()))
                                                    .font(FontId::monospace(10.5))
                                                    .color(TEXT_MUTED),
                                            )
                                            .on_hover_text(&cur_folder);
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    ui.label(
                                                        RichText::new(format!("{cnt}"))
                                                            .font(FontId::monospace(10.0))
                                                            .color(TEXT_MUTED),
                                                    );
                                                },
                                            );
                                        });
                                        ui.add_space(4.0);
                                        last_folder = cur_folder;
                                    }

                                    let is_selected = self.selected_job_id == Some(job.id);
                                    let fill = if is_selected { BG_PANEL_2 } else { BG_WELL };
                                    let stroke_col = if is_selected {
                                        ACCENT_BLUE.gamma_multiply(0.55)
                                    } else {
                                        BORDER_SUBTLE
                                    };

                                    let mut close_rect: Option<Rect> = None;
                                    let resp = Frame::new()
                                        .fill(fill)
                                        .corner_radius(CornerRadius::same(9))
                                        .stroke(Stroke::new(1.0, stroke_col))
                                        .inner_margin(Margin::same(8))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                // Real 50x36 photo thumbnail
                                                let (tr, _) = ui.allocate_exact_size(
                                                    Vec2::new(50.0, 36.0),
                                                    Sense::hover(),
                                                );
                                                ui.painter().rect_filled(
                                                    tr,
                                                    CornerRadius::same(5),
                                                    BG_PANEL_2,
                                                );
                                                if let Some(tex) =
                                                    self.thumb_cache.get(&job.source_path)
                                                {
                                                    ui.painter().image(
                                                        tex.id(),
                                                        tr,
                                                        Rect::from_min_max(
                                                            Pos2::ZERO,
                                                            Pos2::new(1.0, 1.0),
                                                        ),
                                                        Color32::WHITE,
                                                    );
                                                }
                                                ui.painter().rect_stroke(
                                                    tr,
                                                    CornerRadius::same(5),
                                                    Stroke::new(1.0, BORDER_SUBTLE),
                                                    StrokeKind::Inside,
                                                );

                                                ui.vertical(|ui| {
                                                    ui.spacing_mut().item_spacing.y = 2.0;
                                                    ui.horizontal(|ui| {
                                                        let fname = job.file_name();
                                                        let avail = (ui.available_width() - 20.0)
                                                            .max(40.0);
                                                        ui.add_sized(
                                                            Vec2::new(avail, 15.0),
                                                            egui::Label::new(
                                                                RichText::new(&fname)
                                                                    .size(11.8)
                                                                    .strong()
                                                                    .color(TEXT_PRIMARY),
                                                            )
                                                            .truncate(),
                                                        )
                                                        .on_hover_text(&fname);

                                                        if !self.is_running_immediate {
                                                            let (cr, _) = ui.allocate_exact_size(
                                                                Vec2::splat(16.0),
                                                                Sense::hover(),
                                                            );
                                                            close_rect = Some(cr);
                                                        }
                                                    });

                                                    let sub = if job.state == QueueItemState::Running
                                                    {
                                                        format!(
                                                            "{}/{} running...",
                                                            job.active_pass_index,
                                                            job.active_total_passes
                                                        )
                                                    } else {
                                                        format!(
                                                            "{}/5 maps",
                                                            job.completed_passes.len()
                                                        )
                                                    };
                                                    ui.label(
                                                        RichText::new(sub)
                                                            .size(10.5)
                                                            .color(if job.state
                                                                == QueueItemState::Running
                                                            {
                                                                ACCENT_BLUE
                                                            } else {
                                                                TEXT_MUTED
                                                            }),
                                                    );

                                                    // 5 surgical pass progress bars (matching Option 1!)
                                                    ui.add_space(2.0);
                                                    ui.horizontal(|ui| {
                                                        ui.spacing_mut().item_spacing.x = 3.0;
                                                        for pass in PerceptionPass::ALL {
                                                            let col = if job
                                                                .failed_passes
                                                                .contains_key(&pass)
                                                            {
                                                                STATUS_RED
                                                            } else if job
                                                                .completed_passes
                                                                .contains(&pass)
                                                            {
                                                                ACCENT_BLUE
                                                            } else {
                                                                Color32::from_rgb(36, 40, 50)
                                                            };
                                                            let (dr, _) = ui.allocate_exact_size(
                                                                Vec2::new(24.0, 3.0),
                                                                Sense::hover(),
                                                            );
                                                            ui.painter().rect_filled(
                                                                dr,
                                                                CornerRadius::same(2),
                                                                col,
                                                            );
                                                        }
                                                    });
                                                });
                                            });
                                        })
                                        .response;

                                    let card_resp = ui.interact(
                                        resp.rect,
                                        ui.make_persistent_id(("bin_card", job.id)),
                                        Sense::click(),
                                    );
                                    let mut closed = false;
                                    if let Some(cr) = close_rect {
                                        let cresp = ui.interact(
                                            cr,
                                            ui.make_persistent_id(("bin_rm", job.id)),
                                            Sense::click(),
                                        );
                                        if cresp.hovered() || is_selected {
                                            paint_vector_icon(
                                                ui.painter(),
                                                cr.shrink(3.5),
                                                VectorIcon::Close,
                                                if cresp.hovered() {
                                                    STATUS_RED
                                                } else {
                                                    TEXT_MUTED
                                                },
                                            );
                                        }
                                        if cresp.on_hover_text("Remove photo").clicked() {
                                            closed = true;
                                            remove_id = Some(job.id);
                                        }
                                    }
                                    if !closed && card_resp.clicked() {
                                        select_id = Some(job.id);
                                    }
                                    ui.add_space(6.0);
                                }
                            });
                    });

                if let Some(id) = select_id {
                    self.selected_job_id = Some(id);
                    self.active_tab = WorkspaceTab::Viewport;
                }
                if let Some(id) = remove_id {
                    self.queue.retain(|j| j.id != id);
                    if self.selected_job_id == Some(id) {
                        self.selected_job_id = self.queue.first().map(|j| j.id);
                    }
                }
            });
    }

    // -----------------------------------------------------------------------
    // 3. Right Panel — Inspector Rail + Docked Send/Batch Footer (312px)
    // -----------------------------------------------------------------------
    fn render_right_inspector(&mut self, ctx: &egui::Context) {
        let pending_imgs = self
            .queue
            .iter()
            .filter(|j| !matches!(j.state, QueueItemState::Done))
            .count();
        let enabled_passes = self.config.enabled_passes().len();
        let total_calls = pending_imgs * enabled_passes;
        let unit = self.config.resolution.standard_usd_per_image();
        let std_total = total_calls as f64 * unit;
        let batch_total = std_total * 0.5;
        let single_std = enabled_passes as f64 * unit;
        let selected_id = self.selected_job_id;
        let selected_name = selected_id
            .and_then(|id| self.queue.iter().find(|j| j.id == id))
            .map(|j| j.file_name());

        egui::SidePanel::right("obsidian_inspector")
            .exact_width(312.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .inner_margin(Margin::ZERO),
            )
            .show(ctx, |ui| {
                // Docked Action Footer pinned cleanly to the bottom of the right rail
                let mut action_send_selected = false;
                let mut action_send_all = false;
                let mut action_stop = false;
                let mut action_batch = false;

                egui::TopBottomPanel::bottom("obsidian_inspector_footer")
                    .frame(
                        Frame::new()
                            .fill(BG_PANEL_2)
                            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                            .inner_margin(Margin::symmetric(16, 14)),
                    )
                    .show_inside(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{pending_imgs} photos × {enabled_passes} maps = {total_calls} calls"
                                ))
                                .font(FontId::monospace(11.0))
                                .color(TEXT_SECONDARY),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("${std_total:.2}"))
                                        .font(FontId::monospace(11.5))
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                );
                            });
                        });

                        ui.add_space(9.0);

                        if self.is_running_immediate {
                            let stopping = self.stop_flag.load(Ordering::Relaxed);
                            if obsidian_solid_btn(
                                ui,
                                if stopping {
                                    "Stopping After Current..."
                                } else {
                                    "Stop After Current"
                                },
                                VectorIcon::Stop,
                                !stopping,
                                STATUS_AMBER,
                                BG_VOID,
                                Vec2::new(ui.available_width(), 36.0),
                            )
                            .clicked()
                            {
                                action_stop = true;
                            }
                        } else {
                            // Primary solid Cinema-Blue button: Send Selected Photo Now (or Send Queue if 1 photo)
                            let (primary_lbl, is_single) =
                                if selected_name.is_some() && pending_imgs > 1 {
                                    (format!("Send This Photo Now (${single_std:.2})"), true)
                                } else {
                                    (format!("Send Now (${std_total:.2})"), false)
                                };
                            let can_send_primary = if is_single {
                                enabled_passes > 0 && selected_id.is_some()
                            } else {
                                total_calls > 0
                            };

                            if obsidian_solid_btn(
                                ui,
                                &primary_lbl,
                                VectorIcon::Play,
                                can_send_primary,
                                ACCENT_BLUE,
                                BG_VOID,
                                Vec2::new(ui.available_width(), 36.0),
                            )
                            .clicked()
                            {
                                if is_single {
                                    action_send_selected = true;
                                } else {
                                    action_send_all = true;
                                }
                            }

                            if is_single && total_calls > 0 {
                                ui.add_space(6.0);
                                if obsidian_outline_split_btn(
                                    ui,
                                    &format!("Send All {pending_imgs} Now"),
                                    &format!("${std_total:.2} · Standard"),
                                    TEXT_SECONDARY,
                                    true,
                                    Vec2::new(ui.available_width(), 32.0),
                                )
                                .clicked()
                                {
                                    action_send_all = true;
                                }
                            }
                        }

                        ui.add_space(7.0);

                        // Batch API (50% Off) outline button with emerald savings tag
                        let batch_left = if self.is_submitting_batch {
                            "Submitting Cloud Batch..."
                        } else {
                            "Submit Folder Batch"
                        };
                        let batch_right = format!("${batch_total:.2} · 50% OFF");
                        if obsidian_outline_split_btn(
                            ui,
                            batch_left,
                            &batch_right,
                            STATUS_GREEN,
                            !self.is_submitting_batch && total_calls > 0,
                            Vec2::new(ui.available_width(), 35.0),
                        )
                        .on_hover_text("Asynchronous Batch API — 50% cheaper, safe to close app or shut off PC.")
                        .clicked()
                        {
                            action_batch = true;
                        }
                    });

                // Scrollable controls above the docked footer
                let mut changed = false;
                ScrollArea::vertical()
                    .id_salt("obsidian_inspector_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        Frame::new()
                            .inner_margin(Margin::same(16))
                            .show(ui, |ui| {
                                // 1. Perception Passes with iOS/Resolve Toggle Switches
                                ui.label(
                                    RichText::new("PERCEPTION PASSES")
                                        .size(10.5)
                                        .strong()
                                        .color(TEXT_MUTED),
                                );
                                ui.add_space(8.0);

                                changed |= pass_switch_row(
                                    ui,
                                    "Surface Normal",
                                    "Camera-space + OpenGL +X",
                                    &mut self.config.pass_normal,
                                );
                                changed |= pass_switch_row(
                                    ui,
                                    "Depth · First Surface",
                                    "Glass treated opaque + 16-bit",
                                    &mut self.config.pass_depth_first,
                                );
                                changed |= pass_switch_row(
                                    ui,
                                    "Depth · Through-Glass",
                                    "Interior behind glass + 16-bit",
                                    &mut self.config.pass_depth_through,
                                );
                                changed |= pass_switch_row(
                                    ui,
                                    "Flat Albedo",
                                    "Unlit diffuse color, zero glare",
                                    &mut self.config.pass_albedo,
                                );
                                changed |= pass_switch_row(
                                    ui,
                                    "Object Mask",
                                    "Crisp isolation + RGBA cutout",
                                    &mut self.config.pass_mask,
                                );

                                // 2. Object Mask Target (when Mask is ON)
                                if self.config.pass_mask {
                                    ui.add_space(14.0);
                                    ui.label(
                                        RichText::new("OBJECT MASK TARGET")
                                            .size(10.5)
                                            .strong()
                                            .color(TEXT_MUTED),
                                    );
                                    ui.add_space(6.0);
                                    Frame::new()
                                        .fill(BG_WELL)
                                        .corner_radius(CornerRadius::same(8))
                                        .stroke(Stroke::new(1.0, BORDER_STRONG))
                                        .inner_margin(Margin::symmetric(10, 7))
                                        .show(ui, |ui| {
                                            if ui
                                                .add(
                                                    egui::TextEdit::singleline(
                                                        &mut self.config.mask_target,
                                                    )
                                                    .hint_text("the car")
                                                    .frame(false)
                                                    .desired_width(f32::INFINITY),
                                                )
                                                .changed()
                                            {
                                                changed = true;
                                            }
                                        });
                                    ui.add_space(6.0);
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                                        for preset in [
                                            "the car",
                                            "foreground vehicle",
                                            "car body & glass",
                                            "wheels & tires",
                                        ] {
                                            if obsidian_mini_chip(
                                                ui,
                                                preset,
                                                self.config
                                                    .mask_target
                                                    .eq_ignore_ascii_case(preset),
                                            )
                                            .clicked()
                                            {
                                                self.config.mask_target = preset.to_string();
                                                changed = true;
                                            }
                                        }
                                    });
                                }

                                // 3. Output Resolution (4-col segmented control)
                                ui.add_space(16.0);
                                ui.label(
                                    RichText::new("OUTPUT RESOLUTION")
                                        .size(10.5)
                                        .strong()
                                        .color(TEXT_MUTED),
                                );
                                ui.add_space(6.0);
                                let seg4_w = (ui.available_width() - 15.0) * 0.25;
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 5.0;
                                    for res in ImageResolution::ALL {
                                        let tip = format!(
                                            "{} — Standard: ${:.4}/img  •  Batch: ${:.4}/img",
                                            res.label(),
                                            res.standard_usd_per_image(),
                                            res.batch_usd_per_image()
                                        );
                                        if obsidian_seg_btn(
                                            ui,
                                            res.api_str(),
                                            self.config.resolution == res,
                                            Vec2::new(seg4_w, 30.0),
                                        )
                                        .on_hover_text(tip)
                                        .clicked()
                                        {
                                            self.config.resolution = res;
                                            changed = true;
                                        }
                                    }
                                });

                                // 4. Thinking Depth (3-col segmented control)
                                ui.add_space(16.0);
                                ui.label(
                                    RichText::new("THINKING DEPTH")
                                        .size(10.5)
                                        .strong()
                                        .color(TEXT_MUTED),
                                );
                                ui.add_space(6.0);
                                let seg3_w = (ui.available_width() - 10.0) / 3.0;
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 5.0;
                                    for (lvl, lbl) in [
                                        (ThinkingLevel::Minimal, "Min"),
                                        (ThinkingLevel::Medium, "Med"),
                                        (ThinkingLevel::High, "High"),
                                    ] {
                                        if obsidian_seg_btn(
                                            ui,
                                            lbl,
                                            self.config.thinking_level == lvl,
                                            Vec2::new(seg3_w, 30.0),
                                        )
                                        .on_hover_text(lvl.label())
                                        .clicked()
                                        {
                                            self.config.thinking_level = lvl;
                                            changed = true;
                                        }
                                    }
                                });
                            });
                    });

                if changed {
                    self.save_config();
                }
                if action_send_selected {
                    if let Some(id) = selected_id {
                        self.start_immediate(ctx, Some(id));
                    }
                }
                if action_send_all {
                    self.start_immediate(ctx, None);
                }
                if action_stop {
                    self.stop_flag.store(true, Ordering::Relaxed);
                }
                if action_batch {
                    self.start_batch_submit(ctx);
                }
            });
    }

    // -----------------------------------------------------------------------
    // 4. Center Panel — Darkroom Viewport / Cloud Batches / Prompts / Log
    // -----------------------------------------------------------------------
    fn render_center_panel(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG_WELL).inner_margin(Margin::ZERO))
            .show(ctx, |ui| match self.active_tab {
                WorkspaceTab::Viewport => self.render_viewport(ctx, ui),
                WorkspaceTab::CloudBatches => self.render_cloud_batches(ctx, ui),
                WorkspaceTab::Prompts => self.render_prompts_view(ui),
                WorkspaceTab::Log => self.render_log_view(ctx, ui),
            });
    }

    fn render_viewport(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let selected = self
            .selected_job_id
            .and_then(|id| self.queue.iter().find(|j| j.id == id))
            .cloned();

        let Some(job) = selected else {
            // Sleek Obsidian Cinema Empty Darkroom Stage
            let stage_rect = ui.available_rect_before_wrap();
            paint_subtle_dot_grid(ui.painter(), stage_rect);

            ui.centered_and_justified(|ui| {
                ui.vertical_centered(|ui| {
                    let top_pad = (stage_rect.height() * 0.24).clamp(24.0, 140.0);
                    ui.add_space(top_pad);

                    ui.add(
                        egui::Image::new(&self.brand_texture)
                            .fit_to_exact_size(Vec2::splat(68.0))
                            .corner_radius(CornerRadius::same(16)),
                    );
                    ui.add_space(16.0);
                    ui.label(
                        RichText::new("Drop car photos or folders into the darkroom")
                            .size(20.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(
                            "Extract 1:1 pixel-aligned Normals, First-Surface & Through-Glass Depth, Flat Albedo, and Object Masks.",
                        )
                        .size(12.5)
                        .color(TEXT_MUTED),
                    );
                    ui.add_space(22.0);
                    ui.horizontal(|ui| {
                        let total_w = 148.0 + 10.0 + 148.0;
                        let pad = ((ui.available_width() - total_w) * 0.5).max(0.0);
                        ui.add_space(pad);
                        if obsidian_solid_btn(
                            ui,
                            "Add Photos",
                            VectorIcon::Plus,
                            true,
                            ACCENT_BLUE,
                            BG_VOID,
                            Vec2::new(148.0, 38.0),
                        )
                        .clicked()
                        {
                            self.open_photos_dialog(ctx);
                        }
                        ui.add_space(10.0);
                        if obsidian_ghost_icon_btn(
                            ui,
                            "Add Folder",
                            VectorIcon::Folder,
                            TEXT_PRIMARY,
                            Vec2::new(148.0, 38.0),
                        )
                        .clicked()
                        {
                            self.open_folder_dialog(ctx);
                        }
                    });

                    let active_batches = self.batch_store.active_count();
                    let ready_batches = self
                        .batch_store
                        .jobs
                        .iter()
                        .filter(|j| j.is_succeeded() && !j.downloaded)
                        .count();
                    if active_batches > 0 || ready_batches > 0 {
                        ui.add_space(24.0);
                        let msg = if ready_batches > 0 {
                            format!("{ready_batches} completed Cloud Batch(es) ready to download →")
                        } else {
                            format!("{active_batches} active Cloud Batch(es) saved →")
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(msg).size(12.0).color(ACCENT_BLUE),
                                )
                                .fill(ACCENT_BLUE.gamma_multiply(0.10))
                                .stroke(Stroke::new(1.0, ACCENT_BLUE.gamma_multiply(0.4)))
                                .corner_radius(CornerRadius::same(99)),
                            )
                            .clicked()
                        {
                            self.active_tab = WorkspaceTab::CloudBatches;
                        }
                    }
                });
            });
            return;
        };

        // Top Viewport Map Pills Bar
        let available_maps: Vec<String> = job.outputs.keys().cloned().collect();
        if !available_maps.is_empty() && !available_maps.contains(&self.selected_preview_key) {
            self.selected_preview_key = available_maps[0].clone();
        }
        let has_maps = !available_maps.is_empty();

        Frame::new()
            .fill(BG_PANEL)
            .inner_margin(Margin::symmetric(14, 9))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
                    if has_maps {
                        for key in &available_maps {
                            let active = &self.selected_preview_key == key;
                            if map_channel_pill(ui, key, active).clicked() {
                                self.selected_preview_key = key.clone();
                            }
                        }
                    } else {
                        ui.label(
                            RichText::new("Source Photo — click Send This Photo Now on the right to extract maps")
                                .size(11.5)
                                .color(TEXT_MUTED),
                        );
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let out_dir = job.output_folder(self.config.output_layout);
                        if out_dir.is_dir()
                            && obsidian_ghost_icon_btn(
                                ui,
                                "Folder",
                                VectorIcon::Folder,
                                TEXT_SECONDARY,
                                Vec2::new(76.0, 26.0),
                            )
                            .clicked()
                        {
                            let _ = open::that(&out_dir);
                        }
                        if has_maps {
                            for (mode, lbl) in [
                                (CompareMode::Solo, "Solo"),
                                (CompareMode::Split, "Split"),
                                (CompareMode::Wipe, "Wipe"),
                            ] {
                                if obsidian_seg_btn(
                                    ui,
                                    lbl,
                                    self.compare_mode == mode,
                                    Vec2::new(50.0, 26.0),
                                )
                                .clicked()
                                {
                                    self.compare_mode = mode;
                                }
                            }
                        }
                    });
                });
            });

        hairline_h(ui);

        // Bottom 32px Monospace Status Bar
        let active_map_path = job
            .outputs
            .get(&self.selected_preview_key)
            .cloned()
            .unwrap_or_else(|| job.source_path.clone());
        let dims_text = match job.dimensions {
            Some((w, h)) => format!("{w} × {h} · 1:1 Aligned PNG"),
            None => "1:1 Aligned PNG".to_string(),
        };

        egui::TopBottomPanel::bottom("obsidian_vp_foot")
            .exact_height(32.0)
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(14, 0)),
            )
            .show_inside(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    let p_str = active_map_path.display().to_string();
                    ui.add(
                        egui::Label::new(
                            RichText::new(&p_str)
                                .font(FontId::monospace(11.0))
                                .color(TEXT_MUTED),
                        )
                        .truncate(),
                    )
                    .on_hover_text(&p_str);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(&dims_text)
                                .font(FontId::monospace(11.0))
                                .color(TEXT_MUTED),
                        );
                    });
                });
            });

        // Main Interactive Darkroom Stage
        let stage_rect = ui.available_rect_before_wrap();
        paint_subtle_dot_grid(ui.painter(), stage_rect);

        let src_tex = self.load_preview_texture(ctx, &job.source_path);
        let map_tex = if has_maps {
            self.load_preview_texture(ctx, &active_map_path)
        } else {
            None
        };

        let pad = 22.0;
        let inner = stage_rect.shrink(pad);

        if !job.failed_passes.is_empty() {
            let err_text: String = job
                .failed_passes
                .iter()
                .map(|(p, e)| format!("{}: {e}", p.short_label()))
                .collect::<Vec<_>>()
                .join("  |  ");
            ui.painter().text(
                Pos2::new(inner.center().x, inner.top() + 8.0),
                egui::Align2::CENTER_TOP,
                err_text,
                FontId::proportional(11.5),
                STATUS_RED,
            );
        }

        match (src_tex, map_tex, self.compare_mode) {
            (Some(src), Some(map), CompareMode::Wipe) => {
                // LIVE DRAGGABLE BEFORE / AFTER WIPE SLIDER!
                let frame_rect = fit_rect_centered(src.size_vec2(), inner);
                let resp = ui.interact(
                    frame_rect,
                    ui.make_persistent_id("obsidian_wipe_stage"),
                    Sense::click_and_drag(),
                );
                if resp.dragged() || resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let frac = ((pos.x - frame_rect.left()) / frame_rect.width().max(1.0))
                            .clamp(0.04, 0.96);
                        self.wipe_fraction = frac;
                    }
                }
                if resp.hovered() || resp.dragged() {
                    ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                }

                let split_x = frame_rect.left() + frame_rect.width() * self.wipe_fraction;
                let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));

                // Left side: Source Photo
                let left_clip = Rect::from_min_max(
                    frame_rect.min,
                    Pos2::new(split_x, frame_rect.bottom()),
                );
                ui.painter()
                    .with_clip_rect(left_clip)
                    .image(src.id(), frame_rect, uv, Color32::WHITE);

                // Right side: Extracted Perception Map
                let right_clip = Rect::from_min_max(
                    Pos2::new(split_x, frame_rect.top()),
                    frame_rect.max,
                );
                ui.painter()
                    .with_clip_rect(right_clip)
                    .image(map.id(), frame_rect, uv, Color32::WHITE);

                // Crisp outer frame border
                ui.painter().rect_stroke(
                    frame_rect,
                    CornerRadius::same(10),
                    Stroke::new(1.2, BORDER_STRONG),
                    StrokeKind::Outside,
                );

                // Glowing Cinema-Blue vertical wipe divider + handle
                ui.painter().line_segment(
                    [
                        Pos2::new(split_x, frame_rect.top()),
                        Pos2::new(split_x, frame_rect.bottom()),
                    ],
                    Stroke::new(2.0, ACCENT_BLUE),
                );
                let handle_center = Pos2::new(split_x, frame_rect.center().y);
                ui.painter().circle_filled(handle_center, 15.0, BG_PANEL);
                ui.painter()
                    .circle_stroke(handle_center, 15.0, Stroke::new(2.0, ACCENT_BLUE));
                ui.painter().text(
                    handle_center,
                    egui::Align2::CENTER_CENTER,
                    "<>",
                    FontId::monospace(10.5),
                    ACCENT_BLUE,
                );

                // Floating corner badges
                paint_stage_badge(
                    ui.painter(),
                    Pos2::new(frame_rect.left() + 12.0, frame_rect.top() + 12.0),
                    "SOURCE PHOTO",
                    TEXT_SECONDARY,
                    BORDER_SUBTLE,
                    false,
                );
                paint_stage_badge(
                    ui.painter(),
                    Pos2::new(frame_rect.right() - 12.0, frame_rect.top() + 12.0),
                    &self.selected_preview_key.to_uppercase(),
                    ACCENT_BLUE,
                    ACCENT_BLUE.gamma_multiply(0.45),
                    true,
                );
            }
            (Some(src), Some(map), CompareMode::Split) => {
                let half_w = ((inner.width() - 14.0) * 0.5).max(120.0);
                let left_box = Rect::from_min_size(inner.min, Vec2::new(half_w, inner.height()));
                let right_box = Rect::from_min_size(
                    Pos2::new(inner.left() + half_w + 14.0, inner.top()),
                    Vec2::new(half_w, inner.height()),
                );
                let lr = fit_rect_centered(src.size_vec2(), left_box);
                let rr = fit_rect_centered(map.size_vec2(), right_box);
                let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
                ui.painter().image(src.id(), lr, uv, Color32::WHITE);
                ui.painter().rect_stroke(
                    lr,
                    CornerRadius::same(8),
                    Stroke::new(1.0, BORDER_STRONG),
                    StrokeKind::Outside,
                );
                paint_stage_badge(
                    ui.painter(),
                    Pos2::new(lr.left() + 10.0, lr.top() + 10.0),
                    "SOURCE PHOTO",
                    TEXT_SECONDARY,
                    BORDER_SUBTLE,
                    false,
                );

                ui.painter().image(map.id(), rr, uv, Color32::WHITE);
                ui.painter().rect_stroke(
                    rr,
                    CornerRadius::same(8),
                    Stroke::new(1.0, ACCENT_BLUE.gamma_multiply(0.45)),
                    StrokeKind::Outside,
                );
                paint_stage_badge(
                    ui.painter(),
                    Pos2::new(rr.left() + 10.0, rr.top() + 10.0),
                    &self.selected_preview_key.to_uppercase(),
                    ACCENT_BLUE,
                    ACCENT_BLUE.gamma_multiply(0.45),
                    false,
                );
            }
            (Some(src), map_opt, _) => {
                let show_tex = map_opt.unwrap_or(src);
                let fr = fit_rect_centered(show_tex.size_vec2(), inner);
                let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
                ui.painter().image(show_tex.id(), fr, uv, Color32::WHITE);
                ui.painter().rect_stroke(
                    fr,
                    CornerRadius::same(10),
                    Stroke::new(1.0, BORDER_STRONG),
                    StrokeKind::Outside,
                );
                let badge = if has_maps {
                    self.selected_preview_key.to_uppercase()
                } else {
                    "SOURCE PHOTO".to_string()
                };
                paint_stage_badge(
                    ui.painter(),
                    Pos2::new(fr.left() + 12.0, fr.top() + 12.0),
                    &badge,
                    if has_maps { ACCENT_BLUE } else { TEXT_SECONDARY },
                    BORDER_SUBTLE,
                    false,
                );
            }
            _ => {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new("Could not decode preview image.").color(STATUS_AMBER),
                    );
                });
            }
        }
    }

    fn render_cloud_batches(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        Frame::new()
            .inner_margin(Margin::same(24))
            .show(ui, |ui| {
                // Row 1: Heading on left, action buttons on right (never collides with subtitle!)
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Persistent Cloud Batches (50% Off)")
                            .size(17.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        if obsidian_ghost_icon_btn(
                            ui,
                            "Sync Cloud",
                            VectorIcon::Cloud,
                            TEXT_SECONDARY,
                            Vec2::new(108.0, 32.0),
                        )
                        .clicked()
                        {
                            self.refresh_batches(ctx, true);
                        }
                        if obsidian_solid_btn(
                            ui,
                            if self.is_refreshing_batches {
                                "Refreshing..."
                            } else {
                                "Refresh Status"
                            },
                            VectorIcon::Refresh,
                            !self.is_refreshing_batches,
                            ACCENT_BLUE,
                            BG_VOID,
                            Vec2::new(128.0, 32.0),
                        )
                        .clicked()
                        {
                            self.refresh_batches(ctx, false);
                        }
                    });
                });
                ui.add_space(4.0);
                // Row 2: Full-width wrapping description below buttons (guaranteed zero overlap)
                ui.label(
                    RichText::new(
                        "Saved in local_data/batch_jobs.json · Safe to close app or shut off PC · Results stored 6 weeks",
                    )
                    .size(12.0)
                    .color(TEXT_MUTED),
                );

                if self.is_submitting_batch && !self.batch_submit_status.is_empty() {
                    ui.add_space(12.0);
                    Frame::new()
                        .fill(BG_PANEL_2)
                        .corner_radius(CornerRadius::same(10))
                        .stroke(Stroke::new(1.0, ACCENT_BLUE.gamma_multiply(0.5)))
                        .inner_margin(Margin::symmetric(14, 10))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.add(egui::Spinner::new().size(14.0).color(ACCENT_BLUE));
                                ui.label(
                                    RichText::new(&self.batch_submit_status)
                                        .size(12.5)
                                        .color(TEXT_PRIMARY),
                                );
                            });
                        });
                }

                ui.add_space(16.0);

                if self.batch_store.jobs.is_empty() {
                    Frame::new()
                        .fill(BG_PANEL)
                        .corner_radius(CornerRadius::same(12))
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                        .inner_margin(Margin::same(32))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new("No Cloud Batch Jobs Submitted Yet")
                                        .size(14.5)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(
                                        "Add a folder of photos on the left and click 'Submit Folder Batch (50% OFF)' in the right Inspector.",
                                    )
                                    .size(12.0)
                                    .color(TEXT_MUTED),
                                );
                            });
                        });
                    return;
                }

                let mut to_download = None;
                let mut to_cancel = None;
                let mut to_remove = None;
                let mut to_open_folder = None;

                ScrollArea::vertical()
                    .id_salt("obsidian_batches_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for job in &self.batch_store.jobs {
                            let ready = job.is_succeeded() && !job.downloaded;
                            let border = if ready {
                                STATUS_GREEN.gamma_multiply(0.45)
                            } else {
                                BORDER_SUBTLE
                            };
                            let state_col = if job.downloaded || ready {
                                STATUS_GREEN
                            } else if job.state.contains("FAILED") {
                                STATUS_RED
                            } else if job.state.contains("CANCELLED")
                                || job.state.contains("EXPIRED")
                            {
                                TEXT_MUTED
                            } else {
                                ACCENT_BLUE
                            };

                            Frame::new()
                                .fill(BG_PANEL)
                                .corner_radius(CornerRadius::same(12))
                                .stroke(Stroke::new(1.0, border))
                                .inner_margin(Margin::same(16))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.vertical(|ui| {
                                            ui.label(
                                                RichText::new(&job.display_name)
                                                    .size(13.5)
                                                    .strong()
                                                    .color(TEXT_PRIMARY),
                                            );
                                            ui.label(
                                                RichText::new(format!(
                                                    "{} · {}/{} done · {} · est. ${:.2}",
                                                    job.batch_name,
                                                    job.succeeded_requests,
                                                    job.total_requests,
                                                    job.resolution.api_str(),
                                                    job.estimated_cost_usd
                                                ))
                                                .font(FontId::monospace(11.0))
                                                .color(TEXT_MUTED),
                                            );
                                        });
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                ui.spacing_mut().item_spacing.x = 8.0;
                                                if let Some(dl) =
                                                    self.downloading_batches.get(&job.batch_name)
                                                {
                                                    ui.label(
                                                        RichText::new(dl)
                                                            .size(11.5)
                                                            .color(ACCENT_BLUE),
                                                    );
                                                    ui.add(
                                                        egui::Spinner::new()
                                                            .size(13.0)
                                                            .color(ACCENT_BLUE),
                                                    );
                                                } else {
                                                    if ready {
                                                        if obsidian_solid_btn(
                                                            ui,
                                                            "Download & Extract",
                                                            VectorIcon::Download,
                                                            true,
                                                            ACCENT_BLUE,
                                                            BG_VOID,
                                                            Vec2::new(152.0, 32.0),
                                                        )
                                                        .clicked()
                                                        {
                                                            to_download = Some(job.clone());
                                                        }
                                                    }
                                                    if job.downloaded {
                                                        if let Some(first) = job.entries.first() {
                                                            let dir = decoders::output_dir_and_stem(
                                                                &first.source_path,
                                                                self.config.output_layout,
                                                            )
                                                            .0;
                                                            if obsidian_ghost_icon_btn(
                                                                ui,
                                                                "Open Folder",
                                                                VectorIcon::Folder,
                                                                TEXT_PRIMARY,
                                                                Vec2::new(112.0, 30.0),
                                                            )
                                                            .clicked()
                                                            {
                                                                to_open_folder = Some(dir);
                                                            }
                                                        }
                                                    }
                                                    if !job.is_terminal() {
                                                        if obsidian_ghost_icon_btn(
                                                            ui,
                                                            "Cancel",
                                                            VectorIcon::Stop,
                                                            STATUS_RED,
                                                            Vec2::new(82.0, 30.0),
                                                        )
                                                        .clicked()
                                                        {
                                                            to_cancel = Some(job.batch_name.clone());
                                                        }
                                                    } else if obsidian_ghost_icon_btn(
                                                        ui,
                                                        "Remove",
                                                        VectorIcon::Close,
                                                        TEXT_MUTED,
                                                        Vec2::new(84.0, 30.0),
                                                    )
                                                    .clicked()
                                                    {
                                                        to_remove = Some(job.batch_name.clone());
                                                    }
                                                    ui.label(
                                                        RichText::new(job.friendly_state())
                                                            .size(12.0)
                                                            .strong()
                                                            .color(state_col),
                                                    );
                                                }
                                            },
                                        );
                                    });
                                    if let Some(ref err) = job.error_message {
                                        ui.add_space(6.0);
                                        ui.label(
                                            RichText::new(format!("Error: {err}"))
                                                .size(11.5)
                                                .color(STATUS_RED),
                                        );
                                    }
                                });
                            ui.add_space(10.0);
                        }
                    });

                if let Some(job) = to_download {
                    self.downloading_batches
                        .insert(job.batch_name.clone(), "Downloading...".to_string());
                    pipeline::spawn_batch_download(
                        job,
                        self.config.clone(),
                        self.tx.clone(),
                        ctx.clone(),
                    );
                }
                if let Some(name) = to_cancel {
                    pipeline::spawn_batch_cancel(
                        self.config.api_key.clone(),
                        name,
                        self.tx.clone(),
                        ctx.clone(),
                    );
                }
                if let Some(name) = to_remove {
                    self.batch_store.remove(&name);
                    self.save_batches();
                }
                if let Some(dir) = to_open_folder {
                    let _ = open::that(&dir);
                }
            });
    }

    fn render_prompts_view(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;
        Frame::new()
            .inner_margin(Margin::same(24))
            .show(ui, |ui| {
                ui.label(
                    RichText::new("Official Nano Banana 3 Visual Perception Prompts")
                        .size(17.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                ui.label(
                    RichText::new(
                        "Leave any override field blank to use Google's calibrated default prompt.",
                    )
                    .size(12.0)
                    .color(TEXT_MUTED),
                );
                ui.add_space(14.0);

                ScrollArea::vertical()
                    .id_salt("obsidian_prompts_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for pass in PerceptionPass::ALL {
                            let official = prompts::default_prompt_for(pass, &self.config);
                            let has_custom =
                                !self.config.custom_prompt_for(pass).trim().is_empty();

                            Frame::new()
                                .fill(BG_PANEL)
                                .corner_radius(CornerRadius::same(11))
                                .stroke(Stroke::new(
                                    1.0,
                                    if has_custom {
                                        ACCENT_BLUE.gamma_multiply(0.5)
                                    } else {
                                        BORDER_SUBTLE
                                    },
                                ))
                                .inner_margin(Margin::same(14))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(pass.display_title())
                                                .size(13.0)
                                                .strong()
                                                .color(TEXT_PRIMARY),
                                        );
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                if has_custom {
                                                    if obsidian_mini_chip(ui, "Reset", false)
                                                        .clicked()
                                                    {
                                                        self.config.custom_prompt_mut(pass).clear();
                                                        changed = true;
                                                    }
                                                    ui.label(
                                                        RichText::new("Custom")
                                                            .size(11.0)
                                                            .strong()
                                                            .color(ACCENT_BLUE),
                                                    );
                                                } else {
                                                    if obsidian_mini_chip(
                                                        ui,
                                                        "Fork Official",
                                                        false,
                                                    )
                                                    .clicked()
                                                    {
                                                        *self.config.custom_prompt_mut(pass) =
                                                            official.clone();
                                                        changed = true;
                                                    }
                                                    ui.label(
                                                        RichText::new("Official")
                                                            .size(11.0)
                                                            .strong()
                                                            .color(STATUS_GREEN),
                                                    );
                                                }
                                            },
                                        );
                                    });
                                    ui.add_space(5.0);
                                    ui.label(
                                        RichText::new(&official)
                                            .size(11.2)
                                            .color(TEXT_MUTED),
                                    );
                                    ui.add_space(7.0);
                                    let field = self.config.custom_prompt_mut(pass);
                                    if ui
                                        .add(
                                            egui::TextEdit::multiline(field)
                                                .desired_rows(2)
                                                .desired_width(f32::INFINITY)
                                                .hint_text("Optional custom override..."),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                });
                            ui.add_space(10.0);
                        }
                    });
            });

        if changed {
            self.save_config();
        }
    }

    fn render_log_view(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        Frame::new()
            .inner_margin(Margin::same(24))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Activity Log")
                            .size(17.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        if obsidian_mini_chip(ui, "Clear", false).clicked() {
                            self.logs.clear();
                        }
                        if obsidian_ghost_icon_btn(
                            ui,
                            "Copy Log",
                            VectorIcon::Copy,
                            TEXT_SECONDARY,
                            Vec2::new(92.0, 28.0),
                        )
                        .clicked()
                        {
                            ctx.copy_text(self.logs.join("\n"));
                            self.set_toast(ctx, "Activity log copied to clipboard.");
                        }
                    });
                });
                ui.add_space(12.0);
                Frame::new()
                    .fill(BG_PANEL)
                    .corner_radius(CornerRadius::same(11))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .inner_margin(Margin::same(14))
                    .show(ui, |ui| {
                        ui.set_min_height(ui.available_height());
                        ScrollArea::vertical()
                            .id_salt("obsidian_log_scroll")
                            .stick_to_bottom(true)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                for line in &self.logs {
                                    let col = if line.contains("ERROR:") || line.contains("failed")
                                    {
                                        STATUS_RED
                                    } else if line.contains("Warning:") {
                                        STATUS_AMBER
                                    } else if line.contains("saved") || line.contains("Extracted") {
                                        STATUS_GREEN
                                    } else if line.contains("Batch") || line.contains("Immediate") {
                                        ACCENT_BLUE
                                    } else {
                                        TEXT_SECONDARY
                                    };
                                    ui.label(
                                        RichText::new(line)
                                            .font(FontId::monospace(11.5))
                                            .color(col),
                                    );
                                }
                            });
                    });
            });
    }

    // -----------------------------------------------------------------------
    // 5. Centered Obsidian Settings Modal
    // -----------------------------------------------------------------------
    fn render_settings_modal(&mut self, ctx: &egui::Context) {
        if !self.show_settings {
            return;
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.show_settings = false;
            return;
        }

        let screen = ctx.screen_rect();
        egui::Area::new(egui::Id::new("obsidian_settings_scrim"))
            .order(egui::Order::Middle)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                let resp = ui.allocate_response(screen.size(), Sense::click());
                ui.painter().rect_filled(
                    screen,
                    0.0,
                    Color32::from_rgba_unmultiplied(4, 5, 8, 195),
                );
                if resp.clicked() {
                    self.show_settings = false;
                }
            });

        let modal_w = (screen.width() - 64.0).clamp(560.0, 760.0);
        egui::Window::new("obsidian_settings_modal")
            .title_bar(false)
            .resizable(false)
            .collapsible(false)
            .order(egui::Order::Foreground)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .min_width(modal_w)
            .max_width(modal_w)
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .corner_radius(CornerRadius::same(16))
                    .stroke(Stroke::new(1.0, BORDER_STRONG))
                    .inner_margin(Margin::same(22))
                    .shadow(egui::epaint::Shadow {
                        offset: [0, 18],
                        blur: 42,
                        spread: 4,
                        color: Color32::from_black_alpha(180),
                    }),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let (ir, _) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::hover());
                    paint_vector_icon(
                        ui.painter(),
                        ir.shrink(1.0),
                        VectorIcon::Settings,
                        ACCENT_BLUE,
                    );
                    ui.label(
                        RichText::new("Studio Configuration")
                            .size(16.5)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        if obsidian_ghost_icon_btn(
                            ui,
                            "Close",
                            VectorIcon::Close,
                            TEXT_MUTED,
                            Vec2::new(78.0, 30.0),
                        )
                        .clicked()
                        {
                            self.show_settings = false;
                        }
                        if obsidian_solid_btn(
                            ui,
                            "Save Settings",
                            VectorIcon::Check,
                            true,
                            ACCENT_BLUE,
                            BG_VOID,
                            Vec2::new(124.0, 30.0),
                        )
                        .clicked()
                        {
                            match self.config.save() {
                                Ok(()) => {
                                    self.set_toast(ctx, "Settings saved to local_data/config.json");
                                    self.show_settings = false;
                                }
                                Err(e) => {
                                    self.set_toast(ctx, format!("Failed saving settings: {e}"));
                                }
                            }
                        }
                    });
                });

                ui.add_space(12.0);
                hairline_h(ui);
                ui.add_space(12.0);

                ui.label(
                    RichText::new("Gemini API Key (Google AI Studio / Pro Plan $10 Monthly Credits)")
                        .size(12.0)
                        .strong()
                        .color(TEXT_SECONDARY),
                );
                ui.add_space(5.0);
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.config.api_key)
                            .password(!self.show_api_key)
                            .hint_text("AIzaSy...")
                            .desired_width(370.0),
                    );
                    if obsidian_mini_chip(
                        ui,
                        if self.show_api_key { "Hide" } else { "Show" },
                        false,
                    )
                    .clicked()
                    {
                        self.show_api_key = !self.show_api_key;
                    }
                    ui.add_enabled_ui(
                        !self.api_test_busy && !self.config.api_key.trim().is_empty(),
                        |ui| {
                            if obsidian_mini_chip(
                                ui,
                                if self.api_test_busy {
                                    "Checking..."
                                } else {
                                    "Test Key"
                                },
                                true,
                            )
                            .clicked()
                            {
                                self.save_config();
                                self.api_test_busy = true;
                                self.api_test_message = None;
                                pipeline::spawn_api_test(
                                    self.config.api_key.clone(),
                                    self.tx.clone(),
                                    ctx.clone(),
                                );
                            }
                        },
                    );
                });

                if let Some((ok, ref msg)) = self.api_test_message {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(msg)
                            .size(11.5)
                            .color(if ok { STATUS_GREEN } else { STATUS_RED }),
                    );
                }

                ui.add_space(12.0);

                ui.columns(2, |cols| {
                    cols[0].label(
                        RichText::new("Model ID")
                            .size(11.5)
                            .strong()
                            .color(TEXT_SECONDARY),
                    );
                    cols[0].add_space(4.0);
                    cols[0].add(
                        egui::TextEdit::singleline(&mut self.config.model)
                            .desired_width(f32::INFINITY),
                    );

                    cols[1].label(
                        RichText::new("Output Folder Layout")
                            .size(11.5)
                            .strong()
                            .color(TEXT_SECONDARY),
                    );
                    cols[1].add_space(4.0);
                    egui::ComboBox::from_id_salt("obs_out_layout")
                        .width(cols[1].available_width())
                        .selected_text(self.config.output_layout.label())
                        .show_ui(&mut cols[1], |ui| {
                            for l in [
                                OutputLayout::SubfolderPerImage,
                                OutputLayout::BesideSource,
                            ] {
                                ui.selectable_value(&mut self.config.output_layout, l, l.label());
                            }
                        });
                });

                ui.add_space(12.0);

                ui.columns(3, |cols| {
                    cols[0].label(
                        RichText::new("Normal Preset")
                            .size(11.5)
                            .strong()
                            .color(TEXT_SECONDARY),
                    );
                    egui::ComboBox::from_id_salt("obs_norm_preset")
                        .width(cols[0].available_width())
                        .selected_text(self.config.normal_preset.label())
                        .show_ui(&mut cols[0], |ui| {
                            for p in NormalPreset::ALL {
                                ui.selectable_value(&mut self.config.normal_preset, p, p.label());
                            }
                        });

                    cols[1].label(
                        RichText::new("Normal Glass / Paint")
                            .size(11.5)
                            .strong()
                            .color(TEXT_SECONDARY),
                    );
                    egui::ComboBox::from_id_salt("obs_norm_glass")
                        .width(cols[1].available_width())
                        .selected_text(self.config.normal_glass_mode.label())
                        .show_ui(&mut cols[1], |ui| {
                            for m in NormalGlassMode::ALL {
                                ui.selectable_value(
                                    &mut self.config.normal_glass_mode,
                                    m,
                                    m.label(),
                                );
                            }
                        });

                    cols[2].label(
                        RichText::new("Depth Range")
                            .size(11.5)
                            .strong()
                            .color(TEXT_SECONDARY),
                    );
                    egui::ComboBox::from_id_salt("obs_depth_preset")
                        .width(cols[2].available_width())
                        .selected_text(self.config.depth_preset.label())
                        .show_ui(&mut cols[2], |ui| {
                            for p in DepthPreset::ALL {
                                ui.selectable_value(&mut self.config.depth_preset, p, p.label());
                            }
                        });
                });

                ui.add_space(14.0);

                Frame::new()
                    .fill(BG_WELL)
                    .corner_radius(CornerRadius::same(10))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.columns(2, |cols| {
                            cols[0].checkbox(
                                &mut self.config.resize_to_source,
                                "Align 1:1 to exact source dimensions",
                            );
                            cols[0].checkbox(
                                &mut self.config.export_opengl_normal,
                                "Export OpenGL +X normal (*_normal_opengl.png)",
                            );
                            cols[0].checkbox(
                                &mut self.config.export_16bit_depth,
                                "Decode 16-bit grayscale depth (*_16bit.png)",
                            );

                            cols[1].checkbox(
                                &mut self.config.invert_16bit_depth_near_white,
                                "16-bit depth: Near = White (Blender style)",
                            );
                            cols[1].checkbox(
                                &mut self.config.export_binary_mask,
                                "Export binary mask (*_mask_bin.png)",
                            );
                            cols[1].checkbox(
                                &mut self.config.export_rgba_cutout,
                                "Export transparent RGBA cutout (*_cutout.png)",
                            );
                        });
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.checkbox(
                                &mut self.config.skip_existing_outputs,
                                "Skip passes whose PNG already exists",
                            );
                            ui.add_space(16.0);
                            ui.label(
                                RichText::new("16-bit Depth Max Clip (m):")
                                    .size(12.0)
                                    .color(TEXT_SECONDARY),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut self.config.depth_clip_max_meters,
                                    2.0..=100.0,
                                )
                                .step_by(1.0),
                            );
                        });
                    });

                ui.add_space(10.0);
                ui.label(
                    RichText::new(format!(
                        "Project-local storage: {}  •  Never writes to C:\\",
                        AppConfig::config_path().display()
                    ))
                    .font(FontId::monospace(10.5))
                    .color(TEXT_MUTED),
                );
            });
    }
}

// ---------------------------------------------------------------------------
// Main eframe::App Update Loop
// ---------------------------------------------------------------------------
impl eframe::App for PerceptionApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker_events(ctx);

        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if !dropped.is_empty() {
            self.add_paths(ctx, dropped);
        }

        self.render_top_bar(ctx);
        self.render_left_bin(ctx);
        self.render_right_inspector(ctx);
        self.render_center_panel(ctx);
        self.render_settings_modal(ctx);
        handle_frameless_resize_borders(ctx);

        // Luminous drag-and-drop overlay
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if hovering {
            let screen = ctx.screen_rect();
            egui::Area::new(egui::Id::new("obsidian_drop_veil"))
                .order(egui::Order::Foreground)
                .fixed_pos(screen.min)
                .show(ctx, |ui| {
                    ui.painter().rect_filled(
                        screen,
                        0.0,
                        Color32::from_rgba_unmultiplied(8, 10, 14, 215),
                    );
                    ui.painter().rect_stroke(
                        screen.shrink(24.0),
                        CornerRadius::same(16),
                        Stroke::new(2.0, ACCENT_BLUE),
                        StrokeKind::Inside,
                    );
                    ui.painter().text(
                        screen.center() - Vec2::new(0.0, 10.0),
                        egui::Align2::CENTER_CENTER,
                        "Drop photos or folders into the darkroom",
                        FontId::proportional(20.0),
                        TEXT_PRIMARY,
                    );
                    ui.painter().text(
                        screen.center() + Vec2::new(0.0, 18.0),
                        egui::Align2::CENTER_CENTER,
                        "Generated *_maps folders are automatically skipped",
                        FontId::proportional(12.5),
                        ACCENT_BLUE,
                    );
                });
        }

        // Bottom-center toast notification
        let now = ctx.input(|i| i.time);
        if let Some((msg, expires_at)) = &self.toast {
            if now < *expires_at {
                egui::Area::new(egui::Id::new("obsidian_toast"))
                    .order(egui::Order::Tooltip)
                    .anchor(egui::Align2::CENTER_BOTTOM, Vec2::new(0.0, -24.0))
                    .show(ctx, |ui| {
                        Frame::new()
                            .fill(BG_PANEL_2)
                            .corner_radius(CornerRadius::same(10))
                            .stroke(Stroke::new(1.0, ACCENT_BLUE.gamma_multiply(0.6)))
                            .inner_margin(Margin::symmetric(16, 9))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let (ir, _) =
                                        ui.allocate_exact_size(Vec2::splat(13.0), Sense::hover());
                                    paint_vector_icon(
                                        ui.painter(),
                                        ir,
                                        VectorIcon::Spark,
                                        ACCENT_BLUE,
                                    );
                                    ui.label(
                                        RichText::new(msg).size(12.0).color(TEXT_PRIMARY),
                                    );
                                });
                            });
                    });
                ctx.request_repaint_after(std::time::Duration::from_millis(120));
            } else {
                self.toast = None;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Obsidian Cinema Custom Widgets & Painter Helpers
// ---------------------------------------------------------------------------

fn hairline_h(ui: &mut egui::Ui) {
    let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter().rect_filled(r, 0.0, BORDER_SUBTLE);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowControl {
    Minimize,
    Maximize,
    Close,
}

fn window_chrome_btn(
    ui: &mut egui::Ui,
    kind: WindowControl,
    is_maximized: bool,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(30.0, 28.0), Sense::click());
    let fill = if resp.hovered() {
        match kind {
            WindowControl::Close => Color32::from_rgb(220, 56, 68),
            _ => Color32::from_rgb(36, 41, 52),
        }
    } else {
        Color32::TRANSPARENT
    };
    let fg = if resp.hovered() {
        Color32::WHITE
    } else {
        TEXT_SECONDARY
    };

    if resp.hovered() {
        ui.painter().rect_filled(rect, CornerRadius::same(6), fill);
    }

    let c = rect.center();
    let stroke = Stroke::new(1.4, fg);
    match kind {
        WindowControl::Minimize => {
            ui.painter().line_segment(
                [Pos2::new(c.x - 5.0, c.y + 1.0), Pos2::new(c.x + 5.0, c.y + 1.0)],
                stroke,
            );
        }
        WindowControl::Maximize => {
            if is_maximized {
                let back = Rect::from_center_size(c + Vec2::new(1.5, -1.5), Vec2::splat(7.5));
                let front = Rect::from_center_size(c + Vec2::new(-1.5, 1.5), Vec2::splat(7.5));
                ui.painter()
                    .rect_stroke(back, CornerRadius::same(1), stroke, StrokeKind::Inside);
                ui.painter()
                    .rect_filled(front, CornerRadius::same(1), if resp.hovered() { fill } else { BG_PANEL });
                ui.painter()
                    .rect_stroke(front, CornerRadius::same(1), stroke, StrokeKind::Inside);
            } else {
                let sq = Rect::from_center_size(c, Vec2::splat(9.0));
                ui.painter()
                    .rect_stroke(sq, CornerRadius::same(1), stroke, StrokeKind::Inside);
            }
        }
        WindowControl::Close => {
            let d = 4.5;
            ui.painter()
                .line_segment([Pos2::new(c.x - d, c.y - d), Pos2::new(c.x + d, c.y + d)], stroke);
            ui.painter()
                .line_segment([Pos2::new(c.x + d, c.y - d), Pos2::new(c.x - d, c.y + d)], stroke);
        }
    }

    resp
}

/// Enables smooth native edge & corner resizing on Windows when OS decorations are disabled.
fn handle_frameless_resize_borders(ctx: &egui::Context) {
    if ctx.input(|i| i.viewport().maximized.unwrap_or(false)) {
        return;
    }
    let Some(pos) = ctx.input(|i| i.pointer.hover_pos()) else {
        return;
    };
    let screen = ctx.screen_rect();
    let margin = 6.0;

    let left = pos.x <= screen.left() + margin;
    let right = pos.x >= screen.right() - margin;
    let top = pos.y <= screen.top() + margin;
    let bottom = pos.y >= screen.bottom() - margin;

    let dir = match (left, right, top, bottom) {
        (true, _, true, _) => Some((egui::ResizeDirection::NorthWest, egui::CursorIcon::ResizeNwSe)),
        (_, true, true, _) => Some((egui::ResizeDirection::NorthEast, egui::CursorIcon::ResizeNeSw)),
        (true, _, _, true) => Some((egui::ResizeDirection::SouthWest, egui::CursorIcon::ResizeNeSw)),
        (_, true, _, true) => Some((egui::ResizeDirection::SouthEast, egui::CursorIcon::ResizeNwSe)),
        (true, _, _, _) => Some((egui::ResizeDirection::West, egui::CursorIcon::ResizeHorizontal)),
        (_, true, _, _) => Some((egui::ResizeDirection::East, egui::CursorIcon::ResizeHorizontal)),
        (_, _, true, _) => Some((egui::ResizeDirection::North, egui::CursorIcon::ResizeVertical)),
        (_, _, _, true) => Some((egui::ResizeDirection::South, egui::CursorIcon::ResizeVertical)),
        _ => None,
    };

    if let Some((resize_dir, cursor)) = dir {
        ctx.set_cursor_icon(cursor);
        if ctx.input(|i| i.pointer.primary_pressed()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::BeginResize(resize_dir));
        }
    }
}

fn paint_subtle_dot_grid(painter: &egui::Painter, rect: Rect) {
    let step = 22.0f32;
    let dot_col = Color32::from_rgba_unmultiplied(255, 255, 255, 11);
    let mut y = rect.top() + 12.0;
    while y < rect.bottom() {
        let mut x = rect.left() + 12.0;
        while x < rect.right() {
            painter.circle_filled(Pos2::new(x, y), 1.0, dot_col);
            x += step;
        }
        y += step;
    }
}

fn fit_rect_centered(content_size: Vec2, bounds: Rect) -> Rect {
    if content_size.x <= 0.0 || content_size.y <= 0.0 {
        return bounds;
    }
    let scale = (bounds.width() / content_size.x)
        .min(bounds.height() / content_size.y)
        .min(1.5);
    let draw = content_size * scale;
    Rect::from_center_size(bounds.center(), draw)
}

fn paint_stage_badge(
    painter: &egui::Painter,
    anchor: Pos2,
    text: &str,
    fg: Color32,
    border: Color32,
    align_right: bool,
) {
    let galley = painter.layout_no_wrap(text.to_string(), FontId::proportional(10.5), fg);
    let size = Vec2::new(galley.size().x + 18.0, 22.0);
    let min = if align_right {
        Pos2::new(anchor.x - size.x, anchor.y)
    } else {
        anchor
    };
    let rect = Rect::from_min_size(min, size);
    painter.rect_filled(
        rect,
        CornerRadius::same(6),
        Color32::from_rgba_unmultiplied(10, 11, 14, 215),
    );
    painter.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    painter.galley(
        Pos2::new(rect.left() + 9.0, rect.center().y - galley.size().y * 0.5),
        galley,
        fg,
    );
}

fn nav_seg_tab(
    ui: &mut egui::Ui,
    label: &str,
    badge: Option<usize>,
    active: bool,
    mut on_click: impl FnMut(),
) {
    let text_col = if active { TEXT_PRIMARY } else { TEXT_SECONDARY };
    let label_galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), FontId::proportional(12.0), text_col);
    let badge_galley = badge.map(|n| {
        ui.painter()
            .layout_no_wrap(n.to_string(), FontId::proportional(10.0), ACCENT_BLUE)
    });

    let pad_x = 12.0;
    let badge_extra = badge_galley
        .as_ref()
        .map(|g| 6.0 + g.size().x + 10.0)
        .unwrap_or(0.0);
    let w = pad_x * 2.0 + label_galley.size().x + badge_extra;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 26.0), Sense::click());

    if active {
        ui.painter()
            .rect_filled(rect, CornerRadius::same(6), BG_PANEL_2);
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(6),
            Stroke::new(1.0, BORDER_STRONG),
            StrokeKind::Inside,
        );
    } else if resp.hovered() {
        ui.painter().rect_filled(
            rect,
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(255, 255, 255, 8),
        );
    }

    ui.painter().galley(
        Pos2::new(
            rect.left() + pad_x,
            rect.center().y - label_galley.size().y * 0.5,
        ),
        label_galley,
        text_col,
    );

    if let Some(bg) = badge_galley {
        let bx = rect.right() - pad_x - bg.size().x - 5.0;
        let brect = Rect::from_center_size(
            Pos2::new(bx + bg.size().x * 0.5, rect.center().y),
            Vec2::new(bg.size().x + 10.0, 16.0),
        );
        ui.painter().rect_filled(
            brect,
            CornerRadius::same(99),
            ACCENT_BLUE.gamma_multiply(0.16),
        );
        ui.painter().galley(
            Pos2::new(brect.center().x - bg.size().x * 0.5, brect.center().y - bg.size().y * 0.5),
            bg,
            ACCENT_BLUE,
        );
    }

    if resp.clicked() {
        on_click();
    }
}

fn api_status_chip(ui: &mut egui::Ui, label: &str, dot_col: Color32) -> egui::Response {
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), FontId::proportional(11.5), TEXT_SECONDARY);
    let w = 10.0 + 7.0 + 6.0 + galley.size().x + 11.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 28.0), Sense::click());
    ui.painter()
        .rect_filled(rect, CornerRadius::same(99), BG_WELL);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(99),
        Stroke::new(1.0, if resp.hovered() { BORDER_STRONG } else { BORDER_SUBTLE }),
        StrokeKind::Inside,
    );
    ui.painter()
        .circle_filled(Pos2::new(rect.left() + 13.5, rect.center().y), 3.3, dot_col);
    ui.painter().galley(
        Pos2::new(rect.left() + 23.0, rect.center().y - galley.size().y * 0.5),
        galley,
        TEXT_SECONDARY,
    );
    resp
}

fn pass_switch_row(ui: &mut egui::Ui, title: &str, desc: &str, value: &mut bool) -> bool {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 46.0), Sense::click());
    let clicked = resp.clicked();
    if clicked {
        *value = !*value;
    }

    let fill = if *value {
        Color32::from_rgba_unmultiplied(94, 180, 255, 16)
    } else if resp.hovered() {
        BG_PANEL_2
    } else {
        BG_WELL
    };
    let border = if *value {
        ACCENT_BLUE.gamma_multiply(0.45)
    } else if resp.hovered() {
        BORDER_STRONG
    } else {
        BORDER_SUBTLE
    };

    ui.painter().rect_filled(rect, CornerRadius::same(9), fill);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(9),
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );

    let title_g = ui.painter().layout_no_wrap(
        title.to_string(),
        FontId::proportional(12.3),
        if *value { TEXT_PRIMARY } else { TEXT_SECONDARY },
    );
    let desc_g = ui
        .painter()
        .layout_no_wrap(desc.to_string(), FontId::proportional(10.5), TEXT_MUTED);
    ui.painter()
        .galley(Pos2::new(rect.left() + 11.0, rect.top() + 8.0), title_g, TEXT_PRIMARY);
    ui.painter()
        .galley(Pos2::new(rect.left() + 11.0, rect.top() + 25.0), desc_g, TEXT_MUTED);

    // Surgical pill switch on right
    let sw_rect = Rect::from_center_size(
        Pos2::new(rect.right() - 26.0, rect.center().y),
        Vec2::new(32.0, 18.0),
    );
    ui.painter().rect_filled(
        sw_rect,
        CornerRadius::same(99),
        if *value {
            ACCENT_BLUE
        } else {
            Color32::from_rgb(38, 42, 52)
        },
    );
    let knob_x = if *value {
        sw_rect.right() - 9.0
    } else {
        sw_rect.left() + 9.0
    };
    ui.painter().circle_filled(
        Pos2::new(knob_x, sw_rect.center().y),
        6.5,
        if *value { BG_VOID } else { TEXT_SECONDARY },
    );

    ui.add_space(6.0);
    clicked
}

fn obsidian_solid_btn(
    ui: &mut egui::Ui,
    label: &str,
    icon: VectorIcon,
    enabled: bool,
    bg: Color32,
    fg: Color32,
    size: Vec2,
) -> egui::Response {
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let fill = if !enabled {
        Color32::from_rgb(34, 38, 48)
    } else if resp.is_pointer_button_down_on() {
        bg.gamma_multiply(0.88)
    } else if resp.hovered() {
        lerp_color32(bg, Color32::WHITE, 0.12)
    } else {
        bg
    };
    let txt_col = if enabled { fg } else { TEXT_MUTED };

    ui.painter().rect_filled(rect, CornerRadius::same(9), fill);

    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), FontId::proportional(12.3), txt_col);
    let icon_sz = 12.0;
    let gap = 6.0;
    let total_w = icon_sz + gap + galley.size().x;
    let sx = rect.center().x - total_w * 0.5;
    let icon_rect = Rect::from_center_size(
        Pos2::new(sx + icon_sz * 0.5, rect.center().y),
        Vec2::splat(icon_sz),
    );
    paint_vector_icon(ui.painter(), icon_rect, icon, txt_col);
    ui.painter().galley(
        Pos2::new(sx + icon_sz + gap, rect.center().y - galley.size().y * 0.5),
        galley,
        txt_col,
    );
    resp
}

fn obsidian_outline_split_btn(
    ui: &mut egui::Ui,
    left_label: &str,
    right_tag: &str,
    tag_col: Color32,
    enabled: bool,
    size: Vec2,
) -> egui::Response {
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let fill = if !enabled {
        BG_WELL
    } else if resp.hovered() {
        ACCENT_BLUE.gamma_multiply(0.11)
    } else {
        BG_PANEL
    };
    let border = if !enabled {
        BORDER_SUBTLE
    } else if resp.hovered() {
        ACCENT_BLUE.gamma_multiply(0.55)
    } else {
        BORDER_STRONG
    };
    ui.painter().rect_filled(rect, CornerRadius::same(9), fill);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(9),
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );

    let lg = ui.painter().layout_no_wrap(
        left_label.to_string(),
        FontId::proportional(12.2),
        if enabled { TEXT_PRIMARY } else { TEXT_MUTED },
    );
    let rg = ui.painter().layout_no_wrap(
        right_tag.to_string(),
        FontId::monospace(10.5),
        if enabled { tag_col } else { TEXT_MUTED },
    );
    ui.painter().galley(
        Pos2::new(rect.left() + 12.0, rect.center().y - lg.size().y * 0.5),
        lg,
        TEXT_PRIMARY,
    );
    ui.painter().galley(
        Pos2::new(
            rect.right() - 12.0 - rg.size().x,
            rect.center().y - rg.size().y * 0.5,
        ),
        rg,
        tag_col,
    );
    resp
}

fn obsidian_ghost_icon_btn(
    ui: &mut egui::Ui,
    label: &str,
    icon: VectorIcon,
    icon_col: Color32,
    size: Vec2,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let fill = if resp.hovered() {
        Color32::from_rgb(30, 34, 44)
    } else {
        BG_PANEL_2
    };
    let border = if resp.hovered() {
        BORDER_STRONG
    } else {
        BORDER_SUBTLE
    };
    ui.painter().rect_filled(rect, CornerRadius::same(8), fill);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(8),
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );

    let txt_col = if resp.hovered() {
        TEXT_PRIMARY
    } else {
        TEXT_SECONDARY
    };
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), FontId::proportional(12.0), txt_col);
    let icon_sz = 12.0;
    let gap = 5.5;
    let total_w = icon_sz + gap + galley.size().x;
    let sx = rect.center().x - total_w * 0.5;
    let ir = Rect::from_center_size(
        Pos2::new(sx + icon_sz * 0.5, rect.center().y),
        Vec2::splat(icon_sz),
    );
    paint_vector_icon(ui.painter(), ir, icon, icon_col);
    ui.painter().galley(
        Pos2::new(sx + icon_sz + gap, rect.center().y - galley.size().y * 0.5),
        galley,
        txt_col,
    );
    resp
}

fn obsidian_seg_btn(
    ui: &mut egui::Ui,
    label: &str,
    active: bool,
    size: Vec2,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let fill = if active {
        ACCENT_BLUE.gamma_multiply(0.16)
    } else if resp.hovered() {
        BG_PANEL_2
    } else {
        BG_WELL
    };
    let border = if active {
        ACCENT_BLUE.gamma_multiply(0.55)
    } else if resp.hovered() {
        BORDER_STRONG
    } else {
        BORDER_SUBTLE
    };
    let col = if active { ACCENT_BLUE } else { TEXT_SECONDARY };
    ui.painter().rect_filled(rect, CornerRadius::same(7), fill);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(7),
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    let g = ui
        .painter()
        .layout_no_wrap(label.to_string(), FontId::proportional(11.5), col);
    ui.painter().galley(
        Pos2::new(rect.center().x - g.size().x * 0.5, rect.center().y - g.size().y * 0.5),
        g,
        col,
    );
    resp
}

fn obsidian_mini_chip(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let btn = egui::Button::new(
        RichText::new(label)
            .size(11.0)
            .color(if active { ACCENT_BLUE } else { TEXT_SECONDARY }),
    )
    .fill(if active {
        ACCENT_BLUE.gamma_multiply(0.14)
    } else {
        BG_PANEL_2
    })
    .stroke(Stroke::new(
        1.0,
        if active {
            ACCENT_BLUE.gamma_multiply(0.5)
        } else {
            BORDER_SUBTLE
        },
    ))
    .corner_radius(CornerRadius::same(6));
    ui.add(btn)
}

fn map_channel_pill(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let btn = egui::Button::new(
        RichText::new(label)
            .size(11.5)
            .strong()
            .color(if active { ACCENT_BLUE } else { TEXT_SECONDARY }),
    )
    .fill(if active {
        ACCENT_BLUE.gamma_multiply(0.14)
    } else {
        Color32::TRANSPARENT
    })
    .stroke(Stroke::new(
        1.0,
        if active {
            ACCENT_BLUE.gamma_multiply(0.5)
        } else {
            BORDER_SUBTLE
        },
    ))
    .corner_radius(CornerRadius::same(99))
    .min_size(Vec2::new(0.0, 25.0));
    ui.add(btn)
}

fn paint_vector_icon(painter: &egui::Painter, rect: Rect, icon: VectorIcon, color: Color32) {
    let stroke = Stroke::new(1.5, color);
    let c = rect.center();
    let w = rect.width();
    let h = rect.height();

    match icon {
        VectorIcon::Play => {
            let pts = vec![
                Pos2::new(rect.left() + w * 0.22, rect.top() + h * 0.14),
                Pos2::new(rect.right() - w * 0.14, c.y),
                Pos2::new(rect.left() + w * 0.22, rect.bottom() - h * 0.14),
            ];
            painter.add(egui::Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        VectorIcon::Stop => {
            painter.rect_filled(rect.shrink(w * 0.18), CornerRadius::same(2), color);
        }
        VectorIcon::Plus => {
            painter.line_segment(
                [
                    Pos2::new(c.x, rect.top() + h * 0.14),
                    Pos2::new(c.x, rect.bottom() - h * 0.14),
                ],
                Stroke::new(1.8, color),
            );
            painter.line_segment(
                [
                    Pos2::new(rect.left() + w * 0.14, c.y),
                    Pos2::new(rect.right() - w * 0.14, c.y),
                ],
                Stroke::new(1.8, color),
            );
        }
        VectorIcon::Folder => {
            let body = Rect::from_min_max(
                Pos2::new(rect.left() + w * 0.08, rect.top() + h * 0.26),
                Pos2::new(rect.right() - w * 0.08, rect.bottom() - h * 0.12),
            );
            let tab = Rect::from_min_max(
                Pos2::new(rect.left() + w * 0.08, rect.top() + h * 0.14),
                Pos2::new(rect.left() + w * 0.48, rect.top() + h * 0.30),
            );
            painter.rect_filled(tab, CornerRadius::same(2), color);
            painter.rect_stroke(body, CornerRadius::same(2), stroke, StrokeKind::Inside);
        }
        VectorIcon::Settings => {
            let r_outer = w * 0.42;
            let r_inner = w * 0.17;
            painter.circle_stroke(c, r_outer * 0.72, stroke);
            painter.circle_filled(c, r_inner, color);
            for i in 0..6 {
                let ang = (i as f32) * std::f32::consts::TAU / 6.0;
                let dir = Vec2::new(ang.cos(), ang.sin());
                painter.line_segment(
                    [c + dir * (r_outer * 0.65), c + dir * r_outer],
                    Stroke::new(1.8, color),
                );
            }
        }
        VectorIcon::Cloud => {
            painter.circle_filled(Pos2::new(c.x - w * 0.18, c.y + h * 0.08), w * 0.22, color);
            painter.circle_filled(Pos2::new(c.x + w * 0.02, c.y - h * 0.06), w * 0.26, color);
            painter.circle_filled(Pos2::new(c.x + w * 0.22, c.y + h * 0.10), w * 0.19, color);
            let base = Rect::from_min_max(
                Pos2::new(c.x - w * 0.26, c.y + h * 0.06),
                Pos2::new(c.x + w * 0.26, c.y + h * 0.29),
            );
            painter.rect_filled(base, CornerRadius::same(2), color);
        }
        VectorIcon::Download => {
            painter.line_segment(
                [
                    Pos2::new(c.x, rect.top() + h * 0.12),
                    Pos2::new(c.x, rect.bottom() - h * 0.32),
                ],
                Stroke::new(1.8, color),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x - w * 0.22, c.y + h * 0.04),
                    Pos2::new(c.x, rect.bottom() - h * 0.28),
                ],
                Stroke::new(1.8, color),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x + w * 0.22, c.y + h * 0.04),
                    Pos2::new(c.x, rect.bottom() - h * 0.28),
                ],
                Stroke::new(1.8, color),
            );
            painter.line_segment(
                [
                    Pos2::new(rect.left() + w * 0.14, rect.bottom() - h * 0.12),
                    Pos2::new(rect.right() - w * 0.14, rect.bottom() - h * 0.12),
                ],
                Stroke::new(1.8, color),
            );
        }
        VectorIcon::Refresh => {
            let r = w * 0.32;
            let segs = 12;
            let mut pts = Vec::with_capacity(segs + 1);
            for i in 0..=segs {
                let ang = -0.5 + (i as f32 / segs as f32) * (std::f32::consts::TAU * 0.78);
                pts.push(Pos2::new(c.x + r * ang.cos(), c.y + r * ang.sin()));
            }
            painter.add(egui::Shape::line(pts, Stroke::new(1.7, color)));
            let tip = Pos2::new(c.x + r * (-0.5f32).cos(), c.y + r * (-0.5f32).sin());
            painter.circle_filled(tip, 2.0, color);
        }
        VectorIcon::Copy => {
            let back = Rect::from_min_max(
                Pos2::new(rect.left() + w * 0.10, rect.top() + h * 0.10),
                Pos2::new(rect.right() - w * 0.26, rect.bottom() - h * 0.26),
            );
            let front = Rect::from_min_max(
                Pos2::new(rect.left() + w * 0.28, rect.top() + h * 0.28),
                Pos2::new(rect.right() - w * 0.08, rect.bottom() - h * 0.08),
            );
            painter.rect_stroke(back, CornerRadius::same(2), stroke, StrokeKind::Inside);
            painter.rect_filled(front, CornerRadius::same(2), BG_WELL);
            painter.rect_stroke(front, CornerRadius::same(2), stroke, StrokeKind::Inside);
        }
        VectorIcon::Check => {
            let p1 = Pos2::new(rect.left() + w * 0.16, c.y + h * 0.04);
            let p2 = Pos2::new(rect.left() + w * 0.42, rect.bottom() - h * 0.20);
            let p3 = Pos2::new(rect.right() - w * 0.14, rect.top() + h * 0.22);
            painter.line_segment([p1, p2], Stroke::new(1.9, color));
            painter.line_segment([p2, p3], Stroke::new(1.9, color));
        }
        VectorIcon::Close => {
            let pad = w * 0.20;
            painter.line_segment(
                [
                    Pos2::new(rect.left() + pad, rect.top() + pad),
                    Pos2::new(rect.right() - pad, rect.bottom() - pad),
                ],
                Stroke::new(1.7, color),
            );
            painter.line_segment(
                [
                    Pos2::new(rect.right() - pad, rect.top() + pad),
                    Pos2::new(rect.left() + pad, rect.bottom() - pad),
                ],
                Stroke::new(1.7, color),
            );
        }
        VectorIcon::Spark => {
            let r = w * 0.46;
            let mid = r * 0.28;
            let pts = vec![
                Pos2::new(c.x, c.y - r),
                Pos2::new(c.x + mid, c.y - mid),
                Pos2::new(c.x + r, c.y),
                Pos2::new(c.x + mid, c.y + mid),
                Pos2::new(c.x, c.y + r),
                Pos2::new(c.x - mid, c.y + mid),
                Pos2::new(c.x - r, c.y),
                Pos2::new(c.x - mid, c.y - mid),
            ];
            painter.add(egui::Shape::convex_polygon(
                vec![pts[0], pts[1], pts[3], pts[4], pts[5], pts[7]],
                color,
                Stroke::NONE,
            ));
            painter.add(egui::Shape::convex_polygon(
                vec![pts[1], pts[2], pts[3], pts[5], pts[6], pts[7]],
                color,
                Stroke::NONE,
            ));
        }
    }
}

fn lerp_color32(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    Color32::from_rgb(
        (a.r() as f32 + (b.r() as f32 - a.r() as f32) * t).round() as u8,
        (a.g() as f32 + (b.g() as f32 - a.g() as f32) * t).round() as u8,
        (a.b() as f32 + (b.b() as f32 - a.b() as f32) * t).round() as u8,
    )
}

fn configure_obsidian_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_VOID;
    visuals.panel_fill = BG_VOID;
    visuals.extreme_bg_color = BG_WELL;
    visuals.faint_bg_color = BG_PANEL;
    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.inactive.bg_fill = BG_PANEL_2;
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(7);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(30, 34, 44);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_BLUE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(7);
    visuals.widgets.active.bg_fill = Color32::from_rgb(36, 42, 54);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_BLUE);
    visuals.widgets.active.corner_radius = CornerRadius::same(7);
    visuals.selection.bg_fill = ACCENT_BLUE.gamma_multiply(0.30);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT_BLUE);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    ctx.set_style(style);
}

fn primary_preview_label(pass: PerceptionPass) -> &'static str {
    match pass {
        PerceptionPass::Normal => "Surface Normal",
        PerceptionPass::DepthFirstSurface => "Depth · 1st Surface",
        PerceptionPass::DepthThroughGlass => "Depth · Through-Glass",
        PerceptionPass::Albedo => "Flat Albedo",
        PerceptionPass::ObjectMask => "Object Mask",
    }
}

fn is_supported_image(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    IMAGE_EXTENSIONS.contains(&lower.as_str())
}

fn collect_images_recursively(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files = Vec::new();
    let mut subdirs = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if name.ends_with("_maps") {
                    continue;
                }
            }
            subdirs.push(path);
        } else if is_supported_image(&path) {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                let is_generated = [
                    "_normal",
                    "_normal_opengl",
                    "_depth_first_rgb",
                    "_depth_first_16bit",
                    "_depth_through_rgb",
                    "_depth_through_16bit",
                    "_albedo",
                    "_mask",
                    "_mask_bin",
                    "_cutout",
                ]
                .iter()
                .any(|sfx| stem.ends_with(sfx));
                if is_generated {
                    continue;
                }
            }
            files.push(path);
        }
    }

    files.sort_by(|a, b| {
        a.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase()
            .cmp(
                &b.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_lowercase(),
            )
    });
    subdirs.sort_by(|a, b| {
        a.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase()
            .cmp(
                &b.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_lowercase(),
            )
    });

    out.extend(files);
    for sub in subdirs {
        collect_images_recursively(&sub, out);
    }
}
