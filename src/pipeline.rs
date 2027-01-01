use crate::batch_store::{BatchItemMapping, PersistedBatchJob};
use crate::config::AppConfig;
use crate::decoders;
use crate::gemini::{BatchJobRemoteStatus, GeminiClient, TokenUsage};
use crate::prompts::{self, PerceptionPass};
use chrono::Local;
use eframe::egui;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;

#[derive(Debug, Clone)]
pub struct ImmediateQueueItem {
    pub job_id: usize,
    pub source_path: PathBuf,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Log(String),
    ApiTestFinished(Result<Vec<String>, String>),

    // Standard / Immediate API events
    ImageStarted {
        job_id: usize,
        total_passes: usize,
    },
    PassProgress {
        job_id: usize,
        pass_index: usize,
        total_passes: usize,
        detail: String,
    },
    PassCompleted {
        job_id: usize,
        pass: PerceptionPass,
        primary_path: PathBuf,
        extra_paths: Vec<(String, PathBuf)>,
        cost_usd: f64,
    },
    PassFailed {
        job_id: usize,
        pass: PerceptionPass,
        error: String,
    },
    ImageFinished {
        job_id: usize,
        succeeded: usize,
        failed: usize,
        total_cost_usd: f64,
    },
    ImmediateRunFinished {
        stopped_early: bool,
    },

    // Batch API events
    BatchSubmitProgress(String),
    BatchSubmitted(Result<PersistedBatchJob, String>),
    BatchRefreshFinished(Result<Vec<BatchJobRemoteStatus>, String>),
    BatchDownloadProgress {
        batch_name: String,
        detail: String,
    },
    BatchDownloaded {
        batch_name: String,
        result: Result<BatchDownloadSummary, String>,
    },
    BatchCancelled {
        batch_name: String,
        result: Result<(), String>,
    },
}

#[derive(Debug, Clone)]
pub struct BatchDownloadSummary {
    pub extracted_count: usize,
    pub failed_count: usize,
    pub total_cost_usd: f64,
    pub saved_files: Vec<(PathBuf, PerceptionPass, PathBuf, Vec<(String, PathBuf)>)>,
}

fn emit(tx: &Sender<WorkerEvent>, ctx: &egui::Context, ev: WorkerEvent) {
    let _ = tx.send(ev);
    ctx.request_repaint();
}

pub fn spawn_api_test(
    api_key: String,
    tx: Sender<WorkerEvent>,
    ctx: egui::Context,
) {
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Runtime::new() {
            Ok(r) => r,
            Err(e) => {
                emit(&tx, &ctx, WorkerEvent::ApiTestFinished(Err(e.to_string())));
                return;
            }
        };
        let res = rt.block_on(async move {
            let client = GeminiClient::new(api_key)?;
            client.list_models().await
        });
        emit(
            &tx,
            &ctx,
            WorkerEvent::ApiTestFinished(res.map_err(|e| format!("{e:#}"))),
        );
    });
}

pub fn spawn_immediate_run(
    items: Vec<ImmediateQueueItem>,
    cfg: AppConfig,
    stop_flag: Arc<AtomicBool>,
    tx: Sender<WorkerEvent>,
    ctx: egui::Context,
) {
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Runtime::new() {
            Ok(r) => r,
            Err(e) => {
                emit(&tx, &ctx, WorkerEvent::Log(format!("Runtime error: {e}")));
                emit(&tx, &ctx, WorkerEvent::ImmediateRunFinished { stopped_early: true });
                return;
            }
        };

        rt.block_on(async move {
            let client = match GeminiClient::new(cfg.api_key.clone()) {
                Ok(c) => c,
                Err(e) => {
                    emit(&tx, &ctx, WorkerEvent::Log(format!("API init error: {e:#}")));
                    emit(&tx, &ctx, WorkerEvent::ImmediateRunFinished { stopped_early: true });
                    return;
                }
            };

            let passes = cfg.enabled_passes();
            if passes.is_empty() {
                emit(&tx, &ctx, WorkerEvent::Log("No perception passes selected.".to_string()));
                emit(&tx, &ctx, WorkerEvent::ImmediateRunFinished { stopped_early: false });
                return;
            }

            let mut stopped_early = false;

            for item in items {
                if stop_flag.load(Ordering::Relaxed) {
                    stopped_early = true;
                    break;
                }

                let name = item
                    .source_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("image")
                    .to_string();

                emit(
                    &tx,
                    &ctx,
                    WorkerEvent::ImageStarted {
                        job_id: item.job_id,
                        total_passes: passes.len(),
                    },
                );

                // Encode source photo once for all passes of this image
                let encoded = match GeminiClient::encode_image_for_api(&item.source_path) {
                    Ok(v) => v,
                    Err(e) => {
                        let msg = format!("Could not read '{name}': {e:#}");
                        emit(&tx, &ctx, WorkerEvent::Log(msg.clone()));
                        for &p in &passes {
                            emit(
                                &tx,
                                &ctx,
                                WorkerEvent::PassFailed {
                                    job_id: item.job_id,
                                    pass: p,
                                    error: msg.clone(),
                                },
                            );
                        }
                        emit(
                            &tx,
                            &ctx,
                            WorkerEvent::ImageFinished {
                                job_id: item.job_id,
                                succeeded: 0,
                                failed: passes.len(),
                                total_cost_usd: 0.0,
                            },
                        );
                        continue;
                    }
                };

                let mut succeeded = 0usize;
                let mut failed = 0usize;
                let mut image_cost = 0.0f64;

                for (idx, &pass) in passes.iter().enumerate() {
                    if stop_flag.load(Ordering::Relaxed) {
                        stopped_early = true;
                        break;
                    }

                    // Skip if output already exists and skip toggle is on
                    let expected_path = decoders::primary_output_path(
                        &item.source_path,
                        pass,
                        cfg.output_layout,
                    );
                    if cfg.skip_existing_outputs && expected_path.is_file() {
                        emit(
                            &tx,
                            &ctx,
                            WorkerEvent::Log(format!(
                                "[{name}] Skipped {} (already exists)",
                                pass.short_label()
                            )),
                        );
                        emit(
                            &tx,
                            &ctx,
                            WorkerEvent::PassCompleted {
                                job_id: item.job_id,
                                pass,
                                primary_path: expected_path,
                                extra_paths: Vec::new(),
                                cost_usd: 0.0,
                            },
                        );
                        succeeded += 1;
                        continue;
                    }

                    emit(
                        &tx,
                        &ctx,
                        WorkerEvent::PassProgress {
                            job_id: item.job_id,
                            pass_index: idx + 1,
                            total_passes: passes.len(),
                            detail: format!(
                                "Generating {} ({}/{}) at {}...",
                                pass.short_label(),
                                idx + 1,
                                passes.len(),
                                cfg.resolution.api_str()
                            ),
                        },
                    );

                    let prompt = prompts::effective_prompt_for(pass, &cfg);
                    match client
                        .run_perception_immediate(
                            &cfg.model,
                            &prompt,
                            &encoded.0,
                            encoded.1,
                            cfg.resolution,
                            cfg.thinking_level,
                        )
                        .await
                    {
                        Ok(resp) => {
                            let cost = resp.usage.estimate_usd(cfg.resolution, false, 1);
                            match decoders::save_pass_outputs(
                                &item.source_path,
                                pass,
                                &resp.image_bytes,
                                &cfg,
                            ) {
                                Ok(saved) => {
                                    image_cost += cost;
                                    succeeded += 1;
                                    emit(
                                        &tx,
                                        &ctx,
                                        WorkerEvent::Log(format!(
                                            "[{name}] {} saved (+{} derived) — est. ${cost:.4}",
                                            pass.short_label(),
                                            saved.extra_paths.len()
                                        )),
                                    );
                                    emit(
                                        &tx,
                                        &ctx,
                                        WorkerEvent::PassCompleted {
                                            job_id: item.job_id,
                                            pass,
                                            primary_path: saved.primary_path,
                                            extra_paths: saved.extra_paths,
                                            cost_usd: cost,
                                        },
                                    );
                                }
                                Err(e) => {
                                    failed += 1;
                                    let msg = format!("Save error ({}): {e:#}", pass.short_label());
                                    emit(&tx, &ctx, WorkerEvent::Log(format!("[{name}] {msg}")));
                                    emit(
                                        &tx,
                                        &ctx,
                                        WorkerEvent::PassFailed {
                                            job_id: item.job_id,
                                            pass,
                                            error: msg,
                                        },
                                    );
                                }
                            }
                        }
                        Err(e) => {
                            failed += 1;
                            let msg = format!("{e:#}");
                            emit(
                                &tx,
                                &ctx,
                                WorkerEvent::Log(format!(
                                    "[{name}] {} failed: {msg}",
                                    pass.short_label()
                                )),
                            );
                            emit(
                                &tx,
                                &ctx,
                                WorkerEvent::PassFailed {
                                    job_id: item.job_id,
                                    pass,
                                    error: msg,
                                },
                            );
                        }
                    }
                }

                emit(
                    &tx,
                    &ctx,
                    WorkerEvent::ImageFinished {
                        job_id: item.job_id,
                        succeeded,
                        failed,
                        total_cost_usd: image_cost,
                    },
                );
            }

            emit(
                &tx,
                &ctx,
                WorkerEvent::ImmediateRunFinished { stopped_early },
            );
        });
    });
}

pub fn spawn_batch_submit(
    source_paths: Vec<PathBuf>,
    cfg: AppConfig,
    tx: Sender<WorkerEvent>,
    ctx: egui::Context,
) {
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Runtime::new() {
            Ok(r) => r,
            Err(e) => {
                emit(&tx, &ctx, WorkerEvent::BatchSubmitted(Err(e.to_string())));
                return;
            }
        };

        let result = rt.block_on(async {
            let client = GeminiClient::new(cfg.api_key.clone())?;
            let passes = cfg.enabled_passes();
            if passes.is_empty() {
                anyhow::bail!("Select at least one perception pass before submitting a batch.");
            }
            if source_paths.is_empty() {
                anyhow::bail!("Add at least one image before submitting a batch.");
            }

            let temp_dir = AppConfig::temp_dir();
            fs::create_dir_all(&temp_dir)?;

            let mut uploaded_file_names = Vec::new();
            let mut entries = Vec::new();
            let mut jsonl_lines = Vec::new();

            for (img_idx, path) in source_paths.iter().enumerate() {
                let file_name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("photo")
                    .to_string();

                emit(
                    &tx,
                    &ctx,
                    WorkerEvent::BatchSubmitProgress(format!(
                        "Uploading source photo {}/{}: {file_name}...",
                        img_idx + 1,
                        source_paths.len()
                    )),
                );

                let (img_bytes, mime) = GeminiClient::encode_image_for_api(path)?;
                let uploaded = client
                    .upload_bytes(img_bytes, mime, &format!("nb3_src_{img_idx}_{file_name}"))
                    .await?;
                uploaded_file_names.push(uploaded.name.clone());

                for &pass in &passes {
                    let key = format!("img_{img_idx:04}__{}", pass.key());
                    let prompt = prompts::effective_prompt_for(pass, &cfg);
                    let line = GeminiClient::build_batch_jsonl_line(
                        &key,
                        &prompt,
                        &uploaded,
                        cfg.resolution,
                        cfg.thinking_level,
                    )?;
                    jsonl_lines.push(line);
                    entries.push(BatchItemMapping {
                        key,
                        source_path: path.clone(),
                        pass,
                    });
                }
            }

            let timestamp = Local::now().format("%Y%m%d_%H%M%S").to_string();
            let jsonl_path = temp_dir.join(format!("batch_{timestamp}.jsonl"));
            let jsonl_content = jsonl_lines.join("\n");
            fs::write(&jsonl_path, &jsonl_content)?;

            emit(
                &tx,
                &ctx,
                WorkerEvent::BatchSubmitProgress(format!(
                    "Uploading batch manifest ({} requests) to Gemini Files API...",
                    entries.len()
                )),
            );

            let uploaded_jsonl = client
                .upload_bytes(
                    jsonl_content.into_bytes(),
                    "application/jsonl",
                    &format!("nb3_batch_{timestamp}.jsonl"),
                )
                .await?;
            uploaded_file_names.push(uploaded_jsonl.name.clone());

            // Clean up local temp JSONL immediately
            let _ = fs::remove_file(&jsonl_path);

            let display_name = format!(
                "NB3 {} ({} imgs x {} maps @ {})",
                Local::now().format("%b %d %H:%M"),
                source_paths.len(),
                passes.len(),
                cfg.resolution.api_str()
            );

            emit(
                &tx,
                &ctx,
                WorkerEvent::BatchSubmitProgress("Submitting Batch API job (50% off)...".to_string()),
            );

            let remote = client
                .create_batch_job(&cfg.model, &uploaded_jsonl.name, &display_name)
                .await?;

            let est_cost = cfg.resolution.batch_usd_per_image() * entries.len() as f64;
            let job = PersistedBatchJob {
                batch_name: remote.name,
                display_name,
                created_at: Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
                model: cfg.model.clone(),
                resolution: cfg.resolution,
                thinking_level: cfg.thinking_level,
                state: remote.state,
                done: remote.done,
                responses_file: remote.responses_file,
                total_requests: if remote.total_requests > 0 {
                    remote.total_requests
                } else {
                    entries.len() as u64
                },
                succeeded_requests: remote.succeeded_requests,
                failed_requests: remote.failed_requests,
                error_message: remote.error_message,
                downloaded: false,
                extracted_count: 0,
                estimated_cost_usd: est_cost,
                uploaded_file_names,
                entries,
            };

            Ok(job)
        });

        emit(
            &tx,
            &ctx,
            WorkerEvent::BatchSubmitted(result.map_err(|e: anyhow::Error| format!("{e:#}"))),
        );
    });
}

pub fn spawn_batch_refresh(
    api_key: String,
    batch_names: Vec<String>,
    include_cloud_list: bool,
    tx: Sender<WorkerEvent>,
    ctx: egui::Context,
) {
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Runtime::new() {
            Ok(r) => r,
            Err(e) => {
                emit(&tx, &ctx, WorkerEvent::BatchRefreshFinished(Err(e.to_string())));
                return;
            }
        };

        let result = rt.block_on(async {
            let client = GeminiClient::new(api_key)?;
            let mut statuses = Vec::new();
            for name in batch_names {
                match client.get_batch_job(&name).await {
                    Ok(st) => statuses.push(st),
                    Err(e) => {
                        emit(
                            &tx,
                            &ctx,
                            WorkerEvent::Log(format!("Could not refresh {name}: {e:#}")),
                        );
                    }
                }
            }
            if include_cloud_list {
                if let Ok(remote_list) = client.list_batch_jobs().await {
                    for st in remote_list {
                        if !statuses.iter().any(|existing| existing.name == st.name) {
                            statuses.push(st);
                        }
                    }
                }
            }
            Ok::<_, anyhow::Error>(statuses)
        });

        emit(
            &tx,
            &ctx,
            WorkerEvent::BatchRefreshFinished(result.map_err(|e| format!("{e:#}"))),
        );
    });
}

pub fn spawn_batch_download(
    job: PersistedBatchJob,
    cfg: AppConfig,
    tx: Sender<WorkerEvent>,
    ctx: egui::Context,
) {
    std::thread::spawn(move || {
        let batch_name = job.batch_name.clone();
        let rt = match tokio::runtime::Runtime::new() {
            Ok(r) => r,
            Err(e) => {
                emit(
                    &tx,
                    &ctx,
                    WorkerEvent::BatchDownloaded {
                        batch_name,
                        result: Err(e.to_string()),
                    },
                );
                return;
            }
        };

        let result = rt.block_on(async {
            let client = GeminiClient::new(cfg.api_key.clone())?;
            let responses_file = match job.responses_file.clone() {
                Some(f) if !f.trim().is_empty() => f,
                _ => {
                    let refreshed = client.get_batch_job(&job.batch_name).await?;
                    refreshed.responses_file.ok_or_else(|| {
                        anyhow::anyhow!(
                            "Batch job {} does not have a responsesFile yet (state: {}).",
                            job.batch_name,
                            refreshed.state
                        )
                    })?
                }
            };

            emit(
                &tx,
                &ctx,
                WorkerEvent::BatchDownloadProgress {
                    batch_name: job.batch_name.clone(),
                    detail: "Downloading batch results from Google Cloud...".to_string(),
                },
            );

            let outputs = client.download_batch_results(&responses_file).await?;

            let mut key_map: HashMap<&str, &BatchItemMapping> = HashMap::new();
            for entry in &job.entries {
                key_map.insert(entry.key.as_str(), entry);
            }

            let mut extracted_count = 0usize;
            let mut failed_count = 0usize;
            let mut total_usage = TokenUsage::default();
            let mut saved_files = Vec::new();

            for (idx, out) in outputs.into_iter().enumerate() {
                total_usage.add(&out.usage);
                if let Some(err) = out.error {
                    failed_count += 1;
                    emit(
                        &tx,
                        &ctx,
                        WorkerEvent::Log(format!("Batch item '{}' failed: {err}", out.key)),
                    );
                    continue;
                }
                let Some(bytes) = out.image_bytes else {
                    failed_count += 1;
                    continue;
                };

                // Look up original mapping by key, or fallback by order index
                let mapping = key_map
                    .get(out.key.as_str())
                    .copied()
                    .or_else(|| job.entries.get(idx));

                if let Some(m) = mapping {
                    emit(
                        &tx,
                        &ctx,
                        WorkerEvent::BatchDownloadProgress {
                            batch_name: job.batch_name.clone(),
                            detail: format!(
                                "Extracting {}/{}: {}...",
                                idx + 1,
                                job.entries.len().max(1),
                                m.pass.short_label()
                            ),
                        },
                    );
                    match decoders::save_pass_outputs(&m.source_path, m.pass, &bytes, &cfg) {
                        Ok(saved) => {
                            extracted_count += 1;
                            saved_files.push((
                                m.source_path.clone(),
                                m.pass,
                                saved.primary_path,
                                saved.extra_paths,
                            ));
                        }
                        Err(e) => {
                            failed_count += 1;
                            emit(
                                &tx,
                                &ctx,
                                WorkerEvent::Log(format!("Failed saving '{}': {e:#}", out.key)),
                            );
                        }
                    }
                } else {
                    // Fallback for recovered remote-only batches without local mapping
                    let fallback_dir = AppConfig::local_data_dir()
                        .join("recovered_batches")
                        .join(job.batch_name.replace('/', "_"));
                    let _ = fs::create_dir_all(&fallback_dir);
                    let fname = if out.key.is_empty() {
                        format!("output_{idx:04}.png")
                    } else {
                        format!("{}.png", out.key.replace(['/', '\\', ':'], "_"))
                    };
                    let p = fallback_dir.join(fname);
                    if fs::write(&p, &bytes).is_ok() {
                        extracted_count += 1;
                    } else {
                        failed_count += 1;
                    }
                }
            }

            // Best-effort cloud cleanup of temporary uploaded inputs
            for f in &job.uploaded_file_names {
                client.delete_file(f).await;
            }

            let total_cost_usd =
                total_usage.estimate_usd(job.resolution, true, extracted_count);

            Ok(BatchDownloadSummary {
                extracted_count,
                failed_count,
                total_cost_usd,
                saved_files,
            })
        });

        emit(
            &tx,
            &ctx,
            WorkerEvent::BatchDownloaded {
                batch_name,
                result: result.map_err(|e: anyhow::Error| format!("{e:#}")),
            },
        );
    });
}

pub fn spawn_batch_cancel(
    api_key: String,
    batch_name: String,
    tx: Sender<WorkerEvent>,
    ctx: egui::Context,
) {
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Runtime::new() {
            Ok(r) => r,
            Err(e) => {
                emit(
                    &tx,
                    &ctx,
                    WorkerEvent::BatchCancelled {
                        batch_name,
                        result: Err(e.to_string()),
                    },
                );
                return;
            }
        };

        let name_clone = batch_name.clone();
        let res = rt.block_on(async move {
            let client = GeminiClient::new(api_key)?;
            client.cancel_batch_job(&name_clone).await
        });

        emit(
            &tx,
            &ctx,
            WorkerEvent::BatchCancelled {
                batch_name,
                result: res.map_err(|e| format!("{e:#}")),
            },
        );
    });
}
