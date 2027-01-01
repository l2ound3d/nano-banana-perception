use crate::config::{ImageResolution, ThinkingLevel};
use anyhow::{Context, Result, anyhow, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use image::ImageFormat;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Cursor;
use std::path::Path;
use std::time::Duration;

const API_BASE: &str = "https://generativelanguage.googleapis.com";
const MAX_API_IMAGE_BYTES: usize = 15 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UploadedFile {
    pub name: String,
    pub uri: String,
    pub mime_type: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub thinking_tokens: u64,
}

impl TokenUsage {
    pub fn add(&mut self, other: &TokenUsage) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.thinking_tokens += other.thinking_tokens;
    }

    /// Estimates USD cost for `gemini-nano-banana-3` based on official rates:
    /// Input: $1.50 / 1M, Thinking: $7.50 / 1M, Output image: $30 / 1M (Standard) or $15 / 1M (Batch).
    pub fn estimate_usd(&self, resolution: ImageResolution, is_batch: bool, image_count: usize) -> f64 {
        let mult = if is_batch { 0.5 } else { 1.0 };
        let input_usd = (self.input_tokens as f64 / 1_000_000.0) * 1.50 * mult;
        let thinking_usd = (self.thinking_tokens as f64 / 1_000_000.0) * 7.50 * mult;
        let image_usd = if self.output_tokens > 0 {
            (self.output_tokens as f64 / 1_000_000.0) * 30.0 * mult
        } else {
            let per_img = if is_batch {
                resolution.batch_usd_per_image()
            } else {
                resolution.standard_usd_per_image()
            };
            per_img * image_count as f64
        };
        input_usd + thinking_usd + image_usd
    }
}

#[derive(Debug, Clone)]
pub struct PerceptionResponse {
    pub image_bytes: Vec<u8>,
    pub usage: TokenUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchJobRemoteStatus {
    pub name: String,
    pub display_name: String,
    pub state: String,
    pub done: bool,
    pub responses_file: Option<String>,
    pub total_requests: u64,
    pub succeeded_requests: u64,
    pub failed_requests: u64,
    pub error_message: Option<String>,
}

#[derive(Debug, Clone)]
pub struct BatchOutputEntry {
    pub key: String,
    pub image_bytes: Option<Vec<u8>>,
    pub usage: TokenUsage,
    pub error: Option<String>,
}

pub struct GeminiClient {
    http: Client,
    api_key: String,
}

impl GeminiClient {
    pub fn new(api_key: String) -> Result<Self> {
        let trimmed = api_key.trim().to_string();
        if trimmed.is_empty() {
            bail!("Gemini API key is empty. Paste your API key in Settings.");
        }
        let http = Client::builder()
            .timeout(Duration::from_secs(600))
            .connect_timeout(Duration::from_secs(30))
            .build()
            .context("Failed to initialize HTTP client")?;
        Ok(Self {
            http,
            api_key: trimmed,
        })
    }

    /// Tests API connectivity and returns available Gemini model IDs.
    pub async fn list_models(&self) -> Result<Vec<String>> {
        let url = format!("{API_BASE}/v1beta/models?pageSize=100");
        let resp = self
            .http
            .get(&url)
            .header("x-goog-api-key", &self.api_key)
            .send()
            .await
            .context("Network error while contacting Gemini API")?;

        let status = resp.status();
        let body: Value = resp
            .json()
            .await
            .context("Invalid JSON while listing Gemini models")?;

        if !status.is_success() {
            bail!("Gemini API error ({status}): {}", extract_api_error(&body));
        }

        let mut models = Vec::new();
        if let Some(arr) = body.get("models").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
                    let short = name.strip_prefix("models/").unwrap_or(name).to_string();
                    if short.contains("gemini") || short.contains("banana") {
                        models.push(short);
                    }
                }
            }
        }
        models.sort();
        Ok(models)
    }

    /// Encodes a local photo into lossless PNG (or high-quality JPEG if > 15 MB) ready for API upload.
    pub fn encode_image_for_api(path: &Path) -> Result<(Vec<u8>, &'static str)> {
        let img = image::open(path)
            .with_context(|| format!("Failed to open image '{}'", path.display()))?;
        let rgb = img.to_rgb8();

        let mut png_buf = Cursor::new(Vec::new());
        rgb.write_to(&mut png_buf, ImageFormat::Png)
            .context("Failed to encode image as PNG")?;
        let png_bytes = png_buf.into_inner();
        if png_bytes.len() <= MAX_API_IMAGE_BYTES {
            return Ok((png_bytes, "image/png"));
        }

        let mut jpg_buf = Cursor::new(Vec::new());
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg_buf, 95);
        enc.encode_image(&rgb)
            .context("Failed to encode large image as JPEG fallback")?;
        Ok((jpg_buf.into_inner(), "image/jpeg"))
    }

    /// Immediate real-time perception request via Google's official Interactions API (`v1beta/interactions`).
    /// Requests lossless `image/png` at the selected resolution (`1K`..`8K`) with configurable `thinking_level`.
    pub async fn run_perception_immediate(
        &self,
        model: &str,
        prompt: &str,
        image_bytes: &[u8],
        image_mime: &str,
        resolution: ImageResolution,
        thinking_level: ThinkingLevel,
    ) -> Result<PerceptionResponse> {
        let img_b64 = BASE64.encode(image_bytes);
        let is_nano_banana_3 = model.contains("nano-banana-3");

        let mut response_format = json!({
            "type": "image",
            "image_size": resolution.api_str()
        });
        if is_nano_banana_3 {
            response_format["mime_type"] = json!("image/png");
        }

        let body = json!({
            "model": model,
            "input": [
                {
                    "type": "text",
                    "text": prompt
                },
                {
                    "type": "image",
                    "data": img_b64,
                    "mime_type": image_mime
                }
            ],
            "response_format": response_format,
            "generation_config": {
                "thinking_level": thinking_level.api_str()
            },
            "store": false
        });

        let url = format!("{API_BASE}/v1beta/interactions");
        let mut last_err = None;

        for attempt in 0..3usize {
            let resp_res = self
                .http
                .post(&url)
                .header("x-goog-api-key", &self.api_key)
                .json(&body)
                .send()
                .await;

            let resp = match resp_res {
                Ok(r) => r,
                Err(e) => {
                    last_err = Some(anyhow!("Network error: {e}"));
                    if attempt < 2 {
                        tokio::time::sleep(Duration::from_secs((attempt as u64 + 1) * 2)).await;
                        continue;
                    }
                    break;
                }
            };

            let status = resp.status();
            let mut json_resp: Value = resp
                .json()
                .await
                .context("Invalid JSON returned from Gemini Interactions API")?;

            if !status.is_success() {
                let err_msg = extract_api_error(&json_resp);
                let retryable = status.as_u16() == 429 || status.is_server_error();
                if retryable && attempt < 2 {
                    last_err = Some(anyhow!("Gemini API ({status}): {err_msg}"));
                    tokio::time::sleep(Duration::from_secs((attempt as u64 + 1) * 3)).await;
                    continue;
                }
                bail!("Gemini API error ({status}): {err_msg}");
            }

            // Handle async/in_progress if the server returns a deferred interaction
            let interaction_id = json_resp
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let mut state = json_resp
                .get("status")
                .and_then(|v| v.as_str())
                .unwrap_or("completed")
                .to_lowercase();

            if matches!(state.as_str(), "in_progress" | "pending" | "queued") {
                if let Some(ref id) = interaction_id {
                    for _ in 0..180 {
                        tokio::time::sleep(Duration::from_secs(3)).await;
                        let poll_url = format!("{API_BASE}/v1beta/interactions/{id}");
                        let poll_resp = self
                            .http
                            .get(&poll_url)
                            .header("x-goog-api-key", &self.api_key)
                            .send()
                            .await
                            .context("Failed polling interaction status")?;
                        let poll_status = poll_resp.status();
                        json_resp = poll_resp
                            .json()
                            .await
                            .context("Invalid JSON while polling interaction")?;
                        if !poll_status.is_success() {
                            bail!(
                                "Gemini poll error ({poll_status}): {}",
                                extract_api_error(&json_resp)
                            );
                        }
                        state = json_resp
                            .get("status")
                            .and_then(|v| v.as_str())
                            .unwrap_or("completed")
                            .to_lowercase();
                        if matches!(state.as_str(), "completed" | "incomplete") {
                            break;
                        }
                        if state == "failed" {
                            bail!("Interaction failed: {}", extract_api_error(&json_resp));
                        }
                        if state == "cancelled" {
                            bail!("Interaction was cancelled.");
                        }
                    }
                    // Best-effort cleanup if stored
                    let _ = self
                        .http
                        .delete(&format!("{API_BASE}/v1beta/interactions/{id}"))
                        .header("x-goog-api-key", &self.api_key)
                        .send()
                        .await;
                }
            }

            let usage = extract_usage(&json_resp);
            let text_note = extract_text_from_interaction(&json_resp);
            let img_b64_out = extract_image_b64_from_interaction(&json_resp).ok_or_else(|| {
                if !text_note.is_empty() {
                    anyhow!("Model returned text instead of an image: {text_note}")
                } else {
                    anyhow!("Gemini response did not contain an output image.")
                }
            })?;

            let decoded = BASE64
                .decode(img_b64_out.trim())
                .context("Failed to base64-decode returned image from Gemini")?;

            return Ok(PerceptionResponse {
                image_bytes: decoded,
                usage,
            });
        }

        Err(last_err.unwrap_or_else(|| anyhow!("Gemini request failed after retries")))
    }

    /// Uploads raw bytes (image or JSONL) via the Gemini Files resumable upload protocol.
    pub async fn upload_bytes(
        &self,
        bytes: Vec<u8>,
        mime_type: &str,
        display_name: &str,
    ) -> Result<UploadedFile> {
        let num_bytes = bytes.len();
        let init_url = format!("{API_BASE}/upload/v1beta/files");
        let init_resp = self
            .http
            .post(&init_url)
            .header("x-goog-api-key", &self.api_key)
            .header("X-Goog-Upload-Protocol", "resumable")
            .header("X-Goog-Upload-Command", "start")
            .header("X-Goog-Upload-Header-Content-Length", num_bytes.to_string())
            .header("X-Goog-Upload-Header-Content-Type", mime_type)
            .json(&json!({
                "file": {
                    "display_name": display_name
                }
            }))
            .send()
            .await
            .context("Failed to initialize Gemini Files resumable upload")?;

        let init_status = init_resp.status();
        let upload_url = init_resp
            .headers()
            .get("x-goog-upload-url")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);

        if !init_status.is_success() {
            let text = init_resp.text().await.unwrap_or_default();
            bail!("Gemini file upload init failed ({init_status}): {text}");
        }

        let upload_url = upload_url
            .ok_or_else(|| anyhow!("Upload init succeeded without x-goog-upload-url header"))?;

        let upload_resp = self
            .http
            .post(&upload_url)
            .header("Content-Length", num_bytes.to_string())
            .header("X-Goog-Upload-Offset", "0")
            .header("X-Goog-Upload-Command", "upload, finalize")
            .body(bytes)
            .send()
            .await
            .context("Failed uploading bytes to Gemini Files API")?;

        let upload_status = upload_resp.status();
        let payload: Value = upload_resp
            .json()
            .await
            .context("Invalid JSON returned after uploading file")?;

        if !upload_status.is_success() {
            bail!(
                "Gemini file upload failed ({upload_status}): {}",
                extract_api_error(&payload)
            );
        }

        let file_obj = payload.get("file").unwrap_or(&payload);
        let name = file_obj
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Uploaded file response missing 'name'"))?
            .to_string();
        let uri = file_obj
            .get("uri")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Uploaded file response missing 'uri'"))?
            .to_string();
        let actual_mime = file_obj
            .get("mimeType")
            .or_else(|| file_obj.get("mime_type"))
            .and_then(|v| v.as_str())
            .unwrap_or(mime_type)
            .to_string();

        // Poll if file is still PROCESSING
        let mut state = file_obj
            .get("state")
            .and_then(|v| v.as_str())
            .unwrap_or("ACTIVE")
            .to_string();
        let mut attempts = 0;
        while state.eq_ignore_ascii_case("PROCESSING") && attempts < 30 {
            tokio::time::sleep(Duration::from_secs(2)).await;
            attempts += 1;
            let poll_url = format!("{API_BASE}/v1beta/{name}");
            if let Ok(r) = self
                .http
                .get(&poll_url)
                .header("x-goog-api-key", &self.api_key)
                .send()
                .await
            {
                if let Ok(v) = r.json::<Value>().await {
                    let f = v.get("file").unwrap_or(&v);
                    state = f
                        .get("state")
                        .and_then(|s| s.as_str())
                        .unwrap_or("ACTIVE")
                        .to_string();
                    if state.eq_ignore_ascii_case("FAILED") {
                        bail!("Gemini Files API reported FAILED for {name}");
                    }
                }
            }
        }

        Ok(UploadedFile {
            name,
            uri,
            mime_type: actual_mime,
        })
    }

    pub async fn delete_file(&self, file_name: &str) {
        let trimmed = file_name.trim();
        if trimmed.is_empty() {
            return;
        }
        let url = format!("{API_BASE}/v1beta/{trimmed}");
        let _ = self
            .http
            .delete(&url)
            .header("x-goog-api-key", &self.api_key)
            .send()
            .await;
    }

    /// Builds a single Gemini Batch API JSONL request line for `gemini-nano-banana-3`.
    pub fn build_batch_jsonl_line(
        key: &str,
        prompt: &str,
        uploaded_image: &UploadedFile,
        resolution: ImageResolution,
        thinking_level: ThinkingLevel,
    ) -> Result<String> {
        let thinking_upper = match thinking_level {
            ThinkingLevel::Minimal => "MINIMAL",
            ThinkingLevel::Medium => "MEDIUM",
            ThinkingLevel::High => "HIGH",
        };
        let line_obj = json!({
            "key": key,
            "request": {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            { "text": prompt },
                            {
                                "fileData": {
                                    "fileUri": uploaded_image.uri,
                                    "mimeType": uploaded_image.mime_type
                                }
                            }
                        ]
                    }
                ],
                "generationConfig": {
                    "responseModalities": ["IMAGE"],
                    "imageConfig": {
                        "imageSize": resolution.api_str()
                    },
                    "thinkingConfig": {
                        "thinkingLevel": thinking_upper
                    }
                }
            }
        });
        Ok(serde_json::to_string(&line_obj)?)
    }

    /// Submits a Gemini Batch API job referencing an uploaded JSONL file (50% discount).
    pub async fn create_batch_job(
        &self,
        model: &str,
        input_jsonl_file_name: &str,
        display_name: &str,
    ) -> Result<BatchJobRemoteStatus> {
        let url = format!("{API_BASE}/v1beta/models/{model}:batchGenerateContent");
        let body = json!({
            "batch": {
                "displayName": display_name,
                "inputConfig": {
                    "fileName": input_jsonl_file_name
                }
            }
        });

        let resp = self
            .http
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .json(&body)
            .send()
            .await
            .context("Failed to create Gemini Batch API job")?;

        let status = resp.status();
        let json_resp: Value = resp
            .json()
            .await
            .context("Invalid JSON returned while creating batch job")?;

        if !status.is_success() {
            bail!(
                "Gemini Batch API error ({status}): {}",
                extract_api_error(&json_resp)
            );
        }

        parse_batch_status(&json_resp)
    }

    /// Polls the current state and output file identifier of a Gemini Batch API job.
    pub async fn get_batch_job(&self, batch_name: &str) -> Result<BatchJobRemoteStatus> {
        let normalized = if batch_name.starts_with("batches/") || batch_name.starts_with("operations/") {
            batch_name.to_string()
        } else {
            format!("batches/{batch_name}")
        };
        let url = format!("{API_BASE}/v1beta/{normalized}");
        let resp = self
            .http
            .get(&url)
            .header("x-goog-api-key", &self.api_key)
            .send()
            .await
            .context("Failed checking Gemini Batch job status")?;

        let status = resp.status();
        let json_resp: Value = resp
            .json()
            .await
            .context("Invalid JSON returned while polling batch job")?;

        if !status.is_success() {
            bail!(
                "Gemini Batch poll error ({status}): {}",
                extract_api_error(&json_resp)
            );
        }

        parse_batch_status(&json_resp)
    }

    /// Lists recent Batch API jobs under this API key (useful for recovery across sessions).
    pub async fn list_batch_jobs(&self) -> Result<Vec<BatchJobRemoteStatus>> {
        let url = format!("{API_BASE}/v1beta/batches?pageSize=50");
        let resp = self
            .http
            .get(&url)
            .header("x-goog-api-key", &self.api_key)
            .send()
            .await
            .context("Failed listing Gemini Batch jobs")?;

        let status = resp.status();
        let json_resp: Value = resp
            .json()
            .await
            .context("Invalid JSON returned while listing batch jobs")?;

        if !status.is_success() {
            bail!(
                "Gemini Batch list error ({status}): {}",
                extract_api_error(&json_resp)
            );
        }

        let mut out = Vec::new();
        let arr = json_resp
            .get("operations")
            .or_else(|| json_resp.get("batches"))
            .and_then(|v| v.as_array());
        if let Some(items) = arr {
            for item in items {
                if let Ok(st) = parse_batch_status(item) {
                    out.push(st);
                }
            }
        }
        Ok(out)
    }

    /// Cancels an active Gemini Batch API job.
    pub async fn cancel_batch_job(&self, batch_name: &str) -> Result<()> {
        let url = format!("{API_BASE}/v1beta/{batch_name}:cancel");
        let resp = self
            .http
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .send()
            .await
            .context("Failed cancelling Gemini Batch job")?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            bail!("Failed to cancel batch ({status}): {text}");
        }
        Ok(())
    }

    /// Downloads the completed batch `responsesFile` JSONL and parses every output image entry.
    pub async fn download_batch_results(&self, responses_file: &str) -> Result<Vec<BatchOutputEntry>> {
        let file_res = if responses_file.starts_with("files/") {
            responses_file.to_string()
        } else {
            format!("files/{responses_file}")
        };
        let url = format!("{API_BASE}/download/v1beta/{file_res}:download?alt=media");
        let resp = self
            .http
            .get(&url)
            .header("x-goog-api-key", &self.api_key)
            .send()
            .await
            .context("Failed downloading Batch API responses file")?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            bail!("Failed downloading batch responses ({status}): {text}");
        }

        let body_text = resp
            .text()
            .await
            .context("Failed reading Batch API responses text")?;

        let mut entries = Vec::new();
        for (idx, line) in body_text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(e) => {
                    entries.push(BatchOutputEntry {
                        key: format!("line_{idx}"),
                        image_bytes: None,
                        usage: TokenUsage::default(),
                        error: Some(format!("Malformed JSONL line: {e}")),
                    });
                    continue;
                }
            };

            let key = val
                .get("key")
                .or_else(|| val.get("custom_id"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            if let Some(err) = val.get("error").or_else(|| val.get("status").filter(|s| s.get("message").is_some())) {
                let msg = extract_api_error(err);
                entries.push(BatchOutputEntry {
                    key,
                    image_bytes: None,
                    usage: TokenUsage::default(),
                    error: Some(msg),
                });
                continue;
            }

            let resp_obj = val.get("response").unwrap_or(&val);
            let usage = extract_usage(resp_obj);
            match extract_image_b64_from_generate_content(resp_obj) {
                Some(b64) => match BASE64.decode(b64.trim()) {
                    Ok(bytes) => entries.push(BatchOutputEntry {
                        key,
                        image_bytes: Some(bytes),
                        usage,
                        error: None,
                    }),
                    Err(e) => entries.push(BatchOutputEntry {
                        key,
                        image_bytes: None,
                        usage,
                        error: Some(format!("Base64 decode failed: {e}")),
                    }),
                },
                None => {
                    let note = extract_text_from_generate_content(resp_obj);
                    let msg = if note.is_empty() {
                        "Batch entry completed without an output image.".to_string()
                    } else {
                        format!("Model returned text instead of image: {note}")
                    };
                    entries.push(BatchOutputEntry {
                        key,
                        image_bytes: None,
                        usage,
                        error: Some(msg),
                    });
                }
            }
        }

        Ok(entries)
    }
}

fn parse_batch_status(v: &Value) -> Result<BatchJobRemoteStatus> {
    let meta = v.get("metadata");
    let resp = v.get("response");

    let name = v
        .get("name")
        .or_else(|| resp.and_then(|r| r.get("name")))
        .and_then(|s| s.as_str())
        .ok_or_else(|| anyhow!("Batch status payload missing 'name'"))?
        .to_string();

    let display_name = meta
        .and_then(|m| m.get("displayName").or_else(|| m.get("display_name")))
        .or_else(|| resp.and_then(|r| r.get("displayName").or_else(|| r.get("display_name"))))
        .or_else(|| v.get("displayName").or_else(|| v.get("display_name")))
        .and_then(|s| s.as_str())
        .unwrap_or(&name)
        .to_string();

    let done = v.get("done").and_then(|b| b.as_bool()).unwrap_or(false);

    let mut state = meta
        .and_then(|m| m.get("state"))
        .or_else(|| resp.and_then(|r| r.get("state")))
        .or_else(|| v.get("state"))
        .and_then(|s| s.as_str())
        .unwrap_or("")
        .to_string();

    if state.is_empty() {
        if v.get("error").is_some() {
            state = "JOB_STATE_FAILED".to_string();
        } else if done {
            state = "JOB_STATE_SUCCEEDED".to_string();
        } else {
            state = "JOB_STATE_PENDING".to_string();
        }
    }

    let responses_file = resp
        .and_then(|r| r.get("output"))
        .and_then(|o| o.get("responsesFile").or_else(|| o.get("responses_file")))
        .or_else(|| {
            meta.and_then(|m| m.get("output"))
                .and_then(|o| o.get("responsesFile").or_else(|| o.get("responses_file")))
        })
        .or_else(|| {
            v.get("output")
                .and_then(|o| o.get("responsesFile").or_else(|| o.get("responses_file")))
        })
        .or_else(|| {
            v.get("dest")
                .and_then(|d| d.get("fileName").or_else(|| d.get("file_name")))
        })
        .and_then(|s| s.as_str())
        .map(str::to_string);

    let stats = meta
        .and_then(|m| m.get("batchStats").or_else(|| m.get("batch_stats")))
        .or_else(|| resp.and_then(|r| r.get("batchStats").or_else(|| r.get("batch_stats"))))
        .or_else(|| v.get("batchStats").or_else(|| v.get("batch_stats")));

    let total_requests = stats
        .and_then(|s| parse_u64_field(s, "requestCount").or_else(|| parse_u64_field(s, "request_count")))
        .unwrap_or(0);
    let succeeded_requests = stats
        .and_then(|s| {
            parse_u64_field(s, "successfulRequestCount")
                .or_else(|| parse_u64_field(s, "successful_request_count"))
        })
        .unwrap_or(0);
    let failed_requests = stats
        .and_then(|s| {
            parse_u64_field(s, "failedRequestCount")
                .or_else(|| parse_u64_field(s, "failed_request_count"))
        })
        .unwrap_or(0);

    let error_message = v
        .get("error")
        .map(extract_api_error);

    Ok(BatchJobRemoteStatus {
        name,
        display_name,
        state,
        done,
        responses_file,
        total_requests,
        succeeded_requests,
        failed_requests,
        error_message,
    })
}

fn parse_u64_field(obj: &Value, key: &str) -> Option<u64> {
    let val = obj.get(key)?;
    val.as_u64()
        .or_else(|| val.as_str().and_then(|s| s.parse::<u64>().ok()))
}

fn extract_api_error(val: &Value) -> String {
    if let Some(msg) = val
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(|m| m.as_str())
    {
        return msg.to_string();
    }
    if let Some(msg) = val.get("message").and_then(|m| m.as_str()) {
        return msg.to_string();
    }
    val.to_string()
}

fn extract_usage(val: &Value) -> TokenUsage {
    let u = val
        .get("usage")
        .or_else(|| val.get("usageMetadata"))
        .or_else(|| val.get("usage_metadata"));
    let Some(u) = u else {
        return TokenUsage::default();
    };
    let input = parse_u64_field(u, "total_input_tokens")
        .or_else(|| parse_u64_field(u, "promptTokenCount"))
        .or_else(|| parse_u64_field(u, "input_tokens"))
        .unwrap_or(0);
    let output = parse_u64_field(u, "total_output_tokens")
        .or_else(|| parse_u64_field(u, "candidatesTokenCount"))
        .or_else(|| parse_u64_field(u, "output_tokens"))
        .unwrap_or(0);
    let thinking = parse_u64_field(u, "total_thought_tokens")
        .or_else(|| parse_u64_field(u, "thoughtsTokenCount"))
        .or_else(|| parse_u64_field(u, "thinking_tokens"))
        .unwrap_or(0);
    TokenUsage {
        input_tokens: input,
        output_tokens: output,
        thinking_tokens: thinking,
    }
}

fn extract_image_b64_from_interaction(val: &Value) -> Option<String> {
    // 1. Direct `output_image.data`
    if let Some(data) = val
        .get("output_image")
        .and_then(|o| o.get("data"))
        .and_then(|s| s.as_str())
    {
        if !data.is_empty() {
            return Some(data.to_string());
        }
    }

    // 2. `outputs` array: either direct image item or nested `content` array
    if let Some(outputs) = val.get("outputs").and_then(|v| v.as_array()) {
        for out in outputs {
            if out.get("type").and_then(|t| t.as_str()) == Some("image") {
                if let Some(data) = out.get("data").and_then(|s| s.as_str()) {
                    if !data.is_empty() {
                        return Some(data.to_string());
                    }
                }
            }
            if let Some(content) = out.get("content").and_then(|c| c.as_array()) {
                for item in content {
                    if item.get("type").and_then(|t| t.as_str()) == Some("image") {
                        if let Some(data) = item.get("data").and_then(|s| s.as_str()) {
                            if !data.is_empty() {
                                return Some(data.to_string());
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Fallback: generateContent-style candidates
    extract_image_b64_from_generate_content(val)
}

fn extract_text_from_interaction(val: &Value) -> String {
    if let Some(t) = val.get("output_text").and_then(|v| v.as_str()) {
        if !t.trim().is_empty() {
            return t.trim().to_string();
        }
    }
    let mut parts = Vec::new();
    if let Some(outputs) = val.get("outputs").and_then(|v| v.as_array()) {
        for out in outputs {
            if out.get("type").and_then(|t| t.as_str()) == Some("text") {
                if let Some(t) = out.get("text").and_then(|s| s.as_str()) {
                    parts.push(t.trim().to_string());
                }
            }
            if let Some(content) = out.get("content").and_then(|c| c.as_array()) {
                for item in content {
                    if item.get("type").and_then(|t| t.as_str()) == Some("text") {
                        if let Some(t) = item.get("text").and_then(|s| s.as_str()) {
                            parts.push(t.trim().to_string());
                        }
                    }
                }
            }
        }
    }
    parts.join(" ")
}

fn extract_image_b64_from_generate_content(val: &Value) -> Option<String> {
    let candidates = val.get("candidates").and_then(|v| v.as_array())?;
    for cand in candidates {
        let Some(parts) = cand
            .get("content")
            .and_then(|c| c.get("parts"))
            .and_then(|p| p.as_array())
        else {
            continue;
        };
        for part in parts {
            let inline = part.get("inlineData").or_else(|| part.get("inline_data"));
            if let Some(inline) = inline {
                if let Some(data) = inline.get("data").and_then(|s| s.as_str()) {
                    if !data.is_empty() {
                        return Some(data.to_string());
                    }
                }
            }
        }
    }
    None
}

fn extract_text_from_generate_content(val: &Value) -> String {
    let mut texts = Vec::new();
    if let Some(candidates) = val.get("candidates").and_then(|v| v.as_array()) {
        for cand in candidates {
            if let Some(parts) = cand
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(|p| p.as_array())
            {
                for part in parts {
                    if let Some(t) = part.get("text").and_then(|s| s.as_str()) {
                        if !t.trim().is_empty() {
                            texts.push(t.trim().to_string());
                        }
                    }
                }
            }
        }
    }
    texts.join(" ")
}
