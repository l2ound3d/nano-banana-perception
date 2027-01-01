use crate::config::{AppConfig, ImageResolution, ThinkingLevel};
use crate::gemini::BatchJobRemoteStatus;
use crate::prompts::PerceptionPass;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchItemMapping {
    pub key: String,
    pub source_path: PathBuf,
    pub pass: PerceptionPass,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedBatchJob {
    pub batch_name: String,
    pub display_name: String,
    pub created_at: String,
    pub model: String,
    pub resolution: ImageResolution,
    pub thinking_level: ThinkingLevel,
    pub state: String,
    pub done: bool,
    pub responses_file: Option<String>,
    pub total_requests: u64,
    pub succeeded_requests: u64,
    pub failed_requests: u64,
    pub error_message: Option<String>,
    pub downloaded: bool,
    pub extracted_count: usize,
    pub estimated_cost_usd: f64,
    #[serde(default)]
    pub uploaded_file_names: Vec<String>,
    #[serde(default)]
    pub entries: Vec<BatchItemMapping>,
}

impl PersistedBatchJob {
    pub fn apply_remote_status(&mut self, remote: &BatchJobRemoteStatus) {
        self.state = remote.state.clone();
        self.done = remote.done;
        if remote.responses_file.is_some() {
            self.responses_file = remote.responses_file.clone();
        }
        if remote.total_requests > 0 {
            self.total_requests = remote.total_requests;
        }
        self.succeeded_requests = remote.succeeded_requests;
        self.failed_requests = remote.failed_requests;
        self.error_message = remote.error_message.clone();
    }

    pub fn is_succeeded(&self) -> bool {
        self.state.eq_ignore_ascii_case("JOB_STATE_SUCCEEDED")
            || (self.done && self.responses_file.is_some() && self.error_message.is_none())
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self.state.as_str(),
            "JOB_STATE_SUCCEEDED"
                | "JOB_STATE_FAILED"
                | "JOB_STATE_CANCELLED"
                | "JOB_STATE_EXPIRED"
        ) || self.done
    }

    pub fn friendly_state(&self) -> &'static str {
        if self.downloaded {
            return "Extracted";
        }
        match self.state.as_str() {
            "JOB_STATE_SUCCEEDED" => "Ready to Download",
            "JOB_STATE_RUNNING" => "Processing in Cloud",
            "JOB_STATE_PENDING" | "JOB_STATE_QUEUED" => "Queued in Cloud",
            "JOB_STATE_FAILED" => "Failed",
            "JOB_STATE_CANCELLED" => "Cancelled",
            "JOB_STATE_EXPIRED" => "Expired",
            _ if self.done => "Completed",
            _ => "Pending",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchStore {
    pub jobs: Vec<PersistedBatchJob>,
}

impl BatchStore {
    pub fn load() -> Self {
        let path = AppConfig::batch_store_path();
        match fs::read_to_string(&path) {
            Ok(contents) => serde_json::from_str(&contents).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) -> Result<()> {
        let path = AppConfig::batch_store_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json)?;
        Ok(())
    }

    pub fn upsert(&mut self, job: PersistedBatchJob) {
        if let Some(existing) = self
            .jobs
            .iter_mut()
            .find(|j| j.batch_name == job.batch_name)
        {
            *existing = job;
        } else {
            self.jobs.insert(0, job);
        }
    }

    pub fn remove(&mut self, batch_name: &str) {
        self.jobs.retain(|j| j.batch_name != batch_name);
    }

    pub fn active_count(&self) -> usize {
        self.jobs
            .iter()
            .filter(|j| !j.downloaded && !matches!(j.state.as_str(), "JOB_STATE_FAILED" | "JOB_STATE_CANCELLED" | "JOB_STATE_EXPIRED"))
            .count()
    }
}
