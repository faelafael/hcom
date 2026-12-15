//! Cline transcript parser (JSONL).
//!
//! Cline sessions are driven headless by the cline worker; transcripts, when
//! present, are JSONL with user/assistant text records. Unknown record shapes
//! are skipped, so an unrecognized file yields an empty transcript instead of
//! an error.

use std::path::Path;

use serde_json::Value;

use super::shared::{Exchange, Transcript, read_file_lossy};

pub(crate) fn parse_cline_jsonl_with_usage(
    path: &Path,
    _detailed: bool,
) -> Result<Transcript, String> {
    let content = read_file_lossy(path)?;
    let mut exchanges: Vec<Exchange> = Vec::new();
    let mut current_user = String::new();
    let mut current_assistant = String::new();

    macro_rules! flush {
        () => {
            if !current_user.trim().is_empty() || !current_assistant.trim().is_empty() {
                let position = exchanges.len() + 1;
                exchanges.push(Exchange {
                    usage: None,
                    position,
                    user: std::mem::take(&mut current_user),
                    action: current_assistant.clone(),
                    final_text: std::mem::take(&mut current_assistant),
                    files: Vec::new(),
                    timestamp: String::new(),
                    tools: Vec::new(),
                    edits: Vec::new(),
                    errors: Vec::new(),
                    ended_on_error: false,
                });
            }
        };
    }

    for line in content.lines() {
        let Ok(value) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let kind = value
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let text = value
            .get("text")
            .or_else(|| value.get("content"))
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        match kind {
            "user" | "user_message" => {
                flush!();
                current_user.push_str(text);
            }
            "assistant" | "agent_message" | "run_result" => {
                current_assistant.clear();
                current_assistant.push_str(text);
            }
            _ => {}
        }
    }
    flush!();

    Ok(Transcript {
        exchanges,
        usage: None,
    })
}
