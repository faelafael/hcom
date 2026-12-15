//! Cline headless worker.
//!
//! Cline runs without a TUI: one `cline` execution per message, with the
//! prompt as a positional argument. The worker lives inside `hcom listen`
//! for a Cline agent: it takes unread batches one message at a time, runs
//! Cline headless, and sends the reply back to the original sender.
//!
//! Session handling: the session id is stored per agent name in the kv
//! table. Before a run we snapshot `cline history --json`; after the run we
//! take the newest session for the agent's working directory. Resuming uses
//! `--id <session-id>`. Cline 3.0.76 fails every `--id --json` resume with
//! "JSON output mode requires a prompt argument or piped stdin"; only that
//! exact error falls back to a fresh session with the recent exchange baked
//! into the prompt. Other errors do not fall back.

use std::path::Path;
use std::process::{Command, Stdio};

use crate::db::HcomDb;
use crate::shared::identity::{SenderIdentity, SenderKind};

const DEFAULT_MODEL: &str = "cline-free/nemotron-3.5-super-vl";
const DEFAULT_THINKING: &str = "high";
const MAX_CONTEXT_CHARS: usize = 12_000;
const RESUME_DEFECT_MARKER: &str = "JSON output mode requires a prompt argument";

pub(crate) static PER_RUN: crate::hooks::runtime::PerRunAdapter =
    crate::hooks::runtime::PerRunAdapter {
        prepare: |ctx| {
            Ok(crate::hooks::runtime::RuntimeInjection {
                args: ctx.args.clone(),
                env: Vec::new(),
            })
        },
        cleanup_legacy: |_| Ok(()),
        ensure_permissions: None,
        managed_value_flags: &[],
        strip_legacy_args: None,
    };

/// True when instance data belongs to a Cline agent.
pub(crate) fn is_cline_data(instance_data: &serde_json::Value) -> bool {
    instance_data.get("tool").and_then(|v| v.as_str()) == Some("cline")
}

fn session_key(name: &str) -> String {
    format!("cline:{name}:session")
}
fn context_key(name: &str) -> String {
    format!("cline:{name}:context")
}
fn model_key(name: &str) -> String {
    format!("cline:{name}:model")
}
fn thinking_key(name: &str) -> String {
    format!("cline:{name}:thinking")
}

/// Persist launch-time `--model` / `--thinking` overrides for one agent.
pub(crate) fn store_launch_options(
    db: &HcomDb,
    name: &str,
    model: Option<&str>,
    thinking: Option<&str>,
) {
    if let Some(m) = model {
        let _ = db.kv_set(&model_key(name), Some(m));
    }
    if let Some(t) = thinking {
        let _ = db.kv_set(&thinking_key(name), Some(t));
    }
}

fn load_option(db: &HcomDb, key: &str, default: &str) -> String {
    db.kv_get(key)
        .ok()
        .flatten()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| default.to_string())
}

/// Parse the last `run_result` line of Cline `--json` output.
fn parse_run_result(output: &str) -> Option<String> {
    let mut text: Option<String> = None;
    for line in output.lines() {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if value.get("type").and_then(|v| v.as_str()) == Some("run_result") {
            if let Some(t) = value.get("text").and_then(|v| v.as_str()) {
                text = Some(t.to_string());
            }
        }
    }
    text
}

/// Snapshot session ids from `cline history --json`, newest first.
fn history_session_ids(cwd: &Path) -> Vec<String> {
    let output = Command::new("cline")
        .args(["history", "--json", "--limit", "20"])
        .current_dir(cwd)
        .stdin(Stdio::null())
        .output();
    let Ok(output) = output else {
        return Vec::new();
    };
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&output.stdout) else {
        return Vec::new();
    };
    let Some(items) = value.as_array() else {
        return Vec::new();
    };
    let cwd_str = cwd.to_string_lossy();
    items
        .iter()
        .filter(|item| item.get("cwd").and_then(|v| v.as_str()) == Some(cwd_str.as_ref()))
        .filter_map(|item| item.get("sessionId").and_then(|v| v.as_str()).map(str::to_string))
        .collect()
}

/// First id in `after` that is not in `before` (history is newest first).
fn new_session_id(before: &[String], after: &[String]) -> Option<String> {
    after.iter().find(|id| !before.contains(*id)).cloned()
}

fn trim_context(context: &str) -> String {
    if context.chars().count() <= MAX_CONTEXT_CHARS {
        return context.to_string();
    }
    let mut kept = String::new();
    for line in context.lines().rev() {
        if kept.chars().count() + line.chars().count() + 1 > MAX_CONTEXT_CHARS {
            break;
        }
        if !kept.is_empty() {
            kept.push('\n');
        }
        kept.push_str(line);
    }
    let mut lines: Vec<&str> = kept.lines().collect();
    lines.reverse();
    lines.join("\n")
}

/// Build the prompt with the bounded recent exchange prepended.
fn build_prompt(context: &str, message: &str) -> String {
    let trimmed = trim_context(context);
    if trimmed.is_empty() {
        message.to_string()
    } else {
        format!("Earlier exchange (context only):\n{trimmed}\n\nNew message:\n{message}")
    }
}

struct RunOutcome {
    text: Option<String>,
    error_text: String,
}

fn run_cline(cwd: &Path, model: &str, thinking: &str, session_id: Option<&str>, prompt: &str) -> RunOutcome {
    let mut command = Command::new("cline");
    command
        .current_dir(cwd)
        .stdin(Stdio::null())
        .args(["--json", "--auto-approve", "false", "-m", model, "--thinking", thinking]);
    if let Some(id) = session_id {
        command.args(["--id", id]);
    }
    command.arg(prompt);
    match command.output() {
        Ok(output) => RunOutcome {
            text: parse_run_result(&String::from_utf8_lossy(&output.stdout)),
            error_text: String::from_utf8_lossy(&output.stderr).to_string(),
        },
        Err(e) => RunOutcome {
            text: None,
            error_text: e.to_string(),
        },
    }
}

/// Process the first message of a batch. Returns true when a reply was sent
/// and the caller may advance the cursor past the whole batch (the normal
/// `InlineBatch::emit` path prints the messages and advances).
///
/// On failure the message stays unread: the caller must not advance.
pub(crate) fn process_first_message(
    db: &HcomDb,
    instance_name: &str,
    batch: &[crate::db::Message],
) -> bool {
    let Some(msg) = batch.first() else {
        return false;
    };
    let sender = msg.from.trim();
    if sender.is_empty() || sender == instance_name {
        eprintln!("cline worker: no usable sender for message; leaving unread");
        return false;
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| Path::new(".").to_path_buf());
    let model = load_option(db, &model_key(instance_name), DEFAULT_MODEL);
    let thinking = load_option(db, &thinking_key(instance_name), DEFAULT_THINKING);
    let context = db
        .kv_get(&context_key(instance_name))
        .ok()
        .flatten()
        .unwrap_or_default();
    let saved_session = db
        .kv_get(&session_key(instance_name))
        .ok()
        .flatten()
        .filter(|v| !v.trim().is_empty());

    let before = history_session_ids(&cwd);
    let prompt = build_prompt(&context, &msg.text);

    let mut outcome = run_cline(&cwd, &model, &thinking, saved_session.as_deref(), &prompt);
    let mut fell_back = false;
    if outcome.text.is_none()
        && saved_session.is_some()
        && outcome.error_text.contains(RESUME_DEFECT_MARKER)
    {
        // Known Cline 3.0.76 defect: --id --json resume always fails.
        // Fall back to a fresh session; context above keeps continuity.
        outcome = run_cline(&cwd, &model, &thinking, None, &prompt);
        fell_back = true;
    }
    let Some(reply) = outcome.text.filter(|t| !t.trim().is_empty()) else {
        eprintln!(
            "cline worker: cline run failed for {instance_name}: {}",
            outcome.error_text.lines().next().unwrap_or("no output")
        );
        return false;
    };

    let after = history_session_ids(&cwd);
    let fresh = new_session_id(&before, &after);
    let next_session = fresh.or(saved_session.clone());
    if let Some(id) = &next_session {
        let _ = db.kv_set(&session_key(instance_name), Some(id));
    }
    if fell_back {
        eprintln!("cline worker: resume failed on cline 3.0.76; used fresh session {next_session:?}");
    }

    let identity = SenderIdentity {
        kind: SenderKind::Instance,
        name: instance_name.to_string(),
        instance_data: None,
        session_id: None,
    };
    let targets = [sender.to_string()];
    match crate::commands::send::send_message(db, &identity, &reply, None, Some(&targets)) {
        Ok(_) => {
            let exchange = format!("User: {}\nCline: {}", msg.text, reply);
            let joined = if context.is_empty() {
                exchange
            } else {
                format!("{context}\n{exchange}")
            };
            let _ = db.kv_set(&context_key(instance_name), Some(&trim_context(&joined)));
            true
        }
        Err(e) => {
            eprintln!("cline worker: reply send failed: {e}");
            false
        }
    }
}

/// Last value of a `--flag value` or `--flag=value` in launch extras.
pub(crate) fn flag_value(flags: &[String], names: &[&str]) -> Option<String> {
    let mut found: Option<String> = None;
    let mut i = 0;
    while i < flags.len() {
        let flag = &flags[i];
        if names.contains(&flag.as_str()) {
            if i + 1 < flags.len() {
                found = Some(flags[i + 1].clone());
                i += 2;
                continue;
            }
        }
        for name in names {
            if let Some(rest) = flag.strip_prefix(&format!("{name}=")) {
                found = Some(rest.to_string());
            }
        }
        i += 1;
    }
    found
}

/// Register N Cline agents (no TUI) and spawn one detached worker per agent.
pub(crate) fn register_and_start_workers(
    db: &HcomDb,
    count: usize,
    tag: Option<&str>,
    model: Option<&str>,
    thinking: Option<&str>,
) -> Result<Vec<String>, anyhow::Error> {
    use anyhow::Context;
    let mut names = Vec::new();
    for _ in 0..count {
        let base = crate::instance_names::generate_unique_name(db)?;
        let name = match tag {
            Some(t) if !t.is_empty() => format!("{t}-{base}"),
            _ => base,
        };
        crate::instance_binding::initialize_instance_in_position_file(
            db,
            &name,
            None,
            None,
            None,
            None,
            None,
            Some("cline"),
            true,
            tag,
            None,
            None,
            None,
            None,
        );
        store_launch_options(db, &name, model, thinking);
        let exe = std::env::current_exe().context("Could not locate the invoked binary")?;
        std::process::Command::new(exe)
            .args(["listen", "--name", &name, "--timeout", "86400"])
            .env("HCOM_TOOL", "cline")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .with_context(|| format!("could not start cline worker for {name}"))?;
        names.push(name);
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_last_run_result() {
        let out = "{\"type\":\"run_result\",\"text\":\"first\"}\n{\"type\":\"run_result\",\"text\":\"second\"}\n";
        assert_eq!(parse_run_result(out).as_deref(), Some("second"));
    }

    #[test]
    fn build_prompt_without_context_is_message() {
        assert_eq!(build_prompt("", "hello"), "hello");
    }

    #[test]
    fn build_prompt_with_context_prepends() {
        let p = build_prompt("User: a\nCline: b", "c");
        assert!(p.contains("User: a"));
        assert!(p.ends_with("New message:\nc"));
    }

    #[test]
    fn trim_context_caps_chars() {
        let big = "x".repeat(50_000);
        assert!(trim_context(&big).chars().count() <= MAX_CONTEXT_CHARS);
    }

    #[test]
    fn new_id_detected() {
        let before = vec!["a".to_string()];
        let after = vec!["b".to_string(), "a".to_string()];
        assert_eq!(new_session_id(&before, &after).as_deref(), Some("b"));
    }
}
