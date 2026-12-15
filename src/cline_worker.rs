//! Cline headless worker.
//!
//! Cline runs without a TUI: one `cline` execution per message, with the
//! prompt as a positional argument. The worker lives inside `hcom listen`
//! for a Cline agent: it takes unread batches one message at a time, runs
//! Cline headless, and sends the reply back to the original sender.
//!
//! Section 8 design (no `--id --json` resume, no baked history):
//! - Mode A (normal message): a fresh Cline session with the message only.
//!   The new session id is appended to the per-agent list in kv
//!   `cline:<name>:sessions` (newest first, at most 5 kept). That list is
//!   the source for the mode B listing.
//! - Mode B (`hcom r <name>` only): a fresh Cline session whose prompt is
//!   the session list (id + date, title when present), one instruction in
//!   Portuguese telling the agent to revisit those sessions first, then the
//!   new message. Revisiting works without a TUI: `cline history export
//!   <id>` writes an HTML file, and the session files under
//!   `~/.cline/data/sessions/<id>/` hold the raw messages. The resume run
//!   uses `-y` so the agent can run those reads; without tool approval a
//!   headless revisit aborts.
//!
//! Session ids are found by snapshotting `cline history --json` before and
//! after a run, filtered by the agent's working directory.
//!
//! Section 9 (worker reliability): a failed reply send is logged as
//! `reply failed` and the worker keeps listening; only repeated Cline
//! execution failures stop it, after `MAX_CONSECUTIVE_RUN_FAILURES` in a row.
//! Workers run under a tmux supervisor session (one per agent) that
//! restarts `hcom listen` when it exits; without tmux, spawn is the fallback.
//!
//! Section 10: a failed reply send is retried (send only, never the Cline
//! run) up to `REPLY_SEND_ATTEMPTS` times in total, waiting
//! `REPLY_SEND_DELAY_SECS` between tries. One success stops the retries and
//! keeps the `cline replied` status; if all attempts fail the status stays
//! `reply failed`, the error is logged, and the worker keeps listening.
//! No queue is created and nothing is written to disk for this.

use std::path::Path;
use std::process::{Command, Stdio};

use crate::db::HcomDb;
use crate::shared::identity::{SenderIdentity, SenderKind};

const DEFAULT_MODEL: &str = "cline-free/nemotron-3.5-super-vl";
const DEFAULT_THINKING: &str = "high";
const MAX_SESSIONS_KEPT: usize = 5;

/// Section 9: stop the worker only after this many Cline executions fail
/// in a row (a successful execution resets the count, even if its reply
/// send then fails).
pub(crate) const MAX_CONSECUTIVE_RUN_FAILURES: u32 = 3;

/// Section 10: total reply-send attempts per Cline reply (first try plus
/// retries). Only the send is repeated; the Cline execution never re-runs.
pub(crate) const REPLY_SEND_ATTEMPTS: u32 = 3;

/// Section 10: seconds to wait between reply-send attempts.
pub(crate) const REPLY_SEND_DELAY_SECS: u64 = 10;

/// Instruction required by section 8-B, verbatim in Portuguese.
const RESUME_INSTRUCTION: &str = "Esta é uma continuação direta das sessões listadas. Antes de responder, revisite essas sessões para obter o contexto necessário.";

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

fn sessions_key(name: &str) -> String {
    format!("cline:{name}:sessions")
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SessionEntry {
    pub id: String,
    pub date: String,
    pub title: Option<String>,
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

/// Read `cline history --json` once. Returns raw entries (newest first as
/// reported by the CLI) filtered to sessions created in `cwd`.
fn history_entries(cwd: &Path) -> Vec<serde_json::Value> {
    let output = Command::new("cline")
        .args(["history", "--json", "--limit", "50"])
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
        .cloned()
        .collect()
}

/// Snapshot session ids from `cline history --json`, newest first.
fn history_session_ids(cwd: &Path) -> Vec<String> {
    history_entries(cwd)
        .iter()
        .filter_map(|item| item.get("sessionId").and_then(|v| v.as_str()).map(str::to_string))
        .collect()
}

/// First id in `after` that is not in `before` (history is newest first).
fn new_session_id(before: &[String], after: &[String]) -> Option<String> {
    after.iter().find(|id| !before.contains(*id)).cloned()
}

/// Date + title for one history entry. Title lives under metadata.title.
fn entry_date_title(item: &serde_json::Value) -> (String, Option<String>) {
    let raw = item
        .get("updatedAt")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| item.get("startedAt").and_then(|v| v.as_str()))
        .unwrap_or("");
    let date = raw.get(..10).unwrap_or(raw).to_string();
    let title = item
        .get("metadata")
        .and_then(|m| m.get("title"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_string());
    (date, title)
}

/// Load the stored session list (newest first), at most 5 entries.
pub(crate) fn load_sessions(db: &HcomDb, name: &str) -> Vec<SessionEntry> {
    let raw = db
        .kv_get(&sessions_key(name))
        .ok()
        .flatten()
        .unwrap_or_default();
    parse_sessions_value(&raw)
}

fn parse_sessions_value(raw: &str) -> Vec<SessionEntry> {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(raw) else {
        return Vec::new();
    };
    let Some(items) = value.as_array() else {
        return Vec::new();
    };
    let mut out: Vec<SessionEntry> = items
        .iter()
        .filter_map(|item| {
            let id = item.get("id").and_then(|v| v.as_str())?;
            if id.trim().is_empty() {
                return None;
            }
            Some(SessionEntry {
                id: id.to_string(),
                date: item
                    .get("date")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                title: item
                    .get("title")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.to_string()),
            })
        })
        .collect();
    out.truncate(MAX_SESSIONS_KEPT);
    out
}

/// Prepend a new session id (with its history date/title when known) and
/// persist only the 5 newest. Returns the stored list.
fn record_session(db: &HcomDb, name: &str, entry: SessionEntry) -> Vec<SessionEntry> {
    let mut list = load_sessions(db, name);
    list.retain(|e| e.id != entry.id);
    list.insert(0, entry);
    list.truncate(MAX_SESSIONS_KEPT);
    persist_sessions(db, name, &list);
    list
}

fn persist_sessions(db: &HcomDb, name: &str, list: &[SessionEntry]) {
    let value = serde_json::Value::Array(
        list.iter()
            .map(|e| {
                let mut obj = serde_json::json!({ "id": e.id, "date": e.date });
                if let Some(title) = &e.title {
                    obj["title"] = serde_json::json!(title);
                }
                obj
            })
            .collect(),
    );
    let _ = db.kv_set(&sessions_key(name), Some(&value.to_string()));
}

/// Build the stored entry for a fresh session id using history metadata.
fn entry_for_new_id(entries: &[serde_json::Value], id: &str) -> SessionEntry {
    if let Some(item) = entries
        .iter()
        .find(|it| it.get("sessionId").and_then(|v| v.as_str()) == Some(id))
    {
        let (date, title) = entry_date_title(item);
        SessionEntry {
            id: id.to_string(),
            date,
            title,
        }
    } else {
        SessionEntry {
            id: id.to_string(),
            date: String::new(),
            title: None,
        }
    }
}

/// Format the section 8-B listing: id + date, title only when present.
/// Extra fields are dropped first; the number of sessions never shrinks.
fn format_session_list(entries: &[SessionEntry]) -> String {
    entries
        .iter()
        .map(|e| match (&e.title, e.date.is_empty()) {
            (Some(title), false) => format!("- {} ({}) — {}", e.id, e.date, title),
            (Some(title), true) => format!("- {} — {}", e.id, title),
            (None, false) => format!("- {} ({})", e.id, e.date),
            (None, true) => format!("- {}", e.id),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Build the mode B prompt: listing, then the instruction, then the message.
fn build_resume_prompt(entries: &[SessionEntry], message: &str) -> String {
    format!(
        "Sessões anteriores deste agente:\n{}\n\n{}\n\nNova mensagem:\n{}",
        format_session_list(entries),
        RESUME_INSTRUCTION,
        message
    )
}

struct RunOutcome {
    text: Option<String>,
    error_text: String,
}

fn run_cline(cwd: &Path, model: &str, thinking: &str, allow_tools: bool, prompt: &str) -> RunOutcome {
    let mut command = Command::new("cline");
    command.current_dir(cwd).stdin(Stdio::null());
    if allow_tools {
        // Mode B must revisit old sessions by running export/read tools.
        command.args(["--json", "-y", "-m", model, "--thinking", thinking]);
    } else {
        command.args([
            "--json",
            "--auto-approve",
            "false",
            "-m",
            model,
            "--thinking",
            thinking,
        ]);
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

/// Run one fresh Cline session for `prompt` in `cwd`, record its id for
/// `name`, and return the reply text.
pub(crate) fn run_fresh_session(
    db: &HcomDb,
    name: &str,
    cwd: &Path,
    allow_tools: bool,
    prompt: &str,
) -> Result<String, String> {
    let model = load_option(db, &model_key(name), DEFAULT_MODEL);
    let thinking = load_option(db, &thinking_key(name), DEFAULT_THINKING);
    let before = history_session_ids(cwd);
    let outcome = run_cline(cwd, &model, &thinking, allow_tools, prompt);
    let Some(reply) = outcome.text.filter(|t| !t.trim().is_empty()) else {
        let first = outcome.error_text.lines().next().unwrap_or("no output");
        return Err(format!("cline run failed: {first}"));
    };
    if let Some(id) = find_new_session_id(db, cwd, &before) {
        let _ = record_session(db, name, entry_for_new_id(&history_entries(cwd), &id));
    }
    Ok(reply)
}

fn find_new_session_id(_db: &HcomDb, cwd: &Path, before: &[String]) -> Option<String> {
    let after = history_session_ids(cwd);
    new_session_id(before, &after)
}

/// Outcome of one worker message, separating the two failure kinds
/// (section 9): the Cline execution itself, and sending its reply back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorkerOutcome {
    /// Cline ran and the reply was sent.
    Replied,
    /// Cline ran (or no reply could be addressed) but sending the reply
    /// failed. The worker must keep listening.
    ReplyFailed,
    /// The Cline execution itself failed (no reply text).
    RunFailed,
}

/// Send one reply, retrying the send only (section 10): up to
/// `REPLY_SEND_ATTEMPTS` attempts total, waiting `REPLY_SEND_DELAY_SECS`
/// between them. The same reply text and target are reused; the Cline
/// execution that produced it never runs again. Each failed attempt is
/// logged with its attempt number.
fn send_reply_with_retry(
    db: &HcomDb,
    instance_name: &str,
    reply: &str,
    targets: &[String],
) -> Result<(), String> {
    let identity = SenderIdentity {
        kind: SenderKind::Instance,
        name: instance_name.to_string(),
        instance_data: None,
        session_id: None,
    };
    let mut last_err = String::new();
    for attempt in 1..=REPLY_SEND_ATTEMPTS {
        match crate::commands::send::send_message(db, &identity, reply, None, Some(targets)) {
            Ok(_) => return Ok(()),
            Err(e) => {
                last_err = e;
                if attempt < REPLY_SEND_ATTEMPTS {
                    eprintln!(
                        "cline worker: reply send failed (attempt {attempt}/{REPLY_SEND_ATTEMPTS}): {last_err}"
                    );
                    std::thread::sleep(std::time::Duration::from_secs(REPLY_SEND_DELAY_SECS));
                }
            }
        }
    }
    Err(last_err)
}

/// Process the first message of a batch (mode A). The caller advances the
/// cursor past the whole batch only on `Replied` and on `ReplyFailed`
/// (the execution succeeded; re-running it would loop forever on a reply
/// that can never be delivered). On `RunFailed` the message stays unread
/// so the caller can retry, up to `MAX_CONSECUTIVE_RUN_FAILURES`.
pub(crate) fn process_first_message(
    db: &HcomDb,
    instance_name: &str,
    batch: &[crate::db::Message],
) -> WorkerOutcome {
    let Some(msg) = batch.first() else {
        return WorkerOutcome::RunFailed;
    };
    let sender = msg.from.trim();
    if sender.is_empty() || sender == instance_name {
        eprintln!("cline worker: no usable sender for message; dropping it");
        return WorkerOutcome::ReplyFailed;
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| Path::new(".").to_path_buf());
    // Mode A: fresh session, message only. No list, no history.
    match run_fresh_session(db, instance_name, &cwd, false, &msg.text) {
        Ok(reply) => {
            let targets = [sender.to_string()];
            match send_reply_with_retry(db, instance_name, &reply, &targets) {
                Ok(()) => WorkerOutcome::Replied,
                Err(e) => {
                    eprintln!("cline worker: reply send failed after {REPLY_SEND_ATTEMPTS} attempts: {e}");
                    WorkerOutcome::ReplyFailed
                }
            }
        }
        Err(e) => {
            eprintln!("cline worker: {e}");
            WorkerOutcome::RunFailed
        }
    }
}

/// Mode B (`hcom r <name>`): open a fresh session with the stored listing,
/// the section 8 instruction, and `message`. Returns the reply text.
pub(crate) fn run_resume_session(
    db: &HcomDb,
    name: &str,
    cwd: &Path,
    message: &str,
) -> Result<String, String> {
    let entries = load_sessions(db, name);
    if entries.is_empty() {
        return Err(format!(
            "no Cline sessions recorded for '{name}'; send it a message first"
        ));
    }
    let prompt = build_resume_prompt(&entries, message);
    run_fresh_session(db, name, cwd, true, &prompt)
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

/// Shell single-quoting for building the tmux pane command.
fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// One tmux session per Cline worker: `hcom-cline-<sanitized agent name>`.
pub(crate) fn tmux_session_name(agent_name: &str) -> String {
    let sanitized: String = agent_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    format!("hcom-cline-{sanitized}")
}

fn tmux_available() -> bool {
    Command::new("tmux")
        .arg("-V")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|st| st.success())
        .unwrap_or(false)
}

/// Start the worker under tmux so it is restarted when it exits. The pane
/// runs a shell loop: run `hcom listen`, log its exit, wait, run it again.
/// `HCOM_DIR` is forwarded explicitly because a long-lived tmux server may
/// carry an older environment. Returns false when tmux could not be used,
/// so the caller falls back to a plain spawn.
fn start_worker_tmux(exe: &Path, name: &str) -> bool {
    if !tmux_available() {
        return false;
    }
    let session = tmux_session_name(name);
    let _ = Command::new("tmux")
        .args(["kill-session", "-t", &session])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let cwd = std::env::current_dir().unwrap_or_else(|_| Path::new(".").to_path_buf());
    let mut env_prefix = String::from("HCOM_TOOL=cline");
    if let Ok(dir) = std::env::var("HCOM_DIR") {
        if !dir.is_empty() {
            env_prefix.push_str(&format!(" HCOM_DIR={}", shell_quote(&dir)));
        }
    }
    let worker = format!(
        "{} {} listen --name {} --timeout 86400",
        env_prefix,
        shell_quote(&exe.to_string_lossy()),
        shell_quote(name)
    );
    let pane_cmd = format!(
        "while true; do {worker}; rc=$?; echo \"[hcom-cline {name}] worker exited rc=$rc; restarting in 2s\"; sleep 2; done"
    );
    Command::new("tmux")
        .args(["new-session", "-d", "-s", &session, "-c"])
        .arg(&cwd)
        .arg(&pane_cmd)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|st| st.success())
        .unwrap_or(false)
}

/// Register N Cline agents (no TUI) and start one supervised worker per agent.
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
        if !start_worker_tmux(&exe, &name) {
            // No tmux (or it refused): plain detached spawn, as before.
            std::process::Command::new(&exe)
                .args(["listen", "--name", &name, "--timeout", "86400"])
                .env("HCOM_TOOL", "cline")
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .with_context(|| format!("could not start cline worker for {name}"))?;
        }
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
    fn new_id_detected() {
        let before = vec!["a".to_string()];
        let after = vec!["b".to_string(), "a".to_string()];
        assert_eq!(new_session_id(&before, &after).as_deref(), Some("b"));
    }

    #[test]
    fn session_list_keeps_at_most_five_newest() {
        let raw: Vec<String> = (0..7).map(|i| format!("{{\"id\":\"s{i}\",\"date\":\"2026-01-0{i}\"}}")).collect();
        let parsed = parse_sessions_value(&format!("[{}]", raw.join(",")));
        assert_eq!(parsed.len(), 5);
        assert_eq!(parsed[0].id, "s0");
        assert_eq!(parsed[4].id, "s4");
    }

    #[test]
    fn session_list_format_id_date_title() {
        let entries = vec![
            SessionEntry {
                id: "111_aaa".to_string(),
                date: "2026-12-15".to_string(),
                title: Some("hello".to_string()),
            },
            SessionEntry {
                id: "222_bbb".to_string(),
                date: "2026-12-14".to_string(),
                title: None,
            },
        ];
        let text = format_session_list(&entries);
        assert!(text.contains("- 111_aaa (2026-12-15) — hello"), "{text}");
        assert!(text.contains("- 222_bbb (2026-12-14)"), "{text}");
    }

    #[test]
    fn resume_prompt_order_list_instruction_message() {
        let entries = vec![SessionEntry {
            id: "111_aaa".to_string(),
            date: "2026-12-15".to_string(),
            title: None,
        }];
        let prompt = build_resume_prompt(&entries, "pergunte o fato");
        let list_at = prompt.find("111_aaa").unwrap();
        let instruction_at = prompt.find(RESUME_INSTRUCTION).unwrap();
        let message_at = prompt.find("pergunte o fato").unwrap();
        assert!(list_at < instruction_at && instruction_at < message_at);
    }

    #[test]
    fn tmux_session_name_sanitizes_agent_name() {
        assert_eq!(tmux_session_name("gore"), "hcom-cline-gore");
        assert_eq!(tmux_session_name("a b:c/d"), "hcom-cline-a-b-c-d");
    }

    #[test]
    fn shell_quote_escapes_single_quotes() {
        assert_eq!(shell_quote("abc"), "'abc'");
        assert_eq!(shell_quote("a'b"), "'a'\\''b'");
    }

    #[test]
    fn run_failure_limit_is_three() {
        assert_eq!(MAX_CONSECUTIVE_RUN_FAILURES, 3);
    }

    #[test]
    fn reply_send_attempts_is_three() {
        assert_eq!(REPLY_SEND_ATTEMPTS, 3);
    }

    #[test]
    fn reply_send_delay_is_ten_seconds() {
        assert_eq!(REPLY_SEND_DELAY_SECS, 10);
    }

    #[test]
    fn entry_date_title_reads_history_shape() {
        let item = serde_json::json!({
            "sessionId": "x",
            "updatedAt": "2026-12-15T01:02:03.000Z",
            "metadata": {"title": "contexto de teste"}
        });
        let (date, title) = entry_date_title(&item);
        assert_eq!(date, "2026-12-15");
        assert_eq!(title.as_deref(), Some("contexto de teste"));
    }
}
