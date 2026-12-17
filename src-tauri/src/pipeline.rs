//! The Skydive pipeline (SkyDive architecture, fully local):
//! text/voice → local planner (bundled fleet) → **safety gate** → execution
//! ladder → RE-OBSERVE (fresh live frame) → plan again → act again — the
//! continuous Action → Action → Action strip, until `done`.
//!
//! No cloud anywhere: the planner is the bundled llama.cpp fleet (tools
//! expert, decision fallback), the VLM grounder is the bundled vision model.

use base64::Engine as _;
use blink_llm::{Planner, PlanContext, PlannedAction};
use blink_safety::{GateDecision, GateManager, HeuristicJudge, Judgement};
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager};

use crate::capture;
use crate::screen_impl::current_cursor;

const MAX_ROUNDS: usize = 12;

pub struct PipelineState {
    pub gates: Mutex<GateManager>,
    /// user resolutions from the bar: gate_id -> approve?
    pub gate_resolutions: Mutex<std::collections::HashMap<u64, bool>>,
    pub cancel: AtomicBool,
    pub running: AtomicBool,
    /// last physical cursor sample for the mouse-yield interrupt
    pub last_cursor: Mutex<(i32, i32)>,
}

impl Default for PipelineState {
    fn default() -> Self {
        Self {
            gates: Mutex::new(GateManager::new(false)),
            gate_resolutions: Mutex::new(std::collections::HashMap::new()),
            cancel: AtomicBool::new(false),
            running: AtomicBool::new(false),
            last_cursor: Mutex::new((0, 0)),
        }
    }
}

fn emit(app: &AppHandle, payload: serde_json::Value) {
    let _ = app.emit("skydive://event", payload);
}

/// The planner: the bundled fleet's tools expert, falling back to the
/// decision model if the tools server cannot start. Local only.
async fn build_planner(app: &AppHandle) -> Result<Box<dyn Planner>, String> {
    let url = match crate::offline::ensure_role(app, blink_local::FleetRole::Tools).await {
        Ok(url) => url,
        Err(e) => {
            emit(app, json!({"kind": "status", "label": format!("tools expert unavailable ({e}) — using decision model")}));
            crate::offline::ensure_role(app, blink_local::FleetRole::Decision).await?
        }
    };
    Ok(Box::new(blink_llm::CloudPlanner::compatible(
        url,
        crate::offline::fleet_api_key(app)?,
        "local",
    )))
}

/// The VLM grounder for the ladder's vision tier (bundled vision model).
async fn build_grounder(app: &AppHandle) -> Result<Box<dyn Planner>, String> {
    let _ = crate::offline::ensure_role(app, blink_local::FleetRole::Vision).await;
    Ok(Box::new(blink_llm::CloudPlanner::compatible(
        blink_local::base_url_for(blink_local::FleetRole::Vision),
        crate::offline::fleet_api_key(app)?,
        "local",
    )))
}

/// Vision grounding closure for the ladder's VLM tier: asks the planner to
/// ground one description against a FRESH live frame, absolute screen px.
pub async fn ground_with_planner(
    planner: &dyn Planner,
    description: &str,
    screen_b64: String,
    screen_w: u32,
    screen_h: u32,
) -> Result<(i32, i32), String> {
    let ctx = PlanContext {
        goal: format!("You are grounding a UI element. Element description: {description}. Reply with exactly one tool call: raw_click at the element's centre in screen pixels."),
        screen_b64: Some(screen_b64),
        screen_w,
        screen_h,
        ..Default::default()
    };
    let plan = planner.plan(&ctx).await.map_err(|e| e.to_string())?;
    for a in plan {
        if let PlannedAction::RawClick { x, y } = a {
            return Ok((x, y));
        }
    }
    Err("vision grounding returned no coordinate".into())
}

/// Run one command through the continuous loop and emit events.
pub async fn run_goal(app: AppHandle, goal: String) -> Result<String, String> {
    let state = app.state::<PipelineState>();
    if state.running.load(Ordering::SeqCst) {
        return Err("A run is already active — say or press stop first.".into());
    }
    state.running.store(true, Ordering::SeqCst);
    state.cancel.store(false, Ordering::SeqCst);
    *app.state::<PipelineState>().last_cursor.lock().unwrap() = current_cursor();
    let started = std::time::Instant::now();

    let result = run_goal_inner(&app, goal).await;
    state.running.store(false, Ordering::SeqCst);

    match result {
        Ok(summary) => {
            emit(&app, json!({
                "kind": "pipeline-done",
                "label": summary,
                "ms": started.elapsed().as_millis() as u64,
            }));
            Ok(summary)
        }
        Err(e) => {
            emit(&app, json!({"kind": "pipeline-error", "label": e.clone()}));
            Err(e)
        }
    }
}

/// The continuous loop (SkyDive): observe → plan → act → re-observe …
/// Each round reads a FRESH frame (live video), plans with the accumulated
/// history, executes its actions, and stops at `done` / cancel / cap.
async fn run_goal_inner(app: &AppHandle, goal: String) -> Result<String, String> {
    let started = std::time::Instant::now();
    let planner = build_planner(app).await?;
    let (mw, mh, _mx, _my, scale) = crate::primary_monitor();

    let mut history: Vec<serde_json::Value> = Vec::new();
    let mut total_summary: Vec<String> = Vec::new();

    for round in 1..=MAX_ROUNDS {
        if app.state::<PipelineState>().cancel.load(Ordering::SeqCst) {
            emit(app, json!({"kind": "pipeline-cancelled", "label": "stopped"}));
            return Ok("cancelled".into());
        }
        emit(app, json!({"kind": "status", "label": format!("observing… (round {round})")}));

        // LIVE VIDEO: the continuous capture ring feeds every round; only
        // when the ring is stale (>1.5 s) does this take a fresh capture.
        let ring = Arc::clone(app.state::<Arc<capture::CaptureRing>>().inner());
        let screen_b64 = tokio::task::spawn_blocking(move || -> Result<String, String> {
            if let Some(f) = ring.fresh(1500) {
                return Ok(f.jpeg_b64);
            }
            capture::capture_fresh().map(|f| f.jpeg_b64)
        })
        .await
        .map_err(|e| e.to_string())??;

        let ctx = PlanContext {
            goal: goal.clone(),
            screen_b64: Some(screen_b64.clone()),
            screen_w: mw,
            screen_h: mh,
            app_inventory: detect_apps(),
            history: history.clone(),
            custom_instructions: None,
        };

        emit(app, json!({"kind": "status", "label": format!("thinking… (round {round})")}));
        let plan = planner.plan(&ctx).await.map_err(|e| format!("planner: {e}"))?;
        if plan.is_empty() {
            break;
        }

        // Windows backend wired to the vision planner — grounding reads a
        // FRESH live frame at call time (not the round-open frame).
        let ground_planner = build_grounder(app).await?;
        let (gw, gh) = (mw, mh);
        let backend = Arc::new(blink_exec::win::WinBackend::new(Box::new(move |desc: &str, _b64: &str| {
            let planner = &ground_planner;
            // spawn_blocking context — block on the async planner via a short rt
            tokio::runtime::Builder::new_current_thread().build()
                .map_err(|e| blink_exec::ExecError::Backend(e.to_string()))?
                .block_on(async move {
                    let frame = capture::capture_fresh()
                        .map_err(blink_exec::ExecError::Backend)?;
                    ground_with_planner(&**planner, desc, frame.jpeg_b64, gw, gh)
                        .await
                        .map_err(blink_exec::ExecError::Backend)
                })
        })));

        let judge = HeuristicJudge;
        let mut acted_this_round = false;
        for action in &plan {
            if app.state::<PipelineState>().cancel.load(Ordering::SeqCst) {
                emit(app, json!({"kind": "pipeline-cancelled", "label": "stopped"}));
                return Ok("cancelled".into());
            }
            if let PlannedAction::Done { summary } = action {
                emit(app, json!({"kind": "done", "label": summary.clone()}));
                return Ok(if total_summary.is_empty() {
                    summary.clone()
                } else {
                    format!("{}; done: {summary}", total_summary.join("; "))
                });
            }
            if action.is_visual_only() {
                emit_visual(app, action, scale);
                continue;
            }
            // safety gate
            let j = judge.judge(action);
            let decision = app.state::<PipelineState>().gates.lock().unwrap().propose(action, j);
            match decision {
                GateDecision::Blocked { reason } => {
                    emit(app, json!({"kind": "gate-blocked", "label": reason}));
                    return Ok(format!("blocked: {reason}"));
                }
                GateDecision::NeedsConfirmation { gate_id, action: label, judgement } => {
                    emit(app, json!({"kind": "gate", "gate_id": gate_id, "label": label, "judgement": judgement}));
                    let mut approved = false;
                    loop {
                        if app.state::<PipelineState>().cancel.load(Ordering::SeqCst) {
                            let _ = app.state::<PipelineState>().gates.lock().unwrap().resolve(gate_id, false);
                            return Ok("cancelled at gate".into());
                        }
                        let resolution = app.state::<PipelineState>().gate_resolutions.lock().unwrap().remove(&gate_id);
                        match resolution {
                            Some(yes) => {
                                let acted = app.state::<PipelineState>().gates.lock().unwrap().resolve(gate_id, yes);
                                approved = matches!(acted, Ok(Some(_)));
                                if !approved {
                                    return Ok("gate denied".into());
                                }
                                break;
                            }
                            None => tokio::time::sleep(std::time::Duration::from_millis(150)).await,
                        }
                    }
                    let _ = approved;
                }
                GateDecision::AutoExecute => {}
            }

            // execute through the ladder (blocking COM/input — spawn_blocking)
            let action_clone = action.clone();
            let backend_for_task = Arc::clone(&backend);
            let outcome = tokio::task::spawn_blocking(move || {
                let mut sink = |a: &PlannedAction| {};
                let mut ladder = blink_exec::Ladder { backend: &*backend_for_task, cfg: Default::default(), visual_sink: &mut sink };
                ladder.execute(&action_clone)
            })
            .await
            .map_err(|e| e.to_string())?;

            match outcome {
                Ok(out) => {
                    emit(app, json!({
                        "kind": "pipeline-step",
                        "tier": out.tier,
                        "label": out.detail,
                        "ms": started.elapsed().as_millis() as u64,
                    }));
                    history.push(json!(format!("round {round}: {}", out.detail)));
                    total_summary.push(out.detail);
                    acted_this_round = true;
                    if let Some(_r) = blink_speculator::receipt_for(action) {
                        // receipts are consumed by the undo log; runs are short-lived
                    }
                }
                Err(e) => {
                    emit(app, json!({"kind": "pipeline-step-failed", "label": e.to_string()}));
                    history.push(json!(format!("round {round}: FAILED {}", e)));
                    // do not abort the loop: re-observe and try a different plan
                    acted_this_round = true;
                    break;
                }
            }
        }
        if !acted_this_round && round > 1 {
            // planner produced only visual/no-op actions twice in a row: stop
            break;
        }
    }

    emit(app, json!({"kind": "status", "label": "idle"}));
    let summary = total_summary.join("; ");
    Ok(if summary.is_empty() { "done".into() } else { summary })
}

/// Forward visual-only actions to the bar (progress strip).
fn emit_visual(app: &AppHandle, action: &PlannedAction, scale: f64) {
    let _ = scale;
    match action {
        PlannedAction::OrbClick { x, y } => {
            emit(app, json!({"kind": "orb-click", "x": x, "y": y}));
        }
        _ => {}
    }
}

/// App inventory for the planner: running app names + a small starter set.
fn detect_apps() -> Vec<String> {
    let mut apps = vec![
        "notepad".to_string(), "explorer".to_string(), "calculator".to_string(),
        "chrome".to_string(), "edge".to_string(), "firefox".to_string(),
        "spotify".to_string(), "terminal".to_string(),
    ];
    if let Ok(out) = std::process::Command::new("tasklist").output() {
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines().skip(3) {
            if let Some(name) = line.split_whitespace().next() {
                let clean = name.trim_end_matches(".exe");
                if !clean.is_empty() && clean.len() > 2 {
                    apps.push(clean.to_string());
                }
            }
        }
        apps.truncate(60);
    }
    apps.sort();
    apps.dedup();
    apps
}

/// Mouse-yield watcher: while a run is active, any physical mouse movement
/// cancels it and expires pending gates. Spawned once at setup.
pub fn spawn_interrupt_watcher(app: AppHandle) {
    tauri::async_runtime::spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(120)).await;
            let state = app.state::<PipelineState>();
            if !state.running.load(Ordering::SeqCst) {
                continue;
            }
            let pos = current_cursor();
            let mut last = state.last_cursor.lock().unwrap();
            if *last != (0, 0) && *last != pos {
                state.cancel.store(true, Ordering::SeqCst);
                let expired = state.gates.lock().unwrap().interrupt();
                drop(last);
                emit(&app, json!({
                    "kind": "yield",
                    "label": "you moved the mouse — Skydive stopped and yields control"
                }));
                if expired > 0 {
                    emit(&app, json!({"kind": "gates-expired", "label": format!("{expired} pending confirmation(s) expired")}));
                }
            } else {
                *last = pos;
            }
        }
    });
}
