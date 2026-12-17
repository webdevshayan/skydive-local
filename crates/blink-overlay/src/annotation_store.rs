//! Annotation lifecycle store (spec §4.1, §4.5).
//!
//! Pure logic. The UI mirrors visual state; Rust owns the truth so the agent
//! can query what is on screen and clear task-scoped annotations.
//!
//! Lifecycle rules (§4.5):
//! - agent-generated: fade after `duration_ms` (default 4000 ms);
//! - user-generated: persist until the user clears them;
//! - on task complete: annotations created by that task are cleared;
//! - on interrupt: fades pause and annotations are kept (no mid-task clear).

use blink_annotate::{Annotation, AnnotationError, DEFAULT_AGENT_DURATION_MS, LASER_FADE_MS};

#[derive(Debug, Clone)]
pub struct AnnotationInstance {
    pub id: u64,
    pub primitive: Annotation,
    pub user_drawn: bool,
    pub task_id: Option<String>,
    /// `None` = persists until cleared (user-drawn).
    pub duration_ms: Option<u64>,
    pub(crate) elapsed_ms: f64,
    pub(crate) paused: bool,
}

impl AnnotationInstance {
    /// 1.0 → fully visible, 0.0 → gone. Holds full alpha, then fades over the
    /// final quarter (min 750 ms) so shapes stay readable while they die.
    pub fn alpha(&self) -> f64 {
        match self.duration_ms {
            None => 1.0,
            Some(d) if d == 0 => 0.0,
            Some(d) => {
                let remain = (d as f64 - self.elapsed_ms).max(0.0);
                let fade_span = (d as f64 * 0.25).min(750.0).max(1.0);
                (remain / fade_span).clamp(0.0, 1.0)
            }
        }
    }

    pub fn expired(&self) -> bool {
        matches!(self.duration_ms, Some(d) if self.elapsed_ms as u64 >= d)
    }
}

#[derive(Debug, Default)]
pub struct AnnotationStore {
    next_id: u64,
    items: Vec<AnnotationInstance>,
}

impl AnnotationStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn items(&self) -> &[AnnotationInstance] {
        &self.items
    }

    /// Validate + register a primitive. `Clear` clears the screen and returns
    /// the number of removed annotations as its "id".
    pub fn apply(
        &mut self,
        primitive: Annotation,
        user_drawn: bool,
        task_id: Option<String>,
    ) -> Result<u64, AnnotationError> {
        primitive.validate()?;
        if matches!(primitive, Annotation::Clear) {
            return Ok(self.clear_all() as u64);
        }
        let id = self.next_id;
        self.next_id += 1;
        let duration_ms = match &primitive {
            // The laser is temporary by nature — ~1 s fade for everyone (§4.1).
            Annotation::Laser { .. } => Some(LASER_FADE_MS),
            _ if user_drawn => None,
            other => Some(other.requested_duration_ms().unwrap_or(DEFAULT_AGENT_DURATION_MS)),
        };
        self.items.push(AnnotationInstance {
            id,
            primitive,
            user_drawn,
            task_id,
            duration_ms,
            elapsed_ms: 0.0,
            paused: false,
        });
        Ok(id)
    }

    /// Advance fade clocks; returns ids that expired this tick. Paused
    /// annotations (interrupt state, §4.5) keep their remaining time frozen.
    pub fn tick(&mut self, dt_ms: f64) -> Vec<u64> {
        let mut expired = Vec::new();
        for it in &mut self.items {
            if !it.paused {
                it.elapsed_ms += dt_ms;
            }
            if it.expired() {
                expired.push(it.id);
            }
        }
        if !expired.is_empty() {
            self.items.retain(|it| !expired.contains(&it.id));
        }
        expired
    }

    /// Pause/resume all fade clocks (mouse-move interrupt, §4.5).
    pub fn pause_all(&mut self, paused: bool) {
        for it in &mut self.items {
            it.paused = paused;
        }
    }

    /// On task complete: remove annotations created by that task (§4.5).
    pub fn clear_task(&mut self, task_id: &str) -> usize {
        let before = self.items.len();
        self.items.retain(|it| it.task_id.as_deref() != Some(task_id));
        before - self.items.len()
    }

    /// User-initiated clear (§4.1 user lane): remove only user-drawn shapes;
    /// agent annotations keep fading on their own clocks.
    pub fn clear_user(&mut self) -> usize {
        let before = self.items.len();
        self.items.retain(|it| !it.user_drawn);
        before - self.items.len()
    }

    pub fn clear_all(&mut self) -> usize {
        let n = self.items.len();
        self.items.clear();
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn circle(duration_ms: Option<u64>) -> Annotation {
        Annotation::Circle { x: 100.0, y: 100.0, r: 50.0, color: None, stroke_width: None, duration_ms }
    }

    #[test]
    fn agent_annotations_get_default_4000ms() {
        let mut store = AnnotationStore::new();
        let id = store.apply(circle(None), false, None).unwrap();
        let it = store.items().iter().find(|i| i.id == id).unwrap();
        assert_eq!(it.duration_ms, Some(4_000));
    }

    #[test]
    fn explicit_duration_wins() {
        let mut store = AnnotationStore::new();
        let id = store.apply(circle(Some(3_000)), false, None).unwrap();
        let it = store.items().iter().find(|i| i.id == id).unwrap();
        assert_eq!(it.duration_ms, Some(3_000));
    }

    #[test]
    fn user_drawn_annotations_persist() {
        let mut store = AnnotationStore::new();
        let id = store.apply(circle(None), true, None).unwrap();
        let it = store.items().iter().find(|i| i.id == id).unwrap();
        assert_eq!(it.duration_ms, None);
        assert_eq!(it.alpha(), 1.0);
        store.tick(1_000_000.0);
        assert_eq!(store.len(), 1, "user drawing never auto-expires");
    }

    #[test]
    fn laser_fades_after_one_second_for_everyone() {
        let mut store = AnnotationStore::new();
        for user in [false, true] {
            let laser = Annotation::Laser { x: 10.0, y: 10.0 };
            store.apply(laser, user, None).unwrap();
        }
        assert_eq!(store.len(), 2);
        store.tick(1_100.0);
        assert_eq!(store.len(), 0, "both lasers gone");
    }

    #[test]
    fn user_clear_removes_only_user_shapes() {
        let mut store = AnnotationStore::new();
        store.apply(circle(Some(4_000)), false, None).unwrap();
        store.apply(circle(None), true, None).unwrap();
        store.apply(circle(None), true, None).unwrap();
        assert_eq!(store.len(), 3);
        assert_eq!(store.clear_user(), 2);
        assert_eq!(store.len(), 1, "agent shape survives the user clear");
        assert_eq!(store.clear_user(), 0, "idempotent when nothing is user-drawn");
    }

    #[test]
    fn tick_expires_and_reports_ids() {
        let mut store = AnnotationStore::new();
        let a = store.apply(circle(Some(500)), false, None).unwrap();
        let b = store.apply(circle(Some(1_500)), false, None).unwrap();
        assert_eq!(store.tick(600.0), vec![a]);
        assert_eq!(store.len(), 1);
        assert!(store.tick(600.0).is_empty(), "b still fading (1200 < 1500)");
        assert_eq!(store.tick(600.0), vec![b], "b expires at 1800 ms");
        assert!(store.is_empty());
    }

    #[test]
    fn pause_freezes_fades_on_interrupt() {
        let mut store = AnnotationStore::new();
        let id = store.apply(circle(Some(400)), false, None).unwrap();
        store.pause_all(true);
        store.tick(10_000.0);
        assert_eq!(store.len(), 1, "interrupt keeps annotations (§4.5)");
        store.pause_all(false);
        store.tick(500.0);
        assert!(
            store.items().iter().all(|i| i.id != id),
            "expired and removed once fades resume"
        );
    }

    #[test]
    fn clear_task_only_removes_that_tasks_annotations() {
        let mut store = AnnotationStore::new();
        store.apply(circle(None), false, Some("task-1".into())).unwrap();
        store.apply(circle(None), false, Some("task-2".into())).unwrap();
        store.apply(circle(None), true, None).unwrap(); // user drawing, no task
        let removed = store.clear_task("task-1");
        assert_eq!(removed, 1);
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn clear_primitive_removes_everything() {
        let mut store = AnnotationStore::new();
        store.apply(circle(None), false, None).unwrap();
        store.apply(circle(None), true, None).unwrap();
        let cleared = store.apply(Annotation::Clear, false, None).unwrap();
        assert_eq!(cleared, 2);
        assert!(store.is_empty());
    }

    #[test]
    fn apply_validates_before_registering() {
        let mut store = AnnotationStore::new();
        let bad = Annotation::Circle { x: 0.0, y: 0.0, r: -1.0, color: None, stroke_width: None, duration_ms: None };
        assert!(store.apply(bad, false, None).is_err());
        assert!(store.is_empty(), "nothing registered on validation failure");
    }

    #[test]
    fn alpha_holds_then_fades() {
        let mut store = AnnotationStore::new();
        let id = store.apply(circle(Some(4_000)), false, None).unwrap();
        let get_alpha = |s: &AnnotationStore| -> f64 {
            s.items()
                .iter()
                .find(|i| i.id == id)
                .map(|i| i.alpha())
                .unwrap_or(-1.0)
        };
        assert_eq!(get_alpha(&store), 1.0); // fresh
        store.tick(3_000.0);
        assert_eq!(get_alpha(&store), 1.0); // still holding (fade span = 750ms)
        store.tick(500.0); // 3500 elapsed, 500 remain
        let a = get_alpha(&store);
        assert!((a - 500.0 / 750.0).abs() < 1e-9, "alpha {a}");
    }
}
