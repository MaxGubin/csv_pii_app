//! The egui user interface.

use csv_pii::analysis::{ColumnAnalysis, Source, TableAnalysis, analyze_table};
use csv_pii::csvio::{
    ColumnPlan, CsvPreview, DELIMITERS, ExportRequest, ExportStats, delimiter_name, export,
    load_preview,
};
use csv_pii::engine::{DevicePref, PiiEngine, Span};
use csv_pii::filter::{self, Action, FilterOptions, RedactStyle};
use csv_pii::labels::{DEFAULT_OFF, LABEL_GROUPS, all_labels, header_hint, pretty};
use eframe::egui::{
    self, Align, Color32, CornerRadius, Key, KeyboardShortcut, Layout, Margin, Modifiers, RichText,
    Stroke, TextFormat, text::LayoutJob,
};
use egui_extras::{Column as TableColumn, TableBuilder};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

/// Rows read from the file for the preview (and the most that can be analyzed).
const PREVIEW_ROWS: usize = 500;

const ACCENT: Color32 = Color32::from_rgb(52, 120, 246);
const PII: Color32 = Color32::from_rgb(230, 126, 34);
const OK: Color32 = Color32::from_rgb(46, 160, 90);
const ERR: Color32 = Color32::from_rgb(214, 69, 65);
const MUTED: Color32 = Color32::from_rgb(140, 145, 150);
const HIGHLIGHT: Color32 = Color32::from_rgba_premultiplied(120, 70, 0, 90);

/// Options passed on the command line.
#[derive(Default)]
pub struct StartOptions {
    pub file: Option<PathBuf>,
    pub model_dir: Option<PathBuf>,
    pub device: Option<DevicePref>,
    /// Write the filtered file without opening a window.
    pub export: Option<PathBuf>,
    /// Save a screenshot once the file is analyzed, then quit (for docs and tests).
    pub screenshot: Option<PathBuf>,
    pub screenshot_tab: Option<String>,
}

/// Settings remembered between runs.
#[derive(Serialize, Deserialize, Clone)]
#[serde(default)]
struct Settings {
    threshold: f32,
    sample_rows: usize,
    disabled_labels: Vec<String>,
    filter: FilterOptions,
    /// `None` = detect.
    delimiter: Option<u8>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            sample_rows: 100,
            disabled_labels: DEFAULT_OFF.iter().map(|s| s.to_string()).collect(),
            filter: FilterOptions::default(),
            delimiter: None,
        }
    }
}

impl Settings {
    fn enabled_labels(&self) -> Vec<&'static str> {
        all_labels()
            .into_iter()
            .filter(|l| !self.disabled_labels.iter().any(|d| d == l))
            .collect()
    }
}

enum EngineState {
    Loading,
    Ready(Arc<PiiEngine>),
    Failed(String),
}

enum JobMsg {
    Progress(f32, String),
    Analyzed(TableAnalysis, usize),
    Exported(ExportStats, PathBuf),
    Failed(String),
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum JobKind {
    Analyze,
    Export,
}

struct Job {
    kind: JobKind,
    rx: Receiver<JobMsg>,
    cancel: Arc<AtomicBool>,
    progress: f32,
    message: String,
    started: Instant,
}

struct ColumnState {
    name: String,
    analysis: Option<ColumnAnalysis>,
    action: Action,
    /// PII type used for placeholders and pseudonym prefixes.
    label: Option<String>,
    /// The user picked the action; re-analysis does not override it.
    user_set: bool,
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Tab {
    Columns,
    Data,
}

struct Status {
    ok: bool,
    text: String,
}

pub struct App {
    engine: EngineState,
    engine_rx: Option<Receiver<Result<PiiEngine, String>>>,
    settings: Settings,
    preview: Option<CsvPreview>,
    columns: Vec<ColumnState>,
    /// `spans[row][col]` for the analyzed rows.
    spans: Vec<Vec<Vec<Span>>>,
    analyzed_rows: usize,
    needs_analysis: bool,
    /// Detection settings changed since the last analysis.
    analysis_outdated: bool,
    job: Option<Job>,
    status: Option<Status>,
    tab: Tab,
    show_filtered: bool,
    examples: Vec<PathBuf>,
    screenshot: Option<PathBuf>,
    screenshot_state: Arc<AtomicBool>,
    idle_frames: u32,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, start: StartOptions) -> Self {
        let settings: Settings = cc
            .storage
            .and_then(|s| eframe::get_value(s, "settings"))
            .unwrap_or_default();

        // Load the model in the background; the UI is usable meanwhile.
        let (tx, rx) = channel();
        let ctx = cc.egui_ctx.clone();
        let model_dir = start.model_dir.clone();
        let device = start.device.unwrap_or(DevicePref::Auto);
        std::thread::spawn(move || {
            let r = PiiEngine::load(model_dir.as_deref(), device).map_err(|e| format!("{e:#}"));
            let _ = tx.send(r);
            ctx.request_repaint();
        });

        let mut app = Self {
            engine: EngineState::Loading,
            engine_rx: Some(rx),
            settings,
            preview: None,
            columns: Vec::new(),
            spans: Vec::new(),
            analyzed_rows: 0,
            needs_analysis: false,
            analysis_outdated: false,
            job: None,
            status: None,
            tab: match start.screenshot_tab.as_deref() {
                Some("data" | "filtered") => Tab::Data,
                _ => Tab::Columns,
            },
            show_filtered: start.screenshot_tab.as_deref() == Some("filtered"),
            examples: find_examples(),
            screenshot: start.screenshot,
            screenshot_state: Arc::new(AtomicBool::new(false)),
            idle_frames: 0,
        };
        if let Some(f) = start.file {
            app.open_file(&f);
        }
        app
    }

    fn engine(&self) -> Option<Arc<PiiEngine>> {
        match &self.engine {
            EngineState::Ready(e) => Some(e.clone()),
            _ => None,
        }
    }

    // ---- actions -------------------------------------------------------------------------

    fn open_file(&mut self, path: &Path) {
        if let Some(job) = &self.job {
            job.cancel.store(true, Ordering::Relaxed);
        }
        self.job = None;
        match load_preview(path, self.settings.delimiter, PREVIEW_ROWS) {
            Ok(p) => {
                self.columns = p
                    .headers
                    .iter()
                    .map(|h| ColumnState {
                        name: h.clone(),
                        analysis: None,
                        action: Action::Keep,
                        label: header_hint(h).map(str::to_string),
                        user_set: false,
                    })
                    .collect();
                self.preview = Some(p);
                self.spans.clear();
                self.analyzed_rows = 0;
                self.needs_analysis = true;
                self.analysis_outdated = false;
                self.status = None;
            }
            Err(e) => {
                self.status = Some(Status { ok: false, text: format!("Cannot open {}: {e:#}", path.display()) });
            }
        }
    }

    fn reload_with_delimiter(&mut self) {
        if let Some(p) = &self.preview {
            let path = p.path.clone();
            self.open_file(&path);
        }
    }

    fn close_file(&mut self) {
        if let Some(job) = self.job.take() {
            job.cancel.store(true, Ordering::Relaxed);
        }
        self.preview = None;
        self.columns.clear();
        self.spans.clear();
        self.status = None;
    }

    fn pick_and_open(&mut self) {
        let mut dlg = rfd::FileDialog::new().add_filter("CSV files", &["csv", "tsv", "txt"]);
        if let Some(dir) = self.preview.as_ref().and_then(|p| p.path.parent()) {
            dlg = dlg.set_directory(dir);
        }
        if let Some(path) = dlg.pick_file() {
            self.open_file(&path);
        }
    }

    fn start_analysis(&mut self, ctx: &egui::Context) {
        let Some(p) = &self.preview else { return };
        self.needs_analysis = false;
        self.analysis_outdated = false;
        let rows: Vec<Vec<String>> = p.rows.iter().take(self.settings.sample_rows).cloned().collect();
        let n = rows.len();
        let headers = p.headers.clone();
        let engine = self.engine();
        let labels = self.settings.enabled_labels();
        let threshold = self.settings.threshold;
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel2 = cancel.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let mut last = Instant::now();
            let r = analyze_table(
                engine.as_deref(),
                &headers,
                &rows,
                &labels,
                threshold,
                Some(&cancel2),
                &mut |f, msg| {
                    if last.elapsed() > Duration::from_millis(50) {
                        last = Instant::now();
                        let _ = tx.send(JobMsg::Progress(f, msg));
                        ctx.request_repaint();
                    }
                },
            );
            let _ = tx.send(match r {
                Ok(a) => JobMsg::Analyzed(a, n),
                Err(e) => JobMsg::Failed(format!("Analysis failed: {e:#}")),
            });
            ctx.request_repaint();
        });
        self.job = Some(Job {
            kind: JobKind::Analyze,
            rx,
            cancel,
            progress: 0.0,
            message: "Analyzing…".into(),
            started: Instant::now(),
        });
    }

    fn start_export(&mut self, ctx: &egui::Context) {
        let Some(p) = &self.preview else { return };
        let stem = p.path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let mut dlg = rfd::FileDialog::new()
            .add_filter("CSV files", &["csv"])
            .set_file_name(format!("{stem}_filtered.csv"));
        if let Some(dir) = p.path.parent() {
            dlg = dlg.set_directory(dir);
        }
        let Some(output) = dlg.save_file() else { return };
        self.export_to(output, ctx);
    }

    fn export_to(&mut self, output: PathBuf, ctx: &egui::Context) {
        let Some(p) = &self.preview else { return };
        let plan: Vec<ColumnPlan> = self
            .columns
            .iter()
            .map(|c| ColumnPlan { action: c.action, label: c.label.clone() })
            .collect();
        if plan.iter().any(|c| c.action.needs_model()) && self.engine().is_none() {
            self.status = Some(Status {
                ok: false,
                text: "\"Scrub PII in text\" needs the model, which is not loaded. Choose another action.".into(),
            });
            return;
        }
        let input = p.path.clone();
        let delimiter = p.delimiter;
        let options = self.settings.filter.clone();
        let engine = self.engine();
        let labels = self.settings.enabled_labels();
        let threshold = self.settings.threshold;
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel2 = cancel.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let req = ExportRequest {
                input: &input,
                output: &output,
                delimiter,
                plan: &plan,
                options: &options,
                engine: engine.as_deref(),
                labels: &labels,
                threshold,
            };
            let r = export(&req, &cancel2, &mut |pr| {
                let _ = tx.send(JobMsg::Progress(pr.fraction, format!("Exporting… {} rows written", pr.rows)));
                ctx.request_repaint();
            });
            let _ = tx.send(match r {
                Ok(s) => JobMsg::Exported(s, output.clone()),
                Err(e) if cancel2.load(Ordering::Relaxed) => JobMsg::Failed(format!("Export cancelled ({e})")),
                Err(e) => JobMsg::Failed(format!("Export failed: {e:#}")),
            });
            ctx.request_repaint();
        });
        self.status = None;
        self.job = Some(Job {
            kind: JobKind::Export,
            rx,
            cancel,
            progress: 0.0,
            message: "Exporting…".into(),
            started: Instant::now(),
        });
    }

    fn apply_suggestions(&mut self, force: bool) {
        for c in &mut self.columns {
            if force {
                c.user_set = false;
            }
            if c.user_set {
                continue;
            }
            if let Some(a) = &c.analysis {
                c.action = a.suggested;
                if a.label.is_some() {
                    c.label = a.label.clone();
                }
            }
        }
    }

    fn poll(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.engine_rx {
            if let Ok(r) = rx.try_recv() {
                self.engine = match r {
                    Ok(e) => EngineState::Ready(Arc::new(e)),
                    Err(e) => EngineState::Failed(e),
                };
                self.engine_rx = None;
            }
        }
        let mut finished = None;
        if let Some(job) = &mut self.job {
            while let Ok(msg) = job.rx.try_recv() {
                match msg {
                    JobMsg::Progress(f, m) => {
                        job.progress = f;
                        job.message = m;
                    }
                    other => {
                        finished = Some(other);
                        break;
                    }
                }
            }
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        if let Some(msg) = finished {
            self.job = None;
            match msg {
                JobMsg::Analyzed(a, n) => {
                    for (c, analysis) in self.columns.iter_mut().zip(a.columns) {
                        c.analysis = Some(analysis);
                    }
                    self.spans = a.spans;
                    self.analyzed_rows = n;
                    self.apply_suggestions(false);
                    let found = self.columns.iter().filter(|c| c.action != Action::Keep).count();
                    self.status = Some(Status {
                        ok: true,
                        text: format!("Analysis finished: {found} of {} columns need protection.", self.columns.len()),
                    });
                }
                JobMsg::Exported(s, path) => {
                    let mut text = format!(
                        "Saved {} rows to {} ({}, {:.1} s)",
                        s.rows,
                        path.display(),
                        human_size(s.bytes_written),
                        s.elapsed.as_secs_f32()
                    );
                    if s.pii_spans_scrubbed > 0 {
                        text.push_str(&format!(", {} PII spans scrubbed", s.pii_spans_scrubbed));
                    }
                    self.status = Some(Status { ok: true, text });
                }
                JobMsg::Failed(e) => self.status = Some(Status { ok: false, text: e }),
                JobMsg::Progress(..) => {}
            }
        }
        // Start the analysis once the model has finished loading (or failed to).
        if self.needs_analysis && self.job.is_none() && !matches!(self.engine, EngineState::Loading) {
            self.start_analysis(ctx);
        }
    }

    // ---- panels --------------------------------------------------------------------------

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let busy = self.job.is_some();
        let has_file = self.preview.is_some();
        ui.horizontal(|ui| {
            ui.add_space(4.0);
            ui.label(RichText::new("CSV PII Filter").size(20.0).strong());
            ui.add_space(16.0);
            if ui.button("Open…").on_hover_text("Open a CSV file (Ctrl+O)").clicked() {
                self.pick_and_open();
            }
            let can_analyze = has_file && !busy && !matches!(self.engine, EngineState::Loading);
            if ui
                .add_enabled(can_analyze, egui::Button::new("Analyze"))
                .on_hover_text("Detect PII again with the current settings")
                .clicked()
            {
                self.needs_analysis = true;
            }
            let export_btn = egui::Button::new(RichText::new("Export…").color(Color32::WHITE).strong())
                .fill(ACCENT);
            if ui
                .add_enabled(has_file && !busy, export_btn)
                .on_hover_text("Write the filtered CSV file (Ctrl+S)")
                .clicked()
            {
                let ctx = ui.ctx().clone();
                self.start_export(&ctx);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(4.0);
                match &self.engine {
                    EngineState::Loading => {
                        ui.label(RichText::new("Loading PII model…").color(MUTED));
                        ui.add(egui::Spinner::new());
                    }
                    EngineState::Ready(e) => {
                        let color = if e.is_gpu() { OK } else { ACCENT };
                        ui.label(RichText::new(format!("● Model ready · {}", e.device_name())).color(color))
                            .on_hover_text(format!(
                                "GLiNER2 PII model (42 entity types)\n{}",
                                e.model_dir().display()
                            ));
                    }
                    EngineState::Failed(err) => {
                        ui.label(RichText::new("● No model: column names only").color(ERR))
                            .on_hover_text(err.as_str());
                    }
                }
            });
        });
    }

    fn settings_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.add_space(6.0);
            section(ui, "File");
            let mut delim = self.settings.delimiter;
            let detected = self.preview.as_ref().map(|p| p.delimiter);
            let auto_text = match (self.settings.delimiter, detected) {
                (None, Some(d)) => format!("Auto ({})", delimiter_name(d)),
                _ => "Auto".to_string(),
            };
            ui.horizontal(|ui| {
                ui.label("Delimiter");
                egui::ComboBox::from_id_salt("delimiter")
                    .selected_text(match delim {
                        None => auto_text.clone(),
                        Some(d) => delimiter_name(d).to_string(),
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut delim, None, auto_text);
                        for d in DELIMITERS {
                            ui.selectable_value(&mut delim, Some(d), delimiter_name(d));
                        }
                    });
            });
            if delim != self.settings.delimiter {
                self.settings.delimiter = delim;
                self.reload_with_delimiter();
            }

            ui.add_space(12.0);
            section(ui, "Detection");
            let before = (self.settings.threshold, self.settings.sample_rows, self.settings.disabled_labels.clone());
            ui.add(egui::Slider::new(&mut self.settings.threshold, 0.3..=0.95).text("confidence"))
                .on_hover_text("Minimum model confidence for a PII match. Lower finds more, with more false alarms.");
            ui.add(
                egui::Slider::new(&mut self.settings.sample_rows, 10..=PREVIEW_ROWS)
                    .logarithmic(true)
                    .text("rows to analyze"),
            )
            .on_hover_text("Rows from the top of the file used to classify the columns.");
            ui.add_space(4.0);
            let enabled = self.settings.enabled_labels().len();
            ui.horizontal(|ui| {
                ui.label(format!("Entity types ({enabled}/42)"));
                if ui.small_button("All").clicked() {
                    self.settings.disabled_labels.clear();
                }
                if ui.small_button("Defaults").clicked() {
                    self.settings.disabled_labels = DEFAULT_OFF.iter().map(|s| s.to_string()).collect();
                }
            });
            for group in LABEL_GROUPS {
                let on = group.labels.iter().filter(|l| !self.settings.disabled_labels.iter().any(|d| d == *l)).count();
                egui::CollapsingHeader::new(format!("{} ({on}/{})", group.name, group.labels.len()))
                    .id_salt(group.name)
                    .show(ui, |ui| {
                        for &l in group.labels {
                            let mut checked = !self.settings.disabled_labels.iter().any(|d| d == l);
                            if ui.checkbox(&mut checked, pretty(l)).changed() {
                                if checked {
                                    self.settings.disabled_labels.retain(|d| d != l);
                                } else {
                                    self.settings.disabled_labels.push(l.to_string());
                                }
                            }
                        }
                    });
            }
            if before != (self.settings.threshold, self.settings.sample_rows, self.settings.disabled_labels.clone())
                && self.preview.is_some()
            {
                self.analysis_outdated = true;
            }

            ui.add_space(12.0);
            section(ui, "Output");
            let f = &mut self.settings.filter;
            ui.horizontal(|ui| {
                ui.label("Mask character");
                let mut s = f.mask_char.to_string();
                if ui.add(egui::TextEdit::singleline(&mut s).desired_width(24.0).char_limit(1)).changed() {
                    if let Some(c) = s.chars().next() {
                        f.mask_char = c;
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("Show last");
                ui.add(egui::DragValue::new(&mut f.keep_last).range(0..=8));
                ui.label("characters");
            })
            .response
            .on_hover_text("Letters/digits left visible at the end of masked values, e.g. 4 for card numbers.");
            ui.label("Placeholders");
            ui.radio_value(&mut f.redact_style, RedactStyle::Label, "By type: [EMAIL]");
            ui.radio_value(&mut f.redact_style, RedactStyle::Generic, "Generic: [REDACTED]");
            ui.add_space(4.0);
            ui.label("Pseudonym salt").on_hover_text(
                "Mixed into pseudonyms. Keep it to get the same pseudonyms in later exports; \
                 anyone who knows it can test guesses against pseudonyms.",
            );
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut f.salt).desired_width(150.0).font(egui::TextStyle::Monospace));
                if ui.small_button("New").on_hover_text("New random salt").clicked() {
                    f.salt = filter::random_salt();
                }
            });
            ui.add_space(12.0);
        });
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some(job) = &self.job {
                ui.add(egui::Spinner::new());
                ui.label(&job.message);
                let elapsed = job.started.elapsed().as_secs_f32();
                let mut text = format!("{:.0}%", job.progress * 100.0);
                if job.progress > 0.05 && elapsed > 1.0 {
                    let remaining = elapsed * (1.0 - job.progress) / job.progress;
                    text.push_str(&format!(" · about {} left", human_duration(remaining)));
                }
                ui.add(egui::ProgressBar::new(job.progress).desired_width(220.0).text(text));
                if ui.button("Cancel").clicked() {
                    job.cancel.store(true, Ordering::Relaxed);
                    if job.kind == JobKind::Analyze {
                        self.status = Some(Status { ok: false, text: "Analysis cancelled.".into() });
                    }
                }
            } else if let Some(s) = &self.status {
                let (icon, color) = if s.ok { ("✔", OK) } else { ("⚠", ERR) };
                ui.label(RichText::new(format!("{icon} {}", s.text)).color(color));
            } else if self.preview.is_none() {
                ui.label(RichText::new("Everything runs on this computer; no data leaves it.").color(MUTED));
            } else if matches!(self.engine, EngineState::Loading) {
                ui.label(RichText::new("Waiting for the model to load…").color(MUTED));
            }
        });
    }

    fn welcome(&mut self, ui: &mut egui::Ui) {
        ui.vertical_centered(|ui| {
            ui.add_space(ui.available_height() * 0.12);
            ui.label(RichText::new("Find and remove personal data in CSV files").size(22.0).strong());
            ui.add_space(6.0);
            ui.label(
                RichText::new(
                    "A multilingual PII model checks every column; choose per column to keep, mask, \
                     redact, scrub, pseudonymize or drop it.",
                )
                .color(MUTED),
            );
            ui.add_space(24.0);
            let open = egui::Button::new(RichText::new("Open CSV file…").size(16.0).color(Color32::WHITE))
                .fill(ACCENT)
                .min_size(egui::vec2(240.0, 44.0));
            if ui.add(open).clicked() {
                self.pick_and_open();
            }
            ui.add_space(6.0);
            ui.label(RichText::new("or drop a file anywhere in this window").color(MUTED));
            if !self.examples.is_empty() {
                ui.add_space(28.0);
                ui.label(RichText::new("Try an example").strong());
                ui.add_space(4.0);
                let mut open_path = None;
                for path in &self.examples {
                    let name = path.file_name().unwrap_or_default().to_string_lossy();
                    let desc = example_description(&name);
                    if ui
                        .add(egui::Button::new(name.to_string()).min_size(egui::vec2(240.0, 0.0)))
                        .on_hover_text(desc)
                        .clicked()
                    {
                        open_path = Some(path.clone());
                    }
                }
                if let Some(p) = open_path {
                    self.open_file(&p);
                }
            }
        });
    }

    fn workspace(&mut self, ui: &mut egui::Ui) {
        let Some(p) = &self.preview else { return };
        let file_name = p.path.file_name().unwrap_or_default().to_string_lossy().to_string();
        let info = format!(
            "{} · {} columns · {} · {}{} rows shown",
            human_size(p.file_size),
            p.headers.len(),
            delimiter_name(p.delimiter).to_lowercase(),
            if p.truncated { "first " } else { "" },
            p.rows.len()
        );
        let mut close = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new(file_name.clone()).size(16.0).strong())
                .on_hover_text(p.path.display().to_string());
            ui.label(RichText::new(info).color(MUTED));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.small_button("✖ Close").clicked() {
                    close = true;
                }
            });
        });
        if close {
            self.close_file();
            return;
        }
        if self.analysis_outdated && self.job.is_none() {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Detection settings changed.").color(PII));
                if ui.small_button("Analyze again").clicked() {
                    self.needs_analysis = true;
                }
            });
        }
        if matches!(self.engine, EngineState::Failed(_)) {
            ui.label(
                RichText::new("The PII model could not be loaded: suggestions use column names only, and scrubbing is unavailable.")
                    .color(ERR),
            );
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.tab, Tab::Columns, RichText::new("Columns").size(15.0));
            ui.selectable_value(&mut self.tab, Tab::Data, RichText::new("Data preview").size(15.0));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| match self.tab {
                Tab::Columns => {
                    if ui.button("Keep all").clicked() {
                        for c in &mut self.columns {
                            c.action = Action::Keep;
                            c.user_set = true;
                        }
                    }
                    let has_analysis = self.columns.iter().any(|c| c.analysis.is_some());
                    if ui
                        .add_enabled(has_analysis, egui::Button::new("Use suggestions"))
                        .on_hover_text("Reset every column to the suggested action")
                        .clicked()
                    {
                        self.apply_suggestions(true);
                    }
                }
                Tab::Data => {
                    ui.selectable_value(&mut self.show_filtered, true, "Filtered");
                    ui.selectable_value(&mut self.show_filtered, false, "Original");
                    ui.label("Show:");
                }
            });
        });
        ui.separator();
        match self.tab {
            Tab::Columns => self.columns_table(ui),
            Tab::Data => self.data_table(ui),
        }
    }

    fn columns_table(&mut self, ui: &mut egui::Ui) {
        let Some(p) = &self.preview else { return };
        let analyzing = self.job.as_ref().is_some_and(|j| j.kind == JobKind::Analyze) || self.needs_analysis;
        let model_ran = matches!(self.engine, EngineState::Ready(_));
        let opts = self.settings.filter.clone();
        let spans = &self.spans;
        let analyzed_rows = self.analyzed_rows;
        let columns = &mut self.columns;
        TableBuilder::new(ui)
            .id_salt("columns")
            .striped(true)
            .cell_layout(Layout::left_to_right(Align::Center))
            .column(TableColumn::initial(170.0).at_least(90.0).clip(true))
            .column(TableColumn::initial(190.0).at_least(120.0).clip(true))
            .column(TableColumn::initial(110.0).at_least(80.0))
            .column(TableColumn::initial(170.0).at_least(150.0))
            .column(TableColumn::remainder().at_least(200.0).clip(true))
            .header(26.0, |mut h| {
                for t in ["Column", "Detected PII", "Found in", "Action", "Example: before → after"] {
                    h.col(|ui| {
                        ui.strong(t);
                    });
                }
            })
            .body(|mut body| {
                for (c, col) in columns.iter_mut().enumerate() {
                    body.row(46.0, |mut row| {
                        row.col(|ui| {
                            ui.add(egui::Label::new(RichText::new(&col.name).strong()).truncate());
                        });
                        row.col(|ui| detected_cell(ui, col, analyzing));
                        row.col(|ui| match &col.analysis {
                            Some(_) if !model_ran => {
                                ui.label(RichText::new("—").color(MUTED)).on_hover_text("The model is not loaded.");
                            }
                            Some(a) if a.analyzed > 0 => {
                                let cov = a.coverage();
                                let bar = egui::ProgressBar::new(cov)
                                    .desired_width(44.0)
                                    .desired_height(8.0)
                                    .fill(if cov > 0.0 { PII } else { MUTED });
                                ui.add(bar);
                                ui.label(format!("{}/{}", a.cells_with_pii, a.analyzed))
                                    .on_hover_text(format!(
                                        "PII found in {} of {} analyzed non-empty cells",
                                        a.cells_with_pii, a.analyzed
                                    ));
                            }
                            Some(_) => {
                                ui.label(RichText::new("empty").color(MUTED));
                            }
                            None => {}
                        });
                        row.col(|ui| {
                            let before = col.action;
                            egui::ComboBox::from_id_salt(("action", c))
                                .width(155.0)
                                .selected_text(action_text(col.action))
                                .show_ui(ui, |ui| {
                                    for a in Action::ALL {
                                        ui.selectable_value(&mut col.action, a, action_text(a)).on_hover_text(a.help());
                                    }
                                });
                            if col.action != before {
                                col.user_set = true;
                            }
                            if let Some(a) = &col.analysis {
                                if col.user_set && col.action != a.suggested {
                                    ui.label(RichText::new("✎").color(MUTED)).on_hover_text(format!(
                                        "Changed by you (suggested: {})",
                                        a.suggested.name()
                                    ));
                                }
                            }
                        });
                        row.col(|ui| {
                            let r = example_row(p, spans, analyzed_rows, c);
                            let Some(r) = r else {
                                ui.label(RichText::new("(no values)").color(MUTED));
                                return;
                            };
                            let value = p.rows[r].get(c).map_or("", |s| s.as_str());
                            let cell_spans = spans.get(r).and_then(|s| s.get(c)).map_or(&[][..], |s| s.as_slice());
                            let after = filter::apply(col.action, value, col.label.as_deref(), cell_spans, &opts);
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 2.0;
                                ui.add(egui::Label::new(highlighted(ui, value, cell_spans, 300)).truncate());
                                match (&after, col.action) {
                                    (_, Action::Keep) => {
                                        ui.label(RichText::new("unchanged").color(MUTED).small());
                                    }
                                    (Some(v), _) => {
                                        ui.add(egui::Label::new(RichText::new(format!("→ {}", clip(v, 300))).color(OK)).truncate());
                                    }
                                    (None, _) => {
                                        ui.label(RichText::new("→ column removed").color(ERR).italics());
                                    }
                                }
                            });
                        });
                    });
                }
            });
    }

    fn data_table(&mut self, ui: &mut egui::Ui) {
        let Some(p) = &self.preview else { return };
        let filtered = self.show_filtered;
        let visible: Vec<usize> = (0..p.headers.len())
            .filter(|&c| !filtered || self.columns.get(c).is_none_or(|col| col.action != Action::Drop))
            .collect();
        let opts = &self.settings.filter;
        let spans = &self.spans;
        let columns = &self.columns;
        let analyzed = self.analyzed_rows;
        if filtered && visible.is_empty() {
            ui.label("All columns are dropped.");
            return;
        }
        egui::ScrollArea::horizontal().show(ui, |ui| {
            let mut tb = TableBuilder::new(ui)
                .id_salt(("data", filtered))
                .striped(true)
                .resizable(true)
                .cell_layout(Layout::left_to_right(Align::Center))
                .column(TableColumn::exact(42.0));
            for &c in &visible {
                // Wider columns for longer content (free text), narrower for short codes.
                let n = p.rows.len().clamp(1, 50);
                let avg = p.rows.iter().take(n).map(|r| r.get(c).map_or(0, |v| v.chars().count())).sum::<usize>() / n;
                let width = (avg.max(p.headers[c].chars().count()) as f32 * 7.5 + 24.0).clamp(70.0, 520.0);
                tb = tb.column(TableColumn::initial(width).at_least(50.0).clip(true));
            }
            tb.header(26.0, |mut h| {
                h.col(|ui| {
                    ui.label(RichText::new("#").color(MUTED));
                });
                for &c in &visible {
                    h.col(|ui| {
                        let col = &columns[c];
                        let mut t = RichText::new(&p.headers[c]).strong();
                        if filtered && col.action != Action::Keep {
                            t = t.color(OK);
                        } else if col.action != Action::Keep {
                            t = t.color(PII);
                        }
                        ui.label(t).on_hover_text(format!("Action: {}", col.action.name()));
                    });
                }
            })
            .body(|body| {
                body.rows(24.0, p.rows.len(), |mut row| {
                    let r = row.index();
                    row.col(|ui| {
                        ui.label(RichText::new((r + 1).to_string()).color(MUTED));
                    });
                    for &c in &visible {
                        row.col(|ui| {
                            let value = p.rows[r].get(c).map_or("", |s| s.as_str());
                            let cell_spans = spans.get(r).and_then(|s| s.get(c)).map_or(&[][..], |s| s.as_slice());
                            let col = &columns[c];
                            if !filtered {
                                let resp = ui.add(egui::Label::new(highlighted(ui, value, cell_spans, 200)).truncate());
                                if !cell_spans.is_empty() {
                                    resp.on_hover_ui(|ui| span_tooltip(ui, value, cell_spans));
                                }
                            } else if col.action == Action::Scrub && r >= analyzed {
                                ui.label(RichText::new("(scrubbed on export)").color(MUTED).italics())
                                    .on_hover_text("Only the analyzed rows are scrubbed in the preview.");
                            } else {
                                let v = filter::apply(col.action, value, col.label.as_deref(), cell_spans, opts)
                                    .unwrap_or_default();
                                let changed = v != value;
                                let t = RichText::new(clip(&v, 200));
                                ui.add(egui::Label::new(if changed { t.color(OK) } else { t }).truncate());
                            }
                        });
                    }
                });
            });
        });
    }

    fn handle_input(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if let Some(path) = dropped.into_iter().next() {
            self.open_file(&path);
        }
        let open = ctx.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, Key::O)));
        let save = ctx.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, Key::S)));
        if open {
            self.pick_and_open();
        }
        if save && self.preview.is_some() && self.job.is_none() {
            self.start_export(&ctx);
        }
        // Drop overlay.
        if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            let rect = ctx.content_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop_overlay")));
            painter.rect_filled(rect, 0.0, Color32::from_black_alpha(170));
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Drop the CSV file to open it",
                egui::FontId::proportional(26.0),
                Color32::WHITE,
            );
        }
    }

    fn maybe_screenshot(&mut self, ui: &mut egui::Ui) {
        let Some(path) = self.screenshot.clone() else { return };
        let ctx = ui.ctx().clone();
        if self.screenshot_state.load(Ordering::Relaxed) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        let ready = self.job.is_none()
            && !self.needs_analysis
            && !matches!(self.engine, EngineState::Loading)
            && (self.preview.is_none() || self.analyzed_rows > 0 || matches!(self.engine, EngineState::Failed(_)));
        self.idle_frames = if ready { self.idle_frames + 1 } else { 0 };
        if self.idle_frames == 10 {
            let done = self.screenshot_state.clone();
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::ScreenshotCallback::new(move |img| {
                let [w, h] = img.resolution();
                let rgba: Vec<u8> = img.pixels().iter().flat_map(|c| c.to_array()).collect();
                if let Err(e) = image::save_buffer(&path, &rgba, w as u32, h as u32, image::ColorType::Rgba8) {
                    eprintln!("screenshot failed: {e}");
                }
                done.store(true, Ordering::Relaxed);
            })));
        }
        ctx.request_repaint();
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll(&ctx);
        self.handle_input(ui);

        let panel_frame = |ui: &egui::Ui| {
            egui::Frame::NONE
                .fill(ui.visuals().panel_fill)
                .inner_margin(Margin::symmetric(10, 8))
        };
        egui::Panel::top("top").frame(panel_frame(ui)).show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("status").frame(panel_frame(ui)).show(ui, |ui| self.status_bar(ui));
        if self.preview.is_some() {
            egui::Panel::left("settings")
                .resizable(true)
                .default_size(250.0)
                .frame(panel_frame(ui))
                .show(ui, |ui| self.settings_panel(ui));
        }
        egui::CentralPanel::default().show(ui, |ui| {
            if self.preview.is_some() {
                self.workspace(ui);
            } else {
                self.welcome(ui);
            }
        });
        self.maybe_screenshot(ui);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, "settings", &self.settings);
    }
}

// ---- helpers -------------------------------------------------------------------------------

fn section(ui: &mut egui::Ui, title: &str) {
    ui.label(RichText::new(title.to_uppercase()).small().strong().color(MUTED));
    ui.add_space(2.0);
}

fn action_text(a: Action) -> RichText {
    let t = RichText::new(a.name());
    match a {
        Action::Keep => t,
        Action::Drop => t.color(ERR),
        _ => t.color(OK),
    }
}

fn detected_cell(ui: &mut egui::Ui, col: &ColumnState, analyzing: bool) {
    let Some(a) = &col.analysis else {
        if analyzing {
            ui.add(egui::Spinner::new().size(14.0));
        }
        return;
    };
    match (a.source, &a.label) {
        (Source::Model, Some(l)) => {
            let strong = a.suggested != Action::Keep;
            let chip = chip(ui, &pretty(l), if strong { PII } else { MUTED });
            let mut tip = format!(
                "Found by the model in {} of {} cells (average confidence {:.0}%).",
                a.cells_with_pii,
                a.analyzed,
                a.avg_score * 100.0
            );
            if a.free_text {
                tip.push_str("\nThe column contains free text.");
            }
            if a.label_counts.len() > 1 {
                tip.push_str("\nTypes found:");
                for (l, n) in &a.label_counts {
                    tip.push_str(&format!("\n  {} — {n} cells", pretty(l)));
                }
            }
            if !strong {
                tip.push_str("\nToo few matches to suggest an action.");
            }
            chip.on_hover_text(tip);
            if a.free_text {
                ui.label(RichText::new("in text").color(MUTED).small());
            }
        }
        (Source::Header, Some(l)) => {
            chip(ui, &pretty(l), MUTED).on_hover_text(
                "Suggested by the column name only; the model found no PII in the analyzed cells.",
            );
            ui.label(RichText::new("by name").color(MUTED).small());
        }
        _ => {
            ui.label(RichText::new("—").color(MUTED));
        }
    }
}

/// A small rounded tag. (A frameless button, because a `Frame` stretches to the row height.)
fn chip(ui: &mut egui::Ui, text: &str, color: Color32) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(text).color(color))
            .fill(color.gamma_multiply(0.18))
            .stroke(Stroke::new(1.0, color.gamma_multiply(0.7)))
            .corner_radius(CornerRadius::same(8))
            .sense(egui::Sense::hover()),
    )
}

/// A row to show as the example for column `c`: an analyzed row with PII if there is one,
/// otherwise the first non-empty value.
fn example_row(p: &CsvPreview, spans: &[Vec<Vec<Span>>], analyzed: usize, c: usize) -> Option<usize> {
    (0..analyzed.min(spans.len()))
        .find(|&r| spans[r].get(c).is_some_and(|s| !s.is_empty()))
        .or_else(|| p.rows.iter().position(|r| r.get(c).is_some_and(|v| !v.trim().is_empty())))
}

/// The value with its PII spans highlighted.
fn highlighted(ui: &egui::Ui, value: &str, spans: &[Span], max_chars: usize) -> LayoutJob {
    let font = egui::TextStyle::Body.resolve(ui.style());
    let normal = TextFormat { font_id: font.clone(), color: ui.visuals().text_color(), ..Default::default() };
    let marked = TextFormat {
        font_id: font,
        color: ui.visuals().strong_text_color(),
        background: HIGHLIGHT,
        ..Default::default()
    };
    let value = clip(value, max_chars);
    let mut job = LayoutJob::default();
    let mut pos = 0;
    for s in filter::merge_spans(spans) {
        if s.start < pos || s.end > value.len() || !value.is_char_boundary(s.start) || !value.is_char_boundary(s.end) {
            continue;
        }
        job.append(&value[pos..s.start], 0.0, normal.clone());
        job.append(&value[s.start..s.end], 0.0, marked.clone());
        pos = s.end;
    }
    job.append(&value[pos..], 0.0, normal);
    job
}

fn span_tooltip(ui: &mut egui::Ui, value: &str, spans: &[Span]) {
    ui.strong("Detected PII");
    for s in spans {
        ui.label(format!("{}: \"{}\" ({:.0}%)", pretty(&s.label), &value[s.start..s.end], s.score * 100.0));
    }
}

/// Cuts long values for display; whole characters only.
fn clip(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

fn human_size(b: u64) -> String {
    match b {
        b if b >= 1 << 30 => format!("{:.1} GB", b as f64 / (1u64 << 30) as f64),
        b if b >= 1 << 20 => format!("{:.1} MB", b as f64 / (1u64 << 20) as f64),
        b if b >= 1 << 10 => format!("{:.0} KB", b as f64 / 1024.0),
        b => format!("{b} B"),
    }
}

fn human_duration(secs: f32) -> String {
    if secs < 60.0 {
        format!("{secs:.0} s")
    } else if secs < 3600.0 {
        format!("{:.0} min", secs / 60.0)
    } else {
        format!("{:.1} h", secs / 3600.0)
    }
}

/// CSV files in the `examples` folder next to the executable (installed), in the current
/// directory, or in the source folder it was built from.
fn find_examples() -> Vec<PathBuf> {
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    let candidates = [
        exe_dir.map(|d| d.join("examples")),
        std::env::current_dir().ok().map(|d| d.join("examples")),
        Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples")),
    ];
    for dir in candidates.into_iter().flatten() {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut files: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("csv")))
                .collect();
            files.sort();
            if !files.is_empty() {
                return files;
            }
        }
    }
    Vec::new()
}

fn example_description(name: &str) -> &'static str {
    match name {
        "customers.csv" => "Structured customer records: names, emails, phones, SSNs, cards, IPs.",
        "support_tickets.csv" => "Support tickets with PII inside free-text messages (several languages).",
        "employees_eu.csv" => "Semicolon-separated European employee list with IBANs and remarks.",
        _ => "Example file",
    }
}
