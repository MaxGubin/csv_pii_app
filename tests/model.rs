//! Tests with the real model on the example files. They are skipped when the model cannot be
//! loaded (not in the Hugging Face cache and no network). Run with `--nocapture` to see the
//! analysis tables.

use csv_pii::analysis::analyze_table;
use csv_pii::csvio::{ColumnPlan, ExportRequest, export, load_preview};
use csv_pii::engine::{DevicePref, PiiEngine};
use csv_pii::filter::{Action, FilterOptions, RedactStyle, apply};
use csv_pii::labels::{DEFAULT_OFF, all_labels};
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;

fn engine() -> Option<&'static PiiEngine> {
    static E: OnceLock<Option<PiiEngine>> = OnceLock::new();
    E.get_or_init(|| match PiiEngine::load(None, DevicePref::Auto) {
        Ok(e) => {
            eprintln!("model loaded on {}", e.device_name());
            Some(e)
        }
        Err(e) => {
            eprintln!("skipping model tests: {e:#}");
            None
        }
    })
    .as_ref()
}

fn labels() -> Vec<&'static str> {
    all_labels().into_iter().filter(|l| !DEFAULT_OFF.contains(l)).collect()
}

fn analyze(file: &str) -> Vec<(String, Action, Option<String>, f32)> {
    let e = engine().unwrap();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join(file);
    let p = load_preview(&path, None, 100).unwrap();
    let t = std::time::Instant::now();
    let a = analyze_table(Some(e), &p.headers, &p.rows, &labels(), 0.5, None, &mut |_, _| {}).unwrap();
    eprintln!("\n{file}: analyzed {} rows x {} columns in {:.2?}", p.rows.len(), p.headers.len(), t.elapsed());
    let mut out = Vec::new();
    for (h, c) in p.headers.iter().zip(&a.columns) {
        eprintln!(
            "  {:<14} {:<22} {:>3}/{:<3} {:.2} {:?} {:?} {:?}",
            h,
            format!("{:?}", c.label),
            c.cells_with_pii,
            c.analyzed,
            c.avg_score,
            c.source,
            c.suggested,
            c.label_counts.iter().take(3).collect::<Vec<_>>()
        );
        out.push((h.clone(), c.suggested, c.label.clone(), c.coverage()));
    }
    out
}

fn action(cols: &[(String, Action, Option<String>, f32)], name: &str) -> Action {
    cols.iter().find(|c| c.0 == name).unwrap().1
}

#[test]
fn customers_columns() {
    if engine().is_none() {
        return;
    }
    let cols = analyze("customers.csv");
    for c in ["full_name", "email", "phone", "ssn", "credit_card", "ip_address", "date_of_birth"] {
        assert_eq!(action(&cols, c), Action::Mask, "{c}");
    }
    for c in ["id", "category", "quantity"] {
        assert_eq!(action(&cols, c), Action::Keep, "{c}");
    }
}

#[test]
fn tickets_and_employees() {
    if engine().is_none() {
        return;
    }
    let cols = analyze("support_tickets.csv");
    assert_eq!(action(&cols, "message"), Action::Scrub);
    // The model reads ticket numbers as account IDs; IDs are pseudonymized, never masked.
    assert!(matches!(action(&cols, "ticket_id"), Action::Keep | Action::Pseudonymize));
    for c in ["channel", "product", "priority", "status"] {
        assert_eq!(action(&cols, c), Action::Keep, "{c}");
    }
    let cols = analyze("employees_eu.csv");
    for c in ["name", "work_email", "phone", "iban"] {
        assert_eq!(action(&cols, c), Action::Mask, "{c}");
    }
    assert_eq!(action(&cols, "remarks"), Action::Scrub);
    assert_eq!(action(&cols, "department"), Action::Keep);
}

#[test]
fn scrub_free_text() {
    let Some(e) = engine() else { return };
    let texts = [
        "Hi, I'm Jean Dupont, email jean.dupont@acme.fr, call +33 6 12 34 56 78.",
        "The app does not show the energy usage graph after the last update.",
        "",
        "Bitte überweisen Sie die Rückerstattung auf DE89 3704 0044 0532 0130 00, Jonas Weber.",
    ];
    let spans = e.detect(&texts, None, &labels(), 0.5, None, &mut |_, _| {}).unwrap();
    let opts = FilterOptions { redact_style: RedactStyle::Label, ..Default::default() };
    let out: Vec<String> = texts
        .iter()
        .zip(&spans)
        .map(|(t, s)| apply(Action::Scrub, t, None, s, &opts).unwrap())
        .collect();
    for o in &out {
        eprintln!("{o}");
    }
    assert!(!out[0].contains("Jean") && !out[0].contains("acme.fr") && !out[0].contains("34 56"));
    assert_eq!(out[1], texts[1]);
    assert_eq!(out[2], "");
    assert!(!out[3].contains("0532") && !out[3].contains("Jonas"));
}

#[test]
fn long_text_is_chunked() {
    let Some(e) = engine() else { return };
    let filler = "The quarterly report covers shipping volumes and warehouse capacity. ".repeat(60);
    let text = format!("{filler} Please call Martin Keller at +1 555-0142. {filler}");
    let spans = e.detect(&[text.as_str()], None, &labels(), 0.5, None, &mut |_, _| {}).unwrap();
    let found: Vec<&str> = spans[0].iter().map(|s| &text[s.start..s.end]).collect();
    eprintln!("long text spans: {found:?}");
    assert!(found.iter().any(|s| s.contains("Martin Keller")));
    assert!(found.iter().any(|s| s.contains("555-0142")));
}

#[test]
fn export_with_scrub_and_cancel() {
    let Some(e) = engine() else { return };
    let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/support_tickets.csv");
    let dir = std::env::temp_dir().join(format!("csv_pii_it_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let output = dir.join("tickets_filtered.csv");
    let preview = load_preview(&input, None, 5).unwrap();
    let mut plan: Vec<ColumnPlan> =
        preview.headers.iter().map(|_| ColumnPlan { action: Action::Keep, label: None }).collect();
    *plan.last_mut().unwrap() = ColumnPlan { action: Action::Scrub, label: None };
    plan[1] = ColumnPlan { action: Action::Drop, label: None };
    let options = FilterOptions::default();
    let labels = labels();
    let req = ExportRequest {
        input: &input,
        output: &output,
        delimiter: preview.delimiter,
        plan: &plan,
        options: &options,
        engine: Some(e),
        labels: &labels,
        threshold: 0.5,
    };

    // A cancelled export leaves no file behind.
    assert!(export(&req, &AtomicBool::new(true), &mut |_| {}).is_err());
    assert!(!output.exists());

    let t = std::time::Instant::now();
    let stats = export(&req, &AtomicBool::new(false), &mut |_| {}).unwrap();
    eprintln!("export: {} rows, {} spans scrubbed, {:.2?}", stats.rows, stats.pii_spans_scrubbed, t.elapsed());
    assert_eq!(stats.rows, 20);
    let out = std::fs::read_to_string(&output).unwrap();
    eprintln!("{out}");
    assert!(out.starts_with("ticket_id,channel,"));
    for leaked in ["martin.keller@example.com", "4111 1111 1111 1111", "Priya Raman", "DE89 3704"] {
        assert!(!out.contains(leaked), "{leaked} leaked");
    }
    assert!(out.contains("How do I reset the plug to factory settings?"));
    std::fs::remove_dir_all(&dir).unwrap();
}
