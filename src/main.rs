//! Desktop app: CSV PII filter.
//!
//! Usage: csv_pii [FILE.csv] [--model-dir DIR] [--device auto|cpu|cuda]
//!        csv_pii FILE.csv --export OUT.csv   (no window: apply the suggested actions)

// On Windows, build as a GUI program so no console window opens next to the app. When it is
// started from a terminal, it borrows that terminal for --help, --export and errors.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod app;

use anyhow::{Context, Result, bail};
use csv_pii::analysis::analyze_table;
use csv_pii::csvio::{ColumnPlan, ExportRequest, export, load_preview};
use csv_pii::engine::PiiEngine;
use csv_pii::filter::FilterOptions;
use csv_pii::labels::{DEFAULT_OFF, all_labels, pretty};
use eframe::egui;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

fn parse_args() -> Result<app::StartOptions> {
    let mut opts = app::StartOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().with_context(|| format!("{name} needs a value"));
        match a.as_str() {
            "--model-dir" => opts.model_dir = Some(PathBuf::from(value("--model-dir")?)),
            "--device" => opts.device = Some(value("--device")?.parse()?),
            "--export" => opts.export = Some(PathBuf::from(value("--export")?)),
            "--screenshot" => opts.screenshot = Some(PathBuf::from(value("--screenshot")?)),
            "--screenshot-tab" => opts.screenshot_tab = Some(value("--screenshot-tab")?),
            "-h" | "--help" => {
                println!(
                    "csv_pii [FILE.csv] [--model-dir DIR] [--device auto|cpu|cuda]\n\
                     csv_pii FILE.csv --export OUT.csv [--model-dir DIR] [--device ...]\n\n\
                     Finds personal data in CSV files and writes a filtered copy.\n\
                     With --export, no window opens: the suggested action of every column is applied.\n\
                     The model is read from --model-dir, $CSV_PII_MODEL_DIR, a model folder next to the program,\n\
                     or the Hugging Face cache (and downloaded there, if this build can download)."
                );
                std::process::exit(0);
            }
            s if s.starts_with('-') => bail!("unknown option {s} (try --help)"),
            s => opts.file = Some(PathBuf::from(s)),
        }
    }
    Ok(opts)
}

/// `--export`: analyze, apply the suggested actions and write the file, without a window.
fn headless_export(opts: &app::StartOptions, input: &Path, output: &Path) -> Result<()> {
    let device = opts.device.unwrap_or(csv_pii::engine::DevicePref::Auto);
    let engine = match PiiEngine::load(opts.model_dir.as_deref(), device) {
        Ok(e) => {
            eprintln!("Model loaded on {}", e.device_name());
            Some(e)
        }
        Err(e) => {
            eprintln!("warning: PII model not available, using column names only: {e:#}");
            None
        }
    };
    let preview = load_preview(input, None, 100)?;
    let labels: Vec<&str> = all_labels().into_iter().filter(|l| !DEFAULT_OFF.contains(l)).collect();
    let analysis = analyze_table(engine.as_ref(), &preview.headers, &preview.rows, &labels, 0.5, None, &mut |_, _| {})?;
    let plan: Vec<ColumnPlan> = analysis
        .columns
        .iter()
        .map(|a| ColumnPlan { action: a.suggested, label: a.label.clone() })
        .collect();
    eprintln!("{:<24} {:<22} {:>9}  action", "column", "detected", "found in");
    for (h, a) in preview.headers.iter().zip(&analysis.columns) {
        eprintln!(
            "{:<24} {:<22} {:>9}  {}",
            h,
            a.label.as_deref().map(pretty).unwrap_or_else(|| "-".into()),
            format!("{}/{}", a.cells_with_pii, a.analyzed),
            a.suggested.name()
        );
    }
    let options = FilterOptions::default();
    let req = ExportRequest {
        input,
        output,
        delimiter: preview.delimiter,
        plan: &plan,
        options: &options,
        engine: engine.as_ref(),
        labels: &labels,
        threshold: 0.5,
    };
    let stats = export(&req, &AtomicBool::new(false), &mut |_| {})?;
    eprintln!(
        "Saved {} rows to {} in {:.1} s ({} PII spans scrubbed; pseudonym salt {})",
        stats.rows,
        output.display(),
        stats.elapsed.as_secs_f32(),
        stats.pii_spans_scrubbed,
        options.salt
    );
    Ok(())
}

fn main() {
    #[cfg(windows)]
    attach_parent_console();
    let headless = std::env::args().any(|a| a == "--export" || a == "-h" || a == "--help");
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        if !headless {
            show_error(&format!("{e:#}"));
        }
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let opts = parse_args()?;
    if let Some(out) = &opts.export {
        let input = opts.file.as_deref().context("--export needs an input file")?;
        return headless_export(&opts, input, out);
    }
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 780.0])
            .with_min_inner_size([900.0, 560.0])
            .with_title("CSV PII Filter")
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "csv_pii",
        native_options,
        Box::new(|cc| Ok(Box::new(app::App::new(cc, opts)))),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

/// Shows a startup error in a message box: a GUI program started by double-click has no console.
fn show_error(message: &str) {
    if cfg!(windows) {
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("CSV PII Filter")
            .set_description(message)
            .show();
    }
}

/// Attaches to the console of the terminal that started the program, if any, so that output is
/// visible. Output that is already redirected (to a pipe or a file) is left alone.
#[cfg(windows)]
fn attach_parent_console() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(which: u32) -> isize;
        fn AttachConsole(process_id: u32) -> i32;
    }
    const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
    const STD_ERROR_HANDLE: u32 = -12i32 as u32;
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    let missing = |h: isize| h == 0 || h == -1;
    // SAFETY: plain Win32 calls without pointers.
    unsafe {
        if missing(GetStdHandle(STD_OUTPUT_HANDLE)) || missing(GetStdHandle(STD_ERROR_HANDLE)) {
            AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}
