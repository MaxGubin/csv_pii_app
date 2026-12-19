//! Reading the preview and writing the filtered file.

use crate::engine::{PiiEngine, Span};
use crate::filter::{Action, FilterOptions, apply};
use anyhow::{Context, Result, bail};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Delimiters the sniffer considers.
pub const DELIMITERS: [u8; 4] = [b',', b';', b'\t', b'|'];

/// Rows processed together when free-text scrubbing is on (one model pass per column per chunk).
const SCRUB_CHUNK_ROWS: usize = 256;

/// Guesses the delimiter from the start of a file: the candidate that appears most often while
/// splitting the first lines into the same number of fields.
pub fn sniff_delimiter(sample: &str) -> u8 {
    let lines: Vec<&str> = sample.lines().filter(|l| !l.trim().is_empty()).take(20).collect();
    if lines.is_empty() {
        return b',';
    }
    let joined = lines.join("\n");
    let mut best = (b',', 0usize, false);
    for &d in &DELIMITERS {
        let mut rdr = csv::ReaderBuilder::new()
            .delimiter(d)
            .has_headers(false)
            .flexible(true)
            .from_reader(joined.as_bytes());
        let counts: Vec<usize> = rdr.records().filter_map(|r| r.ok()).map(|r| r.len()).collect();
        let Some(&first) = counts.first() else { continue };
        if first < 2 {
            continue;
        }
        let consistent = counts.iter().all(|&c| c == first);
        if (consistent, first) > (best.2, best.1) {
            best = (d, first, consistent);
        }
    }
    best.0
}

pub fn delimiter_name(d: u8) -> &'static str {
    match d {
        b',' => "Comma",
        b';' => "Semicolon",
        b'\t' => "Tab",
        b'|' => "Pipe",
        _ => "Other",
    }
}

/// The first rows of a CSV file.
#[derive(Debug, Clone)]
pub struct CsvPreview {
    pub path: PathBuf,
    pub delimiter: u8,
    pub headers: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub file_size: u64,
    /// The file has more rows than were read.
    pub truncated: bool,
}

/// Reads the header and up to `max_rows` rows. `delimiter: None` detects it.
pub fn load_preview(path: &Path, delimiter: Option<u8>, max_rows: usize) -> Result<CsvPreview> {
    let file_size = std::fs::metadata(path)
        .with_context(|| format!("cannot open {}", path.display()))?
        .len();
    let delimiter = match delimiter {
        Some(d) => d,
        None => {
            let mut buf = vec![0u8; 64 * 1024];
            let mut f = std::fs::File::open(path)?;
            let n = f.read(&mut buf)?;
            buf.truncate(n);
            sniff_delimiter(&String::from_utf8_lossy(&buf))
        }
    };
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .flexible(true)
        .from_path(path)?;
    let headers: Vec<String> = rdr
        .headers()
        .context("cannot read the header row")?
        .iter()
        .map(|s| s.trim().to_string())
        .collect();
    if headers.is_empty() || headers.iter().all(|h| h.is_empty()) {
        bail!("the file has no header row");
    }
    let mut rows = Vec::new();
    let mut truncated = false;
    for rec in rdr.records() {
        let rec = rec.with_context(|| format!("cannot parse row {}", rows.len() + 2))?;
        if rows.len() == max_rows {
            truncated = true;
            break;
        }
        rows.push(rec.iter().map(str::to_string).collect());
    }
    Ok(CsvPreview {
        path: path.to_path_buf(),
        delimiter,
        headers,
        rows,
        file_size,
        truncated,
    })
}

/// What to do with one column on export.
#[derive(Debug, Clone)]
pub struct ColumnPlan {
    pub action: Action,
    /// Detected PII type, used for placeholders and pseudonym prefixes.
    pub label: Option<String>,
}

pub struct ExportRequest<'a> {
    pub input: &'a Path,
    pub output: &'a Path,
    pub delimiter: u8,
    pub plan: &'a [ColumnPlan],
    pub options: &'a FilterOptions,
    /// Needed only if a column uses [`Action::Scrub`].
    pub engine: Option<&'a PiiEngine>,
    pub labels: &'a [&'a str],
    pub threshold: f32,
}

#[derive(Debug, Clone, Default)]
pub struct ExportStats {
    pub rows: usize,
    pub bytes_written: u64,
    pub pii_spans_scrubbed: usize,
    pub elapsed: Duration,
}

/// Progress of a running export.
#[derive(Debug, Clone, Copy)]
pub struct ExportProgress {
    pub fraction: f32,
    pub rows: usize,
}

/// Streams the input file through the column plan into the output file. The output is written
/// to a temporary file first and renamed at the end, so a failed or cancelled export leaves no
/// partial file behind.
pub fn export(
    req: &ExportRequest<'_>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(ExportProgress),
) -> Result<ExportStats> {
    let started = Instant::now();
    if same_file(req.input, req.output) {
        bail!("the output file must be different from the input file");
    }
    let scrub_cols: Vec<usize> = (0..req.plan.len())
        .filter(|&i| req.plan[i].action == Action::Scrub)
        .collect();
    if !scrub_cols.is_empty() && req.engine.is_none() {
        bail!("\"Scrub PII in text\" needs the PII model, which is not loaded");
    }

    let total_bytes = std::fs::metadata(req.input)?.len().max(1);
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(req.delimiter)
        .flexible(true)
        .from_path(req.input)?;
    let tmp = req.output.with_extension("csv.partial");
    let mut wtr = csv::WriterBuilder::new()
        .delimiter(req.delimiter)
        .flexible(true)
        .from_path(&tmp)
        .with_context(|| format!("cannot write {}", tmp.display()))?;

    let result = (|| -> Result<ExportStats> {
        let headers = rdr.headers()?.clone();
        let keep = |i: usize| req.plan.get(i).is_none_or(|p| p.action != Action::Drop);
        let out_headers: Vec<&str> =
            headers.iter().enumerate().filter(|(i, _)| keep(*i)).map(|(_, h)| h).collect();
        wtr.write_record(&out_headers)?;

        let mut stats = ExportStats::default();
        let mut chunk: Vec<csv::StringRecord> = Vec::new();
        let chunk_rows = if scrub_cols.is_empty() { 1024 } else { SCRUB_CHUNK_ROWS };
        let mut last_report = Instant::now();
        let mut records = rdr.records();
        loop {
            let next = records.next();
            let done = next.is_none();
            if let Some(rec) = next {
                chunk.push(rec.with_context(|| format!("cannot parse row {}", stats.rows + chunk.len() + 2))?);
            }
            if chunk.len() < chunk_rows && !done {
                continue;
            }
            if cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }

            // Detect PII in the scrubbed columns of this chunk.
            let mut spans: Vec<Vec<Vec<Span>>> = Vec::new(); // [scrub col][row]
            for &c in &scrub_cols {
                let texts: Vec<&str> = chunk.iter().map(|r| r.get(c).unwrap_or("")).collect();
                let s = req.engine.unwrap().detect(
                    &texts,
                    headers.get(c),
                    req.labels,
                    req.threshold,
                    Some(cancel),
                    &mut |_, _| {},
                )?;
                stats.pii_spans_scrubbed += s.iter().map(Vec::len).sum::<usize>();
                spans.push(s);
            }

            for (r, rec) in chunk.iter().enumerate() {
                let mut out: Vec<String> = Vec::with_capacity(rec.len());
                for (c, value) in rec.iter().enumerate() {
                    let Some(plan) = req.plan.get(c) else {
                        out.push(value.to_string());
                        continue;
                    };
                    let cell_spans = scrub_cols
                        .iter()
                        .position(|&sc| sc == c)
                        .map_or(&[][..], |k| spans[k][r].as_slice());
                    if let Some(v) = apply(plan.action, value, plan.label.as_deref(), cell_spans, req.options) {
                        out.push(v);
                    }
                }
                wtr.write_record(&out)?;
            }
            stats.rows += chunk.len();
            chunk.clear();

            if done || last_report.elapsed() > Duration::from_millis(100) {
                last_report = Instant::now();
                let pos = records.reader().position().byte();
                progress(ExportProgress {
                    fraction: (pos as f32 / total_bytes as f32).min(1.0),
                    rows: stats.rows,
                });
            }
            if done {
                break;
            }
        }
        wtr.flush()?;
        Ok(stats)
    })();

    drop(wtr);
    match result {
        Ok(mut stats) => {
            std::fs::rename(&tmp, req.output)
                .with_context(|| format!("cannot create {}", req.output.display()))?;
            stats.bytes_written = std::fs::metadata(req.output)?.len();
            stats.elapsed = started.elapsed();
            Ok(stats)
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniffs_common_delimiters() {
        assert_eq!(sniff_delimiter("a,b,c\n1,2,3\n"), b',');
        assert_eq!(sniff_delimiter("a;b;c\n1;2,5;3\n"), b';');
        assert_eq!(sniff_delimiter("a\tb\n1\t2\n"), b'\t');
        assert_eq!(sniff_delimiter("a|b|c\n1|2|3\n"), b'|');
        assert_eq!(sniff_delimiter("name,\"x; y\",z\nq,\"a; b\",c\n"), b',');
        assert_eq!(sniff_delimiter(""), b',');
    }

    #[test]
    fn export_without_model() {
        let dir = std::env::temp_dir().join(format!("csv_pii_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("in.csv");
        let output = dir.join("out.csv");
        std::fs::write(&input, "id;name;email;card\n1;Ann Lee;ann@x.org;1111-2222-3333-4444\n2;Bo;;5555 6666\n").unwrap();
        let preview = load_preview(&input, None, 10).unwrap();
        assert_eq!(preview.delimiter, b';');
        assert_eq!(preview.rows.len(), 2);
        let plan = vec![
            ColumnPlan { action: Action::Keep, label: None },
            ColumnPlan { action: Action::Drop, label: Some("full_name".into()) },
            ColumnPlan { action: Action::Mask, label: Some("email".into()) },
            ColumnPlan { action: Action::Redact, label: Some("card_number".into()) },
        ];
        let options = FilterOptions { salt: "s".into(), ..Default::default() };
        let req = ExportRequest {
            input: &input,
            output: &output,
            delimiter: b';',
            plan: &plan,
            options: &options,
            engine: None,
            labels: &[],
            threshold: 0.5,
        };
        let stats = export(&req, &AtomicBool::new(false), &mut |_| {}).unwrap();
        assert_eq!(stats.rows, 2);
        let out = std::fs::read_to_string(&output).unwrap();
        assert_eq!(out, "id;email;card\n1;***@x.org;[CARD_NUMBER]\n2;;[CARD_NUMBER]\n");
        assert!(!output.with_extension("csv.partial").exists());

        // Scrubbing without the model is refused, and nothing is written.
        let plan2 = vec![ColumnPlan { action: Action::Scrub, label: None }];
        let out2 = dir.join("out2.csv");
        let req2 = ExportRequest { output: &out2, plan: &plan2, ..req };
        assert!(export(&req2, &AtomicBool::new(false), &mut |_| {}).is_err());
        assert!(!out2.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
