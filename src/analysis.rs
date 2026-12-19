//! Column-level PII analysis of the preview rows.

use crate::engine::{PiiEngine, Span};
use crate::filter::{Action, merge_spans};
use crate::labels::header_hint;
use anyhow::Result;
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;

/// Share of analyzed cells with PII above which a structured column is protected by default.
const MASK_COVERAGE: f32 = 0.25;

/// Identifier types. Columns of these are pseudonymized rather than masked by default: the
/// values stay unique and joinable, which matters for IDs (and the model cannot tell a customer
/// ID from a ticket number).
const ID_LABELS: &[&str] = &["account_id", "sensitive_account_id", "username"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// The model found PII in the cells.
    Model,
    /// Only the column name suggests PII.
    Header,
    /// Nothing found.
    None,
}

#[derive(Debug, Clone)]
pub struct ColumnAnalysis {
    /// Main PII type of the column (a model label).
    pub label: Option<String>,
    pub source: Source,
    /// Non-empty cells that were analyzed.
    pub analyzed: usize,
    /// Cells in which the model found PII.
    pub cells_with_pii: usize,
    /// Average model confidence over the detected spans.
    pub avg_score: f32,
    /// PII types found, with the number of cells each was the main type of, most common first.
    pub label_counts: Vec<(String, usize)>,
    /// The column holds sentences rather than single values.
    pub free_text: bool,
    pub suggested: Action,
}

impl ColumnAnalysis {
    pub fn coverage(&self) -> f32 {
        if self.analyzed == 0 { 0.0 } else { self.cells_with_pii as f32 / self.analyzed as f32 }
    }
}

/// Result for the whole table: one analysis per column and the spans of every analyzed cell
/// (`spans[row][col]`).
pub struct TableAnalysis {
    pub columns: Vec<ColumnAnalysis>,
    pub spans: Vec<Vec<Vec<Span>>>,
}

/// Analyzes `rows` (the preview) column by column. Without an engine, only column names are used.
/// `progress(fraction, message)` reports progress.
pub fn analyze_table(
    engine: Option<&PiiEngine>,
    headers: &[String],
    rows: &[Vec<String>],
    labels: &[&str],
    threshold: f32,
    cancel: Option<&AtomicBool>,
    progress: &mut dyn FnMut(f32, String),
) -> Result<TableAnalysis> {
    let ncols = headers.len();
    let mut spans = vec![vec![Vec::new(); ncols]; rows.len()];
    let mut columns = Vec::with_capacity(ncols);

    for (c, header) in headers.iter().enumerate() {
        let texts: Vec<&str> = rows.iter().map(|r| r.get(c).map_or("", |s| s.as_str())).collect();
        let base = c as f32 / ncols as f32;
        progress(base, format!("Analyzing column \"{header}\" ({}/{ncols})", c + 1));
        let col_spans = match engine {
            Some(e) => e.detect(&texts, Some(header), labels, threshold, cancel, &mut |done, total| {
                progress(
                    base + done as f32 / total.max(1) as f32 / ncols as f32,
                    format!("Analyzing column \"{header}\" ({}/{ncols})", c + 1),
                )
            })?,
            None => vec![Vec::new(); texts.len()],
        };
        columns.push(summarize(header, &texts, &col_spans));
        for (r, s) in col_spans.into_iter().enumerate() {
            spans[r][c] = s;
        }
    }
    progress(1.0, "Analysis finished".into());
    Ok(TableAnalysis { columns, spans })
}

/// Turns the spans found in one column into a [`ColumnAnalysis`].
pub fn summarize(header: &str, texts: &[&str], spans: &[Vec<Span>]) -> ColumnAnalysis {
    let mut analyzed = 0;
    let mut with_pii = 0;
    let mut words = 0usize; // words with at least two letters
    let mut whole_cell = 0usize; // cells whose main PII span covers most of the cell
    let mut chars = 0usize;
    let mut score_sum = 0.0f32;
    let mut score_n = 0usize;
    let mut counts: HashMap<String, usize> = HashMap::new();

    for (text, cell_spans) in texts.iter().zip(spans) {
        let t = text.trim();
        if t.is_empty() {
            continue;
        }
        analyzed += 1;
        words += t
            .split_whitespace()
            .filter(|w| w.chars().filter(|c| c.is_alphabetic()).count() >= 2)
            .count();
        chars += t.chars().count();
        if cell_spans.is_empty() {
            continue;
        }
        with_pii += 1;
        for s in cell_spans {
            score_sum += s.score;
            score_n += 1;
        }
        // The cell's main type is the label of its longest merged span.
        if let Some(main) = merge_spans(cell_spans).into_iter().max_by_key(|s| s.end - s.start) {
            if (main.end - main.start) as f32 >= 0.7 * t.len() as f32 {
                whole_cell += 1;
            }
            *counts.entry(main.label).or_default() += 1;
        }
    }

    let mut label_counts: Vec<(String, usize)> = counts.into_iter().collect();
    label_counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    // Free text: sentences rather than values, and the PII is only part of the cell.
    let free_text = analyzed > 0
        && (words as f32 / analyzed as f32 >= 5.0 || chars as f32 / analyzed as f32 >= 60.0)
        && (with_pii == 0 || (whole_cell as f32) < 0.8 * with_pii as f32);
    let coverage = if analyzed == 0 { 0.0 } else { with_pii as f32 / analyzed as f32 };
    let hint = header_hint(header);

    let (label, source, suggested) = if with_pii > 0 && (free_text || coverage >= MASK_COVERAGE) {
        let label = label_counts.first().map(|(l, _)| l.clone());
        let action = if free_text {
            Action::Scrub
        } else if label.as_deref().is_some_and(|l| ID_LABELS.contains(&l)) {
            Action::Pseudonymize
        } else {
            Action::Mask
        };
        (label, Source::Model, action)
    } else if let Some(h) = hint {
        (Some(h.to_string()), Source::Header, Action::Mask)
    } else if with_pii > 0 {
        // A few hits in a structured column: report them, but keep the column by default.
        (label_counts.first().map(|(l, _)| l.clone()), Source::Model, Action::Keep)
    } else {
        (None, Source::None, Action::Keep)
    };

    ColumnAnalysis {
        label,
        source,
        analyzed,
        cells_with_pii: with_pii,
        avg_score: if score_n == 0 { 0.0 } else { score_sum / score_n as f32 },
        label_counts,
        free_text,
        suggested,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sp(start: usize, end: usize, label: &str) -> Span {
        Span { start, end, label: label.into(), score: 0.9 }
    }

    #[test]
    fn structured_column_is_masked() {
        let texts = ["a@x.com", "b@y.org", "", "c@z.net"];
        let spans = vec![vec![sp(0, 7, "email")], vec![sp(0, 7, "email")], vec![], vec![]];
        let a = summarize("contact", &texts, &spans);
        assert_eq!(a.analyzed, 3);
        assert_eq!(a.cells_with_pii, 2);
        assert_eq!(a.label.as_deref(), Some("email"));
        assert_eq!(a.suggested, Action::Mask);
        assert_eq!(a.source, Source::Model);
    }

    #[test]
    fn spaced_values_are_not_free_text() {
        let iban = "FR76 3000 6000 0112 3456 7890 189";
        let texts = [iban, iban];
        let spans = vec![vec![sp(0, iban.len(), "iban")], vec![sp(0, iban.len(), "iban")]];
        let a = summarize("iban", &texts, &spans);
        assert!(!a.free_text);
        assert_eq!(a.suggested, Action::Mask);
    }

    #[test]
    fn id_column_is_pseudonymized() {
        let texts = ["C-1", "C-2"];
        let spans = vec![vec![sp(0, 3, "account_id")], vec![sp(0, 3, "account_id")]];
        assert_eq!(summarize("customer", &texts, &spans).suggested, Action::Pseudonymize);
    }

    #[test]
    fn free_text_is_scrubbed() {
        let t = "Customer Jane Roe called about her order and asked for a refund today";
        let texts = [t, "Nothing personal in this note at all, just a product question here"];
        let spans = vec![vec![sp(9, 17, "full_name")], vec![]];
        let a = summarize("notes", &texts, &spans);
        assert!(a.free_text);
        assert_eq!(a.suggested, Action::Scrub);
    }

    #[test]
    fn header_hint_without_hits() {
        let a = summarize("email", &["x"], &[vec![]]);
        assert_eq!(a.source, Source::Header);
        assert_eq!(a.suggested, Action::Mask);
        let b = summarize("quantity", &["5"], &[vec![]]);
        assert_eq!(b.source, Source::None);
        assert_eq!(b.suggested, Action::Keep);
    }

    #[test]
    fn sparse_hits_are_kept() {
        let texts: Vec<&str> = (0..10).map(|_| "Electronics").collect();
        let mut spans = vec![vec![]; 10];
        spans[0] = vec![sp(0, 11, "city")];
        let a = summarize("category", &texts, &spans);
        assert_eq!(a.suggested, Action::Keep);
        assert_eq!(a.label.as_deref(), Some("city"));
    }
}
