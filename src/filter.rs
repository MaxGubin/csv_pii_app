//! What happens to a cell value: the per-column actions and their options.

use crate::engine::Span;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Action {
    /// Leave the value as it is.
    Keep,
    /// Replace letters and digits with the mask character, keeping punctuation and the domain of
    /// email addresses.
    Mask,
    /// Replace the whole value with a placeholder.
    Redact,
    /// Replace only the detected PII inside the text (for free-text columns).
    Scrub,
    /// Replace the value with a stable hash, so rows can still be joined and counted.
    Pseudonymize,
    /// Remove the column from the output.
    Drop,
}

impl Action {
    pub const ALL: [Action; 6] = [
        Action::Keep,
        Action::Mask,
        Action::Redact,
        Action::Scrub,
        Action::Pseudonymize,
        Action::Drop,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Action::Keep => "Keep",
            Action::Mask => "Mask",
            Action::Redact => "Redact",
            Action::Scrub => "Scrub PII in text",
            Action::Pseudonymize => "Pseudonymize",
            Action::Drop => "Drop column",
        }
    }

    pub fn help(self) -> &'static str {
        match self {
            Action::Keep => "Leave the values unchanged.",
            Action::Mask => {
                "Replace letters and digits with the mask character. Punctuation and the domain \
                 of email addresses stay, so the format is still recognizable."
            }
            Action::Redact => "Replace every value with a placeholder.",
            Action::Scrub => {
                "Run the model on every cell and replace only the PII it finds, e.g. \
                 \"Call [PHONE_NUMBER]\". Best for free-text columns; slower on export."
            }
            Action::Pseudonymize => {
                "Replace each value with a stable hash. Equal values get equal pseudonyms, so \
                 you can still join and count. Uses the salt from the settings."
            }
            Action::Drop => "Leave the column out of the exported file.",
        }
    }

    /// True if exporting with this action needs the model.
    pub fn needs_model(self) -> bool {
        self == Action::Scrub
    }
}

/// How a redacted value or scrubbed span is replaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RedactStyle {
    /// `[EMAIL]`, `[PHONE_NUMBER]`, ...
    Label,
    /// `[REDACTED]`
    Generic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterOptions {
    pub mask_char: char,
    /// Number of trailing letters/digits left visible when masking (e.g. 4 for card numbers).
    pub keep_last: usize,
    pub redact_style: RedactStyle,
    /// Secret mixed into pseudonyms. Keep it to reproduce the same pseudonyms later.
    pub salt: String,
}

impl Default for FilterOptions {
    fn default() -> Self {
        Self {
            mask_char: '*',
            keep_last: 0,
            redact_style: RedactStyle::Label,
            salt: random_salt(),
        }
    }
}

/// A fresh random salt (16 hex characters).
pub fn random_salt() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut h = RandomState::new().build_hasher();
    h.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0),
    );
    format!("{:016x}", h.finish())
}

/// Applies `action` to one cell. `label` is the column's detected PII type; `spans` are the
/// PII spans found in this cell (needed for [`Action::Scrub`]). Returns `None` for
/// [`Action::Drop`].
pub fn apply(
    action: Action,
    value: &str,
    label: Option<&str>,
    spans: &[Span],
    opts: &FilterOptions,
) -> Option<String> {
    Some(match action {
        Action::Keep => value.to_string(),
        Action::Drop => return None,
        _ if value.trim().is_empty() => value.to_string(),
        Action::Mask => mask(value, opts.mask_char, opts.keep_last),
        Action::Redact => placeholder(label, opts.redact_style),
        Action::Scrub => scrub(value, spans, opts.redact_style),
        Action::Pseudonymize => pseudonymize(value, label, &opts.salt),
    })
}

/// Masks letters and digits. Email addresses keep their domain; `keep_last` trailing letters or
/// digits stay visible.
pub fn mask(value: &str, mask_char: char, keep_last: usize) -> String {
    let (local, domain) = match value.find('@') {
        Some(at) if value[at + 1..].contains('.') && !value[..at].contains(char::is_whitespace) => {
            (&value[..at], &value[at..])
        }
        _ => (value, ""),
    };
    let total = local.chars().filter(|c| c.is_alphanumeric()).count();
    let visible_from = if domain.is_empty() { total.saturating_sub(keep_last) } else { total };
    let mut seen = 0;
    let mut out: String = local
        .chars()
        .map(|c| {
            if c.is_alphanumeric() {
                seen += 1;
                if seen > visible_from { c } else { mask_char }
            } else {
                c
            }
        })
        .collect();
    out.push_str(domain);
    out
}

/// `[EMAIL]` or `[REDACTED]`.
pub fn placeholder(label: Option<&str>, style: RedactStyle) -> String {
    match (style, label) {
        (RedactStyle::Label, Some(l)) => format!("[{}]", l.to_uppercase()),
        _ => "[REDACTED]".to_string(),
    }
}

/// A stable pseudonym such as `EMAIL_3f9a2c1b77de`.
pub fn pseudonymize(value: &str, label: Option<&str>, salt: &str) -> String {
    let mut h = Sha256::new();
    h.update(salt.as_bytes());
    h.update([0u8]);
    h.update(value.trim().to_lowercase().as_bytes());
    let digest = h.finalize();
    let hex: String = digest.iter().take(6).map(|b| format!("{b:02x}")).collect();
    format!("{}_{hex}", pseudonym_prefix(label))
}

/// Short prefix for pseudonyms of a PII type.
fn pseudonym_prefix(label: Option<&str>) -> String {
    let Some(l) = label else { return "ID".into() };
    let short = match l {
        "person" | "full_name" | "first_name" | "middle_name" | "last_name" => "NAME",
        "phone_number" => "PHONE",
        "account_id" | "sensitive_account_id" | "account_number" | "bank_account" => "ACCT",
        "username" => "USER",
        "ip_address" => "IP",
        "payment_card" | "card_number" | "card_expiry" | "card_cvv" => "CARD",
        "street_address" | "address" => "ADDR",
        l if l.ends_with("_date") || l == "date_of_birth" => "DATE",
        l if l.ends_with("_id") || l.ends_with("_number") => "ID",
        l => return l.to_uppercase(),
    };
    short.into()
}

/// Replaces the given spans in `text`. Overlapping spans are merged; the merged span takes the
/// label of its longest (then highest-scoring) part.
pub fn scrub(text: &str, spans: &[Span], style: RedactStyle) -> String {
    let merged = merge_spans(spans);
    let mut out = String::with_capacity(text.len());
    let mut pos = 0;
    for s in merged {
        if s.start < pos || s.end > text.len() {
            continue;
        }
        out.push_str(&text[pos..s.start]);
        out.push_str(&placeholder(Some(&s.label), style));
        pos = s.end;
    }
    out.push_str(&text[pos..]);
    out
}

/// Merges overlapping spans (see [`scrub`]). The result is sorted and non-overlapping.
pub fn merge_spans(spans: &[Span]) -> Vec<Span> {
    let mut sorted: Vec<&Span> = spans.iter().collect();
    sorted.sort_by(|a, b| a.start.cmp(&b.start).then(b.end.cmp(&a.end)));
    let mut out: Vec<(Span, usize, f32)> = Vec::new(); // (merged span, best part length, best score)
    for s in sorted {
        let len = s.end - s.start;
        match out.last_mut() {
            Some((m, best_len, best_score)) if s.start < m.end => {
                m.end = m.end.max(s.end);
                if len > *best_len || (len == *best_len && s.score > *best_score) {
                    m.label = s.label.clone();
                    *best_len = len;
                    *best_score = s.score;
                }
                m.score = m.score.max(s.score);
            }
            _ => out.push((s.clone(), len, s.score)),
        }
    }
    out.into_iter().map(|(s, _, _)| s).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: usize, end: usize, label: &str, score: f32) -> Span {
        Span { start, end, label: label.into(), score }
    }

    fn opts() -> FilterOptions {
        FilterOptions { salt: "salt".into(), ..Default::default() }
    }

    #[test]
    fn mask_keeps_format() {
        assert_eq!(mask("123-45-6789", '*', 0), "***-**-****");
        assert_eq!(mask("john.doe@example.com", '*', 0), "****.***@example.com");
        assert_eq!(mask("1111-2222-3333-4444", '*', 4), "****-****-****-4444");
        assert_eq!(mask("Jean Dupont", '#', 0), "#### ######");
        assert_eq!(mask("Zoë", '*', 0), "***");
        // "@" without a domain is not treated as an email address.
        assert_eq!(mask("@handle", '*', 0), "@******");
    }

    #[test]
    fn redact_and_pseudonymize() {
        let o = opts();
        assert_eq!(apply(Action::Redact, "x", Some("email"), &[], &o).unwrap(), "[EMAIL]");
        let o2 = FilterOptions { redact_style: RedactStyle::Generic, ..opts() };
        assert_eq!(apply(Action::Redact, "x", Some("email"), &[], &o2).unwrap(), "[REDACTED]");
        let a = pseudonymize("Bob@Example.com ", Some("email"), "s1");
        assert_eq!(a, pseudonymize("bob@example.com", Some("email"), "s1"));
        assert_ne!(a, pseudonymize("bob@example.com", Some("email"), "s2"));
        assert!(a.starts_with("EMAIL_") && a.len() == "EMAIL_".len() + 12);
        assert!(pseudonymize("T-1", Some("sensitive_account_id"), "s").starts_with("ACCT_"));
        assert!(pseudonymize("x", Some("passport_number"), "s").starts_with("ID_"));
        assert!(pseudonymize("x", None, "s").starts_with("ID_"));
        assert_eq!(apply(Action::Drop, "x", None, &[], &o), None);
        assert_eq!(apply(Action::Mask, "  ", None, &[], &o).unwrap(), "  ");
    }

    #[test]
    fn scrub_replaces_and_merges() {
        let text = "Hi, I'm Jean Dupont, email jean.dupont@acme.fr.";
        let spans = [
            span(8, 19, "full_name", 0.99),
            span(8, 12, "first_name", 0.99),
            span(13, 19, "last_name", 0.98),
            span(27, 46, "email", 1.0),
        ];
        assert_eq!(
            scrub(text, &spans, RedactStyle::Label),
            "Hi, I'm [FULL_NAME], email [EMAIL]."
        );
        assert_eq!(
            scrub(text, &spans, RedactStyle::Generic),
            "Hi, I'm [REDACTED], email [REDACTED]."
        );
        assert_eq!(scrub(text, &[], RedactStyle::Label), text);
    }

    #[test]
    fn merge_partial_overlap() {
        let m = merge_spans(&[span(0, 5, "a", 0.5), span(3, 10, "b", 0.6), span(12, 14, "c", 1.0)]);
        assert_eq!(m.len(), 2);
        assert_eq!((m[0].start, m[0].end, m[0].label.as_str()), (0, 10, "b"));
    }
}
