//! PII detection with the GLiNER2 PII model running on Candle (CPU or CUDA).
//!
//! The model reads at most 512 tokens, and the prompt with the entity labels takes a large part of
//! that. Short texts (typical CSV cells) are therefore *packed*: several cells of the same column
//! are joined into one model input, and the detected spans are mapped back to their cells. Texts
//! that are too long are split into chunks at whitespace. This cuts the number of model calls by
//! one or two orders of magnitude compared with one call per cell.

use anyhow::{Context, Result, bail};
use candle_core::Device;
use gliner2::config::ModelFiles;
use gliner2::schema::{ExtractionMetadata, ExtractionSchema};
use gliner2::{
    BatchSchemaMode, CandleExtractor, EntityTypesInput, ExtractOptions, ExtractorConfig,
    SchemaTransformer, batch_extract_streaming,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// Hugging Face repository of the PII model.
pub const MODEL_REPO: &str = "fastino/gliner2-privacy-filter-PII-multi";
/// Environment variable that points at a local copy of the model.
pub const MODEL_DIR_ENV: &str = "CSV_PII_MODEL_DIR";

/// Maximum number of tokens the encoder accepts.
const MAX_TOKENS: usize = 512;
/// Safety margin below [`MAX_TOKENS`].
const TOKEN_MARGIN: usize = 8;
/// Joins packed cells. `|` becomes its own word for the model, which keeps cells apart.
const SEPARATOR: &str = "\n|\n";

/// A detected PII span. Offsets are byte offsets into the analyzed text.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub label: String,
    pub score: f32,
}

/// Which device to run the model on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePref {
    /// CUDA GPU 0 if this build has CUDA support and a GPU is present, otherwise CPU.
    Auto,
    Cpu,
    Cuda,
}

impl std::str::FromStr for DevicePref {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" | "gpu" => Ok(Self::Cuda),
            _ => bail!("unknown device '{s}' (expected auto, cpu or cuda)"),
        }
    }
}

pub struct PiiEngine {
    extractor: CandleExtractor,
    processor: SchemaTransformer,
    device_name: String,
    is_gpu: bool,
    model_dir: PathBuf,
}

impl PiiEngine {
    /// Loads the model from `model_dir`, from `$CSV_PII_MODEL_DIR`, or from the Hugging Face
    /// cache (downloading it on first use), in that order.
    pub fn load(model_dir: Option<&Path>, pref: DevicePref) -> Result<Self> {
        let files = resolve_model_files(model_dir)?;
        let model_dir = files
            .weights
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        let config: ExtractorConfig = serde_json::from_str(
            &std::fs::read_to_string(&files.config)
                .with_context(|| format!("read {}", files.config.display()))?,
        )
        .context("parse model config.json")?;
        let processor = SchemaTransformer::new(&files.tokenizer.to_string_lossy())?;
        let vocab = processor.tokenizer.get_vocab_size(true);

        let device = match pref {
            DevicePref::Cpu => Device::Cpu,
            DevicePref::Cuda => cuda_device().context("CUDA device 0 is not available")?,
            DevicePref::Auto => cuda_device().unwrap_or(Device::Cpu),
        };
        let is_gpu = device.is_cuda();
        let device_name = if is_gpu { "GPU (CUDA)" } else { "CPU" }.to_string();
        let extractor = CandleExtractor::load(&files, config, vocab, &device)?;
        Ok(Self {
            extractor,
            processor,
            device_name,
            is_gpu,
            model_dir,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn is_gpu(&self) -> bool {
        self.is_gpu
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// Detects PII in every text. Returns one list of spans per input text, with byte offsets
    /// into that text. Empty texts get no spans. `context` (typically the column name) is put in
    /// front of every model input to tell the model what the values are; nothing is detected in
    /// it. `progress(done, total)` is called after each model batch; setting `cancel` stops the
    /// work with an error.
    pub fn detect(
        &self,
        texts: &[&str],
        context: Option<&str>,
        labels: &[&str],
        threshold: f32,
        cancel: Option<&AtomicBool>,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Vec<Vec<Span>>> {
        let mut result = vec![Vec::new(); texts.len()];
        if labels.is_empty() || texts.iter().all(|t| t.trim().is_empty()) {
            progress(1, 1);
            return Ok(result);
        }
        let (schema, meta) = build_schema(labels);
        let prefix = context_prefix(context);
        let packs = self.pack(texts, &prefix, &schema)?;
        let pack_texts: Vec<String> = packs.iter().map(|p| p.text.clone()).collect();

        let opts = ExtractOptions {
            threshold,
            format_results: true,
            include_confidence: true,
            include_spans: true,
            max_len: None,
            batch_size: if self.is_gpu { 8 } else { 1 },
        };
        let total = pack_texts.len();
        let mut outputs: Vec<serde_json::Value> = Vec::with_capacity(total);
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            batch_extract_streaming(
                &self.extractor,
                &self.processor,
                &pack_texts,
                BatchSchemaMode::Shared {
                    schema: &schema,
                    meta: &meta,
                },
                &opts,
                |_, batch| {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        bail!("cancelled");
                    }
                    for out in batch {
                        outputs.push(serde_json::to_value(out)?);
                    }
                    progress(outputs.len(), total);
                    Ok(())
                },
            )
        }));
        match run {
            Ok(r) => r?,
            Err(p) => bail!("model inference panicked: {}", panic_message(&p)),
        }

        for (pack, out) in packs.iter().zip(&outputs) {
            for span in parse_spans(out, &pack.text) {
                pack.assign(span, texts, &mut result);
            }
        }
        for spans in &mut result {
            spans.sort_by(|a, b| a.start.cmp(&b.start).then(b.end.cmp(&a.end)));
        }
        Ok(result)
    }

    /// Number of tokens the model input for `text` needs (prompt included).
    fn token_count(&self, text: &str, schema: &ExtractionSchema) -> Result<usize> {
        Ok(self
            .processor
            .transform_extract(text, schema, None)?
            .input_ids
            .len())
    }

    /// Splits texts into chunks that fit the model and packs them into model inputs.
    fn pack(&self, texts: &[&str], prefix: &str, schema: &ExtractionSchema) -> Result<Vec<Pack>> {
        let base = self.token_count(prefix, schema)?;
        let limit = MAX_TOKENS - TOKEN_MARGIN;
        if base + 16 > limit {
            bail!("too many entity types selected: the prompt alone needs {base} tokens");
        }
        let budget = limit - base;

        // 1. Segments: whole texts, or chunks of texts that are too long on their own.
        let mut segments: Vec<Segment> = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            if text.trim().is_empty() {
                continue;
            }
            let clean = sanitize(text);
            let n = self.text_tokens(&clean);
            if n <= budget {
                segments.push(Segment { text_idx: i, offset: 0, text: clean, tokens: n });
            } else {
                for (offset, chunk) in split_long(&clean, n, budget) {
                    let tokens = self.text_tokens(&chunk);
                    segments.push(Segment { text_idx: i, offset, text: chunk, tokens });
                }
            }
        }

        // 2. Greedy packing, then an exact check of each pack (halving it if it is too long).
        let mut packs = Vec::new();
        let mut cur: Vec<Segment> = Vec::new();
        let mut cur_tokens = 0;
        for seg in segments {
            let cost = seg.tokens + 1;
            if !cur.is_empty() && cur_tokens + cost > budget {
                packs.push(std::mem::take(&mut cur));
                cur_tokens = 0;
            }
            cur_tokens += cost;
            cur.push(seg);
        }
        if !cur.is_empty() {
            packs.push(cur);
        }

        let mut out = Vec::new();
        let mut stack: Vec<Vec<Segment>> = packs.into_iter().rev().collect();
        while let Some(segs) = stack.pop() {
            let pack = Pack::new(prefix, segs);
            if pack.parts.len() > 1 && self.token_count(&pack.text, schema)? > limit {
                let mut segs = pack.into_segments();
                let right = segs.split_off(segs.len() / 2);
                stack.push(right);
                stack.push(segs);
            } else {
                out.push(pack);
            }
        }
        Ok(out)
    }

    fn text_tokens(&self, text: &str) -> usize {
        // Tokenizing the text as a whole is close to the model's word-by-word tokenization;
        // `pack` verifies the exact count afterwards.
        self.processor
            .tokenizer
            .encode(text, false)
            .map(|e| e.len() + text.split_whitespace().count() / 8 + 1)
            .unwrap_or(text.len())
    }
}

/// CUDA device 0. The CUDA libraries are loaded at run time (cudarc "dynamic-loading"), so check
/// that they are there first: a missing library would otherwise panic on first use.
#[cfg(feature = "cuda")]
pub fn cuda_device() -> Result<Device> {
    use candle_core::cuda_backend::cudarc;
    // SAFETY: each call only tries to load the library (libloading) and reports whether it could.
    let libs = unsafe {
        [
            ("NVIDIA driver (nvcuda / libcuda)", cudarc::driver::sys::is_culib_present()),
            ("cuBLAS", cudarc::cublas::sys::is_culib_present()),
            ("cuBLASLt", cudarc::cublaslt::sys::is_culib_present()),
            ("cuRAND", cudarc::curand::sys::is_culib_present()),
        ]
    };
    let missing: Vec<&str> = libs.iter().filter(|(_, ok)| !ok).map(|(name, _)| *name).collect();
    if !missing.is_empty() {
        bail!("not found: {}", missing.join(", "));
    }
    let device = Device::new_cuda(0)?;
    // A tiny computation loads the kernels and cuBLAS now, so that a driver too old for this
    // build fails here (and the CPU is used) instead of in the middle of an analysis.
    let check = std::panic::catch_unwind(|| -> candle_core::Result<f32> {
        let a = candle_core::Tensor::ones((4, 4), candle_core::DType::F32, &device)?;
        a.matmul(&a)?.sum_all()?.to_scalar::<f32>()
    });
    match check {
        Ok(Ok(v)) if v == 64.0 => Ok(device),
        Ok(Ok(v)) => bail!("GPU self-test returned {v} instead of 64"),
        Ok(Err(e)) => bail!("GPU self-test failed (is the NVIDIA driver too old?): {e}"),
        Err(_) => bail!("GPU self-test crashed"),
    }
}

#[cfg(not(feature = "cuda"))]
pub fn cuda_device() -> Result<Device> {
    bail!("this build has no CUDA support")
}

/// Folder name of the bundled model, next to the executable (as the installer lays it out).
pub const BUNDLED_MODEL_DIR: &str = "model";

/// Looks up the model files, in this order: the explicit folder, `$CSV_PII_MODEL_DIR`, a `model`
/// folder next to the executable, the Hugging Face cache, and (with the `download` feature) a
/// download from the Hugging Face Hub.
fn resolve_model_files(model_dir: Option<&Path>) -> Result<ModelFiles> {
    let explicit = model_dir
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os(MODEL_DIR_ENV).map(PathBuf::from));
    if let Some(dir) = explicit {
        return model_files_in(&dir);
    }
    if let Some(dir) = bundled_model_dir() {
        if let Ok(files) = model_files_in(&dir) {
            return Ok(files);
        }
    }
    if let Some(files) = cached_model_files() {
        return Ok(files);
    }
    download_model()
}

/// The model files in `dir`, or an error naming the first missing one.
fn model_files_in(dir: &Path) -> Result<ModelFiles> {
    let files = ModelFiles {
        config: dir.join("config.json"),
        encoder_config: dir.join("encoder_config").join("config.json"),
        tokenizer: dir.join("tokenizer.json"),
        weights: dir.join("model.safetensors"),
    };
    for f in [&files.config, &files.encoder_config, &files.tokenizer, &files.weights] {
        if !f.is_file() {
            bail!("model file missing: {}", f.display());
        }
    }
    Ok(files)
}

/// `<folder of the executable>/model`.
fn bundled_model_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    Some(exe.parent()?.join(BUNDLED_MODEL_DIR))
}

/// The model in the Hugging Face cache (`$HF_HUB_CACHE`, `$HF_HOME/hub` or
/// `~/.cache/huggingface/hub`), if a complete copy is there.
fn cached_model_files() -> Option<ModelFiles> {
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
        .or_else(|| {
            let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
            Some(PathBuf::from(home).join(".cache").join("huggingface").join("hub"))
        })?;
    let repo = hub.join(format!("models--{}", MODEL_REPO.replace('/', "--")));
    let main = std::fs::read_to_string(repo.join("refs").join("main")).ok();
    let mut candidates: Vec<PathBuf> = main
        .map(|rev| repo.join("snapshots").join(rev.trim()))
        .into_iter()
        .collect();
    if let Ok(entries) = std::fs::read_dir(repo.join("snapshots")) {
        candidates.extend(entries.flatten().map(|e| e.path()));
    }
    candidates.iter().find_map(|dir| model_files_in(dir).ok())
}

#[cfg(feature = "download")]
fn download_model() -> Result<ModelFiles> {
    gliner2::config::download_model(MODEL_REPO)
        .with_context(|| format!("could not find or download the model {MODEL_REPO}"))
}

#[cfg(not(feature = "download"))]
fn download_model() -> Result<ModelFiles> {
    let place = bundled_model_dir()
        .map(|d| d.display().to_string())
        .unwrap_or_else(|| BUNDLED_MODEL_DIR.to_string());
    bail!(
        "model not found: expected it in {place}, in ${MODEL_DIR_ENV}, or in the Hugging Face cache \
         (this build does not download)"
    )
}

/// `"ticket_id:\n|\n"` for context `ticket_id`; empty without context.
fn context_prefix(context: Option<&str>) -> String {
    match context.map(|c| sanitize(c.trim())) {
        Some(c) if !c.is_empty() => format!("{c}:{SEPARATOR}"),
        _ => String::new(),
    }
}

fn build_schema(labels: &[&str]) -> (ExtractionSchema, ExtractionMetadata) {
    let mut s = gliner2::create_schema();
    s.entities(EntityTypesInput::Many(labels.iter().map(|l| l.to_string()).collect()));
    s.build()
}

/// Makes a text safe for gliner2, keeping every character's byte length.
///
/// gliner2 finds word offsets in a lowercased copy of the text and uses them on the original.
/// Characters whose lowercase form has a different UTF-8 length (such as 'İ') would shift those
/// offsets, so they are replaced by a stand-in of the same length. Line breaks become spaces so
/// that they cannot be confused with the pack separator.
fn sanitize(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c == '\n' || c == '\r' {
                return ' ';
            }
            let lower_len: usize = c.to_lowercase().map(char::len_utf8).sum();
            if lower_len == c.len_utf8() {
                c
            } else {
                match c.len_utf8() {
                    1 => 'x',
                    2 => 'é',
                    3 => '€',
                    _ => '𝐀',
                }
            }
        })
        .collect()
}

/// Splits a text that is too long for one model input into chunks at whitespace.
/// Returns `(byte offset, chunk)` pairs.
fn split_long(text: &str, tokens: usize, budget: usize) -> Vec<(usize, String)> {
    let target = ((text.len() as f64) * (budget as f64) / (tokens as f64) * 0.8).max(16.0) as usize;
    let mut out = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + target).min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        if end < text.len() {
            // Break at the last whitespace in the second half of the chunk, if there is one.
            if let Some(ws) = text[start..end].rfind(char::is_whitespace) {
                if ws > (end - start) / 2 {
                    end = start + ws;
                }
            }
        }
        if end <= start {
            end = text[start..].char_indices().nth(1).map_or(text.len(), |(i, _)| start + i);
        }
        out.push((start, text[start..end].to_string()));
        start = end;
    }
    out
}

struct Segment {
    text_idx: usize,
    offset: usize,
    text: String,
    tokens: usize,
}

/// Several segments joined into one model input.
struct Pack {
    text: String,
    /// (start in pack, end in pack, segment)
    parts: Vec<(usize, usize, Segment)>,
}

impl Pack {
    fn new(prefix: &str, segments: Vec<Segment>) -> Self {
        let mut text = prefix.to_string();
        let mut parts = Vec::with_capacity(segments.len());
        for (i, seg) in segments.into_iter().enumerate() {
            if i > 0 {
                text.push_str(SEPARATOR);
            }
            let start = text.len();
            text.push_str(&seg.text);
            parts.push((start, text.len(), seg));
        }
        Self { text, parts }
    }

    fn into_segments(self) -> Vec<Segment> {
        self.parts.into_iter().map(|(_, _, s)| s).collect()
    }

    /// Maps a span found in the pack back to its original text, trimming it to the segment.
    fn assign(&self, span: Span, texts: &[&str], result: &mut [Vec<Span>]) {
        let Some((pstart, pend, seg)) = self
            .parts
            .iter()
            .find(|(s, e, _)| span.start >= *s && span.start < *e)
        else {
            return;
        };
        let start = span.start - pstart + seg.offset;
        let end = span.end.min(*pend) - pstart + seg.offset;
        let original = texts[seg.text_idx];
        let (start, end) = trim_span(original, start, end);
        if start < end {
            result[seg.text_idx].push(Span { start, end, ..span });
        }
    }
}

/// Shrinks `[start, end)` to valid char boundaries without surrounding whitespace or separators.
fn trim_span(text: &str, mut start: usize, mut end: usize) -> (usize, usize) {
    end = end.min(text.len());
    while start < end && !text.is_char_boundary(start) {
        start += 1;
    }
    while end > start && !text.is_char_boundary(end) {
        end -= 1;
    }
    let s = &text[start..end];
    let trimmed_start = s.len() - s.trim_start().len();
    let trimmed_end = s.trim_end().len();
    (start + trimmed_start, start + trimmed_end.max(trimmed_start))
}

/// Reads the spans out of one gliner2 output (`{"entities": {label: [{start, end, confidence}]}}`).
fn parse_spans(out: &serde_json::Value, text: &str) -> Vec<Span> {
    let mut spans = Vec::new();
    let Some(entities) = out.get("entities").and_then(|e| e.as_object()) else {
        return spans;
    };
    for (label, list) in entities {
        for e in list.as_array().into_iter().flatten() {
            let (Some(start), Some(end)) = (
                e.get("start").and_then(|v| v.as_u64()),
                e.get("end").and_then(|v| v.as_u64()),
            ) else {
                continue;
            };
            let (start, end) = (start as usize, (end as usize).min(text.len()));
            if start >= end || !text.is_char_boundary(start) || !text.is_char_boundary(end) {
                continue;
            }
            let score = e.get("confidence").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            spans.push(Span {
                start,
                end,
                label: label.clone(),
                score,
            });
        }
    }
    spans
}

fn panic_message(p: &Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "unknown panic".into())
}

/// Convenience for errors from the engine thread.
pub fn describe_error(e: &anyhow::Error) -> String {
    let mut s = e.to_string();
    if let Some(c) = e.chain().nth(1) {
        s.push_str(&format!(": {c}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_keeps_byte_layout() {
        for s in ["İstanbul Straße", "line1\nline2\r\n", "Ⅻ ǅ ẞ test", "plain ascii"] {
            let c = sanitize(s);
            assert_eq!(c.len(), s.len(), "{s}");
            for (a, b) in s.char_indices().zip(c.char_indices()) {
                assert_eq!(a.0, b.0);
            }
            assert_eq!(c.to_lowercase().len(), c.len(), "{s}");
        }
    }

    #[test]
    fn split_long_covers_text() {
        let text = "word ".repeat(500) + "ünïcödé end";
        let chunks = split_long(&text, 1000, 300);
        assert!(chunks.len() > 1);
        let mut pos = 0;
        for (off, c) in &chunks {
            assert_eq!(*off, pos);
            pos += c.len();
        }
        assert_eq!(pos, text.len());
    }

    #[test]
    fn trim_span_strips_whitespace() {
        let t = "  John Smith  ";
        assert_eq!(trim_span(t, 0, t.len()), (2, 12));
        assert_eq!(trim_span(t, 1, 2), (2, 2));
    }

    #[test]
    fn pack_assign_maps_back() {
        let texts = ["Alice Smith", "bob@example.com"];
        let segs = vec![
            Segment { text_idx: 0, offset: 0, text: texts[0].into(), tokens: 3 },
            Segment { text_idx: 1, offset: 0, text: texts[1].into(), tokens: 5 },
        ];
        let pack = Pack::new("", segs);
        assert_eq!(pack.text, "Alice Smith\n|\nbob@example.com");
        let mut result = vec![Vec::new(); 2];
        let email_start = pack.text.find("bob").unwrap();
        pack.assign(
            Span { start: email_start, end: pack.text.len(), label: "email".into(), score: 0.9 },
            &texts,
            &mut result,
        );
        // A span that runs over the separator is cut at the end of its segment.
        pack.assign(
            Span { start: 6, end: email_start + 3, label: "last_name".into(), score: 0.8 },
            &texts,
            &mut result,
        );
        assert_eq!(&texts[1][result[1][0].start..result[1][0].end], "bob@example.com");
        assert_eq!(&texts[0][result[0][0].start..result[0][0].end], "Smith");
    }
}
