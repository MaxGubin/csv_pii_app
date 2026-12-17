use anyhow::Result;
use candle_core::Device;
use gliner2::config::ModelFiles;
use gliner2::{CandleExtractor, ExtractOptions, ExtractorConfig, SchemaTransformer, extract_with_schema};
use std::path::PathBuf;
use std::time::Instant;

const PII_LABELS: &[&str] = &[
    "person",
    "full_name",
    "first_name",
    "middle_name",
    "last_name",
    "date_of_birth",
    "email",
    "phone_number",
    "address",
    "street_address",
    "city",
    "state_or_region",
    "postal_code",
    "country",
    "government_id",
    "national_id_number",
    "passport_number",
    "drivers_license_number",
    "license_number",
    "tax_id",
    "tax_number",
    "bank_account",
    "account_number",
    "routing_number",
    "iban",
    "payment_card",
    "card_number",
    "card_expiry",
    "card_cvv",
    "username",
    "ip_address",
    "account_id",
    "sensitive_account_id",
    "password",
    "secret",
    "api_key",
    "access_token",
    "recovery_code",
    "sensitive_date",
    "document_date",
    "expiration_date",
    "transaction_date",
];

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: &str| -> String {
        args.iter().position(|a| a == k).map(|i| args[i + 1].clone()).unwrap_or(d.to_string())
    };
    let device_s = get("--device", "cpu");
    let iters: usize = get("--iters", "15").parse()?;
    let warmup: usize = get("--warmup", "3").parse()?;
    let repeat: usize = get("--repeat-text", "1").parse()?;
    let base = get("--text", "Hi, I'm Jean Dupont, email jean.dupont@acme.fr, call +33 6 12 34 56 78.");
    let text = vec![base.as_str(); repeat].join(" ");
    let dir = PathBuf::from(get("--model-dir", ""));

    let files = ModelFiles {
        config: dir.join("config.json"),
        encoder_config: dir.join("encoder_config/config.json"),
        tokenizer: dir.join("tokenizer.json"),
        weights: dir.join("model.safetensors"),
    };
    let config: ExtractorConfig = serde_json::from_str(&std::fs::read_to_string(&files.config)?)?;
    let processor = SchemaTransformer::new(files.tokenizer.to_str().unwrap())?;
    let vocab = processor.tokenizer.get_vocab_size(true);

    let device = match device_s.as_str() {
        "cuda" => Device::new_cuda(0)?,
        _ => Device::Cpu,
    };
    let t0 = Instant::now();
    let engine = CandleExtractor::load(&files, config, vocab, &device)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut s = gliner2::create_schema();
    s.entities(gliner2::EntityTypesInput::Many(PII_LABELS.iter().map(|s| s.to_string()).collect()));
    let (schema, meta) = s.build();
    let opts = ExtractOptions {
        threshold: 0.5,
        format_results: true,
        include_confidence: true,
        include_spans: true,
        max_len: None,
        batch_size: 1,
    };
    let ntok = processor.transform_extract(&text, &schema, None)?.input_ids.len();

    let mut first_ms = 0.0;
    let mut out = None;
    for i in 0..warmup {
        let t = Instant::now();
        out = Some(extract_with_schema(&engine, &processor, &text, &schema, &meta, &opts)?);
        if i == 0 { first_ms = t.elapsed().as_secs_f64() * 1e3; }
    }
    let mut times = Vec::new();
    for _ in 0..iters {
        let t = Instant::now();
        out = Some(extract_with_schema(&engine, &processor, &text, &schema, &meta, &opts)?);
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[times.len() / 2];
    println!(
        "SUMMARY device={device_s} tokens={ntok} load={load_ms:.0}ms first={first_ms:.1}ms iters={iters} min={:.1}ms median={med:.1}ms max={:.1}ms",
        times[0], times[times.len() - 1]
    );
    if repeat == 1 {
        println!("{}", serde_json::to_string_pretty(&out.unwrap())?);
    }
    Ok(())
}
