//! n4-llama-probe: smallest real use of the llama-cpp-2 crate (Rust binding of llama.cpp).
//! Loads a GGUF fully on the GPU, greedy-generates, prints text and prefill/decode speed.
//! usage: n4-llama-probe MODEL.gguf ["prompt"] [n_tokens]
use anyhow::{bail, Context, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::{send_logs_to_tracing, LogOptions};
use std::io::Write;
use std::num::NonZeroU32;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1) else { bail!("usage: n4-llama-probe MODEL.gguf [\"prompt\"] [n_tokens]") };
    let prompt = args.get(2).map(String::as_str).unwrap_or("The capital of Turkey is");
    let n_gen: i32 = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(64);

    send_logs_to_tracing(LogOptions::default().with_logs_enabled(false));
    let backend = LlamaBackend::init()?;
    let model = LlamaModel::load_from_file(&backend, path, &LlamaModelParams::default().with_n_gpu_layers(1000))
        .context("load model")?;
    let mut ctx = model
        .new_context(&backend, LlamaContextParams::default().with_n_ctx(NonZeroU32::new(2048)))
        .context("create context")?;

    let vocab = model.vocab();
    let tokens = vocab.tokenize(prompt.as_bytes(), true, true);
    let mut batch = LlamaBatch::new(512, 1);
    let last = tokens.len() as i32 - 1;
    for (i, t) in (0_i32..).zip(tokens.iter().copied()) {
        batch.add(t, i, &[0], i == last)?;
    }
    let t0 = Instant::now();
    ctx.decode(&mut batch).context("prefill")?;
    let prefill = t0.elapsed();

    let mut sampler = LlamaSampler::greedy();
    let mut out = std::io::stdout();
    write!(out, "{prompt}")?;
    let (mut n_cur, mut produced) = (batch.n_tokens(), 0);
    let t1 = Instant::now();
    while produced < n_gen {
        let tok = sampler.sample(&ctx, batch.n_tokens() - 1);
        sampler.accept(tok);
        if vocab.is_eog(tok) {
            break;
        }
        write!(out, "{}", String::from_utf8_lossy(&vocab.token_to_piece(tok, true, None)))?;
        out.flush()?;
        batch.clear();
        batch.add(tok, n_cur, &[0], true)?;
        n_cur += 1;
        produced += 1;
        ctx.decode(&mut batch).context("decode")?;
    }
    let dec = t1.elapsed().as_secs_f64();
    println!(
        "\n--- prefill {} tok {:.1} tok/s | decode {} tok {:.1} tok/s",
        tokens.len(),
        tokens.len() as f64 / prefill.as_secs_f64(),
        produced,
        produced as f64 / dec
    );
    Ok(())
}
