mod api;
mod cache;
mod chat;
mod device;
mod model;
mod ops;
mod scheduler;
mod weights;

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use model::Model;
use serde_json::json;
use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};

#[derive(Parser)]
struct Options {
    #[arg(long)]
    model: PathBuf,
    /// Reserved tokens per live slot (serve: 32768, bench: 2048).
    #[arg(long)]
    context: Option<usize>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve stateless text and tool requests on /v1/responses.
    Serve {
        #[arg(long, default_value = "127.0.0.1:8080")]
        listen: SocketAddr,
        #[arg(long, default_value_t = 8)]
        max_batch: usize,
        #[arg(long, default_value_t = 4096)]
        hbm_mib: usize,
        #[arg(long, default_value_t = 8192)]
        dram_mib: usize,
    },
    /// Measure autoregressive GPU decode after prefill and warmup.
    Bench {
        #[arg(long, value_delimiter = ',', default_value = "1,8,32,64,128")]
        batch: Vec<usize>,
        #[arg(long, default_value_t = 128)]
        input_len: usize,
        #[arg(long, default_value_t = 16)]
        warmup: usize,
        #[arg(long, default_value_t = 128)]
        steps: usize,
        #[arg(long, default_value_t = 3)]
        repeats: usize,
    },
}

fn main() -> Result<()> {
    let options = Options::parse();
    let context = options.context.unwrap_or(match options.command {
        Command::Serve { .. } => 32768,
        Command::Bench { .. } => 2048,
    });
    ensure!((8..=262144).contains(&context), "invalid context length");
    match options.command {
        Command::Serve {
            listen,
            max_batch,
            hbm_mib,
            dram_mib,
        } => {
            ensure!((1..=512).contains(&max_batch));
            let mut batches = (0..10)
                .map(|shift| 1 << shift)
                .take_while(|size| *size < max_batch)
                .collect::<Vec<_>>();
            batches.push(max_batch);
            let model = Model::load(&options.model, context, &batches, 4096)?;
            let metrics = Arc::new(Mutex::new(scheduler::Metrics::default()));
            let worker = scheduler::Scheduler {
                model,
                cache: cache::Cache::new(hbm_mib << 20, dram_mib << 20),
                context,
                metrics: metrics.clone(),
            };
            let (queue, receiver) = tokio::sync::mpsc::channel(128);
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(4)
                .enable_all()
                .build()?;
            let server = runtime.spawn(api::serve(listen, queue, metrics));
            worker.run(receiver)?;
            runtime.block_on(server)??;
        }
        Command::Bench {
            batch,
            input_len,
            warmup,
            steps,
            repeats,
        } => {
            ensure!(input_len > 0 && steps > 0 && repeats > 0);
            ensure!(
                input_len
                    .checked_add(warmup)
                    .and_then(|size| size.checked_add(steps))
                    .is_some_and(|size| size <= context),
                "benchmark exceeds context"
            );
            let capacity = input_len.saturating_mul(*batch.iter().max().unwrap_or(&0));
            let mut model = Model::load(&options.model, context, &batch, capacity)?;
            for size in batch {
                let prompts: Vec<Vec<u32>> = (0..size)
                    .map(|row| {
                        (0..input_len)
                            .map(|col| (100 + (row * 3571 + col * 613) % 20000) as u32)
                            .collect()
                    })
                    .collect();
                let slots = (0..size).collect::<Vec<_>>();
                for trial in 0..repeats {
                    let first = model.prefill(&slots, &vec![0; size], &prompts)?;
                    model.prepare(size, &slots, &vec![input_len; size], &first)?;
                    model.replay(size, warmup)?;
                    model.sync()?;
                    let start = Instant::now();
                    model.replay(size, steps)?;
                    model.sync()?;
                    let seconds = start.elapsed().as_secs_f64();
                    println!(
                        "{}",
                        json!({"engine":"sglang-rs", "batch":size, "trial":trial,
                        "input_len":input_len, "warmup":warmup, "steps":steps, "seconds":seconds,
                        "tps":(size * steps) as f64 / seconds, "first":first, "last":model.tokens(size)?})
                    );
                }
            }
        }
    }
    Ok(())
}
