use crate::{
    cache::{Cache, Stats, Tier},
    model::Model,
};
use anyhow::Result;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

pub struct Job {
    pub prompt: String,
    pub limit: usize,
    pub output: mpsc::Sender<Part>,
}

pub enum Part {
    Start {
        input: usize,
        cached: usize,
        tier: Option<Tier>,
    },
    Text(String),
    Tool(String),
    End {
        count: usize,
        truncated: bool,
    },
    Error(String),
}

#[derive(Default, Clone, serde::Serialize)]
pub struct Metrics {
    pub cache: Stats,
    pub active: usize,
    pub peak_batch: usize,
    pub decoded: u64,
    pub prefilled: u64,
}

struct Request {
    job: Job,
    slot: usize,
    tokens: Vec<u32>,
    // Only the prefix through `processed` is present in all 64 layers.
    processed: usize,
    boundary: usize,
    next: Option<u32>,
    generated: usize,
    undecoded: Vec<u32>,
    tool: Option<Vec<u32>>,
}

impl Request {
    fn send(&self, part: Part) -> bool {
        self.job.output.try_send(part).is_ok()
    }

    fn emit(&mut self, model: &Model, token: u32) -> Result<bool> {
        let eos = matches!(token, 248044 | 248046);
        if !eos {
            self.generated += 1;
            match token {
                248058 => self.tool = Some(Vec::new()),
                248059 if self.tool.is_some() => {
                    let ids = self.tool.take().unwrap();
                    let xml = model.chat.decode(&ids)?;
                    if !self.send(Part::Tool(xml)) {
                        return Ok(false);
                    }
                }
                _ => {
                    if let Some(ids) = &mut self.tool {
                        ids.push(token);
                    } else {
                        self.undecoded.push(token);
                    }
                }
            }
        }
        let done = eos || self.generated >= self.job.limit;
        if !self.undecoded.is_empty() {
            let text = model.chat.decode(&self.undecoded)?;
            if done || !text.ends_with('\u{fffd}') {
                if !self.send(Part::Text(text)) {
                    return Ok(false);
                }
                self.undecoded.clear();
            }
        }
        if done {
            self.send(Part::End {
                count: self.generated,
                truncated: !eos,
            });
        } else {
            self.tokens.push(token);
        }
        Ok(!done)
    }
}

pub struct Scheduler {
    pub model: Model,
    pub cache: Cache,
    pub context: usize,
    pub metrics: Arc<Mutex<Metrics>>,
}

impl Scheduler {
    fn admit(&mut self, mut job: Job, slot: usize) -> Result<Option<Request>> {
        let tokens = match self.model.chat.encode(&job.prompt) {
            Ok(tokens) => tokens,
            Err(err) => {
                eprintln!("Qwen template: {err:#}");
                let _ = job.output.try_send(Part::Error(
                    "invalid messages for Qwen chat template".into(),
                ));
                return Ok(None);
            }
        };
        if tokens.is_empty() || tokens.len() >= self.context {
            let _ = job.output.try_send(Part::Error(format!(
                "{} input tokens, context limit {}",
                tokens.len(),
                self.context
            )));
            return Ok(None);
        }
        job.limit = job.limit.min(self.context - tokens.len());
        let hit = self.cache.restore(&self.model, slot, &tokens)?;
        let processed = hit.map_or(0, |entry| entry.0);
        let next = hit
            .filter(|entry| entry.0 == tokens.len())
            .map(|entry| entry.1);
        // Preserve the system/tool prefix independently of the final user turn.
        let boundary = tokens
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, id)| **id == 248045)
            .nth(1)
            .map_or(0, |(index, _)| index);
        let _ = job.output.try_send(Part::Start {
            input: tokens.len(),
            cached: processed,
            tier: hit.map(|entry| entry.2),
        });
        Ok(Some(Request {
            job,
            slot,
            tokens,
            processed,
            boundary,
            next,
            generated: 0,
            undecoded: Vec::new(),
            tool: None,
        }))
    }

    fn prefill(&mut self, requests: &mut [Request]) -> Result<()> {
        let mut budget = 4096;
        let mut slots = Vec::new();
        let mut starts = Vec::new();
        let mut chunks = Vec::new();
        let mut rows = Vec::new();
        for (row, req) in requests.iter().enumerate() {
            if budget == 0 {
                break;
            }
            if req.generated != 0 || req.next.is_some() {
                continue;
            }
            let mut end = req.tokens.len().min(req.processed + budget.min(2048));
            if req.processed < req.boundary && req.boundary >= 16 {
                end = end.min(req.boundary);
            }
            budget -= end - req.processed;
            rows.push((row, end));
            slots.push(req.slot);
            starts.push(req.processed);
            chunks.push(req.tokens[req.processed..end].to_vec());
        }
        if rows.is_empty() {
            return Ok(());
        }
        let outputs = self.model.prefill(&slots, &starts, &chunks)?;
        self.metrics.lock().unwrap().prefilled += (4096 - budget) as u64;
        for ((row, end), token) in rows.into_iter().zip(outputs) {
            let req = &mut requests[row];
            req.processed = end;
            self.cache
                .save(&self.model, req.slot, &req.tokens[..end], token)?;
            if end == req.tokens.len() {
                req.next = Some(token)
            }
        }
        Ok(())
    }

    fn decode(&mut self, requests: &mut [Request]) -> Result<()> {
        let ready = requests
            .iter_mut()
            .filter(|req| req.generated > 0)
            .collect::<Vec<_>>();
        let mut metrics = self.metrics.lock().unwrap();
        metrics.decoded += ready.len() as u64;
        metrics.peak_batch = metrics.peak_batch.max(ready.len());
        drop(metrics);
        let size = ready.len();
        if size == 0 {
            return Ok(());
        }
        // Capture non-power-of-two batches on first use instead of updating
        // recurrent state for padding rows or splitting around prefills.
        let mut slots = Vec::with_capacity(size);
        let mut positions = Vec::with_capacity(size);
        let mut tokens = Vec::with_capacity(size);
        for req in &ready {
            slots.push(req.slot);
            positions.push(req.processed);
            tokens.push(req.tokens[req.processed]);
        }
        self.model.prepare(size, &slots, &positions, &tokens)?;
        self.model.replay(size, 1)?;
        for (req, token) in ready.into_iter().zip(self.model.tokens(size)?) {
            req.processed += 1;
            req.next = Some(token);
        }
        Ok(())
    }

    pub fn run(mut self, mut queue: mpsc::Receiver<Job>) -> Result<()> {
        let mut free = (0..self.model.slots()).rev().collect::<Vec<_>>();
        let mut active = Vec::new();
        loop {
            while let Some(&slot) = free.last() {
                let job = if active.is_empty() {
                    let Some(job) = queue.blocking_recv() else {
                        return Ok(());
                    };
                    job
                } else {
                    let Ok(job) = queue.try_recv() else { break };
                    job
                };
                if !job.output.is_closed()
                    && let Some(req) = self.admit(job, slot)?
                {
                    free.pop();
                    active.push(req);
                }
            }
            self.prefill(&mut active)?;
            self.decode(&mut active)?;
            for row in (0..active.len()).rev() {
                let req = &mut active[row];
                if !req.job.output.is_closed() {
                    let Some(token) = req.next.take() else {
                        continue;
                    };
                    if req.emit(&self.model, token)? {
                        continue;
                    }
                    if req.generated > 1 {
                        self.cache.save(
                            &self.model,
                            req.slot,
                            &req.tokens[..req.processed],
                            token,
                        )?;
                    }
                }
                free.push(active.swap_remove(row).slot);
            }
            let mut metrics = self.metrics.lock().unwrap();
            metrics.active = active.len();
            metrics.cache = self.cache.stats.clone();
        }
    }
}
