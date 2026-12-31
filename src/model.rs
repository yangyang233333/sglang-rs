use crate::{
    chat::Chat,
    device::{Buffer, Device, Graph},
    ops::{Operators, QwenModel},
    weights::{HIDDEN, INTERMEDIATE, VOCAB, Weights},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::Value;
use std::{collections::HashMap, fs, path::Path};

const STATE: usize = 48 * 128 * 128 * 4;
const HISTORY: usize = 10240 * 3 * 2;
const KV_ROW: usize = 4 * 256 * 2;

// The kernels see only fixed device addresses. Graphs for different batch
// sizes reuse this workspace serially on the one scheduler-owned stream.
struct Workspace {
    tokens: Buffer,
    sequences: Buffer,
    owners: Buffer,
    residual: Buffer,
    hidden: Buffer,
    normalized: Buffer,
    packed: Buffer,
    attended: Buffer,
    intermediate: Buffer,
    mixed: Buffer,
    gates: Buffer,
    partials: Buffer,
    quantized: Buffer,
    scales: Buffer,
    last: Buffer,
    logits: Buffer,
    maxima: Buffer,
    indices: Buffer,
}

impl Workspace {
    fn new(gpu: &Device, rows: usize, slots: usize) -> Result<Self> {
        // The large prefill projection reads a full 128-row tile at the tail.
        let rows = rows.next_multiple_of(128);
        Ok(Self {
            tokens: gpu.buffer(rows * 4)?,
            sequences: gpu.buffer(slots * 16)?,
            owners: gpu.buffer(rows * 4)?,
            residual: gpu.buffer(rows * HIDDEN * 2)?,
            hidden: gpu.buffer(rows * HIDDEN * 2)?,
            normalized: gpu.buffer(rows * HIDDEN * 2)?,
            packed: gpu.buffer(rows * INTERMEDIATE * 4)?,
            attended: gpu.buffer(rows * 6144 * 2)?,
            intermediate: gpu.buffer(rows * INTERMEDIATE * 2)?,
            mixed: gpu.buffer(rows * 10240 * 2)?,
            gates: gpu.buffer(rows * 96 * 2)?,
            // The widest projection uses two splits. Longer K projections
            // use at most eight, but produce only 5120 channels. The gate
            // projection shares this buffer and can also run during prefill.
            partials: gpu.buffer((slots * INTERMEDIATE * 4).max(rows * 96 * 20) * 4)?,
            quantized: gpu.buffer(rows * INTERMEDIATE)?,
            scales: gpu.buffer(rows * INTERMEDIATE / 128 * 4)?,
            last: gpu.buffer(slots.next_multiple_of(64) * HIDDEN * 2)?,
            logits: gpu.buffer(slots * VOCAB * 2)?,
            maxima: gpu.buffer(slots * 32 * 4)?,
            indices: gpu.buffer(slots * 32 * 4)?,
        })
    }
}

pub struct Model {
    graphs: HashMap<usize, Graph>,
    // Graphs must be destroyed before unloading their C++ modules.
    operators: Operators,
    pub chat: Chat,
    weights: Weights,
    work: Workspace,
    state: Buffer,
    history: Buffer,
    kv: Buffer,
    rotary: Buffer,
    slots: usize,
    capacity: usize,
    context: usize,
    gpu: Device,
}

fn upload_words(buffer: &Buffer, words: &[u32]) -> Result<()> {
    // Only initialized u32 words are sent, in the little-endian GPU layout.
    let bytes =
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) };
    buffer.upload(0, bytes)
}

impl Model {
    pub fn load(path: &Path, context: usize, batches: &[usize], capacity: usize) -> Result<Self> {
        let config: Value = serde_json::from_slice(&fs::read(path.join("config.json"))?)?;
        let text = &config["text_config"];
        ensure!(
            text["num_hidden_layers"] == 64
                && text["hidden_size"] == 5120
                && text["intermediate_size"] == 17408
                && text["num_attention_heads"] == 24
                && text["num_key_value_heads"] == 4
                && text["linear_num_value_heads"] == 48
                && text["linear_num_key_heads"] == 16
                && text["linear_value_head_dim"] == 128
                && text["linear_key_head_dim"] == 128
                && text["linear_conv_kernel_dim"] == 4
                && text["rope_parameters"]["rope_theta"].as_f64() == Some(10_000_000.)
                && text["partial_rotary_factor"] == 0.25
                && text["head_dim"] == 256
                && text["full_attention_interval"] == 4
                && text["mamba_ssm_dtype"] == "float32"
                && text["vocab_size"] == 248320
                && config["quantization_config"]["quant_method"] == "fp8"
                && config["quantization_config"]["weight_block_size"]
                    == serde_json::json!([128, 128]),
            "expected the Qwen3.8-27B-FP8 hybrid checkpoint"
        );
        ensure!(!batches.is_empty() && batches.iter().all(|size| (1..=512).contains(size)));
        let slots = *batches.iter().max().unwrap();
        ensure!(
            (slots..=32768).contains(&capacity),
            "expected at most 32768 packed prompt tokens"
        );
        ensure!(
            slots * context * 1024 <= i32::MAX as usize,
            "KV slot offsets exceed i32"
        );
        let chat = Chat::load(path)?;
        let gpu = Device::new()?;
        eprintln!("Loading Qwen3.8-27B-FP8 (SM90, CUDA Tile C++)");
        let weights = Weights::load(&gpu, path)?;
        let rotary = gpu.buffer(context * 64 * 2)?;
        let mut table = Vec::with_capacity(rotary.size());
        for position in 0..context {
            for col in 0..64 {
                let theta = position as f32 / 10_000_000f32.powf((col % 32) as f32 / 32.0);
                let value = if col < 32 { theta.cos() } else { theta.sin() };
                table.extend_from_slice(&bf16::from_f32(value).to_le_bytes());
            }
        }
        rotary.upload(0, &table)?;
        let mut model = Self {
            graphs: HashMap::new(),
            operators: Operators::new(&gpu)?,
            chat,
            weights,
            rotary,
            slots,
            context,
            capacity,
            work: Workspace::new(&gpu, capacity, slots)?,
            state: gpu.buffer(48 * slots * STATE)?,
            history: gpu.buffer(48 * slots * HISTORY)?,
            kv: gpu.buffer(32 * slots * context * KV_ROW)?,
            gpu,
        };
        model.sync()?;
        for &size in batches {
            model.ensure_graph(size)?;
        }
        Ok(model)
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    fn ensure_graph(&mut self, size: usize) -> Result<()> {
        ensure!((1..=self.slots).contains(&size));
        if !self.graphs.contains_key(&size) {
            let graph = self
                .gpu
                .capture(|| self.forward(size, size, true))
                .with_context(|| format!("capture batch {size}"))?;
            self.graphs.insert(size, graph);
        }
        Ok(())
    }

    fn forward(&self, rows: usize, batch: usize, decode: bool) -> Result<()> {
        let work = &self.work;
        let model = QwenModel {
            embedding: self.weights.embedding.addr(),
            norm: self.weights.norm.addr(),
            head: self.weights.head.addr(),
            rotary: self.rotary.addr(),
            state: self.state.addr(),
            history: self.history.addr(),
            kv: self.kv.addr(),
            tokens: work.tokens.addr(),
            sequences: work.sequences.addr(),
            owners: work.owners.addr(),
            residual: work.residual.addr(),
            hidden: work.hidden.addr(),
            normalized: work.normalized.addr(),
            packed: work.packed.addr(),
            attended: work.attended.addr(),
            intermediate: work.intermediate.addr(),
            mixed: work.mixed.addr(),
            gates: work.gates.addr(),
            partials: work.partials.addr(),
            quantized: work.quantized.addr(),
            scales: work.scales.addr(),
            last: work.last.addr(),
            logits: work.logits.addr(),
            maxima: work.maxima.addr(),
            indices: work.indices.addr(),
            slots: self.slots as u32,
            context: self.context as u32,
            capacity: self.capacity as u32,
            layers: std::array::from_fn(|index| (&self.weights.layers[index]).into()),
        };
        // All device allocations referenced by this descriptor outlive both
        // the asynchronous prefill and every graph captured by this model.
        unsafe { self.operators.forward(&model, rows, batch, decode) }
    }

    fn inputs(
        &self,
        slots: &[usize],
        starts: &[usize],
        tokens: &[u32],
        lengths: &[usize],
    ) -> Result<()> {
        ensure!(slots.len() == starts.len() && slots.len() == lengths.len() && !slots.is_empty());
        ensure!(tokens.len() <= self.capacity && tokens.iter().all(|&id| (id as usize) < VOCAB));
        let mut used = vec![false; self.slots];
        let mut meta = Vec::with_capacity(slots.len() * 4);
        let mut owners = Vec::with_capacity(tokens.len());
        // Sequence record: slot, first packed token, token count, KV start.
        for (index, &slot) in slots.iter().enumerate() {
            ensure!(
                slot < self.slots && !used[slot],
                "duplicate or invalid live slot"
            );
            used[slot] = true;
            let length = lengths[index];
            ensure!(length > 0 && length <= self.context && starts[index] <= self.context - length);
            meta.extend([
                slot as u32,
                owners.len() as u32,
                length as u32,
                starts[index] as u32,
            ]);
            owners.extend(std::iter::repeat_n(index as u32, length));
        }
        ensure!(owners.len() == tokens.len());
        upload_words(&self.work.tokens, tokens)?;
        upload_words(&self.work.owners, &owners)?;
        upload_words(&self.work.sequences, &meta)
    }

    pub fn prefill(
        &self,
        slots: &[usize],
        starts: &[usize],
        prompts: &[Vec<u32>],
    ) -> Result<Vec<u32>> {
        let tokens = prompts.concat();
        let lengths = prompts.iter().map(Vec::len).collect::<Vec<_>>();
        self.inputs(slots, starts, &tokens, &lengths)?;
        for (&slot, &start) in slots.iter().zip(starts) {
            if start == 0 {
                for layer in 0..48 {
                    let index = layer * self.slots + slot;
                    self.state.zero(index * STATE, STATE)?;
                    self.history.zero(index * HISTORY, HISTORY)?;
                }
            }
        }
        self.forward(tokens.len(), slots.len(), false)?;
        self.tokens(slots.len())
    }

    pub fn prepare(
        &mut self,
        size: usize,
        slots: &[usize],
        starts: &[usize],
        tokens: &[u32],
    ) -> Result<()> {
        ensure!(size == slots.len());
        self.ensure_graph(size)?;
        self.inputs(slots, starts, tokens, &vec![1; size])
    }

    pub fn replay(&self, size: usize, steps: usize) -> Result<()> {
        self.graphs[&size].replay(steps)
    }
    pub fn sync(&self) -> Result<()> {
        self.gpu.sync()
    }
    pub fn tokens(&self, size: usize) -> Result<Vec<u32>> {
        self.sync()?;
        let output = self.work.tokens.tokens(size)?;
        ensure!(
            output.iter().all(|&id| (id as usize) < VOCAB),
            "invalid greedy output"
        );
        Ok(output)
    }

    pub fn snapshot_size(length: usize) -> usize {
        32 * length * KV_ROW + 48 * (STATE + HISTORY)
    }

    fn transfer(&self, slot: usize, length: usize, snapshot: &Buffer, restore: bool) -> Result<()> {
        ensure!(
            slot < self.slots
                && length <= self.context
                && snapshot.size() == Self::snapshot_size(length)
        );
        let mut offset = 0;
        for (live, layers, stride, bytes) in [
            (&self.kv, 32, self.context * KV_ROW, length * KV_ROW),
            (&self.state, 48, STATE, STATE),
            (&self.history, 48, HISTORY, HISTORY),
        ] {
            for layer in 0..layers {
                let start = (layer * self.slots + slot) * stride;
                if restore {
                    live.copy(start, snapshot, offset, bytes)?;
                } else {
                    snapshot.copy(offset, live, start, bytes)?;
                }
                offset += bytes;
            }
        }
        // An LRU victim can be dropped immediately after the transfer.
        self.sync()
    }

    pub fn snapshot(&self, slot: usize, length: usize, host: bool) -> Result<Buffer> {
        let saved = self.gpu.allocate(Self::snapshot_size(length), host)?;
        self.transfer(slot, length, &saved, false)?;
        Ok(saved)
    }
    pub fn host_copy(&self, source: &Buffer) -> Result<Buffer> {
        let host = self.gpu.allocate(source.size(), true)?;
        host.copy(0, source, 0, source.size())?;
        self.sync()?;
        Ok(host)
    }
    pub fn restore(&self, slot: usize, length: usize, snapshot: &Buffer) -> Result<()> {
        self.transfer(slot, length, snapshot, true)
    }
}
