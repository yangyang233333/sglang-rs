use crate::device::Buffer;
use crate::model::Model;
use anyhow::Result;
use serde::Serialize;
use std::collections::HashMap;

#[derive(Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    Hbm,
    Dram,
}

struct Checkpoint {
    tensors: Buffer,
    next: u32,
    tier: Tier,
    bytes: usize,
    touched: u64,
}

#[derive(Default)]
struct Node {
    edge: Vec<u32>,
    children: HashMap<u32, Node>,
    snapshot: Option<Checkpoint>,
}

impl Node {
    fn insert(&mut self, key: &[u32], value: Checkpoint) {
        let Some(&first) = key.first() else {
            self.snapshot = Some(value);
            return;
        };
        let child = self.children.entry(first).or_insert_with(|| Node {
            edge: key.to_vec(),
            ..Node::default()
        });
        let common = child
            .edge
            .iter()
            .zip(key)
            .take_while(|(left, right)| left == right)
            .count();
        if common < child.edge.len() {
            let mut tail = std::mem::take(child);
            child.edge = tail.edge.drain(..common).collect();
            child.children.insert(tail.edge[0], tail);
        }
        child.insert(&key[common..], value);
    }

    // A branch alone is not reusable: the GDN state exists only at checkpoints.
    fn longest(&mut self, key: &[u32]) -> Option<(usize, &mut Checkpoint)> {
        if let Some(child) = key.first().and_then(|first| self.children.get_mut(first))
            && let Some(rest) = key.strip_prefix(child.edge.as_slice())
            && let Some((depth, entry)) = child.longest(rest)
        {
            return Some((key.len() - rest.len() + depth, entry));
        }
        self.snapshot.as_mut().map(|entry| (0, entry))
    }

    fn oldest(&mut self, tier: Tier) -> Option<&mut Checkpoint> {
        self.snapshot
            .iter_mut()
            .filter(|entry| entry.tier == tier)
            .chain(
                self.children
                    .values_mut()
                    .filter_map(|child| child.oldest(tier)),
            )
            .min_by_key(|entry| entry.touched)
    }

    fn remove(&mut self, touched: u64) {
        if self
            .snapshot
            .as_ref()
            .is_some_and(|entry| entry.touched == touched)
        {
            self.snapshot = None;
        }
        self.children.retain(|_, child| {
            child.remove(touched);
            if child.snapshot.is_none() && child.children.len() == 1 {
                let (_, tail) = child.children.drain().next().unwrap();
                child.edge.extend(tail.edge);
                child.snapshot = tail.snapshot;
                child.children = tail.children;
            }
            child.snapshot.is_some() || !child.children.is_empty()
        });
    }
}

#[derive(Default, Clone, Serialize)]
pub struct Stats {
    pub hbm_bytes: usize,
    pub dram_bytes: usize,
    pub hbm_hits: u64,
    pub dram_hits: u64,
    pub demotions: u64,
    pub evictions: u64,
}

pub struct Cache {
    root: Node,
    tick: u64,
    hbm: usize,
    dram: usize,
    pub stats: Stats,
}

impl Cache {
    pub fn new(hbm: usize, dram: usize) -> Self {
        Self {
            root: Node::default(),
            tick: 0,
            hbm,
            dram,
            stats: Stats::default(),
        }
    }

    pub fn restore(
        &mut self,
        model: &Model,
        slot: usize,
        key: &[u32],
    ) -> Result<Option<(usize, u32, Tier)>> {
        let Some((length, entry)) = self.root.longest(key) else {
            return Ok(None);
        };
        self.tick += 1;
        entry.touched = self.tick;
        // Copy into a private slot before the next mutation or LRU eviction.
        model.restore(slot, length, &entry.tensors)?;
        match entry.tier {
            Tier::Hbm => self.stats.hbm_hits += 1,
            Tier::Dram => self.stats.dram_hits += 1,
        }
        let hit = (length, entry.next, entry.tier);
        if entry.tier == Tier::Dram && entry.bytes <= self.hbm {
            self.stats.dram_bytes -= entry.bytes;
            self.root.remove(self.tick);
            self.save(model, slot, &key[..length], hit.1)?;
        }
        Ok(Some(hit))
    }

    fn free_dram(&mut self, bytes: usize) {
        while self.stats.dram_bytes + bytes > self.dram {
            let victim = self.root.oldest(Tier::Dram).unwrap();
            let touched = victim.touched;
            self.stats.dram_bytes -= victim.bytes;
            self.stats.evictions += 1;
            self.root.remove(touched);
        }
    }

    pub fn save(&mut self, model: &Model, slot: usize, key: &[u32], next: u32) -> Result<()> {
        // 16 BF16 K/V pairs plus 48 FP32 delta matrices and BF16 convolution tails.
        let bytes = Model::snapshot_size(key.len());
        if bytes > self.hbm.max(self.dram)
            || self
                .root
                .longest(key)
                .is_some_and(|(length, _)| length == key.len())
        {
            return Ok(());
        }
        let tier = if bytes <= self.hbm {
            Tier::Hbm
        } else {
            Tier::Dram
        };
        if tier == Tier::Dram {
            self.free_dram(bytes);
        } else {
            while self.stats.hbm_bytes + bytes > self.hbm {
                let victim = self.root.oldest(Tier::Hbm).unwrap();
                let (size, touched) = (victim.bytes, victim.touched);
                if size <= self.dram {
                    self.free_dram(size);
                    let victim = self.root.oldest(Tier::Hbm).unwrap();
                    victim.tensors = model.host_copy(&victim.tensors)?;
                    victim.tier = Tier::Dram;
                    self.stats.dram_bytes += size;
                    self.stats.demotions += 1;
                } else {
                    self.root.remove(touched);
                    self.stats.evictions += 1;
                }
                self.stats.hbm_bytes -= size;
            }
        }
        let tensors = model.snapshot(slot, key.len(), tier == Tier::Dram)?;
        match tier {
            Tier::Hbm => self.stats.hbm_bytes += bytes,
            Tier::Dram => self.stats.dram_bytes += bytes,
        }
        self.tick += 1;
        self.root.insert(
            key,
            Checkpoint {
                tensors,
                next,
                tier,
                bytes,
                touched: self.tick,
            },
        );
        Ok(())
    }
}
