use super::kernel::{AxisKernel, KernelKey};

const CACHE_CAPACITY: usize = 8;

struct Entry {
    key: KernelKey,
    kernel: AxisKernel,
    last_used: u64,
}

#[derive(Default)]
pub(super) struct KernelCache {
    entries: Vec<Entry>,
    clock: u64,
}

impl KernelCache {
    fn ensure(&mut self, key: KernelKey) {
        if let Some(position) = self.entries.iter().position(|entry| entry.key == key) {
            self.clock = self.clock.wrapping_add(1);
            self.entries[position].last_used = self.clock;
            return;
        }
        if self.entries.len() >= CACHE_CAPACITY {
            let mut oldest_index = 0usize;
            let mut oldest = u64::MAX;
            for (index, entry) in self.entries.iter().enumerate() {
                if entry.last_used < oldest {
                    oldest = entry.last_used;
                    oldest_index = index;
                }
            }
            self.entries.remove(oldest_index);
        }
        self.clock = self.clock.wrapping_add(1);
        let kernel = AxisKernel::build(key.in_len, key.out_len, key.filter, key.adaptive);
        self.entries.push(Entry { key, kernel, last_used: self.clock });
    }

    pub(super) fn pair(&mut self, first: KernelKey, second: KernelKey) -> (&AxisKernel, &AxisKernel) {
        self.ensure(first);
        self.ensure(second);
        let first_index = self.entries.iter().position(|entry| entry.key == first).unwrap_or(0);
        let second_index = self.entries.iter().position(|entry| entry.key == second).unwrap_or(0);
        (&self.entries[first_index].kernel, &self.entries[second_index].kernel)
    }

    pub(super) fn size_bytes(&self) -> usize {
        self.entries.iter().map(|entry| entry.kernel.size_bytes()).sum()
    }

    pub(super) fn clear(&mut self) {
        self.entries = Vec::new();
        self.clock = 0;
    }
}
