//! Alocador de ranges (em unidades de estrela) do buffer grande: free-list com coalescência.
//! `alloc` (best-fit) e `free` são O(log n) no número de blocos livres.

use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug)]
pub struct RangeAllocator {
    capacity: u32,
    used: u32,
    /// Blocos livres por offset -> tamanho (para coalescer com os vizinhos).
    by_offset: BTreeMap<u32, u32>,
    /// Blocos livres por (tamanho, offset) (para best-fit).
    by_size: BTreeSet<(u32, u32)>,
}

impl RangeAllocator {
    pub fn new(capacity: u32) -> Self {
        let mut a = RangeAllocator { capacity, used: 0, by_offset: BTreeMap::new(), by_size: BTreeSet::new() };
        if capacity > 0 {
            a.by_offset.insert(0, capacity);
            a.by_size.insert((capacity, 0));
        }
        a
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn used(&self) -> u32 {
        self.used
    }

    pub fn largest_free(&self) -> u32 {
        self.by_size.iter().next_back().map_or(0, |&(s, _)| s)
    }

    pub fn free_blocks(&self) -> usize {
        self.by_offset.len()
    }

    /// Menor bloco livre que comporta `count` (best-fit); devolve o offset.
    pub fn alloc(&mut self, count: u32) -> Option<u32> {
        if count == 0 {
            return Some(0);
        }
        let &(size, offset) = self.by_size.range((count, 0)..).next()?;
        self.by_size.remove(&(size, offset));
        self.by_offset.remove(&offset);
        if size > count {
            self.by_offset.insert(offset + count, size - count);
            self.by_size.insert((size - count, offset + count));
        }
        self.used += count;
        Some(offset)
    }

    pub fn free(&mut self, mut offset: u32, mut count: u32) {
        if count == 0 {
            return;
        }
        debug_assert!(offset as u64 + count as u64 <= self.capacity as u64);
        self.used -= count;
        if let Some((&po, &ps)) = self.by_offset.range(..offset).next_back() {
            debug_assert!(po + ps <= offset, "free duplo ou sobreposto");
            if po + ps == offset {
                self.by_offset.remove(&po);
                self.by_size.remove(&(ps, po));
                offset = po;
                count += ps;
            }
        }
        if let Some((&no, &ns)) = self.by_offset.range(offset + 1..).next() {
            debug_assert!(offset + count <= no, "free duplo ou sobreposto");
            if offset + count == no {
                self.by_offset.remove(&no);
                self.by_size.remove(&(ns, no));
                count += ns;
            }
        }
        self.by_offset.insert(offset, count);
        self.by_size.insert((count, offset));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_free_coalesce() {
        let mut a = RangeAllocator::new(1000);
        let x = a.alloc(100).unwrap();
        let y = a.alloc(200).unwrap();
        let z = a.alloc(300).unwrap();
        assert_eq!((x, y, z), (0, 100, 300));
        assert_eq!(a.used(), 600);
        assert!(a.alloc(500).is_none());
        a.free(y, 200);
        assert_eq!(a.free_blocks(), 2);
        // best-fit: pega o buraco de 200, não o bloco final de 400
        assert_eq!(a.alloc(150), Some(100));
        a.free(100, 150);
        a.free(x, 100);
        a.free(z, 300);
        assert_eq!(a.free_blocks(), 1);
        assert_eq!(a.used(), 0);
        assert_eq!(a.largest_free(), 1000);
        assert_eq!(a.alloc(1000), Some(0));
        assert!(a.alloc(1).is_none());
    }

    #[test]
    fn stress() {
        let mut a = RangeAllocator::new(1 << 20);
        let mut live: Vec<(u32, u32)> = Vec::new();
        let mut s = 0x1234_5678u32;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        for _ in 0..20000 {
            if rnd() % 3 != 0 || live.is_empty() {
                let n = 1 + rnd() % 3000;
                if let Some(o) = a.alloc(n) {
                    live.push((o, n));
                }
            } else {
                let i = (rnd() as usize) % live.len();
                let (o, n) = live.swap_remove(i);
                a.free(o, n);
            }
        }
        live.sort();
        for w in live.windows(2) {
            assert!(w[0].0 + w[0].1 <= w[1].0, "sobreposição");
        }
        assert_eq!(a.used(), live.iter().map(|r| r.1).sum::<u32>());
        for (o, n) in live {
            a.free(o, n);
        }
        assert_eq!(a.free_blocks(), 1);
        assert_eq!(a.largest_free(), 1 << 20);
    }
}
