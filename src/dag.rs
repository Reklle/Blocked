use std::collections::HashMap;
use std::hash::{Hash, Hasher};

pub const CHUNK_SIZE: u32 = 16;
pub const CHUNK_VOLUME: usize = (CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE) as usize;

// ============================================================================
// GPU NODE STRUCTURE
// ============================================================================

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuDagNode {
    pub mask_flags_mat: u32,
    pub child_ptr: u32,
    pub _pad: [u32; 2],
}

impl GpuDagNode {
    pub fn new_leaf(material: u8) -> Self {
        Self {
            // Flag bit 0 = 1 (is_leaf), material в старших битах
            mask_flags_mat: ((material as u32) << 16) | (1 << 8),
            child_ptr: 0,
            _pad: [0; 2],
        }
    }

    pub fn new_branch(mask: u8, child_ptr: u32) -> Self {
        Self {
            // Flag bits = 0 (is_branch), mask в младших битах
            mask_flags_mat: mask as u32,
            child_ptr,
            _pad: [0; 2],
        }
    }

    #[inline]
    pub fn is_leaf(&self) -> bool {
        (self.mask_flags_mat >> 8) & 1 != 0
    }

    #[inline]
    pub fn material(&self) -> u8 {
        ((self.mask_flags_mat >> 16) & 0xFF) as u8
    }

    #[inline]
    pub fn occupancy_mask(&self) -> u8 {
        (self.mask_flags_mat & 0xFF) as u8
    }

    #[inline]
    pub fn has_child(&self, index: u8) -> bool {
        (self.occupancy_mask() >> index) & 1 != 0
    }

    #[inline]
    pub fn get_child_index(&self, relative_index: u8) -> u32 {
        self.child_ptr + self.count_set_bits_below(relative_index)
    }

    pub fn empty() -> Self {
        Self {
            mask_flags_mat: 0,
            child_ptr: 0,
            _pad: [0; 2],
        }
    }

    pub const fn size_bytes() -> usize {
        16
    }

    #[inline]
    fn count_set_bits_below(&self, index: u8) -> u32 {
        let mask = (1u32 << index) - 1;
        (self.occupancy_mask() as u32 & mask).count_ones()
    }
}

// ============================================================================
// CHUNK DAG STRUCTURE
// ============================================================================

#[derive(Clone, Debug)]
pub struct ChunkDag {
    pub nodes: Vec<GpuDagNode>,
    pub root_index: u32,
    pub depth: u32,
    pub dedup_ratio: f32,
}

impl ChunkDag {
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(2048),
            root_index: u32::MAX,
            depth: 0,
            dedup_ratio: 0.0,
        }
    }

    pub fn build_from_voxels(voxels: &[u8], chunk_size: u32) -> Self {
        let mut dag = Self::new();
        let mut node_cache: HashMap<u64, u32> = HashMap::default();

        fn build_recursive(
            x: u32,
            y: u32,
            z: u32,
            size: u32,
            voxels: &[u8],
            nodes: &mut Vec<GpuDagNode>,
            cache: &mut HashMap<u64, u32>,
            chunk_size: u32,
        ) -> Option<GpuDagNode> {
            if size == 1 {
                let idx = (x + z * chunk_size + y * chunk_size * chunk_size) as usize;
                let mat = voxels.get(idx).copied().unwrap_or(0);
                return if mat == 0 {
                    None
                } else {
                    Some(GpuDagNode::new_leaf(mat))
                };
            }

            let half = size / 2;
            let mut children = Vec::with_capacity(8);
            let mut mask = 0u8;

            for i in 0..8 {
                let cx = x + (i & 1) * half;
                let cy = y + ((i >> 1) & 1) * half;
                let cz = z + ((i >> 2) & 1) * half;

                if let Some(child) =
                    build_recursive(cx, cy, cz, half, voxels, nodes, cache, chunk_size)
                {
                    mask |= 1 << i;
                    children.push(child);
                }
            }

            if mask == 0 {
                return None;
            }

            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            children.len().hash(&mut hasher);
            for child in &children {
                child.mask_flags_mat.hash(&mut hasher);
                child.child_ptr.hash(&mut hasher);
            }
            let pattern_hash = hasher.finish();

            let child_ptr = *cache.entry(pattern_hash).or_insert_with(|| {
                let ptr = nodes.len() as u32;
                nodes.extend(children);
                ptr
            });

            Some(GpuDagNode::new_branch(mask, child_ptr))
        }

        let theoretical_max = chunk_size.pow(3);

        if let Some(root) = build_recursive(
            0,
            0,
            0,
            chunk_size,
            voxels,
            &mut dag.nodes,
            &mut node_cache,
            chunk_size,
        ) {
            dag.root_index = dag.nodes.len() as u32;
            dag.nodes.push(root);
            dag.depth = chunk_size.ilog2();
        }

        dag.dedup_ratio = if theoretical_max > 0 {
            1.0 - (dag.nodes.len() as f32 / theoretical_max as f32)
        } else {
            0.0
        };

        dag
    }

    pub fn get_voxel(&self, x: u32, y: u32, z: u32, chunk_size: u32) -> u8 {
        self.traverse_recursive(0, 0, 0, chunk_size, x, y, z, self.root_index)
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn memory_bytes(&self) -> usize {
        self.nodes.len() * GpuDagNode::size_bytes()
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.root_index = u32::MAX;
        self.depth = 0;
        self.dedup_ratio = 0.0;
    }

    fn traverse_recursive(
        &self,
        x: u32,
        y: u32,
        z: u32,
        size: u32,
        target_x: u32,
        target_y: u32,
        target_z: u32,
        node_index: u32,
    ) -> u8 {
        if node_index >= self.nodes.len() as u32 {
            return 0;
        }

        let node = self.nodes[node_index as usize];

        if node.is_leaf() {
            return node.material();
        }

        let half = size / 2;
        let cx = if target_x >= x + half { 1 } else { 0 };
        let cy = if target_y >= y + half { 1 } else { 0 };
        let cz = if target_z >= z + half { 1 } else { 0 };

        let child_index = cx | (cy << 1) | (cz << 2);

        if !node.has_child(child_index) {
            return 0;
        }

        let relative_index = node.count_set_bits_below(child_index);
        let next_node_index = node.child_ptr + relative_index;

        let new_x = x + cx * half;
        let new_y = y + cy * half;
        let new_z = z + cz * half;

        self.traverse_recursive(
            new_x,
            new_y,
            new_z,
            half,
            target_x,
            target_y,
            target_z,
            next_node_index,
        )
    }
}

impl Default for ChunkDag {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

#[inline]
pub fn voxel_idx(x: u32, y: u32, z: u32, chunk_size: u32) -> usize {
    (x + z * chunk_size + y * chunk_size * chunk_size) as usize
}

pub fn is_region_empty(voxels: &[u8], x: u32, y: u32, z: u32, size: u32, chunk_size: u32) -> bool {
    if size == 1 {
        return voxels[voxel_idx(x, y, z, chunk_size)] == 0;
    }

    let half = size / 2;
    for cy in 0..2 {
        for cz in 0..2 {
            for cx in 0..2 {
                if !is_region_empty(
                    voxels,
                    x + cx * half,
                    y + cy * half,
                    z + cz * half,
                    half,
                    chunk_size,
                ) {
                    return false;
                }
            }
        }
    }
    true
}
