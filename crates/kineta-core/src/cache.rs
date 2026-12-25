use anyhow::{Context, Result};
use blake3::Hasher;
use std::fs;
use std::path::{Path, PathBuf};

use crate::schema::EvaluatedFrameState;

const CACHE_MAGIC: &[u8; 4] = b"KNC2";

pub struct DeltaCache {
    root: PathBuf,
}

#[derive(Debug, Default)]
pub struct CacheStats {
    pub total_entries: usize,
    pub total_bytes: u64,
}

impl DeltaCache {
    pub fn open(cache_dir: impl AsRef<Path>) -> Result<Self> {
        let root = cache_dir.as_ref().to_path_buf();
        fs::create_dir_all(&root).with_context(|| {
            format!("Failed to initialize delta cache directory {}", root.display())
        })?;
        Ok(Self { root })
    }

    pub fn compute_frame_hash(frame: &EvaluatedFrameState) -> String {
        let mut hasher = Hasher::new();
        hasher.update(&frame.width.to_le_bytes());
        hasher.update(&frame.height.to_le_bytes());
        hasher.update(frame.background_color.as_bytes());
        hasher.update(frame.environment.sky_top_color.as_bytes());
        hasher.update(frame.environment.sky_bottom_color.as_bytes());
        hasher.update(&[u8::from(frame.environment.fog.enabled)]);
        hasher.update(frame.environment.fog.color.as_bytes());
        hasher.update(&((frame.environment.fog.near * 1000.0).round() as i64).to_le_bytes());
        hasher.update(&((frame.environment.fog.far * 1000.0).round() as i64).to_le_bytes());
        hasher.update(&[u8::from(frame.environment.bloom.enabled)]);
        hasher.update(
            &((frame.environment.bloom.threshold * 1000.0).round() as i64).to_le_bytes(),
        );
        hasher.update(
            &((frame.environment.bloom.intensity * 1000.0).round() as i64).to_le_bytes(),
        );
        for v in frame.camera_pos.iter().chain(frame.camera_target.iter()) {
            hasher.update(&((*v * 1000.0).round() as i64).to_le_bytes());
        }
        hasher.update(&((frame.camera_fov * 1000.0).round() as i64).to_le_bytes());

        for layer in &frame.layers {
            hasher.update(layer.id.as_bytes());
            hasher.update(layer.kind.as_bytes());
            for v in layer
                .position
                .iter()
                .chain(layer.rotation.iter())
                .chain(layer.scale.iter())
                .chain(layer.world_matrix.iter())
            {
                hasher.update(&((*v * 1000.0).round() as i64).to_le_bytes());
            }
            hasher.update(&((layer.opacity * 1000.0).round() as i64).to_le_bytes());
        }

        hasher.finalize().to_hex().to_string()
    }

    fn entry_path(&self, hash: &str) -> PathBuf {
        self.root.join(format!("{}.rgba", hash))
    }

    pub fn get(&self, hash: &str) -> Option<Vec<u8>> {
        let path = self.entry_path(hash);
        let bytes = fs::read(path).ok()?;
        if bytes.starts_with(CACHE_MAGIC) {
            lz4_flex::decompress_size_prepended(&bytes[CACHE_MAGIC.len()..]).ok()
        } else {
            Some(bytes)
        }
    }

    pub fn put(&self, hash: &str, rgba: &[u8]) -> Result<()> {
        let path = self.entry_path(hash);
        let compressed = lz4_flex::compress_prepend_size(rgba);
        let mut payload = Vec::with_capacity(CACHE_MAGIC.len() + compressed.len());
        payload.extend_from_slice(CACHE_MAGIC);
        payload.extend_from_slice(&compressed);
        fs::write(&path, payload)
            .with_context(|| format!("Failed to write cache entry {}", path.display()))?;
        Ok(())
    }

    pub fn stats(&self) -> Result<CacheStats> {
        let mut stats = CacheStats::default();
        if !self.root.exists() {
            return Ok(stats);
        }
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let meta = entry.metadata()?;
            if meta.is_file() {
                stats.total_entries += 1;
                stats.total_bytes += meta.len();
            }
        }
        Ok(stats)
    }

    pub fn clean(&self) -> Result<usize> {
        let mut removed = 0;
        if !self.root.exists() {
            return Ok(0);
        }
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            if entry.metadata()?.is_file() {
                fs::remove_file(entry.path())?;
                removed += 1;
            }
        }
        Ok(removed)
    }
}
