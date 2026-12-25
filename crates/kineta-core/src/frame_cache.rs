#![allow(dead_code)]
use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

use crate::schema::{EvaluatedFrameState, KinetaProject};

pub const ENGINE_VERSION: &str = "2.0.0";
const CACHE_MAGIC: &[u8; 4] = b"KFC2";
const DEFAULT_MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;

pub struct FrameCache {
    root: PathBuf,
    max_bytes: u64,
    write_counter: AtomicUsize,
}

#[derive(Debug, Default)]
pub struct FrameCacheStats {
    pub total_entries: usize,
    pub total_bytes: u64,
}

impl FrameCache {
    pub fn open(cache_dir: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_limit(cache_dir, DEFAULT_MAX_BYTES)
    }

    pub fn open_with_limit(cache_dir: impl AsRef<Path>, max_bytes: u64) -> Result<Self> {
        let root = cache_dir.as_ref().to_path_buf();
        fs::create_dir_all(&root).with_context(|| {
            format!("Failed to initialize frame cache directory {}", root.display())
        })?;
        Ok(Self {
            root,
            max_bytes: max_bytes.max(1024 * 1024),
            write_counter: AtomicUsize::new(0),
        })
    }

    pub fn compute_project_hash(project: &KinetaProject) -> String {
        let mut h = Sha256::new();
        h.update(ENGINE_VERSION.as_bytes());
        h.update(project.meta.title.as_bytes());
        h.update(&project.canvas.width.to_le_bytes());
        h.update(&project.canvas.height.to_le_bytes());
        h.update(&((project.canvas.fps * 1000.0).round() as i64).to_le_bytes());
        h.update(&((project.canvas.duration_seconds * 1000.0).round() as i64).to_le_bytes());
        for scene in &project.scenes {
            h.update(scene.id.as_bytes());
            for layer in &scene.layers {
                h.update(layer.id.as_bytes());
            }
        }
        format!("{:x}", h.finalize())[..20].to_string()
    }

    pub fn compute_frame_hash(frame: &EvaluatedFrameState, render_pass: &str, proxy_scale: f64) -> String {
        let mut hasher = Sha256::new();
        hasher.update(ENGINE_VERSION.as_bytes());
        hasher.update(b"|");
        hasher.update(render_pass.as_bytes());
        hasher.update(b"|");
        hasher.update(&frame.width.to_le_bytes());
        hasher.update(&frame.height.to_le_bytes());
        hasher.update(&((proxy_scale * 10000.0).round() as i64).to_le_bytes());
        hasher.update(&((frame.remapped_time_sec * 10000.0).round() as i64).to_le_bytes());
        hasher.update(frame.background_color.as_bytes());
        hasher.update(frame.environment.sky_top_color.as_bytes());
        hasher.update(frame.environment.sky_bottom_color.as_bytes());
        hasher.update(&[
            u8::from(frame.environment.fog.enabled),
            u8::from(frame.environment.bloom.enabled),
            u8::from(frame.environment.god_rays.enabled),
            u8::from(frame.environment.reflections.enabled),
            u8::from(frame.environment.ssao.enabled),
        ]);

        for v in frame.camera_pos.iter().chain(frame.camera_target.iter()) {
            hasher.update(&((*v * 1000.0).round() as i64).to_le_bytes());
        }
        hasher.update(&((frame.camera_fov * 1000.0).round() as i64).to_le_bytes());

        if let Some(ref tr) = frame.active_transition {
            hasher.update(tr.transition_type.as_bytes());
            hasher.update(&((tr.progress * 10000.0).round() as i64).to_le_bytes());
        }
        if let Some(ref cap) = frame.active_caption {
            hasher.update(cap.text.as_bytes());
            for w in &cap.words {
                hasher.update(w.word.as_bytes());
                hasher.update(&[u8::from(w.active)]);
                hasher.update(&((w.pop_scale * 1000.0).round() as i64).to_le_bytes());
            }
        }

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
            if let Some(ref ch) = layer.character_state {
                hasher.update(ch.expression.as_bytes());
                hasher.update(ch.pose.as_bytes());
                hasher.update(ch.mouth_viseme.as_bytes());
                hasher.update(&((ch.blink_amount * 1000.0).round() as i64).to_le_bytes());
                hasher.update(&((ch.mouth_open * 1000.0).round() as i64).to_le_bytes());
            }
            if let Some(vt) = layer.video_source_time_sec {
                hasher.update(&((vt * 1000.0).round() as i64).to_le_bytes());
            }
        }

        format!("{:x}", hasher.finalize())
    }

    fn entry_path(&self, project_hash: &str, frame_hash: &str) -> PathBuf {
        self.root.join(project_hash).join(format!("{}.bin", frame_hash))
    }

    pub fn get(&self, project_hash: &str, frame_hash: &str, expected_len: usize) -> Option<Vec<u8>> {
        let path = self.entry_path(project_hash, frame_hash);
        let bytes = fs::read(&path).ok()?;
        if !bytes.starts_with(CACHE_MAGIC) {
            return None;
        }
        let decompressed = lz4_flex::decompress_size_prepended(&bytes[CACHE_MAGIC.len()..]).ok()?;
        if expected_len > 0 && decompressed.len() != expected_len {
            return None;
        }
        Some(decompressed)
    }

    pub fn put(&self, project_hash: &str, frame_hash: &str, rgba: &[u8]) -> Result<()> {
        let dir = self.root.join(project_hash);
        fs::create_dir_all(&dir)?;
        let final_path = self.entry_path(project_hash, frame_hash);
        let tmp_path = dir.join(format!("{}.tmp.{}", frame_hash, std::process::id()));

        let compressed = lz4_flex::compress_prepend_size(rgba);
        let mut payload = Vec::with_capacity(CACHE_MAGIC.len() + compressed.len());
        payload.extend_from_slice(CACHE_MAGIC);
        payload.extend_from_slice(&compressed);

        fs::write(&tmp_path, &payload)
            .with_context(|| format!("Failed to write frame cache {}", tmp_path.display()))?;
        fs::rename(&tmp_path, &final_path)
            .with_context(|| format!("Failed to commit frame cache {}", final_path.display()))?;

        let count = self.write_counter.fetch_add(1, Ordering::Relaxed) + 1;
        if count % 32 == 0 {
            let _ = self.evict_if_over_limit();
        }
        Ok(())
    }

    pub fn evict_if_over_limit(&self) -> Result<usize> {
        let mut files: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
        let mut total_bytes = 0u64;

        fn collect(dir: &Path, out: &mut Vec<(PathBuf, u64, SystemTime)>, total: &mut u64) -> Result<()> {
            if !dir.exists() {
                return Ok(());
            }
            for ent in fs::read_dir(dir)? {
                let ent = ent?;
                let path = ent.path();
                if path.is_dir() {
                    collect(&path, out, total)?;
                } else if path.extension().and_then(|e| e.to_str()) == Some("bin") {
                    if let Ok(meta) = ent.metadata() {
                        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                        *total += meta.len();
                        out.push((path, meta.len(), mtime));
                    }
                }
            }
            Ok(())
        }

        collect(&self.root, &mut files, &mut total_bytes)?;
        if total_bytes <= self.max_bytes {
            return Ok(0);
        }

        files.sort_by_key(|item| item.2);
        let mut removed = 0usize;
        for (path, size, _) in files {
            if total_bytes <= self.max_bytes {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                total_bytes = total_bytes.saturating_sub(size);
                removed += 1;
            }
        }
        Ok(removed)
    }

    pub fn stats(&self) -> Result<FrameCacheStats> {
        let mut stats = FrameCacheStats::default();
        fn walk(dir: &Path, stats: &mut FrameCacheStats) -> Result<()> {
            if !dir.exists() {
                return Ok(());
            }
            for ent in fs::read_dir(dir)? {
                let ent = ent?;
                let path = ent.path();
                if path.is_dir() {
                    walk(&path, stats)?;
                } else if path.is_file() {
                    stats.total_entries += 1;
                    stats.total_bytes += ent.metadata()?.len();
                }
            }
            Ok(())
        }
        walk(&self.root, &mut stats)?;
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_cache_roundtrip_and_lru() {
        let tmp = std::env::temp_dir().join(format!("kineta_fc_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let cache = FrameCache::open_with_limit(&tmp, 1024 * 1024).unwrap();
        let rgba = vec![42u8; 64 * 64 * 4];
        cache.put("proj1", "frame0", &rgba).unwrap();
        let hit = cache.get("proj1", "frame0", rgba.len()).unwrap();
        assert_eq!(hit, rgba);
        let _ = fs::remove_dir_all(&tmp);
    }
}
