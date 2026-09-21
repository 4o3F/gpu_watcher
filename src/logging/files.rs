use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::{Path, PathBuf},
};

use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::json;
use uuid::Uuid;

use crate::config::ToolLogConfig;

pub(super) trait RecordSink: Send {
    fn append(&mut self, json_line: &[u8]) -> io::Result<()>;
    fn sync(&mut self) -> io::Result<()>;
}

pub(super) struct TrainingFile {
    file: File,
    directory: File,
}

impl TrainingFile {
    pub(super) fn create(root: &Path, name: &str) -> io::Result<(PathBuf, Self)> {
        let parent = root.join("training");
        fs::create_dir_all(&parent)?;
        let directory = parent.join(name);
        fs::DirBuilder::new().mode(0o700).create(&directory)?;
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(directory.join("training.jsonl"))?;
        File::open(&parent)?.sync_all()?;
        Ok((
            directory.clone(),
            Self {
                file,
                directory: File::open(directory)?,
            },
        ))
    }
}

impl RecordSink for TrainingFile {
    fn append(&mut self, line: &[u8]) -> io::Result<()> {
        self.file.write_all(line)
    }
    fn sync(&mut self) -> io::Result<()> {
        self.file.sync_all()?;
        self.directory.sync_all()
    }
}

pub(super) struct RollingFile {
    directory: PathBuf,
    lock: File,
    max_size: u64,
    max_files: usize,
}

impl RollingFile {
    pub(super) fn new(directory: PathBuf, limits: &ToolLogConfig) -> io::Result<Self> {
        fs::create_dir_all(&directory)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(directory.join("watcher.lock"))?;
        let writer = Self {
            directory,
            lock,
            max_size: limits.max_file_size_bytes,
            max_files: limits.max_files.get(),
        };
        writer.locked(|| {
            writer.prune()?;
            writer.current()?.sync_all()?;
            File::open(&writer.directory)?.sync_all()
        })?;
        Ok(writer)
    }

    fn locked<T>(&self, operation: impl FnOnce() -> io::Result<T>) -> io::Result<T> {
        self.lock.lock()?;
        let result = operation();
        let unlock = self.lock.unlock();
        match (result, unlock) {
            (Err(error), _) | (_, Err(error)) => Err(error),
            (Ok(value), Ok(())) => Ok(value),
        }
    }

    fn path(&self, index: usize) -> PathBuf {
        self.directory.join(if index == 0 {
            "watcher.jsonl".into()
        } else {
            format!("watcher.{index}.jsonl")
        })
    }

    fn index(name: &str) -> Option<usize> {
        if name == "watcher.jsonl" {
            return Some(0);
        }
        let index = name
            .strip_prefix("watcher.")?
            .strip_suffix(".jsonl")?
            .parse::<usize>()
            .ok()?;
        (index > 0 && name == format!("watcher.{index}.jsonl")).then_some(index)
    }

    fn prune(&self) -> io::Result<()> {
        for entry in fs::read_dir(&self.directory)? {
            let entry = entry?;
            let Some(index) = entry.file_name().to_str().and_then(Self::index) else {
                continue;
            };
            let metadata = fs::symlink_metadata(entry.path())?;
            if !metadata.is_file() {
                return Err(io::Error::other("managed tool log is not a regular file"));
            }
            // Retention applies only to this exact namespace, including when limits shrink.
            if index >= self.max_files || metadata.len() > self.max_size {
                fs::remove_file(entry.path())?;
            }
        }
        Ok(())
    }

    fn current(&self) -> io::Result<File> {
        let file = OpenOptions::new()
            .append(true)
            .create(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(self.path(0))?;
        if !file.metadata()?.is_file() {
            return Err(io::Error::other("tool log is not a regular file"));
        }
        Ok(file)
    }

    fn rotate(&self, current: &File) -> io::Result<()> {
        current.sync_all()?;
        // Enumerate existing files, rather than iterating a potentially large configured limit.
        let mut indices = Vec::new();
        for entry in fs::read_dir(&self.directory)? {
            let entry = entry?;
            if let Some(index) = entry.file_name().to_str().and_then(Self::index) {
                indices.push(index);
            }
        }
        indices.sort_unstable_by(|a, b| b.cmp(a));
        for index in indices {
            if index >= self.max_files - 1 {
                fs::remove_file(self.path(index))?;
            } else {
                fs::rename(self.path(index), self.path(index + 1))?;
            }
        }
        File::open(&self.directory)?.sync_all()
    }

    fn append_line(&self, line: &[u8]) -> io::Result<()> {
        if line.len() as u64 > self.max_size {
            return Err(io::Error::other(
                "tool record cannot fit within the configured file limit",
            ));
        }
        let mut current = self.current()?;
        if current.metadata()?.len().saturating_add(line.len() as u64) > self.max_size {
            self.rotate(&current)?;
            current = self.current()?;
        }
        current.write_all(line)
    }
}

impl RecordSink for RollingFile {
    fn append(&mut self, line: &[u8]) -> io::Result<()> {
        self.locked(|| {
            self.prune()?;
            if line.len() as u64 <= self.max_size { return self.append_line(line); }
            // Oversized events remain reconstructable; never cut raw JSON at the byte limit.
            let capacity = usize::try_from(self.max_size).unwrap_or(usize::MAX);
            let chunk_size = (capacity.saturating_sub(512) / 4 * 3).min(16 * 1024);
            if chunk_size == 0 { return Err(io::Error::other("tool log limit is too small for a fragment envelope")); }
            let fragment_id = Uuid::new_v4().to_string();
            let parts = line.len().div_ceil(chunk_size);
            for (part, chunk) in line.chunks(chunk_size).enumerate() {
                let mut fragment = serde_json::to_vec(&json!({
                    "schema_version": 1, "event": "tool_record_fragment", "fragment_id": fragment_id,
                    "part": part, "parts": parts, "encoding": "base64", "bytes_base64": STANDARD.encode(chunk)
                }))?;
                fragment.push(b'\n');
                self.append_line(&fragment)?;
            }
            Ok(())
        })
    }

    fn sync(&mut self) -> io::Result<()> {
        self.locked(|| {
            self.current()?.sync_all()?;
            File::open(&self.directory)?.sync_all()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{num::NonZeroUsize, os::unix::fs::symlink};

    fn limits(size: u64, count: usize) -> ToolLogConfig {
        ToolLogConfig {
            max_file_size_bytes: size,
            max_files: NonZeroUsize::new(count).unwrap(),
        }
    }

    fn lines(directory: &Path) -> Vec<serde_json::Value> {
        let mut paths = fs::read_dir(directory)
            .unwrap()
            .map(Result::unwrap)
            .filter_map(|entry| {
                RollingFile::index(&entry.file_name().to_string_lossy())
                    .map(|index| (index, entry.path()))
            })
            .collect::<Vec<_>>();
        paths.sort_by_key(|entry| std::cmp::Reverse(entry.0));
        paths
            .into_iter()
            .flat_map(|(_, path)| {
                fs::read_to_string(path)
                    .unwrap()
                    .lines()
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn bounds_size_and_count_without_touching_training_or_foreign_files() {
        let temp = tempfile::tempdir().unwrap();
        let tool = temp.path().join("tool");
        let mut writer = RollingFile::new(tool.clone(), &limits(1024, 3)).unwrap();
        fs::write(tool.join("foreign.jsonl"), "preserve").unwrap();
        fs::write(tool.join("watcher.001.jsonl"), "preserve").unwrap();
        let (_, mut training) = TrainingFile::create(temp.path(), "old-training").unwrap();
        training.append(b"original training bytes").unwrap();
        for index in 0..100 {
            writer
                .append(
                    format!(
                        "{{\"index\":{index},\"message\":\"{}\"}}\n",
                        "x".repeat(200)
                    )
                    .as_bytes(),
                )
                .unwrap();
        }
        writer.sync().unwrap();
        let managed = fs::read_dir(&tool)
            .unwrap()
            .map(Result::unwrap)
            .filter(|entry| RollingFile::index(&entry.file_name().to_string_lossy()).is_some())
            .collect::<Vec<_>>();
        assert!(managed.len() <= 3);
        assert!(
            managed
                .iter()
                .all(|entry| entry.metadata().unwrap().len() <= 1024)
        );
        assert_eq!(lines(&tool).last().unwrap()["index"], 99);
        assert_eq!(
            fs::read_to_string(tool.join("foreign.jsonl")).unwrap(),
            "preserve"
        );
        assert_eq!(
            fs::read_to_string(tool.join("watcher.001.jsonl")).unwrap(),
            "preserve"
        );
        assert_eq!(
            fs::read(temp.path().join("training/old-training/training.jsonl")).unwrap(),
            b"original training bytes"
        );
    }

    #[test]
    fn oversized_events_are_valid_json_fragments_and_reconstruct_exactly() {
        let temp = tempfile::tempdir().unwrap();
        let mut writer = RollingFile::new(temp.path().to_path_buf(), &limits(1024, 100)).unwrap();
        let mut original = serde_json::to_vec(&json!({"message": "训练\r\n".repeat(300)})).unwrap();
        original.push(b'\n');
        writer.append(&original).unwrap();
        let fragments = lines(temp.path());
        let mut reconstructed = Vec::new();
        for (part, fragment) in fragments.iter().enumerate() {
            assert_eq!(fragment["part"], part);
            assert_eq!(fragment["parts"], fragments.len());
            reconstructed.extend(
                STANDARD
                    .decode(fragment["bytes_base64"].as_str().unwrap())
                    .unwrap(),
            );
        }
        assert_eq!(reconstructed, original);
    }

    #[test]
    fn handles_single_file_retention_and_smaller_new_limits() {
        let temp = tempfile::tempdir().unwrap();
        let mut writer = RollingFile::new(temp.path().to_path_buf(), &limits(1024, 1)).unwrap();
        for _ in 0..20 {
            writer
                .append(format!("{{\"message\":\"{}\"}}\n", "x".repeat(200)).as_bytes())
                .unwrap();
        }
        assert!(!temp.path().join("watcher.1.jsonl").exists());
        fs::write(temp.path().join("watcher.7.jsonl"), "old").unwrap();
        fs::write(temp.path().join("watcher.2.jsonl"), "x".repeat(4096)).unwrap();
        RollingFile::new(temp.path().to_path_buf(), &limits(1024, 2)).unwrap();
        assert!(!temp.path().join("watcher.7.jsonl").exists());
        assert!(!temp.path().join("watcher.2.jsonl").exists());
    }

    #[test]
    fn reports_creation_append_and_rotation_failures_without_following_symlinks() {
        let temp = tempfile::tempdir().unwrap();
        let obstacle = temp.path().join("not-a-directory");
        fs::write(&obstacle, "preserve").unwrap();
        assert!(RollingFile::new(obstacle.clone(), &limits(1024, 2)).is_err());
        let directory = temp.path().join("tool");
        let mut writer = RollingFile::new(directory.clone(), &limits(1024, 2)).unwrap();
        fs::remove_file(directory.join("watcher.jsonl")).unwrap();
        symlink(&obstacle, directory.join("watcher.jsonl")).unwrap();
        assert!(writer.append(b"{}\n").is_err());
        assert_eq!(fs::read_to_string(obstacle).unwrap(), "preserve");
        fs::remove_file(directory.join("watcher.jsonl")).unwrap();
        fs::create_dir(directory.join("watcher.1.jsonl")).unwrap();
        assert!(writer.append(b"{}\n").is_err());
    }

    #[test]
    fn training_creation_never_reuses_or_truncates_an_existing_directory() {
        let temp = tempfile::tempdir().unwrap();
        let (path, mut writer) = TrainingFile::create(temp.path(), "same-name").unwrap();
        writer.append(b"keep this output").unwrap();
        writer.sync().unwrap();
        assert!(TrainingFile::create(temp.path(), "same-name").is_err());
        assert_eq!(
            fs::read(path.join("training.jsonl")).unwrap(),
            b"keep this output"
        );
    }
}
