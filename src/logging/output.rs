use base64::{Engine, engine::general_purpose::STANDARD};
use tokio::io::{AsyncRead, AsyncReadExt};

use super::{LogFailure, TRAINING_OUTPUT_TARGET, TrainingLog};

const READ_SIZE: usize = 16 * 1024;

#[derive(Clone, Copy, Debug)]
pub enum OutputStream {
    Stdout,
    Stderr,
}

impl OutputStream {
    fn as_str(self) -> &'static str {
        match self {
            Self::Stdout => "stdout",
            Self::Stderr => "stderr",
        }
    }
}

enum Chunk {
    Text(String),
    Bytes(Vec<u8>),
}

#[derive(Default)]
struct Decoder {
    pending: Vec<u8>,
}

impl Decoder {
    fn push(&mut self, input: &[u8]) -> Option<Chunk> {
        let mut bytes = std::mem::take(&mut self.pending);
        bytes.extend_from_slice(input);
        match std::str::from_utf8(&bytes) {
            Ok(_) => Some(Chunk::Text(
                String::from_utf8(bytes).expect("UTF-8 was checked"),
            )),
            Err(error) if error.error_len().is_none() => {
                self.pending = bytes.split_off(error.valid_up_to());
                (!bytes.is_empty())
                    .then(|| Chunk::Text(String::from_utf8(bytes).expect("valid UTF-8 prefix")))
            }
            Err(_) => Some(Chunk::Bytes(bytes)),
        }
    }
}

impl TrainingLog {
    /// Read a bounded stream, preserving CR/LF, partial lines, UTF-8 and arbitrary bytes.
    /// Synchronous tracing backpressure is offloaded so it does not block the async supervisor.
    pub async fn capture<R: AsyncRead + Unpin>(
        &self,
        mut reader: R,
        stream: OutputStream,
    ) -> Result<u64, LogFailure> {
        let mut buffer = [0; READ_SIZE];
        let mut decoder = Decoder::default();
        let mut count = 0u64;
        loop {
            self.producer.failures.check()?;
            let read = tokio::select! {
                biased;
                error = self.producer.failures.wait() => return Err(error),
                result = reader.read(&mut buffer) => result,
            };
            let read = match read {
                Ok(read) => read,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    return Err(self
                        .producer
                        .failures
                        .set(LogFailure::new("read training output", error)));
                }
            };
            if read == 0 {
                break;
            }
            count += read as u64;
            if let Some(chunk) = decoder.push(&buffer[..read]) {
                self.emit(chunk, stream).await?;
            }
        }
        if !decoder.pending.is_empty() {
            self.emit(Chunk::Bytes(decoder.pending), stream).await?;
        }
        let producer = self.producer.clone();
        tokio::task::spawn_blocking(move || producer.flush())
            .await
            .map_err(|error| {
                self.producer
                    .failures
                    .set(LogFailure::new("join output flush", error))
            })??;
        Ok(count)
    }

    async fn emit(&self, chunk: Chunk, stream: OutputStream) -> Result<(), LogFailure> {
        let log = self.clone();
        tokio::task::spawn_blocking(move || {
            log.record_event(|sequence| match chunk {
                Chunk::Text(message) => tracing::info!(target: TRAINING_OUTPUT_TARGET, event = "output", sequence, stream = stream.as_str(), encoding = "utf-8", message = %message),
                Chunk::Bytes(bytes) => tracing::info!(target: TRAINING_OUTPUT_TARGET, event = "output", sequence, stream = stream.as_str(), encoding = "base64", bytes_base64 = %STANDARD.encode(&bytes), message = %String::from_utf8_lossy(&bytes)),
            })
        }).await.map_err(|error| self.producer.failures.set(LogFailure::new("join output forwarding", error)))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_split_at_every_byte_is_reconstructed_without_lossy_replacement() {
        let original = "a中文🙂\r\npartial".as_bytes();
        let mut decoder = Decoder::default();
        let mut restored: Vec<u8> = Vec::new();
        for byte in original {
            if let Some(chunk) = decoder.push(&[*byte]) {
                let Chunk::Text(text) = chunk else {
                    panic!("valid UTF-8 must remain text")
                };
                restored.extend(text.as_bytes());
            }
            assert!(decoder.pending.len() <= 3);
        }
        assert!(decoder.pending.is_empty());
        assert_eq!(restored, original);
    }

    #[test]
    fn invalid_bytes_and_incomplete_eof_suffix_remain_reconstructable() {
        let mut decoder = Decoder::default();
        let original = b"text\xff\0";
        let Some(Chunk::Bytes(bytes)) = decoder.push(original) else {
            panic!("expected binary chunk")
        };
        assert_eq!(bytes, original);
        let Some(Chunk::Text(text)) = decoder.push(b"valid\xe2\x82") else {
            panic!("expected valid prefix")
        };
        assert_eq!(text, "valid");
        assert_eq!(decoder.pending, b"\xe2\x82");
    }

    #[test]
    fn no_newline_is_required_and_a_long_stream_does_not_accumulate_in_memory() {
        let mut decoder = Decoder::default();
        let chunk = vec![b'x'; READ_SIZE];
        for _ in 0..100 {
            let Some(Chunk::Text(text)) = decoder.push(&chunk) else {
                panic!("expected immediate output")
            };
            assert_eq!(text.len(), READ_SIZE);
            assert!(decoder.pending.is_empty());
        }
    }
}
