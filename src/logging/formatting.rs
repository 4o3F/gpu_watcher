use std::{
    fmt,
    io::{self, Write},
};

use tracing::{Dispatch, Event, Metadata, Subscriber};
use tracing_subscriber::{
    filter::filter_fn,
    fmt::{FmtContext, FormatEvent, FormatFields, MakeWriter, format::Writer},
    prelude::*,
    registry::LookupSpan,
};

use super::{
    Failures, LogFailure, Message, Producer, Record, TRAINING_OUTPUT_TARGET, TRAINING_TARGET,
};

pub(super) fn dispatch(producer: Producer) -> Dispatch {
    let json = tracing_subscriber::fmt::layer()
        .json()
        .flatten_event(true)
        .with_current_span(true)
        .with_span_list(false)
        .with_target(false)
        .with_ansi(false)
        .map_event_format(|inner| CheckedFormat {
            inner,
            failures: producer.failures.clone(),
        })
        .log_internal_errors(false)
        .with_writer(Writers {
            producer: producer.clone(),
            console: false,
        })
        .with_filter(filter_fn(own_target));
    let console = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_target(false)
        .map_event_format(|inner| CheckedFormat {
            inner,
            failures: producer.failures.clone(),
        })
        .log_internal_errors(false)
        .with_writer(Writers {
            producer,
            console: true,
        })
        .with_filter(filter_fn(|metadata| {
            own_target(metadata) && metadata.target() != TRAINING_OUTPUT_TARGET
        }));
    Dispatch::new(tracing_subscriber::registry().with(json).with(console))
}

fn own_target(metadata: &Metadata<'_>) -> bool {
    metadata.target() == "gpu_watcher" || metadata.target().starts_with("gpu_watcher::")
}

// The built-in formatters own all field encoding and line layout. This adapter
// only exposes formatting failures through the same channel as IO failures.
struct CheckedFormat<F> {
    inner: F,
    failures: Failures,
}

impl<S, N, F> FormatEvent<S, N> for CheckedFormat<F>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
    F: FormatEvent<S, N>,
{
    fn format_event(
        &self,
        context: &FmtContext<'_, S, N>,
        writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        self.inner
            .format_event(context, writer, event)
            .inspect_err(|error| {
                self.failures
                    .set(LogFailure::new("format tracing event", error));
            })
    }
}

struct Writers {
    producer: Producer,
    console: bool,
}

impl<'a> MakeWriter<'a> for Writers {
    type Writer = EventWriter;

    fn make_writer(&'a self) -> Self::Writer {
        EventWriter {
            producer: self.producer.clone(),
            console: self.console,
            training: false,
            bytes: Vec::new(),
        }
    }

    fn make_writer_for(&'a self, metadata: &Metadata<'_>) -> Self::Writer {
        let mut writer = self.make_writer();
        writer.training = matches!(metadata.target(), TRAINING_TARGET | TRAINING_OUTPUT_TARGET);
        writer
    }
}

// One writer belongs to one formatted event. Buffering until Drop preserves
// event boundaries even if a formatter writes its output in several chunks.
struct EventWriter {
    producer: Producer,
    console: bool,
    training: bool,
    bytes: Vec<u8>,
}

impl Write for EventWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.producer.failures.check().map_err(io::Error::other)?;
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for EventWriter {
    fn drop(&mut self) {
        if self.bytes.is_empty() {
            return;
        }
        let bytes = std::mem::take(&mut self.bytes);
        let message = if self.console {
            Message::Console(bytes)
        } else {
            Message::Event(Record {
                training: self.training,
                line: bytes,
            })
        };
        let _ = self.producer.send(message);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn native_formatters_preserve_types_escaping_and_run_span_context() {
        let (sender, receiver) = mpsc::sync_channel(8);
        let producer = Producer {
            sender,
            failures: Failures::new(),
        };
        let dispatch = dispatch(producer);
        let message = "quotes \" slash \\ newline\n中文";
        tracing::dispatcher::with_default(&dispatch, || {
            let span = tracing::info_span!(target: "gpu_watcher", "run", schema_version = 1, task_name = "任务", run_id = "test-id");
            let _entered = span.enter();
            let foreign = tracing::info_span!(target: "foreign_http_client", "request", url = "https://example.invalid/private-key");
            let _foreign = foreign.enter();
            tracing::info!(target: "gpu_watcher", event = "sample", count = 7, ratio = 0.125, enabled = true, message);
        });
        let messages: Vec<_> = receiver.try_iter().collect();
        assert_eq!(messages.len(), 2);
        let Message::Event(record) = &messages[0] else {
            panic!("JSON must reach the writer before console text")
        };
        let json: serde_json::Value = serde_json::from_slice(&record.line).unwrap();
        assert_eq!(json["message"], message);
        assert_eq!(json["count"], 7);
        assert_eq!(json["ratio"], 0.125);
        assert_eq!(json["enabled"], true);
        assert_eq!(json["span"]["task_name"], "任务");
        assert_eq!(json["span"]["run_id"], "test-id");
        assert_eq!(json["level"], "INFO");
        assert!(
            !std::str::from_utf8(&record.line)
                .unwrap()
                .contains("private-key")
        );
        assert!(json.get("fields").is_none());
        assert!(json.get("spans").is_none());
        let Message::Console(console) = &messages[1] else {
            panic!("expected native text formatter")
        };
        let console = std::str::from_utf8(console).unwrap();
        assert!(console.contains("INFO"));
        assert!(console.contains("count=7"));
        assert!(!console.contains('\u{1b}'));
        assert!(!console.contains("private-key"));
    }

    #[test]
    fn native_formatter_errors_are_reported_without_writing_an_invalid_json_line() {
        struct FailingClock;
        impl tracing_subscriber::fmt::time::FormatTime for FailingClock {
            fn format_time(&self, _: &mut Writer<'_>) -> fmt::Result {
                Err(fmt::Error)
            }
        }
        let (sender, receiver) = mpsc::sync_channel(8);
        let failures = Failures::new();
        let layer = tracing_subscriber::fmt::layer()
            .json()
            .with_timer(FailingClock)
            .map_event_format(|inner| CheckedFormat {
                inner,
                failures: failures.clone(),
            })
            .log_internal_errors(false)
            .with_writer(Writers {
                producer: Producer {
                    sender,
                    failures: failures.clone(),
                },
                console: false,
            });
        let dispatch = Dispatch::new(tracing_subscriber::registry().with(layer));
        tracing::dispatcher::with_default(
            &dispatch,
            || tracing::info!(target: "gpu_watcher", "cannot format"),
        );
        assert_eq!(
            failures.check().unwrap_err().operation,
            "format tracing event"
        );
        assert!(receiver.try_recv().is_err());
    }
}
