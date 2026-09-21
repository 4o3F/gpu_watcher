use std::future::{Future, pending, ready};

use tokio::time::{Instant, MissedTickBehavior};

use crate::{
    config::{GpuConfig, WatchConfig},
    gpu::{GpuError, GpuPool, GpuSnapshot, GpuSource, PollDecision, PollStatus},
    outcome::CancelSignal,
};

#[derive(Debug)]
pub enum WaitResult {
    Ready(Vec<GpuSnapshot>),
    Cancelled(CancelSignal),
    TimedOut,
}

/// Resolve and query GPUs without blocking signal or timeout handling.
/// Only one driver job can be in flight, and a failed query is never retried.
pub async fn wait_for_gpus<S, Init, Cancel, Progress>(
    initialize: Init,
    requirements: GpuConfig,
    settings: &WatchConfig,
    cancelled: Cancel,
    mut progress: Progress,
) -> Result<WaitResult, GpuError>
where
    S: GpuSource,
    Init: FnOnce() -> Result<S, GpuError> + Send + 'static,
    Cancel: Future<Output = CancelSignal>,
    Progress: FnMut(PollStatus),
{
    let deadline = settings
        .timeout
        .map(|duration| {
            Instant::now()
                .checked_add(duration)
                .ok_or(GpuError::InvalidTiming)
        })
        .transpose()?;
    let timed_out = async {
        match deadline {
            Some(deadline) => tokio::time::sleep_until(deadline).await,
            None => pending().await,
        }
    };
    tokio::pin!(cancelled, timed_out);

    // Honor an already observed cancellation before initializing the driver.
    tokio::select! {
        biased;
        signal = &mut cancelled => return Ok(WaitResult::Cancelled(signal)),
        () = &mut timed_out => return Ok(WaitResult::TimedOut),
        () = ready(()) => {}
    }
    let initialize = tokio::task::spawn_blocking(move || GpuPool::new(initialize()?, requirements));
    let mut pool = tokio::select! {
        biased;
        signal = &mut cancelled => return Ok(WaitResult::Cancelled(signal)),
        () = &mut timed_out => return Ok(WaitResult::TimedOut),
        result = initialize => result??,
    };

    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        return Ok(WaitResult::TimedOut);
    }

    let mut interval = tokio::time::interval(settings.poll_interval);
    interval.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            biased;
            signal = &mut cancelled => return Ok(WaitResult::Cancelled(signal)),
            () = &mut timed_out => return Ok(WaitResult::TimedOut),
            _ = interval.tick() => {}
        }
        let sample = tokio::task::spawn_blocking(move || {
            let result = pool.poll();
            (pool, result)
        });
        let (next_pool, decision) = tokio::select! {
            biased;
            signal = &mut cancelled => return Ok(WaitResult::Cancelled(signal)),
            () = &mut timed_out => return Ok(WaitResult::TimedOut),
            result = sample => result?,
        };
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return Ok(WaitResult::TimedOut);
        }
        pool = next_pool;
        match decision? {
            PollDecision::Ready(selected) => return Ok(WaitResult::Ready(selected)),
            PollDecision::Waiting(status) => progress(status),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::DeviceSelector,
        gpu::{GpuIdentity, GpuMetrics},
    };
    use nvml_wrapper::error::NvmlError;
    use std::{
        collections::VecDeque,
        num::NonZeroU32,
        sync::{Arc, Mutex},
        time::Duration,
    };

    struct FakeSource {
        samples: VecDeque<Result<u64, GpuError>>,
        times: Arc<Mutex<Vec<Instant>>>,
    }

    impl GpuSource for FakeSource {
        fn device_count(&mut self) -> Result<u32, GpuError> {
            Ok(1)
        }
        fn resolve(&mut self, _: &DeviceSelector) -> Result<GpuIdentity, GpuError> {
            Ok(GpuIdentity {
                index: 0,
                uuid: "GPU-00000000-0000-0000-0000-000000000000".into(),
            })
        }
        fn sample(&mut self, _: &GpuIdentity) -> Result<GpuMetrics, GpuError> {
            self.times.lock().unwrap().push(Instant::now());
            let free = self
                .samples
                .pop_front()
                .expect("unexpected additional poll")?;
            Ok(GpuMetrics {
                free_memory_bytes: free,
                total_memory_bytes: 1000,
                utilization_percent: 0,
            })
        }
    }

    fn requirements() -> GpuConfig {
        GpuConfig {
            count: NonZeroU32::new(1).unwrap(),
            min_free_memory_bytes: 100,
            max_utilization_percent: 10,
            devices: None,
        }
    }

    fn settings(timeout: Option<Duration>) -> WatchConfig {
        WatchConfig {
            poll_interval: Duration::from_secs(1),
            timeout,
        }
    }

    fn source(samples: Vec<Result<u64, GpuError>>) -> FakeSource {
        FakeSource {
            samples: samples.into(),
            times: Arc::default(),
        }
    }

    struct BlockFirstSample {
        inner: FakeSource,
        entered: Option<tokio::sync::oneshot::Sender<()>>,
        release: std::sync::mpsc::Receiver<()>,
    }

    impl GpuSource for BlockFirstSample {
        fn device_count(&mut self) -> Result<u32, GpuError> {
            self.inner.device_count()
        }
        fn resolve(&mut self, selector: &DeviceSelector) -> Result<GpuIdentity, GpuError> {
            self.inner.resolve(selector)
        }
        fn sample(&mut self, device: &GpuIdentity) -> Result<GpuMetrics, GpuError> {
            let result = self.inner.sample(device);
            if let Some(entered) = self.entered.take() {
                let _ = entered.send(());
                self.release
                    .recv_timeout(Duration::from_secs(5))
                    .expect("test must release its simulated driver call");
            }
            result
        }
    }

    #[tokio::test(start_paused = true)]
    async fn starts_immediately_and_returns_on_the_first_qualifying_poll() {
        let probe = source(vec![Ok(100)]);
        let times = probe.times.clone();
        let start = Instant::now();
        let result = wait_for_gpus(
            move || Ok(probe),
            requirements(),
            &settings(None),
            pending(),
            |_| panic!("should not wait"),
        )
        .await
        .unwrap();
        assert!(matches!(result, WaitResult::Ready(_)));
        assert_eq!(*times.lock().unwrap(), [start]);
    }

    #[tokio::test(start_paused = true)]
    async fn polls_at_the_configured_interval_without_a_stability_delay() {
        let probe = source(vec![Ok(0), Ok(99), Ok(100)]);
        let times = probe.times.clone();
        let start = Instant::now();
        let mut progress = Vec::new();
        let result = wait_for_gpus(
            move || Ok(probe),
            requirements(),
            &settings(None),
            pending(),
            |status| progress.push(status),
        )
        .await
        .unwrap();
        assert!(matches!(result, WaitResult::Ready(_)));
        assert_eq!(
            *times.lock().unwrap(),
            [
                start,
                start + Duration::from_secs(1),
                start + Duration::from_secs(2)
            ]
        );
        assert_eq!(progress.len(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn timeout_precedes_a_poll_at_the_deadline() {
        let probe = source(vec![Ok(0), Ok(0)]);
        let times = probe.times.clone();
        let start = Instant::now();
        let result = wait_for_gpus(
            move || Ok(probe),
            requirements(),
            &settings(Some(Duration::from_secs(2))),
            pending(),
            |_| {},
        )
        .await
        .unwrap();
        assert!(matches!(result, WaitResult::TimedOut));
        assert_eq!(Instant::now() - start, Duration::from_secs(2));
        assert_eq!(times.lock().unwrap().len(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn cancels_during_waiting_and_never_starts_another_poll() {
        let probe = source(vec![Ok(0)]);
        let times = probe.times.clone();
        let cancel = async {
            tokio::time::sleep(Duration::from_millis(500)).await;
            CancelSignal::Terminate
        };
        let result = wait_for_gpus(
            move || Ok(probe),
            requirements(),
            &settings(None),
            cancel,
            |_| {},
        )
        .await
        .unwrap();
        assert!(matches!(
            result,
            WaitResult::Cancelled(CancelSignal::Terminate)
        ));
        assert_eq!(times.lock().unwrap().len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn prior_cancellation_does_not_initialize_the_driver() {
        let result = wait_for_gpus::<FakeSource, _, _, _>(
            || panic!("must not initialize"),
            requirements(),
            &settings(None),
            ready(CancelSignal::Interrupt),
            |_| {},
        )
        .await
        .unwrap();
        assert!(matches!(
            result,
            WaitResult::Cancelled(CancelSignal::Interrupt)
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn sample_failures_are_returned_immediately_without_retry() {
        let probe = source(vec![Err(GpuError::Nvml {
            operation: "sample".into(),
            source: NvmlError::GpuLost,
        })]);
        let times = probe.times.clone();
        let start = Instant::now();
        let result = wait_for_gpus(
            move || Ok(probe),
            requirements(),
            &settings(None),
            pending(),
            |_| panic!("must not report normal waiting"),
        )
        .await;
        assert!(matches!(
            result,
            Err(GpuError::Nvml {
                source: NvmlError::GpuLost,
                ..
            })
        ));
        assert_eq!(times.lock().unwrap().len(), 1);
        assert_eq!(Instant::now(), start);
    }

    #[tokio::test(start_paused = true)]
    async fn initialization_failure_is_not_treated_as_busy_gpus() {
        let result = wait_for_gpus::<FakeSource, _, _, _>(
            || {
                Err(GpuError::Nvml {
                    operation: "initialize".into(),
                    source: NvmlError::DriverNotLoaded,
                })
            },
            requirements(),
            &settings(None),
            pending(),
            |_| panic!("must not wait"),
        )
        .await;
        assert!(matches!(
            result,
            Err(GpuError::Nvml {
                source: NvmlError::DriverNotLoaded,
                ..
            })
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn slow_initialization_is_included_in_the_wait_deadline() {
        let (entered, started) = tokio::sync::oneshot::channel();
        let (release, blocked) = std::sync::mpsc::channel();
        let job = tokio::spawn(async move {
            wait_for_gpus(
                move || {
                    let _ = entered.send(());
                    blocked.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(source(vec![Ok(100)]))
                },
                requirements(),
                &settings(Some(Duration::from_secs(2))),
                pending(),
                |_| {},
            )
            .await
        });
        started.await.unwrap();
        tokio::time::advance(Duration::from_secs(2)).await;
        let result = job.await.unwrap();
        release.send(()).unwrap();
        assert!(matches!(result.unwrap(), WaitResult::TimedOut));
    }

    #[tokio::test(start_paused = true)]
    async fn slow_query_does_not_block_timeout_or_return_an_expired_selection() {
        let (entered, started) = tokio::sync::oneshot::channel();
        let (release, blocked) = std::sync::mpsc::channel();
        let probe = BlockFirstSample {
            inner: source(vec![Ok(100)]),
            entered: Some(entered),
            release: blocked,
        };
        let job = tokio::spawn(async move {
            wait_for_gpus(
                move || Ok(probe),
                requirements(),
                &settings(Some(Duration::from_secs(2))),
                pending(),
                |_| {},
            )
            .await
        });
        started.await.unwrap();
        tokio::time::advance(Duration::from_secs(2)).await;
        let result = job.await.unwrap();
        release.send(()).unwrap();
        assert!(matches!(result.unwrap(), WaitResult::TimedOut));
    }

    #[tokio::test(start_paused = true)]
    async fn slow_query_does_not_block_cancellation() {
        let (entered, started) = tokio::sync::oneshot::channel();
        let (release, blocked) = std::sync::mpsc::channel();
        let (cancel, cancelled) = tokio::sync::oneshot::channel();
        let probe = BlockFirstSample {
            inner: source(vec![Ok(100)]),
            entered: Some(entered),
            release: blocked,
        };
        let job = tokio::spawn(async move {
            wait_for_gpus(
                move || Ok(probe),
                requirements(),
                &settings(None),
                async { cancelled.await.unwrap() },
                |_| {},
            )
            .await
        });
        started.await.unwrap();
        cancel.send(CancelSignal::Interrupt).unwrap();
        let result = job.await.unwrap();
        release.send(()).unwrap();
        assert!(matches!(
            result.unwrap(),
            WaitResult::Cancelled(CancelSignal::Interrupt)
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn slow_queries_skip_missed_ticks_without_overlapping_or_bursting() {
        let (entered, started) = tokio::sync::oneshot::channel();
        let (release, blocked) = std::sync::mpsc::channel();
        let probe = source(vec![Ok(0), Ok(0), Ok(100)]);
        let times = probe.times.clone();
        let probe = BlockFirstSample {
            inner: probe,
            entered: Some(entered),
            release: blocked,
        };
        let start = Instant::now();
        let job = tokio::spawn(async move {
            wait_for_gpus(
                move || Ok(probe),
                requirements(),
                &settings(None),
                pending(),
                |_| {},
            )
            .await
        });
        started.await.unwrap();
        tokio::time::advance(Duration::from_millis(2500)).await;
        assert_eq!(
            times.lock().unwrap().len(),
            1,
            "a blocked query must not overlap another round"
        );
        release.send(()).unwrap();
        assert!(matches!(job.await.unwrap().unwrap(), WaitResult::Ready(_)));
        assert_eq!(
            *times.lock().unwrap(),
            [
                start,
                start + Duration::from_millis(2500),
                start + Duration::from_secs(3)
            ]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn worker_panics_are_reported_as_faults_instead_of_waiting_forever() {
        let result = wait_for_gpus::<FakeSource, _, _, _>(
            || panic!("injected worker panic"),
            requirements(),
            &settings(None),
            pending(),
            |_| {},
        )
        .await;
        assert!(matches!(result, Err(GpuError::Worker(_))));
    }
}
