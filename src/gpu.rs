use std::collections::HashSet;

use nvml_wrapper::{Nvml, error::NvmlError};
use thiserror::Error;

use crate::config::{DeviceSelector, GpuConfig};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuIdentity {
    pub index: u32,
    pub uuid: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GpuMetrics {
    pub free_memory_bytes: u64,
    pub total_memory_bytes: u64,
    pub utilization_percent: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuSnapshot {
    pub device: GpuIdentity,
    pub metrics: GpuMetrics,
}

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("{operation}: {source}")]
    Nvml {
        operation: String,
        #[source]
        source: NvmlError,
    },
    #[error("configured GPU {0:?} was not found")]
    MissingDevice(DeviceSelector),
    #[error("candidate selectors resolve to the same physical GPU: {0}")]
    DuplicateDevice(String),
    #[error("requested {required} GPUs, but only {available} candidates exist")]
    NotEnoughCandidates { required: u32, available: usize },
    #[error("GPU {0} has MIG enabled; only whole GPUs are supported")]
    MigEnabled(u32),
    #[error("GPU {index} returned invalid state: {reason}")]
    InvalidState { index: u32, reason: &'static str },
    #[error("GPU worker did not complete: {0}")]
    Worker(#[from] tokio::task::JoinError),
    #[error("GPU wait duration exceeds the supported clock range")]
    InvalidTiming,
}

impl GpuError {
    pub fn is_configuration_error(&self) -> bool {
        matches!(
            self,
            Self::MissingDevice(_)
                | Self::DuplicateDevice(_)
                | Self::NotEnoughCandidates { .. }
                | Self::MigEnabled(_)
                | Self::InvalidTiming
        )
    }
}

/// The synchronous driver boundary. The wait loop runs these calls off its executor.
pub trait GpuSource: Send + 'static {
    fn device_count(&mut self) -> Result<u32, GpuError>;
    fn resolve(&mut self, selector: &DeviceSelector) -> Result<GpuIdentity, GpuError>;
    fn sample(&mut self, device: &GpuIdentity) -> Result<GpuMetrics, GpuError>;
}

pub struct NvmlSource {
    nvml: Nvml,
}

impl NvmlSource {
    pub fn new() -> Result<Self, GpuError> {
        let nvml = Nvml::init().map_err(|source| driver_error("initialize NVML", source))?;
        Ok(Self { nvml })
    }
}

impl GpuSource for NvmlSource {
    fn device_count(&mut self) -> Result<u32, GpuError> {
        self.nvml
            .device_count()
            .map_err(|source| driver_error("enumerate GPUs", source))
    }

    fn resolve(&mut self, selector: &DeviceSelector) -> Result<GpuIdentity, GpuError> {
        let device = match selector {
            DeviceSelector::Index(index) => self.nvml.device_by_index(*index),
            DeviceSelector::Uuid(uuid) => self.nvml.device_by_uuid(uuid.as_str()),
        }
        .map_err(|source| match source {
            NvmlError::NotFound | NvmlError::InvalidArg => {
                GpuError::MissingDevice(selector.clone())
            }
            other => driver_error(format!("resolve GPU {selector:?}"), other),
        })?;
        let index = device
            .index()
            .map_err(|source| driver_error("read GPU index", source))?;
        let uuid = device
            .uuid()
            .map_err(|source| driver_error(format!("read UUID for GPU {index}"), source))?;
        if !uuid.starts_with("GPU-") || uuid.len() != 40 {
            return Err(GpuError::InvalidState {
                index,
                reason: "expected a full physical GPU UUID",
            });
        }
        Ok(GpuIdentity { index, uuid })
    }

    fn sample(&mut self, identity: &GpuIdentity) -> Result<GpuMetrics, GpuError> {
        // Use the resolved UUID: a changing enumeration index must not select another card.
        let device = self
            .nvml
            .device_by_uuid(identity.uuid.as_str())
            .map_err(|source| {
                driver_error(format!("open GPU {} for sampling", identity.index), source)
            })?;
        match device.mig_mode() {
            Ok(mode) if mode.current != 0 => return Err(GpuError::MigEnabled(identity.index)),
            // NotSupported is the documented answer for cards without the optional MIG feature.
            Ok(_) | Err(NvmlError::NotSupported) => {}
            Err(source) => {
                return Err(driver_error(
                    format!("read MIG mode for GPU {}", identity.index),
                    source,
                ));
            }
        }
        let memory = device.memory_info().map_err(|source| {
            driver_error(format!("read memory for GPU {}", identity.index), source)
        })?;
        let utilization = device.utilization_rates().map_err(|source| {
            driver_error(
                format!("read utilization for GPU {}", identity.index),
                source,
            )
        })?;
        Ok(GpuMetrics {
            free_memory_bytes: memory.free,
            total_memory_bytes: memory.total,
            utilization_percent: utilization.gpu,
        })
    }
}

fn driver_error(operation: impl Into<String>, source: NvmlError) -> GpuError {
    GpuError::Nvml {
        operation: operation.into(),
        source,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PollStatus {
    pub eligible: usize,
    pub candidates: usize,
}

pub(crate) enum PollDecision {
    Ready(Vec<GpuSnapshot>),
    Waiting(PollStatus),
}

pub(crate) struct GpuPool<S> {
    source: S,
    requirements: GpuConfig,
    devices: Vec<GpuIdentity>,
}

impl<S: GpuSource> GpuPool<S> {
    pub(crate) fn new(mut source: S, requirements: GpuConfig) -> Result<Self, GpuError> {
        let selectors = match &requirements.devices {
            Some(selectors) => selectors.clone(),
            None => (0..source.device_count()?)
                .map(DeviceSelector::Index)
                .collect(),
        };
        let mut uuids = HashSet::new();
        let mut indices = HashSet::new();
        let mut devices = Vec::with_capacity(selectors.len());
        for selector in &selectors {
            let identity = source.resolve(selector)?;
            if !uuids.insert(identity.uuid.to_ascii_lowercase()) || !indices.insert(identity.index)
            {
                return Err(GpuError::DuplicateDevice(identity.uuid));
            }
            devices.push(identity);
        }
        if devices.len() < requirements.count.get() as usize {
            return Err(GpuError::NotEnoughCandidates {
                required: requirements.count.get(),
                available: devices.len(),
            });
        }
        Ok(Self {
            source,
            requirements,
            devices,
        })
    }

    pub(crate) fn poll(&mut self) -> Result<PollDecision, GpuError> {
        let mut eligible = Vec::new();
        // Finish every required query before declaring success, even if enough cards qualify early.
        for device in &self.devices {
            let metrics = self.source.sample(device)?;
            if metrics.total_memory_bytes == 0
                || metrics.free_memory_bytes > metrics.total_memory_bytes
            {
                return Err(GpuError::InvalidState {
                    index: device.index,
                    reason: "invalid memory capacity",
                });
            }
            if metrics.utilization_percent > 100 {
                return Err(GpuError::InvalidState {
                    index: device.index,
                    reason: "GPU utilization exceeds 100%",
                });
            }
            if metrics.free_memory_bytes >= self.requirements.min_free_memory_bytes
                && metrics.utilization_percent
                    <= u32::from(self.requirements.max_utilization_percent)
            {
                eligible.push(GpuSnapshot {
                    device: device.clone(),
                    metrics,
                });
            }
        }
        if eligible.len() < self.requirements.count.get() as usize {
            return Ok(PollDecision::Waiting(PollStatus {
                eligible: eligible.len(),
                candidates: self.devices.len(),
            }));
        }
        eligible.sort_by(|a, b| {
            b.metrics
                .free_memory_bytes
                .cmp(&a.metrics.free_memory_bytes)
                .then_with(|| {
                    a.metrics
                        .utilization_percent
                        .cmp(&b.metrics.utilization_percent)
                })
                .then_with(|| a.device.index.cmp(&b.device.index))
        });
        eligible.truncate(self.requirements.count.get() as usize);
        Ok(PollDecision::Ready(eligible))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        collections::HashMap,
        num::NonZeroU32,
        sync::{Arc, Mutex},
    };

    #[derive(Clone, Debug, Eq, PartialEq)]
    enum Call {
        Count,
        Resolve(DeviceSelector),
        Sample(u32),
    }

    struct FakeSource {
        metrics: Vec<GpuMetrics>,
        calls: Arc<Mutex<Vec<Call>>>,
        fail_sample: Option<u32>,
        aliases: HashMap<String, u32>,
    }

    fn identity(index: u32) -> GpuIdentity {
        GpuIdentity {
            index,
            uuid: format!("GPU-{index:08x}-0000-0000-0000-000000000000"),
        }
    }

    fn metrics(free: u64, utilization: u32) -> GpuMetrics {
        GpuMetrics {
            free_memory_bytes: free,
            total_memory_bytes: 1000,
            utilization_percent: utilization,
        }
    }

    fn source(metrics: Vec<GpuMetrics>) -> FakeSource {
        let aliases = (0..metrics.len() as u32)
            .map(|index| (identity(index).uuid, index))
            .collect();
        FakeSource {
            metrics,
            calls: Arc::default(),
            fail_sample: None,
            aliases,
        }
    }

    impl GpuSource for FakeSource {
        fn device_count(&mut self) -> Result<u32, GpuError> {
            self.calls.lock().unwrap().push(Call::Count);
            Ok(self.metrics.len() as u32)
        }
        fn resolve(&mut self, selector: &DeviceSelector) -> Result<GpuIdentity, GpuError> {
            self.calls
                .lock()
                .unwrap()
                .push(Call::Resolve(selector.clone()));
            let index = match selector {
                DeviceSelector::Index(index) => *index,
                DeviceSelector::Uuid(uuid) => *self
                    .aliases
                    .get(uuid)
                    .ok_or_else(|| GpuError::MissingDevice(selector.clone()))?,
            };
            if index as usize >= self.metrics.len() {
                return Err(GpuError::MissingDevice(selector.clone()));
            }
            Ok(identity(index))
        }
        fn sample(&mut self, device: &GpuIdentity) -> Result<GpuMetrics, GpuError> {
            self.calls.lock().unwrap().push(Call::Sample(device.index));
            if self.fail_sample == Some(device.index) {
                return Err(driver_error("injected sample failure", NvmlError::GpuLost));
            }
            Ok(self.metrics[device.index as usize])
        }
    }

    fn requirements(count: u32, devices: Option<Vec<DeviceSelector>>) -> GpuConfig {
        GpuConfig {
            count: NonZeroU32::new(count).unwrap(),
            min_free_memory_bytes: 100,
            max_utilization_percent: 10,
            devices,
        }
    }

    #[test]
    fn checks_all_candidates_before_selecting_even_when_enough_are_already_available() {
        let mut probe = source(vec![metrics(200, 0); 3]);
        let calls = probe.calls.clone();
        probe.fail_sample = Some(2);
        let mut pool = GpuPool::new(probe, requirements(1, None)).unwrap();
        assert!(matches!(
            pool.poll(),
            Err(GpuError::Nvml {
                source: NvmlError::GpuLost,
                ..
            })
        ));
        let calls = calls.lock().unwrap();
        assert!(calls.ends_with(&[Call::Sample(0), Call::Sample(1), Call::Sample(2)]));
    }

    #[test]
    fn explicit_scope_never_enumerates_resolves_or_samples_excluded_cards() {
        let mut probe = source(vec![metrics(200, 0); 3]);
        probe.fail_sample = Some(0);
        let calls = probe.calls.clone();
        let selector = DeviceSelector::Uuid(identity(2).uuid);
        let mut pool = GpuPool::new(probe, requirements(1, Some(vec![selector.clone()]))).unwrap();
        let PollDecision::Ready(selected) = pool.poll().unwrap() else {
            panic!("expected selection")
        };
        assert_eq!(selected[0].device.index, 2);
        assert_eq!(
            *calls.lock().unwrap(),
            [Call::Resolve(selector), Call::Sample(2)]
        );
    }

    #[test]
    fn recognizes_index_and_uuid_aliases_as_one_physical_device() {
        let result = GpuPool::new(
            source(vec![metrics(200, 0)]),
            requirements(
                1,
                Some(vec![
                    DeviceSelector::Index(0),
                    DeviceSelector::Uuid(identity(0).uuid),
                ]),
            ),
        );
        assert!(matches!(result, Err(GpuError::DuplicateDevice(_))));
    }

    #[test]
    fn rejects_missing_devices_and_insufficient_physical_candidates() {
        for selector in [
            DeviceSelector::Index(2),
            DeviceSelector::Uuid(identity(2).uuid),
        ] {
            let error = GpuPool::new(
                source(vec![metrics(200, 0)]),
                requirements(1, Some(vec![selector])),
            )
            .err()
            .unwrap();
            assert!(matches!(error, GpuError::MissingDevice(_)));
            assert!(error.is_configuration_error());
        }
        for available in [0, 1] {
            let error = GpuPool::new(
                source(vec![metrics(200, 0); available]),
                requirements(2, None),
            )
            .err()
            .unwrap();
            assert!(matches!(
                error,
                GpuError::NotEnoughCandidates { required: 2, .. }
            ));
        }
    }

    #[test]
    fn threshold_boundaries_are_inclusive_and_both_conditions_are_required() {
        let mut pool = GpuPool::new(
            source(vec![metrics(100, 10), metrics(99, 0), metrics(200, 11)]),
            requirements(1, None),
        )
        .unwrap();
        let PollDecision::Ready(selected) = pool.poll().unwrap() else {
            panic!("expected selection")
        };
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].device.index, 0);
        let mut pool = GpuPool::new(
            source(vec![metrics(100, 10), metrics(99, 0)]),
            requirements(2, None),
        )
        .unwrap();
        let PollDecision::Waiting(status) = pool.poll().unwrap() else {
            panic!("must keep waiting")
        };
        assert_eq!(
            status,
            PollStatus {
                eligible: 1,
                candidates: 2
            }
        );
    }

    #[test]
    fn orders_by_memory_then_utilization_then_index_and_takes_exact_count() {
        let mut pool = GpuPool::new(
            source(vec![
                metrics(100, 0),
                metrics(200, 9),
                metrics(200, 1),
                metrics(200, 1),
            ]),
            requirements(
                3,
                Some(vec![
                    DeviceSelector::Index(3),
                    DeviceSelector::Index(2),
                    DeviceSelector::Index(1),
                    DeviceSelector::Index(0),
                ]),
            ),
        )
        .unwrap();
        let PollDecision::Ready(selected) = pool.poll().unwrap() else {
            panic!("expected selection")
        };
        assert_eq!(
            selected
                .iter()
                .map(|gpu| gpu.device.index)
                .collect::<Vec<_>>(),
            [2, 3, 1]
        );
    }

    #[test]
    fn invalid_metrics_are_errors_instead_of_idle_readings() {
        for invalid in [
            metrics(1001, 0),
            metrics(100, 101),
            GpuMetrics {
                total_memory_bytes: 0,
                ..metrics(0, 0)
            },
        ] {
            let mut pool = GpuPool::new(source(vec![invalid]), requirements(1, None)).unwrap();
            assert!(matches!(pool.poll(), Err(GpuError::InvalidState { .. })));
        }
    }
}
