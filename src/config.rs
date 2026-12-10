use std::{
    collections::HashSet,
    fmt, fs, io,
    num::{NonZeroU32, NonZeroUsize},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use serde::Deserialize;
use thiserror::Error;
use url::Url;

const MIB: u64 = 1024 * 1024;

/// Validated configuration. Relative paths and units are resolved at this boundary.
#[derive(Debug)]
pub struct Config {
    pub source_path: PathBuf,
    pub gpu: GpuConfig,
    pub watch: WatchConfig,
    pub process: ProcessConfig,
    pub logging: LoggingConfig,
    pub notifications: NotificationConfig,
    /// Present only when the `[warm]` section exists (warm mode enabled).
    pub warm: Option<WarmConfig>,
}

/// Warm mode: start the command before GPUs are free and let it reserve memory itself.
#[derive(Debug)]
pub struct WarmConfig {
    /// Per-GPU memory the training process reserves in PyTorch's large-block cache.
    pub reserve_memory_mib: u64,
    /// Extra per-GPU memory reserved for PyTorch's small-block (<= 1 MiB) pool.
    pub small_pool_mib: u64,
    /// Modules imported by `python -m gpu_watcher_boot` before checking in.
    pub prewarm_modules: Vec<String>,
    /// Every worker must check in within this time after a generation starts.
    pub checkin_timeout: Duration,
    /// Bound on every wait while GPU memory is held, on both sides of the protocol.
    pub hold_timeout: Duration,
}

/// Headroom left by the default reservation for the CUDA context, NCCL and other
/// device memory that does not go through PyTorch's caching allocator.
const DEFAULT_WARM_HEADROOM_MIB: u64 = 1024;

#[derive(Clone, Debug)]
pub struct GpuConfig {
    pub count: NonZeroU32,
    pub min_free_memory_bytes: u64,
    pub max_utilization_percent: u8,
    pub devices: Option<Vec<DeviceSelector>>,
}

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq)]
#[serde(untagged)]
pub enum DeviceSelector {
    Index(u32),
    Uuid(String),
}

#[derive(Debug)]
pub struct WatchConfig {
    pub poll_interval: Duration,
    pub timeout: Option<Duration>,
}

#[derive(Debug)]
pub struct ProcessConfig {
    pub termination_grace: Duration,
}

#[derive(Debug)]
pub struct LoggingConfig {
    pub directory: PathBuf,
    pub tool: ToolLogConfig,
}

#[derive(Debug)]
pub struct ToolLogConfig {
    pub max_file_size_bytes: u64,
    pub max_files: NonZeroUsize,
}

#[derive(Debug)]
pub struct NotificationConfig {
    pub bark_urls: Vec<BarkEndpoint>,
    pub shutdown_grace: Duration,
}

/// Endpoint URLs contain credentials and must not appear in ordinary diagnostics.
pub struct BarkEndpoint(Url);

impl BarkEndpoint {
    /// Access the URL only when constructing a notification request.
    pub fn url(&self) -> &Url {
        &self.0
    }
}

impl fmt::Debug for BarkEndpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("BarkEndpoint([redacted])")
    }
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("cannot read configuration {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    // Do not retain the TOML error: its Display, Debug and source can expose input.
    #[error("{reason} at line {line}, column {column}; check the configuration example")]
    Parse {
        reason: &'static str,
        line: usize,
        column: usize,
    },
    #[error("{field}: {reason}")]
    Invalid { field: String, reason: &'static str },
}

impl Config {
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let source_path = std::path::absolute(path).map_err(|source| ConfigError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        let input = fs::read_to_string(&source_path).map_err(|source| ConfigError::Read {
            path: source_path.clone(),
            source,
        })?;
        Self::parse(&input, source_path)
    }

    fn parse(input: &str, source_path: PathBuf) -> Result<Self, ConfigError> {
        let raw: RawConfig = toml::from_str(input).map_err(|error| parse_error(input, error))?;

        let count = NonZeroU32::new(raw.gpu.count)
            .ok_or_else(|| invalid("gpu.count", "must be greater than zero"))?;
        let min_free_memory_bytes =
            bytes_from_mib(raw.gpu.min_free_memory_mib, "gpu.min_free_memory_mib")?;
        if raw.gpu.max_utilization_percent > 100 {
            return Err(invalid(
                "gpu.max_utilization_percent",
                "must be between 0 and 100 inclusive",
            ));
        }
        let devices = validate_devices(raw.gpu.devices, count)?;

        let watch = WatchConfig {
            poll_interval: positive_duration(
                raw.watch.poll_interval_secs,
                "watch.poll_interval_secs",
            )?,
            timeout: raw
                .watch
                .timeout_secs
                .map(|value| positive_duration(value, "watch.timeout_secs"))
                .transpose()?,
        };
        let process = ProcessConfig {
            termination_grace: positive_duration(
                raw.process.termination_grace_secs,
                "process.termination_grace_secs",
            )?,
        };

        if raw.logging.directory.as_os_str().is_empty() {
            return Err(invalid("logging.directory", "must not be empty"));
        }
        let directory = if raw.logging.directory.is_absolute() {
            raw.logging.directory
        } else {
            source_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(raw.logging.directory)
        };
        let max_file_size_bytes = bytes_from_mib(
            raw.logging.tool.max_file_size_mib,
            "logging.tool.max_file_size_mib",
        )?;
        let max_files = NonZeroUsize::new(raw.logging.tool.max_files)
            .ok_or_else(|| invalid("logging.tool.max_files", "must be greater than zero"))?;
        max_file_size_bytes
            .checked_mul(max_files.get() as u64)
            .ok_or_else(|| invalid("logging.tool", "total log size exceeds the supported range"))?;

        if raw.notifications.bark_urls.is_empty() {
            return Err(invalid(
                "notifications.bark_urls",
                "at least one HTTP(S) endpoint is required",
            ));
        }
        let bark_urls = raw
            .notifications
            .bark_urls
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                let field = format!("notifications.bark_urls[{index}]");
                if value.trim() != value
                    || value.chars().any(char::is_control)
                    || !(value.starts_with("http://") || value.starts_with("https://"))
                {
                    return Err(invalid(&field, "must be a complete HTTP(S) URL"));
                }
                let url = Url::parse(&value)
                    .map_err(|_| invalid(&field, "must be a valid HTTP(S) URL"))?;
                if url.host_str().is_none() {
                    return Err(invalid(&field, "must include a host"));
                }
                Ok(BarkEndpoint(url))
            })
            .collect::<Result<Vec<_>, ConfigError>>()?;
        let notifications = NotificationConfig {
            bark_urls,
            shutdown_grace: positive_duration(
                raw.notifications.shutdown_grace_secs,
                "notifications.shutdown_grace_secs",
            )?,
        };

        let warm = raw
            .warm
            .map(|warm| validate_warm(warm, raw.gpu.min_free_memory_mib))
            .transpose()?;

        Ok(Self {
            source_path,
            gpu: GpuConfig {
                count,
                min_free_memory_bytes,
                max_utilization_percent: raw.gpu.max_utilization_percent,
                devices,
            },
            watch,
            process,
            logging: LoggingConfig {
                directory,
                tool: ToolLogConfig {
                    max_file_size_bytes,
                    max_files,
                },
            },
            notifications,
            warm,
        })
    }
}

fn validate_warm(raw: RawWarm, min_free_memory_mib: u64) -> Result<WarmConfig, ConfigError> {
    let reserve_memory_mib = match raw.reserve_memory_mib {
        Some(0) => {
            return Err(invalid(
                "warm.reserve_memory_mib",
                "must be greater than zero",
            ));
        }
        Some(value) => value,
        None => min_free_memory_mib
            .checked_sub(DEFAULT_WARM_HEADROOM_MIB)
            .filter(|&value| value > 0)
            .ok_or_else(|| {
                invalid(
                    "warm.reserve_memory_mib",
                    "must be set explicitly when gpu.min_free_memory_mib is at most 1024",
                )
            })?,
    };
    if reserve_memory_mib
        .checked_add(raw.small_pool_mib)
        .is_none_or(|total| total >= min_free_memory_mib)
    {
        return Err(invalid(
            "warm.reserve_memory_mib",
            "plus warm.small_pool_mib must be less than gpu.min_free_memory_mib",
        ));
    }
    for (index, module) in raw.prewarm_modules.iter().enumerate() {
        let valid = !module.is_empty()
            && module.split('.').all(|part| {
                let mut chars = part.chars();
                chars
                    .next()
                    .is_some_and(|first| first == '_' || first.is_ascii_alphabetic())
                    && chars.all(|next| next == '_' || next.is_ascii_alphanumeric())
            });
        if !valid {
            return Err(invalid(
                &format!("warm.prewarm_modules[{index}]"),
                "must be a dotted Python module name",
            ));
        }
    }
    Ok(WarmConfig {
        reserve_memory_mib,
        small_pool_mib: raw.small_pool_mib,
        prewarm_modules: raw.prewarm_modules,
        checkin_timeout: positive_duration(raw.checkin_timeout_secs, "warm.checkin_timeout_secs")?,
        hold_timeout: positive_duration(raw.hold_timeout_secs, "warm.hold_timeout_secs")?,
    })
}

fn invalid(field: &str, reason: &'static str) -> ConfigError {
    ConfigError::Invalid {
        field: field.to_owned(),
        reason,
    }
}

fn parse_error(input: &str, error: toml::de::Error) -> ConfigError {
    let reason = if error.message().starts_with("unknown field") {
        "unknown configuration field"
    } else if error.message().starts_with("missing field") {
        "missing required configuration field"
    } else {
        "invalid TOML syntax or configuration value type"
    };
    let mut offset = error.span().map_or(0, |span| span.start.min(input.len()));
    while !input.is_char_boundary(offset) {
        offset -= 1;
    }
    let prefix = &input[..offset];
    ConfigError::Parse {
        reason,
        line: prefix.bytes().filter(|&byte| byte == b'\n').count() + 1,
        column: prefix
            .rsplit('\n')
            .next()
            .unwrap_or_default()
            .chars()
            .count()
            + 1,
    }
}

fn bytes_from_mib(value: u64, field: &str) -> Result<u64, ConfigError> {
    if value == 0 {
        return Err(invalid(field, "must be greater than zero"));
    }
    value
        .checked_mul(MIB)
        .ok_or_else(|| invalid(field, "byte count exceeds the supported range"))
}

fn positive_duration(value: f64, field: &str) -> Result<Duration, ConfigError> {
    let duration = Duration::try_from_secs_f64(value)
        .map_err(|_| invalid(field, "must be a finite positive number of seconds"))?;
    if duration.is_zero() || Instant::now().checked_add(duration).is_none() {
        return Err(invalid(
            field,
            "must be a positive duration within the supported clock range",
        ));
    }
    Ok(duration)
}

fn validate_devices(
    devices: Option<Vec<DeviceSelector>>,
    count: NonZeroU32,
) -> Result<Option<Vec<DeviceSelector>>, ConfigError> {
    let Some(mut devices) = devices else {
        return Ok(None);
    };
    if devices.is_empty() {
        return Err(invalid(
            "gpu.devices",
            "must not be empty; omit it to inspect all GPUs",
        ));
    }
    for device in &mut devices {
        if let DeviceSelector::Uuid(value) = device {
            let Some(uuid) = value.strip_prefix("GPU-") else {
                return Err(invalid(
                    "gpu.devices",
                    "expected an index or a full GPU UUID",
                ));
            };
            if uuid.len() != 36
                || !uuid.bytes().enumerate().all(|(index, byte)| {
                    if [8, 13, 18, 23].contains(&index) {
                        byte == b'-'
                    } else {
                        byte.is_ascii_hexdigit()
                    }
                })
            {
                return Err(invalid(
                    "gpu.devices",
                    "expected an index or a full GPU UUID",
                ));
            }
            *value = format!("GPU-{}", uuid.to_ascii_lowercase());
        }
    }
    let mut seen = HashSet::new();
    if devices.iter().any(|device| !seen.insert(device)) {
        return Err(invalid("gpu.devices", "duplicate device selector"));
    }
    if devices.len() < count.get() as usize {
        return Err(invalid(
            "gpu.count",
            "exceeds the configured candidate count",
        ));
    }
    // Physical existence and index/UUID aliases are checked by gpu::GpuPool.
    Ok(Some(devices))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawConfig {
    gpu: RawGpu,
    #[serde(default)]
    watch: RawWatch,
    #[serde(default)]
    process: RawProcess,
    #[serde(default)]
    logging: RawLogging,
    notifications: RawNotifications,
    warm: Option<RawWarm>,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawWarm {
    reserve_memory_mib: Option<u64>,
    small_pool_mib: u64,
    prewarm_modules: Vec<String>,
    checkin_timeout_secs: f64,
    hold_timeout_secs: f64,
}

impl Default for RawWarm {
    fn default() -> Self {
        Self {
            reserve_memory_mib: None,
            small_pool_mib: 256,
            prewarm_modules: vec!["torch".to_owned()],
            checkin_timeout_secs: 900.0,
            hold_timeout_secs: 120.0,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGpu {
    count: u32,
    min_free_memory_mib: u64,
    #[serde(default = "default_max_utilization")]
    max_utilization_percent: u8,
    devices: Option<Vec<DeviceSelector>>,
}

fn default_max_utilization() -> u8 {
    10
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawWatch {
    poll_interval_secs: f64,
    timeout_secs: Option<f64>,
}

impl Default for RawWatch {
    fn default() -> Self {
        Self {
            poll_interval_secs: 1.0,
            timeout_secs: None,
        }
    }
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawProcess {
    termination_grace_secs: f64,
}

impl Default for RawProcess {
    fn default() -> Self {
        Self {
            termination_grace_secs: 30.0,
        }
    }
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawLogging {
    directory: PathBuf,
    tool: RawToolLogging,
}

impl Default for RawLogging {
    fn default() -> Self {
        Self {
            directory: PathBuf::from("logs"),
            tool: RawToolLogging::default(),
        }
    }
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawToolLogging {
    max_file_size_mib: u64,
    max_files: usize,
}

impl Default for RawToolLogging {
    fn default() -> Self {
        Self {
            max_file_size_mib: 10,
            max_files: 5,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawNotifications {
    bark_urls: Vec<String>,
    #[serde(default = "default_shutdown_grace")]
    shutdown_grace_secs: f64,
}

fn default_shutdown_grace() -> f64 {
    5.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    const MINIMAL: &str = r#"
[gpu]
count = 1
min_free_memory_mib = 20480
[notifications]
bark_urls = ["https://bark.example.invalid/secret-device-key"]
"#;

    fn parse(input: &str) -> Result<Config, ConfigError> {
        Config::parse(input, PathBuf::from("/srv/settings/gpu-watcher.toml"))
    }

    #[test]
    fn loads_required_fields_with_documented_defaults() {
        let config = parse(MINIMAL).unwrap();
        assert_eq!(config.gpu.count.get(), 1);
        assert_eq!(config.gpu.min_free_memory_bytes, 20 * 1024 * MIB);
        assert_eq!(config.gpu.max_utilization_percent, 10);
        assert!(config.gpu.devices.is_none());
        assert_eq!(config.watch.poll_interval, Duration::from_secs(1));
        assert!(config.watch.timeout.is_none());
        assert_eq!(config.process.termination_grace, Duration::from_secs(30));
        assert_eq!(
            config.logging.directory,
            PathBuf::from("/srv/settings/logs")
        );
        assert_eq!(config.logging.tool.max_file_size_bytes, 10 * MIB);
        assert_eq!(config.logging.tool.max_files.get(), 5);
        assert_eq!(config.notifications.shutdown_grace, Duration::from_secs(5));
        assert!(config.warm.is_none(), "warm mode must stay opt-in");
    }

    #[test]
    fn empty_warm_section_enables_warm_mode_with_documented_defaults() {
        let config = parse(&format!("{MINIMAL}\n[warm]")).unwrap();
        let warm = config.warm.unwrap();
        assert_eq!(warm.reserve_memory_mib, 20480 - 1024);
        assert_eq!(warm.small_pool_mib, 256);
        assert_eq!(warm.prewarm_modules, ["torch"]);
        assert_eq!(warm.checkin_timeout, Duration::from_secs(900));
        assert_eq!(warm.hold_timeout, Duration::from_secs(120));
    }

    #[test]
    fn accepts_explicit_warm_settings() {
        let input = format!(
            "{MINIMAL}\n[warm]\nreserve_memory_mib = 8192\nsmall_pool_mib = 0\n\
             prewarm_modules = [\"torch\", \"transformers.models.llama\", \"_private\"]\n\
             checkin_timeout_secs = 1.5\nhold_timeout_secs = 30"
        );
        let warm = parse(&input).unwrap().warm.unwrap();
        assert_eq!(warm.reserve_memory_mib, 8192);
        assert_eq!(warm.small_pool_mib, 0);
        assert_eq!(warm.prewarm_modules.len(), 3);
        assert_eq!(warm.checkin_timeout, Duration::from_millis(1500));
        assert_eq!(warm.hold_timeout, Duration::from_secs(30));
        let empty = parse(&format!("{MINIMAL}\n[warm]\nprewarm_modules = []")).unwrap();
        assert!(empty.warm.unwrap().prewarm_modules.is_empty());
    }

    #[test]
    fn rejects_invalid_warm_settings() {
        let small = MINIMAL.replace("min_free_memory_mib = 20480", "min_free_memory_mib = 1024");
        for (input, field) in [
            (format!("{MINIMAL}\n[warm]\nreserve_typo = 1"), None),
            (
                format!("{MINIMAL}\n[warm]\nreserve_memory_mib = 0"),
                Some("warm.reserve_memory_mib"),
            ),
            (
                format!("{MINIMAL}\n[warm]\nreserve_memory_mib = 20480"),
                Some("warm.reserve_memory_mib"),
            ),
            (
                format!("{MINIMAL}\n[warm]\nreserve_memory_mib = 20224"),
                Some("warm.reserve_memory_mib"),
            ),
            (
                format!("{MINIMAL}\n[warm]\nreserve_memory_mib = 18446744073709551615"),
                Some("warm.reserve_memory_mib"),
            ),
            (format!("{MINIMAL}\n[warm]\nsmall_pool_mib = -1"), None),
            (format!("{small}\n[warm]"), Some("warm.reserve_memory_mib")),
            (
                format!("{MINIMAL}\n[warm]\nprewarm_modules = [\"\"]"),
                Some("warm.prewarm_modules[0]"),
            ),
            (
                format!("{MINIMAL}\n[warm]\nprewarm_modules = [\"torch\", \"os; rm\"]"),
                Some("warm.prewarm_modules[1]"),
            ),
            (
                format!("{MINIMAL}\n[warm]\nprewarm_modules = [\"a..b\"]"),
                Some("warm.prewarm_modules[0]"),
            ),
            (
                format!("{MINIMAL}\n[warm]\nprewarm_modules = [\"1torch\"]"),
                Some("warm.prewarm_modules[0]"),
            ),
            (
                format!("{MINIMAL}\n[warm]\ncheckin_timeout_secs = 0"),
                Some("warm.checkin_timeout_secs"),
            ),
            (
                format!("{MINIMAL}\n[warm]\nhold_timeout_secs = -1"),
                Some("warm.hold_timeout_secs"),
            ),
        ] {
            let error = parse(&input)
                .err()
                .unwrap_or_else(|| panic!("accepted: {input}"));
            if let Some(field) = field {
                assert!(
                    matches!(&error, ConfigError::Invalid { field: actual, .. } if actual == field),
                    "{input}: {error}"
                );
            }
        }
        let explicit = parse(&format!(
            "{small}\n[warm]\nreserve_memory_mib = 512\nsmall_pool_mib = 0"
        ))
        .unwrap();
        assert_eq!(explicit.warm.unwrap().reserve_memory_mib, 512);
    }

    #[test]
    fn example_and_rpd_configuration_are_identical() {
        let example = include_str!("../gpu-watcher.example.toml");
        let rpd = include_str!("../docs/RPD.md");
        let documented = rpd
            .split("```toml\n")
            .nth(1)
            .unwrap()
            .split("```")
            .next()
            .unwrap();
        assert_eq!(
            toml::from_str::<toml::Value>(example).unwrap(),
            toml::from_str::<toml::Value>(documented).unwrap()
        );
        let config = parse(example).unwrap();
        assert_eq!(config.gpu.count.get(), 2);
    }

    #[test]
    fn applies_defaults_within_partial_sections_and_accepts_fractional_seconds() {
        let input =
            format!("{MINIMAL}\n[watch]\ntimeout_secs = 3.5\n[logging.tool]\nmax_files = 2");
        let config = parse(&input).unwrap();
        assert_eq!(config.watch.poll_interval, Duration::from_secs(1));
        assert_eq!(config.watch.timeout, Some(Duration::from_millis(3500)));
        assert_eq!(
            config.logging.directory,
            PathBuf::from("/srv/settings/logs")
        );
        assert_eq!(config.logging.tool.max_file_size_bytes, 10 * MIB);
        assert_eq!(config.logging.tool.max_files.get(), 2);
    }

    #[test]
    fn rejects_missing_required_fields_and_unknown_keys_at_all_levels() {
        for input in [
            MINIMAL.replace("count = 1\n", ""),
            MINIMAL.replace("min_free_memory_mib = 20480\n", ""),
            MINIMAL.split("[notifications]").next().unwrap().to_owned(),
            format!("typo = 1\n{MINIMAL}"),
            MINIMAL.replace("[gpu]", "[gpu]\ncount_typo = 1"),
            format!("{MINIMAL}\n[watch]\ninterval_typo = 1"),
            format!("{MINIMAL}\n[process]\ngrace_typo = 1"),
            format!("{MINIMAL}\n[logging]\npath_typo = 'logs'"),
            format!("{MINIMAL}\n[logging.tool]\nsize_typo = 1"),
            MINIMAL.replace("[notifications]", "[notifications]\nurl_typo = []"),
        ] {
            assert!(
                parse(&input).is_err(),
                "input unexpectedly accepted: {input}"
            );
        }
    }

    #[test]
    fn rejects_invalid_resource_values_and_byte_overflow() {
        for (old, new) in [
            ("count = 1", "count = 0"),
            ("count = 1", "count = -1"),
            ("count = 1", "count = 4294967296"),
            ("min_free_memory_mib = 20480", "min_free_memory_mib = 0"),
            ("min_free_memory_mib = 20480", "min_free_memory_mib = -1"),
            (
                "min_free_memory_mib = 20480",
                "min_free_memory_mib = 17592186044416",
            ),
        ] {
            assert!(parse(&MINIMAL.replace(old, new)).is_err());
        }
        for value in ["-1", "101", "256"] {
            let input = MINIMAL.replace(
                "[gpu]",
                &format!("[gpu]\nmax_utilization_percent = {value}"),
            );
            assert!(parse(&input).is_err());
        }
        for value in [0, 100] {
            let input = MINIMAL.replace(
                "[gpu]",
                &format!("[gpu]\nmax_utilization_percent = {value}"),
            );
            assert_eq!(parse(&input).unwrap().gpu.max_utilization_percent, value);
        }
    }

    #[test]
    fn accepts_and_normalizes_index_and_full_uuid_selectors() {
        let input = MINIMAL.replace(
            "[gpu]",
            "[gpu]\ndevices = [0, \"GPU-ABCDEF01-2345-6789-abcd-ef0123456789\"]",
        );
        assert_eq!(
            parse(&input).unwrap().gpu.devices.unwrap(),
            vec![
                DeviceSelector::Index(0),
                DeviceSelector::Uuid("GPU-abcdef01-2345-6789-abcd-ef0123456789".into()),
            ]
        );
    }

    #[test]
    fn rejects_empty_duplicate_malformed_and_insufficient_candidate_lists() {
        for devices in [
            "[]",
            "[0, 0]",
            "[-1]",
            "[1.5]",
            "[\"0\"]",
            "[\"GPU-short\"]",
            "[\"GPU-gggggggg-1234-1234-1234-123456789abc\"]",
            "[\"MIG-abcdef01-2345-6789-abcd-ef0123456789\"]",
            "[\"GPU-ABCDEF01-2345-6789-abcd-ef0123456789\", \"GPU-abcdef01-2345-6789-abcd-ef0123456789\"]",
        ] {
            let input = MINIMAL.replace("[gpu]", &format!("[gpu]\ndevices = {devices}"));
            assert!(parse(&input).is_err(), "accepted {devices}");
        }
        let input = MINIMAL.replace("count = 1", "count = 2\ndevices = [0]");
        assert!(parse(&input).is_err());
    }

    #[test]
    fn rejects_zero_negative_nonfinite_and_unrepresentable_durations() {
        for (section, field) in [
            ("watch", "poll_interval_secs"),
            ("watch", "timeout_secs"),
            ("process", "termination_grace_secs"),
            ("notifications", "shutdown_grace_secs"),
        ] {
            for value in ["0", "-1", "nan", "inf", "1e30", "1e-30"] {
                let input = if section == "notifications" {
                    format!("{MINIMAL}\n{field} = {value}")
                } else {
                    format!("{MINIMAL}\n[{section}]\n{field} = {value}")
                };
                assert!(
                    parse(&input).is_err(),
                    "accepted {section}.{field} = {value}"
                );
            }
        }
    }

    #[test]
    fn rejects_invalid_log_limits_and_total_budget_overflow() {
        for fields in [
            "max_files = 0",
            "max_files = -1",
            "max_file_size_mib = 0",
            "max_file_size_mib = 17592186044416",
            "max_file_size_mib = 1048576\nmax_files = 16777216",
        ] {
            assert!(parse(&format!("{MINIMAL}\n[logging.tool]\n{fields}")).is_err());
        }
        assert!(parse(&format!("{MINIMAL}\n[logging]\ndirectory = ''")).is_err());
    }

    #[test]
    fn resolves_log_paths_without_changing_cwd_or_creating_directories() {
        let temp = tempfile::tempdir().unwrap();
        let config_path = temp.path().join("settings.toml");
        fs::write(&config_path, MINIMAL).unwrap();
        let cwd = std::env::current_dir().unwrap();
        let config = Config::load(&config_path).unwrap();
        assert_eq!(config.source_path, config_path);
        assert_eq!(config.logging.directory, temp.path().join("logs"));
        assert_eq!(std::env::current_dir().unwrap(), cwd);
        assert!(!config.logging.directory.exists());

        let config = parse(&format!(
            "{MINIMAL}\n[logging]\ndirectory = '/srv/run-logs'"
        ))
        .unwrap();
        assert_eq!(config.logging.directory, PathBuf::from("/srv/run-logs"));
    }

    #[test]
    fn rejects_invalid_endpoints_without_echoing_values() {
        for value in [
            "ftp://bark.invalid/secret-device-key",
            "https:/bark.invalid/secret-device-key",
            "https://",
            "relative/secret-device-key",
            " https://bark.invalid/secret-device-key",
        ] {
            let input = MINIMAL.replace("https://bark.example.invalid/secret-device-key", value);
            let error = parse(&input).unwrap_err();
            assert!(error.to_string().contains("notifications.bark_urls[0]"));
            assert!(!format!("{error} {error:?}").contains("secret-device-key"));
        }
        let input = MINIMAL.replace("[\"https://bark.example.invalid/secret-device-key\"]", "[]");
        assert!(parse(&input).is_err());
    }

    #[test]
    fn protects_secrets_in_parse_errors_debug_output_and_error_sources() {
        for input in [
            MINIMAL.replace("count = 1", "count = 'secret-device-key'"),
            MINIMAL.replace("bark_urls = [", "bark_urls = [secret-device-key, "),
            MINIMAL.replace(
                "[notifications]",
                "[notifications]\nsecret-device-key = true",
            ),
        ] {
            let error = parse(&input).unwrap_err();
            let diagnostic = format!("{error} {error:?}");
            assert!(!diagnostic.contains("secret-device-key"));
            assert!(diagnostic.contains("line"));
            assert!(error.source().is_none());
        }
        let config = parse(MINIMAL).unwrap();
        assert!(!format!("{config:?}").contains("secret-device-key"));
        assert!(format!("{config:?}").contains("[redacted]"));
        assert_eq!(
            config.notifications.bark_urls[0].url().path(),
            "/secret-device-key"
        );
    }
}
