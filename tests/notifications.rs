#[path = "support/mod.rs"]
mod support;

#[cfg(test)]
mod tests {
    use super::support::{self, Reply, Server};
    use gpu_watcher::{
        gpu::{GpuIdentity, GpuMetrics, GpuSnapshot},
        notifications::Notifications,
        outcome::{CancelSignal, RunOutcome},
    };
    use std::{
        os::unix::process::ExitStatusExt,
        process::ExitStatus,
        time::{Duration, Instant},
    };

    fn success() -> RunOutcome {
        RunOutcome::Training(ExitStatus::from_raw(0))
    }

    #[tokio::test]
    async fn json_post_preserves_endpoint_unicode_order_and_selected_gpus() {
        let server = Server::new(vec![Reply {
            delay: Duration::from_millis(50),
            ..Reply::default()
        }]);
        let config = support::config(&[&server.url], 2.0);
        let mut notifications = Notifications::new(&config.notifications, "实验 A", &config.gpu);
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(server.requests().is_empty(), "no startup preflight request");
        notifications.selected(&[GpuSnapshot {
            device: GpuIdentity {
                index: 3,
                uuid: "GPU-selected".into(),
            },
            metrics: GpuMetrics {
                free_memory_bytes: 42,
                total_memory_bytes: 100,
                utilization_percent: 1,
            },
        }]);
        notifications.started();
        notifications.started();
        notifications.complete(success());
        notifications.complete(success());
        notifications.settle().await;
        assert!(notifications.take_failures().is_empty());
        assert_eq!(
            support::events(&server),
            ["training_started", "training_succeeded"]
        );
        for request in server.requests() {
            assert!(
                request
                    .headers
                    .starts_with("POST /secret-device-key?group=fixture HTTP/1.1\r\n")
            );
            assert!(
                request
                    .headers
                    .to_lowercase()
                    .contains("content-type: application/json")
            );
            assert_eq!(request.body.as_object().unwrap().len(), 3);
            assert_eq!(request.body["level"], "timeSensitive");
            assert!(request.body["title"].as_str().unwrap().contains("实验 A"));
            let body = request.body["body"].as_str().unwrap();
            assert!(body.contains("3 (GPU-selected)"));
            assert!(body.contains("training started:") && body.contains("elapsed seconds:"));
            assert!(
                !body.contains("secret-device-key")
                    && !body.contains("hostname")
                    && !body.contains("command")
            );
        }
        notifications.close().await;
    }

    #[tokio::test]
    async fn all_terminal_results_have_distinct_semantics_and_no_false_start() {
        for (outcome, event, reason) in [
            (
                RunOutcome::Training(ExitStatus::from_raw(42 << 8)),
                "training_failed",
                "exit code: 42",
            ),
            (
                RunOutcome::Training(ExitStatus::from_raw(libc::SIGTERM)),
                "training_failed",
                "signal: 15",
            ),
            (
                RunOutcome::Cancelled(CancelSignal::Interrupt),
                "cancelled",
                "exit code: 130",
            ),
            (RunOutcome::WaitTimedOut, "wait_timed_out", "wait deadline"),
            (RunOutcome::ToolError, "tool_error", "GPU watcher failed"),
            (RunOutcome::ConfigurationError, "tool_error", "invalid GPU"),
        ] {
            let server = Server::new(vec![]);
            let config = support::config(&[&server.url], 1.0);
            let mut notifications =
                Notifications::new(&config.notifications, "outcome", &config.gpu);
            notifications.phase("waiting for GPUs");
            notifications.complete(outcome);
            notifications.settle().await;
            assert_eq!(support::events(&server), [event]);
            let requests = server.requests();
            assert_eq!(requests[0].body["level"], "timeSensitive");
            let body = requests[0].body["body"].as_str().unwrap();
            assert!(body.contains(reason), "{body}");
            assert!(body.contains(
                "requirements: 2 GPU(s), free memory >= 20971520 bytes each, utilization <= 10%"
            ));
            notifications.close().await;
        }
    }

    #[tokio::test]
    async fn endpoints_progress_independently_and_share_one_shutdown_budget() {
        let stalled = Server::new(vec![Reply {
            delay: Duration::from_secs(60),
            ..Reply::default()
        }]);
        let other_stalled = Server::new(vec![Reply {
            delay: Duration::from_secs(60),
            ..Reply::default()
        }]);
        let fast = Server::new(vec![]);
        let config = support::config(&[&stalled.url, &other_stalled.url, &fast.url], 0.15);
        let mut notifications = Notifications::new(&config.notifications, "parallel", &config.gpu);
        let began = Instant::now();
        notifications.started();
        notifications.complete(success());
        notifications.settle().await;
        assert!(notifications.expired());
        assert!(began.elapsed() >= Duration::from_millis(150));
        assert!(began.elapsed() < Duration::from_millis(400));
        assert_eq!(
            support::events(&fast),
            ["training_started", "training_succeeded"]
        );
        assert_eq!(support::events(&stalled), ["training_started"]);
        assert_eq!(support::events(&other_stalled), ["training_started"]);
        notifications.fault("late logging failure");
        notifications.settle().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            fast.requests().len(),
            2,
            "no surviving sender after deadline"
        );
        notifications.close().await;
    }

    #[tokio::test]
    async fn retry_is_bounded_and_only_transient_http_statuses_are_retried() {
        for status in [429, 500, 503, 400, 401, 404, 302] {
            let server = Server::new(vec![
                Reply {
                    status,
                    body: "secret-device-key".into(),
                    ..Reply::default()
                },
                Reply {
                    status,
                    ..Reply::default()
                },
            ]);
            let config = support::config(&[&server.url], 2.0);
            let mut notifications = Notifications::new(&config.notifications, "retry", &config.gpu);
            notifications.complete(RunOutcome::WaitTimedOut);
            notifications.settle().await;
            let count = if matches!(status, 429 | 500..=599) {
                2
            } else {
                1
            };
            assert_eq!(server.requests().len(), count);
            if count == 2 {
                assert!(
                    server.requests()[1]
                        .at
                        .duration_since(server.requests()[0].at)
                        >= Duration::from_millis(240)
                );
            }
            let reports = notifications.take_failures();
            assert_eq!(reports.len(), 1);
            let diagnostic = reports[0].to_string();
            assert!(diagnostic.contains(&format!("after {count} attempt")));
            assert!(diagnostic.contains(&format!("HTTP status {status}")));
            assert!(!diagnostic.contains("secret-device-key") && !diagnostic.contains("127.0.0.1"));
            notifications.close().await;
        }
    }

    #[tokio::test]
    async fn retry_can_recover_without_reordering_events() {
        let server = Server::new(vec![Reply {
            status: 503,
            ..Reply::default()
        }]);
        let config = support::config(&[&server.url], 2.0);
        let mut notifications = Notifications::new(&config.notifications, "retry", &config.gpu);
        notifications.started();
        notifications.complete(success());
        notifications.settle().await;
        assert_eq!(
            support::events(&server),
            ["training_started", "training_started", "training_succeeded"]
        );
        assert!(notifications.take_failures().is_empty());
        notifications.close().await;
    }

    #[tokio::test]
    async fn transport_error_discards_request_url_and_raw_error_chain() {
        let reply = Reply {
            disconnect: true,
            ..Reply::default()
        };
        let server = Server::new(vec![reply.clone(), reply]);
        let config = support::config(&[&server.url], 2.0);
        let mut notifications =
            Notifications::new(&config.notifications, "connection fault", &config.gpu);
        notifications.complete(RunOutcome::WaitTimedOut);
        notifications.settle().await;
        assert_eq!(server.requests().len(), 2);
        let errors = notifications.take_failures();
        assert_eq!(errors.len(), 1);
        assert!(errors[0].to_string().contains("connection"));
        assert!(!format!("{} {:?}", errors[0], errors[0]).contains("secret-device-key"));
        notifications.close().await;
    }

    #[tokio::test]
    async fn request_timeout_includes_response_body_and_has_only_one_retry() {
        let slow = Reply {
            delay: Duration::from_secs(60),
            ..Reply::default()
        };
        let server = Server::new(vec![slow.clone(), slow]);
        let config = support::config(&[&server.url], 5.0);
        let mut notifications = Notifications::new(&config.notifications, "timeout", &config.gpu);
        notifications.complete(RunOutcome::WaitTimedOut);
        let start = Instant::now();
        notifications.settle().await;
        assert!(!notifications.expired());
        assert_eq!(server.requests().len(), 2);
        assert!(start.elapsed() >= Duration::from_secs(4));
        assert!(start.elapsed() < Duration::from_secs(5));
        assert!(
            notifications.take_failures()[0]
                .to_string()
                .contains("timed out")
        );
        notifications.close().await;
    }

    #[tokio::test]
    async fn rejects_untrusted_response_and_never_follows_redirects() {
        let redirect_target = Server::new(vec![]);
        for reply in [
            Reply {
                body: "secret-device-key".into(),
                ..Reply::default()
            },
            Reply {
                body: r#"{"code":400,"message":"secret-device-key"}"#.into(),
                ..Reply::default()
            },
            Reply {
                body: "secret-device-key".repeat(4096),
                ..Reply::default()
            },
            Reply {
                status: 307,
                headers: format!("Location: {}\r\n", redirect_target.url),
                ..Reply::default()
            },
        ] {
            let server = Server::new(vec![reply]);
            let config = support::config(&[&server.url], 1.0);
            let mut notifications =
                Notifications::new(&config.notifications, "response", &config.gpu);
            notifications.complete(RunOutcome::WaitTimedOut);
            notifications.settle().await;
            assert_eq!(server.requests().len(), 1);
            let errors = notifications.take_failures();
            assert_eq!(errors.len(), 1);
            assert!(!format!("{} {:?}", errors[0], errors[0]).contains("secret-device-key"));
            assert!(redirect_target.requests().is_empty());
            notifications.close().await;
        }
    }

    #[tokio::test]
    async fn faults_are_immediate_deduplicated_and_late_corrections_keep_original_deadline() {
        let server = Server::new(vec![
            Reply::default(),
            Reply {
                delay: Duration::from_secs(60),
                ..Reply::default()
            },
        ]);
        let config = support::config(&[&server.url], 0.3);
        let mut notifications =
            Notifications::new(&config.notifications, "late fault", &config.gpu);
        notifications.complete(success());
        let start = Instant::now();
        notifications.settle().await;
        tokio::time::sleep(Duration::from_millis(180)).await;
        notifications.phase("logging shutdown");
        notifications.fault("log sync failed");
        notifications.fault("same fault again");
        notifications.settle().await;
        assert!(notifications.expired());
        assert!(start.elapsed() < Duration::from_millis(430));
        assert_eq!(
            support::events(&server),
            ["training_succeeded", "tool_error"]
        );
        notifications.close().await;

        let server = Server::new(vec![]);
        let config = support::config(&[&server.url], 1.0);
        let mut notifications =
            Notifications::new(&config.notifications, "early fault", &config.gpu);
        notifications.fault("GPU state cannot be read");
        notifications.settle().await;
        assert_eq!(
            support::events(&server),
            ["tool_error"],
            "fault sent before complete"
        );
        notifications.complete(RunOutcome::ToolError);
        notifications.settle().await;
        assert_eq!(server.requests().len(), 1);
        notifications.close().await;
    }
}
