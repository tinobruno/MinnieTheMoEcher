#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <nlohmann/json.hpp>

namespace httplib {
    class Server;
}

namespace moecher::platform {

// Tracks active interactive user streams in /v1/chat/completions so background
// scheduled jobs and multi-agent runs queue cleanly behind interactive GPU use.
extern std::atomic<int> g_active_interactive_streams;

// Tracks whether ANY inference request (interactive or background) currently holds
// the GPU engine lock so background runs queue accurately without 429 collisions.
extern std::atomic<bool> g_engine_any_busy;

// Test-only flag (always false in production) allowing loopback mock OAuth endpoints in E2E tests.
extern bool g_allow_loopback_oauth_for_tests;

struct ScrubResult {
    nlohmann::json scrubbed;
    int redacted_secrets = 0;
    int redacted_paths = 0;
    int redacted_emails = 0;
    int redacted_ips = 0;
    int total() const {
        return redacted_secrets + redacted_paths + redacted_emails + redacted_ips;
    }
};

// Recursively scrubs API keys/tokens, local user/dev filesystem paths, email addresses,
// and private RFC1918 LAN IPs from Agent / Application JSON manifests before publishing.
ScrubResult scrub_sensitive_json(const nlohmann::json& input);

// Enqueues a structured outbound OAuth publishing action (Reddit comment/post, GitHub
// issue/comment, X/LinkedIn post, Slack/Discord message, or Custom OAuth2 payload) into
// the non-blocking Human-in-the-Loop Approval & Batch Commit Queue (`oauth_queue/`).
std::string enqueue_outbound_oauth_action(
    const nlohmann::json& args,
    const std::string& run_id = "",
    const std::string& agent_id = "",
    const std::string& agent_title = "");

// Starts/stops the background Scheduler & Multi-Agent execution worker thread.
void start_platform_runtime(int server_port);
void stop_platform_runtime();

// Registers /api/agents, /api/agent-apps, /api/agent-runs, /api/schedules,
// /api/agent-hub, and /api/platform/status HTTP endpoints.
void register_platform_routes(httplib::Server& svr, int server_port);

} // namespace moecher::platform

