#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace httplib {
    class Server;
}

namespace moecher::p5 {

struct BrowserCommitOutcome {
    bool ok = false;
    bool needs_login_takeover = false;
    std::string remote_url;
    std::string error;
};

struct SubagentSpec {
    bool is_subagent_exec = false;
    std::string title;
    std::string system_prompt;
    std::string user_prompt;
    nlohmann::json resolved_tools = nlohmann::json::array();
    int max_rounds = 8;
    float temperature = 0.25f;
};

// Test-only override for Telegram API base URL (empty in production -> https://api.telegram.org)
extern std::string g_telegram_api_base_override;
// Test-only override for persistent Agent Browser profile directory
extern std::string g_browser_profile_dir_override;

// Lifecycle for Priority 5 background workers (Idle Memory Distiller & Mobile Messaging Gateway)
void start_p5_runtime(int server_port);
void stop_p5_runtime();

// Registers /api/browser/*, /api/memory/*, /api/agents/*skill-md*, and /api/gateway/* routes
void register_p5_routes(httplib::Server& svr, int server_port);

// ── 5.1: Native C++ CDP Interactive Browser & Approval-Gated Session Commit ───
std::string execute_browser_action_tool(
    const nlohmann::json& args,
    const std::string& run_id = "",
    const std::string& agent_id = "",
    const std::string& agent_title = "");

BrowserCommitOutcome commit_browser_session_item(const nlohmann::json& qitem);

// ── 5.2: Two-Tier Saved-Chat BM25 Recall & Distilled Global Memory ────────────
std::string execute_search_past_chats_tool(
    const nlohmann::json& args,
    const std::string& exclude_session_id = "");

std::string build_global_memory_prompt_block();

// ── 5.3: Unified Agent Auto-Discovery, Isolated Subagent & SKILL.md IO ────────
std::string build_saved_agents_catalog_prompt_block();

bool prepare_invoke_agent(
    const nlohmann::json& args,
    SubagentSpec& out_spec,
    std::string& out_immediate_result);

std::string execute_invoke_agent_tool_http(
    const nlohmann::json& args,
    int server_port = 0);

nlohmann::json parse_skill_md_to_agent(
    const std::string& skill_md_text,
    const std::string& fallback_name = "");

std::string export_agent_to_skill_md(const nlohmann::json& agent_doc);

// ── 5.4: Mobile Notifications & Two-Way Messaging Gateway (WhatsApp/Telegram) ─
std::string execute_send_notification_tool(const nlohmann::json& args);

void notify_mobile_gateway_event(
    const std::string& event_kind,
    const std::string& title,
    const std::string& message);

} // namespace moecher::p5
