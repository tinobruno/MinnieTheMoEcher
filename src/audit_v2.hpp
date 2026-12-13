#pragma once

#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace httplib {
    class Server;
}

extern bool g_verify_poc;

namespace moecher::audit {

using json = nlohmann::json;

struct CodeLocation {
    std::string file;           // Canonical repo-relative path (forward slashes)
    int start_line = 1;
    int end_line = 1;
    std::string verbatim_code;  // Exact numbered or raw lines sliced from disk by C++
};

struct AuditFindingRecord {
    std::string id;             // e.g. "FINDING-001"
    std::string fingerprint;    // Dedup key over canonical file + range + root cause
    std::string slice;          // "A", "B", "C", "D", or "manual"
    std::string severity;       // "Critical", "High", "Medium", "Low", "Info"
    std::string title;
    std::string cwe;
    std::string file;
    int start_line = 1;
    int end_line = 1;
    std::string verbatim_code;
    std::vector<CodeLocation> additional_locations;
    std::string git_commit_sha; // Populated if finding is a historical git commit leak
    std::string head_sha;       // Repo HEAD commit SHA for permalink anchoring
    std::string applicability;
    std::string caller_trace;
    std::string attack_mechanics;
    std::string remediation;
    std::string critic_status;  // "pending", "verified", "refined"
    std::string critic_notes;
    bool poc_verified = false;
    std::string poc_test_path;
    std::string poc_test_code;
    std::string poc_output;
};

struct AuditRuledOutRecord {
    std::string area;
    std::string file;
    int start_line = 0;
    int end_line = 0;
    std::string reason;
    std::string source;         // "agent" or "critic"
};

struct Pass0GitHit {
    std::string sha;
    std::string subject;
    std::string match_kind;     // "secret_or_infra_regex" or "deleted_sensitive_file"
    std::string detail;
};

struct Pass0ConfigDriftItem {
    std::string key_path;       // e.g. "server.gateway.maxRequestSize"
    std::string config_value;   // e.g. "-1"
    std::string config_file;    // e.g. "config/config.yaml:84"
    std::string note;
};

struct Pass0ReconResult {
    bool ok = false;
    std::string error_message;
    std::string session_id;
    std::string repo_root_abs;
    std::string repo_rel_prefix; // e.g. "my-service-1.0.0" or ""
    std::string checked_out_ref; // e.g. "develop" when cloned/checked out from prompt
    std::string prod_grep_scope; // e.g. "src/ web/" or "src/main/"
    std::string head_sha;
    bool git_present = false;
    bool git_historical_checkout = false; // true when HEAD is behind newer tags/branches (uses git log HEAD)
    bool bff_or_token_service_detected = false;
    bool cpp_native_detected = false;
    std::vector<std::string> detected_stacks;
    std::vector<std::string> excluded_blind_paths;
    int total_source_files = 0;
    int total_lines_of_code = 0;
    std::vector<Pass0GitHit> git_hits;
    std::vector<Pass0ConfigDriftItem> helm_config_drift;
    json slice_manifests;        // {"A": {...}, "B": {...}, "C": {...}, "D": {...}}
    std::string recon_markdown;
    std::string bff_checklist_markdown;
};

// Active audit session context for blind benchmark path filtering
void set_active_audit_session(const std::string& session_id, const std::string& repo_root_abs = "");
std::string get_active_audit_session_id();
std::string get_active_audit_repo_abs();
bool is_blind_excluded_audit_path(const std::string& raw_or_abs_path);

// Upgrade 1: Engine-owned finding & ruled-out ledger tools (slices byte-exact disk lines)
std::string record_finding_tool(
    const json& args,
    const std::string& session_id = "",
    const std::string& current_slice = ""
);

std::string record_ruled_out_tool(
    const json& args,
    const std::string& session_id = ""
);

json get_Canonical_record_finding_schema();
json get_Canonical_record_ruled_out_schema();

// Upgrade 2: Repo symbol & class-name existence guard + fuzzy suggestions + disk-line snippet helper
struct SymbolCheckResult {
    bool ok = true;
    std::vector<std::string> errors;
};

SymbolCheckResult verify_repo_symbols_in_report(
    const std::string& markdown_report,
    const std::vector<std::string>& candidate_repo_roots
);

std::vector<std::string> suggest_closest_repo_files(
    const std::string& missing_name,
    const std::string& repo_root_abs,
    size_t max_suggestions = 4
);

// Upgrade 3: Pass-0 deterministic recon (<1s, 0 LLM tokens)
Pass0ReconResult run_pass0_recon(
    const std::string& session_id,
    const std::string& user_prompt,
    const std::vector<std::string>& authorized_paths = {}
);

// Upgrade 4: 4-Slice Vertical Map-Reduce prompt builders
json build_slice_prompts_json(
    const std::string& session_id,
    const Pass0ReconResult& recon
);

// Upgrade 5: Deduplication, Clean-KV Hostile-Maintainer Critic & Sandbox Worktree PoC Runner
json deduplicate_findings_ledger(const std::string& session_id);
json build_critic_context_for_finding(const std::string& session_id, const std::string& finding_id);
json apply_critic_verdict(const std::string& session_id, const std::string& finding_id, const json& verdict_json);

json prepare_poc_sandbox(const std::string& session_id, const std::string& finding_id);
json execute_poc_test_in_sandbox(
    const std::string& session_id,
    const std::string& finding_id,
    const std::string& test_rel_path,
    const std::string& test_code,
    const std::string& test_target_selector = ""
);
void cleanup_poc_sandbox(const std::string& session_id);

// Upgrade 6: Deterministic Multi-Format Renderer (.md, .sarif v2.1.0, .html, .pdf)
json render_audit_outputs(
    const std::string& session_id,
    const std::string& executive_summary_md = "",
    const std::string& remediation_roadmap_md = ""
);

// Load current ledgers
std::vector<AuditFindingRecord> load_findings_ledger(const std::string& session_id);
std::vector<AuditRuledOutRecord> load_ruled_out_ledger(const std::string& session_id);

// Register HTTP API endpoints (/api/audit/pass0, /api/audit/ledger/:id, /api/audit/dedup, /api/audit/critic-*, /api/audit/poc-*, /api/audit/render, /api/audit/export/:id/:fmt)
void register_audit_v2_routes(httplib::Server& svr);

} // namespace moecher::audit

