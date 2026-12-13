#pragma once
// ==============================================================================
//  MinnieTheMoEcher — Shared Cross-Platform Desktop Launcher & Model Hub UI
// ==============================================================================
//  Used identically by:
//    - macOS:   installer/macos/MoecherMacApp.mm   (Cocoa + WKWebView)
//    - Windows: installer/windows/MoecherWinApp.cpp (Win32 + Edge WebView2)
// ==============================================================================

#include <string>

namespace moecher {
namespace launcher {

// Split below 12 KB per literal to stay well under MSVC C2026 (16,380-byte literal limit).
static const char* kLauncherHubHtmlHead = R"MOEHUB(<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Minnie — Moecher Model Hub &amp; Workbench</title>
<style>
:root{
  color-scheme:dark;
  --bg:#0e1017;
  --card:#161a26;
  --card2:#1c2131;
  --border:#2a3147;
  --txt:#eef2ff;
  --muted:#94a3b8;
  --acc:#7c3aed;
  --acc2:#2563eb;
  --ok:#10b981;
  --warn:#f59e0b;
  --danger:#ef4444;
}
*{box-sizing:border-box;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text','Segoe UI Variable Text','Segoe UI',system-ui,sans-serif;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0b0d14;}
::-webkit-scrollbar-thumb{background:#283046;border-radius:999px;border:2px solid #0b0d14;}
::-webkit-scrollbar-thumb:hover{background:#3b4668;}
body{margin:0;padding:26px 34px;background:radial-gradient(circle at top right,#1e1b4b 0%,var(--bg) 52%);color:var(--txt);min-height:100vh;}
.top{display:flex;align-items:center;justify-content:space-between;gap:16px;padding-bottom:18px;border-bottom:1px solid var(--border);flex-wrap:wrap;}
.brand-row{display:flex;align-items:center;gap:13px;}
.minnie-mark{width:46px;height:36px;flex-shrink:0;filter:drop-shadow(0 0 6px rgba(227,231,239,0.22));}
.brand h1{margin:0;font-size:23px;font-weight:750;letter-spacing:-0.02em;display:flex;align-items:baseline;gap:9px;}
.brand h1 span.proj-tag{font-size:11.5px;font-weight:600;color:#a5b4fc;background:rgba(124,58,237,0.16);border:1px solid rgba(124,58,237,0.38);padding:2px 9px;border-radius:999px;letter-spacing:0.01em;}
.brand p{margin:3px 0 0;color:var(--muted);font-size:13px;}
.hw-pill{background:var(--card2);border:1px solid var(--border);padding:7px 13px;border-radius:999px;font-size:12.5px;color:#cbd5e1;font-weight:600;}
.bar{display:flex;align-items:center;justify-content:space-between;margin:20px 0 10px;flex-wrap:wrap;gap:10px;}
h2{font-size:14px;text-transform:uppercase;letter-spacing:0.06em;color:#a5b4fc;margin:0;}
.btn{border:1px solid var(--border);background:var(--card2);color:var(--txt);padding:7px 13px;border-radius:8px;font-size:12.5px;font-weight:600;cursor:pointer;transition:0.15s;}
.btn:hover:not(:disabled){border-color:#6366f1;background:#23293d;}
.btn:disabled{opacity:0.55;cursor:not-allowed;}
.btn-primary{background:linear-gradient(135deg,var(--acc),var(--acc2));border-color:transparent;color:#fff;}
.btn-primary:hover:not(:disabled){filter:brightness(1.1);background:linear-gradient(135deg,var(--acc),var(--acc2));border-color:transparent;}
.btn-ok{background:rgba(16,185,129,0.16);border-color:#059669;color:#6ee7b7;}
.btn-warn{background:rgba(245,158,11,0.18);border-color:#d97706;color:#fde68a;}
.btn-danger{background:rgba(239,68,68,0.16);border-color:#dc2626;color:#fca5a5;}
.sec-panel{margin-top:18px;background:rgba(22,26,38,0.92);border:1px solid var(--border);border-radius:12px;padding:16px 18px;}
.sec-head{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:12px;}
.sec-pill{font-size:12px;font-weight:700;padding:5px 12px;border-radius:999px;border:1px solid #334155;}
.sec-safe{background:rgba(16,185,129,0.14);color:#6ee7b7;border-color:#059669;}
.sec-tools{background:rgba(59,130,246,0.15);color:#93c5fd;border-color:#2563eb;}
.sec-write{background:rgba(245,158,11,0.16);color:#fcd34d;border-color:#d97706;}
.sec-exec{background:rgba(239,68,68,0.18);color:#fca5a5;border-color:#dc2626;}
.perm-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:10px;}
.perm-item{background:var(--card2);border:1px solid var(--border);border-radius:10px;padding:11px 13px;display:flex;align-items:flex-start;gap:10px;cursor:pointer;}
.perm-item.danger{border-color:rgba(239,68,68,0.45);background:rgba(127,29,29,0.14);}
.perm-item.warn{border-color:rgba(245,158,11,0.45);}
.perm-item input{margin-top:3px;transform:scale(1.1);cursor:pointer;}
.perm-title{font-size:13px;font-weight:650;display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
.perm-desc{font-size:11.5px;color:var(--muted);margin-top:3px;line-height:1.4;}
.ws-row{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-top:12px;padding-top:12px;border-top:1px solid var(--border);flex-wrap:wrap;}
.ws-path{font-family:'SF Mono',Menlo,Consolas,'Cascadia Mono',monospace;font-size:11.5px;color:#cbd5e1;background:#0b0e15;border:1px solid var(--border);padding:6px 10px;border-radius:7px;flex:1;min-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.risk-banner{margin-top:12px;padding:11px 14px;border-radius:10px;font-size:12px;line-height:1.45;display:none;}
.risk-banner.warn{display:block;background:rgba(245,158,11,0.12);border:1px solid #d97706;color:#fde68a;}
.risk-banner.danger{display:block;background:rgba(239,68,68,0.14);border:1px solid #dc2626;color:#fecaca;}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:14px;margin-top:10px;}
.card{background:rgba(22,26,38,0.88);border:1px solid var(--border);border-radius:12px;padding:16px;display:flex;flex-direction:column;justify-content:space-between;gap:12px;}
.card h3{margin:0;font-size:15.5px;font-weight:650;line-height:1.3;}
.meta{font-size:12px;color:var(--muted);margin-top:4px;line-height:1.45;word-break:break-all;}
.badges{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;}
.badge{font-size:11px;padding:2px 8px;border-radius:999px;background:#232a3e;color:#cbd5e1;border:1px solid #334155;font-weight:600;}
.badge-rec{background:rgba(16,185,129,0.16);color:#6ee7b7;border-color:#059669;}
.badge-vis{background:rgba(59,130,246,0.16);color:#93c5fd;border-color:#2563eb;}
.badge-risk{background:rgba(239,68,68,0.2);color:#fca5a5;border-color:#dc2626;}
.badge-med{background:rgba(245,158,11,0.18);color:#fcd34d;border-color:#d97706;}
.actions{display:flex;gap:8px;align-items:center;justify-content:flex-end;flex-wrap:wrap;}
.empty{background:rgba(22,26,38,0.6);border:1px dashed var(--border);border-radius:12px;padding:20px;color:var(--muted);font-size:13.5px;}
.console-box{margin-top:18px;background:#090b10;border:1px solid var(--border);border-radius:12px;padding:14px;display:none;}
.console-box.visible{display:block;}
.console-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:12.5px;color:#a5b4fc;font-weight:600;}
pre{margin:0;max-height:200px;overflow:auto;font-family:'SF Mono',Menlo,Consolas,'Cascadia Mono',monospace;font-size:11.5px;color:#cbd5e1;white-space:pre-wrap;line-height:1.45;}
label.chk{font-size:12.5px;color:var(--muted);display:flex;align-items:center;gap:6px;cursor:pointer;}
code{font-family:'SF Mono',Menlo,Consolas,'Cascadia Mono',monospace;font-size:11px;color:#e2e8f0;}
</style>
</head>
<body>
<div class="top">
  <div class="brand-row">
    <svg class="minnie-mark" viewBox="76 190 896 650" aria-label="Minnie M.O.E Logo">
      <defs>
        <clipPath id="hb-mc"><rect x="0" y="0" width="1024" height="768"/></clipPath>
        <clipPath id="hb-vc"><rect x="442" y="428" width="140" height="175"/></clipPath>
      </defs>
      <g clip-path="url(#hb-mc)">
        <path d="M 228.3 840.9 L 215.6 282 L 512 488 L 808.4 282 L 795.7 840.9" fill="none" stroke="#e3e7ef" stroke-width="34" stroke-linejoin="round"/>
        <g clip-path="url(#hb-vc)">
          <path d="M 215.6 282 L 512 488 L 808.4 282" fill="none" stroke="#e3e7ef" stroke-width="34" stroke-linejoin="miter" stroke-miterlimit="8"/>
        </g>
      </g>
      <path d="M 336.1 544.8 C 321.0 535.6, 311.4 523.8, 308.6 511.9 C 317.6 521.2, 328.6 529.7, 347.1 535.6 Z" fill="#e3e7ef"/>
      <path d="M 323.8 569.8 C 310.7 564.6, 301.8 555.4, 299.0 544.8 C 308.6 552.1, 318.3 558.0, 332.0 559.3 Z" fill="#e3e7ef"/>
      <ellipse cx="387" cy="637" rx="81" ry="131" fill="#e3e7ef"/>
      <ellipse cx="387" cy="641.6" rx="34" ry="64" fill="#0e1017"/>
      <path d="M 687.9 544.8 C 703.0 535.6, 712.6 523.8, 715.4 511.9 C 706.4 521.2, 695.4 529.7, 676.9 535.6 Z" fill="#e3e7ef"/>
      <path d="M 700.2 569.8 C 713.3 564.6, 722.2 555.4, 725.0 544.8 C 715.4 552.1, 705.7 558.0, 692.0 559.3 Z" fill="#e3e7ef"/>
      <ellipse cx="637" cy="637" rx="81" ry="131" fill="#e3e7ef"/>
      <g transform="translate(637, 641.6)">
        <path d="M -32.34 -19.78 A 34 64 0 1 1 -32.34 19.78 L 8.84 0 Z" fill="#0e1017"/>
      </g>
    </svg>
    <div class="brand">
      <h1>Minnie <span class="proj-tag">MinnieTheMoEcher</span></h1>
      <p id="brandSub">Desktop UI &amp; Workbench • Powered by the Moecher Inference &amp; Agentic Runtime</p>
    </div>
  </div>
  <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
    <div id="hwPill" class="hw-pill">Detecting hardware...</div>
    <button id="stopActiveBtn" class="btn btn-danger" style="display:none;" onclick="post('stopServer',{})">■ Stop Server</button>
    <button id="restartApplyBtn" class="btn btn-warn" style="display:none;" onclick="post('restartActive',{})">↻ Restart Server to Apply New Permissions</button>
    <button id="backToChatBtn" class="btn btn-ok" style="display:none;" onclick="post('openChat',{})">Return to Running Chat →</button>
  </div>
</div>

<div class="sec-panel">
  <div class="sec-head">
    <div>
      <h2>Runtime Mode, Agentic &amp; Tooling Permissions</h2>
      <div style="font-size:12px;color:var(--muted);margin-top:3px;">Safe Chat Mode is active by default. Enable Agentic &amp; Tooling options below only for capabilities you trust.</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <span id="secPill" class="sec-pill sec-safe">🛡️ Safe Mode</span>
      <button class="btn" onclick="post('resetSafeMode',{})">Reset to Safe Mode</button>
    </div>
  </div>
  <div class="perm-grid">
    <label class="perm-item">
      <input type="checkbox" id="chkTools" onchange="post('setPerm',{field:'enableTools',value:this.checked})">
      <div>
        <div class="perm-title">Enable Tool Calling (Read &amp; Web) <span class="badge">Low Risk</span></div>
        <div class="perm-desc">Enables tool schemas: read/search files inside Workspace Sandbox, web search/fetch, and configured HTTP MCP tools (<code>--tools</code>).</div>
      </div>
    </label>
    <label class="perm-item">
      <input type="checkbox" id="chkAgentic" onchange="post('setPerm',{field:'agenticMode',value:this.checked})">
      <div>
        <div class="perm-title">Autonomous Agentic Mode <span class="badge">Multi-Step</span></div>
        <div class="perm-desc">Disables chat intent-gating so the model autonomously plans and chains up to 25 sequential tool calls per turn (<code>--mode agentic</code>).</div>
      </div>
    </label>
    <label id="cardWrite" class="perm-item">
      <input type="checkbox" id="chkWrite" onchange="post('setPerm',{field:'allowFileWrite',value:this.checked})">
      <div>
        <div class="perm-title">Workspace File Write &amp; Edit <span class="badge badge-med">Medium Risk</span></div>
        <div class="perm-desc">Allows creating, editing, and overwriting files strictly inside the Workspace Sandbox directory below (<code>--allow-file-write</code>).</div>
      </div>
    </label>
    <label id="cardExec" class="perm-item">
      <input type="checkbox" id="chkExec" onchange="post('setPerm',{field:'allowHostExec',value:this.checked})">
      <div>
        <div class="perm-title">Host OS Shell &amp; Local MCP <span class="badge badge-risk">High Risk</span></div>
        <div id="descExec" class="perm-desc">Allows AI-generated OS shell commands and local stdio MCP child processes to execute under your user account (<code>--allow-host-exec</code>).</div>
      </div>
    </label>
    <label id="cardHeadless" class="perm-item">
      <input type="checkbox" id="chkHeadless" onchange="post('setPerm',{field:'headlessBrowsing',value:this.checked})">
      <div>
        <div class="perm-title">Headless Browser Automation <span class="badge badge-risk">High Risk</span></div>
        <div class="perm-desc">Spawns a local headless browser for client-rendered JS web pages; implies host process execution (<code>--headless-browsing</code>).</div>
      </div>
    </label>
  </div>
  <div class="ws-row">
    <span style="font-size:12px;font-weight:600;color:#cbd5e1;">Workspace Sandbox Folder:</span>
    <div id="wsPath" class="ws-path"></div>
    <button class="btn" onclick="post('chooseWorkspace',{})">Choose Folder...</button>
    <button class="btn" onclick="post('resetWorkspace',{})">Default Sandbox</button>
    <button class="btn" onclick="post('openWorkspaceDir',{})">Reveal</button>
  </div>
  <div id="riskBanner" class="risk-banner"></div>
</div>

<div id="consoleBox" class="console-box">
  <div class="console-head">
    <span id="consoleTitle">Activity Output</span>
    <button id="cancelTaskBtn" class="btn btn-danger" style="padding:4px 10px;font-size:11.5px;" onclick="post('cancelTask',{})">Stop</button>
  </div>
  <pre id="consolePre"></pre>
</div>

<div class="bar">
  <h2>Installed Local Models</h2>
  <div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;">
    <label class="chk"><input type="checkbox" id="autoChk" onchange="post('setAutoLaunch',{value:this.checked})"> Auto-launch last model on app startup</label>
    <button class="btn" onclick="post('addFolder',{})">+ Add Existing Model Folder...</button>
    <button class="btn" onclick="post('openModelsDir',{})">Open Models Folder</button>
    <button class="btn" onclick="post('rescan',{})">Rescan</button>
  </div>
</div>
<div id="localContainer"></div>

<div class="bar" style="margin-top:26px;">
  <h2>1-Click Download from Hugging Face</h2>
  <span id="destLabel" style="font-size:12px;color:var(--muted);"></span>
</div>
<div id="catalogGrid" class="grid"></div>
)MOEHUB";

static const char* kLauncherHubHtmlScriptPrefix = R"MOEHUB(<script>
const CATALOG_MACOS=[
  {key:'qwen4_16g',name:'Qwen4 35B-A3B Vision + NextN MTP (16G_FAST)',desc:'Hybrid Gated DeltaNet + Sparse Attention + 256 Experts + ViT + Lossless NextN MTP. 100% GPU-resident on 24GB+ Macs (~40-45 tok/s).',size:'~24.8 GB disk (13.8 GB GPU)',minRam:24,vision:true},
  {key:'qwen_13g',name:'Qwen 3.8 27B Vision (13G Apple Silicon)',desc:'Dense 27B multimodal model with DeltaNet linear attention + MTP speculative decoding. Fits comfortably on 16GB+ Macs.',size:'~13.8 GB',minRam:16,vision:true},
  {key:'qwen4_q4',name:'Qwen4 35B-A3B Vision + NextN MTP (Q4_K)',desc:'Higher-bitwidth Q4_K expert pack for 32GB+ Unified Memory Macs.',size:'~32.1 GB',minRam:32,vision:true},
  {key:'nemotron',name:'NVIDIA Nemotron 3.5 Lightning (30B-A3B + Vision)',desc:'Hybrid Mamba-2 SSM + GQA + ReLU² MoE with FrankensTin Vision delegate.',size:'~21.6 GB',minRam:24,vision:true},
  {key:'nemotron_bolt_24gb',name:'NVIDIA Nemotron 3.5 Bolt (74B-A9B IQ2_XXS)',desc:'74B-parameter hybrid Mamba-2 + MoE compressed to ~30 GB for 32GB+ Macs.',size:'~30.0 GB',minRam:32,vision:false},
  {key:'qwen_flash_next',name:'Qwen 3.8 Flash-Next (GSQ-RCO-IQ1_M + DFlash2)',desc:'125B+ class MoE with PLE N-gram MMap and DFlash2 block speculative drafter (36GB+ Macs recommended).',size:'~55.2 GB',minRam:36,vision:true}
];

const CATALOG_WINDOWS=[
  {key:'qwen4_16g',name:'Qwen4 35B-A3B Vision + NextN MTP (16G_FAST)',desc:'Flagship Hybrid Gated DeltaNet + Sparse Attention + 256 Experts + ViT + Lossless NextN MTP. 100% All-VRAM on 16GB+ GPUs.',size:'~24.8 GB disk (13.8 GB VRAM)',minVram:15,minRam:24,vision:true},
  {key:'qwen4_q4',name:'Qwen4 35B-A3B Vision + NextN MTP (Q4_K)',desc:'Higher-bitwidth Q4_K expert pack — 100% All-VRAM on 24GB+ GPUs or fast hybrid VRAM+RAM on 16GB GPUs.',size:'~32.1 GB',minVram:16,minRam:32,vision:true},
  {key:'qwen_13g',name:'Qwen 3.8 27B Vision (13G 16GB GPU Mode)',desc:'Dense 27B multimodal model with DeltaNet linear attention + MTP speculative decoding for 16GB+ GPUs.',size:'~13.8 GB',minVram:15,minRam:16,vision:true},
  {key:'nemotron_bolt_24gb',name:'NVIDIA Nemotron 3.5 Bolt (74B-A9B IQ2_XXS)',desc:'74B-parameter hybrid Mamba-2 + LatentMoE compressed to ~30 GB for 24GB+ GPUs (or 16GB GPU + 32GB+ RAM hybrid).',size:'~30.0 GB',minVram:16,minRam:32,vision:false},
  {key:'nemotron',name:'NVIDIA Nemotron 3.5 Lightning (30B-A3B + Vision)',desc:'Hybrid Mamba-2 SSM + GQA + ReLU² NVFP4 MoE with FrankensTin Vision delegate.',size:'~21.6 GB',minVram:16,minRam:24,vision:true},
  {key:'qwen_flash_next',name:'Qwen 3.8 Flash-Next (GSQ-RCO-IQ1_M + DFlash2)',desc:'125B+ class MoE with PLE N-gram MMap and DFlash2 block-diffusion speculative drafter (16GB/24GB GPU + 64GB RAM).',size:'~55.2 GB',minVram:16,minRam:48,vision:true},
  {key:'qwen',name:'Qwen 3.8 27B INT4 + MTP Speculative Decoding',desc:'Full INT4 27B dense model with MTP draft head for 24GB+ GPUs.',size:'~19.1 GB',minVram:22,minRam:24,vision:false},
  {key:'deepseek_q4',name:'DeepSeek V4 Flash Q4 + IQ2 MoE (8GB+ GPU Hybrid)',desc:'Runs on 8GB+ GPUs by keeping Q4 dense attention in VRAM and streaming IQ2 MoE experts from RAM/NVMe.',size:'~78.8 GB',minVram:8,minRam:64,vision:false},
  {key:'deepseek',name:'DeepSeek V4 Flash Standard (16GB+ GPU Hybrid)',desc:'High-precision dense attention + IQ2 MoE expert streaming for 16GB+ GPUs with 64GB+ RAM.',size:'~81.4 GB',minVram:15,minRam:64,vision:false}
];

function post(action,data){
  const msg=Object.assign({action},data||{});
  if(window.webkit&&window.webkit.messageHandlers&&window.webkit.messageHandlers.moecherHost){
    window.webkit.messageHandlers.moecherHost.postMessage(msg);
  }else if(window.chrome&&window.chrome.webview){
    window.chrome.webview.postMessage(JSON.stringify(msg));
  }
}
function esc(s){return String(s||'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}

window.onMoecherLog=function(txt){
  const box=document.getElementById('consoleBox'); box.classList.add('visible');
  const pre=document.getElementById('consolePre'); pre.textContent+=txt;
  if(pre.textContent.length>24000) pre.textContent=pre.textContent.slice(-24000);
  pre.scrollTop=pre.scrollHeight;
};

window.onMoecherState=function(st){
  const isWin=(st.platform==='windows');
  const osName=st.osName||(isWin?'Windows':'macOS');
  document.getElementById('brandSub').textContent=st.brandSubtitle||
    (isWin?'Desktop UI & Workbench • Powered by Moecher Runtime (NVIDIA CUDA / AMD HIP)'
          :'Desktop UI & Workbench • Powered by Moecher Runtime (Apple Silicon Metal 4 + TensorOps)');
  document.getElementById('hwPill').textContent=st.hwLabel||(st.chip+' • '+st.ramGB+' GB Unified Memory');
  document.getElementById('descExec').innerHTML='Allows AI-generated '+esc(osName)+' shell commands and local stdio MCP child processes to execute under your user account (<code>--allow-host-exec</code>).';
  document.getElementById('autoChk').checked=!!st.autoLaunch;
  document.getElementById('destLabel').textContent='Downloads save to: '+st.modelsDir;
  document.getElementById('wsPath').textContent=st.workspaceDir;
  document.getElementById('backToChatBtn').style.display=st.engineReady?'inline-block':'none';
  document.getElementById('stopActiveBtn').style.display=st.engineReady?'inline-block':'none';
  document.getElementById('restartApplyBtn').style.display=st.pendingRestart?'inline-block':'none';
  document.getElementById('chkTools').checked=!!st.enableTools;
  document.getElementById('chkAgentic').checked=!!st.agenticMode;
  document.getElementById('chkWrite').checked=!!st.allowFileWrite;
  document.getElementById('chkExec').checked=!!st.allowHostExec;
  document.getElementById('chkHeadless').checked=!!st.headlessBrowsing;
  document.getElementById('cardWrite').className='perm-item'+(st.allowFileWrite?' warn':'');
  document.getElementById('cardExec').className='perm-item'+(st.allowHostExec?' danger':'');
  document.getElementById('cardHeadless').className='perm-item'+(st.headlessBrowsing?' danger':'');

  const pill=document.getElementById('secPill');
  pill.textContent=st.securitySummary;
  const rb=document.getElementById('riskBanner');
  if(st.allowHostExec||st.headlessBrowsing){
    pill.className='sec-pill sec-exec';
    rb.className='risk-banner danger';
    rb.innerHTML='<b>⚠️ HIGH-RISK HOST EXECUTION ACTIVE:</b> Model-generated shell commands and local stdio MCP servers can run directly on '+esc(osName)+' with your user permissions (not confined to the workspace folder). Prompt injection from untrusted files or web pages can execute arbitrary commands. Host execution automatically resets to OFF when you quit Minnie.';
  }else if(st.allowFileWrite){
    pill.className='sec-pill sec-write';
    rb.className='risk-banner warn';
    rb.innerHTML='<b>🔧 WORKSPACE FILE WRITE ENABLED:</b> The model can create, edit, and overwrite files inside <code>'+esc(st.workspaceDir)+'</code>. Host OS shell execution remains blocked. Use a dedicated scratch folder or a Git-tracked project.';
  }else if(st.enableTools||st.agenticMode){
    pill.className='sec-pill sec-tools';
    rb.className='risk-banner';
    rb.innerHTML='';
  }else{
    pill.className='sec-pill sec-safe';
    rb.className='risk-banner';
    rb.innerHTML='';
  }

  const box=document.getElementById('consoleBox');
  if(st.engineBooting){
    box.classList.add('visible');
    document.getElementById('consoleTitle').textContent='Starting Model Server ('+st.activeModelName+')...';
  }else if(st.downloading){
    box.classList.add('visible');
    document.getElementById('consoleTitle').textContent='Downloading Model from Hugging Face...';
  }

  const lc=document.getElementById('localContainer');
  if(!st.models||st.models.length===0){
    lc.innerHTML="<div class='empty'>No local models found yet. Click <b>Download from HF</b> on a recommended package below, or click <b>+ Add Existing Model Folder...</b> if you already have weights on disk.</div>";
  }else{
    let h="<div class='grid'>";
    for(const m of st.models){
      const active=st.engineReady&&st.activeManifest===m.manifest;
      h+=`<div class='card'><div><h3>${esc(m.name)}</h3><div class='meta'>${esc(m.manifest)}</div>`+
         `<div class='badges'><span class='badge'>${esc(m.architecture)}</span><span class='badge'>${esc(m.dtype)}</span><span class='badge'>${m.sizeGB} GB</span>`+
         (m.vision?"<span class='badge badge-vis'>Vision</span>":"")+
         (active?"<span class='badge badge-rec'>● Running</span>":"")+`</div></div>`+
         `<div class='actions'><button class='btn' onclick='post("reveal",{path:${JSON.stringify(m.manifest)}})'>Reveal</button>`+
         (active&&st.pendingRestart?`<button class='btn btn-warn' onclick='post("restartActive",{})'>↻ Restart with New Mode</button>`:'')+
         (active?`<button class='btn' onclick='post("openBrowser",{})'>Browser ↗</button><button class='btn btn-ok' onclick='post("openChat",{})'>Open Workbench →</button>`
                :`<button class='btn btn-primary' onclick='post("launch",{manifest:${JSON.stringify(m.manifest)},name:${JSON.stringify(m.name)}})'>Launch Server</button>`)+
         `</div></div>`;
    }
    h+='</div>';
    lc.innerHTML=h;
  }

  const cat=isWin?CATALOG_WINDOWS:CATALOG_MACOS;
  const vram=st.vramGB||st.ramGB||16;
  const ram=st.ramGB||16;
  let ch='';
  for(const c of cat){
    let rec=false, fits=true, fitNote='';
    if(isWin){
      rec=(vram>=24&&c.key==='qwen4_q4')||(vram>=15&&vram<24&&c.key==='qwen4_16g')||(vram<15&&c.key==='deepseek_q4');
      fits=(vram>=c.minVram)&&(ram>=c.minRam);
      fitNote=c.minVram+'GB+ VRAM / '+c.minRam+'GB+ RAM ideal';
    }else{
      rec=(ram>=24&&c.key==='qwen4_16g')||(ram<24&&c.key==='qwen_13g');
      fits=(ram>=c.minRam);
      fitNote=c.minRam+'GB+ RAM ideal';
    }
    const recText=isWin?'★ Recommended for your GPU':'★ Recommended for your Mac';
    ch+=`<div class='card'><div><h3>${esc(c.name)}</h3><div class='meta'>${esc(c.desc)}</div>`+
        `<div class='badges'><span class='badge'>${esc(c.size)}</span>`+
        (rec?`<span class='badge badge-rec'>${recText}</span>`:'')+
        (!fits?`<span class='badge' style='color:#fcd34d;border-color:#b45309;'>${fitNote}</span>`:'')+
        (c.vision?"<span class='badge badge-vis'>Vision</span>":'')+`</div></div>`+
        `<div class='actions'><button class='btn btn-primary' ${st.downloading?'disabled':''} onclick='post("download",{key:${JSON.stringify(c.key)}})'>${st.downloading?'Downloading...':'Download from HF'}</button></div></div>`;
  }
  document.getElementById('catalogGrid').innerHTML=ch;
};
window.onMoecherState()MOEHUB";

inline std::string build_launcher_hub_html(const std::string& initial_state_json) {
    std::string out;
    out.reserve(16384 + initial_state_json.size());
    out.append(kLauncherHubHtmlHead);
    out.append(kLauncherHubHtmlScriptPrefix);
    out.append(initial_state_json.empty() ? "{}" : initial_state_json);
    out.append(");\n</script></body></html>");
    return out;
}

} // namespace launcher
} // namespace moecher

