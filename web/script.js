// ── Same-Origin CSRF & Optional LAN Server Access Key Fetch Wrapper ──────────
function getMoecherCsrfToken() {
    const el = document.querySelector('meta[name="moecher-csrf"]');
    return el ? (el.getAttribute('content') || '') : '';
}

function getMoecherServerApiKey() {
    try {
        return localStorage.getItem('moecher_server_api_key') || '';
    } catch (e) {
        return '';
    }
}

let _pendingApiKeyPromptPromise = null;
function promptForMoecherServerApiKey() {
    if (_pendingApiKeyPromptPromise) return _pendingApiKeyPromptPromise;
    _pendingApiKeyPromptPromise = new Promise((resolve) => {
        setTimeout(() => {
            const entered = window.prompt(
                'MinnieTheMoEcher Server Access Key Required\n\n' +
                'Enter the --api-key shown in the server console to authorize this browser:'
            );
            const clean = (entered || '').trim();
            if (clean) {
                try { localStorage.setItem('moecher_server_api_key', clean); } catch (e) {}
            }
            _pendingApiKeyPromptPromise = null;
            resolve(clean);
        }, 10);
    });
    return _pendingApiKeyPromptPromise;
}

if (typeof window !== 'undefined' && typeof window.fetch === 'function' && !window.__moecherFetchWrapped) {
    window.__moecherFetchWrapped = true;
    const _nativeFetch = window.fetch.bind(window);
    window.fetch = async function(input, init) {
        let urlStr = '';
        if (typeof input === 'string') urlStr = input;
        else if (input && typeof input.url === 'string') urlStr = input.url;

        let isBackendReq = false;
        if (urlStr.startsWith('/') && !urlStr.startsWith('//')) {
            isBackendReq = true;
        } else if (typeof window.location !== 'undefined' && window.location.origin && urlStr.startsWith(window.location.origin)) {
            isBackendReq = true;
        } else if (typeof getApiBase === 'function') {
            try {
                const base = getApiBase();
                if (base && urlStr.startsWith(base)) isBackendReq = true;
            } catch (e) {}
        }

        if (!isBackendReq) {
            return _nativeFetch(input, init);
        }

        const buildInit = (overrideKey) => {
            const nextInit = Object.assign({}, init || {});
            const hdrs = new Headers(nextInit.headers || (input instanceof Request ? input.headers : undefined) || {});
            const csrf = getMoecherCsrfToken();
            if (csrf && !hdrs.has('X-Moecher-CSRF')) {
                hdrs.set('X-Moecher-CSRF', csrf);
            }
            const key = overrideKey !== undefined ? overrideKey : getMoecherServerApiKey();
            if (key && !hdrs.has('Authorization')) {
                hdrs.set('Authorization', `Bearer ${key}`);
            }
            nextInit.headers = hdrs;
            return nextInit;
        };

        let resp = await _nativeFetch(input, buildInit());
        if (resp.status === 401 && !(input && input.body && typeof input.body.getReader === 'function')) {
            const newKey = await promptForMoecherServerApiKey();
            if (newKey) {
                resp = await _nativeFetch(input, buildInit(newKey));
            }
        }
        return resp;
    };
}

const chatInput = document.getElementById('chat-input');
const sendBtn = document.getElementById('send-btn');
const messagesContainer = document.getElementById('messages-container');
const welcomeScreen = document.getElementById('welcome-screen');

if (typeof marked !== 'undefined' && marked.setOptions) {
    marked.setOptions({
        gfm: true,
        breaks: true
    });
}

const tempSlider = document.getElementById('temp-slider');
const tempVal = document.getElementById('temp-val');
const tokensInput = document.getElementById('tokens-input');
const reasoningEffort = document.getElementById('reasoning-effort');
const thinkingBudget = document.getElementById('thinking-budget');
const thinkingEnabled = document.getElementById('thinking-enabled');
const webRetrievalEnabled = document.getElementById('web-retrieval-enabled');
const systemPromptInput = document.getElementById('system-prompt');

let chatHistory = [];
let currentAbortController = null;

// Performance stats tracking
let sessionStats = {
    totalTurns: 0,
    totalPromptTokens: 0,
    totalCompletionTokens: 0,
    totalTtftMs: 0,
    totalPrefillMs: 0,
    totalDecodeTimeMs: 0,
    totalToolTimeMs: 0,
    totalToolCalls: 0
};

function updateStatsUI(lastStats) {
    const elLastTtft = document.getElementById('stat-last-ttft');
    const elLastPrefill = document.getElementById('stat-last-prefill');
    const elLastPrefillSub = document.getElementById('stat-last-prefill-sub');
    const cardLastPrefill = document.getElementById('card-last-prefill');
    const elLastDecode = document.getElementById('stat-last-decode');
    const elLastTokens = document.getElementById('stat-last-tokens');
    const elLastToolTime = document.getElementById('stat-last-tool-time');
    const elLastToolCalls = document.getElementById('stat-last-tool-calls');

    const elAvgTtft = document.getElementById('stat-avg-ttft');
    const elAvgPrefill = document.getElementById('stat-avg-prefill');
    const elAvgPrefillSub = document.getElementById('stat-avg-prefill-sub');
    const cardAvgPrefill = document.getElementById('card-avg-prefill');
    const elAvgDecode = document.getElementById('stat-avg-decode');
    const elTotalTokens = document.getElementById('stat-total-tokens');
    const elAvgToolTime = document.getElementById('stat-avg-tool-time');
    const elTotalToolCalls = document.getElementById('stat-total-tool-calls');

    if (lastStats) {
        if (elLastTtft) elLastTtft.textContent = `${lastStats.ttftSec.toFixed(2)}s`;
        if (elLastPrefill) {
            elLastPrefill.textContent = lastStats.prefillTps > 0 ? `${lastStats.prefillTps.toFixed(1)} t/s` : '-';
            const evalTok = lastStats.evaluatedTokens !== undefined ? lastStats.evaluatedTokens : lastStats.promptTokens;
            const cachedTok = lastStats.cachedTokens || 0;
            const promptTok = lastStats.promptTokens || evalTok;
            if (elLastPrefillSub) {
                if (cachedTok > 0 && promptTok > 0) {
                    const pct = Math.round((cachedTok / promptTok) * 100);
                    elLastPrefillSub.textContent = `${evalTok} eval (${pct}% cached)`;
                } else if (evalTok > 0) {
                    elLastPrefillSub.textContent = `${evalTok} eval (cold)`;
                } else {
                    elLastPrefillSub.textContent = '';
                }
            }
            if (cardLastPrefill) {
                cardLastPrefill.title = `Evaluated: ${evalTok} tokens in ${(lastStats.prefillSec || 0).toFixed(3)}s (${(lastStats.prefillTps || 0).toFixed(1)} tok/s)\nCached prefix: ${cachedTok} tokens\nTotal prompt: ${promptTok} tokens`;
            }
        }
        if (elLastDecode) elLastDecode.textContent = lastStats.decodeTps > 0 ? `${lastStats.decodeTps.toFixed(1)} t/s` : '-';
        if (elLastTokens) elLastTokens.textContent = `${lastStats.completionTokens} tok`;
        if (elLastToolTime) {
            elLastToolTime.textContent = lastStats.toolCalls > 0 ? `${lastStats.toolTimeSec.toFixed(2)}s` : '0.00s';
        }
        if (elLastToolCalls) {
            elLastToolCalls.textContent = `${lastStats.toolCalls} call${lastStats.toolCalls === 1 ? '' : 's'}`;
        }
    } else {
        if (elLastTtft) elLastTtft.textContent = '-';
        if (elLastPrefill) elLastPrefill.textContent = '-';
        if (elLastPrefillSub) elLastPrefillSub.textContent = '';
        if (elLastDecode) elLastDecode.textContent = '-';
        if (elLastTokens) elLastTokens.textContent = '-';
        if (elLastToolTime) elLastToolTime.textContent = '-';
        if (elLastToolCalls) elLastToolCalls.textContent = '-';
    }

    if (sessionStats.totalTurns > 0) {
        const avgTtftSec = (sessionStats.totalTtftMs / sessionStats.totalTurns) / 1000.0;
        const totalPrefillSec = sessionStats.totalPrefillHardwareSec > 0
            ? sessionStats.totalPrefillHardwareSec
            : ((sessionStats.totalPrefillMs || sessionStats.totalTtftMs) / 1000.0);
        const totalDecodeSec = sessionStats.totalDecodeTimeMs / 1000.0;
        const totalToolSec = (sessionStats.totalToolTimeMs || 0) / 1000.0;
        const avgToolSecPerTurn = totalToolSec / sessionStats.totalTurns;

        const evaluatedPromptTokens = sessionStats.totalEvaluatedPromptTokens > 0
            ? sessionStats.totalEvaluatedPromptTokens
            : sessionStats.totalPromptTokens;

        const avgPrefillTps = (totalPrefillSec > 0 && evaluatedPromptTokens > 0)
            ? (evaluatedPromptTokens / totalPrefillSec)
            : 0;
        const avgDecodeTps = (totalDecodeSec > 0 && sessionStats.totalCompletionTokens > 0)
            ? (sessionStats.totalCompletionTokens / totalDecodeSec)
            : 0;

        if (elAvgTtft) elAvgTtft.textContent = `${avgTtftSec.toFixed(2)}s`;
        if (elAvgPrefill) {
            elAvgPrefill.textContent = avgPrefillTps > 0 ? `${avgPrefillTps.toFixed(1)} t/s` : '-';
            if (elAvgPrefillSub) {
                elAvgPrefillSub.textContent = `${evaluatedPromptTokens} eval / ${sessionStats.totalTurns}t`;
            }
            if (cardAvgPrefill) {
                cardAvgPrefill.title = `Average evaluated hardware speed: ${avgPrefillTps.toFixed(1)} tok/s\nTotal evaluated: ${evaluatedPromptTokens} tokens across ${totalPrefillSec.toFixed(3)}s compute\nCached reuse: ${sessionStats.totalCachedPromptTokens || 0} tokens`;
            }
        }
        if (elAvgDecode) elAvgDecode.textContent = avgDecodeTps > 0 ? `${avgDecodeTps.toFixed(1)} t/s` : '-';
        if (elTotalTokens) elTotalTokens.textContent = `${sessionStats.totalCompletionTokens} tok (${sessionStats.totalTurns} turn${sessionStats.totalTurns === 1 ? '' : 's'})`;
        if (elAvgToolTime) {
            elAvgToolTime.textContent = sessionStats.totalToolCalls > 0
                ? `${totalToolSec.toFixed(2)}s (${avgToolSecPerTurn.toFixed(2)}s/t)`
                : '0.00s';
        }
        if (elTotalToolCalls) {
            elTotalToolCalls.textContent = `${sessionStats.totalToolCalls || 0} call${sessionStats.totalToolCalls === 1 ? '' : 's'}`;
        }
    } else {
        if (elAvgTtft) elAvgTtft.textContent = '-';
        if (elAvgPrefill) elAvgPrefill.textContent = '-';
        if (elAvgPrefillSub) elAvgPrefillSub.textContent = '';
        if (elAvgDecode) elAvgDecode.textContent = '-';
        if (elTotalTokens) elTotalTokens.textContent = '-';
        if (elAvgToolTime) elAvgToolTime.textContent = '-';
        if (elTotalToolCalls) elTotalToolCalls.textContent = '-';
    }
}

let isGenerating = false;
let kvLivePollTimer = null;

function setGeneratingState(generating) {
    isGenerating = generating;
    const previewBtn = document.getElementById('preview-btn-chatbar');
    const inputBox = document.querySelector('.input-box');
    const micBtn = document.getElementById('mic-btn');

    if (generating) {
        if (!kvLivePollTimer) {
            kvLivePollTimer = setInterval(() => {
                if (typeof fetchKvCacheStatus === 'function') fetchKvCacheStatus();
            }, 1200);
        }
        if (typeof terminateVoiceRecognition === 'function') {
            terminateVoiceRecognition();
        } else if (typeof stopVoiceRecognition === 'function') {
            stopVoiceRecognition(false);
        }
        if (typeof stopTtsAudio === 'function') {
            stopTtsAudio();
        }
        sendBtn.classList.add('stop-mode');
        sendBtn.innerHTML = '<span class="material-symbols-outlined">stop</span>';
        sendBtn.title = 'Stop generation';
        sendBtn.disabled = false;
        if (micBtn) micBtn.disabled = true;
        chatInput.disabled = true;
        chatInput.placeholder = 'Generating response...';
        if (inputBox) inputBox.classList.add('disabled');
        if (previewBtn) previewBtn.classList.add('hidden');
    } else {
        if (kvLivePollTimer) {
            clearInterval(kvLivePollTimer);
            kvLivePollTimer = null;
        }
        sendBtn.classList.remove('stop-mode');
        sendBtn.innerHTML = '<span class="material-symbols-outlined">send</span>';
        sendBtn.title = 'Send message';
        if (micBtn) micBtn.disabled = false;
        chatInput.disabled = false;
        chatInput.placeholder = 'Message Minnie...';
        if (inputBox) inputBox.classList.remove('disabled');
        sendBtn.disabled = chatInput.value.trim() === '';
        updateChatbarPreviewButtonVisibility();
        chatInput.focus();
    }
}

function getApiBase() {
    if (typeof window !== 'undefined' && window.location && window.location.protocol.startsWith('http')) {
        if (window.location.port === '8001' || !window.location.port) {
            return window.location.origin;
        }
        return `${window.location.protocol}//${window.location.hostname}:8001`;
    }
    return 'http://localhost:8001';
}

function stopGeneration() {
    if (typeof stopTtsAudio === 'function') {
        stopTtsAudio();
    }
    if (typeof terminateVoiceRecognition === 'function') {
        terminateVoiceRecognition();
    } else if (typeof stopVoiceRecognition === 'function') {
        stopVoiceRecognition(false);
    }
    if (currentAbortController) {
        currentAbortController.abort();
        currentAbortController = null;
    }
    const apiUrl = `${getApiBase()}/v1/chat/stop`;
    fetch(apiUrl, { method: 'POST' }).catch(() => { });
}

if (tempSlider && tempVal) {
    try {
        const savedTemp = localStorage.getItem('moecher_temperature');
        if (savedTemp !== null) {
            tempSlider.value = savedTemp;
            tempVal.textContent = parseFloat(savedTemp).toFixed(1);
        } else {
            tempSlider.value = '1.0';
            tempVal.textContent = '1.0';
        }
    } catch(e) {}
    tempSlider.addEventListener('input', (e) => {
        tempVal.textContent = e.target.value;
        try { localStorage.setItem('moecher_temperature', e.target.value); } catch(e) {}
    });
}

const repPenaltySlider = document.getElementById('rep-penalty-slider');
const repPenaltyVal = document.getElementById('rep-penalty-val');
if (repPenaltySlider && repPenaltyVal) {
    try {
        const savedRep = localStorage.getItem('moecher_repetition_penalty');
        if (savedRep !== null) {
            repPenaltySlider.value = savedRep;
            repPenaltyVal.textContent = parseFloat(savedRep).toFixed(2);
        } else {
            repPenaltySlider.value = '1.00';
            repPenaltyVal.textContent = '1.00';
        }
    } catch (e) {}

    repPenaltySlider.addEventListener('input', (e) => {
        const val = parseFloat(e.target.value).toFixed(2);
        repPenaltyVal.textContent = val;
        try {
            localStorage.setItem('moecher_repetition_penalty', val);
        } catch (e) {}
    });

    repPenaltySlider.addEventListener('change', (e) => {
        const val = parseFloat(e.target.value).toFixed(2);
        try {
            localStorage.setItem('moecher_repetition_penalty', val);
        } catch (e) {}
    });
}

// Thinking & Reasoning Effort synchronization & localStorage persistence
try {
    const savedThinking = localStorage.getItem('moecher_thinking_enabled');
    if (savedThinking !== null && thinkingEnabled) {
        thinkingEnabled.checked = (savedThinking === 'true');
    }
    const savedEffort = localStorage.getItem('moecher_reasoning_effort');
    if (savedEffort && reasoningEffort) {
        reasoningEffort.value = savedEffort;
    }
    const savedBudget = localStorage.getItem('moecher_thinking_budget');
    const hasManualBudget = localStorage.getItem('moecher_thinking_budget_manual') === '1';
    if (thinkingBudget) {
        if (hasManualBudget && savedBudget !== null) {
            thinkingBudget.value = savedBudget;
        } else {
            thinkingBudget.value = '0';
            localStorage.setItem('moecher_thinking_budget', '0');
        }
    }
    if (thinkingEnabled && reasoningEffort) {
        if (!thinkingEnabled.checked && reasoningEffort.value !== 'none') {
            reasoningEffort.dataset.prevEffort = reasoningEffort.value;
            reasoningEffort.value = 'none';
        } else if (reasoningEffort.value === 'none') {
            thinkingEnabled.checked = false;
        }
    }
} catch (e) {
    console.warn('Could not load thinking settings from localStorage', e);
}

if (thinkingEnabled) {
    thinkingEnabled.addEventListener('change', (e) => {
        const checked = e.target.checked;
        localStorage.setItem('moecher_thinking_enabled', String(checked));
        if (!checked && reasoningEffort && reasoningEffort.value !== 'none') {
            reasoningEffort.dataset.prevEffort = reasoningEffort.value;
            reasoningEffort.value = 'none';
            localStorage.setItem('moecher_reasoning_effort', 'none');
        } else if (checked && reasoningEffort && reasoningEffort.value === 'none') {
            const restored = reasoningEffort.dataset.prevEffort || 'high';
            reasoningEffort.value = (restored !== 'none') ? restored : 'high';
            localStorage.setItem('moecher_reasoning_effort', reasoningEffort.value);
        }
        const isQw4 = !!(typeof currentModelId === 'string' && currentModelId.toLowerCase().includes('qwen4'));
        if (isQw4 && tempSlider) {
            const curT = parseFloat(tempSlider.value);
            if (!checked && Math.abs(curT - 1.0) < 0.02) {
                tempSlider.value = '0.70';
                if (tempVal) tempVal.textContent = '0.70';
            } else if (checked && Math.abs(curT - 0.7) < 0.02) {
                tempSlider.value = '1.00';
                if (tempVal) tempVal.textContent = '1.00';
            }
        }
    });
}

if (reasoningEffort) {
    reasoningEffort.addEventListener('change', (e) => {
        const val = e.target.value;
        localStorage.setItem('moecher_reasoning_effort', val);
        if (val === 'none') {
            if (thinkingEnabled && thinkingEnabled.checked) {
                thinkingEnabled.checked = false;
                localStorage.setItem('moecher_thinking_enabled', 'false');
            }
        } else {
            if (thinkingEnabled && !thinkingEnabled.checked) {
                thinkingEnabled.checked = true;
                localStorage.setItem('moecher_thinking_enabled', 'true');
            }
            if (thinkingBudget && localStorage.getItem('moecher_thinking_budget_manual') !== '1') {
                thinkingBudget.value = '0';
                localStorage.setItem('moecher_thinking_budget', '0');
            }
        }
    });
}

if (thinkingBudget) {
    thinkingBudget.addEventListener('input', (e) => {
        const v = String(e.target.value || '').trim();
        localStorage.setItem('moecher_thinking_budget', v || '0');
        if (!v || Number(v) <= 0) {
            localStorage.removeItem('moecher_thinking_budget_manual');
        } else {
            localStorage.setItem('moecher_thinking_budget_manual', '1');
        }
    });
}
if (tokensInput) {
    tokensInput.addEventListener('input', () => {
        tokensInput.dataset.manualModified = '1';
    });
}

const antiLoopEnabled = document.getElementById('anti-loop-enabled');
const cpuExpertsEnabled = document.getElementById('cpu-experts-enabled');
try {
    const savedCpuExp = localStorage.getItem('moecher_cpu_experts_enabled');
    if (savedCpuExp !== null && cpuExpertsEnabled) {
        cpuExpertsEnabled.checked = (savedCpuExp === 'true');
    } else if (cpuExpertsEnabled) {
        cpuExpertsEnabled.checked = true;
    }
} catch (e) {}
if (cpuExpertsEnabled) {
    cpuExpertsEnabled.addEventListener('change', (e) => {
        const val = !!e.target.checked;
        try { localStorage.setItem('moecher_cpu_experts_enabled', String(val)); } catch (err) {}
        fetch('/api/system/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ cpu_experts: val })
        }).catch(() => {});
    });
}
try {
    const savedAntiLoop = localStorage.getItem('moecher_anti_loop_enabled');
    if (savedAntiLoop !== null && antiLoopEnabled) {
        antiLoopEnabled.checked = (savedAntiLoop === 'true');
    } else if (antiLoopEnabled) {
        antiLoopEnabled.checked = false; // Default disabled
    }
} catch (e) {
    console.warn('Could not load anti-loop setting from localStorage', e);
}

if (antiLoopEnabled) {
    antiLoopEnabled.addEventListener('change', (e) => {
        localStorage.setItem('moecher_anti_loop_enabled', String(e.target.checked));
    });
}

chatInput.addEventListener('input', () => {
    chatInput.style.height = 'auto';
    chatInput.style.height = Math.min(chatInput.scrollHeight, 200) + 'px';
    if (!isGenerating) {
        sendBtn.disabled = chatInput.value.trim() === '';
    }
    if (chatInput.value.trim() === '') {
        isCurrentInputFromVoice = false;
    }
});

chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (!isGenerating && !sendBtn.disabled) sendMessage();
    }
});

sendBtn.addEventListener('click', () => {
    if (isGenerating) {
        stopGeneration();
    } else {
        sendMessage();
    }
});

// ════════════════════════════════════════════════════════════════════════════════
//  Persistent Session Store, Collapsible Process Timeline & Fact Ledger Memory
// ════════════════════════════════════════════════════════════════════════════════

let currentSessionId = null;
let currentSessionCreatedAt = 0;
let currentSessionTitle = '';
let currentSessionTurnsUI = [];
let loadedResumableSession = null;

let activeTurnCompactionState = {
    active: false,
    turnStartIdx: 0,
    compactedUpToIdx: 0,
    compactedUpToRound: 0,
    frozenLedgerText: '',
    factLedger: []
};

function generateSessionId() {
    return 'sess_' + Date.now() + '_' + Math.random().toString(36).substring(2, 7);
}

function formatRelativeTimeShort(tsMs) {
    if (!tsMs) return '';
    const diffSec = Math.max(0, Math.floor((Date.now() - tsMs) / 1000));
    if (diffSec < 60) return 'just now';
    if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
    if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
    return `${Math.floor(diffSec / 86400)}d ago`;
}

function extractExplicitRoundDigestTag(text) {
    if (!text || typeof text !== 'string') return '';
    const m = text.match(/<\s*round_digest\s*>([\s\S]*?)(?:<\/\s*round_digest\s*>|$)/i);
    return (m && m[1]) ? m[1].trim() : '';
}

function buildRoundDigestEntry(roundNum, rawRoundText, roundReasoning, toolSummaries) {
    const explicitTag = extractExplicitRoundDigestTag(rawRoundText) || extractExplicitRoundDigestTag(roundReasoning);
    const toolHdr = (toolSummaries && toolSummaries.length > 0)
        ? toolSummaries.map(t => `${t.name}(${t.shortTarget || ''})`).join(', ')
        : 'synthesis';
    if (explicitTag && explicitTag.length > 5) {
        const compact = explicitTag.replace(/\s*\n\s*/g, ' | ').slice(0, 300);
        return { round: roundNum, tools: toolHdr, digest: compact, explicit: true };
    }
    const parts = [];
    if (toolSummaries && toolSummaries.length > 0) {
        for (const ts of toolSummaries) {
            if (ts.outputHeader) parts.push(ts.outputHeader.slice(0, 140));
        }
    }
    // Only record visible assistant text (never unverified <think> planning tails like "Let me read JwtProcessor.java")
    if (rawRoundText && rawRoundText.trim().length >= 15) {
        const cleanVisible = stripToolCallsFromText(rawRoundText).replace(/<\s*round_digest\s*>[\s\S]*?(?:<\/\s*round_digest\s*>|$)/gi, '').replace(/\s+/g, ' ').trim();
        if (cleanVisible.length >= 15) {
            parts.push(cleanVisible.slice(0, 130));
        }
    }
    return {
        round: roundNum,
        tools: toolHdr,
        digest: parts.join(' — ').slice(0, 220) || `Executed ${toolHdr}`,
        explicit: false
    };
}

function buildFactLedgerMessageText(factLedger, upToRound) {
    if (!Array.isArray(factLedger) || factLedger.length === 0) return '';
    const eligible = factLedger.filter(e => e && (!upToRound || e.round <= upToRound));
    if (eligible.length === 0) return '';
    // Deduplicate identical consecutive/repeated file reads while always preserving explicit <round_digest> findings
    const deduped = [];
    const seenAutoKeys = new Set();
    for (let i = eligible.length - 1; i >= 0; i--) {
        const e = eligible[i];
        const key = `${e.tools}::${e.digest}`;
        if (!e.explicit && seenAutoKeys.has(key)) continue;
        if (!e.explicit) seenAutoKeys.add(key);
        deduped.push(e);
    }
    deduped.reverse();

    // Enforce a strict ~8,000-char (~2,000-token) cap: keep all explicit digests + newest auto entries that fit
    const MAX_LEDGER_CHARS = 8000;
    const selected = new Array(deduped.length).fill(false);
    let usedChars = 96;
    for (let i = deduped.length - 1; i >= 0; i--) {
        if (deduped[i].explicit) {
            const lineLen = (`• R${deduped[i].round} [${deduped[i].tools}]: ${deduped[i].digest}\n`).length;
            if (usedChars + lineLen <= MAX_LEDGER_CHARS) {
                selected[i] = true;
                usedChars += lineLen;
            }
        }
    }
    for (let i = deduped.length - 1; i >= 0; i--) {
        if (selected[i]) continue;
        const lineLen = (`• R${deduped[i].round} [${deduped[i].tools}]: ${deduped[i].digest}\n`).length;
        if (usedChars + lineLen > MAX_LEDGER_CHARS) break;
        selected[i] = true;
        usedChars += lineLen;
    }
    const finalEntries = deduped.filter((_, idx) => selected[idx]);
    if (finalEntries.length === 0) return '';
    const lines = finalEntries.map(e => `• R${e.round} [${e.tools}]: ${e.digest}`);
    return `[Session Fact Ledger — Compacted Working Memory (Rounds 1..${finalEntries[finalEntries.length - 1].round}):\n${lines.join('\n')}\n]`;
}

function formatElapsedDuration(sec) {
    const s = Number(sec);
    if (!Number.isFinite(s) || s < 0) return '0.0s';
    if (s < 60) return `${s.toFixed(1)}s`;
    const totalSec = Math.round(s);
    const hrs = Math.floor(totalSec / 3600);
    const mins = Math.floor((totalSec % 3600) / 60);
    const remSec = totalSec % 60;
    if (hrs > 0) return `${hrs}h ${mins}m ${remSec}s`;
    return `${mins}m ${remSec}s`;
}

function createAgenticTimelineDOM(assistantMsgDiv, initialOpen = true, uiMode = 'agentic') {
    const isChatUi = (uiMode === 'chat');
    const contentWrapper = assistantMsgDiv.querySelector('.msg-content');
    const details = document.createElement('details');
    details.className = isChatUi
        ? 'agentic-process-timeline chat-thought-drawer'
        : 'agentic-process-timeline';
    details.open = isChatUi ? false : !!initialOpen;
    details.style.display = 'none';

    const summary = document.createElement('summary');
    summary.className = 'agentic-timeline-summary';
    if (isChatUi) {
        summary.innerHTML = `
            <div class="timeline-summary-left">
                <svg class="chat-thought-chevron" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"></polyline></svg>
                <span class="thinking-spinner timeline-status-icon" style="font-size:13px;">progress_activity</span>
                <span class="timeline-summary-label">Thinking...</span>
            </div>
        `;
    } else {
        summary.innerHTML = `
            <div class="timeline-summary-left">
                <svg class="agentic-head-chevron" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"></polyline></svg>
                <span class="thinking-spinner timeline-status-icon" style="font-size:13px;">progress_activity</span>
                <span class="timeline-summary-label">Running · Round 1...</span>
            </div>
            <div class="timeline-summary-actions" style="display:none;">
                <button type="button" class="timeline-mini-btn" data-action="expand-all" title="Expand all rounds">Expand all</button>
                <span class="timeline-actions-sep">&middot;</span>
                <button type="button" class="timeline-mini-btn" data-action="collapse-all" title="Collapse all rounds">Collapse all</button>
            </div>
        `;
    }

    const roundsList = document.createElement('div');
    roundsList.className = 'agentic-rounds-list';

    const actionsWrap = summary.querySelector('.timeline-summary-actions');
    summary.querySelectorAll('.timeline-mini-btn').forEach(btn => {
        btn.addEventListener('click', (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            const openAll = btn.dataset.action === 'expand-all';
            details.open = true;
            roundsList.querySelectorAll('details.agentic-round-card').forEach(rc => {
                rc.open = openAll;
                rc.dataset.userPinned = openAll ? 'true' : '';
            });
        });
    });

    details.appendChild(summary);
    details.appendChild(roundsList);
    contentWrapper.appendChild(details);

    const hideRedundantLiveBadges = () => {
        const liveEl = assistantMsgDiv.querySelector('#live-status-indicator');
        if (liveEl && liveEl.parentElement) liveEl.remove();
        if (isChatUi) {
            const procEl = assistantMsgDiv.querySelector('#tool-proc-indicator');
            if (procEl && procEl.parentElement) procEl.remove();
        }
    };

    return {
        uiMode,
        isChatUi,
        hasThinking: false,
        substantiveToolsCount: 0,
        lastChatActivity: '',
        details,
        summary,
        actionsWrap,
        statusIconEl: summary.querySelector('.timeline-status-icon'),
        labelEl: summary.querySelector('.timeline-summary-label'),
        roundsList,
        show() {
            if (details.style.display === 'none') details.style.display = '';
            hideRedundantLiveBadges();
        },
        syncActionsVisibility() {
            if (!this.actionsWrap) return;
            const nCards = roundsList.querySelectorAll('details.agentic-round-card').length;
            this.actionsWrap.style.display = nCards >= 2 ? 'inline-flex' : 'none';
        },
        markThinking() {
            this.hasThinking = true;
            this.show();
            if (this.isChatUi && !this.lastChatActivity) {
                if (this.statusIconEl) this.statusIconEl.style.display = '';
                this.labelEl.textContent = 'Thinking...';
            }
        },
        markToolActivity(toolName, actionLabel, targetStr) {
            const isMinnie = (toolName === 'minnie_express' || toolName === 'set_expression' || toolName === 'avatar_expression' || toolName === 'express_emotion' || toolName === 'minnie_emotion');
            if (isMinnie) return;
            this.substantiveToolsCount++;
            this.show();
            if (this.isChatUi) {
                const shortTgt = String(targetStr || '').trim();
                const clipped = shortTgt.length > 54 ? (shortTgt.slice(0, 54) + '...') : shortTgt;
                if (toolName === 'web_search' || toolName === 'google_search' || toolName === 'youtube_search') {
                    this.lastChatActivity = clipped ? `Searching for "${clipped}"...` : 'Searching the web...';
                } else if (toolName === 'fetch_url') {
                    this.lastChatActivity = clipped ? `Reading ${clipped}...` : 'Reading web page...';
                } else if (toolName === 'read_file') {
                    this.lastChatActivity = clipped ? `Reading ${clipped}...` : 'Reading file...';
                } else {
                    this.lastChatActivity = clipped ? `${actionLabel}: ${clipped}` : `${actionLabel}...`;
                }
                if (this.statusIconEl) this.statusIconEl.style.display = '';
                this.labelEl.textContent = this.lastChatActivity;
            }
        },
        updateHeader({ state, round, filesCount, toolCalls, elapsedSec }) {
            this.syncActionsVisibility();
            if (this.isChatUi) {
                if (state === 'running') {
                    if (!this.hasThinking && this.substantiveToolsCount === 0) return;
                    this.show();
                    if (this.statusIconEl) {
                        this.statusIconEl.style.display = '';
                        this.statusIconEl.className = 'thinking-spinner timeline-status-icon';
                        this.statusIconEl.textContent = 'progress_activity';
                    }
                    this.labelEl.textContent = this.lastChatActivity || 'Thinking...';
                    return;
                }
                if (!this.hasThinking && this.substantiveToolsCount === 0) {
                    details.style.display = 'none';
                    return;
                }
                this.show();
                if (this.statusIconEl) {
                    this.statusIconEl.style.display = 'none';
                }
                const dur = elapsedSec !== undefined ? formatElapsedDuration(elapsedSec) : '';
                const srcPart = this.substantiveToolsCount > 0
                    ? `Checked ${this.substantiveToolsCount} source${this.substantiveToolsCount === 1 ? '' : 's'}`
                    : '';
                if (state === 'interrupted') {
                    this.labelEl.textContent = `Stopped${dur ? ' after ' + dur : ''}`;
                } else if (this.hasThinking && srcPart) {
                    this.labelEl.textContent = `Thought${dur ? ' for ' + dur : ''} · ${srcPart}`;
                } else if (this.hasThinking) {
                    this.labelEl.textContent = `Thought${dur ? ' for ' + dur : ''}`;
                } else {
                    this.labelEl.textContent = `${srcPart}${dur ? ' · ' + dur : ''}`;
                }
                return;
            }

            this.show();
            const dur = elapsedSec !== undefined ? ` · ${formatElapsedDuration(elapsedSec)}` : '';
            const filesPart = filesCount > 0 ? ` · ${filesCount} file${filesCount === 1 ? '' : 's'} read` : '';
            const toolsPart = toolCalls > 0 ? ` · ${toolCalls} tool call${toolCalls === 1 ? '' : 's'}` : '';
            if (state === 'running') {
                this.statusIconEl.style.display = '';
                this.statusIconEl.className = 'thinking-spinner timeline-status-icon';
                this.statusIconEl.style.color = '';
                this.statusIconEl.style.fontSize = '13px';
                this.statusIconEl.textContent = 'progress_activity';
                this.labelEl.textContent = `Running · Round ${round}${filesPart}${toolsPart}${dur}`;
            } else if (state === 'interrupted') {
                this.statusIconEl.style.display = 'none';
                this.labelEl.textContent = `Paused at Round ${round}${filesPart}${toolsPart}${dur}`;
            } else {
                this.statusIconEl.style.display = 'none';
                this.labelEl.textContent = `Completed ${round} round${round === 1 ? '' : 's'}${filesPart}${toolsPart}${dur}`;
            }
        }
    };
}

function createRoundCardDOM(timelineObj, roundNum, initialTitle = 'Reasoning & planning...') {
    if (!timelineObj) return null;
    const rl = timelineObj.roundsList;
    const isChatUi = !!timelineObj.isChatUi;
    const wasNearBottom = (rl.scrollHeight - rl.scrollTop - rl.clientHeight) < 120;
    if (!isChatUi) {
        // Auto-collapse previous unpinned round cards in Agentic mode so the view stays clean while keeping every round expandable!
        rl.querySelectorAll('details.agentic-round-card[open]').forEach(prev => {
            prev.classList.remove('active-round');
            if (!prev.dataset.userPinned) {
                prev.open = false;
            }
        });
    }

    const card = document.createElement('details');
    card.className = isChatUi ? 'agentic-round-card chat-flat-step' : 'agentic-round-card active-round';
    card.open = true;

    const summary = document.createElement('summary');
    summary.className = 'round-card-summary';
    summary.innerHTML = `
        <div class="round-summary-left">
            <svg class="round-row-chevron" width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"></polyline></svg>
            <span class="thinking-spinner round-state-icon" style="font-size:12.5px;">progress_activity</span>
            <span class="round-step-badge">Round ${roundNum}</span>
            <span class="round-summary-title">${escapeHtml(initialTitle)}</span>
        </div>
        <span class="round-duration-badge"></span>
    `;
    summary.addEventListener('click', () => {
        setTimeout(() => {
            card.dataset.userPinned = card.open ? 'true' : '';
        }, 0);
    });

    const body = document.createElement('div');
    body.className = 'round-card-body';

    const digestBox = document.createElement('div');
    digestBox.className = 'round-digest-box';
    digestBox.style.display = 'none';

    const thinkingBox = document.createElement('div');
    thinkingBox.className = 'round-thinking-box reasoning-content';
    thinkingBox.style.display = 'none';

    const noteBox = document.createElement('div');
    noteBox.className = 'round-note-box';
    noteBox.style.display = 'none';

    const toolsBox = document.createElement('div');
    toolsBox.className = 'round-tools-box';

    body.appendChild(digestBox);
    body.appendChild(thinkingBox);
    body.appendChild(noteBox);
    body.appendChild(toolsBox);

    card.appendChild(summary);
    card.appendChild(body);
    rl.appendChild(card);
    if (typeof timelineObj.syncActionsVisibility === 'function') {
        timelineObj.syncActionsVisibility();
    }
    if (wasNearBottom) {
        requestAnimationFrame(() => { rl.scrollTop = rl.scrollHeight; });
    }

    return {
        card,
        summary,
        iconEl: summary.querySelector('.round-state-icon'),
        titleEl: summary.querySelector('.round-summary-title'),
        durEl: summary.querySelector('.round-duration-badge'),
        digestBox,
        thinkingBox,
        noteBox,
        toolsBox,
        setTitle(text) {
            if (text) this.titleEl.textContent = text;
        },
        setDigest(digestText) {
            if (isChatUi || !digestText || !digestText.trim()) return;
            this.digestBox.style.display = '';
            this.digestBox.innerHTML = `<div class="round-digest-title"><span class="material-symbols-outlined" style="font-size:13px;">bookmark_added</span>Round Digest</div><div>${escapeHtml(digestText)}</div>`;
        },
        setThinking(markdownStr) {
            if (!markdownStr || !markdownStr.trim()) return;
            if (typeof timelineObj.markThinking === 'function') timelineObj.markThinking();
            else timelineObj.show();
            const nearBottom = (rl.scrollHeight - rl.scrollTop - rl.clientHeight) < 120;
            this.thinkingBox.style.display = '';
            this.thinkingBox.innerHTML = marked.parse(stripToolCallsFromText(markdownStr));
            this.thinkingBox.scrollTop = this.thinkingBox.scrollHeight;
            if (nearBottom) rl.scrollTop = rl.scrollHeight;
        },
        setNote(markdownStr) {
            if (!markdownStr || !markdownStr.trim()) {
                this.noteBox.style.display = 'none';
                this.noteBox.innerHTML = '';
                return;
            }
            if (!isChatUi) timelineObj.show();
            this.noteBox.style.display = '';
            renderMarkdownContent(markdownStr, this.noteBox);
        },
        appendToolOutputPreview(label, outputStr) {
            if (typeof outputStr !== 'string' || outputStr.length === 0) return;
            const linesCount = outputStr.split('\n').length;
            const previewSlice = outputStr.length > 6000
                ? (outputStr.slice(0, 6000) + `\n... [${outputStr.length - 6000} more chars]`)
                : outputStr;
            const shouldHighlight = (typeof MoecherSyntax !== 'undefined') &&
                (/^(?:read_file|write_file|edit_file)\b/i.test(label || '') || /^(?:diff --git |@@\s+-\d+|\s*\d+:\s+\S)/m.test(previewSlice));
            const renderedPreview = shouldHighlight
                ? MoecherSyntax.highlight(previewSlice, '')
                : escapeHtml(previewSlice);
            const outDetails = document.createElement('details');
            outDetails.className = 'round-tool-output-details';
            outDetails.innerHTML = `
                <summary>
                    <span class="material-symbols-outlined" style="font-size:14px;">terminal</span>
                    <span>${escapeHtml(label)} (${linesCount} line${linesCount === 1 ? '' : 's'}, ${outputStr.length.toLocaleString()} chars)</span>
                </summary>
                <pre class="round-tool-output-pre">${renderedPreview}</pre>
            `;
            this.toolsBox.appendChild(outDetails);
        },
        complete(status, titleText, durationMs) {
            this.card.classList.remove('active-round');
            if (titleText) {
                this.titleEl.innerHTML = formatTimelineSemanticHtml(titleText);
            }
            if (durationMs !== undefined && durationMs > 0) {
                this.durEl.textContent = `${(durationMs / 1000).toFixed(1)}s`;
            } else {
                this.durEl.textContent = '';
            }
            if (this.iconEl) {
                this.iconEl.style.display = 'none';
            }
        }
    };
}

function classifySecurityAccentClass(rawText) {
    if (!rawText || typeof rawText !== 'string') return '';
    const s = rawText.trim();
    if (!s) return '';
    if (/\b(?:Ruled\s+Out|Verified\s+Safe|Confirmed\s+Safe|PoC\s+PASSING|Critic\s*→\s*DISPROVE|Greenlight)\b/i.test(s) || /^✓/.test(s)) {
        return 'sev-fg-safe';
    }
    if (/\bLocked\s+Finding\s*\(\s*Critical\s*\)|\[Critical\]|\(\s*Critical\s*\)/i.test(s)) {
        return 'sev-fg-critical';
    }
    if (/\bLocked\s+Finding\s*\(\s*High\s*\)|\[High\]|\(\s*High\s*\)/i.test(s)) {
        return 'sev-fg-high';
    }
    if (/\bLocked\s+Finding\s*\(\s*Medium\s*\)|\[Medium\]|\(\s*Medium\s*\)/i.test(s)) {
        return 'sev-fg-medium';
    }
    if (/\bLocked\s+Finding\b/i.test(s)) {
        return 'sev-fg-high';
    }
    return '';
}

function formatTimelineSemanticHtml(rawText) {
    if (!rawText || typeof rawText !== 'string') return '';
    const tokenRe = /(\[(?:PoC\s+PASSING|Critic\s*→\s*DISPROVE)\]|\bRuled\s+Out\s*\(Safe\)|\bVerified\s+Safe\b)|(\bLocked\s+Finding\s*\(\s*Critical\s*\)|\[Critical\])|(\bLocked\s+Finding\s*\(\s*High\s*\)|\[Critic\s*→\s*(?:KEEP|REFINE|MODIFY)\]|\[High\])|(\bLocked\s+Finding\s*\(\s*Medium\s*\)|\[Medium\])|(\bLocked\s+Finding(?:\s*\([^)]*\))?)/gi;
    let out = '';
    let last = 0;
    let m;
    while ((m = tokenRe.exec(rawText)) !== null) {
        if (m.index > last) out += escapeHtml(rawText.slice(last, m.index));
        const cls = m[1] ? 'sev-fg-safe'
            : m[2] ? 'sev-fg-critical'
            : m[3] ? 'sev-fg-high'
            : m[4] ? 'sev-fg-medium'
            : 'sev-fg-high';
        out += `<span class="${cls}">${escapeHtml(m[0])}</span>`;
        last = tokenRe.lastIndex;
    }
    if (last < rawText.length) out += escapeHtml(rawText.slice(last));
    return out;
}

async function fetchSessionsList(event) {
    if (event) {
        event.preventDefault();
        event.stopPropagation();
    }
    try {
        const res = await fetch(`${getApiBase()}/api/sessions`);
        if (!res.ok) return;
        const data = await res.json();
        if (data && Array.isArray(data.sessions)) {
            renderSessionsListUI(data.sessions);
        }
    } catch (_) {}
}

function renderSessionsListUI(sessions) {
    const container = document.getElementById('sessions-list-container');
    if (!container) return;
    if (!sessions || sessions.length === 0) {
        container.innerHTML = '<div class="sessions-empty-hint">No saved sessions yet.</div>';
        return;
    }
    container.innerHTML = '';
    for (const s of sessions) {
        let effectiveStatus = s.status || 'completed';
        if (effectiveStatus === 'in_progress' && (!isGenerating || s.id !== currentSessionId)) {
            effectiveStatus = 'interrupted';
        }
        const item = document.createElement('div');
        item.className = 'session-item' + (s.id === currentSessionId ? ' active' : '');
        const roundInfo = s.round > 0 ? `Round ${s.round}` : '1 turn';
        const statusLabel = effectiveStatus === 'in_progress'
            ? 'Running'
            : (effectiveStatus === 'interrupted' ? `Paused (${roundInfo})` : roundInfo);
        const relTime = formatRelativeTimeShort(s.updated_at);
        item.innerHTML = `
            <div class="session-item-main" title="${escapeHtml(s.title || 'Session')}">
                <div class="session-item-title-row">
                    <span class="session-status-dot ${escapeHtml(effectiveStatus)}"></span>
                    <span class="session-item-title">${escapeHtml(s.title || 'Untitled Session')}</span>
                </div>
                <div class="session-item-meta">${escapeHtml(statusLabel)}${s.files_inspected_count > 0 ? ` • ${s.files_inspected_count} files` : ''}${relTime ? ` • ${escapeHtml(relTime)}` : ''}</div>
            </div>
            <button type="button" class="session-delete-btn" title="Delete saved session">
                <span class="material-symbols-outlined" style="font-size:15px;">close</span>
            </button>
        `;
        item.addEventListener('click', () => {
            if (isGenerating && s.id === currentSessionId) return;
            loadSavedSession(s.id);
        });
        const delBtn = item.querySelector('.session-delete-btn');
        if (delBtn) {
            delBtn.addEventListener('click', (ev) => deleteSavedSession(s.id, ev));
        }
        container.appendChild(item);
    }
}

async function saveSessionCheckpoint(extra = {}) {
    if (!currentSessionId) {
        currentSessionId = generateSessionId();
        currentSessionCreatedAt = Date.now();
    }
    const payload = Object.assign({
        id: currentSessionId,
        title: currentSessionTitle || 'Chat Session',
        created_at: currentSessionCreatedAt || Date.now(),
        model: currentModelName || currentModelId || '',
        llm_provider: currentLlmProvider || 'local',
        chat_history: chatHistory,
        turns_ui: currentSessionTurnsUI,
        session_stats: sessionStats,
        fact_ledger: activeTurnCompactionState.factLedger || [],
        compaction_state: {
            turnStartIdx: activeTurnCompactionState.turnStartIdx || 0,
            compactedUpToIdx: activeTurnCompactionState.compactedUpToIdx || 0,
            compactedUpToRound: activeTurnCompactionState.compactedUpToRound || 0,
            frozenLedgerText: activeTurnCompactionState.frozenLedgerText || ''
        }
    }, extra);

    try {
        await fetch(`${getApiBase()}/api/sessions/${encodeURIComponent(currentSessionId)}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
            signal: (typeof AbortSignal !== 'undefined' && typeof AbortSignal.timeout === 'function') ? AbortSignal.timeout(5000) : undefined
        });
        fetchSessionsList();
    } catch (e) {
        console.warn('[Session Store] Checkpoint save failed:', e);
    }
}

async function deleteSavedSession(sessionId, event) {
    if (event) {
        event.preventDefault();
        event.stopPropagation();
    }
    try {
        await fetch(`${getApiBase()}/api/sessions/${encodeURIComponent(sessionId)}`, { method: 'DELETE' });
        if (sessionId === currentSessionId && !isGenerating) {
            startNewChatSession();
        } else {
            fetchSessionsList();
        }
    } catch (_) {}
}

function appendAuditExportBarDOM(parentEl, sessionId) {
    if (!parentEl || !sessionId) return;
    const prev = parentEl.querySelector('.audit-export-bar');
    if (prev) prev.remove();
    const base = `${getApiBase()}/api/audit/export/${encodeURIComponent(sessionId)}`;
    const bar = document.createElement('div');
    bar.className = 'audit-export-bar';
    bar.innerHTML = `
        <span class="audit-export-label">Export report:</span>
        <a class="audit-export-btn" href="${base}/md" download="security_audit_${escapeHtml(sessionId)}.md">Markdown (.md)</a>
        <a class="audit-export-btn" href="${base}/sarif" download="security_audit_${escapeHtml(sessionId)}.sarif">SARIF (.sarif)</a>
        <a class="audit-export-btn" href="${base}/html" download="security_audit_${escapeHtml(sessionId)}.html">HTML</a>
        <a class="audit-export-btn" href="${base}/pdf" target="_blank" rel="noopener">PDF</a>
    `;
    parentEl.appendChild(bar);
}

function appendAuditStageDividerDOM(timelineObj, stageLabel, rightBadgeText = '') {
    if (!timelineObj || !timelineObj.roundsList) return null;
    timelineObj.show();
    const div = document.createElement('div');
    div.className = 'audit-stage-divider';
    div.innerHTML = `
        <span class="audit-stage-divider-left">${escapeHtml(stageLabel)}</span>
        ${rightBadgeText ? `<span class="audit-finding-pill">${escapeHtml(rightBadgeText)}</span>` : ''}
    `;
    timelineObj.roundsList.appendChild(div);
    return div;
}

function appendResumeBannerDOM(parentEl, doc) {
    const existing = document.getElementById('active-session-resume-banner');
    if (existing) existing.remove();
    const banner = document.createElement('div');
    banner.className = 'session-resume-banner';
    banner.id = 'active-session-resume-banner';
    const nextRound = (doc.round || 0) + 1;
    const filesInfo = doc.files_inspected_count > 0 ? `, ${doc.files_inspected_count} files inspected` : '';
    const ledgerCount = Array.isArray(doc.fact_ledger) ? doc.fact_ledger.length : 0;
    const ledgerInfo = ledgerCount > 0 ? `, ${ledgerCount} round digests saved` : '';
    banner.innerHTML = `
        <div class="session-resume-info">
            <span class="material-symbols-outlined">pause_circle</span>
            <span><b>Session paused at Step ${doc.round || 1}</b> (${doc.tool_calls_count || 0} tool calls${filesInfo}${ledgerInfo}). Ready to continue where it left off.</span>
        </div>
        <button type="button" class="session-resume-btn">
            <span class="material-symbols-outlined" style="font-size:17px;">play_arrow</span>
            <span>Resume from Step ${nextRound}</span>
        </button>
    `;
    banner.querySelector('.session-resume-btn').addEventListener('click', () => {
        if (isGenerating) return;
        sendMessage({ resumeCheckpoint: doc });
    });
    parentEl.appendChild(banner);
}

async function loadSavedSession(sessionId) {
    if (isGenerating) {
        stopGeneration();
    }
    try {
        const res = await fetch(`${getApiBase()}/api/sessions/${encodeURIComponent(sessionId)}`);
        if (!res.ok) {
            showToast('Unable to load saved session.', 'warn');
            return;
        }
        const doc = await res.json();
        currentSessionId = doc.id || sessionId;
        currentSessionCreatedAt = doc.created_at || Date.now();
        currentSessionTitle = doc.title || 'Chat Session';
        chatHistory = Array.isArray(doc.chat_history) ? doc.chat_history : [];
        currentSessionTurnsUI = Array.isArray(doc.turns_ui) ? doc.turns_ui : [];
        if (doc.session_stats && typeof doc.session_stats === 'object') {
            sessionStats = Object.assign(sessionStats, doc.session_stats);
            updateStatsUI(null);
        }
        const cs = doc.compaction_state || {};
        activeTurnCompactionState = {
            active: false,
            turnStartIdx: cs.turnStartIdx || 0,
            compactedUpToIdx: cs.compactedUpToIdx || 0,
            compactedUpToRound: cs.compactedUpToRound || 0,
            frozenLedgerText: cs.frozenLedgerText || '',
            factLedger: Array.isArray(doc.fact_ledger) ? doc.fact_ledger : []
        };

        messagesContainer.innerHTML = '';
        if (welcomeScreen) {
            welcomeScreen.style.display = 'none';
            messagesContainer.appendChild(welcomeScreen);
        }

        let lastAssistantDiv = null;
        if (currentSessionTurnsUI.length > 0) {
            // Pair saved user turns with any image_url payloads stored in chatHistory
            const savedUserImages = [];
            for (const m of chatHistory) {
                if (!m || m.role !== 'user') continue;
                let foundDataUrl = '';
                if (Array.isArray(m.content)) {
                    for (const part of m.content) {
                        if (part && part.type === 'image_url' && part.image_url && part.image_url.url) {
                            foundDataUrl = part.image_url.url;
                            break;
                        }
                    }
                }
                savedUserImages.push(foundDataUrl);
            }
            for (let ti = 0; ti < currentSessionTurnsUI.length; ti++) {
                const t = currentSessionTurnsUI[ti];
                const restoredUrl = savedUserImages[ti] || '';
                const restoredImg = restoredUrl
                    ? {
                        dataUrl: restoredUrl,
                        filename: (t.imageMeta && t.imageMeta.filename) || 'image.png',
                        filesize: (t.imageMeta && t.imageMeta.filesize) || ''
                    }
                    : null;
                appendMessage('user', t.userText || '', restoredImg, !!t.wasVoice);
                const aDiv = createMessageContainer('assistant');
                messagesContainer.appendChild(aDiv);
                lastAssistantDiv = aDiv;
                const roundsArr = (t.assistant && Array.isArray(t.assistant.rounds)) ? t.assistant.rounds : [];
                const finalTxt = (t.assistant && t.assistant.finalContent) ? t.assistant.finalContent : '';
                const isInterruptedLast = (ti === currentSessionTurnsUI.length - 1) &&
                                          (doc.status === 'in_progress' || doc.status === 'interrupted');
                const savedTurnMode = (doc.is_security_audit || (t.assistant && t.assistant.mode === 'agentic')) ? 'agentic' : 'chat';
                const tl = createAgenticTimelineDOM(aDiv, isInterruptedLast || !finalTxt, savedTurnMode);
                if (roundsArr.length > 0) {
                    for (const rItem of roundsArr) {
                        const rTools = Array.isArray(rItem.tools) ? rItem.tools : [];
                        const nonMinnieTools = rTools.filter(tr => {
                            const tn = tr && tr.name ? tr.name : '';
                            return tn !== 'minnie_express' && tn !== 'set_expression' && tn !== 'avatar_expression' && tn !== 'express_emotion' && tn !== 'minnie_emotion';
                        });
                        if (savedTurnMode === 'chat' && !rItem.thinking && !rItem.note && nonMinnieTools.length === 0) {
                            continue;
                        }
                        const rc = createRoundCardDOM(tl, rItem.round || 1, rItem.title || `Round ${rItem.round || 1}`);
                        if (rItem.digest) rc.setDigest(rItem.digest);
                        if (rItem.thinking) rc.setThinking(rItem.thinking);
                        if (rItem.note) rc.setNote(rItem.note);
                        const toolsToRender = savedTurnMode === 'chat' ? nonMinnieTools : rTools;
                        for (const toolRec of toolsToRender) {
                            if (typeof tl.markToolActivity === 'function') {
                                tl.markToolActivity(toolRec.name || '', toolRec.label || 'Completed', toolRec.target || '');
                            }
                            const recLbl = toolRec.label || 'Completed';
                            const recSecCls = classifySecurityAccentClass(recLbl);
                            rc.toolsBox.insertAdjacentHTML('beforeend', `
                                <div class="tool-activity-block completed">
                                    <span class="material-symbols-outlined tool-done-icon">${escapeHtml(toolRec.icon || 'done')}</span>
                                    <span class="tool-action-label${recSecCls ? ' ' + recSecCls : ''}">${escapeHtml(recLbl)}</span>
                                    <span class="tool-target-subtle">${formatToolTargetHtml(toolRec.target || '')}</span>
                                </div>
                            `);
                            if (toolRec.outputPreview) {
                                rc.appendToolOutputPreview(`${toolRec.name || 'tool'} output`, toolRec.outputPreview);
                            }
                        }
                        rc.complete(rItem.status || 'done', rItem.title || `Round ${rItem.round || 1}`, rItem.durationMs || 0);
                        rc.card.open = savedTurnMode === 'chat';
                    }
                    tl.updateHeader({
                        state: isInterruptedLast ? 'interrupted' : 'completed',
                        round: roundsArr.length,
                        filesCount: doc.files_inspected_count || 0,
                        toolCalls: doc.tool_calls_count || 0,
                        elapsedSec: (t.assistant && t.assistant.elapsedSec) ? t.assistant.elapsedSec : undefined
                    });
                }
                const mainEl = document.createElement('div');
                mainEl.className = 'final-response-container';
                aDiv.querySelector('.msg-content').appendChild(mainEl);
                if (finalTxt) {
                    renderMarkdownContent(finalTxt, mainEl);
                    if (doc.is_security_audit && doc.has_audit_exports) {
                        appendAuditExportBarDOM(mainEl, currentSessionId);
                    }
                    const fallbackInfMeta = (t.assistant && t.assistant.inferenceMeta) ? t.assistant.inferenceMeta : {
                        backend: (doc.llm_provider && doc.llm_provider !== 'local') ? `Hybrid Cloud (${doc.llm_provider})` : 'Local GPU',
                        isCloud: !!(doc.llm_provider && doc.llm_provider !== 'local'),
                        provider: doc.llm_provider || 'local',
                        modelName: doc.model || currentModelName || 'Local Model',
                        mode: savedTurnMode === 'agentic' ? (doc.is_security_audit ? 'Agentic (Security Audit)' : 'Agentic') : 'Chat',
                        elapsedSec: (t.assistant && t.assistant.elapsedSec) ? Number(Number(t.assistant.elapsedSec).toFixed(2)) : undefined
                    };
                    attachAssistantMessageActions(aDiv, finalTxt, fallbackInfMeta);
                }
            }
        } else {
            // Fallback reconstruction directly from chatHistory
            for (const m of chatHistory) {
                if (m.role === 'user' && typeof m.content === 'string' && !m.content.startsWith('[') && !m.content.startsWith('Continue writing')) {
                    appendMessage('user', m.content);
                } else if (m.role === 'assistant' && m.content && !m.tool_calls) {
                    appendMessage('assistant', m.content);
                }
            }
        }

        const canResumeNow = (doc.status === 'in_progress' || doc.status === 'interrupted' || doc.can_resume);
        if (canResumeNow) {
            loadedResumableSession = doc;
            appendResumeBannerDOM(lastAssistantDiv ? lastAssistantDiv.querySelector('.msg-content') : messagesContainer, doc);
        } else {
            loadedResumableSession = null;
        }
        fetchSessionsList();
        messagesContainer.scrollTo({ top: messagesContainer.scrollHeight, behavior: 'smooth' });
    } catch (e) {
        console.error('[Session Store] Failed to load session:', e);
    }
}

function startNewChatSession() {
    currentSessionId = null;
    currentSessionCreatedAt = 0;
    currentSessionTitle = '';
    currentSessionTurnsUI = [];
    loadedResumableSession = null;
    activeTurnCompactionState = {
        active: false,
        turnStartIdx: 0,
        compactedUpToIdx: 0,
        compactedUpToRound: 0,
        frozenLedgerText: '',
        factLedger: []
    };
    clearChat();
    fetchSessionsList();
}

function clearChat() {
    stopGeneration();
    currentSessionId = null;
    currentSessionCreatedAt = 0;
    currentSessionTitle = '';
    currentSessionTurnsUI = [];
    loadedResumableSession = null;
    activeTurnCompactionState = {
        active: false,
        turnStartIdx: 0,
        compactedUpToIdx: 0,
        compactedUpToRound: 0,
        frozenLedgerText: '',
        factLedger: []
    };
    const apiBase = getApiBase();
    fetch(`${apiBase}/api/kv/reset`, { method: 'POST' })
        .then(r => r.ok ? r.json() : null)
        .then(d => {
            if (d && d.kv_cache && typeof renderKvCacheStatusUI === 'function') {
                renderKvCacheStatusUI(d.kv_cache);
            } else if (typeof fetchKvCacheStatus === 'function') {
                fetchKvCacheStatus();
            }
        })
        .catch(() => {
            if (typeof fetchKvCacheStatus === 'function') fetchKvCacheStatus();
        });
    chatHistory = [];
    sessionStats = {
        totalTurns: 0,
        totalPromptTokens: 0,
        totalCompletionTokens: 0,
        totalTtftMs: 0,
        totalPrefillMs: 0,
        totalDecodeTimeMs: 0,
        totalToolTimeMs: 0,
        totalToolCalls: 0
    };
    updateStatsUI(null);
    messagesContainer.innerHTML = '';
    messagesContainer.appendChild(welcomeScreen);
    welcomeScreen.style.display = 'block';
    chatInput.value = '';
    chatInput.style.height = 'auto';
    setGeneratingState(false);
    updateChatbarPreviewButtonVisibility();
    chatInput.focus();
}

// ════════════════════════════════════════════════════════════════════════════════
//  Global Toast Notifications
// ════════════════════════════════════════════════════════════════════════════════

function showToast(message, type = 'info', duration = 4000) {
    if (!message || typeof document === 'undefined') return;
    let container = document.getElementById('moecher-toast-container');
    if (!container) {
        container = document.createElement('div');
        container.id = 'moecher-toast-container';
        container.className = 'moecher-toast-container';
        document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.className = `moecher-toast toast-${type}`;

    let iconName = 'info';
    if (type === 'error') iconName = 'error';
    else if (type === 'warn' || type === 'warning') iconName = 'warning';
    else if (type === 'success') iconName = 'check_circle';

    const safeMsg = (typeof escapeHtml === 'function') ? escapeHtml(message) : message;

    toast.innerHTML = `
        <span class="material-symbols-outlined toast-icon">${iconName}</span>
        <span class="toast-message">${safeMsg}</span>
        <button type="button" class="toast-close" title="Dismiss">&times;</button>
    `;

    const closeBtn = toast.querySelector('.toast-close');
    const dismiss = () => {
        toast.classList.remove('visible');
        setTimeout(() => { if (toast.parentElement) toast.remove(); }, 250);
    };
    if (closeBtn) closeBtn.onclick = (e) => { e.stopPropagation(); dismiss(); };
    toast.onclick = dismiss;

    container.appendChild(toast);
    requestAnimationFrame(() => {
        toast.classList.add('visible');
    });

    setTimeout(dismiss, duration);
}

// ============================================================================
// Resizable HTML Preview & Test Panel Implementation
// ============================================================================

const previewPanel = document.getElementById('preview-panel');
const resizerHandle = document.getElementById('resizer-handle');
const previewToggleBtn = document.getElementById('preview-toggle-btn');
const previewIframe = document.getElementById('preview-iframe');
const previewEmptyState = document.getElementById('preview-empty-state');
const previewCodeEditor = document.getElementById('preview-code-editor');
const editorHighlightLayer = document.getElementById('editor-highlight-layer');
const editorHighlightCode = document.getElementById('editor-highlight-code');
const editorActiveLineBand = document.getElementById('editor-active-line-band');
const editorFileBadge = document.getElementById('editor-file-badge');
const editorLineNumbers = document.getElementById('editor-line-numbers');

let editorActiveLang = '';
let editorHighlightRange = null; // { startLine: number, endLine: number } | null
const editorDocSize = document.getElementById('editor-doc-size');
const docStatusBadge = document.getElementById('doc-status-badge');
const consoleOutput = document.getElementById('console-output');
const consoleErrorBadge = document.getElementById('console-error-badge');
const badgeErrCount = document.getElementById('badge-err-count');
const badgeWarnCount = document.getElementById('badge-warn-count');
const badgeLogCount = document.getElementById('badge-log-count');
const btnConsoleFixError = document.getElementById('btn-console-fix-error');
const consoleFixBtnLabel = document.getElementById('console-fix-btn-label');
const previewErrorQuickbar = document.getElementById('preview-error-quickbar');
const previewErrJumpLabel = document.getElementById('preview-err-jump-label');
const viewportFrame = document.getElementById('viewport-frame');
const previewCanvas = document.getElementById('preview-canvas');
const previewMaximizeBtn = document.getElementById('preview-maximize-btn');

// Code Editor Search & Replace Elements + State
const btnEditorFind = document.getElementById('btn-editor-find');
const editorFindBar = document.getElementById('editor-find-bar');
const editorReplaceRow = document.getElementById('editor-replace-row');
const iconFindToggleReplace = document.getElementById('icon-find-toggle-replace');
const editorFindInput = document.getElementById('editor-find-input');
const editorReplaceInput = document.getElementById('editor-replace-input');
const editorFindCount = document.getElementById('editor-find-count');
const btnFindCase = document.getElementById('btn-find-case');
const btnFindRegex = document.getElementById('btn-find-regex');

let editorSearchOpen = false;
let editorReplaceOpen = false;
let editorFindCaseSensitive = false;
let editorFindUseRegex = false;
let editorSearchMatches = [];
let editorSearchActiveIdx = -1;

// Dedicated Settings Panel Elements
const settingsPanel = document.getElementById('settings-panel');
const settingsToggleBtn = document.getElementById('settings-toggle-btn');
const settingsMaximizeBtn = document.getElementById('settings-maximize-btn');

let isPreviewOpen = false;
let isMaximized = false;
let isSettingsOpen = false;
let isSettingsMaximized = false;
let currentHtmlCode = '';
let consoleLogs = [];
let activeConsoleFilter = 'all';

// Initialize Panel State from localStorage
function initPreviewPanel() {
    const savedWidth = localStorage.getItem('moecher_preview_width');
    const panelWidth = (savedWidth && parseInt(savedWidth, 10) > 300) ? `${parseInt(savedWidth, 10)}px` : '540px';
    if (previewPanel) previewPanel.style.width = panelWidth;
    if (settingsPanel) settingsPanel.style.width = panelWidth;

    // Default closed unless explicitly opened
    if (previewPanel) previewPanel.classList.add('collapsed');
    if (settingsPanel) settingsPanel.classList.add('collapsed');
    if (resizerHandle) resizerHandle.classList.add('hidden');
    if (previewToggleBtn) previewToggleBtn.classList.remove('active');
    if (settingsToggleBtn) settingsToggleBtn.classList.remove('active');
    isPreviewOpen = false;
    isSettingsOpen = false;

    setupResizer();
    setupTabs();
    setupSettingsTabs();
    setupViewportControls();
    setupCodeEditor();
    setupConsoleListener();
}

function openPreviewPanel() {
    // Mutual exclusivity: Close settings panel if open
    if (isSettingsOpen) {
        closeSettingsPanel();
    }
    isPreviewOpen = true;
    if (previewPanel) previewPanel.classList.remove('collapsed');
    if (resizerHandle) resizerHandle.classList.remove('hidden');
    if (previewToggleBtn) previewToggleBtn.classList.add('active');
    localStorage.setItem('moecher_preview_open', 'true');
}

function closePreviewPanel() {
    isPreviewOpen = false;
    if (isMaximized) toggleMaximizePreview();
    if (previewPanel) previewPanel.classList.add('collapsed');
    if (!isSettingsOpen && resizerHandle) {
        resizerHandle.classList.add('hidden');
    }
    if (previewToggleBtn) previewToggleBtn.classList.remove('active');
    localStorage.setItem('moecher_preview_open', 'false');
}

function togglePreviewPanel() {
    if (isPreviewOpen) {
        closePreviewPanel();
    } else {
        openPreviewPanel();
    }
}

function toggleMaximizePreview() {
    isMaximized = !isMaximized;
    if (isMaximized) {
        if (previewPanel) previewPanel.classList.add('maximized');
        if (resizerHandle) resizerHandle.classList.add('hidden');
        if (previewMaximizeBtn) {
            previewMaximizeBtn.innerHTML = '<span class="material-symbols-outlined">fullscreen_exit</span>';
            previewMaximizeBtn.title = 'Restore Panel Size';
        }
    } else {
        if (previewPanel) previewPanel.classList.remove('maximized');
        if (resizerHandle) resizerHandle.classList.remove('hidden');
        if (previewMaximizeBtn) {
            previewMaximizeBtn.innerHTML = '<span class="material-symbols-outlined">fullscreen</span>';
            previewMaximizeBtn.title = 'Maximize Panel';
        }
    }
}

// Dedicated Settings Panel Controls
function openSettingsPanel(tabId = null) {
    // Mutual exclusivity: Close HTML preview panel if open
    if (isPreviewOpen) {
        closePreviewPanel();
    }
    isSettingsOpen = true;
    if (settingsPanel) settingsPanel.classList.remove('collapsed');
    if (resizerHandle) resizerHandle.classList.remove('hidden');
    if (settingsToggleBtn) settingsToggleBtn.classList.add('active');
    if (tabId) {
        switchSettingsTab(tabId);
    }
    localStorage.setItem('moecher_settings_open', 'true');
}

function closeSettingsPanel() {
    isSettingsOpen = false;
    if (isSettingsMaximized) toggleMaximizeSettings();
    if (settingsPanel) settingsPanel.classList.add('collapsed');
    if (settingsToggleBtn) settingsToggleBtn.classList.remove('active');
    if (!isPreviewOpen && resizerHandle) {
        resizerHandle.classList.add('hidden');
    }
    localStorage.setItem('moecher_settings_open', 'false');
}

function toggleSettingsPanel() {
    if (isSettingsOpen) {
        closeSettingsPanel();
    } else {
        openSettingsPanel();
    }
}

function toggleMaximizeSettings() {
    if (!settingsPanel) return;
    isSettingsMaximized = !isSettingsMaximized;
    if (isSettingsMaximized) {
        settingsPanel.classList.add('maximized');
        if (resizerHandle) resizerHandle.classList.add('hidden');
        if (settingsMaximizeBtn) {
            settingsMaximizeBtn.innerHTML = '<span class="material-symbols-outlined">fullscreen_exit</span>';
            settingsMaximizeBtn.title = 'Restore Panel Size';
        }
    } else {
        settingsPanel.classList.remove('maximized');
        if (resizerHandle) resizerHandle.classList.remove('hidden');
        if (settingsMaximizeBtn) {
            settingsMaximizeBtn.innerHTML = '<span class="material-symbols-outlined">fullscreen</span>';
            settingsMaximizeBtn.title = 'Maximize Panel';
        }
    }
}

// Resizer Dragging
function setupResizer() {
    let startX = 0;
    let startWidth = 0;
    let isDragging = false;

    function onMouseDown(e) {
        isDragging = true;
        startX = e.clientX;
        const activePanel = isSettingsOpen ? settingsPanel : previewPanel;
        startWidth = activePanel ? activePanel.getBoundingClientRect().width : 540;
        document.body.classList.add('resizing-active');
        if (resizerHandle) resizerHandle.classList.add('is-resizing');

        window.addEventListener('mousemove', onMouseMove);
        window.addEventListener('mouseup', onMouseUp);
        e.preventDefault();
    }

    function onMouseMove(e) {
        if (!isDragging) return;
        const delta = startX - e.clientX;
        const newWidth = Math.min(Math.max(startWidth + delta, 320), window.innerWidth - 320);
        if (previewPanel) previewPanel.style.width = `${newWidth}px`;
        if (settingsPanel) settingsPanel.style.width = `${newWidth}px`;
    }

    function onMouseUp() {
        if (!isDragging) return;
        isDragging = false;
        document.body.classList.remove('resizing-active');
        if (resizerHandle) resizerHandle.classList.remove('is-resizing');
        const activePanel = isSettingsOpen ? settingsPanel : previewPanel;
        if (activePanel) {
            localStorage.setItem('moecher_preview_width', parseInt(activePanel.style.width, 10));
        }
        window.removeEventListener('mousemove', onMouseMove);
        window.removeEventListener('mouseup', onMouseUp);
    }

    if (resizerHandle) {
        resizerHandle.addEventListener('mousedown', onMouseDown);
    }
}

// Tabs
function setupTabs() {
    const tabButtons = document.querySelectorAll('.preview-tab');
    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetTab = btn.getAttribute('data-tab');
            switchPreviewTab(targetTab);
        });
    });
}

function switchPreviewTab(tabId) {
    document.querySelectorAll('.preview-tab').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.preview-panel .tab-pane').forEach(p => p.classList.remove('active'));

    const activeBtn = document.querySelector(`.preview-tab[data-tab="${tabId}"]`);
    const activePane = document.getElementById(tabId);

    if (activeBtn) activeBtn.classList.add('active');
    if (activePane) activePane.classList.add('active');

    if (tabId === 'tab-code') {
        updateEditorLineNumbers();
    } else if (tabId === 'tab-3d') {
        if (typeof ThreeStudio !== 'undefined') {
            ThreeStudio.onTabActivated();
            if (ThreeStudio.isModelGroupEmpty()) {
                const code = currentHtmlCode || getLastTurnPreviewCode();
                if (code && is3DContent(code)) {
                    ThreeStudio.loadModelCode(code);
                }
            }
        }
    }
}

// Dedicated Settings Tabs
function setupSettingsTabs() {
    const tabButtons = document.querySelectorAll('.settings-tab');
    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetTab = btn.getAttribute('data-tab');
            switchSettingsTab(targetTab);
        });
    });
}

function switchSettingsTab(tabId) {
    document.querySelectorAll('.settings-tab').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.settings-tab-pane').forEach(p => p.classList.remove('active'));

    const activeBtn = document.querySelector(`.settings-tab[data-tab="${tabId}"]`);
    const activePane = document.getElementById(tabId);

    if (activeBtn) activeBtn.classList.add('active');
    if (activePane) activePane.classList.add('active');
}

function openAgenticSettingsTab() {
    openSettingsPanel('settings-tab-agentic');
}

// Viewport Emulation
function setupViewportControls() {
    const vpButtons = document.querySelectorAll('.viewport-controls .preview-tool-btn');
    vpButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            vpButtons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const vp = btn.getAttribute('data-viewport');

            viewportFrame.classList.remove('tablet-mode', 'mobile-mode');
            if (vp === '768px') {
                viewportFrame.classList.add('tablet-mode');
            } else if (vp === '375px') {
                viewportFrame.classList.add('mobile-mode');
            }
        });
    });
}

// Canvas Background Toggle
function togglePreviewBg() {
    if (previewCanvas.classList.contains('dark-bg')) {
        previewCanvas.classList.remove('dark-bg');
        previewCanvas.classList.add('light-bg');
    } else if (previewCanvas.classList.contains('light-bg')) {
        previewCanvas.classList.remove('light-bg');
        previewCanvas.classList.add('checker-bg');
    } else {
        previewCanvas.classList.remove('checker-bg');
        previewCanvas.classList.add('dark-bg');
    }
}

function loadHtmlIntoPreview(htmlCode, autoSwitchTab = true) {
    let incoming = htmlCode || '';
    if (typeof incoming === 'string' && (/<!doctype\s+html/i.test(incoming) || /<html[\s>]/i.test(incoming))) {
        incoming = sanitizePreviewPayload(incoming);
    } else if (typeof incoming === 'string') {
        incoming = incoming.replace(/"\s*\}\s*\}\s*(?:\{\s*"(?:name|tool|function)"[\s\S]*)?$/, '').replace(/"\s*\}\s*$/, '');
    }
    currentHtmlCode = incoming;
    editorActiveLang = 'html';
    editorHighlightRange = null;
    if (editorFileBadge) {
        editorFileBadge.textContent = '';
        editorFileBadge.classList.add('hidden');
    }
    const pTitleEl = previewPanel ? previewPanel.querySelector('.preview-title') : null;
    if (pTitleEl) pTitleEl.textContent = 'Live Preview';
    const pLogoEl = previewPanel ? previewPanel.querySelector('.preview-logo-icon') : null;
    if (pLogoEl) pLogoEl.textContent = 'web_asset';
    if (!isPreviewOpen) openPreviewPanel();

    if (previewCodeEditor) {
        previewCodeEditor.value = currentHtmlCode;
        if (editorSearchOpen) computeEditorSearchMatches(false);
        updateEditorLineNumbers();
    }

    clearConsoleLogs();

    const is3d = is3DContent(currentHtmlCode);
    if (is3d && typeof ThreeStudio !== 'undefined') {
        ThreeStudio.loadModelCode(currentHtmlCode);
    }

    // Direct YouTube video player detection for 100% reliable hardware-accelerated playback
    const ytMatch = currentHtmlCode.match(/(?:youtube-nocookie\.com\/embed\/|youtube\.com\/watch\?v=|youtu\.be\/)([a-zA-Z0-9_-]{11})/i);
    if (ytMatch && (currentHtmlCode.includes('youtube-nocookie.com') || currentHtmlCode.includes('YouTube Video') || currentHtmlCode.includes('yt-container') || currentHtmlCode.includes('player'))) {
        const videoId = ytMatch[1];
        if (previewIframe) {
            const targetSrc = `https://www.youtube-nocookie.com/embed/${videoId}?autoplay=1&enablejsapi=1&rel=0`;
            const currentSrc = previewIframe.src || '';
            if (!currentSrc.includes(`/embed/${videoId}`)) {
                previewIframe.removeAttribute('srcdoc');
                previewIframe.setAttribute('allow', 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share');
                previewIframe.src = targetSrc;
            }
        }
    } else {
        renderPreviewIframe(currentHtmlCode);
    }

    if (previewEmptyState) {
        if (currentHtmlCode.trim().length > 0) {
            previewEmptyState.classList.add('hidden');
        } else {
            previewEmptyState.classList.remove('hidden');
        }
    }

    if (docStatusBadge) {
        docStatusBadge.textContent = 'Active';
        docStatusBadge.classList.remove('modified');
    }

    if (autoSwitchTab) {
        if (is3d) {
            switchPreviewTab('tab-3d');
        } else {
            switchPreviewTab('tab-preview');
        }
    }
}

function shouldAllowMarkdownPreviewOverride(candidateHtml) {
    const cand = String(candidateHtml || '').trim();
    if (!cand) return false;
    const hasActiveWorkspaceHtml = !!(
        editorFileBadge &&
        !editorFileBadge.classList.contains('hidden') &&
        /\.html?$/i.test(editorFileBadge.textContent || '') &&
        currentHtmlCode &&
        currentHtmlCode.length >= 1024
    );
    if (hasActiveWorkspaceHtml) {
        const isFullDoc = /(?:<!doctype\s+html|<html[\s>])[\s\S]*<\/html>/i.test(cand);
        if (!isFullDoc || cand.length < currentHtmlCode.length * 0.65 || /^\s*\.\.\./m.test(cand)) {
            return false;
        }
    }
    return true;
}

// Extract HTML or previewable code specifically from the LAST assistant turn
function getLastTurnPreviewCode() {
    if (editorFileBadge && !editorFileBadge.classList.contains('hidden') &&
        /\.html?$/i.test(editorFileBadge.textContent || '') &&
        currentHtmlCode && currentHtmlCode.trim().length >= 1024) {
        return currentHtmlCode;
    }
    const allAssistantMsgs = document.querySelectorAll('#messages-container .message.assistant');
    if (allAssistantMsgs.length === 0) return '';
    const lastAssistantMsg = allAssistantMsgs[allAssistantMsgs.length - 1];

    // Check code blocks in the last assistant turn
    const codeBlocks = lastAssistantMsg.querySelectorAll('pre code');
    for (let i = codeBlocks.length - 1; i >= 0; i--) {
        const code = codeBlocks[i].textContent || '';
        const lang = (codeBlocks[i].className || '').toLowerCase();
        if (isHtmlContent(code, lang) || is3DContent(code, lang)) {
            return code;
        }
    }

    // Check for explicit preview banner in the last assistant turn
    const banner = lastAssistantMsg.querySelector('.msg-html-banner');
    if (banner && currentHtmlCode && currentHtmlCode.trim().length > 0) {
        return currentHtmlCode;
    }

    // Check for interactive YouTube player link in the last assistant turn
    const ytLink = lastAssistantMsg.querySelector('a[href*="youtube.com"], a[href*="youtu.be"]');
    if (ytLink) {
        const href = ytLink.getAttribute('href') || '';
        const m = href.match(/(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
        if (m) {
            return createYouTubePlayerHtml(m[1], ytLink.textContent || 'YouTube Video');
        }
    }

    // Also check getTurnHtmlCode for raw <!DOCTYPE html> or unclosed HTML in the last turn
    const rawTurnHtml = getTurnHtmlCode(lastAssistantMsg, lastAssistantMsg.textContent || '');
    if (rawTurnHtml && rawTurnHtml.trim().length > 0) {
        return rawTurnHtml;
    }

    return '';
}

// Check if previewable content exists in the LAST assistant turn
function hasLastTurnPreviewableContent() {
    const code = getLastTurnPreviewCode();
    return !!(code && code.trim().length > 0);
}

// Backward compatibility aliases
function hasHtmlSnippet() {
    return hasLastTurnPreviewableContent();
}

function getLatestHtmlCode() {
    return getLastTurnPreviewCode();
}

// Extract HTML or 3D snippet specifically generated in the current assistant message
function getTurnHtmlCode(assistantMsgEl, rawText) {
    if (assistantMsgEl) {
        const contentArea = assistantMsgEl.querySelector('.main-content-text') || assistantMsgEl.querySelector('.msg-content') || assistantMsgEl;
        const codeBlocks = contentArea.querySelectorAll('pre code');
        for (let i = codeBlocks.length - 1; i >= 0; i--) {
            if (codeBlocks[i].closest('.reasoning-block')) continue;
            const code = codeBlocks[i].textContent || '';
            const lang = (codeBlocks[i].className || '').toLowerCase();
            if (isHtmlContent(code, lang) || is3DContent(code, lang)) {
                return code;
            }
        }
    }
    // Also check if rawText has an embedded ```html ... ``` block or <!DOCTYPE html> ... </html>
    if (rawText && typeof rawText === 'string') {
        const mHtml = rawText.match(/```(?:html|xml)?\s*([\s\S]*?<!DOCTYPE[\s\S]*?)```/i) ||
                      rawText.match(/```(?:html|xml)?\s*(<html[\s\S]*?)```/i) ||
                      rawText.match(/```(?:html|xml)\s*([\s\S]*?)```/i);
        if (mHtml) return mHtml[1].trim();
        const docMatch = rawText.match(/(<!DOCTYPE\s+html[\s\S]*?<\/html>)/i) ||
                         rawText.match(/(<html[\s\S]*?<\/html>)/i);
        if (docMatch) return docMatch[1].trim();

        // Handle unclosed HTML blocks or open <!DOCTYPE documents
        const unclosedHtml = rawText.match(/```(?:html|xml)?\s*(<!DOCTYPE\s+html[\s\S]*)/i) ||
                             rawText.match(/```(?:html|xml)?\s*(<html[\s\S]*)/i) ||
                             rawText.match(/(<!DOCTYPE\s+html[\s\S]*)/i);
        if (unclosedHtml) {
            let extracted = unclosedHtml[1].trim();
            const trailingFence = extracted.indexOf('```');
            if (trailingFence !== -1) extracted = extracted.substring(0, trailingFence).trim();
            if (!extracted.includes('</html>')) extracted += '\n</html>';
            return extracted;
        }
    }
    if (isFullHtmlDocument(rawText) || is3DContent(rawText)) {
        return rawText;
    }
    // Fallback: If a complete HTML document was generated inside reasoning block and no live HTML is loaded yet, extract it
    const alreadyHasLoadedHtml = !!(currentHtmlCode && currentHtmlCode.trim().length >= 512 && /<(?:!doctype|html|body|canvas|script)/i.test(currentHtmlCode));
    if (assistantMsgEl && !alreadyHasLoadedHtml) {
        const reasoningBlocks = assistantMsgEl.querySelectorAll('.reasoning-block pre code');
        for (let i = reasoningBlocks.length - 1; i >= 0; i--) {
            const code = reasoningBlocks[i].textContent || '';
            const lang = (reasoningBlocks[i].className || '').toLowerCase();
            if ((isFullHtmlDocument(code) && code.length >= 512) || is3DContent(code, lang)) {
                return code;
            }
        }
        const rEl = assistantMsgEl.querySelector('.reasoning-block') || assistantMsgEl.querySelector('.reasoning-content');
        if (rEl) {
            const rText = rEl.textContent || '';
            const mReasoningHtml = rText.match(/(<!DOCTYPE\s+html[\s\S]*?<\/html>)/i) ||
                                   rText.match(/(<html[\s\S]*?<\/html>)/i);
            if (mReasoningHtml) {
                const code = mReasoningHtml[1].trim();
                if (code.length >= 512 && (isFullHtmlDocument(code) || is3DContent(code))) return code;
            }
        }
    }
    return '';
}

// Update visibility of the chat bar preview button (only show when previewable content exists in the LAST assistant turn)
function updateChatbarPreviewButtonVisibility() {
    const btn = document.getElementById('preview-btn-chatbar');
    if (!btn) return;
    if (!isGenerating && hasLastTurnPreviewableContent()) {
        btn.classList.remove('hidden');
    } else {
        btn.classList.add('hidden');
    }
}

// Chatbar Preview Button Click Handler - strictly previews content from the LAST assistant turn
function previewLatestHtmlSnippet() {
    const code = getLastTurnPreviewCode();
    if (code && code.trim().length > 0) {
        loadHtmlIntoPreview(code, true);
    } else {
        togglePreviewPanel(true);
    }
}

function sanitizePreviewPayload(rawInput) {
    if (!rawInput || typeof rawInput !== 'string') return '';
    let s = rawInput.trim();
    if (!s) return '';

    // 1. If payload contains a full HTML document (even preceded by stray JS/JSON tool fragments like `..."}} {"name":"write_file"...`),
    //    isolate ONLY the HTML document from `<!DOCTYPE html` (or `<html`) through `</html>` so raw code never renders above the scene!
    const docIdx = s.search(/<!doctype\s+html/i);
    const htmlTagIdx = s.search(/<html[\s>]/i);
    const startIdx = (docIdx !== -1 && (htmlTagIdx === -1 || docIdx <= htmlTagIdx)) ? docIdx : htmlTagIdx;
    if (startIdx !== -1) {
        let htmlPart = s.slice(startIdx);
        // Unescape if the HTML slice came out of a JSON-escaped string (`\"`, `\n`)
        if (htmlPart.includes('\\"') && !/<html[^>]*="/i.test(htmlPart)) {
            htmlPart = htmlPart
                .replace(/\\n/g, '\n')
                .replace(/\\r/g, '\r')
                .replace(/\\t/g, '\t')
                .replace(/\\"/g, '"')
                .replace(/\\\\/g, '\\');
        }
        const closeHtmlMatch = htmlPart.match(/<\/html\s*>/gi);
        if (closeHtmlMatch) {
            const lastClose = htmlPart.toLowerCase().lastIndexOf('</html>');
            if (lastClose !== -1) {
                htmlPart = htmlPart.slice(0, lastClose + 7);
            }
        } else {
            // Strip any trailing JSON closing tokens (`"}}`) on truncated streams
            htmlPart = htmlPart.replace(/"\s*\}\s*\}?\s*$/, '');
        }
        return htmlPart.trim();
    }

    // 2. If payload is pure Three.js `createModel(...)` / `THREE.*` code without HTML markup,
    //    wrap it in a clean full-bleed WebGL canvas runner so Live Preview shows ONLY the 3D scene (never raw JS text)!
    const strippedJs = s.replace(/"\s*\}\s*\}\s*(?:\{\s*"(?:name|tool|function)"[\s\S]*)?$/, '').replace(/"\s*\}\s*$/, '').trim();
    if (!/<(?:body|div|canvas|svg|main|section|table|form|h[1-6])\b/i.test(strippedJs) && is3DContent(strippedJs)) {
        const b64Js = btoa(unescape(encodeURIComponent(strippedJs)));
        const localOrigin = (window.location && window.location.origin && window.location.origin !== 'null') ? window.location.origin : 'http://127.0.0.1:8001';
        return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>html,body{margin:0;width:100%;height:100%;overflow:hidden;background:#0b1017}canvas{display:block;width:100%;height:100%}</style>
<script src="${localOrigin}/vendor/three/three.min.js"><\/script>
<script src="${localOrigin}/vendor/three/js/controls/OrbitControls.js"><\/script>
</head>
<body>
<script>
(function(){
  const THREE = window.THREE || (window.parent && window.parent.THREE);
  if (!THREE) return;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0f1722);
  const camera = new THREE.PerspectiveCamera(50, innerWidth / (innerHeight || 1), 0.1, 20000);
  camera.position.set(0, 8, 26);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(innerWidth, innerHeight);
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  document.body.appendChild(renderer.domElement);
  const controls = THREE.OrbitControls ? new THREE.OrbitControls(camera, renderer.domElement) : null;
  if (controls) { controls.enableDamping = true; controls.dampingFactor = 0.05; }
  const helpers = {
    createPart(name, geo, mat, parent) { const m = new THREE.Mesh(geo, mat); m.name = name || 'part'; (parent || scene).add(m); return m; }
  };
  try {
    const src = decodeURIComponent(escape(atob('${b64Js}')));
    const fn = new Function('scene', 'THREE', 'inputImage', 'helpers', src + '\\nif (typeof createModel === "function") return createModel(scene, THREE, inputImage, helpers);');
    fn(scene, THREE, null, helpers);
  } catch (e) { console.error(e); }
  addEventListener('resize', () => {
    camera.aspect = innerWidth / (innerHeight || 1);
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  });
  (function loop(){
    requestAnimationFrame(loop);
    if (scene.userData && typeof scene.userData.animate === 'function') { try { scene.userData.animate(); } catch (_) {} }
    if (controls) controls.update();
    renderer.render(scene, camera);
  })();
})();
<\/script>
</body>
</html>`;
    }

    return s;
}

function renderPreviewIframe(htmlCode) {
    if (!previewIframe) return;

    // Single-line (zero-newline) console, DOM resource, runtime & full WebGL1/WebGL2 diagnostic bridge
    // so about:srcdoc line numbers match preview-code-editor 1-to-1 with zero line-offset drift!
    const consoleBridge = '<script>(function(){function s(a){if(a===null)return"null";if(a===undefined)return"undefined";if(a instanceof Error)return(a.stack||a.message||String(a));if(typeof a==="object"){try{return JSON.stringify(a,null,2);}catch(e){return Object.prototype.toString.call(a);}}return String(a);}var _seenGl=Object.create(null),_glCount=0;function _locFromStack(st){if(!st)return null;var ls=String(st).split(/\\r?\\n/),frs=[];for(var i=1;i<ls.length&&frs.length<4;i++){if(ls[i].indexOf("_mGl")!==-1)continue;var m=ls[i].match(/(?:about:srcdoc|<anonymous>):(\\d+):(\\d+)/i);if(m){var ln=parseInt(m[1],10),cl=parseInt(m[2],10);if(ln>0){var fm=ls[i].match(/at\\s+([A-Za-z0-9_$<.]+)\\s*\\(/);frs.push({fn:fm?fm[1]:"",ln:ln,cl:cl});}}}if(!frs.length)return null;var f0=frs[0],f1=null;for(var j=1;j<frs.length;j++){if(Math.abs(frs[j].ln-f0.ln)>3){f1=frs[j];break;}}return{lineno:f0.ln,colno:f0.cl,callerLine:f1?f1.ln:0,key:f0.ln+(f1?"<-"+f1.ln:""),str:" (line "+f0.ln+":"+f0.cl+(f1?" <- called from "+(f1.fn?f1.fn+" at ":"")+"line "+f1.ln+":"+f1.cl:"")+")"};}function p(t,args,meta){try{var m=Array.prototype.slice.call(args).map(s).join(" ");var payload={type:"moecher-console-log",level:t,message:m,timestamp:new Date().toLocaleTimeString()};if(meta){if(meta.lineno)payload.lineno=meta.lineno;if(meta.colno)payload.colno=meta.colno;if(meta.callerLine)payload.callerLine=meta.callerLine;if(meta.stack)payload.stack=meta.stack;}window.parent.postMessage(payload,"*");}catch(e){}}function _emitGl(lvl,key,msg,st){if(_glCount>=35)return;if(_seenGl[key]){_seenGl[key]++;if(_seenGl[key]===2)p(lvl,[msg+" (repeated)"]);return;}_seenGl[key]=1;_glCount++;var lc=_locFromStack(st);p(lvl,[msg+(lc?lc.str:"")],lc?{lineno:lc.lineno,colno:lc.colno,callerLine:lc.callerLine||0,stack:st||""}:{stack:st||""});}var _l=console.log,_w=console.warn,_e=console.error,_i=console.info,_d=console.debug,_as=console.assert;console.log=function(){_l.apply(console,arguments);p("log",arguments);};console.debug=function(){if(_d)_d.apply(console,arguments);p("log",arguments);};console.warn=function(){_w.apply(console,arguments);p("warn",arguments);};console.error=function(){_e.apply(console,arguments);var st="";for(var k=0;k<arguments.length;k++){if(arguments[k]&&arguments[k].stack){st=String(arguments[k].stack);break;}}if(!st){try{throw new Error();}catch(x){st=x.stack||"";}}var lc=_locFromStack(st);p("error",arguments,lc?{lineno:lc.lineno,colno:lc.colno,callerLine:lc.callerLine||0,stack:st}:(st?{stack:st}:null));};console.info=function(){_i.apply(console,arguments);p("info",arguments);};console.assert=function(cond){if(!cond){var rest=Array.prototype.slice.call(arguments,1);p("error",["Assertion failed:"].concat(rest.length?rest:["console.assert"]));}if(_as)_as.apply(console,arguments);};window.__mRafCalls=0;var _origRaf=window.requestAnimationFrame;if(_origRaf){window.requestAnimationFrame=function(cb){window.__mRafCalls++;if(window.__mRafCalls<=24){var _done=false;var _id=_origRaf.call(window,function(t){if(_done)return;_done=true;cb(t);});setTimeout(function(){if(_done)return;_done=true;try{cb(performance.now());}catch(e){setTimeout(function(){throw e;},0);}},36);return _id;}return _origRaf.call(window,cb);};}var _glBudget=2800;["pointerdown","click","keydown","change"].forEach(function(ev){window.addEventListener(ev,function(){if(_glBudget<600)_glBudget=600;},true);});var _GL_ERR={1280:"INVALID_ENUM",1281:"INVALID_VALUE",1282:"INVALID_OPERATION",1285:"OUT_OF_MEMORY",1286:"INVALID_FRAMEBUFFER_OPERATION",37442:"CONTEXT_LOST_WEBGL"};var _FBO_ERR={36054:"FRAMEBUFFER_INCOMPLETE_ATTACHMENT",36055:"FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT",36057:"FRAMEBUFFER_INCOMPLETE_DIMENSIONS",36061:"FRAMEBUFFER_UNSUPPORTED",36182:"FRAMEBUFFER_INCOMPLETE_MULTISAMPLE"};function _mGlInstrument(gl){if(!gl||gl.__mWrapped)return gl;gl.__mWrapped=true;gl.__mPendErr=0;try{if(gl.canvas&&gl.canvas.addEventListener){gl.canvas.addEventListener("webglcontextlost",function(){p("error",["WebGL Error: GPU context lost (webglcontextlost)"]);});}}catch(_){}var _origGetErr=gl.getError;if(_origGetErr){gl.getError=function _mGlGetErr(){if(gl.__mPendErr){var pe=gl.__mPendErr;gl.__mPendErr=0;return pe;}return _origGetErr.call(gl);};}var _origSS=gl.shaderSource,_origCS=gl.compileShader,_origLP=gl.linkProgram,_origCFS=gl.checkFramebufferStatus;if(_origSS){gl.shaderSource=function _mGlSS(sh,src){try{if(sh)sh.__mSrc=String(src||"");}catch(_){}return _origSS.apply(gl,arguments);};}if(_origCS){gl.compileShader=function _mGlCS(sh){var r=_origCS.apply(gl,arguments);try{if(sh&&!gl.getShaderParameter(sh,gl.COMPILE_STATUS)&&!sh.__mLogged){sh.__mLogged=true;var log=String(gl.getShaderInfoLog(sh)||"Shader compile failed").trim();var sl="";var m=log.match(/ERROR:\\s*\\d+:(\\d+):/i);if(m&&sh.__mSrc){var lns=sh.__mSrc.split(/\\r?\\n/);var li=parseInt(m[1],10)-1;if(li>=0&&li<lns.length)sl=" | GLSL: "+lns[li].trim();}_emitGl("error","cs:"+log,"WebGL Shader Compile Error: "+log+sl,(new Error()).stack);}}catch(_){}return r;};}if(_origLP){gl.linkProgram=function _mGlLP(pr){var r=_origLP.apply(gl,arguments);try{if(pr&&!gl.getProgramParameter(pr,gl.LINK_STATUS)&&!pr.__mLogged){pr.__mLogged=true;var log=String(gl.getProgramInfoLog(pr)||"Program link failed").trim();_emitGl("error","lp:"+log,"WebGL Program Link Error: "+log,(new Error()).stack);}}catch(_){}return r;};}if(_origCFS){gl.checkFramebufferStatus=function _mGlCFS(t){var r=_origCFS.apply(gl,arguments);if(r&&r!==36053){var fn=_FBO_ERR[r]||("0x"+r.toString(16));_emitGl("error","fbo:"+r,"WebGL Framebuffer Incomplete: "+fn+" (0x"+r.toString(16)+")",(new Error()).stack);}return r;};}var _ops=["useProgram","texImage2D","texSubImage2D","texStorage2D","texParameteri","texParameterf","framebufferTexture2D","renderbufferStorage","bindTexture","bindFramebuffer","bindBuffer","bufferData","bufferSubData","vertexAttribPointer","drawArrays","drawElements","drawArraysInstanced","drawElementsInstanced","clear","readPixels","blitFramebuffer","drawBuffers","viewport","uniform1f","uniform2f","uniform3f","uniform4f","uniform1i","uniform2i","uniform3i","uniform4i","uniform1fv","uniform2fv","uniform3fv","uniform4fv","uniformMatrix2fv","uniformMatrix3fv","uniformMatrix4fv"];_ops.forEach(function(fn){var orig=gl[fn];if(typeof orig!=="function")return;gl[fn]=function _mGlOp(){var rv;try{rv=orig.apply(gl,arguments);}catch(ex){_emitGl("error","exc:"+fn+":"+ex.message,"WebGL Exception in "+fn+"(): "+ex.message,ex.stack||(new Error()).stack);throw ex;}if(_origGetErr&&_glBudget>0){_glBudget--;var err=_origGetErr.call(gl);if(err&&err!==0){if(!gl.__mPendErr)gl.__mPendErr=err;var st=(new Error()).stack;var lc=_locFromStack(st);var ename=_GL_ERR[err]||("0x"+err.toString(16));var extra="";if(err===1286&&_origCFS){try{var fs=_origCFS.call(gl,gl.FRAMEBUFFER);if(fs&&fs!==36053)extra=" ["+(_FBO_ERR[fs]||("0x"+fs.toString(16)))+"]";}catch(_){}}_emitGl("error",fn+":"+err+":"+(lc?lc.key:0),"WebGL "+ename+" in gl."+fn+"()"+extra,st);}}return rv;};});return gl;}try{if(window.HTMLCanvasElement&&HTMLCanvasElement.prototype.getContext){var _origGC=HTMLCanvasElement.prototype.getContext;HTMLCanvasElement.prototype.getContext=function _mGlGC(kind){var ctx=_origGC.apply(this,arguments);if(ctx&&typeof kind==="string"&&/webgl|experimental-webgl/i.test(kind)){_mGlInstrument(ctx);}return ctx;};}}catch(_){}window.addEventListener("error",function(e){if(e&&e.target&&e.target!==window&&(e.target.tagName==="IMG"||e.target.tagName==="SCRIPT"||e.target.tagName==="LINK")){var u=e.target.src||e.target.href||"<resource>";p("error",["Resource Load / CORS Error: Failed to load <"+e.target.tagName.toLowerCase()+"> "+u]);return;}var loc=e.lineno?(" (line "+e.lineno+(e.colno?":"+e.colno:"")+")"):"";p("error",[(e.message||"Runtime Error")+loc],{lineno:e.lineno||0,colno:e.colno||0,stack:(e.error&&e.error.stack)?String(e.error.stack):""});},true);window.addEventListener("unhandledrejection",function(e){var r=e.reason;p("error",["Unhandled Promise Rejection: "+(r?(r.stack||r):"Unknown")],{stack:(r&&r.stack)?String(r.stack):""});});})();<\/script>';

    const localOrigin = (window.location && window.location.origin && window.location.origin !== 'null') ? window.location.origin : 'http://127.0.0.1:8001';
    const importMap = `<script type="importmap">{"imports":{"three":"${localOrigin}/vendor/three/build/three.module.js","three/addons/":"${localOrigin}/vendor/three/examples/jsm/","three/examples/jsm/":"${localOrigin}/vendor/three/examples/jsm/"}}<\/script>`;

    let finalHtml = (typeof htmlCode === 'string') ? htmlCode : '';
    if (!/^\s*(?:<!doctype\s+html|<html[\s>]|<head[\s>]|<body[\s>]|<style[\s>]|<script[\s>]|<canvas[\s>]|<div[\s>]|<svg[\s>])/i.test(finalHtml)) {
        finalHtml = sanitizePreviewPayload(finalHtml);
    } else {
        finalHtml = finalHtml.replace(/"\s*\}\s*\}?\s*$/, '');
    }
    // Line-count-preserving CDN -> local /vendor/ mapper so LLM-generated apps run 100% offline with zero line-number drift
    finalHtml = finalHtml
        .replace(/https?:\/\/cdnjs\.cloudflare\.com\/ajax\/libs\/three\.js\/r\d+\/three\.min\.js/gi, `${localOrigin}/vendor/three/three.min.js`)
        .replace(/https?:\/\/(?:cdn\.jsdelivr\.net\/npm|unpkg\.com)\/three(?:@[^\s"'<>\/]+)?\/build\/three\.min\.js/gi, `${localOrigin}/vendor/three/three.min.js`)
        .replace(/https?:\/\/cdnjs\.cloudflare\.com\/ajax\/libs\/three\.js\/r\d+\/three\.module(?:\.min)?\.js/gi, `${localOrigin}/vendor/three/build/three.module.js`)
        .replace(/https?:\/\/(?:cdn\.jsdelivr\.net\/npm|unpkg\.com)\/three(?:@[^\s"'<>\/]+)?\/build\/three\.module(?:\.min)?\.js/gi, `${localOrigin}/vendor/three/build/three.module.js`)
        .replace(/https?:\/\/(?:cdn\.jsdelivr\.net\/npm|unpkg\.com)\/three(?:@[^\s"'<>\/]+)?\/examples\/jsm\//gi, `${localOrigin}/vendor/three/examples/jsm/`)
        .replace(/https?:\/\/(?:cdn\.jsdelivr\.net\/npm|unpkg\.com)\/three(?:@[^\s"'<>\/]+)?\/examples\/js\/((?:controls\/OrbitControls|controls\/TransformControls|exporters\/GLTFExporter|exporters\/OBJExporter|utils\/BufferGeometryUtils)\.js)/gi, `${localOrigin}/vendor/three/js/$1`)
        .replace(/https?:\/\/(?:cdn\.jsdelivr\.net\/npm|unpkg\.com)\/marked(?:@[^\s"'<>\/]+)?(?:\/lib)?\/marked(?:\.min)?\.js/gi, `${localOrigin}/vendor/marked/marked.min.js`)
        .replace(/https?:\/\/fonts\.googleapis\.com\/css2\?[^\s"'<>]+/gi, `${localOrigin}/vendor/fonts/fonts.css`);
    const injectContent = consoleBridge + (!finalHtml.includes('type="importmap"') && !finalHtml.includes("type='importmap'") ? importMap : '');
    if (/<head[\s>]/i.test(finalHtml)) {
        finalHtml = finalHtml.replace(/<head([^>]*)>/i, '<head$1>' + injectContent);
    } else if (/<html[\s>]/i.test(finalHtml)) {
        finalHtml = finalHtml.replace(/<html([^>]*)>/i, '<html$1><head>' + injectContent + '</head>');
    } else if (/<!doctype\s+html[^>]*>/i.test(finalHtml)) {
        finalHtml = finalHtml.replace(/(<!doctype\s+html[^>]*>)/i, '$1' + injectContent);
    } else {
        finalHtml = injectContent + finalHtml;
    }

    previewIframe.removeAttribute('src');
    previewIframe.setAttribute('allow', 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share');
    previewIframe.srcdoc = finalHtml;
}

function reloadPreview() {
    if (previewCodeEditor) {
        renderPreviewIframe(previewCodeEditor.value);
    } else {
        renderPreviewIframe(currentHtmlCode);
    }
}

function openPreviewInNewTab() {
    const code = previewCodeEditor ? previewCodeEditor.value : currentHtmlCode;
    if (!code) return;
    const blob = new Blob([code], { type: 'text/html;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    window.open(url, '_blank');
}

function downloadPreviewHtml() {
    const code = previewCodeEditor ? previewCodeEditor.value : currentHtmlCode;
    if (!code) return;
    const blob = new Blob([code], { type: 'text/html;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const badgeName = (editorFileBadge && !editorFileBadge.classList.contains('hidden') && /\.html?$/i.test(editorFileBadge.textContent.trim()))
        ? editorFileBadge.textContent.split('·')[0].trim().split(/[\\/]/).pop()
        : 'moecher_preview.html';
    a.download = badgeName || 'moecher_preview.html';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

function triggerOpenPreviewFile() {
    const inp = document.getElementById('preview-open-file-input');
    if (inp) {
        inp.value = '';
        inp.click();
    }
}

async function loadLocalFileIntoPreview(file) {
    if (!file) return;
    const text = await file.text();
    const fname = file.name || 'document.html';
    loadHtmlIntoPreview(text, true);

    const pTitleEl = previewPanel ? previewPanel.querySelector('.preview-title') : null;
    if (pTitleEl) pTitleEl.textContent = fname;

    // Check if this filename exists directly in the active backend workspace so Agentic edit_file can target it
    let existsInWorkspace = false;
    try {
        const chk = await fetch(`${getApiBase()}/api/workspace/open-file`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                path: fname,
                session_id: currentSessionId || '',
                authorized_paths: (agenticSettings && Array.isArray(agenticSettings.authorizedPaths)) ? agenticSettings.authorizedPaths : []
            })
        });
        const chkData = await chk.json();
        existsInWorkspace = !!(chk.ok && chkData && chkData.ok);
    } catch (_) {}

    if (editorFileBadge) {
        if (existsInWorkspace) {
            editorFileBadge.textContent = fname;
            editorFileBadge.title = `Workspace file: ${fname}`;
            editorFileBadge.classList.remove('hidden');
        } else {
            editorFileBadge.textContent = '';
            editorFileBadge.classList.add('hidden');
        }
    }
}

function handlePreviewFileSelect(event) {
    const file = event && event.target && event.target.files ? event.target.files[0] : null;
    if (file) {
        loadLocalFileIntoPreview(file);
    }
}

// Code Editor Setup
function setupCodeEditor() {
    if (!previewCodeEditor) return;

    previewCodeEditor.addEventListener('input', () => {
        if (editorHighlightRange && !editorSearchOpen) {
            editorHighlightRange = null;
        }
        if (editorSearchOpen) {
            computeEditorSearchMatches(false);
        }
        updateEditorLineNumbers();
        if (docStatusBadge) {
            docStatusBadge.textContent = 'Modified';
            docStatusBadge.classList.add('modified');
        }
    });

    previewCodeEditor.addEventListener('scroll', () => {
        if (editorLineNumbers) {
            editorLineNumbers.scrollTop = previewCodeEditor.scrollTop;
        }
        if (editorHighlightLayer) {
            editorHighlightLayer.scrollTop = previewCodeEditor.scrollTop;
            editorHighlightLayer.scrollLeft = previewCodeEditor.scrollLeft;
        }
    });

    // Support Tab key indentation
    previewCodeEditor.addEventListener('keydown', (e) => {
        if (e.key === 'Tab') {
            e.preventDefault();
            const start = previewCodeEditor.selectionStart;
            const end = previewCodeEditor.selectionEnd;
            previewCodeEditor.value = previewCodeEditor.value.substring(0, start) + '  ' + previewCodeEditor.value.substring(end);
            previewCodeEditor.selectionStart = previewCodeEditor.selectionEnd = start + 2;
            if (editorSearchOpen) computeEditorSearchMatches(false);
            updateEditorLineNumbers();
        }
    });

    setupEditorSearchEvents();
    updateEditorLineNumbers();
}

function setupEditorSearchEvents() {
    if (editorFindInput) {
        editorFindInput.addEventListener('input', () => {
            computeEditorSearchMatches(true);
        });
        editorFindInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                editorFindStep(e.shiftKey ? -1 : 1);
            } else if (e.key === 'Escape') {
                e.preventDefault();
                closeEditorSearchBar();
            }
        });
    }
    if (editorReplaceInput) {
        editorReplaceInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                if (e.ctrlKey || e.metaKey) {
                    editorReplaceAll();
                } else {
                    editorReplaceOne();
                }
            } else if (e.key === 'Escape') {
                e.preventDefault();
                closeEditorSearchBar();
            }
        });
    }

    document.addEventListener('keydown', (e) => {
        if (!isPreviewOpen) return;
        const codePane = document.getElementById('tab-code');
        const isCodeActive = !!(codePane && codePane.classList.contains('active'));
        if (!isCodeActive) return;

        const keyLower = (e.key || '').toLowerCase();
        if ((e.ctrlKey || e.metaKey) && !e.altKey && keyLower === 'f') {
            e.preventDefault();
            openEditorSearchBar(false);
        } else if ((e.ctrlKey || e.metaKey) && !e.altKey && keyLower === 'h') {
            e.preventDefault();
            openEditorSearchBar(true);
        } else if (e.key === 'F3' && editorSearchOpen) {
            e.preventDefault();
            editorFindStep(e.shiftKey ? -1 : 1);
        } else if (e.key === 'Escape' && editorSearchOpen && document.activeElement === previewCodeEditor) {
            e.preventDefault();
            closeEditorSearchBar();
        }
    });
}

function openEditorSearchBar(withReplace = false) {
    if (!editorFindBar) return;
    const wasAlreadyOpen = editorSearchOpen;
    editorSearchOpen = true;
    editorFindBar.classList.remove('hidden');
    if (btnEditorFind) btnEditorFind.classList.add('active');

    if (withReplace) {
        editorReplaceOpen = true;
    }
    syncEditorReplaceRowVisibility();

    // Seed search input from single-line editor selection when available
    if (previewCodeEditor && editorFindInput) {
        const selStart = previewCodeEditor.selectionStart || 0;
        const selEnd = previewCodeEditor.selectionEnd || 0;
        if (selEnd > selStart && (selEnd - selStart) <= 160) {
            const selected = previewCodeEditor.value.substring(selStart, selEnd);
            if (selected && !selected.includes('\n')) {
                editorFindInput.value = selected;
            }
        }
    }

    computeEditorSearchMatches(true);

    if (withReplace && wasAlreadyOpen && editorFindInput && editorFindInput.value && editorReplaceInput) {
        editorReplaceInput.focus();
        editorReplaceInput.select();
    } else if (editorFindInput) {
        editorFindInput.focus();
        editorFindInput.select();
    }
}

function toggleEditorSearchBar(withReplace = false) {
    if (editorSearchOpen && (!withReplace || editorReplaceOpen)) {
        closeEditorSearchBar();
    } else {
        openEditorSearchBar(withReplace);
    }
}

function closeEditorSearchBar() {
    editorSearchOpen = false;
    editorSearchMatches = [];
    editorSearchActiveIdx = -1;
    editorHighlightRange = null;
    if (editorFindBar) editorFindBar.classList.add('hidden');
    if (btnEditorFind) btnEditorFind.classList.remove('active');
    updateEditorLineNumbers();
    if (previewCodeEditor) {
        previewCodeEditor.focus();
    }
}

function toggleEditorReplaceRow() {
    editorReplaceOpen = !editorReplaceOpen;
    syncEditorReplaceRowVisibility();
    if (editorReplaceOpen && editorReplaceInput) {
        editorReplaceInput.focus();
    }
}

function syncEditorReplaceRowVisibility() {
    if (editorReplaceRow) {
        editorReplaceRow.classList.toggle('hidden', !editorReplaceOpen);
    }
    if (iconFindToggleReplace) {
        iconFindToggleReplace.textContent = editorReplaceOpen ? 'expand_more' : 'chevron_right';
    }
}

function toggleEditorFindCase() {
    editorFindCaseSensitive = !editorFindCaseSensitive;
    if (btnFindCase) btnFindCase.classList.toggle('active', editorFindCaseSensitive);
    computeEditorSearchMatches(true);
    if (editorFindInput) editorFindInput.focus();
}

function toggleEditorFindRegex() {
    editorFindUseRegex = !editorFindUseRegex;
    if (btnFindRegex) btnFindRegex.classList.toggle('active', editorFindUseRegex);
    computeEditorSearchMatches(true);
    if (editorFindInput) editorFindInput.focus();
}

function buildEditorSearchRegExp(query, globalFlag = true) {
    const flags = (globalFlag ? 'g' : '') + (editorFindCaseSensitive ? '' : 'i');
    if (editorFindUseRegex) {
        return new RegExp(query, flags);
    }
    const escaped = query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    return new RegExp(escaped, flags);
}

function computeEditorSearchMatches(jumpToNearest = false) {
    editorSearchMatches = [];
    if (!previewCodeEditor || !editorFindInput) {
        editorSearchActiveIdx = -1;
        return;
    }
    const query = editorFindInput.value || '';
    const val = previewCodeEditor.value || '';
    if (!query) {
        editorSearchActiveIdx = -1;
        editorHighlightRange = null;
        if (editorFindCount) {
            editorFindCount.textContent = 'No results';
            editorFindCount.classList.remove('has-error');
        }
        updateEditorLineNumbers();
        return;
    }

    let re;
    try {
        re = buildEditorSearchRegExp(query, true);
    } catch (err) {
        editorSearchActiveIdx = -1;
        editorHighlightRange = null;
        if (editorFindCount) {
            editorFindCount.textContent = 'Invalid regex';
            editorFindCount.classList.add('has-error');
        }
        updateEditorLineNumbers();
        return;
    }

    if (editorFindCount) editorFindCount.classList.remove('has-error');

    // Precompute line start offsets for fast O(log L) line+col lookup
    const lineStarts = [0];
    for (let i = 0; i < val.length; i++) {
        if (val.charCodeAt(i) === 10) lineStarts.push(i + 1);
    }
    function offsetToLineCol(pos) {
        let lo = 0, hi = lineStarts.length - 1;
        while (lo <= hi) {
            const mid = (lo + hi) >> 1;
            if (lineStarts[mid] <= pos) lo = mid + 1;
            else hi = mid - 1;
        }
        const lineIdx = Math.max(0, hi);
        return { line: lineIdx + 1, col: pos - lineStarts[lineIdx] + 1 };
    }

    let m;
    const MAX_MATCHES = 5000;
    while ((m = re.exec(val)) !== null) {
        if (m[0].length === 0) {
            re.lastIndex++;
            continue;
        }
        const lc = offsetToLineCol(m.index);
        editorSearchMatches.push({
            start: m.index,
            end: m.index + m[0].length,
            line: lc.line,
            col: lc.col
        });
        if (editorSearchMatches.length >= MAX_MATCHES) break;
    }

    if (editorSearchMatches.length === 0) {
        editorSearchActiveIdx = -1;
        editorHighlightRange = null;
        if (editorFindCount) editorFindCount.textContent = 'No results';
        updateEditorLineNumbers();
        return;
    }

    if (jumpToNearest || editorSearchActiveIdx < 0 || editorSearchActiveIdx >= editorSearchMatches.length) {
        const anchor = previewCodeEditor.selectionStart || 0;
        let idx = editorSearchMatches.findIndex(item => item.start >= anchor);
        if (idx === -1) idx = 0;
        editorSearchActiveIdx = idx;
        focusEditorSearchMatch(true);
    } else {
        if (editorFindCount) {
            editorFindCount.textContent = `${editorSearchActiveIdx + 1} of ${editorSearchMatches.length}`;
        }
        updateEditorLineNumbers();
    }
}

function focusEditorSearchMatch(keepInputFocus = true) {
    if (!previewCodeEditor || editorSearchActiveIdx < 0 || editorSearchActiveIdx >= editorSearchMatches.length) return;
    const match = editorSearchMatches[editorSearchActiveIdx];
    editorHighlightRange = { startLine: match.line, endLine: match.line };
    if (editorFindCount) {
        editorFindCount.textContent = `${editorSearchActiveIdx + 1} of ${editorSearchMatches.length}`;
    }
    updateEditorLineNumbers();

    const activeEl = document.activeElement;
    try {
        previewCodeEditor.setSelectionRange(match.start, match.end);
    } catch (_) {}

    const cs = window.getComputedStyle(previewCodeEditor);
    const lh = parseFloat(cs.lineHeight) || 20.4;
    const padTop = parseFloat(cs.paddingTop) || 12;
    const viewportH = previewCodeEditor.clientHeight || 420;
    const targetTop = Math.max(0, padTop + (match.line - 1) * lh - Math.max(40, viewportH * 0.32));
    const approxCharW = 7.6;
    const viewportW = previewCodeEditor.clientWidth || 480;
    const matchPixelX = (match.col - 1) * approxCharW;
    const targetLeft = matchPixelX > (viewportW - 80) ? Math.max(0, matchPixelX - viewportW * 0.4) : 0;

    previewCodeEditor.scrollTop = targetTop;
    previewCodeEditor.scrollLeft = targetLeft;
    if (editorLineNumbers) editorLineNumbers.scrollTop = targetTop;
    if (editorHighlightLayer) {
        editorHighlightLayer.scrollTop = targetTop;
        editorHighlightLayer.scrollLeft = targetLeft;
    }

    if (keepInputFocus && activeEl && (activeEl === editorFindInput || activeEl === editorReplaceInput)) {
        activeEl.focus();
    }
}

function editorFindStep(delta) {
    if (editorSearchMatches.length === 0) {
        computeEditorSearchMatches(true);
        return;
    }
    const len = editorSearchMatches.length;
    editorSearchActiveIdx = ((editorSearchActiveIdx < 0 ? 0 : editorSearchActiveIdx) + delta + len) % len;
    focusEditorSearchMatch(true);
}

function editorReplaceOne() {
    if (!previewCodeEditor || !editorFindInput) return;
    if (editorSearchMatches.length === 0) {
        computeEditorSearchMatches(true);
        if (editorSearchMatches.length === 0) return;
    }
    if (editorSearchActiveIdx < 0 || editorSearchActiveIdx >= editorSearchMatches.length) {
        editorSearchActiveIdx = 0;
    }
    const match = editorSearchMatches[editorSearchActiveIdx];
    const val = previewCodeEditor.value || '';
    const replaceText = editorReplaceInput ? editorReplaceInput.value : '';
    let replacement = replaceText;
    if (editorFindUseRegex) {
        try {
            const singleRe = buildEditorSearchRegExp(editorFindInput.value, false);
            replacement = val.substring(match.start, match.end).replace(singleRe, replaceText);
        } catch (_) {}
    }

    const nextVal = val.substring(0, match.start) + replacement + val.substring(match.end);
    previewCodeEditor.value = nextVal;
    currentHtmlCode = nextVal;
    if (docStatusBadge) {
        docStatusBadge.textContent = 'Modified';
        docStatusBadge.classList.add('modified');
    }
    const nextCursor = match.start + replacement.length;
    try {
        previewCodeEditor.setSelectionRange(nextCursor, nextCursor);
    } catch (_) {}
    computeEditorSearchMatches(true);
}

function editorReplaceAll() {
    if (!previewCodeEditor || !editorFindInput) return;
    computeEditorSearchMatches(false);
    if (editorSearchMatches.length === 0) return;

    const val = previewCodeEditor.value || '';
    const replaceText = editorReplaceInput ? editorReplaceInput.value : '';
    const count = editorSearchMatches.length;
    let singleRe = null;
    if (editorFindUseRegex) {
        try {
            singleRe = buildEditorSearchRegExp(editorFindInput.value, false);
        } catch (_) {
            return;
        }
    }

    let out = '';
    let lastIdx = 0;
    for (let i = 0; i < editorSearchMatches.length; i++) {
        const m = editorSearchMatches[i];
        out += val.substring(lastIdx, m.start);
        if (singleRe) {
            out += val.substring(m.start, m.end).replace(singleRe, replaceText);
        } else {
            out += replaceText;
        }
        lastIdx = m.end;
    }
    out += val.substring(lastIdx);

    previewCodeEditor.value = out;
    currentHtmlCode = out;
    if (docStatusBadge) {
        docStatusBadge.textContent = 'Modified';
        docStatusBadge.classList.add('modified');
    }
    editorSearchMatches = [];
    editorSearchActiveIdx = -1;
    editorHighlightRange = null;
    updateEditorLineNumbers();
    if (editorFindCount) {
        editorFindCount.textContent = `Replaced ${count}`;
    }
}

function applyEditorSearchHighlightsToDom() {
    if (!editorSearchOpen || !editorHighlightCode || editorSearchMatches.length === 0) return;

    // Render up to 400 match highlights centered around the active match for sub-2ms DOM updates
    const total = editorSearchMatches.length;
    const center = editorSearchActiveIdx >= 0 ? editorSearchActiveIdx : 0;
    const winStart = Math.max(0, Math.min(center - 200, total - 400));
    const winEnd = Math.min(total, winStart + 400);

    const walker = document.createTreeWalker(editorHighlightCode, NodeFilter.SHOW_TEXT, null);
    const textNodes = [];
    let n;
    let offset = 0;
    while ((n = walker.nextNode())) {
        const len = n.nodeValue.length;
        if (len > 0) {
            textNodes.push({ node: n, start: offset, end: offset + len });
            offset += len;
        }
    }

    let mIdx = winStart;
    for (let t = 0; t < textNodes.length && mIdx < winEnd; t++) {
        const tn = textNodes[t];
        while (mIdx < winEnd && editorSearchMatches[mIdx].end <= tn.start) {
            mIdx++;
        }
        if (mIdx >= winEnd || editorSearchMatches[mIdx].start >= tn.end) continue;

        const frag = document.createDocumentFragment();
        const text = tn.node.nodeValue;
        let localCursor = 0;
        let scanIdx = mIdx;

        while (scanIdx < winEnd && editorSearchMatches[scanIdx].start < tn.end) {
            const match = editorSearchMatches[scanIdx];
            const segStart = Math.max(0, match.start - tn.start);
            const segEnd = Math.min(text.length, match.end - tn.start);
            if (segStart > localCursor) {
                frag.appendChild(document.createTextNode(text.substring(localCursor, segStart)));
            }
            if (segEnd > segStart) {
                const mark = document.createElement('mark');
                mark.className = 'editor-search-hit' + (scanIdx === editorSearchActiveIdx ? ' current' : '');
                mark.textContent = text.substring(segStart, segEnd);
                frag.appendChild(mark);
            }
            localCursor = segEnd;
            if (match.end <= tn.end) {
                scanIdx++;
                mIdx = scanIdx;
            } else {
                break;
            }
        }
        if (localCursor < text.length) {
            frag.appendChild(document.createTextNode(text.substring(localCursor)));
        }
        if (tn.node.parentNode) {
            tn.node.parentNode.replaceChild(frag, tn.node);
        }
    }
}

function syncEditorHighlightBand(lineCount) {
    if (!editorActiveLineBand || !previewCodeEditor) return;
    if (!editorHighlightRange || !editorHighlightRange.startLine || editorHighlightRange.startLine < 1 || lineCount < 1) {
        editorActiveLineBand.classList.add('hidden');
        return;
    }
    const sL = Math.max(1, Math.min(editorHighlightRange.startLine, lineCount));
    const eL = Math.max(sL, Math.min(editorHighlightRange.endLine || sL, lineCount));
    const cs = window.getComputedStyle(previewCodeEditor);
    const lh = parseFloat(cs.lineHeight) || 20.4;
    const padTop = parseFloat(cs.paddingTop) || 12;
    editorActiveLineBand.style.top = `${padTop + (sL - 1) * lh}px`;
    editorActiveLineBand.style.height = `${Math.max(1, eL - sL + 1) * lh}px`;
    if (editorHighlightLayer) {
        const w = Math.max(editorHighlightLayer.scrollWidth || 0, editorHighlightLayer.clientWidth || 0);
        editorActiveLineBand.style.width = w > 0 ? `${w}px` : '100%';
    }
    editorActiveLineBand.classList.remove('hidden');
}

function scrollEditorToLineRange(startLine, endLine, colOneBased = 1) {
    if (!previewCodeEditor || !startLine || startLine < 1) return;
    const val = previewCodeEditor.value || '';
    const lines = val.split('\n');
    const total = Math.max(1, lines.length);
    const sL = Math.max(1, Math.min(startLine, total));
    const eL = Math.max(sL, Math.min(endLine || sL, total));

    // Place textarea caret at requested (line, col) without obscuring syntax colors
    let charOffset = 0;
    for (let i = 0; i < sL - 1 && i < lines.length; i++) {
        charOffset += lines[i].length + 1;
    }
    const targetLineLen = (lines[sL - 1] || '').length;
    const colOffset = Math.max(0, Math.min((colOneBased || 1) - 1, targetLineLen));
    const finalCaret = charOffset + colOffset;
    try {
        previewCodeEditor.setSelectionRange(finalCaret, finalCaret);
    } catch (_) {}

    const cs = window.getComputedStyle(previewCodeEditor);
    const lh = parseFloat(cs.lineHeight) || 20.4;
    const padTop = parseFloat(cs.paddingTop) || 12;
    const rangeHeight = Math.max(1, eL - sL + 1) * lh;
    const viewportH = previewCodeEditor.clientHeight || 420;
    const leadOffset = Math.max(36, Math.min(140, (viewportH - Math.min(rangeHeight, viewportH * 0.65)) * 0.28));
    const targetTop = Math.max(0, padTop + (sL - 1) * lh - leadOffset);

    previewCodeEditor.scrollTop = targetTop;
    previewCodeEditor.scrollLeft = 0;
    if (editorLineNumbers) editorLineNumbers.scrollTop = previewCodeEditor.scrollTop;
    if (editorHighlightLayer) {
        editorHighlightLayer.scrollTop = previewCodeEditor.scrollTop;
        editorHighlightLayer.scrollLeft = 0;
    }
    syncEditorHighlightBand(total);
}

function jumpToEditorLine(line, col = 1) {
    if (!line || line < 1) return;
    if (!isPreviewOpen) openPreviewPanel();
    if (previewCodeEditor && !previewCodeEditor.value && currentHtmlCode) {
        previewCodeEditor.value = currentHtmlCode;
    }
    switchPreviewTab('tab-code');
    if (!previewCodeEditor) return;

    const total = Math.max(1, (previewCodeEditor.value || '').split('\n').length);
    const clampedLine = Math.max(1, Math.min(line, total));
    editorHighlightRange = { startLine: clampedLine, endLine: clampedLine };
    updateEditorLineNumbers();

    const applyJump = () => {
        scrollEditorToLineRange(clampedLine, clampedLine, col || 1);
        previewCodeEditor.focus();
    };
    applyJump();
    requestAnimationFrame(applyJump);
    setTimeout(applyJump, 65);
}

function updateEditorLineNumbers() {
    if (!previewCodeEditor || !editorLineNumbers) return;
    const val = previewCodeEditor.value || '';
    const lines = val.split('\n');
    const lineCount = lines.length;
    if (editorHighlightRange && editorHighlightRange.startLine >= 1) {
        const sL = Math.max(1, Math.min(editorHighlightRange.startLine, lineCount));
        const eL = Math.max(sL, Math.min(editorHighlightRange.endLine || sL, lineCount));
        let htmlNums = '';
        for (let i = 1; i <= lineCount; i++) {
            if (i >= sL && i <= eL) {
                htmlNums += `<span class="ln-active">${i}</span>\n`;
            } else {
                htmlNums += i + '\n';
            }
        }
        editorLineNumbers.innerHTML = htmlNums;
    } else {
        let numbersText = '';
        for (let i = 1; i <= lineCount; i++) {
            numbersText += i + '\n';
        }
        editorLineNumbers.textContent = numbersText;
    }
    if (editorHighlightCode && typeof MoecherSyntax !== 'undefined') {
        if (!val) {
            editorHighlightCode.innerHTML = '';
        } else {
            const edLang = editorActiveLang || MoecherSyntax.detectLang(val) || 'html';
            editorHighlightCode.innerHTML = MoecherSyntax.highlight(val, edLang) + (val.endsWith('\n') ? ' ' : '');
            applyEditorSearchHighlightsToDom();
        }
        if (editorHighlightLayer) {
            editorHighlightLayer.scrollTop = previewCodeEditor.scrollTop;
            editorHighlightLayer.scrollLeft = previewCodeEditor.scrollLeft;
        }
    }
    syncEditorHighlightBand(lineCount);
    if (editorDocSize) {
        editorDocSize.textContent = `${lineCount} lines (${(val.length / 1024).toFixed(1)} KB)`;
    }
}

function runCodeFromEditor() {
    if (!previewCodeEditor) return;
    currentHtmlCode = previewCodeEditor.value;
    const is3d = is3DContent(currentHtmlCode);
    if (is3d && typeof ThreeStudio !== 'undefined') {
        ThreeStudio.loadModelCode(currentHtmlCode);
    }
    renderPreviewIframe(currentHtmlCode);
    if (previewEmptyState) previewEmptyState.classList.add('hidden');
    if (docStatusBadge) {
        docStatusBadge.textContent = 'Active';
        docStatusBadge.classList.remove('modified');
    }
    if (is3d) {
        switchPreviewTab('tab-3d');
    } else {
        switchPreviewTab('tab-preview');
    }
}

function run3DFromEditor() {
    if (!previewCodeEditor) return;
    currentHtmlCode = previewCodeEditor.value;
    if (typeof ThreeStudio !== 'undefined') {
        ThreeStudio.openWithCode(currentHtmlCode);
    }
}

function copyEditorCode() {
    if (!previewCodeEditor) return;
    navigator.clipboard.writeText(previewCodeEditor.value).then(() => {
        alert('Code copied to clipboard!');
    });
}

function clearEditorCode() {
    if (!previewCodeEditor) return;
    editorActiveLang = '';
    editorHighlightRange = null;
    if (editorFileBadge) {
        editorFileBadge.textContent = '';
        editorFileBadge.classList.add('hidden');
    }
    previewCodeEditor.value = '';
    if (editorSearchOpen) computeEditorSearchMatches(false);
    updateEditorLineNumbers();
    currentHtmlCode = '';
    renderPreviewIframe('');
    if (previewEmptyState) previewEmptyState.classList.remove('hidden');
}

function formatEditorCode() {
    if (!previewCodeEditor || !previewCodeEditor.value) return;
    let formatted = '';
    let pad = 0;
    const tokens = previewCodeEditor.value.replace(/>\s*</g, '>\n<').split('\n');
    tokens.forEach(node => {
        let indent = 0;
        if (node.match(/.+<\/\w[^>]*>$/)) {
            indent = 0;
        } else if (node.match(/^<\/\w/)) {
            if (pad > 0) pad -= 1;
        } else if (node.match(/^<\w[^>]*[^\/]>.*$/)) {
            indent = 1;
        }
        let padding = '';
        for (let i = 0; i < pad; i++) padding += '  ';
        formatted += padding + node.trim() + '\n';
        pad += indent;
    });
    previewCodeEditor.value = formatted.trim();
    if (editorSearchOpen) computeEditorSearchMatches(false);
    updateEditorLineNumbers();
}

// Console logs
function setupConsoleListener() {
    window.addEventListener('message', (event) => {
        if (event.data && event.data.type === 'moecher-console-log') {
            addConsoleLog(event.data.level, event.data.message, event.data.timestamp, {
                lineno: event.data.lineno || 0,
                colno: event.data.colno || 0,
                callerLine: event.data.callerLine || 0,
                stack: event.data.stack || ''
            });
        }
    });

    const filterBtns = document.querySelectorAll('.console-filter-btn');
    filterBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            filterBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            activeConsoleFilter = btn.getAttribute('data-filter');
            renderConsoleLogs();
        });
    });
}

function resolveConsoleEntryLocation(entry) {
    if (!entry) return null;
    if (entry.lineno && entry.lineno > 0) {
        return { line: entry.lineno, col: entry.colno || 1 };
    }
    const combined = `${entry.message || ''}\n${entry.stack || ''}`;
    // 0. Exact GLSL offending source line captured from gl.shaderSource (e.g. "| GLSL: outColor = vec4(s * 0.25, 1.0);")
    const exactGlsl = combined.match(/\|\s*GLSL:\s*(.+?)(?:\s*\(line\s+\d+|$)/m);
    if (exactGlsl && exactGlsl[1]) {
        const needle = exactGlsl[1].trim();
        const src = (previewCodeEditor && previewCodeEditor.value) ? previewCodeEditor.value : currentHtmlCode;
        if (needle.length >= 4 && src) {
            const srcLines = src.split('\n');
            for (let li = 0; li < srcLines.length; li++) {
                if (srcLines[li].includes(needle)) {
                    return { line: li + 1, col: Math.max(1, srcLines[li].indexOf(needle) + 1) };
                }
            }
        }
    }
    // 1. Direct (line X:Y) or about:srcdoc:X:Y or <anonymous>:X:Y
    const srcMatch = combined.match(/\(line\s+(\d+)(?::(\d+))?\)/i) ||
                     combined.match(/(?:about:srcdoc|<anonymous>|blob:[^\s)]+):(\d+)(?::(\d+))?/i) ||
                     combined.match(/\bline\s+(\d+)(?:,\s*col(?:umn)?\s+(\d+))?\b/i);
    if (srcMatch) {
        const ln = parseInt(srcMatch[1], 10);
        const cl = srcMatch[2] ? parseInt(srcMatch[2], 10) : 1;
        if (ln > 0) return { line: ln, col: cl };
    }

    // 2. WebGL GLSL shader compile error: ERROR: 0:17: 'token' : ...
    const glslMatch = combined.match(/ERROR:\s*\d+:(\d+):\s*(?:'([^']+)')?/i);
    if (glslMatch) {
        const shaderLine = parseInt(glslMatch[1], 10);
        const errToken = (glslMatch[2] || '').trim();
        const src = (previewCodeEditor && previewCodeEditor.value) ? previewCodeEditor.value : currentHtmlCode;
        if (shaderLine > 0 && src) {
            const srcLines = src.split('\n');
            // Collect header template line counts (e.g. const FS_HEAD = `#version 300 es ...`;)
            const headerCounts = {};
            const headerRe = /(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*`(#version[\s\S]*?)`/g;
            let hm;
            while ((hm = headerRe.exec(src)) !== null) {
                headerCounts[hm[1]] = hm[2].split('\n').length - 1;
            }
            // Scan template literals containing GLSL keywords
            const tplRe = /(?:([A-Za-z_$][\w$]*)\s*\+\s*)?`([\s\S]*?)`/g;
            let tm;
            let bestLine = 0;
            while ((tm = tplRe.exec(src)) !== null) {
                const body = tm[2];
                if (!/(?:#version|precision\s+\w+\s+float|void\s+main\s*\(|fragColor|gl_FragColor|gl_Position)/.test(body)) continue;
                const prefixVar = tm[1] || '';
                const tplStartLine = src.substring(0, tm.index + (tm[0].indexOf('`'))).split('\n').length;
                const bodyLineCount = body.split('\n').length;
                const headerOffset = (prefixVar && headerCounts[prefixVar] !== undefined) ? headerCounts[prefixVar] : 0;
                const relLine = shaderLine - headerOffset;
                if (relLine >= 1 && relLine <= bodyLineCount) {
                    const candidate = tplStartLine + relLine - 1;
                    const candidateText = srcLines[candidate - 1] || '';
                    if (!bestLine) bestLine = candidate;
                    if (errToken) {
                        if (errToken === 'constructor' && /\b(?:vec[234]|ivec[234]|mat[234])\s*\(/.test(candidateText)) {
                            return { line: candidate, col: 1 };
                        }
                        if (candidateText.includes(errToken)) {
                            return { line: candidate, col: Math.max(1, candidateText.indexOf(errToken) + 1) };
                        }
                    }
                }
            }
            if (bestLine > 0) return { line: bestLine, col: 1 };
        }
    }
    return null;
}

function addConsoleLog(level, message, timestamp, meta = null) {
    const entry = {
        level,
        message,
        timestamp,
        lineno: (meta && meta.lineno) ? meta.lineno : 0,
        colno: (meta && meta.colno) ? meta.colno : 0,
        callerLine: (meta && meta.callerLine) ? meta.callerLine : 0,
        stack: (meta && meta.stack) ? meta.stack : ''
    };
    consoleLogs.push(entry);
    updateConsoleBadges();
    renderConsoleLogs();
}

function clearConsoleLogs() {
    consoleLogs = [];
    updateConsoleBadges();
    renderConsoleLogs();
}

function updateConsoleBadges() {
    const errorEntries = consoleLogs.filter(l => l.level === 'error');
    const errors = errorEntries.length;
    const warns = consoleLogs.filter(l => l.level === 'warn').length;
    const logs = consoleLogs.filter(l => l.level === 'log' || l.level === 'info').length;

    if (badgeErrCount) badgeErrCount.textContent = errors;
    if (badgeWarnCount) badgeWarnCount.textContent = warns;
    if (badgeLogCount) badgeLogCount.textContent = logs;

    if (consoleErrorBadge) {
        if (errors > 0) {
            consoleErrorBadge.style.display = 'inline-block';
            consoleErrorBadge.textContent = errors;
        } else {
            consoleErrorBadge.style.display = 'none';
        }
    }

    if (btnConsoleFixError) {
        btnConsoleFixError.classList.toggle('hidden', errors === 0);
        if (consoleFixBtnLabel) {
            consoleFixBtnLabel.textContent = errors > 1 ? `Fix ${errors} Errors` : 'Fix Error';
        }
    }

    if (previewErrorQuickbar) {
        previewErrorQuickbar.classList.toggle('hidden', errors === 0);
        if (errors > 0 && previewErrJumpLabel) {
            const firstLoc = resolveConsoleEntryLocation(errorEntries[0]);
            const locSuffix = firstLoc ? ` · L${firstLoc.line}` : '';
            previewErrJumpLabel.textContent = `${errors} ${errors === 1 ? 'Error' : 'Errors'}${locSuffix}`;
        }
    }
}

function jumpToFirstConsoleError() {
    const errorEntries = consoleLogs.filter(l => l.level === 'error');
    for (let i = 0; i < errorEntries.length; i++) {
        const loc = resolveConsoleEntryLocation(errorEntries[i]);
        if (loc && loc.line > 0) {
            jumpToEditorLine(loc.line, loc.col || 1);
            return;
        }
    }
    switchPreviewTab('tab-console');
}

function fixConsoleErrorWithMinnie(specificEntry = null) {
    if (isGenerating) {
        alert('Minnie is currently generating. Wait for the response to complete (or stop it) before sending a fix request.');
        return;
    }
    const rawTargets = specificEntry ? [specificEntry] : consoleLogs.filter(l => l.level === 'error');
    if (!rawTargets || rawTargets.length === 0) return;

    // Deduplicate identical error messages and cap at 5
    const seen = new Set();
    const targets = [];
    for (const item of rawTargets) {
        const key = (item.message || '').trim();
        if (!key || seen.has(key)) continue;
        seen.add(key);
        targets.push(item);
        if (targets.length >= 5) break;
    }
    if (targets.length === 0) return;

    const src = (previewCodeEditor && previewCodeEditor.value) ? previewCodeEditor.value : currentHtmlCode;
    const srcLines = src ? src.split('\n') : [];

    const errorBlocks = targets.map((err, idx) => {
        const loc = resolveConsoleEntryLocation(err);
        let block = `${idx + 1}. \`${(err.message || '').trim()}\``;
        if (loc && loc.line >= 1 && loc.line <= srcLines.length) {
            const fromL = Math.max(1, loc.line - 3);
            const toL = Math.min(srcLines.length, loc.line + 3);
            const snippet = [];
            for (let ln = fromL; ln <= toL; ln++) {
                const marker = ln === loc.line ? '>>' : '  ';
                snippet.push(`${marker} ${String(ln).padStart(4, ' ')} | ${srcLines[ln - 1]}`);
            }
            block += `\n   Source context around line ${loc.line}:\n\`\`\`\n${snippet.join('\n')}\n\`\`\``;
        }
        return block;
    });

    const activeToolNames = (typeof getActiveToolsPayload === 'function') ? getActiveToolsPayload() : [];
    const isAgenticEdit = (typeof currentOperationalMode !== 'undefined' && currentOperationalMode === 'agentic') &&
                          !window.serverToolsDisabled &&
                          (activeToolNames.includes('edit_file') || activeToolNames.includes('write_file'));
    let fileLabel = (editorFileBadge && !editorFileBadge.classList.contains('hidden') && editorFileBadge.textContent.trim())
        ? editorFileBadge.textContent.split('·')[0].trim()
        : '';
    if (!fileLabel && isAgenticEdit && Array.isArray(chatHistory)) {
        for (let hi = chatHistory.length - 1; hi >= 0 && !fileLabel; hi--) {
            const tcs = chatHistory[hi] && chatHistory[hi].tool_calls;
            if (!Array.isArray(tcs)) continue;
            for (let ti = tcs.length - 1; ti >= 0; ti--) {
                const fn = tcs[ti].function || tcs[ti];
                if (!fn || !['write_file', 'edit_file', 'read_file'].includes(fn.name)) continue;
                try {
                    const a = typeof fn.arguments === 'string' ? JSON.parse(fn.arguments) : (fn.arguments || {});
                    if (a && typeof a.path === 'string' && /\.html?$/i.test(a.path.trim())) {
                        fileLabel = a.path.trim();
                        break;
                    }
                } catch (_) {}
            }
        }
    }
    const hasWorkspaceFile = !!(isAgenticEdit && fileLabel);

    const needsFullSourceContext = !hasWorkspaceFile && (!Array.isArray(chatHistory) || chatHistory.length === 0) && src && src.trim().length > 0;
    const fullSourceAppendix = needsFullSourceContext ? `\n\nCurrent HTML source:\n\`\`\`html\n${src}\n\`\`\`` : '';

    const instruction = hasWorkspaceFile
        ? `Fix the following console/runtime error(s) in \`${fileLabel}\` using \`edit_file\` (or \`write_file\` if cleaning up duplicate functions) without breaking any existing functionality:\n\n${errorBlocks.join('\n\n')}`
        : `Fix the following browser console error(s) in the HTML preview at the exact line(s) shown below. Keep all existing features, shaders, physics, and UI controls intact, and return the complete corrected HTML document:\n\n${errorBlocks.join('\n\n')}${fullSourceAppendix}`;

    if (chatInput) {
        chatInput.value = instruction;
        chatInput.dispatchEvent(new Event('input', { bubbles: true }));
        sendMessage();
    }
}

function formatConsoleMessageHtml(rawMessage, resolvedLoc) {
    const safe = escapeHtml(rawMessage || '');
    if (!resolvedLoc || !resolvedLoc.line) return safe;
    // Highlight location references inside the message text as clickable inline chips
    return safe.replace(
        /(\(line\s+\d+(?::\d+)?\)|(?:about:srcdoc|&lt;anonymous&gt;|blob:[^\s)]+):\d+(?::\d+)?|ERROR:\s*\d+:\d+:)/gi,
        '<span class="console-inline-loc" title="Click to open in Code Editor">$1</span>'
    );
}

function renderConsoleLogs() {
    if (!consoleOutput) return;

    const filtered = consoleLogs.filter(entry => {
        if (activeConsoleFilter === 'all') return true;
        if (activeConsoleFilter === 'error') return entry.level === 'error';
        if (activeConsoleFilter === 'warn') return entry.level === 'warn';
        if (activeConsoleFilter === 'log') return entry.level === 'log' || entry.level === 'info';
        return true;
    });

    if (filtered.length === 0) {
        consoleOutput.innerHTML = '<div class="console-empty">No log messages found.</div>';
        return;
    }

    consoleOutput.innerHTML = '';
    filtered.forEach(entry => {
        const loc = resolveConsoleEntryLocation(entry);
        const row = document.createElement('div');
        row.className = `console-entry ${entry.level}` + (loc ? ' clickable-loc' : '');
        if (loc) {
            row.title = `Click to open Line ${loc.line}${loc.col > 1 ? ':' + loc.col : ''} in Code Editor`;
        }

        const timeSpan = document.createElement('span');
        timeSpan.className = 'console-time';
        timeSpan.textContent = entry.timestamp || '';

        const msgSpan = document.createElement('span');
        msgSpan.className = 'console-msg';
        msgSpan.innerHTML = formatConsoleMessageHtml(entry.message, loc);

        row.appendChild(timeSpan);
        row.appendChild(msgSpan);

        if (loc || entry.level === 'error') {
            const actionsWrap = document.createElement('span');
            actionsWrap.className = 'console-entry-actions';

            if (loc) {
                const jumpBtn = document.createElement('button');
                jumpBtn.type = 'button';
                jumpBtn.className = 'console-jump-btn';
                jumpBtn.title = `Open Line ${loc.line} in Code Editor`;
                jumpBtn.innerHTML = `<span class="material-symbols-outlined">code</span><span>L${loc.line}</span>`;
                jumpBtn.addEventListener('click', (ev) => {
                    ev.stopPropagation();
                    jumpToEditorLine(loc.line, loc.col || 1);
                });
                actionsWrap.appendChild(jumpBtn);
            }

            if (entry.level === 'error') {
                const fixBtn = document.createElement('button');
                fixBtn.type = 'button';
                fixBtn.className = 'console-row-fix-btn';
                fixBtn.title = 'Ask Minnie to fix this error';
                fixBtn.innerHTML = `<span class="material-symbols-outlined">build</span><span>Fix</span>`;
                fixBtn.addEventListener('click', (ev) => {
                    ev.stopPropagation();
                    fixConsoleErrorWithMinnie(entry);
                });
                actionsWrap.appendChild(fixBtn);
            }

            row.appendChild(actionsWrap);
        }

        if (loc) {
            row.addEventListener('click', () => {
                const sel = window.getSelection ? window.getSelection() : null;
                if (sel && !sel.isCollapsed && String(sel.toString()).trim().length > 0) return;
                jumpToEditorLine(loc.line, loc.col || 1);
            });
        }

        consoleOutput.appendChild(row);
    });

    consoleOutput.scrollTop = consoleOutput.scrollHeight;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Sample Demo HTML
function loadSampleHtml() {
    const sampleHtml = `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Interactive Particle Network</title>
    <style>
        body {
            margin: 0;
            padding: 0;
            overflow: hidden;
            background: radial-gradient(circle at center, #1b2735 0%, #090a0f 100%);
            font-family: system-ui, -apple-system, sans-serif;
            color: #ffffff;
            display: flex;
            align-items: center;
            justify-content: center;
            height: 100vh;
        }
        canvas {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
        }
        .hud {
            position: relative;
            z-index: 10;
            text-align: center;
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(16px);
            padding: 24px 36px;
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: 0 20px 50px rgba(0,0,0,0.5);
            user-select: none;
        }
        h1 {
            margin: 0 0 8px;
            font-size: 24px;
            background: linear-gradient(135deg, #60a5fa, #c084fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        p {
            margin: 0 0 16px;
            color: #94a3b8;
            font-size: 14px;
        }
        .btn {
            background: linear-gradient(135deg, #3b82f6, #8b5cf6);
            border: none;
            color: white;
            padding: 10px 20px;
            border-radius: 12px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        .btn:hover {
            transform: scale(1.05);
            box-shadow: 0 0 20px rgba(139, 92, 246, 0.5);
        }
    </style>
</head>
<body>
    <canvas id="canvas"></canvas>
    <div class="hud">
        <h1>Moecher Live HTML Demo</h1>
        <p>Move your mouse or touch the canvas to interact with particles.</p>
        <button class="btn" onclick="burst()">Spawn Shockwave</button>
    </div>

    <script>
        const canvas = document.getElementById('canvas');
        const ctx = canvas.getContext('2d');
        let width = canvas.width = window.innerWidth;
        let height = canvas.height = window.innerHeight;

        window.addEventListener('resize', () => {
            width = canvas.width = window.innerWidth;
            height = canvas.height = window.innerHeight;
        });

        console.log("Interactive Particle Demo loaded successfully! Canvas dimensions:", width, height);

        const particles = [];
        const particleCount = 70;
        const mouse = { x: width/2, y: height/2, radius: 120 };

        window.addEventListener('mousemove', (e) => {
            mouse.x = e.clientX;
            mouse.y = e.clientY;
        });

        for (let i = 0; i < particleCount; i++) {
            particles.push({
                x: Math.random() * width,
                y: Math.random() * height,
                vx: (Math.random() - 0.5) * 1.5,
                vy: (Math.random() - 0.5) * 1.5,
                size: Math.random() * 3 + 1,
                color: 'hsl(' + (Math.random() * 60 + 200) + ', 80%, 70%)'
            });
        }

        function burst() {
            console.log("Shockwave triggered!");
            particles.forEach(p => {
                const dx = p.x - width/2;
                const dy = p.y - height/2;
                const dist = Math.hypot(dx, dy) || 1;
                p.vx += (dx / dist) * 10;
                p.vy += (dy / dist) * 10;
            });
        }

        function animate() {
            ctx.clearRect(0, 0, width, height);

            for (let i = 0; i < particles.length; i++) {
                const p = particles[i];
                p.x += p.vx;
                p.y += p.vy;
                p.vx *= 0.98;
                p.vy *= 0.98;

                if (p.x < 0 || p.x > width) p.vx *= -1;
                if (p.y < 0 || p.y > height) p.vy *= -1;

                // Mouse repel
                const dx = p.x - mouse.x;
                const dy = p.y - mouse.y;
                const dist = Math.hypot(dx, dy);
                if (dist < mouse.radius) {
                    const force = (mouse.radius - dist) / mouse.radius;
                    p.vx += (dx / dist) * force * 1.5;
                    p.vy += (dy / dist) * force * 1.5;
                }

                ctx.beginPath();
                ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
                ctx.fillStyle = p.color;
                ctx.fill();

                // Connect nearby particles
                for (let j = i + 1; j < particles.length; j++) {
                    const p2 = particles[j];
                    const dist2 = Math.hypot(p.x - p2.x, p.y - p2.y);
                    if (dist2 < 100) {
                        ctx.beginPath();
                        ctx.strokeStyle = 'rgba(148, 163, 184, ' + (1 - dist2 / 100) * 0.25 + ')';
                        ctx.lineWidth = 1;
                        ctx.moveTo(p.x, p.y);
                        ctx.lineTo(p2.x, p2.y);
                        ctx.stroke();
                    }
                }
            }
            requestAnimationFrame(animate);
        }
        animate();
    <\/script>
</body>
</html>`;

    loadHtmlIntoPreview(sampleHtml);
}

// Comprehensive HTML Detection
function isHtmlContent(codeContent, lang = '') {
    if (!codeContent || typeof codeContent !== 'string') return false;
    const l = (lang || '').toLowerCase().trim();
    const htmlLangs = ['html', 'htm', 'xml', 'svg', 'xhtml', 'markup', 'web', 'php', 'vue', 'svelte', 'jsx', 'tsx', 'blade'];
    if (htmlLangs.includes(l)) return true;

    const trimmed = codeContent.trim();
    if (/<!doctype\s+html/i.test(trimmed)) return true;
    if (/<html[\s>]/i.test(trimmed)) return true;
    if (/<head[\s>]/i.test(trimmed) && /<\/head>/i.test(trimmed)) return true;
    if (/<body[\s>]/i.test(trimmed) && /<\/body>/i.test(trimmed)) return true;
    if (/<script[\s>]/i.test(trimmed) && /<\/script>/i.test(trimmed)) return true;
    if (/<style[\s>]/i.test(trimmed) && /<\/style>/i.test(trimmed)) return true;
    if (/<svg[\s>]/i.test(trimmed) && /<\/svg>/i.test(trimmed)) return true;

    // Detect common HTML structure tags (open + close or multiple tags)
    const tagMatches = trimmed.match(/<\/?([a-zA-Z][a-zA-Z0-9-]*)\b[^>]*>/g);
    if (tagMatches && tagMatches.length >= 2) {
        const commonHtmlTags = [
            'div', 'span', 'p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
            'ul', 'ol', 'li', 'table', 'tr', 'td', 'th', 'thead', 'tbody',
            'button', 'input', 'form', 'label', 'select', 'option', 'textarea',
            'canvas', 'section', 'article', 'nav', 'header', 'footer', 'main',
            'aside', 'iframe', 'video', 'audio', 'img', 'a', 'link', 'meta',
            'details', 'summary', 'style', 'script', 'style'
        ];
        return commonHtmlTags.some(tag =>
            new RegExp(`<${tag}[\\s>]`, 'i').test(trimmed) ||
            new RegExp(`</${tag}>`, 'i').test(trimmed)
        );
    }

    return false;
}

function isFullHtmlDocument(text) {
    if (!text || typeof text !== 'string') return false;
    const trimmed = text.trim();
    if (trimmed.includes('tool-activity-block') || trimmed.includes('<tool_response>') || trimmed.includes('tool-activity-card')) return false;
    return (/^<!doctype\s+html/i.test(trimmed) || /^<html[\s>]/i.test(trimmed) || /<!doctype\s+html[\s\S]*<\/html>/i.test(trimmed) || /<html[\s\S]*<\/html>/i.test(trimmed));
}

function createYouTubePlayerHtml(videoId, title = 'YouTube Video') {
    return `<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>${escapeHtml(title)}</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; margin: 0; padding: 20px; background: #0f0f0f; color: #f1f1f1; line-height: 1.5; }
    .yt-container { max-width: 900px; margin: 0 auto; }
    .video-wrapper { position: relative; padding-bottom: 56.25%; height: 0; overflow: hidden; border-radius: 12px; box-shadow: 0 8px 32px rgba(0,0,0,0.7); background: #000; margin-bottom: 18px; border: 1px solid rgba(255,255,255,0.12); }
    .video-wrapper iframe, .video-wrapper #player { position: absolute; top: 0; left: 0; width: 100%; height: 100%; border: none; }
    .video-title { font-size: 1.35rem; font-weight: 600; margin-bottom: 8px; color: #ffffff; }
    .video-actions a { display: inline-flex; align-items: center; gap: 6px; color: #fff; background: rgba(255,255,255,0.12); padding: 6px 14px; border-radius: 18px; text-decoration: none; font-size: 0.85rem; }
  </style>
</head>
<body>
  <div class="yt-container">
    <div class="video-wrapper">
      <iframe id="player" src="https://www.youtube-nocookie.com/embed/${videoId}?autoplay=1&enablejsapi=1&rel=0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen style="position:absolute;top:0;left:0;width:100%;height:100%;border:none;"></iframe>
    </div>
    <div class="video-title">${escapeHtml(title)}</div>
    <div class="video-actions">
      <a href="https://www.youtube.com/watch?v=${videoId}" target="_blank">Watch on YouTube &#x2197;</a>
    </div>
  </div>
  <script src="https://www.youtube.com/iframe_api"></script>
  <script>
    var player;
    function onYouTubeIframeAPIReady() {
      try {
        player = new YT.Player('player', {
          events: {
            'onReady': function(e) {
              try {
                e.target.unMute();
                e.target.setVolume(100);
                e.target.playVideo();
              } catch(err) {}
            }
          }
        });
      } catch(e) {}
    }
  </script>
</body>
</html>`;
}

// Zero-dependency single-pass lexical syntax highlighter (Chat Code Blocks, Tool Previews & Code Editor)
const MoecherSyntax = (function() {
    const CLIKE_KEYWORDS = new Set([
        'abstract', 'as', 'async', 'await', 'break', 'case', 'catch', 'class', 'const', 'constexpr',
        'continue', 'debugger', 'default', 'defer', 'delete', 'do', 'dyn', 'else', 'enum', 'export',
        'extends', 'extern', 'fallthrough', 'final', 'finally', 'fn', 'for', 'friend', 'from', 'func',
        'function', 'go', 'goto', 'if', 'impl', 'implements', 'import', 'in', 'inline', 'instanceof',
        'interface', 'internal', 'let', 'loop', 'match', 'mod', 'move', 'mut', 'namespace', 'native',
        'new', 'noexcept', 'of', 'operator', 'override', 'package', 'private', 'protected', 'pub',
        'public', 'readonly', 'record', 'ref', 'register', 'return', 'sealed', 'select', 'self',
        'sizeof', 'static', 'static_cast', 'reinterpret_cast', 'const_cast', 'dynamic_cast', 'struct',
        'super', 'switch', 'synchronized', 'template', 'this', 'throw', 'throws', 'trait', 'transient',
        'try', 'type', 'typedef', 'typeof', 'typename', 'unsafe', 'use', 'using', 'val', 'var',
        'virtual', 'volatile', 'where', 'while', 'yield', '__global__', '__device__', '__host__', '__shared__'
    ]);
    const CLIKE_LITERALS = new Set([
        'true', 'false', 'null', 'undefined', 'nullptr', 'nil', 'NaN', 'Infinity', 'None', 'True', 'False'
    ]);
    const CLIKE_TYPES = new Set([
        'int', 'long', 'double', 'float', 'bool', 'boolean', 'char', 'void', 'byte', 'short', 'auto',
        'size_t', 'ssize_t', 'ptrdiff_t', 'intptr_t', 'uintptr_t', 'uint8_t', 'uint16_t', 'uint32_t',
        'uint64_t', 'int8_t', 'int16_t', 'int32_t', 'int64_t', 'u8', 'u16', 'u32', 'u64', 'u128', 'usize',
        'i8', 'i16', 'i32', 'i64', 'i128', 'isize', 'f16', 'f32', 'f64', 'str', 'string', 'String',
        'Object', 'Number', 'Boolean', 'Symbol', 'BigInt', 'Map', 'Set', 'List', 'Array', 'Optional',
        'Promise', 'Error', 'Exception', 'RuntimeException', 'Result', 'Option', 'Vec', 'Box', 'Arc',
        'Rc', 'Mutex', 'any', 'unknown', 'never', 'std', 'cudaError_t', 'cudaStream_t', 'half', '__nv_bfloat16'
    ]);
    const HASH_KEYWORDS = new Set([
        'and', 'as', 'assert', 'async', 'await', 'begin', 'break', 'case', 'class', 'continue', 'def',
        'del', 'do', 'done', 'elif', 'else', 'elsif', 'end', 'ensure', 'except', 'export', 'fi',
        'finally', 'for', 'from', 'function', 'global', 'if', 'import', 'in', 'is', 'lambda', 'local',
        'match', 'module', 'next', 'nonlocal', 'not', 'or', 'pass', 'raise', 'redo', 'rescue', 'retry',
        'return', 'select', 'then', 'try', 'unless', 'until', 'when', 'while', 'with', 'yield',
        'FROM', 'RUN', 'CMD', 'ENTRYPOINT', 'COPY', 'ADD', 'ENV', 'ARG', 'WORKDIR', 'EXPOSE', 'USER', 'VOLUME'
    ]);
    const HASH_TYPES = new Set([
        'int', 'float', 'str', 'bool', 'bytes', 'list', 'dict', 'set', 'tuple', 'object', 'type',
        'Any', 'Dict', 'List', 'Optional', 'Set', 'Tuple', 'Union', 'Callable', 'Path', 'Exception'
    ]);
    const SQL_KEYWORDS = new Set([
        'SELECT', 'FROM', 'WHERE', 'INSERT', 'INTO', 'VALUES', 'UPDATE', 'SET', 'DELETE', 'CREATE',
        'ALTER', 'DROP', 'TABLE', 'INDEX', 'VIEW', 'DATABASE', 'SCHEMA', 'JOIN', 'INNER', 'LEFT',
        'RIGHT', 'FULL', 'OUTER', 'CROSS', 'ON', 'AS', 'AND', 'OR', 'NOT', 'IN', 'IS', 'NULL', 'LIKE',
        'ILIKE', 'BETWEEN', 'EXISTS', 'CASE', 'WHEN', 'THEN', 'ELSE', 'END', 'GROUP', 'BY', 'ORDER',
        'ASC', 'DESC', 'HAVING', 'LIMIT', 'OFFSET', 'UNION', 'ALL', 'DISTINCT', 'PRIMARY', 'KEY',
        'FOREIGN', 'REFERENCES', 'DEFAULT', 'CONSTRAINT', 'UNIQUE', 'CHECK', 'BEGIN', 'COMMIT',
        'ROLLBACK', 'TRANSACTION', 'WITH', 'RETURNING', 'GRANT', 'REVOKE', 'COUNT', 'SUM', 'AVG', 'MIN', 'MAX'
    ]);

    function span(cls, raw) {
        return `<span class="${cls}">${escapeHtml(raw)}</span>`;
    }

    function replaceWithEscape(str, regex, fn) {
        let out = '';
        let lastIdx = 0;
        regex.lastIndex = 0;
        let m;
        while ((m = regex.exec(str)) !== null) {
            if (m.index > lastIdx) {
                out += escapeHtml(str.slice(lastIdx, m.index));
            }
            out += fn(m, str);
            lastIdx = regex.lastIndex;
            if (m[0].length === 0) {
                regex.lastIndex++;
            }
        }
        if (lastIdx < str.length) {
            out += escapeHtml(str.slice(lastIdx));
        }
        return out;
    }

    function normalizeLang(rawLang) {
        const l = String(rawLang || '').trim().toLowerCase();
        if (!l) return '';
        if (/^(?:js|javascript|mjs|cjs|jsx|ts|typescript|tsx|java|c|cpp|c\+\+|cc|cxx|h|hpp|cu|cuda|cs|csharp|c#|go|golang|rs|rust|kt|kotlin|swift|scala|groovy|gradle|php|dart|proto|solidity)$/.test(l)) {
            return 'clike';
        }
        if (/^(?:py|python|rb|ruby|sh|bash|zsh|shell|console|ps1|powershell|pwsh|r|perl|dockerfile|docker|makefile|cmake|toml|ini|conf|env|nginx)$/.test(l)) {
            return 'hash';
        }
        if (/^(?:yaml|yml)$/.test(l)) return 'yaml';
        if (/^(?:json|jsonc|jsonl)$/.test(l)) return 'json';
        if (/^(?:html|htm|xml|svg|vue|svelte|xhtml|jsp|pom)$/.test(l)) return 'html';
        if (/^(?:css|scss|less)$/.test(l)) return 'css';
        if (/^(?:sql|mysql|pgsql|postgres|sqlite|plsql)$/.test(l)) return 'sql';
        if (/^(?:diff|patch)$/.test(l)) return 'diff';
        if (/^(?:md|markdown|txt|text|plaintext)$/.test(l)) return 'plain';
        return '';
    }

    function detectLang(code) {
        if (!code || typeof code !== 'string') return '';
        const sample = code.slice(0, 2400).replace(/^\s*\d+:\s/gm, '');
        if (/^(?:diff --git |---\s+\S|\+\+\+\s+\S|@@\s+-\d+|commit [0-9a-f]{12,40}\b)/m.test(sample)) return 'diff';
        if (/^\s*(?:<!DOCTYPE\s+html|<\?xml|<(?:html|head|body|div|section|script|style|svg|template|table|form|main|header|nav|project|beans|configuration)\b)/i.test(sample)) return 'html';
        if (/^\s*[\[{][\s\S]*?"[^"\r\n]+"\s*:/.test(sample)) return 'json';
        if (/^(?:apiVersion|kind|metadata|spec|services|version|jobs|steps|replicaCount|image|ingress):\s/m.test(sample)) return 'yaml';
        if (/\b(?:SELECT\s+[\w*]|INSERT\s+INTO|UPDATE\s+\w+\s+SET|CREATE\s+TABLE|ALTER\s+TABLE)\b/i.test(sample)) return 'sql';
        if (/\b(?:def\s+\w+\s*\(|elif\s+|from\s+[\w.]+\s+import\s+|import\s+(?:os|sys|re|json|typing|pathlib|torch|numpy|pytest))\b/.test(sample)) return 'hash';
        if (/^\s*(?:#!\/bin\/(?:ba|z)?sh|apt-get\b|curl\s+-|docker\s+(?:run|build)|kubectl\s+)/m.test(sample)) return 'hash';
        if (/^\s*[.#@]?[a-zA-Z_-][\w-]*\s*\{[^}]*\b(?:color|background|display|margin|padding|border|font-size|width|height)\s*:/m.test(sample)) return 'css';
        if (/[{};]|\b(?:public|private|protected|class|function|const|let|var|import|package|return|void|int|struct|fn|func)\b/.test(sample)) return 'clike';
        if (/^[ \t-]*[A-Za-z0-9_.-]+:\s+\S/m.test(sample)) return 'yaml';
        return 'clike';
    }

    function highlightDiff(code) {
        return code.split('\n').map(line => {
            if (/^(?:diff --git |index [0-9a-f]+\.\.|---\s|\+\+\+\s|commit [0-9a-f]{7,40}|Author:|Date:)/.test(line)) {
                return span('tok-meta', line);
            }
            if (/^@@\s.*@@/.test(line)) {
                return span('tok-kw', line);
            }
            if (line.startsWith('+') && !line.startsWith('+++')) {
                return span('tok-add', line);
            }
            if (line.startsWith('-') && !line.startsWith('---')) {
                return span('tok-del', line);
            }
            return escapeHtml(line);
        }).join('\n');
    }

    function highlightJson(code) {
        const re = /(^\s*\d+:\s)|(\/\/[^\r\n]*|\/\*[\s\S]*?(?:\*\/|$))|("(?:\\.|[^"\\\r\n])*")(\s*:)?|\b(true|false|null)\b|(-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)/gm;
        return replaceWithEscape(code, re, (m) => {
            if (m[1]) return span('tok-ln', m[1]);
            if (m[2]) return span('tok-cmt', m[2]);
            if (m[3]) {
                if (m[4]) return span('tok-attr', m[3]) + escapeHtml(m[4]);
                return span('tok-str', m[3]);
            }
            if (m[5]) return span('tok-kw', m[5]);
            if (m[6]) return span('tok-num', m[6]);
            return escapeHtml(m[0]);
        });
    }

    function highlightYaml(code) {
        const re = /(^\s*\d+:\s)|(#[^\r\n]*)|("(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*')|(^[ \t-]*[A-Za-z0-9_./-]+)(?=\s*:)|\b(true|false|null|yes|no|on|off)\b|(-?\b\d+(?:\.\d+)?\b)/gim;
        return replaceWithEscape(code, re, (m) => {
            if (m[1]) return span('tok-ln', m[1]);
            if (m[2]) return span('tok-cmt', m[2]);
            if (m[3]) return span('tok-str', m[3]);
            if (m[4]) {
                const dashMatch = /^([ \t-]*)([\s\S]*)$/.exec(m[4]);
                if (dashMatch) return escapeHtml(dashMatch[1]) + span('tok-attr', dashMatch[2]);
                return span('tok-attr', m[4]);
            }
            if (m[5]) return span('tok-kw', m[5]);
            if (m[6]) return span('tok-num', m[6]);
            return escapeHtml(m[0]);
        });
    }

    function highlightCss(code) {
        const re = /(^\s*\d+:\s)|(\/\*[\s\S]*?(?:\*\/|$))|("(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*')|(@[a-zA-Z_-][\w-]*)|(\b[a-zA-Z-]+)(?=\s*:)|(#[0-9a-fA-F]{3,8}\b|-?\b\d+(?:\.\d+)?(?:px|rem|em|vh|vw|%|s|ms|deg|fr)?\b)|(!important\b)/gm;
        return replaceWithEscape(code, re, (m) => {
            if (m[1]) return span('tok-ln', m[1]);
            if (m[2]) return span('tok-cmt', m[2]);
            if (m[3]) return span('tok-str', m[3]);
            if (m[4]) return span('tok-kw', m[4]);
            if (m[5]) return span('tok-attr', m[5]);
            if (m[6]) return span('tok-num', m[6]);
            if (m[7]) return span('tok-kw', m[7]);
            return escapeHtml(m[0]);
        });
    }

    function highlightClike(code) {
        const re = /(^\s*\d+:\s)|(\/\*[\s\S]*?(?:\*\/|$)|\/\/[^\r\n]*)|(`(?:\\[\s\S]|[^\\`])*`|"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*')|(^\s*#\s*[a-zA-Z_]\w*|@[a-zA-Z_][\w.]*)|\b(0[xX][0-9a-fA-F_]+|0[bB][01_]+|\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?[fFdDlLuU]*)\b|\b([A-Za-z_$][\w$]*)\b/gm;
        return replaceWithEscape(code, re, (m, src) => {
            if (m[1]) return span('tok-ln', m[1]);
            if (m[2]) return span('tok-cmt', m[2]);
            if (m[3]) return span('tok-str', m[3]);
            if (m[4]) return m[4].trim().startsWith('#') ? span('tok-meta', m[4]) : span('tok-type', m[4]);
            if (m[5]) return span('tok-num', m[5]);
            if (m[6]) {
                const id = m[6];
                if (CLIKE_KEYWORDS.has(id)) return span('tok-kw', id);
                if (CLIKE_LITERALS.has(id)) return span('tok-num', id);
                if (CLIKE_TYPES.has(id)) return span('tok-type', id);
                if (/^[A-Z][A-Z0-9_]{2,}$/.test(id)) return span('tok-num', id);
                if (/^[A-Z][A-Za-z0-9_]*$/.test(id)) return span('tok-type', id);
                const after = src.slice(m.index + m[0].length, m.index + m[0].length + 6);
                if (/^\s*\(/.test(after)) return span('tok-fn', id);
                return escapeHtml(id);
            }
            return escapeHtml(m[0]);
        });
    }

    function highlightHash(code) {
        const re = /(^\s*\d+:\s)|(#[^\r\n]*)|("""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*')|(@[a-zA-Z_][\w.]*|\$\{?[A-Za-z_]\w*\}?)|\b(0[xX][0-9a-fA-F_]+|\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?)\b|\b([A-Za-z_]\w*)\b/gm;
        return replaceWithEscape(code, re, (m, src) => {
            if (m[1]) return span('tok-ln', m[1]);
            if (m[2]) return span('tok-cmt', m[2]);
            if (m[3]) return span('tok-str', m[3]);
            if (m[4]) return m[4].startsWith('@') ? span('tok-type', m[4]) : span('tok-attr', m[4]);
            if (m[5]) return span('tok-num', m[5]);
            if (m[6]) {
                const id = m[6];
                if (HASH_KEYWORDS.has(id)) return span('tok-kw', id);
                if (CLIKE_LITERALS.has(id)) return span('tok-num', id);
                if (HASH_TYPES.has(id) || /^[A-Z][A-Za-z0-9_]*$/.test(id)) return span('tok-type', id);
                const after = src.slice(m.index + m[0].length, m.index + m[0].length + 6);
                if (/^\s*\(/.test(after)) return span('tok-fn', id);
                return escapeHtml(id);
            }
            return escapeHtml(m[0]);
        });
    }

    function highlightSql(code) {
        const re = /(^\s*\d+:\s)|(--[^\r\n]*|\/\*[\s\S]*?(?:\*\/|$))|('(?:''|\\.|[^'\r\n])*'|"(?:\\.|[^"\r\n])*")|\b(\d+(?:\.\d+)?)\b|\b([A-Za-z_]\w*)\b/gm;
        return replaceWithEscape(code, re, (m, src) => {
            if (m[1]) return span('tok-ln', m[1]);
            if (m[2]) return span('tok-cmt', m[2]);
            if (m[3]) return span('tok-str', m[3]);
            if (m[4]) return span('tok-num', m[4]);
            if (m[5]) {
                const up = m[5].toUpperCase();
                if (SQL_KEYWORDS.has(up)) return span('tok-kw', m[5]);
                const after = src.slice(m.index + m[0].length, m.index + m[0].length + 6);
                if (/^\s*\(/.test(after)) return span('tok-fn', m[5]);
                return escapeHtml(m[5]);
            }
            return escapeHtml(m[0]);
        });
    }

    function highlightHtmlTagAttrs(attrStr) {
        const attrRe = /([a-zA-Z_:][\w:.-]*)(\s*=\s*)("(?:\\.|[^"])*"|'(?:\\.|[^'])*'|[^\s"'=<>`]+)|([a-zA-Z_:][\w:.-]*)|("(?:\\.|[^"])*"|'(?:\\.|[^'])*')/g;
        return replaceWithEscape(attrStr, attrRe, (m) => {
            if (m[1]) {
                const v = m[3] || '';
                const vHtml = (v.startsWith('"') || v.startsWith("'")) ? span('tok-str', v) : span('tok-num', v);
                return span('tok-attr', m[1]) + escapeHtml(m[2]) + vHtml;
            }
            if (m[4]) return span('tok-attr', m[4]);
            if (m[5]) return span('tok-str', m[5]);
            return escapeHtml(m[0]);
        });
    }

    function highlightHtmlMarkup(chunk) {
        const markupRe = /(^\s*\d+:\s)|(<!--[\s\S]*?(?:-->|$))|(<!DOCTYPE[\s\S]*?(?:>|$)|<\?xml[\s\S]*?(?:\?>|$)|<!\[CDATA\[[\s\S]*?(?:\]\]>|$))|(<\/?[a-zA-Z][\w:-]*)([\s\S]*?)(\/?>)/gim;
        return replaceWithEscape(chunk, markupRe, (m) => {
            if (m[1]) return span('tok-ln', m[1]);
            if (m[2]) return span('tok-cmt', m[2]);
            if (m[3]) return span('tok-meta', m[3]);
            if (m[4]) {
                return span('tok-tag', m[4]) + highlightHtmlTagAttrs(m[5] || '') + span('tok-tag', m[6] || '');
            }
            return escapeHtml(m[0]);
        });
    }

    function highlightHtml(code) {
        const blockRe = /(<style\b[^>]*>)([\s\S]*?)(<\/style>|$)|(<script\b[^>]*>)([\s\S]*?)(<\/script>|$)/gi;
        let out = '';
        let lastIdx = 0;
        let m;
        while ((m = blockRe.exec(code)) !== null) {
            if (m.index > lastIdx) {
                out += highlightHtmlMarkup(code.slice(lastIdx, m.index));
            }
            if (m[1]) {
                out += highlightHtmlMarkup(m[1]) + highlightCss(m[2] || '') + (m[3] ? highlightHtmlMarkup(m[3]) : '');
            } else if (m[4]) {
                out += highlightHtmlMarkup(m[4]) + highlightClike(m[5] || '') + (m[6] ? highlightHtmlMarkup(m[6]) : '');
            }
            lastIdx = blockRe.lastIndex;
            if (m[0].length === 0) blockRe.lastIndex++;
        }
        if (lastIdx < code.length) {
            out += highlightHtmlMarkup(code.slice(lastIdx));
        }
        return out;
    }

    function highlight(code, rawLang) {
        if (!code || typeof code !== 'string') return '';
        if (code.length > 120000) return escapeHtml(code);
        const family = normalizeLang(rawLang) || detectLang(code);
        switch (family) {
            case 'diff': return highlightDiff(code);
            case 'json': return highlightJson(code);
            case 'yaml': return highlightYaml(code);
            case 'css':  return highlightCss(code);
            case 'html': return highlightHtml(code);
            case 'hash': return highlightHash(code);
            case 'sql':  return highlightSql(code);
            case 'plain': return escapeHtml(code);
            case 'clike':
            default:
                return highlightClike(code);
        }
    }

    return { highlight, detectLang, normalizeLang };
})();

function decorateSecuritySemantics(containerElement) {
    if (!containerElement) return;

    // 1. Summary Matrix & Security Table Severity / Greenlight Cells
    containerElement.querySelectorAll('td').forEach(td => {
        td.querySelectorAll('strong, b, code').forEach(el => {
            if (/^\[PoC\]$/i.test((el.textContent || '').trim())) {
                el.classList.add('sev-fg-safe');
            }
        });
        const raw = (td.textContent || '').trim();
        if (!raw || raw.length > 44) return;
        let cls = '';
        if (/^(?:\[?\s*)?Critical(?:\s*\]?)$/i.test(raw)) cls = 'sev-fg-critical';
        else if (/^(?:\[?\s*)?High(?:\s*\]?)$/i.test(raw)) cls = 'sev-fg-high';
        else if (/^(?:\[?\s*)?Medium(?:\s*\]?)$/i.test(raw)) cls = 'sev-fg-medium';
        else if (/^(?:\[?\s*)?(?:Safe|Verified\s+Safe|Confirmed\s+Safe|Ruled\s+Out|Pass|Passed|Mitigated|Clean|Greenlight)(?:\s*\]?)$/i.test(raw)) cls = 'sev-fg-safe';
        if (cls) {
            td.classList.add(cls);
            td.querySelectorAll('strong, b').forEach(b => b.classList.add(cls));
        }
    });

    // 2. Headings: Finding Severity Tags & Verified-Safe / Greenlight Sections
    containerElement.querySelectorAll('h2, h3, h4').forEach(hd => {
        const hText = (hd.textContent || '').trim();
        if (/(?:Verified\s+Safe\s+Controls|Ruled-Out\s+Hypotheses|Greenlight\s+Controls)/i.test(hText)) {
            const nextEl = hd.nextElementSibling;
            if (nextEl && nextEl.tagName === 'UL') {
                nextEl.querySelectorAll(':scope > li > strong:first-child, :scope > li > b:first-child').forEach(st => {
                    st.classList.add('sev-fg-safe');
                });
            }
            return;
        }
        hd.querySelectorAll('code').forEach(c => {
            if (/(?:PoC\s+PASSING|VERIFIED\s+SAFE|CONFIRMED\s+SAFE|GREENLIGHT)/i.test(c.textContent || '')) {
                c.classList.add('sev-fg-safe');
            }
        });
        Array.from(hd.childNodes).forEach(node => {
            if (node.nodeType !== Node.TEXT_NODE) return;
            const val = node.nodeValue || '';
            const tagRe = /(\[\s*Critical\s*\]|\(\s*Critical\s*\))|(\[\s*High\s*\]|\(\s*High\s*\))|(\[\s*Medium\s*\]|\(\s*Medium\s*\))|(\[\s*(?:Safe|Verified\s+Safe|PASS|Greenlight)\s*\])/gi;
            if (!tagRe.test(val)) return;
            tagRe.lastIndex = 0;
            const frag = document.createDocumentFragment();
            let last = 0;
            let m;
            while ((m = tagRe.exec(val)) !== null) {
                if (m.index > last) frag.appendChild(document.createTextNode(val.slice(last, m.index)));
                const sp = document.createElement('span');
                sp.className = m[1] ? 'sev-fg-critical' : m[2] ? 'sev-fg-high' : m[3] ? 'sev-fg-medium' : 'sev-fg-safe';
                sp.textContent = m[0];
                frag.appendChild(sp);
                last = tagRe.lastIndex;
            }
            if (last < val.length) frag.appendChild(document.createTextNode(val.slice(last)));
            hd.replaceChild(frag, node);
        });
    });

    // 3. Inline Bold Severity & Greenlight Labels in Lists / Paragraphs
    containerElement.querySelectorAll('strong, b').forEach(st => {
        if (st.closest('pre, code, td, h1, h2, h3, h4')) return;
        const txt = (st.textContent || '').trim();
        if (!txt || txt.length > 48) return;
        if (/^(?:\[?\s*)?Critical(?:\s+(?:Severity|Vulnerability|Risk|Finding))?(?:\s*\]?):?$/i.test(txt)) {
            st.classList.add('sev-fg-critical');
        } else if (/^(?:\[?\s*)?High(?:\s+(?:Severity|Vulnerability|Risk|Finding))?(?:\s*\]?):?$/i.test(txt)) {
            st.classList.add('sev-fg-high');
        } else if (/^(?:\[?\s*)?Medium(?:\s+(?:Severity|Risk|Finding))?(?:\s*\]?):?$/i.test(txt)) {
            st.classList.add('sev-fg-medium');
        } else if (/^(?:\[?\s*)?(?:Verified\s+Safe|Confirmed\s+Safe|Verified\s+Ruled-Out\s*\/\s*Safe\s+Controls|Ruled\s+Out(?:\s*\(Safe\))?|Greenlight|PASS|PASSED|Mitigated|Safe\s+Control)(?:\s*\]?):?$/i.test(txt)) {
            st.classList.add('sev-fg-safe');
        }
    });

    // 4. Audit Header Count Summary (`2` Critical, `3` High) — only color non-zero Critical/High counts
    containerElement.querySelectorAll('li').forEach(li => {
        if (!/Confirmed\s+Findings:/i.test(li.textContent || '')) return;
        Array.from(li.childNodes).forEach(node => {
            if (node.nodeType !== Node.TEXT_NODE) return;
            const prevCode = node.previousSibling && node.previousSibling.nodeType === Node.ELEMENT_NODE && node.previousSibling.tagName === 'CODE'
                ? (node.previousSibling.textContent || '').trim()
                : '';
            if (!prevCode || prevCode === '0') return;
            const val = node.nodeValue || '';
            const m = /^(\s*)(Critical|High|Medium)\b([\s\S]*)$/i.exec(val);
            if (!m) return;
            const sevWord = m[2];
            const cls = /^critical$/i.test(sevWord) ? 'sev-fg-critical'
                : /^high$/i.test(sevWord) ? 'sev-fg-high'
                : 'sev-fg-medium';
            node.previousSibling.classList.add(cls);
            const frag = document.createDocumentFragment();
            if (m[1]) frag.appendChild(document.createTextNode(m[1]));
            const sp = document.createElement('span');
            sp.className = cls;
            sp.textContent = sevWord;
            frag.appendChild(sp);
            if (m[3]) frag.appendChild(document.createTextNode(m[3]));
            li.replaceChild(frag, node);
        });
    });
}

// ── Source File & Line-Range Reference Parser + Click-to-Open in Code Editor ──
function parseSourceFileReference(rawText, surroundingText = '') {
    if (!rawText || typeof rawText !== 'string') return null;
    let s = rawText.trim();
    if (!s || s.length > 260) return null;

    // 1. Audit Summary Matrix Git commit format: "Commit a1b2c3d4 (application.yaml)"
    const gitCommitCell = /^Commit\s+([0-9a-f]{4,40})\s*\(\s*([^)\s]+)\s*\)$/i.exec(s);
    if (gitCommitCell) {
        return {
            path: gitCommitCell[2].replace(/\\/g, '/'),
            startLine: 0,
            endLine: 0,
            commitSha: gitCommitCell[1]
        };
    }

    // Reject code expressions, URLs, flags, or multi-word prose
    if (/[\s(){}\[\];=<>|"'`]/.test(s)) return null;
    if (/^(?:https?:|mailto:|javascript:|data:|--|-)/i.test(s)) return null;

    s = s.replace(/\\/g, '/');
    if (/^file:\/\/\//i.test(s)) {
        s = s.replace(/^file:\/\/\/?/i, '');
        if (!/^[A-Za-z]:\//.test(s)) s = '/' + s;
    }
    s = s.replace(/^\.\//, '');

    let startLine = 0;
    let endLine = 0;
    let basePath = s;

    // 2. Extract #L420-L448 or #L420 anchor
    const hashMatch = /^([\s\S]+?)#L?(\d+)(?:\s*[-–:]\s*L?(\d+))?$/i.exec(basePath);
    if (hashMatch) {
        basePath = hashMatch[1];
        startLine = parseInt(hashMatch[2], 10) || 0;
        endLine = hashMatch[3] ? (parseInt(hashMatch[3], 10) || startLine) : startLine;
    } else {
        // Extract :420-448, :420-end, or :420:12 (skipping Windows drive prefix C:/)
        const drivePrefix = /^[A-Za-z]:\//.test(basePath) ? basePath.slice(0, 2) : '';
        const rest = drivePrefix ? basePath.slice(2) : basePath;
        const colonMatch = /^([^:]+):(\d+)(?:\s*[-–]\s*(?:L?(\d+)|end)|:\d+)?$/i.exec(rest);
        if (colonMatch) {
            const candidateBase = drivePrefix + colonMatch[1];
            if (!/^(?:localhost|127\.0\.0\.1|0\.0\.0\.0)$/i.test(candidateBase)) {
                basePath = candidateBase;
                startLine = parseInt(colonMatch[2], 10) || 0;
                endLine = colonMatch[3] ? (parseInt(colonMatch[3], 10) || startLine) : startLine;
            }
        }
    }

    if (!basePath || basePath.endsWith('/') || basePath.includes('..')) return null;

    const hasKnownExt = /\.(?:java|kt|kts|groovy|gradle|scala|py|pyi|js|mjs|cjs|jsx|ts|tsx|vue|svelte|html|htm|css|scss|less|c|cc|cpp|cxx|h|hh|hpp|inl|cu|cuh|rs|go|cs|fs|swift|m|mm|php|rb|pl|lua|r|sh|bash|zsh|ps1|bat|cmd|sql|graphql|gql|proto|yaml|yml|json|jsonc|jsonl|xml|pom|xsd|xsl|svg|toml|ini|cfg|conf|properties|env|md|rst|txt|rego|tf|hcl|dockerfile|cmake|mk|lock)$/i.test(basePath);
    const hasExactSpecialName = /(?:^|\/)(?:Dockerfile(?:\.[\w.-]+)?|Makefile|CMakeLists\.txt|Jenkinsfile|Vagrantfile|Procfile|\.gitignore|\.dockerignore|\.env(?:\.[\w.-]+)?)$/i.test(basePath);

    if (!hasKnownExt && !hasExactSpecialName) return null;

    // Exclude standalone framework names like "Node.js", "Three.js", "React.js" when no directory or line number is given
    if (!basePath.includes('/') && startLine === 0 && /^(?:node|three|vue|next|nuxt|react|angular|express|ember|backbone|d3|chart|p5|babylon|pixi|electron|bun|deno)\.js$/i.test(basePath)) {
        return null;
    }

    let commitSha = '';
    if (surroundingText && typeof surroundingText === 'string') {
        const cm = /\bcommit\s+`?([0-9a-f]{6,40})\b/i.exec(surroundingText);
        if (cm && cm[1]) commitSha = cm[1];
    }

    return {
        path: basePath,
        startLine,
        endLine: endLine >= startLine ? endLine : startLine,
        commitSha
    };
}

function formatToolTargetHtml(targetStr) {
    if (!targetStr || typeof targetStr !== 'string') return '';
    const candRe = /([A-Za-z]:[\\/][^\s()—]+|[A-Za-z0-9_.-]+(?:[\\/][A-Za-z0-9_.-]+)+(?:#L?\d+(?:[-–:]L?\d+)?|:\d+(?:[-–](?:L?\d+|end)|:\d+)?)?|\b[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,12}(?:#L?\d+(?:[-–:]L?\d+)?|:\d+(?:[-–](?:L?\d+|end)|:\d+)?)?)/g;
    let out = '';
    let last = 0;
    let m;
    while ((m = candRe.exec(targetStr)) !== null) {
        const cand = m[1];
        const ref = parseSourceFileReference(cand, targetStr);
        if (!ref) continue;
        if (m.index > last) out += escapeHtml(targetStr.slice(last, m.index));
        const tip = ref.startLine > 0
            ? `Open ${ref.path} (line${ref.endLine > ref.startLine ? 's ' + ref.startLine + '–' + ref.endLine : ' ' + ref.startLine}) in Code Editor`
            : `Open ${ref.path} in Code Editor`;
        out += `<span class="tool-file-ref" data-file-path="${escapeHtml(ref.path)}"${ref.startLine > 0 ? ` data-start-line="${ref.startLine}" data-end-line="${ref.endLine}"` : ''}${ref.commitSha ? ` data-commit-sha="${escapeHtml(ref.commitSha)}"` : ''} title="${escapeHtml(tip)}">${escapeHtml(cand)}</span>`;
        last = m.index + cand.length;
    }
    if (last < targetStr.length) out += escapeHtml(targetStr.slice(last));
    return out;
}

function decorateSourceFileLinks(containerElement) {
    if (!containerElement) return;

    // 1. Inline <code> chips referencing files & optional #Lstart-Lend / :line anchors
    containerElement.querySelectorAll(':not(pre) > code').forEach(codeEl => {
        if (codeEl.closest('a')) return;
        const rawTxt = (codeEl.textContent || '').trim();
        const parentTxt = codeEl.parentElement ? (codeEl.parentElement.textContent || '').slice(0, 260) : '';
        const ref = parseSourceFileReference(rawTxt, parentTxt);
        if (!ref) return;
        codeEl.classList.add('code-file-ref');
        codeEl.dataset.filePath = ref.path;
        if (ref.startLine > 0) {
            codeEl.dataset.startLine = String(ref.startLine);
            codeEl.dataset.endLine = String(ref.endLine || ref.startLine);
        }
        if (ref.commitSha) {
            codeEl.dataset.commitSha = ref.commitSha;
        }
        codeEl.title = ref.startLine > 0
            ? `Open ${ref.path} (line${ref.endLine > ref.startLine ? 's ' + ref.startLine + '–' + ref.endLine : ' ' + ref.startLine}) in Code Editor`
            : `Open ${ref.path} in Code Editor`;
    });

    // 2. Markdown <a href="file://..."> or relative source links
    containerElement.querySelectorAll('a[href]').forEach(aEl => {
        const href = (aEl.getAttribute('href') || '').trim();
        if (!href || /^(?:https?:|mailto:|tel:|javascript:|#)/i.test(href)) return;
        let decoded = href;
        try { decoded = decodeURIComponent(href); } catch (_) {}
        const parentTxt = aEl.parentElement ? (aEl.parentElement.textContent || '').slice(0, 260) : '';
        const ref = parseSourceFileReference(decoded, parentTxt);
        if (!ref) return;
        aEl.classList.add('md-file-ref-link');
        aEl.dataset.filePath = ref.path;
        if (ref.startLine > 0) {
            aEl.dataset.startLine = String(ref.startLine);
            aEl.dataset.endLine = String(ref.endLine || ref.startLine);
        }
        if (ref.commitSha) {
            aEl.dataset.commitSha = ref.commitSha;
        }
        aEl.title = ref.startLine > 0
            ? `Open ${ref.path} (line${ref.endLine > ref.startLine ? 's ' + ref.startLine + '–' + ref.endLine : ' ' + ref.startLine}) in Code Editor`
            : `Open ${ref.path} in Code Editor`;
    });
}

function compactEditorBadgePath(p) {
    if (!p || p.length <= 32) return p;
    const parts = p.replace(/\\/g, '/').split('/').filter(Boolean);
    if (parts.length <= 2) return p;
    return `…/${parts[parts.length - 2]}/${parts[parts.length - 1]}`;
}

async function openWorkspaceFileInEditor(fileRef) {
    if (!fileRef || !fileRef.path) return;
    if (!isPreviewOpen) openPreviewPanel();
    switchPreviewTab('tab-code');

    const reqStart = parseInt(fileRef.startLine, 10) || 0;
    const reqEnd = parseInt(fileRef.endLine, 10) || reqStart;
    const rangeSuffix = reqStart > 0 ? ` · L${reqStart}${reqEnd > reqStart ? '–L' + reqEnd : ''}` : '';

    if (editorFileBadge) {
        editorFileBadge.textContent = `${compactEditorBadgePath(fileRef.path)}${rangeSuffix}`;
        editorFileBadge.title = `${fileRef.path}${rangeSuffix}`;
        editorFileBadge.classList.remove('hidden');
    }
    if (docStatusBadge) {
        docStatusBadge.textContent = 'Loading...';
        docStatusBadge.classList.remove('modified');
    }

    try {
        const res = await fetch(`${getApiBase()}/api/workspace/open-file`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                path: fileRef.path,
                session_id: (typeof currentSessionId === 'string' && currentSessionId) ? currentSessionId : '',
                commit_sha: fileRef.commitSha || '',
                authorized_paths: (typeof agenticSettings === 'object' && agenticSettings && Array.isArray(agenticSettings.authorizedPaths))
                    ? agenticSettings.authorizedPaths
                    : []
            })
        });
        const data = await res.json();
        if (!res.ok || !data || !data.ok) {
            const errMsg = (data && data.error) ? data.error : `Could not open ${fileRef.path}`;
            if (editorFileBadge) {
                editorFileBadge.textContent = errMsg;
                editorFileBadge.classList.remove('hidden');
            }
            if (docStatusBadge) docStatusBadge.textContent = 'Not Found';
            return;
        }

        editorActiveLang = data.language || '';
        const totalLines = data.total_lines || 1;
        if (reqStart > 0) {
            const clampedS = Math.max(1, Math.min(reqStart, totalLines));
            const clampedE = Math.max(clampedS, Math.min(reqEnd || clampedS, totalLines));
            editorHighlightRange = { startLine: clampedS, endLine: clampedE };
        } else {
            editorHighlightRange = null;
        }

        if (previewCodeEditor) {
            previewCodeEditor.value = data.content || '';
            updateEditorLineNumbers();
        }

        const dispPath = data.display_path || fileRef.path;
        const baseName = dispPath.replace(/\\/g, '/').split('/').pop() || dispPath;
        const pTitleEl = previewPanel ? previewPanel.querySelector('.preview-title') : null;
        if (pTitleEl) pTitleEl.textContent = baseName;
        const pLogoEl = previewPanel ? previewPanel.querySelector('.preview-logo-icon') : null;
        if (pLogoEl) pLogoEl.textContent = data.language === 'html' ? 'html' : 'code';

        const finalRangeSuffix = editorHighlightRange
            ? ` · L${editorHighlightRange.startLine}${editorHighlightRange.endLine > editorHighlightRange.startLine ? '–L' + editorHighlightRange.endLine : ''}`
            : '';
        if (editorFileBadge) {
            editorFileBadge.textContent = `${compactEditorBadgePath(dispPath)}${finalRangeSuffix}`;
            editorFileBadge.title = data.abs_path ? `${data.abs_path}${finalRangeSuffix}` : `${dispPath}${finalRangeSuffix}`;
            editorFileBadge.classList.remove('hidden');
        }
        if (docStatusBadge) {
            docStatusBadge.textContent = (data.language || 'Source').toUpperCase();
            docStatusBadge.classList.remove('modified');
        }

        if (data.language === 'html') {
            currentHtmlCode = data.content || '';
            renderPreviewIframe(currentHtmlCode);
            if (previewEmptyState && currentHtmlCode.trim().length > 0) {
                previewEmptyState.classList.add('hidden');
            }
        }

        if (editorHighlightRange) {
            const sL = editorHighlightRange.startLine;
            const eL = editorHighlightRange.endLine;
            scrollEditorToLineRange(sL, eL);
            requestAnimationFrame(() => scrollEditorToLineRange(sL, eL));
            setTimeout(() => scrollEditorToLineRange(sL, eL), 65);
        } else if (previewCodeEditor) {
            previewCodeEditor.scrollTop = 0;
            previewCodeEditor.scrollLeft = 0;
            if (editorLineNumbers) editorLineNumbers.scrollTop = 0;
            if (editorHighlightLayer) {
                editorHighlightLayer.scrollTop = 0;
                editorHighlightLayer.scrollLeft = 0;
            }
        }
    } catch (err) {
        console.warn('[openWorkspaceFileInEditor] Failed to open file:', err);
        if (docStatusBadge) docStatusBadge.textContent = 'Error';
    }
}

document.addEventListener('click', (ev) => {
    const refEl = ev.target && ev.target.closest ? ev.target.closest('.code-file-ref, .md-file-ref-link, .tool-file-ref') : null;
    if (!refEl) return;
    // Allow drag-selecting text without hijacking copy selection
    const sel = window.getSelection ? window.getSelection() : null;
    if (sel && !sel.isCollapsed && String(sel.toString()).trim().length > 0) return;

    ev.preventDefault();
    ev.stopPropagation();
    openWorkspaceFileInEditor({
        path: refEl.dataset.filePath || '',
        startLine: parseInt(refEl.dataset.startLine || '0', 10) || 0,
        endLine: parseInt(refEl.dataset.endLine || '0', 10) || 0,
        commitSha: refEl.dataset.commitSha || ''
    });
});

// Markdown rendering and code-block post-processing
function renderMarkdownContent(rawText, containerElement) {
    const mdSource = (window.MinnieAvatar && typeof window.MinnieAvatar.prepareMarkdownWithSlots === 'function')
        ? window.MinnieAvatar.prepareMarkdownWithSlots(rawText)
        : rawText;
    containerElement.innerHTML = marked.parse(mdSource);
    if (window.MinnieAvatar && typeof window.MinnieAvatar.hydrateInlineSlots === 'function') {
        window.MinnieAvatar.hydrateInlineSlots(containerElement);
    }

    // Wrap rendered Markdown tables in a bounded, responsive card container so wide columns/code paths
    // wrap cleanly and never overflow the chat message width
    containerElement.querySelectorAll('table').forEach(tableEl => {
        if (tableEl.parentElement && tableEl.parentElement.classList.contains('md-table-wrapper')) return;
        tableEl.querySelectorAll('td code, th code').forEach(codeSpan => {
            const txt = codeSpan.textContent || '';
            if (txt.length > 26 && /[/._-]/.test(txt)) {
                codeSpan.innerHTML = escapeHtml(txt).replace(/([/._-])/g, '$1<wbr>');
            }
        });
        const tblWrap = document.createElement('div');
        tblWrap.className = 'md-table-wrapper';
        tableEl.parentNode.insertBefore(tblWrap, tableEl);
        tblWrap.appendChild(tableEl);
    });

    // Apply semantic red/orange/green foreground accents for Security Assessments & Greenlights
    decorateSecuritySemantics(containerElement);

    // Turn source file & #Lstart-Lend references into click-to-open Code Editor links
    decorateSourceFileLinks(containerElement);

    // Decorate & syntax-highlight code blocks
    const codeBlocks = containerElement.querySelectorAll('pre > code');
    let hasPreviewableHtml = false;

    codeBlocks.forEach(codeEl => {
        const preEl = codeEl.parentElement;
        const codeContent = codeEl.textContent || '';
        const rawClass = codeEl.className || '';
        const match = /language-([a-zA-Z0-9_+#-]+)/.exec(rawClass);
        const lang = match ? match[1] : '';

        // Apply zero-dependency lexical syntax highlighting (codeContent remains raw for Copy & Preview)
        codeEl.innerHTML = MoecherSyntax.highlight(codeContent, lang);

        const isHtmlCandidate = isHtmlContent(codeContent, lang);
        if (isHtmlCandidate) {
            hasPreviewableHtml = true;
        }

        const wrapper = document.createElement('div');
        wrapper.className = 'code-block-wrapper';

        const header = document.createElement('div');
        header.className = 'code-block-header';

        const langDiv = document.createElement('div');
        langDiv.className = 'code-block-lang';
        const displayLang = lang || MoecherSyntax.detectLang(codeContent) || 'code';
        langDiv.textContent = (displayLang === 'clike' ? 'code' : displayLang === 'hash' ? 'script' : displayLang).toUpperCase();

        const is3dCandidate = is3DContent(codeContent, lang);

        const actionsDiv = document.createElement('div');
        actionsDiv.className = 'code-block-actions';

        if (is3dCandidate) {
            const studio3dBtn = document.createElement('button');
            studio3dBtn.className = 'code-action-btn preview-btn-highlight btn-view-3d-model';
            studio3dBtn.innerHTML = `<span class="material-symbols-outlined btn-icon">view_in_ar</span> 3D Studio`;
            studio3dBtn.title = 'Open and interact with this 3D model in the 3D Studio';
            studio3dBtn.addEventListener('click', () => {
                ThreeStudio.openWithCode(codeContent);
            });
            actionsDiv.appendChild(studio3dBtn);
        }

        const previewBtn = document.createElement('button');
        previewBtn.className = 'code-action-btn' + (isHtmlCandidate ? ' preview-btn-highlight' : '');
        previewBtn.innerHTML = `<span class="material-symbols-outlined btn-icon">${isHtmlCandidate ? 'play_circle' : 'preview'}</span> Preview`;
        previewBtn.title = 'Test and render this snippet in the HTML preview panel';
        previewBtn.addEventListener('click', () => {
            loadHtmlIntoPreview(codeContent, true);
        });

        const copyBtn = document.createElement('button');
        copyBtn.className = 'code-action-btn';
        copyBtn.innerHTML = `<span class="material-symbols-outlined btn-icon">content_copy</span> Copy`;
        copyBtn.addEventListener('click', () => {
            navigator.clipboard.writeText(codeContent).then(() => {
                copyBtn.innerHTML = `<span class="material-symbols-outlined btn-icon">done</span> Copied!`;
                setTimeout(() => {
                    copyBtn.innerHTML = `<span class="material-symbols-outlined btn-icon">content_copy</span> Copy`;
                }, 2000);
            });
        });
        actionsDiv.appendChild(previewBtn);
        actionsDiv.appendChild(copyBtn);

        header.appendChild(langDiv);
        header.appendChild(actionsDiv);

        preEl.parentNode.insertBefore(wrapper, preEl);
        wrapper.appendChild(header);
        wrapper.appendChild(preEl);
    });

    // Check if raw message (without code blocks or enclosing entire text) is an explicit full HTML document
    if (!hasPreviewableHtml && isFullHtmlDocument(rawText)) {
        let existingBanner = containerElement.parentElement ? containerElement.parentElement.querySelector('.msg-html-banner') : null;
        if (!existingBanner) {
            const banner = document.createElement('div');
            banner.className = 'msg-html-banner';
            const is3d = is3DContent(rawText);
            banner.innerHTML = `
                <div class="msg-html-banner-left">
                    <span class="material-symbols-outlined msg-html-banner-icon">${is3d ? 'view_in_ar' : 'html'}</span>
                    <div>
                        <div class="msg-html-banner-text">${is3d ? '3D Model Scene Detected' : 'HTML Document Detected'}</div>
                        <div class="msg-html-banner-sub">${is3d ? 'Interact, rotate, and edit this 3D model in the 3D Studio' : 'Test and interact with this document in the preview panel'}</div>
                    </div>
                </div>
                <div style="display: flex; gap: 8px; align-items: center;">
                    ${is3d ? `
                    <button class="msg-html-banner-btn btn-open-3d">
                        <span class="material-symbols-outlined">view_in_ar</span>
                        <span>Open in 3D Studio</span>
                    </button>
                    ` : ''}
                    <button class="msg-html-banner-btn btn-open-preview">
                        <span class="material-symbols-outlined">play_circle</span>
                        <span>Open in Preview</span>
                    </button>
                </div>
            `;
            const previewBtn = banner.querySelector('.btn-open-preview');
            if (previewBtn) {
                previewBtn.addEventListener('click', () => {
                    loadHtmlIntoPreview(rawText, true);
                });
            }
            if (is3d) {
                const btn3d = banner.querySelector('.btn-open-3d');
                if (btn3d) {
                    btn3d.addEventListener('click', () => {
                        ThreeStudio.openWithCode(rawText);
                    });
                }
            }
            containerElement.appendChild(banner);
        }
    }
    // Intercept rendered YouTube links in messages so clicking them plays directly in the HTML Preview Panel
    const links = containerElement.querySelectorAll('a[href]');
    links.forEach(a => {
        const href = a.getAttribute('href') || '';
        const m = href.match(/(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
        if (m) {
            a.title = 'Click to play in HTML Preview Panel';
            a.addEventListener('click', (e) => {
                e.preventDefault();
                const videoId = m[1];
                const playerHtml = createYouTubePlayerHtml(videoId, a.textContent || 'YouTube Video');
                loadHtmlIntoPreview(playerHtml, true);
            });
        }
    });

    // Detect YouTube URLs in message and auto-load interactive player preview
    const ytMatch = rawText.match(/(?:https?:\/\/)?(?:www\.)?(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
    if (ytMatch) {
        const videoId = ytMatch[1];
        const ytDocId = 'yt_' + videoId;
        if (!retrievedDocsStore[ytDocId]) {
            const ytHtml = createYouTubePlayerHtml(videoId, 'YouTube Video');
            addRetrievedDocument({
                id: ytDocId,
                url: `https://www.youtube.com/watch?v=${videoId}`,
                title: 'YouTube Video',
                html: ytHtml,
                snippet: 'YouTube interactive player'
            });
        }
    }

    updateChatbarPreviewButtonVisibility();
}

// ============================================================================
// Retrieved Documents Store & Management
// ============================================================================

let retrievedDocuments = [];
let retrievedDocsStore = {};

function addRetrievedDocument(doc) {
    if (!doc || !doc.url) return;
    const docId = doc.id || ('doc_' + Date.now() + '_' + Math.floor(Math.random() * 1000));

    // Auto-generate YouTube player HTML if this document is a YouTube video
    let docHtml = doc.html || '';
    const ytMatch = (doc.url + ' ' + (doc.title || '')).match(/(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
    if (ytMatch && (!docHtml || (!docHtml.includes('<iframe') && !docHtml.includes('YT.Player')))) {
        docHtml = createYouTubePlayerHtml(ytMatch[1], doc.title || 'YouTube Video');
    }

    // Check if already present by url
    const existingIdx = retrievedDocuments.findIndex(d => d.url === doc.url);
    const docObj = {
        id: docId,
        url: doc.url,
        title: doc.title || extractDomain(doc.url) || 'Retrieved Web Page',
        html: docHtml,
        snippet: doc.snippet || '',
        timeStr: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    };

    if (existingIdx >= 0) {
        retrievedDocuments[existingIdx] = docObj;
    } else {
        retrievedDocuments.push(docObj);
    }
    retrievedDocsStore[docId] = docObj;
    if (doc.id) retrievedDocsStore[doc.id] = docObj;
    retrievedDocsStore[doc.url] = docObj;
    if (ytMatch) {
        retrievedDocsStore['yt_' + ytMatch[1]] = docObj;
    }

    renderRetrievedDocsList();
}

function extractDomain(url) {
    try {
        const u = new URL(url);
        return u.hostname.replace('www.', '');
    } catch (e) {
        return url;
    }
}

function renderRetrievedDocsList() {
    const container = document.getElementById('retrieved-docs-container');
    const badge = document.getElementById('retrieved-docs-badge');
    const countLabel = document.getElementById('retrieved-doc-count-label');
    if (!container) return;

    if (retrievedDocuments.length === 0) {
        container.innerHTML = `
            <div class="retrieved-empty-state" id="retrieved-empty-state">
                <div class="empty-icon-tile">
                    <span class="material-symbols-outlined empty-icon">travel_explore</span>
                </div>
                <h3>No Sources Retrieved</h3>
                <p>Web pages and search documents fetched during chat turns appear here as live previews.</p>
            </div>
        `;
        if (badge) { badge.style.display = 'none'; badge.textContent = '0'; }
        if (countLabel) countLabel.textContent = '0 Sources Retrieved';
        return;
    }

    if (badge) {
        badge.style.display = 'inline-block';
        badge.textContent = String(retrievedDocuments.length);
    }
    if (countLabel) {
        countLabel.textContent = `${retrievedDocuments.length} Source${retrievedDocuments.length > 1 ? 's' : ''} Retrieved`;
    }

    let html = '';
    for (let i = 0; i < retrievedDocuments.length; i++) {
        const doc = retrievedDocuments[i];
        const safeTitle = escapeHtml(doc.title);
        const safeUrl = escapeHtml(doc.url);
        const safeSnippet = escapeHtml(doc.snippet);
        const safeSrcdoc = escapeHtml(doc.html || `<!DOCTYPE html><html><body style="font-family:-apple-system,BlinkMacSystemFont,sans-serif;padding:16px;color:#333;"><h3>${safeTitle}</h3><p>${safeSnippet}</p></body></html>`);

        const isDocYouTube = (doc.url && (doc.url.includes('youtube.com') || doc.url.includes('youtu.be'))) || (doc.html && doc.html.includes('youtube-nocookie.com/embed'));
        let miniContentHtml = '';
        if (isDocYouTube) {
            let ytId = '';
            const ytMatch = ((doc.url || '') + ' ' + (doc.html || '')).match(/(?:v=|youtu\.be\/|embed\/)([a-zA-Z0-9_-]{11})/);
            if (ytMatch) ytId = ytMatch[1];

            if (ytId) {
                miniContentHtml = `
                    <div style="width:100%;height:100%;position:relative;background:#000;display:flex;align-items:center;justify-content:center;">
                        <img src="https://img.youtube.com/vi/${ytId}/mqdefault.jpg" alt="${safeTitle}" style="width:100%;height:100%;object-fit:cover;" />
                        <div style="position:absolute;width:40px;height:40px;border-radius:50%;background:rgba(255,0,0,0.9);display:flex;align-items:center;justify-content:center;color:#fff;box-shadow:0 4px 12px rgba(0,0,0,0.6);">
                            <span class="material-symbols-outlined" style="font-size:26px;margin-left:2px;">play_arrow</span>
                        </div>
                    </div>
                `;
            } else {
                miniContentHtml = `
                    <div style="width:100%;height:100%;background:#18181b;display:flex;align-items:center;justify-content:center;color:#ef4444;">
                        <span class="material-symbols-outlined" style="font-size:36px;">smart_display</span>
                    </div>
                `;
            }
        } else {
            miniContentHtml = `
                <div class="retrieved-mini-snapshot" style="width:100%;height:100%;background:linear-gradient(135deg,rgba(30,41,59,0.7),rgba(15,23,42,0.9));display:flex;flex-direction:column;justify-content:center;padding:14px;box-sizing:border-box;">
                    <div style="display:flex;align-items:center;gap:6px;margin-bottom:6px;">
                        <span class="material-symbols-outlined" style="font-size:18px;color:#38bdf8;">language</span>
                        <span style="font-size:11px;font-weight:600;color:#94a3b8;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(extractDomain(doc.url))}</span>
                    </div>
                    <div style="font-size:11px;color:#cbd5e1;line-height:1.4;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;">
                        ${safeSnippet || safeTitle}
                    </div>
                </div>
            `;
        }

        html += `
            <div class="retrieved-doc-card" onclick="openDocInFullPreview('${doc.id}', event)" title="Click to open in HTML Preview">
                <div class="retrieved-doc-header">
                    <div class="retrieved-doc-title-row">
                        <span class="material-symbols-outlined retrieved-doc-icon">public</span>
                        <div class="retrieved-doc-meta">
                            <div class="retrieved-doc-title">${safeTitle}</div>
                            <a href="${safeUrl}" target="_blank" class="retrieved-doc-url" onclick="event.stopPropagation()">${safeUrl}</a>
                        </div>
                    </div>
                    <div class="retrieved-doc-actions">
                        <span class="retrieved-doc-time">${doc.timeStr}</span>
                        <button type="button" class="retrieved-preview-btn" onclick="openDocInFullPreview('${doc.id}', event)" title="Open in Full Preview">
                            <span class="material-symbols-outlined">visibility</span>
                            <span>Preview</span>
                        </button>
                    </div>
                </div>
                <div class="retrieved-mini-preview-wrap">
                    ${miniContentHtml}
                    <div class="retrieved-mini-overlay">
                        <span class="material-symbols-outlined">fullscreen</span>
                        <span>Click to Open in HTML Preview</span>
                    </div>
                </div>
                ${safeSnippet ? `<div class="retrieved-doc-snippet">${safeSnippet}</div>` : ''}
            </div>
        `;
    }
    container.innerHTML = html;
}

function openDocInFullPreview(docId, event) {
    if (event) {
        event.stopPropagation();
    }
    const doc = retrievedDocsStore[docId];
    if (!doc) return;

    // A. YouTube video player embed or direct video player HTML
    const isDocYouTube = (doc.url && (doc.url.includes('youtube.com') || doc.url.includes('youtu.be'))) || (doc.html && (doc.html.includes('youtube-nocookie.com/embed') || doc.html.includes('youtube.com')));
    if (isDocYouTube) {
        let ytMatch = (doc.url || '').match(/(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
        if (!ytMatch && doc.html) {
            ytMatch = doc.html.match(/(?:youtube-nocookie\.com\/embed\/|youtube\.com\/watch\?v=|youtu\.be\/)([a-zA-Z0-9_-]{11})/i);
        }
        const videoId = ytMatch ? ytMatch[1] : '';
        const playerHtml = videoId ? createYouTubePlayerHtml(videoId, doc.title || 'YouTube Video') : (doc.html || '');
        if (playerHtml) {
            loadHtmlIntoPreview(playerHtml, true);
            return;
        }
    }

    // B. External Web URLs (such as LinkedIn, GitHub, Google, Wikipedia, etc.) -> ALWAYS load via Moecher Reverse Proxy
    if (doc.url && (doc.url.startsWith('http://') || doc.url.startsWith('https://'))) {
        if (!isPreviewOpen) openPreviewPanel();
        if (previewIframe) {
            previewIframe.removeAttribute('srcdoc');
            previewIframe.setAttribute('allow', 'accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share');
            previewIframe.src = `${getApiBase()}/api/proxy?url=${encodeURIComponent(doc.url)}`;
        }
        if (previewCodeEditor) {
            previewCodeEditor.value = doc.html || `<!-- Live proxied page from: ${doc.url} -->\n<iframe src="${getApiBase()}/api/proxy?url=${encodeURIComponent(doc.url)}" style="width:100%;height:100%;border:none;"></iframe>`;
            updateEditorLineNumbers();
        }
        clearConsoleLogs();
        if (previewEmptyState) previewEmptyState.classList.add('hidden');
        if (docStatusBadge) {
            docStatusBadge.textContent = 'Active (Proxied Live)';
            docStatusBadge.classList.remove('modified');
        }
        switchPreviewTab('tab-preview');
        return;
    }

    // C. User-generated / local HTML documents
    if (doc.html && doc.html.trim().length > 0) {
        loadHtmlIntoPreview(doc.html, true);
        return;
    }

    const htmlToLoad = `<!DOCTYPE html><html><head><meta charset="UTF-8"><title>${escapeHtml(doc.title)}</title><style>body{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;padding:30px;line-height:1.6;max-width:800px;margin:auto;color:#202124;}</style></head><body><h1>${escapeHtml(doc.title)}</h1><p><a href="${escapeHtml(doc.url)}" target="_blank">${escapeHtml(doc.url)}</a></p><hr/><p>${escapeHtml(doc.snippet)}</p></body></html>`;
    loadHtmlIntoPreview(htmlToLoad, true);
}

function clearRetrievedDocs() {
    retrievedDocuments = [];
    retrievedDocsStore = {};
    renderRetrievedDocsList();
}

function escapeHtml(str) {
    if (!str) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

// ============================================================================
// Agentic Settings & Guardrails Management
// ============================================================================

let agenticSettings = {
    timeoutSec: 60,
    boundaryEnforced: true,
    requireAuth: true,
    authorizedPaths: [],
    maxTurns: 8,
    maxToolRounds: 25,
    compactToolOutputs: true,
    omitPastReasoning: false,
    searchProvider: 'tavily',
    tavilyApiKey: '',
    searxngUrl: 'https://searx.be',
    braveApiKey: '',
    serperApiKey: '',
    googleApiKey: '',
    googleCx: '',
    fastMediaSearch: true,
    tools: {
        read_file: true,
        write_file: true,
        edit_file: true,
        execute_command: true,
        web_search: true,
        youtube_search: true,
        google_search: true,
        fetch_url: true,
        create_3d_model: true,
        minnie_express: true
    },
    workspaceDir: ''
};

// ============================================================================
// Zero Decode Bypass (ZDB) Settings & Controls
// ============================================================================

let zdbSettings = {
    enabled: false,
    choices: ["APPROVED", "REJECTED"],
    autoFallback: true,
    minConfidence: 0.70,
    maxTop1Gap: 1.50
};

function loadZdbSettings() {
    try {
        const savedEnabled = localStorage.getItem('moecher_zdb_enabled');
        if (savedEnabled !== null) zdbSettings.enabled = (savedEnabled === 'true');

        const savedChoices = localStorage.getItem('moecher_zdb_choices');
        if (savedChoices) {
            try {
                const parsed = JSON.parse(savedChoices);
                if (Array.isArray(parsed) && parsed.length > 0) zdbSettings.choices = parsed;
            } catch (_) {
                zdbSettings.choices = savedChoices.split(',').map(s => s.trim()).filter(Boolean);
            }
        }

        const savedFallback = localStorage.getItem('moecher_zdb_autofallback');
        if (savedFallback !== null) zdbSettings.autoFallback = (savedFallback === 'true');

        const savedMinConf = localStorage.getItem('moecher_zdb_minconf');
        if (savedMinConf !== null) zdbSettings.minConfidence = parseFloat(savedMinConf) || 0.70;

        const savedMaxGap = localStorage.getItem('moecher_zdb_maxgap');
        if (savedMaxGap !== null) zdbSettings.maxTop1Gap = parseFloat(savedMaxGap) || 1.50;

        updateZdbUi();
    } catch (e) {
        console.warn('Could not load ZDB settings from localStorage', e);
    }
}

function saveZdbSettings() {
    try {
        const elInput = document.getElementById('zdb-choices-input');
        if (elInput && elInput.value) {
            zdbSettings.choices = elInput.value.split(',').map(s => s.trim()).filter(Boolean);
            if (zdbSettings.choices.length === 0) zdbSettings.choices = ["APPROVED", "REJECTED"];
        }

        const elFallback = document.getElementById('zdb-auto-fallback');
        if (elFallback) zdbSettings.autoFallback = elFallback.checked;

        const elMinConf = document.getElementById('zdb-min-confidence');
        if (elMinConf) zdbSettings.minConfidence = parseFloat(elMinConf.value) || 0.70;

        const elMaxGap = document.getElementById('zdb-max-top1-gap');
        if (elMaxGap) zdbSettings.maxTop1Gap = parseFloat(elMaxGap.value) || 1.50;

        localStorage.setItem('moecher_zdb_enabled', String(zdbSettings.enabled));
        localStorage.setItem('moecher_zdb_choices', JSON.stringify(zdbSettings.choices));
        localStorage.setItem('moecher_zdb_autofallback', String(zdbSettings.autoFallback));
        localStorage.setItem('moecher_zdb_minconf', String(zdbSettings.minConfidence));
        localStorage.setItem('moecher_zdb_maxgap', String(zdbSettings.maxTop1Gap));
        updateZdbUi();
    } catch (e) {
        console.warn('Could not save ZDB settings to localStorage', e);
    }
}

function toggleZdbMode(enabled) {
    zdbSettings.enabled = !!enabled;
    saveZdbSettings();
}

function toggleZdbQuick() {
    toggleZdbMode(!zdbSettings.enabled);
}

function promptZdbChoices() {
    const current = zdbSettings.choices.join(', ');
    const userVal = prompt("Enter comma-separated candidate choices for Zero Decode Bypass:", current);
    if (userVal !== null && userVal.trim().length > 0) {
        setZdbPreset(userVal);
    }
}

function setZdbPreset(presetStr) {
    const elInput = document.getElementById('zdb-choices-input');
    if (elInput) elInput.value = presetStr;
    saveZdbSettings();
}

function updateZdbUi() {
    const elEnabled = document.getElementById('zdb-enabled');
    if (elEnabled) elEnabled.checked = zdbSettings.enabled;

    const elPanel = document.getElementById('zdb-options-panel');
    if (elPanel) elPanel.style.display = zdbSettings.enabled ? 'block' : 'none';

    const elInput = document.getElementById('zdb-choices-input');
    if (elInput && (!elInput.value || elInput.value.trim() === '')) {
        elInput.value = zdbSettings.choices.join(', ');
    }

    const elFallback = document.getElementById('zdb-auto-fallback');
    if (elFallback) elFallback.checked = (zdbSettings.autoFallback !== false);

    const elMinConf = document.getElementById('zdb-min-confidence');
    const elMinConfVal = document.getElementById('zdb-min-conf-val');
    if (elMinConf) {
        elMinConf.value = zdbSettings.minConfidence || 0.70;
        if (elMinConfVal) elMinConfVal.textContent = elMinConf.value;
    }

    const elMaxGap = document.getElementById('zdb-max-top1-gap');
    const elMaxGapVal = document.getElementById('zdb-max-gap-val');
    if (elMaxGap) {
        elMaxGap.value = zdbSettings.maxTop1Gap || 0.50;
        if (elMaxGapVal) elMaxGapVal.textContent = elMaxGap.value;
    }

    const elQuickIcon = document.getElementById('zdb-quick-icon');
    const elQuickBtn = document.getElementById('zdb-quick-btn');
    if (elQuickIcon) {
        elQuickIcon.style.color = zdbSettings.enabled ? '#c084fc' : '#94a3b8';
    }
    if (elQuickBtn) {
        elQuickBtn.style.background = zdbSettings.enabled ? 'rgba(168, 85, 247, 0.25)' : '';
        elQuickBtn.style.borderColor = zdbSettings.enabled ? 'rgba(168, 85, 247, 0.5)' : '';
        elQuickBtn.title = zdbSettings.enabled ?
            `Zero Decode Bypass ACTIVE (${zdbSettings.choices.join(', ')}) - Click to disable` :
            'Enable Zero Decode Bypass (Sub-100ms System 1 Decision Mode)';
    }

    const elBanner = document.getElementById('zdb-active-banner');
    const elBannerChoices = document.getElementById('zdb-banner-choices');
    if (elBanner) {
        elBanner.style.display = zdbSettings.enabled ? 'flex' : 'none';
    }
    if (elBannerChoices) {
        elBannerChoices.textContent = JSON.stringify(zdbSettings.choices);
    }
}

// ============================================================================
// Speculative Decoding (MTP & Tree Attention) Settings
// ============================================================================

let speculativeSettings = {
    enableMtp: true,
    mtpK: 0,
    enableTreeMtp: false,
    treeNodes: 2,
    enablePld: false
};

function loadSpeculativeSettings() {
    try {
        const savedMtp = localStorage.getItem('moecher_enable_mtp');
        if (savedMtp !== null) speculativeSettings.enableMtp = savedMtp === 'true';

        const savedMtpK = localStorage.getItem('moecher_mtp_k');
        if (savedMtpK !== null) speculativeSettings.mtpK = parseInt(savedMtpK, 10) || 0;

        const savedTreeMtp = localStorage.getItem('moecher_enable_tree_mtp_v2');
        if (savedTreeMtp !== null) {
            speculativeSettings.enableTreeMtp = savedTreeMtp === 'true';
        } else {
            // Disabled by default
            speculativeSettings.enableTreeMtp = false;
            localStorage.setItem('moecher_enable_tree_mtp_v2', 'false');
            localStorage.setItem('moecher_enable_tree_mtp', 'false');
        }

        const savedTreeNodes = localStorage.getItem('moecher_tree_nodes');
        if (savedTreeNodes !== null) speculativeSettings.treeNodes = parseInt(savedTreeNodes, 10) || 2;

        const savedPld = localStorage.getItem('moecher_enable_pld');
        if (savedPld !== null) speculativeSettings.enablePld = savedPld === 'true';

        const elMtp = document.getElementById('mtp-enabled');
        if (elMtp) elMtp.checked = speculativeSettings.enableMtp;

        const elMtpK = document.getElementById('mtp-k-select');
        if (elMtpK) elMtpK.value = String(speculativeSettings.mtpK);

        const elTreeMtp = document.getElementById('tree-mtp-enabled');
        if (elTreeMtp) elTreeMtp.checked = speculativeSettings.enableTreeMtp;

        const elTreeNodes = document.getElementById('tree-nodes-select');
        if (elTreeNodes) elTreeNodes.value = String(speculativeSettings.treeNodes);

        const elPld = document.getElementById('pld-enabled');
        if (elPld) elPld.checked = speculativeSettings.enablePld;

        updateSpeculativeControls();
    } catch (e) {
        console.warn('Could not load speculative settings from localStorage', e);
    }
}

function saveSpeculativeSettings() {
    try {
        const elMtp = document.getElementById('mtp-enabled');
        if (elMtp) speculativeSettings.enableMtp = elMtp.checked;

        const elMtpK = document.getElementById('mtp-k-select');
        if (elMtpK) speculativeSettings.mtpK = parseInt(elMtpK.value, 10) || 0;

        const elTreeMtp = document.getElementById('tree-mtp-enabled');
        if (elTreeMtp) speculativeSettings.enableTreeMtp = elTreeMtp.checked;

        const elTreeNodes = document.getElementById('tree-nodes-select');
        if (elTreeNodes) speculativeSettings.treeNodes = parseInt(elTreeNodes.value, 10) || 2;

        const elPld = document.getElementById('pld-enabled');
        if (elPld) speculativeSettings.enablePld = elPld.checked;

        localStorage.setItem('moecher_enable_mtp', speculativeSettings.enableMtp);
        localStorage.setItem('moecher_mtp_k', speculativeSettings.mtpK);
        localStorage.setItem('moecher_enable_tree_mtp', speculativeSettings.enableTreeMtp);
        localStorage.setItem('moecher_enable_tree_mtp_v2', speculativeSettings.enableTreeMtp);
        localStorage.setItem('moecher_tree_nodes', speculativeSettings.treeNodes);
        localStorage.setItem('moecher_enable_pld', speculativeSettings.enablePld);

        updateSpeculativeControls();
    } catch (e) {
        console.warn('Could not save speculative settings to localStorage', e);
    }
}

function updateSpeculativeControls() {
    const elMtp = document.getElementById('mtp-enabled');
    const elMtpK = document.getElementById('mtp-k-select');
    const elTreeMtp = document.getElementById('tree-mtp-enabled');
    const elTreeNodes = document.getElementById('tree-nodes-select');

    const mtpActive = elMtp ? elMtp.checked : true;
    if (elMtpK) elMtpK.disabled = !mtpActive;
    if (elTreeMtp) elTreeMtp.disabled = !mtpActive;

    const treeActive = mtpActive && (elTreeMtp ? elTreeMtp.checked : true);
    if (elTreeNodes) elTreeNodes.disabled = !treeActive;

    const mtpKCont = document.getElementById('mtp-k-container');
    const treeMtpCont = document.getElementById('tree-mtp-container');
    const treeNodesCont = document.getElementById('tree-nodes-container');

    if (mtpKCont) {
        mtpKCont.style.opacity = mtpActive ? '1' : '0.45';
        mtpKCont.style.pointerEvents = mtpActive ? 'auto' : 'none';
    }
    if (treeMtpCont) {
        treeMtpCont.style.opacity = mtpActive ? '1' : '0.45';
        treeMtpCont.style.pointerEvents = mtpActive ? 'auto' : 'none';
    }
    if (treeNodesCont) {
        treeNodesCont.style.opacity = treeActive ? '1' : '0.45';
        treeNodesCont.style.pointerEvents = treeActive ? 'auto' : 'none';
    }

    const elPld = document.getElementById('pld-enabled');
    const pldActive = elPld ? elPld.checked : false;

    const badge = document.getElementById('speculative-mode-badge');
    if (badge) {
        if (!mtpActive && !pldActive) {
            badge.textContent = 'Spec Off';
            badge.style.color = 'var(--text-secondary, #94a3b8)';
            badge.style.borderColor = 'rgba(148, 163, 184, 0.3)';
            badge.style.background = 'rgba(148, 163, 184, 0.1)';
        } else if (!mtpActive && pldActive) {
            badge.textContent = 'PLD';
            badge.style.color = '#38bdf8';
            badge.style.borderColor = 'rgba(56, 189, 248, 0.35)';
            badge.style.background = 'rgba(56, 189, 248, 0.15)';
        } else if (!treeActive) {
            const kStr = elMtpK && elMtpK.value !== '0' ? `K=${elMtpK.value}` : 'Auto';
            badge.textContent = `MTP (${kStr})`;
            badge.style.color = '#a78bfa';
            badge.style.borderColor = 'rgba(167, 139, 250, 0.35)';
            badge.style.background = 'rgba(167, 139, 250, 0.15)';
        } else {
            const branches = elTreeNodes ? elTreeNodes.value : '2';
            badge.textContent = `Tree (${branches}B)`;
            badge.style.color = '#38bdf8';
            badge.style.borderColor = 'rgba(56, 189, 248, 0.35)';
            badge.style.background = 'rgba(56, 189, 248, 0.15)';
        }
    }
}

let currentPendingAuth = null;

function getUserMessageText(m) {
    if (!m) return '';
    if (typeof m.content === 'string') return m.content;
    if (Array.isArray(m.content)) {
        const textPart = m.content.find(p => p && p.type === 'text' && typeof p.text === 'string');
        return textPart ? textPart.text : '';
    }
    return '';
}

function isMediaSearchQuery(query) {
    if (!query) return false;
    const q = query.toLowerCase();
    // Use word-boundary matching and unambiguous media keywords so technical terms
    // ("deprecated" -> "ep", "ObjectInputStream" -> "stream", "table" -> "tab") never trigger YouTube playback.
    const mediaRe = /\b(?:youtube|youtu\.be|videos?|songs?|music|listen|soundtrack|canto|canzone|canzoni|musica|suona|ascolta|videoclip|trailer|teaser|movie|podcast|concert|concerto|remix|lyrics|cantante|cantautore|orchestra|symphony|discography|chords|vlog|gameplay|music\s+video|official\s+video|play\s+song|play\s+music|play\s+video)\b/i;
    if (mediaRe.test(q)) return true;

    // Check if user explicitly requested media playback in the latest user message
    if (Array.isArray(chatHistory) && chatHistory.length > 0) {
        for (let i = chatHistory.length - 1; i >= 0; i--) {
            const msg = chatHistory[i];
            if (msg.role === 'user') {
                const uContent = getUserMessageText(msg).toLowerCase();
                const userMediaRe = /\b(?:suona|canzone|songs?|music|musica|listen\s+to|ascolta|fammi\s+sentire|fammi\s+ascoltare|metti\s+la\s+canzone|metti\s+il\s+pezzo|youtube|play\s+(?:a\s+)?(?:song|music|video|track))\b/i;
                if (userMediaRe.test(uContent)) {
                    return true;
                }
                break;
            }
        }
    }

    return false;
}

function detectYouTubeSearchIntent(roundContent, round, lastUserMsg, chatHistory) {
    if (agenticSettings.tools['youtube_search'] === false || agenticSettings.fastMediaSearch === false) {
        return null;
    }

    const cleanRound = (roundContent || '').trim();
    const cleanUser = (lastUserMsg || '').trim();

    // 1. Direct model quotation of a song/track to search on YouTube:
    // e.g. "If you’d like, I can search YouTube right now for “Vampires of Time and Memories.” Just say the word..."
    // e.g. "Let me search YouTube for "song title"..."
    const ytQuoteMatch = cleanRound.match(/(?:search\s+youtube|look\s+up\s+on\s+youtube|cerca\s+su\s+youtube|cercare\s+su\s+youtube)(?:\s+right\s+now)?\s+(?:for\s+)?["'“‘]([^"'”’\n]+)["'”’]/i);
    if (ytQuoteMatch && ytQuoteMatch[1].trim().length >= 2) {
        return ytQuoteMatch[1].trim().replace(/[.,!?:;]+$/, '').trim();
    }

    // 2. Model refusal stating it doesn't know / isn't familiar with a song called "..."
    // e.g. "I'm sorry, but I'm not familiar with a song called "Vampire of Diamond Memories." Could you clarify...?"
    const unknownSongMatch = cleanRound.match(/(?:not\s+familiar\s+with|don['’]t\s+know|never\s+heard\s+of|cannot\s+find|non\s+conosco)\s+(?:a\s+)?(?:song|track|piece|music|canzone|brano)\s+(?:called|named|titled|intitolat[ao])?\s*["'“‘]([^"'”’\n.!?]+)["'”’]/i);
    if (unknownSongMatch && unknownSongMatch[1].trim().length >= 2) {
        return unknownSongMatch[1].trim().replace(/[.,!?:;]+$/, '').trim();
    }

    // 3. Model announced it is searching or loading the track now (without emitting tool_call):
    // e.g. "Searching for that now", "Great choice! Loading that now... 🎵", "Let me actually search for that track now", "Searching now..."
    const announcedMediaSearch = /(?:searching|looking|loading|caricando|cercando)\s+(?:for\s+)?(?:that|it|the\s+track|the\s+song|the\s+video|il\s+brano|la\s+canzone|il\s+video)\s+now/i.test(cleanRound) ||
        /(?:loading\s+that\s+now|searching\s+for\s+that\s+now|great\s+choice!\s+loading\s+that\s+now)/i.test(cleanRound) ||
        /(?:let\s+me|allow\s+me\s+to|i['’]ll|i\s+will|i\s+am\s+going\s+to|i['’]m\s+going\s+to)\s+(?:actually\s+)?(?:search|look\s+up|find)\s+(?:for\s+)?(?:that\s+track|that\s+song|that\s+music|youtube|the\s+video|the\s+track|the\s+song)/i.test(cleanRound) ||
        /(?:didn['’]t\s+actually\s+invoke\s+the\s+search\s+tool|mistakenly\s+claimed\s+i\s+was\s+searching|never\s+actually\s+called\s+the\s+search\s+tool)/i.test(cleanRound);

    if (announcedMediaSearch) {
        // First check if quotes in roundContent have a track name
        const anyQuote = cleanRound.match(/["'“‘]([^"'”’\n]{3,60})["'”’]/);
        if (anyQuote && anyQuote[1] && !/(?:youtube|tool|function|search|loading)/i.test(anyQuote[1])) {
            return anyQuote[1].trim();
        }
        // Next check if current user message is a valid query
        if (cleanUser && cleanUser.length >= 2 && !/^(?:did\s+you|why|do\s+it|yes|ok|sure|please|what)/i.test(cleanUser)) {
            return cleanUser.replace(/^(?:now\s+)?(?:play|listen(?:\s+to)?|put\s+on|suona|metti)\s+/i, '').trim();
        }
        // Check prior user messages in chatHistory
        if (Array.isArray(chatHistory)) {
            for (let i = chatHistory.length - 1; i >= 0; i--) {
                const m = chatHistory[i];
                if (m.role === 'user') {
                    let prev = getUserMessageText(m).trim();
                    if (prev.length >= 3 && !/^(?:did\s+you|why|do\s+it|yes|ok|sure|please|hello|hi)/i.test(prev)) {
                        return prev.replace(/^(?:now\s+)?(?:play|listen(?:\s+to)?|put\s+on|suona|metti)\s+/i, '').trim();
                    }
                }
            }
        }
    }

    // 4. User explicitly commanded playback in Round 1 and model did not call youtube_search:
    // e.g. "Now play Vampire of diamond memories", "play no one knows of Queens of Destiny", "metti i coldplay", "can you play ..."
    if (round === 1 && cleanUser) {
        const playCommandMatch = cleanUser.match(/^(?:now\s+)?(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?(?:per\s+favore\s+)?(?:puoi\s+)?(?:play|listen(?:\s+to)?|put\s+on|suona|metti|riproduci|fammi\s+sentire|fammi\s+ascoltare|cerca\s+su\s+youtube|search\s+youtube\s+for)\s+(.+)/i);
        if (playCommandMatch && playCommandMatch[1]) {
            let extracted = playCommandMatch[1].trim();
            extracted = extracted.replace(/^["'“‘]|["'”’]$/g, '').trim();
            if (extracted.length >= 2) {
                return extracted;
            }
        }
        const wantToListenMatch = cleanUser.match(/(?:i\s+want\s+to\s+(?:listen\s+to|hear)|vorrei\s+(?:ascoltare|sentire))\s+(.+)/i);
        if (wantToListenMatch && wantToListenMatch[1]) {
            let extracted = wantToListenMatch[1].trim();
            extracted = extracted.replace(/^["'“‘]|["'”’]$/g, '').trim();
            if (extracted.length >= 2) {
                return extracted;
            }
        }
    }

    // 5. Follow-up song title when previous assistant message was discussing music/playback:
    if (round === 1 && cleanUser && cleanUser.split(/\s+/).length <= 8 && !/^(?:why|how|what|who|where|when|can|could|is|are|perché|cosa|chi|come)\b/i.test(cleanUser)) {
        if (Array.isArray(chatHistory) && chatHistory.length >= 2) {
            const prevAsst = chatHistory.slice(-1)[0];
            if (prevAsst && prevAsst.role === 'assistant') {
                const prevText = typeof prevAsst.content === 'string' ? prevAsst.content : '';
                if (/(?:song|track|music|artist|album|youtube|preview|vampire|vampyre|canzone|brano|suonare|ascoltare)/i.test(prevText)) {
                    return cleanUser;
                }
            }
        }
    }

    return null;
}

function loadAgenticSettings() {
    try {
        const savedTimeout = localStorage.getItem('moecher_agentic_timeout');
        if (savedTimeout) agenticSettings.timeoutSec = parseInt(savedTimeout, 10) || 60;

        const savedBoundary = localStorage.getItem('moecher_agentic_boundary');
        if (savedBoundary !== null) agenticSettings.boundaryEnforced = savedBoundary === 'true';

        const savedAuth = localStorage.getItem('moecher_agentic_require_auth');
        if (savedAuth !== null) agenticSettings.requireAuth = savedAuth === 'true';

        const savedMaxTurns = localStorage.getItem('moecher_agentic_max_turns');
        if (savedMaxTurns !== null) agenticSettings.maxTurns = parseInt(savedMaxTurns, 10);

        const savedMaxToolRounds = localStorage.getItem('moecher_agentic_max_tool_rounds');
        if (savedMaxToolRounds !== null) agenticSettings.maxToolRounds = parseInt(savedMaxToolRounds, 10) || 25;
        if (!localStorage.getItem('moecher_agentic_max_rounds_v2')) {
            localStorage.setItem('moecher_agentic_max_rounds_v2', '1');
            if (!agenticSettings.maxToolRounds || agenticSettings.maxToolRounds <= 10) {
                agenticSettings.maxToolRounds = 25;
                localStorage.setItem('moecher_agentic_max_tool_rounds', '25');
            }
        }

        const savedCompactTools = localStorage.getItem('moecher_agentic_compact_tools');
        if (savedCompactTools !== null) agenticSettings.compactToolOutputs = savedCompactTools === 'true';

        const savedOmitReasoning = localStorage.getItem('moecher_agentic_omit_reasoning');
        if (savedOmitReasoning !== null) agenticSettings.omitPastReasoning = savedOmitReasoning === 'true';

        const savedProvider = localStorage.getItem('moecher_search_provider');
        if (savedProvider) agenticSettings.searchProvider = savedProvider;

        const savedTavilyKey = localStorage.getItem('moecher_tavily_api_key');
        if (savedTavilyKey) agenticSettings.tavilyApiKey = savedTavilyKey;

        const savedSearxngUrl = localStorage.getItem('moecher_searxng_url');
        if (savedSearxngUrl) agenticSettings.searxngUrl = savedSearxngUrl;

        const savedBraveKey = localStorage.getItem('moecher_brave_api_key');
        if (savedBraveKey) agenticSettings.braveApiKey = savedBraveKey;

        const savedSerperKey = localStorage.getItem('moecher_serper_api_key');
        if (savedSerperKey) agenticSettings.serperApiKey = savedSerperKey;

        const savedGoogleKey = localStorage.getItem('moecher_google_api_key');
        if (savedGoogleKey) agenticSettings.googleApiKey = savedGoogleKey;

        const savedGoogleCx = localStorage.getItem('moecher_google_cx');
        if (savedGoogleCx) agenticSettings.googleCx = savedGoogleCx;

        const savedFastMedia = localStorage.getItem('moecher_fast_media_search');
        if (savedFastMedia !== null) agenticSettings.fastMediaSearch = savedFastMedia === 'true';
        else agenticSettings.fastMediaSearch = true;

        const savedPaths = localStorage.getItem('moecher_agentic_auth_paths');
        if (savedPaths) {
            try { agenticSettings.authorizedPaths = JSON.parse(savedPaths); } catch (e) { }
        }

        const savedTools = localStorage.getItem('moecher_agentic_tools');
        if (savedTools) {
            try { Object.assign(agenticSettings.tools, JSON.parse(savedTools)); } catch (e) { }
        }
    } catch (e) {
        console.warn('Could not load agentic settings from localStorage', e);
    }
}

function saveAgenticSettings() {
    try {
        localStorage.setItem('moecher_agentic_timeout', agenticSettings.timeoutSec);
        localStorage.setItem('moecher_agentic_boundary', agenticSettings.boundaryEnforced);
        localStorage.setItem('moecher_agentic_require_auth', agenticSettings.requireAuth);
        localStorage.setItem('moecher_agentic_max_turns', agenticSettings.maxTurns);
        localStorage.setItem('moecher_agentic_max_tool_rounds', agenticSettings.maxToolRounds || 25);
        localStorage.setItem('moecher_agentic_compact_tools', agenticSettings.compactToolOutputs);
        localStorage.setItem('moecher_agentic_omit_reasoning', agenticSettings.omitPastReasoning);
        localStorage.setItem('moecher_search_provider', agenticSettings.searchProvider || 'tavily');
        localStorage.removeItem('moecher_tavily_api_key');
        localStorage.setItem('moecher_searxng_url', agenticSettings.searxngUrl || 'https://searx.be');
        localStorage.removeItem('moecher_brave_api_key');
        localStorage.removeItem('moecher_serper_api_key');
        localStorage.removeItem('moecher_google_api_key');
        localStorage.setItem('moecher_google_cx', agenticSettings.googleCx || '');
        localStorage.setItem('moecher_fast_media_search', agenticSettings.fastMediaSearch !== false);
        localStorage.setItem('moecher_agentic_auth_paths', JSON.stringify(agenticSettings.authorizedPaths));
        localStorage.setItem('moecher_agentic_tools', JSON.stringify(agenticSettings.tools));
    } catch (e) {
        console.warn('Could not save agentic settings to localStorage', e);
    }
}

function toggleKeyVisibility(inputId, iconId) {
    const input = document.getElementById(inputId);
    const icon = document.getElementById(iconId);
    if (!input || !icon) return;
    if (input.classList.contains('revealed')) {
        input.classList.remove('revealed');
        input.style.webkitTextSecurity = 'disc';
        icon.textContent = 'visibility';
    } else {
        input.classList.add('revealed');
        input.style.webkitTextSecurity = 'none';
        icon.textContent = 'visibility_off';
    }
}

function toggleGoogleKeyVisibility() {
    toggleKeyVisibility('google-api-key-input', 'google-key-visibility-icon');
}

function updateSearchProviderStatusBadge(configured) {
    const badge = document.getElementById('search-provider-status-badge');
    if (!badge) return;
    const provider = agenticSettings.searchProvider || 'tavily';

    let isReady = false;
    let label = 'Configured';
    if (provider === 'duckduckgo' || provider === 'ddg') {
        isReady = true;
        label = 'DuckDuckGo Ready (Zero-Config)';
    } else if (provider === 'searxng') {
        isReady = !!(agenticSettings.searxngUrl && agenticSettings.searxngUrl.trim());
        label = isReady ? 'Zero-Config Ready' : 'URL Required';
    } else if (provider === 'tavily') {
        isReady = !!(agenticSettings.tavilyApiKey && agenticSettings.tavilyApiKey.trim());
        label = isReady ? 'Tavily Ready' : 'Key Required';
    } else if (provider === 'brave') {
        isReady = !!(agenticSettings.braveApiKey && agenticSettings.braveApiKey.trim());
        label = isReady ? 'Brave Ready' : 'Key Required';
    } else if (provider === 'serper') {
        isReady = !!(agenticSettings.serperApiKey && agenticSettings.serperApiKey.trim());
        label = isReady ? 'Serper Ready' : 'Key Required';
    } else if (provider === 'google') {
        isReady = !!(agenticSettings.googleApiKey && agenticSettings.googleCx);
        label = isReady ? 'Google Ready' : 'Key/CX Required';
    }

    if (configured !== undefined && typeof configured === 'boolean') {
        isReady = configured;
    }

    if (isReady) {
        badge.textContent = label;
        badge.style.background = 'rgba(34, 197, 94, 0.2)';
        badge.style.color = '#4ade80';
    } else {
        badge.textContent = label;
        badge.style.background = 'rgba(239, 68, 68, 0.2)';
        badge.style.color = '#f87171';
    }
}

function updateGoogleSearchStatusBadge(isConfigured) {
    updateSearchProviderStatusBadge(isConfigured);
}

function onSearchProviderChange(targetProvider) {
    const select = document.getElementById('search-provider-select');
    const provider = targetProvider || (select ? select.value : 'tavily');
    agenticSettings.searchProvider = provider;
    if (select && select.value !== provider) {
        select.value = provider;
    }

    const providers = ['duckduckgo', 'tavily', 'searxng', 'brave', 'serper', 'google'];
    providers.forEach(p => {
        const sec = document.getElementById(`provider-section-${p}`);
        if (sec) {
            sec.style.display = (p === provider) ? 'block' : 'none';
        }
    });

    saveAgenticSettings();
    updateSearchProviderStatusBadge();
}

function saveSearchProviderSettingsUI() {
    const select = document.getElementById('search-provider-select');
    const tavilyInput = document.getElementById('tavily-api-key-input');
    const searxngInput = document.getElementById('searxng-url-input');
    const braveInput = document.getElementById('brave-api-key-input');
    const serperInput = document.getElementById('serper-api-key-input');
    const googleKeyInput = document.getElementById('google-api-key-input');
    const googleCxInput = document.getElementById('google-cx-input');
    const fastMediaToggle = document.getElementById('fast-media-search-toggle');
    const saveMsg = document.getElementById('search-provider-save-msg');

    const provider = select ? select.value : (agenticSettings.searchProvider || 'tavily');
    const tavilyKey = tavilyInput ? tavilyInput.value.trim() : '';
    const searxngUrl = searxngInput ? searxngInput.value.trim() : 'https://searx.be';
    const braveKey = braveInput ? braveInput.value.trim() : '';
    const serperKey = serperInput ? serperInput.value.trim() : '';
    const googleKey = googleKeyInput ? googleKeyInput.value.trim() : '';
    const googleCx = googleCxInput ? googleCxInput.value.trim() : '';
    const fastMedia = fastMediaToggle ? fastMediaToggle.checked : (agenticSettings.fastMediaSearch !== false);

    agenticSettings.searchProvider = provider;
    agenticSettings.tavilyApiKey = tavilyKey;
    agenticSettings.searxngUrl = searxngUrl;
    agenticSettings.braveApiKey = braveKey;
    agenticSettings.serperApiKey = serperKey;
    agenticSettings.googleApiKey = googleKey;
    agenticSettings.googleCx = googleCx;
    agenticSettings.fastMediaSearch = fastMedia;

    saveAgenticSettings();

    // Sync to backend server
    fetch(`${getApiBase()}/api/settings/search_provider`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            search_provider: provider,
            tavily_api_key: tavilyKey,
            searxng_url: searxngUrl,
            brave_api_key: braveKey,
            serper_api_key: serperKey,
            google_search_api_key: googleKey,
            google_search_cx: googleCx,
            fast_media_search: fastMedia
        })
    })
    .then(r => r.json())
    .then(data => {
        if (tavilyInput) tavilyInput.value = '';
        if (braveInput) braveInput.value = '';
        if (serperInput) serperInput.value = '';
        if (googleKeyInput) googleKeyInput.value = '';
        agenticSettings.tavilyApiKey = '';
        agenticSettings.braveApiKey = '';
        agenticSettings.serperApiKey = '';
        agenticSettings.googleApiKey = '';
        fetchSearchProviderSettings();
        updateSearchProviderStatusBadge(data.configured);
        if (saveMsg) {
            saveMsg.style.display = 'inline';
            saveMsg.textContent = 'Saved to server & browser!';
            setTimeout(() => { saveMsg.style.display = 'none'; }, 3000);
        }
    })
    .catch(() => {
        updateSearchProviderStatusBadge();
        if (saveMsg) {
            saveMsg.style.display = 'inline';
            saveMsg.textContent = 'Saved to browser!';
            setTimeout(() => { saveMsg.style.display = 'none'; }, 3000);
        }
    });
}

const webToolNames = ['web_search', 'youtube_search', 'fetch_url', 'google_search', 'create_3d_model', 'minnie_express'];
const localToolNames = ['read_file', 'list_directory', 'search_files', 'write_file', 'edit_file', 'execute_command'];

function syncMasterCheckboxes() {
    const masterWebToggle = document.getElementById('tool-master-web');
    const masterLocalToggle = document.getElementById('tool-master-local');
    if (masterWebToggle) {
        masterWebToggle.checked = webToolNames.some(t => agenticSettings.tools[t] !== false);
    }
    if (masterLocalToggle) {
        masterLocalToggle.checked = localToolNames.some(t => agenticSettings.tools[t] !== false);
    }
}

function syncFastMediaSearchToggle(enabled) {
    agenticSettings.fastMediaSearch = !!enabled;
    agenticSettings.tools['youtube_search'] = !!enabled;

    const sidebarToggle = document.getElementById('sidebar-fast-media-search');
    const panelToggle = document.getElementById('fast-media-search-toggle');
    const ytCb = document.getElementById('tool-enable-youtube-search');

    if (sidebarToggle) sidebarToggle.checked = !!enabled;
    if (panelToggle) panelToggle.checked = !!enabled;
    if (ytCb) ytCb.checked = !!enabled;

    syncMasterCheckboxes();
    saveAgenticSettings();
    syncToolSettingsWithBackend();

    // Sync to backend server
    fetch(`${getApiBase()}/api/settings/search_provider`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            fast_media_search: !!enabled
        })
    }).catch(() => {});
}

function onFastMediaSearchToggleChange() {
    const panelToggle = document.getElementById('fast-media-search-toggle');
    syncFastMediaSearchToggle(panelToggle ? panelToggle.checked : true);
}

function saveGoogleSearchCredentialsUI() {
    saveSearchProviderSettingsUI();
}

function fetchSearchProviderSettings() {
    fetch(`${getApiBase()}/api/settings/search_provider`)
        .then(r => r.json())
        .then(data => {
            if (data) {
                if (data.search_provider) {
                    agenticSettings.searchProvider = data.search_provider;
                }
                if (data.searxng_url) {
                    agenticSettings.searxngUrl = data.searxng_url;
                }
                if (data.google_search_cx) {
                    agenticSettings.googleCx = data.google_search_cx;
                }
                if (data.fast_media_search !== undefined) {
                    agenticSettings.fastMediaSearch = !!data.fast_media_search;
                }

                // Update UI inputs
                const select = document.getElementById('search-provider-select');
                if (select && data.search_provider) select.value = data.search_provider;

                const applyMaskedPlaceholder = (el, isSet, masked, fallback) => {
                    if (!el) return;
                    if (!el.value) {
                        el.placeholder = isSet ? `Saved (${masked || '••••••••'}) — paste new key to replace` : fallback;
                    }
                };
                const tavilyInput = document.getElementById('tavily-api-key-input');
                applyMaskedPlaceholder(tavilyInput, !!data.tavily_api_key_set, data.tavily_api_key_masked, 'tvly-... (paste Tavily API key)');

                const searxngInput = document.getElementById('searxng-url-input');
                if (searxngInput && (data.searxng_url || agenticSettings.searxngUrl)) {
                    searxngInput.value = data.searxng_url || agenticSettings.searxngUrl;
                }

                const braveInput = document.getElementById('brave-api-key-input');
                applyMaskedPlaceholder(braveInput, !!data.brave_api_key_set, data.brave_api_key_masked, 'BSA... (paste Brave Search API key)');

                const serperInput = document.getElementById('serper-api-key-input');
                applyMaskedPlaceholder(serperInput, !!data.serper_api_key_set, data.serper_api_key_masked, 'Paste Serper.dev API key');

                const googleKeyInput = document.getElementById('google-api-key-input');
                applyMaskedPlaceholder(googleKeyInput, !!data.google_search_api_key_set, data.google_search_api_key_masked, 'AIza... (paste Google API key)');

                const googleCxInput = document.getElementById('google-cx-input');
                if (googleCxInput && (data.google_search_cx || agenticSettings.googleCx)) {
                    googleCxInput.value = data.google_search_cx || agenticSettings.googleCx;
                }

                const fastMediaToggle = document.getElementById('fast-media-search-toggle');
                if (fastMediaToggle) fastMediaToggle.checked = agenticSettings.fastMediaSearch !== false;
                const sidebarFastMediaToggle = document.getElementById('sidebar-fast-media-search');
                if (sidebarFastMediaToggle) sidebarFastMediaToggle.checked = agenticSettings.fastMediaSearch !== false;

                onSearchProviderChange(agenticSettings.searchProvider);
                updateSearchProviderStatusBadge(data.configured);
            }
        })
        .catch(() => {
            const fastMediaToggle = document.getElementById('fast-media-search-toggle');
            if (fastMediaToggle) fastMediaToggle.checked = agenticSettings.fastMediaSearch !== false;
            const sidebarFastMediaToggle = document.getElementById('sidebar-fast-media-search');
            if (sidebarFastMediaToggle) sidebarFastMediaToggle.checked = agenticSettings.fastMediaSearch !== false;
            onSearchProviderChange(agenticSettings.searchProvider);
            updateSearchProviderStatusBadge();
        });
}

function fetchGoogleSearchSettings() {
    fetchSearchProviderSettings();
}

function initAgenticSettingsUI() {
    loadAgenticSettings();

    // Timeout slider & input sync
    const slider = document.getElementById('agentic-timeout-slider');
    const input = document.getElementById('agentic-timeout-input');
    if (slider && input) {
        slider.value = agenticSettings.timeoutSec;
        input.value = agenticSettings.timeoutSec;

        slider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value, 10);
            input.value = val;
            agenticSettings.timeoutSec = val;
            saveAgenticSettings();
        });

        input.addEventListener('input', (e) => {
            let val = parseInt(e.target.value, 10);
            if (isNaN(val) || val < 5) val = 5;
            if (val > 600) val = 600;
            slider.value = Math.min(val, 300);
            agenticSettings.timeoutSec = val;
            saveAgenticSettings();
        });
    }

    // Context Optimization UI (Right Panel & Left Sidebar sync)
    const maxTurnsSlider = document.getElementById('agentic-max-turns-slider');
    const maxTurnsInput = document.getElementById('agentic-max-turns-input');
    const sideMaxTurnsSlider = document.getElementById('sidebar-max-turns-slider');
    const sideMaxTurnsVal = document.getElementById('sidebar-max-turns-val');

    const updateMaxTurnsUI = (val) => {
        agenticSettings.maxTurns = val;
        if (maxTurnsSlider) maxTurnsSlider.value = Math.min(val, 32);
        if (maxTurnsInput) maxTurnsInput.value = val;
        if (sideMaxTurnsSlider) sideMaxTurnsSlider.value = Math.min(val, 32);
        if (sideMaxTurnsVal) sideMaxTurnsVal.textContent = val === 0 ? 'Unlimited' : val;
        saveAgenticSettings();
    };

    updateMaxTurnsUI(agenticSettings.maxTurns);

    if (maxTurnsSlider) {
        maxTurnsSlider.addEventListener('input', (e) => updateMaxTurnsUI(parseInt(e.target.value, 10)));
    }
    if (maxTurnsInput) {
        maxTurnsInput.addEventListener('input', (e) => {
            let val = parseInt(e.target.value, 10);
            if (isNaN(val) || val < 0) val = 0;
            if (val > 64) val = 64;
            updateMaxTurnsUI(val);
        });
    }
    if (sideMaxTurnsSlider) {
        sideMaxTurnsSlider.addEventListener('input', (e) => updateMaxTurnsUI(parseInt(e.target.value, 10)));
    }

    // Max Tool Rounds UI (Right Panel & Left Sidebar sync)
    const maxRoundsSlider = document.getElementById('agentic-max-rounds-slider');
    const maxRoundsInput = document.getElementById('agentic-max-rounds-input');
    const sideMaxRoundsSlider = document.getElementById('sidebar-max-tool-rounds-slider');
    const sideMaxRoundsVal = document.getElementById('sidebar-max-tool-rounds-val');

    const updateMaxToolRoundsUI = (val) => {
        agenticSettings.maxToolRounds = val;
        if (maxRoundsSlider) maxRoundsSlider.value = Math.min(val, 150);
        if (maxRoundsInput) maxRoundsInput.value = val;
        if (sideMaxRoundsSlider) sideMaxRoundsSlider.value = Math.min(val, 150);
        if (sideMaxRoundsVal) sideMaxRoundsVal.textContent = val;
        saveAgenticSettings();
    };

    updateMaxToolRoundsUI(agenticSettings.maxToolRounds || 25);

    if (maxRoundsSlider) {
        maxRoundsSlider.addEventListener('input', (e) => updateMaxToolRoundsUI(parseInt(e.target.value, 10)));
    }
    if (maxRoundsInput) {
        maxRoundsInput.addEventListener('input', (e) => {
            let val = parseInt(e.target.value, 10);
            if (isNaN(val) || val < 1) val = 1;
            if (val > 200) val = 200;
            updateMaxToolRoundsUI(val);
        });
    }
    if (sideMaxRoundsSlider) {
        sideMaxRoundsSlider.addEventListener('input', (e) => updateMaxToolRoundsUI(parseInt(e.target.value, 10)));
    }

    // Compact Tools Toggles
    const compactToolsToggle = document.getElementById('agentic-compact-tools');
    const sideCompactToolsToggle = document.getElementById('sidebar-compact-tools');
    const updateCompactToolsUI = (checked) => {
        agenticSettings.compactToolOutputs = checked;
        if (compactToolsToggle) compactToolsToggle.checked = checked;
        if (sideCompactToolsToggle) sideCompactToolsToggle.checked = checked;
        saveAgenticSettings();
    };

    updateCompactToolsUI(agenticSettings.compactToolOutputs !== false);

    if (compactToolsToggle) {
        compactToolsToggle.addEventListener('change', (e) => updateCompactToolsUI(e.target.checked));
    }
    if (sideCompactToolsToggle) {
        sideCompactToolsToggle.addEventListener('change', (e) => updateCompactToolsUI(e.target.checked));
    }

    // Omit Reasoning Toggles
    const omitReasoningToggle = document.getElementById('agentic-omit-reasoning');
    const sideOmitReasoningToggle = document.getElementById('sidebar-omit-reasoning');
    const updateOmitReasoningUI = (checked) => {
        agenticSettings.omitPastReasoning = checked;
        if (omitReasoningToggle) omitReasoningToggle.checked = checked;
        if (sideOmitReasoningToggle) sideOmitReasoningToggle.checked = checked;
        saveAgenticSettings();
    };

    updateOmitReasoningUI(agenticSettings.omitPastReasoning !== false);

    if (omitReasoningToggle) {
        omitReasoningToggle.addEventListener('change', (e) => updateOmitReasoningUI(e.target.checked));
    }
    if (sideOmitReasoningToggle) {
        sideOmitReasoningToggle.addEventListener('change', (e) => updateOmitReasoningUI(e.target.checked));
    }

    // Bypass KV Cache Toggle (for benchmarking cold prefill speed)
    const bypassKvToggle = document.getElementById('agentic-bypass-kv-cache');
    if (bypassKvToggle) {
        bypassKvToggle.checked = !!agenticSettings.bypassKvCache;
        bypassKvToggle.addEventListener('change', (e) => {
            agenticSettings.bypassKvCache = e.target.checked;
            saveAgenticSettings();
        });
    }

    // Boundary & Auth Toggles
    const boundaryToggle = document.getElementById('agentic-boundary-enforced');
    if (boundaryToggle) {
        boundaryToggle.checked = agenticSettings.boundaryEnforced;
        boundaryToggle.addEventListener('change', (e) => {
            agenticSettings.boundaryEnforced = e.target.checked;
            saveAgenticSettings();
        });
    }

    const requireAuthToggle = document.getElementById('agentic-require-auth');
    if (requireAuthToggle) {
        requireAuthToggle.checked = agenticSettings.requireAuth;
        requireAuthToggle.addEventListener('change', (e) => {
            agenticSettings.requireAuth = e.target.checked;
            saveAgenticSettings();
        });
    }

    const verifyPocToggle = document.getElementById('agentic-verify-poc');
    if (verifyPocToggle) {
        verifyPocToggle.checked = !!agenticSettings.verifyPoc;
        verifyPocToggle.addEventListener('change', (e) => {
            agenticSettings.verifyPoc = e.target.checked;
            saveAgenticSettings();
        });
    }

    // Tool Checkboxes and Master Toggles
    const masterWebToggle = document.getElementById('tool-master-web');
    const masterLocalToggle = document.getElementById('tool-master-local');

    const toolCheckboxes = {
        read_file: document.getElementById('tool-enable-read'),
        list_directory: document.getElementById('tool-enable-list-dir'),
        search_files: document.getElementById('tool-enable-search-files'),
        write_file: document.getElementById('tool-enable-write'),
        edit_file: document.getElementById('tool-enable-edit'),
        execute_command: document.getElementById('tool-enable-command'),
        web_search: document.getElementById('tool-enable-web-search'),
        youtube_search: document.getElementById('tool-enable-youtube-search'),
        google_search: document.getElementById('tool-enable-google-search'),
        fetch_url: document.getElementById('tool-enable-fetch'),
        create_3d_model: document.getElementById('tool-enable-3d-model'),
        minnie_express: document.getElementById('tool-enable-minnie-express')
    };

    if (masterWebToggle) {
        masterWebToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            webToolNames.forEach(t => {
                agenticSettings.tools[t] = val;
                if (toolCheckboxes[t]) toolCheckboxes[t].checked = val;
            });
            agenticSettings.fastMediaSearch = val;
            const sidebarToggle = document.getElementById('sidebar-fast-media-search');
            const panelToggle = document.getElementById('fast-media-search-toggle');
            if (sidebarToggle) sidebarToggle.checked = val;
            if (panelToggle) panelToggle.checked = val;
            saveAgenticSettings();
            syncToolSettingsWithBackend();
        });
    }

    if (masterLocalToggle) {
        masterLocalToggle.addEventListener('change', (e) => {
            const val = e.target.checked;
            localToolNames.forEach(t => {
                agenticSettings.tools[t] = val;
                if (toolCheckboxes[t]) toolCheckboxes[t].checked = val;
            });
            saveAgenticSettings();
            syncToolSettingsWithBackend();
        });
    }

    Object.entries(toolCheckboxes).forEach(([toolName, cb]) => {
        if (cb) {
            cb.checked = agenticSettings.tools[toolName] !== false;
            cb.addEventListener('change', (e) => {
                agenticSettings.tools[toolName] = e.target.checked;
                if (toolName === 'youtube_search') {
                    agenticSettings.fastMediaSearch = e.target.checked;
                    const sidebarToggle = document.getElementById('sidebar-fast-media-search');
                    const panelToggle = document.getElementById('fast-media-search-toggle');
                    if (sidebarToggle) sidebarToggle.checked = e.target.checked;
                    if (panelToggle) panelToggle.checked = e.target.checked;
                }
                syncMasterCheckboxes();
                saveAgenticSettings();
                syncToolSettingsWithBackend();
            });
        }
    });

    if (webRetrievalEnabled) {
        webRetrievalEnabled.addEventListener('change', () => {
            syncToolSettingsWithBackend();
        });
    }

    syncMasterCheckboxes();

    // Enter key on path input
    const pathInput = document.getElementById('agentic-new-path-input');
    if (pathInput) {
        pathInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                addAuthorizedPath();
            }
        });
    }

    // Populate search inputs
    const tavilyKeyInput = document.getElementById('tavily-api-key-input');
    if (tavilyKeyInput && agenticSettings.tavilyApiKey) {
        tavilyKeyInput.value = agenticSettings.tavilyApiKey;
    }
    const searxngUrlInput = document.getElementById('searxng-url-input');
    if (searxngUrlInput && agenticSettings.searxngUrl) {
        searxngUrlInput.value = agenticSettings.searxngUrl;
    }
    const braveKeyInput = document.getElementById('brave-api-key-input');
    if (braveKeyInput && agenticSettings.braveApiKey) {
        braveKeyInput.value = agenticSettings.braveApiKey;
    }
    const serperKeyInput = document.getElementById('serper-api-key-input');
    if (serperKeyInput && agenticSettings.serperApiKey) {
        serperKeyInput.value = agenticSettings.serperApiKey;
    }
    const keyInput = document.getElementById('google-api-key-input');
    if (keyInput && agenticSettings.googleApiKey) {
        keyInput.value = agenticSettings.googleApiKey;
    }
    const cxInput = document.getElementById('google-cx-input');
    if (cxInput && agenticSettings.googleCx) {
        cxInput.value = agenticSettings.googleCx;
    }

    const fastMediaToggle = document.getElementById('fast-media-search-toggle');
    const sidebarFastMediaToggle = document.getElementById('sidebar-fast-media-search');
    if (fastMediaToggle) {
        fastMediaToggle.checked = agenticSettings.fastMediaSearch !== false;
        fastMediaToggle.addEventListener('change', (e) => syncFastMediaSearchToggle(e.target.checked));
    }
    if (sidebarFastMediaToggle) {
        sidebarFastMediaToggle.checked = agenticSettings.fastMediaSearch !== false;
        sidebarFastMediaToggle.addEventListener('change', (e) => syncFastMediaSearchToggle(e.target.checked));
    }

    onSearchProviderChange(agenticSettings.searchProvider);
    renderAuthorizedPathsTags();
    fetchWorkspaceInfo();
    fetchSearchProviderSettings();
}

function fetchWorkspaceInfo() {
    fetch(`${getApiBase()}/v1/workspace`)
        .then(res => res.json())
        .then(data => {
            if (data && data.workspace_directory) {
                agenticSettings.workspaceDir = data.workspace_directory;
                const pathBox = document.getElementById('agentic-workspace-path');
                if (pathBox) pathBox.textContent = data.workspace_directory;
                const authModalWs = document.getElementById('auth-modal-workspace');
                if (authModalWs) authModalWs.textContent = data.workspace_directory;
            }
        })
        .catch(() => {
            const pathBox = document.getElementById('agentic-workspace-path');
            if (pathBox) pathBox.textContent = 'Active Working Directory';
        });
}

function renderAuthorizedPathsTags() {
    const container = document.getElementById('agentic-path-tags');
    if (!container) return;

    if (!agenticSettings.authorizedPaths || agenticSettings.authorizedPaths.length === 0) {
        container.innerHTML = '<span style="font-size:0.75rem; color:#80868B; font-style:italic;">No external paths authorized yet. Files outside workspace are protected.</span>';
        return;
    }

    let html = '';
    agenticSettings.authorizedPaths.forEach((p, idx) => {
        html += `
            <div class="agentic-path-chip">
                <span>${escapeHtml(p)}</span>
                <button type="button" class="remove-path-btn" onclick="removeAuthorizedPath(${idx})" title="Remove Authorization">
                    <span class="material-symbols-outlined">close</span>
                </button>
            </div>
        `;
    });
    container.innerHTML = html;
}

async function syncAuthorizedPathsFromServer() {
    try {
        const res = await fetch(`${getApiBase()}/api/workspace/authorize`);
        if (!res.ok) return;
        const data = await res.json();
        if (data && Array.isArray(data.authorized_paths)) {
            agenticSettings.authorizedPaths = data.authorized_paths;
            saveAgenticSettings();
            renderAuthorizedPathsTags();
        }
    } catch (e) {}
}

window.addEventListener('DOMContentLoaded', () => {
    setTimeout(() => { syncAuthorizedPathsFromServer(); }, 150);
});

async function addAuthorizedPath() {
    const input = document.getElementById('agentic-new-path-input');
    if (!input) return;
    const path = input.value.trim();
    if (!path) return;

    try {
        const res = await fetch(`${getApiBase()}/api/workspace/authorize`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ path, persist: true })
        });
        const data = await res.json();
        if (!res.ok) {
            alert(data.error || 'Failed to authorize external path on server.');
            return;
        }
        if (Array.isArray(data.authorized_paths)) {
            agenticSettings.authorizedPaths = data.authorized_paths;
        } else if (!agenticSettings.authorizedPaths.includes(data.authorized_path || path)) {
            agenticSettings.authorizedPaths.push(data.authorized_path || path);
        }
        saveAgenticSettings();
        renderAuthorizedPathsTags();
        input.value = '';
    } catch (e) {
        console.warn('Failed to authorize path on server:', e);
    }
}

async function removeAuthorizedPath(idx) {
    if (idx >= 0 && idx < agenticSettings.authorizedPaths.length) {
        const removedPath = agenticSettings.authorizedPaths[idx];
        try {
            const res = await fetch(`${getApiBase()}/api/workspace/authorize`, {
                method: 'DELETE',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ path: removedPath })
            });
            const data = await res.json();
            if (res.ok && Array.isArray(data.authorized_paths)) {
                agenticSettings.authorizedPaths = data.authorized_paths;
            } else {
                agenticSettings.authorizedPaths.splice(idx, 1);
            }
        } catch (e) {
            agenticSettings.authorizedPaths.splice(idx, 1);
        }
        saveAgenticSettings();
        renderAuthorizedPathsTags();
    }
}

// Built-in tool definitions builder (sends lightweight tool name list to backend)
function getActiveToolsPayload() {
    if (window.serverToolsDisabled) return [];
    const isWebRetrieval = webRetrievalEnabled ? webRetrievalEnabled.checked : true;
    const knownTools = ['web_search', 'youtube_search', 'google_search', 'fetch_url', 'create_3d_model', 'minnie_express', 'read_file', 'list_directory', 'search_files', 'write_file', 'edit_file', 'execute_command'];

    const activeList = knownTools.filter(name => {
        if ((name === 'web_search' || name === 'youtube_search' || name === 'google_search' || name === 'fetch_url') && !isWebRetrieval) {
            return false;
        }
        if (name === 'youtube_search' && agenticSettings.fastMediaSearch === false) {
            return false;
        }
        return agenticSettings.tools[name] !== false;
    });

    // If web_search is active, avoid sending duplicate google_search tool to prevent tool bouncing
    if (activeList.includes('web_search')) {
        const gIdx = activeList.indexOf('google_search');
        if (gIdx !== -1) activeList.splice(gIdx, 1);
    }

    return activeList;
}

// ============================================================================
// System Prompt & Dynamic Tooling Prefix Synchronization
// ============================================================================

function setSystemPromptSyncStatus(status, text) {
    const el = document.getElementById('system-prompt-sync-status');
    if (!el) return;
    if (status === 'syncing') {
        el.innerHTML = `<span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #eab308;"></span> ${text || 'Updating engine prefix...'}`;
    } else if (status === 'synced') {
        el.innerHTML = `<span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #22c55e;"></span> ${text || 'Synced with engine'}`;
    } else if (status === 'error') {
        el.innerHTML = `<span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #ef4444;"></span> ${text || 'Sync error'}`;
    } else {
        el.innerHTML = `<span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #3b82f6;"></span> ${text || status}`;
    }
}

let isSyncingSystemPrompt = false;
let systemPromptDebounceTimer = null;
let toolSyncDebounceTimer = null;
let lastServerInstanceId = null;

function renderServerRestartNotice() {
    if (document.getElementById('server-reboot-notice')) return;
    const noticeDiv = document.createElement('div');
    noticeDiv.id = 'server-reboot-notice';
    noticeDiv.style.cssText = 'margin: 12px 16px; padding: 10px 14px; background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 8px; font-size: 12px; color: var(--text-primary); display: flex; align-items: center; justify-content: space-between; gap: 10px; z-index: 10;';
    noticeDiv.innerHTML = `
        <div style="display: flex; align-items: center; gap: 8px;">
            <span class="material-symbols-outlined" style="color: #38bdf8; font-size: 18px;">restart_alt</span>
            <span><strong>Engine Restarted:</strong> Conversation KV cache was cleared on server. Click <em>New Chat</em> for 0ms instant prefill, or continue to re-evaluate history.</span>
        </div>
        <div style="display: flex; gap: 6px; align-items: center;">
            <button onclick="clearChat(); const n = document.getElementById('server-reboot-notice'); if (n) n.remove();" class="btn btn-secondary" style="padding: 4px 10px; font-size: 11px; cursor: pointer; border-radius: 4px; border: 1px solid #38bdf8; color: #38bdf8;">New Chat (0ms)</button>
            <button onclick="this.closest('#server-reboot-notice').remove();" style="background: transparent; border: none; color: var(--text-secondary); cursor: pointer; font-size: 16px;">&times;</button>
        </div>
    `;
    if (messagesContainer) {
        messagesContainer.appendChild(noticeDiv);
        messagesContainer.scrollTo({ top: messagesContainer.scrollHeight, behavior: 'smooth' });
    }
}

let currentOperationalMode = 'chat'; // 'chat' or 'agentic'

function setOperationalMode(mode, skipSync = false) {
    if (mode !== 'chat' && mode !== 'agentic') mode = 'chat';
    currentOperationalMode = mode;
    try { localStorage.setItem('moecher_operational_mode', mode); } catch (e) {}

    const btnChat = document.getElementById('mode-btn-chat');
    const btnAgentic = document.getElementById('mode-btn-agentic');
    const toggleInput = document.getElementById('intent-gating-toggle');
    const statusTitle = document.getElementById('agentic-mode-status-title');
    const statusDesc = document.getElementById('agentic-mode-status-desc');

    if (btnChat) {
        if (mode === 'chat') btnChat.classList.add('active');
        else btnChat.classList.remove('active');
    }
    if (btnAgentic) {
        if (mode === 'agentic') btnAgentic.classList.add('active');
        else btnAgentic.classList.remove('active');
    }
    if (toggleInput) {
        toggleInput.checked = (mode === 'chat');
    }
    if (statusTitle) {
        statusTitle.textContent = (mode === 'chat')
            ? 'Dynamic Intent Layer (Chat Mode Active)'
            : 'Dynamic Intent Layer (Agentic Mode Active)';
    }
    if (statusDesc) {
        statusDesc.textContent = (mode === 'chat')
            ? 'Chat Mode: Code, HTML, and models output directly in chat markdown unless file creation is explicitly requested.'
            : 'Agentic Mode: Unrestricted autonomous filesystem access. Model creates and modifies files directly in workspace.';
    }

    if (!skipSync) {
        syncOperationalModeWithBackend(mode);
    }
}

async function syncOperationalModeWithBackend(mode) {
    try {
        await fetch(`${getApiBase()}/api/system/configure`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                operational_mode: mode,
                intent_gating: (mode === 'chat')
            })
        });
    } catch (e) {
        console.warn('Failed to sync operational mode with server:', e);
    }
}

async function fetchBackendSystemPrompt() {
    try {
        setSystemPromptSyncStatus('syncing', 'Fetching engine prompt...');
        const res = await fetch(`${getApiBase()}/api/system/prompt`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (data && data.tools_enabled === false) {
            window.serverToolsDisabled = true;
        } else if (data && data.tools_enabled === true) {
            window.serverToolsDisabled = false;
        }
        if (data && (data.operational_mode || data.intent_gating !== undefined)) {
            const serverMode = data.operational_mode || (data.intent_gating ? 'chat' : 'agentic');
            setOperationalMode(serverMode, true);
        } else {
            let localMode = 'chat';
            try { localMode = localStorage.getItem('moecher_operational_mode') || 'chat'; } catch (e) {}
            setOperationalMode(localMode, true);
        }
        const savedInstanceId = localStorage.getItem('moecher_server_instance_id');
        const savedModelId = localStorage.getItem('moecher_active_model_id');
        const isNewServerInstance = data && ((data.server_instance_id && ((lastServerInstanceId && lastServerInstanceId !== data.server_instance_id) || (savedInstanceId !== data.server_instance_id))) || (data.model_id && savedModelId !== data.model_id));
        if (data && data.server_instance_id) {
            try { localStorage.setItem('moecher_server_instance_id', String(data.server_instance_id)); } catch(e) {}
        }
        if (data && data.model_id) {
            try { localStorage.setItem('moecher_active_model_id', String(data.model_id)); } catch(e) {}
        }
        const savedModelChanged = !!(data && data.model_id && savedModelId && savedModelId !== data.model_id);
        const savedTemp = localStorage.getItem('moecher_temperature');
        if (data && data.temperature !== undefined && tempSlider && (!savedTemp || savedModelChanged)) {
            tempSlider.value = data.temperature;
            if (tempVal) tempVal.textContent = parseFloat(data.temperature).toFixed(1);
            try { localStorage.setItem('moecher_temperature', String(data.temperature)); } catch(e) {}
        } else if (savedTemp !== null && tempSlider) {
            tempSlider.value = savedTemp;
            if (tempVal) tempVal.textContent = parseFloat(savedTemp).toFixed(1);
        }
        const savedRep = localStorage.getItem('moecher_repetition_penalty');
        if (data && data.repetition_penalty !== undefined && repPenaltySlider && (!savedRep || isNewServerInstance)) {
            repPenaltySlider.value = data.repetition_penalty;
            if (repPenaltyVal) repPenaltyVal.textContent = parseFloat(data.repetition_penalty).toFixed(2);
            try { localStorage.setItem('moecher_repetition_penalty', String(data.repetition_penalty)); } catch(e) {}
        } else if (savedRep !== null && repPenaltySlider) {
            repPenaltySlider.value = savedRep;
            if (repPenaltyVal) repPenaltyVal.textContent = parseFloat(savedRep).toFixed(2);
        } else if (data && data.repetition_penalty !== undefined && repPenaltySlider) {
            repPenaltySlider.value = data.repetition_penalty;
            if (repPenaltyVal) repPenaltyVal.textContent = parseFloat(data.repetition_penalty).toFixed(2);
        }
        const savedEffort = localStorage.getItem('moecher_reasoning_effort');
        if (data && data.reasoning_effort !== undefined && reasoningEffort && (!savedEffort || isNewServerInstance)) {
            reasoningEffort.value = data.reasoning_effort;
            try { localStorage.setItem('moecher_reasoning_effort', String(data.reasoning_effort)); } catch(e) {}
        }
        const hasManualBudget = localStorage.getItem('moecher_thinking_budget_manual') === '1';
        if (data && data.thinking_budget !== undefined && thinkingBudget && (!hasManualBudget || isNewServerInstance)) {
            thinkingBudget.value = data.thinking_budget;
            try { localStorage.setItem('moecher_thinking_budget', String(data.thinking_budget)); } catch(e) {}
            if (Number(data.thinking_budget) <= 0) {
                try { localStorage.removeItem('moecher_thinking_budget_manual'); } catch(e) {}
            }
        }
        if (data && data.max_tokens !== undefined && tokensInput && !tokensInput.dataset.manualModified) {
            tokensInput.value = data.max_tokens;
        }
        const savedThinking = localStorage.getItem('moecher_thinking_enabled');
        if (data && data.thinking_enabled !== undefined && thinkingEnabled && (savedThinking === null || isNewServerInstance)) {
            thinkingEnabled.checked = !!data.thinking_enabled;
            try { localStorage.setItem('moecher_thinking_enabled', String(!!data.thinking_enabled)); } catch(e) {}
        }
        const savedAntiLoop = localStorage.getItem('moecher_anti_loop_enabled');
        const savedCpuExp = localStorage.getItem('moecher_cpu_experts_enabled');
        if (data && cpuExpertsEnabled) {
            if (data.supports_cpu_experts === false) {
                cpuExpertsEnabled.checked = false;
                cpuExpertsEnabled.disabled = true;
                try { localStorage.setItem('moecher_cpu_experts_enabled', 'false'); } catch(e) {}
            } else {
                cpuExpertsEnabled.disabled = false;
                if (data.cpu_experts !== undefined && (savedCpuExp === null || isNewServerInstance)) {
                    cpuExpertsEnabled.checked = !!data.cpu_experts;
                    try { localStorage.setItem('moecher_cpu_experts_enabled', String(!!data.cpu_experts)); } catch(e) {}
                }
            }
        }
        if (data && data.anti_loop !== undefined && antiLoopEnabled && (savedAntiLoop === null || isNewServerInstance)) {
            antiLoopEnabled.checked = !!data.anti_loop;
            try { localStorage.setItem('moecher_anti_loop_enabled', String(!!data.anti_loop)); } catch(e) {}
        }
        if (data && data.system_prompt !== undefined) {
            if (systemPromptInput) {
                systemPromptInput.value = data.system_prompt;
            }
            const count = (data.tokens_count !== undefined) ? data.tokens_count : data.num_tokens;
            const tokStr = count ? ` (${count} tokens)` : '';
            setSystemPromptSyncStatus('synced', `Synced with engine${tokStr}`);

            if (data.server_instance_id) {
                if (lastServerInstanceId && lastServerInstanceId !== data.server_instance_id && chatHistory && chatHistory.length > 0) {
                    console.info('[Engine] Server reboot detected. Conversation turn cache was reset.');
                    renderServerRestartNotice();
                }
                lastServerInstanceId = data.server_instance_id;
            }
        }
    } catch (e) {
        console.warn('Failed to fetch backend system prompt:', e);
        setSystemPromptSyncStatus('error', 'Sync offline');
    }
}

function syncToolSettingsWithBackend() {
    if (window.serverToolsDisabled) return;
    setSystemPromptSyncStatus('syncing', 'Updating prefix & tools...');
    if (toolSyncDebounceTimer) {
        clearTimeout(toolSyncDebounceTimer);
    }
    toolSyncDebounceTimer = setTimeout(async () => {
        try {
            isSyncingSystemPrompt = true;
            const activeTools = getActiveToolsPayload();
            const res = await fetch(`${getApiBase()}/api/system/configure`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    tools: activeTools
                })
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            if (data && data.system_prompt !== undefined) {
                if (systemPromptInput) {
                    systemPromptInput.value = data.system_prompt;
                }
            }
            const count = (data.tokens_count !== undefined) ? data.tokens_count : data.num_tokens;
            const tokStr = count ? ` (${count} tokens)` : '';
            setSystemPromptSyncStatus('synced', `Synced with engine${tokStr}`);
        } catch (err) {
            console.warn('Failed to sync tools with backend:', err);
            setSystemPromptSyncStatus('error', 'Sync failed');
        } finally {
            isSyncingSystemPrompt = false;
        }
    }, 150);
}

function handleSystemPromptInput() {
    if (isSyncingSystemPrompt) return;
    setSystemPromptSyncStatus('syncing', 'Syncing custom prompt...');
    if (systemPromptDebounceTimer) {
        clearTimeout(systemPromptDebounceTimer);
    }
    systemPromptDebounceTimer = setTimeout(async () => {
        try {
            const promptVal = systemPromptInput ? systemPromptInput.value : '';
            const activeTools = getActiveToolsPayload();
            const res = await fetch(`${getApiBase()}/api/system/configure`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    system_prompt: promptVal,
                    tools: activeTools
                })
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            const count = (data.tokens_count !== undefined) ? data.tokens_count : data.num_tokens;
            const tokStr = count ? ` (${count} tokens)` : '';
            setSystemPromptSyncStatus('synced', `Synced with engine${tokStr}`);
        } catch (err) {
            console.warn('Failed to sync custom system prompt:', err);
            setSystemPromptSyncStatus('error', 'Sync failed');
        }
    }, 500);
}

async function initSystemPromptSync() {
    if (systemPromptInput) {
        systemPromptInput.addEventListener('input', handleSystemPromptInput);
    }
    await fetchBackendSystemPrompt();

    if (!window.serverToolsDisabled) {
        const activeTools = getActiveToolsPayload();
        const allTools = ['web_search', 'youtube_search', 'google_search', 'fetch_url', 'create_3d_model', 'minnie_express', 'read_file', 'write_file', 'edit_file', 'execute_command'];
        const hasCustomToolConfig = (activeTools.length !== allTools.length);
        if (hasCustomToolConfig) {
            syncToolSettingsWithBackend();
        }
    }
    window.addEventListener('focus', () => fetchBackendSystemPrompt());
    setInterval(() => fetchBackendSystemPrompt(), 30000);
}

// Authorization Modal Prompt
function showAuthPrompt(tool, path, id, originalPrompt = null) {
    currentPendingAuth = { tool, path, id, originalPrompt };
    const modal = document.getElementById('agentic-auth-modal');
    const toolEl = document.getElementById('auth-modal-tool');
    const pathEl = document.getElementById('auth-modal-path');
    const wsEl = document.getElementById('auth-modal-workspace');

    if (toolEl) toolEl.textContent = tool || 'file_tool';
    if (pathEl) pathEl.textContent = path || 'external_path';
    if (wsEl) wsEl.textContent = agenticSettings.workspaceDir || 'Workspace Directory';

    if (modal) modal.style.display = 'flex';
}

async function resolveAuthPrompt(allow, always = false) {
    const modal = document.getElementById('agentic-auth-modal');
    if (modal) modal.style.display = 'none';

    if (!currentPendingAuth) return;
    const pending = currentPendingAuth;
    currentPendingAuth = null;
    const { tool, path, originalPrompt } = pending;

    if (allow) {
        try {
            const res = await fetch(`${getApiBase()}/api/workspace/authorize`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ path, persist: !!always })
            });
            const data = await res.json();
            if (!res.ok) {
                alert(data.error || `Server rejected authorization for "${path}".`);
                return;
            }
            if (Array.isArray(data.authorized_paths)) {
                agenticSettings.authorizedPaths = data.authorized_paths;
            } else if (!agenticSettings.authorizedPaths.includes(data.authorized_path || path)) {
                agenticSettings.authorizedPaths.push(data.authorized_path || path);
            }
            if (always) {
                saveAgenticSettings();
            }
            renderAuthorizedPathsTags();
        } catch (e) {
            console.warn('Server path authorization request failed:', e);
            return;
        }
        if (chatInput && !isGenerating) {
            chatInput.value = (tool === 'security_audit' && originalPrompt)
                ? originalPrompt
                : `Authorized external path "${path}". Please proceed with the ${tool} operation.`;
            sendMessage();
        }
    } else {
        if (chatInput && !isGenerating && tool !== 'security_audit') {
            chatInput.value = `Access to external path "${path}" was denied by the user. Please stay within the workspace boundary or suggest an alternative.`;
            sendMessage();
        }
    }
}

// CAPTCHA / Network Verification Modal Prompt & Proxy Assistant
let currentCaptchaPending = null;
let currentCaptchaUrl = '';

function updateProxyAssistantInfo() {
    const host = window.location.hostname || 'localhost';
    const proxyPort = 8002;
    const badge = document.getElementById('proxy-assistant-host-badge');
    const btnSetup = document.getElementById('btn-download-proxy-setup');
    const btnRestore = document.getElementById('btn-download-proxy-restore');

    if (badge) badge.textContent = `Proxy: ${host}:${proxyPort}`;
    if (btnSetup) btnSetup.href = `${getApiBase()}/api/proxy/setup.bat`;
    if (btnRestore) btnRestore.href = `${getApiBase()}/api/proxy/restore.bat`;

    checkProxyConnectivity(false);
}

function checkProxyConnectivity(showFeedback = false) {
    const badge = document.getElementById('proxy-assistant-host-badge');
    fetch(`${getApiBase()}/api/proxy/status`)
        .then(r => r.json())
        .then(data => {
            if (badge) {
                badge.textContent = `Proxy Online: ${data.proxy_host}:${data.proxy_port}`;
                badge.style.background = 'rgba(34, 197, 94, 0.2)';
                badge.style.color = '#86efac';
            }
            if (showFeedback) {
                showToast(`Proxy listener online on port ${data.proxy_port}! Client: ${data.remote_addr}`);
            }
        })
        .catch(err => {
            if (badge) {
                badge.textContent = `Proxy: Offline / Unreachable`;
                badge.style.background = 'rgba(239, 68, 68, 0.2)';
                badge.style.color = '#fca5a5';
            }
            if (showFeedback) {
                showToast(`Proxy status check failed: ${err.message}`);
            }
        });
}

function copyProxyPacUrl() {
    const pacUrl = `${window.location.protocol}//${window.location.host}/proxy.pac`;
    if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(pacUrl).then(() => {
            showToast('PAC URL copied to clipboard!');
        }).catch(() => {
            prompt('Copy PAC URL:', pacUrl);
        });
    } else {
        prompt('Copy PAC URL:', pacUrl);
    }
}

function copyBrowserLaunchCmd() {
    const host = window.location.hostname || 'localhost';
    const webUrl = `${window.location.protocol}//${window.location.host}`;
    const cmd = `msedge.exe --proxy-server="http://${host}:8002" ${webUrl}`;
    if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(cmd).then(() => {
            showToast('Browser launch command copied to clipboard!');
        }).catch(() => {
            prompt('Copy Browser Command:', cmd);
        });
    } else {
        prompt('Copy Browser Command:', cmd);
    }
}

function showCaptchaPrompt(url, callback, reason = 'captcha') {
    currentCaptchaUrl = url || '';
    currentCaptchaPending = { url, callback };
    const modal = document.getElementById('captcha-verification-modal');
    const urlEl = document.getElementById('captcha-modal-url');
    const iframeEl = document.getElementById('captcha-modal-iframe');
    const iframeWrap = document.getElementById('captcha-iframe-wrapper');
    const titleEl = document.getElementById('captcha-modal-title');
    const subEl = document.getElementById('captcha-modal-sub');
    const iconEl = document.getElementById('captcha-modal-icon');
    const iconWrap = document.getElementById('captcha-modal-icon-wrap');
    const proxyCard = document.getElementById('proxy-assistant-card');
    const challengeCard = document.getElementById('challenge-assistant-card');
    const confirmTextEl = document.getElementById('captcha-modal-confirm-text');
    const confirmIconEl = document.getElementById('captcha-modal-confirm-icon');

    if (urlEl) urlEl.textContent = url || 'https://www.google.com';

    if (reason === 'cors') {
        if (proxyCard) proxyCard.style.display = 'block';
        if (challengeCard) challengeCard.style.display = 'none';
        if (iframeWrap) iframeWrap.style.display = 'none';
        updateProxyAssistantInfo();

        if (titleEl) titleEl.textContent = 'Cross-Origin (CORS) Security Restriction';
        if (subEl) subEl.textContent = 'Direct browser fetch was blocked by Cross-Origin (CORS) security policy. Configure the engine proxy to bypass CORS transparently.';
        if (iconEl) iconEl.textContent = 'shield_lock';
        if (iconWrap) {
            iconWrap.style.background = 'rgba(239, 68, 68, 0.15)';
            iconWrap.style.color = '#ef4444';
        }
        if (confirmTextEl) confirmTextEl.textContent = 'Proxy Configured - Retry Request';
        if (confirmIconEl) confirmIconEl.textContent = 'refresh';
    } else {
        if (proxyCard) proxyCard.style.display = 'none';
        if (challengeCard) challengeCard.style.display = 'block';
        if (iframeWrap) iframeWrap.style.display = 'none';

        if (titleEl) titleEl.textContent = 'Host Security Verification';
        if (subEl) subEl.textContent = 'The host (e.g. Google) requires human verification. Open in your browser to solve.';
        if (iconEl) iconEl.textContent = 'verified_user';
        if (iconWrap) {
            iconWrap.style.background = 'rgba(245, 158, 11, 0.15)';
            iconWrap.style.color = '#f59e0b';
        }
        if (confirmTextEl) confirmTextEl.textContent = 'I Solved the Challenge - Continue';
        if (confirmIconEl) confirmIconEl.textContent = 'check_circle';
    }

    if (modal) modal.style.display = 'flex';
}

function openCaptchaInBrowser() {
    if (currentCaptchaUrl) {
        window.open(currentCaptchaUrl, '_blank');
    }
}

function resolveCaptchaPrompt(retried) {
    const modal = document.getElementById('captcha-verification-modal');
    const iframeEl = document.getElementById('captcha-modal-iframe');
    if (iframeEl) iframeEl.src = 'about:blank';
    if (modal) modal.style.display = 'none';

    if (!currentCaptchaPending) return;
    const { callback } = currentCaptchaPending;
    currentCaptchaPending = null;
    if (callback) callback(retried);
}

// ============================================================================
// Main Chat Logic & Context Window Optimization
// ============================================================================

function buildOptimizedMessagesPayload() {
    // In Zero Decode Bypass mode, evaluate the decision query cleanly without multi-turn history or tool schema pollution
    if (zdbSettings && zdbSettings.enabled) {
        let lastUserMsg = null;
        if (typeof chatHistory !== 'undefined' && Array.isArray(chatHistory)) {
            for (let i = chatHistory.length - 1; i >= 0; i--) {
                if (chatHistory[i].role === 'user') {
                    lastUserMsg = chatHistory[i];
                    break;
                }
            }
        }
        if (lastUserMsg) {
            return [
                { role: "user", content: lastUserMsg.content }
            ];
        }
    }

    const messagesToSend = [];
    let sysPrompt = systemPromptInput ? systemPromptInput.value.trim() : '';
    const activeTools = getActiveToolsPayload();

    const now = new Date();
    const dateStr = now.toLocaleDateString('en-US', { weekday: 'long', year: 'numeric', month: 'long', day: '2-digit' });

    // Model-specific default system prompt from backend (/v1/models)
    const modelDefaultSys = (currentModelData && currentModelData.default_system_prompt !== undefined)
        ? currentModelData.default_system_prompt
        : "";
    let baseSys = (sysPrompt !== '') ? sysPrompt : modelDefaultSys;
    const minnieInlineInstruction =
        "- Inline Minnie Expressions: When an expressive visual reaction genuinely fits the moment, embed a single inline tag `[[minnie:<expr>]]` (`wink`, `nono`, `italian`, `laugh`, `cry`, `shock`, `love`, `think`, `fierce`, `sleep`) seamlessly inside your answer text (at the start or right beside the relevant phrase — prefer this inline tag over a separate `minnie_express` tool call). Examples: `[[minnie:nono]] Absolutely not!`, `[[minnie:italian]] Pineapple on carbonara?!`, `All done in one shot [[minnie:wink]]`.";
    const targetedEditRule =
        "- Once a substantial file (e.g. >300 lines) exists on disk, NEVER rewrite the whole file with `write_file` just to fix 1–5 errors — always apply targeted patches with `edit_file`.";
    const applyMinnieInlineSysPrompt = (s) => {
        let out = s || '';
        if (out.includes('## Agentic Engineering Workflow:') && !out.includes('NEVER rewrite the whole file with `write_file`')) {
            out = out.replace(
                '## Agentic Engineering Workflow:\n',
                '## Agentic Engineering Workflow:\n' + targetedEditRule + '\n'
            );
        }
        if (agenticSettings.tools && agenticSettings.tools.minnie_express === false) return out;
        if (out.includes("animate Minnie's live avatar in the upper-left UI via `minnie_express`")) {
            out = out.replace(/-\s*You can animate Minnie's live avatar in the upper-left UI via `minnie_express`[^\n]*/g, minnieInlineInstruction);
        } else if (!out.includes('[[minnie:')) {
            out = out ? (out + '\n\n' + minnieInlineInstruction) : minnieInlineInstruction;
        }
        return out;
    };

    if (window.serverToolsDisabled) {
        let fullSys = applyMinnieInlineSysPrompt(baseSys);
        if (fullSys && !fullSys.includes('Current date:') && (!currentModelId || !currentModelId.includes('deepseek'))) {
            fullSys += `\nCurrent date: ${dateStr}`;
        }
        if (fullSys && fullSys.trim().length > 0) {
            messagesToSend.push({ role: 'system', content: fullSys.trim() });
        }
    } else {
        // Strip any stale # Tools or <tools> block if activeTools has changed or youtube_search was disabled
        if (baseSys && (baseSys.includes('# Tools') || baseSys.includes('<tools>'))) {
            const hasYt = activeTools.includes('youtube_search');
            if (activeTools.length === 0 || (!hasYt && baseSys.includes('youtube_search'))) {
                let toolsIdx = baseSys.indexOf('\n\n# Tools');
                if (toolsIdx === -1) toolsIdx = baseSys.indexOf('# Tools');
                if (toolsIdx === -1) toolsIdx = baseSys.indexOf('<tools>');
                if (toolsIdx !== -1) {
                    baseSys = baseSys.substring(0, toolsIdx).trim();
                }
            }
        }
        if (window.lastUserPromptWas3D && baseSys !== undefined) {
            // Strip any short/stale 3D instructions from base system prompt
            let basicIdx = baseSys.indexOf('\n\n# 3D Modeling Instructions');
            if (basicIdx === -1) basicIdx = baseSys.indexOf('# 3D Modeling Instructions');
            if (basicIdx === -1) basicIdx = baseSys.indexOf('\n\n## 3D Modeling Instructions');
            if (basicIdx === -1) basicIdx = baseSys.indexOf('## 3D Modeling Instructions');
            if (basicIdx !== -1) {
                baseSys = baseSys.substring(0, basicIdx).trim();
            }
            if (baseSys) baseSys += "\n\n";
            baseSys += "# High-Fidelity Analytic 3D Modeling Instructions\n" +
                "When asked to create, model, or reconstruct in 3D (or reconstruct an object from an image), always output Three.js representation code defining `function createModel(scene, THREE, inputImage, helpers) { ... }` inside a ```javascript code block (never output a full HTML file), adding all meshes to `scene`.\n\n" +
                "CRITICAL RULES FOR ANALYTIC MODELING, PART-SPECIFIC TEXTURING & UV MAPPING:\n" +
                "1. SEMANTIC & GEOMETRIC PART DECOMPOSITION:\n" +
                "   - Deconstruct every subject into distinct structural/anatomical parts (e.g. body, stem, tip/leaf, lid, knob, handle, spout, wheels) as separate named `THREE.Mesh` instances (`helpers.createPart(name, geometry, material, scene)`).\n" +
                "   - Do NOT add flat backdrop/wall planes behind reconstructed objects unless explicitly requested.\n\n" +
                "2. PART-SPECIFIC TEXTURES & ROBUST COLOR SAMPLING:\n" +
                "   - NEVER stretch the entire input photo onto a whole model.\n" +
                "   - For surface-textured parts: use `helpers.cropTexture(inputImage, uMin, vMin, uMax, vMax, options)` (normalized 0..1).\n" +
                "   - For solid parts: use `helpers.sampleRegionColor(inputImage, uMin, vMin, uMax, vMax)` or `helpers.sampleColor(inputImage, u, v)`. NEVER sample `(0.5, 0.5)` for a surface/board (that hits the foreground object — use `helpers.sampleBackgroundColor(inputImage)` or corners `(0.04, 0.04)`). For thin/tiny parts (<5% of image width such as stems, tips, trims, wires) where guessed `(u, v)` coordinates risk hitting background pixels, assign realistic physical PBR hex colors directly.\n\n" +
                "3. ACCURATE UV MAPPING:\n" +
                "   - Revolved / lathe / swept parts: `helpers.applyCylindricalUV(geometry)` or built-in Lathe/Sweep UVs with `wrapS: THREE.RepeatWrapping`.\n" +
                "   - Flat / extruded parts: `helpers.applyPlanarUV(geometry, 'z')`. Multi-sided parts: `helpers.applyBoxUV(geometry)`.\n\n" +
                "4. WATERTIGHT GEOMETRY, ORGANIC TAPERING & ZERO DOUBLE-TRANSLATION:\n" +
                "   - Revolved profiles must start and end at x=0 (`helpers.createWatertightLathe` or `helpers.createHollowVessel`).\n" +
                "   - Curved/tapered organic shapes (fruits, bananas, horns, limbs, handles): use `helpers.createCappedSweep(pts, { radialSegments: 48 })` where `pts = [{ x, y, z, r }, ...]` tapers smoothly down to `r -> 0.025` at tips/necks (never leave blunt thick cylinder cuts), or `helpers.createCappedTube`.\n" +
                "   - CRITICAL POSITIONING RULE (NO FLOATING / DOUBLE-OFFSET PARTS): Geometries built from world-space curve points (`TubeGeometry`, `ExtrudeGeometry`, `helpers.createCappedTube(points, ...)`, `helpers.createCappedSweep(points, ...)`) ALREADY bake those coordinates into their vertices — keep `mesh.position.set(0, 0, 0)` on them (NEVER also set `mesh.position` to the curve endpoint, which doubles the offset and launches parts into mid-air!). Origin-centered primitives (`SphereGeometry`, `CylinderGeometry`, `CapsuleGeometry`, `BoxGeometry`) MUST be placed at the exact spine endpoint `pts[0]` / `pts[pts.length - 1]`, embedded 5-10% into the parent mesh.";
        }
        let fullSys = applyMinnieInlineSysPrompt(baseSys);
        if (fullSys && !fullSys.includes('Current date:') && (!currentModelId || !currentModelId.includes('deepseek'))) {
            fullSys += `\nCurrent date: ${dateStr}`;
        }
        if (fullSys && fullSys.trim().length > 0) {
            messagesToSend.push({ role: 'system', content: fullSys.trim() });
        }
    }

    // 1. Slice history according to maxTurns limit by counting actual conversational user turns (NOT individual tool messages!)
    const isSyntheticHelperUserMsg = (m) => {
        if (!m || m.role !== 'user' || typeof m.content !== 'string') return false;
        const s = m.content;
        return s.startsWith('Continue writing your response directly') ||
               s.startsWith('Please synthesize and provide your comprehensive findings') ||
               s.startsWith('[Citation & Snippet Verification Gate') ||
               s.startsWith('[Mandatory Pre-Report Verification') ||
               s.startsWith('[Context Window Limit Reached') ||
               s.startsWith('[Audit Continuation') ||
               s.startsWith('[System Tool Reminder') ||
               s.startsWith('Please provide the answer directly') ||
               s.startsWith('Please provide the complete answer');
    };

    let historySlice = chatHistory.slice();
    let sliceStartIdx = 0;
    const maxTurns = agenticSettings.maxTurns;
    if (maxTurns > 0) {
        let userTurnCount = 0;
        for (let i = historySlice.length - 1; i >= 0; i--) {
            if (historySlice[i].role === 'user' && !isSyntheticHelperUserMsg(historySlice[i])) {
                userTurnCount++;
                if (userTurnCount >= maxTurns) {
                    sliceStartIdx = i;
                    break;
                }
            }
        }
        if (sliceStartIdx > 0) {
            historySlice = historySlice.slice(sliceStartIdx);
        }
    }

    // 2. Clean, prune, and compact messages
    // Find the last REAL conversational user message index (ignoring synthetic verification/continuation prompts)
    // so we never wipe active-turn tool outputs mid-audit when a verification gate runs!
    let lastUserIdx = -1;
    for (let i = historySlice.length - 1; i >= 0; i--) {
        if (historySlice[i].role === 'user' && !isSyntheticHelperUserMsg(historySlice[i])) {
            lastUserIdx = i;
            break;
        }
    }

    // Precompute for each index whether a completed substantive assistant response exists after it before lastUserIdx
    // (True for completed prior turns and auto-continuations; False during Turn Synthesis Guard when current turn's tools haven't been synthesized yet!)
    const hasCompletedSynthesisAfter = new Array(historySlice.length).fill(false);
    if (lastUserIdx > 0) {
        let seenSubstantiveAssistant = false;
        for (let i = lastUserIdx - 1; i >= 0; i--) {
            hasCompletedSynthesisAfter[i] = seenSubstantiveAssistant;
            const m = historySlice[i];
            if (m.role === 'assistant' && (!m.tool_calls || m.tool_calls.length === 0) && m.content && m.content.trim().length >= 200) {
                seenSubstantiveAssistant = true;
            }
        }
    }

    const isMinnieToolName = (n) => (
        n === 'minnie_express' || n === 'set_expression' ||
        n === 'avatar_expression' || n === 'express_emotion' || n === 'minnie_emotion'
    );
    const preservedMinnieToolCallIds = new Set();
    const preservedRecentExampleToolCallIds = new Set();

    // Locate the MOST RECENT completed prior-turn substantive tool_call message so at least 1 real
    // <tool_call> -> <tool_response> structural example stays alive in context across long chats!
    let latestPriorToolExampleIdx = -1;
    if (lastUserIdx > 0 && Array.isArray(activeTools) && activeTools.length > 0) {
        for (let i = lastUserIdx - 1; i >= 0; i--) {
            const m = historySlice[i];
            if (m && m.role === 'assistant' && Array.isArray(m.tool_calls) && m.tool_calls.length > 0 && hasCompletedSynthesisAfter[i]) {
                const allowedSubstantive = m.tool_calls.filter(tc => {
                    const fn = (tc && tc.function && tc.function.name) ? tc.function.name : (tc && tc.name ? tc.name : '');
                    return fn && !isMinnieToolName(fn) && (activeTools.includes(fn) || fn.startsWith('mcp__') || fn.startsWith('tinobruno-'));
                });
                if (allowedSubstantive.length > 0) {
                    latestPriorToolExampleIdx = i;
                    for (const tc of m.tool_calls) {
                        if (tc && tc.id) preservedRecentExampleToolCallIds.add(tc.id);
                    }
                    break;
                }
            }
        }
    }

    const isUnfulfilledPriorActionStub = (rawTxt) => {
        if (typeof rawTxt !== 'string') return false;
        const stripped = rawTxt.replace(/\[\[minnie:[a-z_]+\]\]/gi, '').trim();
        if (!stripped || stripped.length > 360 || stripped.includes('```') || /^\s*[-*]\s+/m.test(stripped)) return false;
        return /(?:let\s+me\s+|let['’]?s\s+fix\s+that[\s\S]{0,60}?(?:going\s+to\s+|open\b|check\b)\s*|i['’]?ll\s+(?:go\s+ahead\s+and\s+)?|i\s+will\s+(?:go\s+ahead\s+and\s+)?|i\s+am\s+(?:actually\s+)?going\s+to\s+|going\s+to\s+)(?:actually\s+)?(?:go\s+)?(?:take\s+a\s+(?:quick\s+)?(?:look|peek)|check(?:\s+out)?|open|look\s+(?:at|into|up)|inspect|fetch|search)\b/i.test(stripped);
    };

    let pendingPriorToolSummary = [];
    const flushPriorToolSummary = () => {
        if (pendingPriorToolSummary.length === 0) return;
        // Prefer canonical 'File: <path> (Showing lines ... of TOTAL)' lines and drop redundant 'read_file: <path>' lines
        // Never include transient UI avatar expressions (minnie_express) in [Workspace & Tool Activity...] summaries,
        // otherwise local LLMs few-shot mimic literal "[Workspace & Tool Activity in this turn: - minnie_express]" instead of <tool_call>!
        const withoutMinnie = pendingPriorToolSummary.filter(s => !isMinnieToolName(String(s || '').split(':')[0].trim()));
        const hasFileHdr = withoutMinnie.some(s => s.startsWith('File: '));
        const filtered = hasFileHdr
            ? withoutMinnie.filter(s => !s.startsWith('read_file: '))
            : withoutMinnie;
        const uniqueItems = Array.from(new Set(filtered)).slice(-32);
        pendingPriorToolSummary = [];
        if (uniqueItems.length === 0) return;
        messagesToSend.push({
            role: 'user',
            content: `[Workspace & Tool Activity in earlier turn (context reference only — do not repeat this block):\n${uniqueItems.map(x => '- ' + x).join('\n')}\n]`
        });
    };

    // Batched Fact-Ledger Compaction for active multi-round turns:
    // Keep messages strictly append-only across active rounds (100% turn_kv_snapshot_ prefix cache hit in <0.5s!),
    // and only advance the Frozen Fact Ledger checkpoint when non-thinking message payload exceeds the prompt token budget.
    // Never count transient `reasoning_content` toward message eviction: `<think>` is already blueprint-compacted in GPU KV cache
    // and stripped first by server-side Step 0 before any `write_file`/`edit_file`/`read_file` message ever needs eviction.
    if (activeTurnCompactionState && activeTurnCompactionState.active && sliceStartIdx === 0) {
        const modelMaxCtx = (currentModelData && currentModelData.max_context_length) ? currentModelData.max_context_length : 16384;
        const serverCompReserve = Math.min(8192, Math.max(2048, Math.floor(modelMaxCtx / 4)));
        const maxPromptTokens = Math.max(2048, modelMaxCtx - serverCompReserve);
        const charCeiling = Math.max(18000, Math.floor(maxPromptTokens * 3.5));
        const tStart = activeTurnCompactionState.turnStartIdx;
        let cIdx = Math.max(tStart + 1, activeTurnCompactionState.compactedUpToIdx || (tStart + 1));

        const estimateHistoryMsgChars = (m) => {
            if (!m) return 0;
            const c = m.content;
            let sz = (typeof c === 'string' ? c.length : JSON.stringify(c || '').length) + 64;
            if (Array.isArray(m.tool_calls)) {
                for (const tc of m.tool_calls) {
                    const a = (tc && tc.function) ? tc.function.arguments : (tc ? tc.arguments : '');
                    sz += (typeof a === 'string' ? a.length : JSON.stringify(a || '').length) + 48;
                }
            }
            return sz;
        };

        let estChars = (messagesToSend[0] ? messagesToSend[0].content.length : 0) +
                       (activeTurnCompactionState.frozenLedgerText ? activeTurnCompactionState.frozenLedgerText.length : 0);
        for (let i = 0; i <= tStart && i < historySlice.length; i++) {
            estChars += estimateHistoryMsgChars(historySlice[i]);
        }
        for (let i = cIdx; i < historySlice.length; i++) {
            estChars += estimateHistoryMsgChars(historySlice[i]);
        }

        if (estChars > charCeiling && historySlice.length > cIdx + 4) {
            // Protect up to the newest 4 tool rounds (bounded by 65% of charCeiling) in verbatim raw form
            let newCompactIdx = historySlice.length;
            let keptRecentChars = 0;
            let keptRounds = 0;
            while (newCompactIdx > cIdx && keptRounds < 4) {
                let stepIdx = newCompactIdx - 1;
                let stepChars = 0;
                while (stepIdx > tStart && (historySlice[stepIdx].role === 'tool' || historySlice[stepIdx].role === 'function')) {
                    stepChars += estimateHistoryMsgChars(historySlice[stepIdx]);
                    stepIdx--;
                }
                if (stepIdx > tStart && historySlice[stepIdx].role === 'assistant') {
                    stepChars += estimateHistoryMsgChars(historySlice[stepIdx]);
                    stepIdx--;
                } else {
                    break;
                }
                if (keptRounds > 0 && (keptRecentChars + stepChars) > charCeiling * 0.65) {
                    break;
                }
                keptRecentChars += stepChars;
                newCompactIdx = stepIdx + 1;
                keptRounds++;
            }
            if (newCompactIdx > cIdx) {
                activeTurnCompactionState.compactedUpToIdx = newCompactIdx;
                // Count how many assistant tool rounds preceded newCompactIdx
                let compactedRoundsCount = 0;
                for (let k = tStart + 1; k < newCompactIdx && k < historySlice.length; k++) {
                    if (historySlice[k].role === 'assistant' && historySlice[k].tool_calls) compactedRoundsCount++;
                }
                activeTurnCompactionState.compactedUpToRound = compactedRoundsCount;
                activeTurnCompactionState.frozenLedgerText = buildFactLedgerMessageText(
                    activeTurnCompactionState.factLedger,
                    compactedRoundsCount > 0 ? compactedRoundsCount : undefined
                );
                console.log(`[Batched Fact-Ledger Compaction] Rolled Rounds 1..${compactedRoundsCount} into Frozen Fact Ledger (${activeTurnCompactionState.frozenLedgerText.length} chars); next 4-6 rounds will hit fast incremental KV cache!`);
            }
        }
    }

    for (let idx = 0; idx < historySlice.length; idx++) {
        // Inject Frozen Fact Ledger checkpoint at turnStartIdx + 1 and skip already-compacted raw messages
        if (activeTurnCompactionState && activeTurnCompactionState.active && sliceStartIdx === 0 &&
            activeTurnCompactionState.compactedUpToIdx > activeTurnCompactionState.turnStartIdx + 1)
        {
            if (idx === activeTurnCompactionState.turnStartIdx + 1 && activeTurnCompactionState.frozenLedgerText) {
                messagesToSend.push({
                    role: 'assistant',
                    content: activeTurnCompactionState.frozenLedgerText
                });
            }
            if (idx >= activeTurnCompactionState.turnStartIdx + 1 && idx < activeTurnCompactionState.compactedUpToIdx) {
                continue;
            }
        }
        const msg = historySlice[idx];
        const isCurrentActiveTurn = (lastUserIdx !== -1) ? (idx >= lastUserIdx) : (idx === historySlice.length - 1);

        // Condense completed prior-turn intermediate tool loops into a compact path/command manifest
        // while keeping the MOST RECENT prior tool_call + compact tool response intact as a live syntax example!
        const isPreservedRecentToolTurn = (idx === latestPriorToolExampleIdx) ||
            ((msg.role === 'tool' || msg.role === 'function') && msg.tool_call_id && preservedRecentExampleToolCallIds.has(msg.tool_call_id));

        if (agenticSettings.compactToolOutputs !== false && !isCurrentActiveTurn && hasCompletedSynthesisAfter[idx] && !isPreservedRecentToolTurn) {
            if (msg.role === 'assistant' && msg.tool_calls && Array.isArray(msg.tool_calls) && (!msg.content || msg.content.trim().length < 200)) {
                const nonMinnieCalls = msg.tool_calls.filter(tc => {
                    const fn = (tc && tc.function && tc.function.name) ? tc.function.name : (tc && tc.name ? tc.name : '');
                    return !isMinnieToolName(fn);
                });
                if (nonMinnieCalls.length === 0) {
                    // Keep lightweight minnie_express <tool_call> intact (preserves valid tool syntax + GPU KV cache prefix!)
                    for (const tc of msg.tool_calls) {
                        if (tc && tc.id) preservedMinnieToolCallIds.add(tc.id);
                    }
                } else {
                    for (const tc of nonMinnieCalls) {
                        const fn = (tc && tc.function && tc.function.name) ? tc.function.name : (tc && tc.name ? tc.name : 'tool');
                        let argSummary = '';
                        try {
                            const rawA = (tc && tc.function && tc.function.arguments !== undefined) ? tc.function.arguments : tc.arguments;
                            const parsed = (typeof rawA === 'string') ? JSON.parse(rawA) : (rawA || {});
                            if (parsed.path) argSummary = parsed.path + (parsed.start_line ? ` (L${parsed.start_line}-${parsed.end_line || 'end'})` : '');
                            else if (parsed.command) argSummary = parsed.command.slice(0, 120);
                            else if (parsed.url) argSummary = parsed.url;
                            else if (parsed.query) argSummary = parsed.query;
                        } catch (_) {}
                        pendingPriorToolSummary.push(argSummary ? `${fn}: ${argSummary}` : fn);
                    }
                    continue;
                }
            }
            if (msg.role === 'tool' || msg.role === 'function') {
                const isPreservedMinnieAck = (msg.tool_call_id && preservedMinnieToolCallIds.has(msg.tool_call_id)) ||
                    (typeof msg.content === 'string' && msg.content.startsWith('Minnie avatar is now expressing '));
                if (!isPreservedMinnieAck) {
                    // Capture resolved path notices and canonical File: <path> (Showing lines X-Y of TOTAL) headers from read_file
                    if (typeof msg.content === 'string') {
                        if (msg.content.startsWith('[Resolved workspace path')) {
                            const nl = msg.content.indexOf('\n');
                            pendingPriorToolSummary.push(nl !== -1 ? msg.content.slice(0, nl) : msg.content.slice(0, 140));
                        }
                        const fileHdrIdx = msg.content.indexOf('File: ');
                        if (fileHdrIdx !== -1 && fileHdrIdx < 220) {
                            const nl2 = msg.content.indexOf('\n', fileHdrIdx);
                            pendingPriorToolSummary.push(nl2 !== -1 ? msg.content.slice(fileHdrIdx, nl2).trim() : msg.content.slice(fileHdrIdx, fileHdrIdx + 160).trim());
                        }
                    }
                    continue;
                }
            }
        }

        flushPriorToolSummary();

        let safeContent = msg.content || '';
        if (isPreservedRecentToolTurn && (msg.role === 'tool' || msg.role === 'function') && typeof safeContent === 'string' && safeContent.length > 440) {
            safeContent = safeContent.slice(0, 420) + '\n...[earlier tool output truncated]';
        }
        if (msg.role === 'assistant' && (!msg.tool_calls || msg.tool_calls.length === 0)) {
            if (typeof safeContent === 'string' && !safeContent.trim()) {
                // Drop stale 0-token assistant turns so they never break alternating chat history
                continue;
            }
            if (typeof safeContent === 'string' &&
                (/^\s*\[Workspace\s*&\s*Tool\s*Activity\s+in\s+this\s+turn:/i.test(safeContent) ||
                 /^\s*\[Earlier\s+inspected\s+files\/commands\s+in\s+this\s+session:/i.test(safeContent))) {
                continue;
            }
            // Drop stale prior-turn unfulfilled action promises ("Let me check your repo!") so they never few-shot poison later turns!
            if (!isCurrentActiveTurn && Array.isArray(activeTools) && activeTools.length > 0 && isUnfulfilledPriorActionStub(safeContent)) {
                continue;
            }
        }
        if (!isCurrentActiveTurn && isSyntheticHelperUserMsg(msg)) {
            continue;
        }

        const cleanedMsg = {
            role: msg.role,
            content: safeContent
        };
        if (msg.prefix) {
            cleanedMsg.prefix = true;
        }
        if (msg.tool_call_id) {
            cleanedMsg.tool_call_id = msg.tool_call_id;
        }

        if (msg.tool_calls && Array.isArray(msg.tool_calls)) {
            // Only preserve tool calls for tools that are currently enabled
            const allowedCalls = msg.tool_calls.filter(tc => {
                const name = (tc && tc.function && tc.function.name) ? tc.function.name : (tc && tc.name ? tc.name : '');
                if (!name) return true;
                return activeTools.includes(name) || (isMinnieToolName(name) && activeTools.includes('minnie_express')) || name.startsWith('mcp__') || name.startsWith('tinobruno-');
            });
            if (allowedCalls.length > 0) {
                cleanedMsg.tool_calls = allowedCalls;
            }
        } else if (msg.tool_calls) {
            cleanedMsg.tool_calls = msg.tool_calls;
        }

        // Preserve reasoning traces across tool rounds of the current active turn (per encoding_qwen4.py),
        // while omitting completed <think> scratchpads from earlier user turns and active `prefix: true` continuations.
        if (isCurrentActiveTurn && !msg.prefix && agenticSettings.omitPastReasoning === false && msg.reasoning_content) {
            cleanedMsg.reasoning_content = msg.reasoning_content;
        } else if (!msg.prefix && msg.reasoning_note) {
            cleanedMsg.reasoning_note = msg.reasoning_note;
        }

        if (cleanedMsg.role === 'user' && messagesToSend.length > 0 &&
            messagesToSend[messagesToSend.length - 1].role === 'user' &&
            typeof messagesToSend[messagesToSend.length - 1].content === 'string' &&
            typeof cleanedMsg.content === 'string' &&
            !messagesToSend[messagesToSend.length - 1].content.startsWith('[Workspace & Tool Activity')) {
            messagesToSend[messagesToSend.length - 1].content += '\n\n' + cleanedMsg.content;
            continue;
        }
        messagesToSend.push(cleanedMsg);
    }
    flushPriorToolSummary();

    return messagesToSend;
}

function partitionContentAndThinking(raw) {
    if (!raw) return { thinking: '', content: '', isThinkingOpen: false };
    
    // Check if currently inside an unclosed <think> tag
    const lastOpen = raw.lastIndexOf('<think>');
    const lastClose = raw.lastIndexOf('</think>');
    const isThinkingOpen = (lastOpen !== -1 && lastOpen > lastClose);

    // Extract all thinking chunks
    let thinking = '';
    const thinkRegex = /<think>([\s\S]*?)(?:<\/think>|$)/gi;
    let match;
    while ((match = thinkRegex.exec(raw)) !== null) {
        if (match[1]) thinking += match[1];
    }

    // Extract clean content outside all <think> blocks
    let cleanContent = raw.replace(/<think>[\s\S]*?(?:<\/think>|$)/gi, '');

    return {
        thinking: thinking,
        content: cleanContent,
        isThinkingOpen: isThinkingOpen
    };
}

function extractToolCallsFromContent(text) {
    if (!text || typeof text !== 'string') return [];
    const calls = [];
    const seenCalls = new Set();
    const activeTools = getActiveToolsPayload();
    if (!activeTools || activeTools.length === 0) return [];

    function addCall(name, args) {
        if (!name || typeof name !== 'string') return;
        name = name.trim();
        if (name === '<function>' || name === 'function' || name === 'search' || name === 'google_search') name = 'web_search';
        else if (name === 'fetch' || name === 'fetch_page' || name === 'browse' || name === 'curl' || name === 'get_url') name = 'fetch_url';
        else if (name === 'bash' || name === 'sh' || name === 'shell' || name === 'cmd' || name === 'exec' || name === 'run_command') name = 'execute_command';
        else if (name === 'read' || name === 'view_file' || name === 'cat') name = 'read_file';
        else if (name === 'ls' || name === 'dir' || name === 'list_files' || name === 'list_dir') name = 'list_directory';
        else if (name === 'grep' || name === 'grep_search' || name === 'ripgrep' || name === 'rg' || name === 'find_in_files' || name === 'search_code') name = 'search_files';
        else if (name === 'write' || name === 'create_file') name = 'write_file';
        else if (name === 'edit' || name === 'modify_file') name = 'edit_file';
        // Only accept calls for tools that are currently active or valid MCP servers
        if (!activeTools.includes(name) && !name.startsWith('mcp__') && !name.startsWith('tinobruno-')) {
            return;
        }
        let argsStr = '';
        if (typeof args === 'string') {
            argsStr = args;
        } else if (typeof args === 'object' && args !== null) {
            argsStr = JSON.stringify(args);
        } else {
            argsStr = '{}';
        }
        const key = name + '::' + argsStr;
        if (seenCalls.has(key)) return;
        seenCalls.add(key);
        calls.push({
            id: 'call_client_' + Date.now() + '_' + Math.random().toString(36).substring(2, 7),
            type: 'function',
            name: name,
            arguments: argsStr
        });
    }

    // 1. XML <tool_call> tags (standard JSON or Nemotron/Qwen <function=...> XML)
    const toolCallRegex = /<\s*tool_call>([\s\S]*?)(?:<\/\s*tool_call>|$)/gi;
    let m;
    while ((m = toolCallRegex.exec(text)) !== null) {
        const hasClosingToolCall = /<\/\s*tool_call>\s*$/i.test(m[0]);
        const inner = m[1].trim();
        if (!inner) continue;

        // Check Qwen / Nemotron XML format: <function=name><parameter=k>v</parameter></function>
        const nemoFnMatch = inner.match(/<\s*function\s*(?:name\s*)?=\s*["']?([a-zA-Z0-9_-]+)["']?\s*>([\s\S]*?)(?:<\/\s*function\s*>|$)/i);
        if (nemoFnMatch) {
            const hasClosingFn = /<\/\s*function\s*>\s*$/i.test(nemoFnMatch[0]);
            const fnName = nemoFnMatch[1];
            const fnBody = nemoFnMatch[2];
            const argsObj = {};
            const paramRegex = /<\s*parameter\s*(?:name\s*)?=\s*["']?([a-zA-Z0-9_-]+)["']?[^>]*>([\s\S]*?)(?=<\/\s*parameter\s*>|<\s*parameter\b|$)/gi;
            let pm;
            let anyUnclosedParam = false;
            const stringOnlyKeys = new Set(['code', 'content', 'replacement_content', 'target_content', 'old_content', 'path', 'command', 'query', 'url', 'name', 'expression', 'mode', 'pattern']);
            while ((pm = paramRegex.exec(fnBody)) !== null) {
                const afterParam = fnBody.slice(pm.index + pm[0].length);
                if (!/^\s*<\/\s*parameter\s*>/i.test(afterParam)) {
                    anyUnclosedParam = true;
                }
                const pName = pm[1].trim();
                let pVal = pm[2].replace(/^\r?\n/, '').replace(/\r?\n$/, '');
                if (!stringOnlyKeys.has(pName)) {
                    const trimmedVal = pVal.trim();
                    const lowVal = trimmedVal.toLowerCase();
                    if (lowVal === 'true') pVal = true;
                    else if (lowVal === 'false') pVal = false;
                    else if (lowVal === 'null' || lowVal === 'none') pVal = null;
                    else {
                        try {
                            pVal = JSON.parse(trimmedVal);
                        } catch (e) {
                            pVal = trimmedVal;
                        }
                    }
                }
                argsObj[pName] = pVal;
            }
            if ((fnName === 'write_file' || fnName === 'edit_file' || fnName === 'write' || fnName === 'create_file' || fnName === 'edit') &&
                (!hasClosingToolCall || !hasClosingFn || anyUnclosedParam)) {
                argsObj.__truncated = true;
            }
            addCall(fnName, argsObj);
            continue;
        }

        try {
            const parsed = JSON.parse(inner);
            const name = parsed.name || (parsed.function && (typeof parsed.function === 'string' ? parsed.function : parsed.function.name));
            const args = parsed.arguments || parsed.parameters || (parsed.function && parsed.function.arguments) || parsed;
            if (name) addCall(name, args);
        } catch (e) {
            const nameMatch = inner.match(/"(?:name|tool|function)"\s*:\s*"([^"]+)"/);
            if (nameMatch) {
                const name = nameMatch[1];
                let args = {};
                const queryMatch = inner.match(/"query"\s*:\s*"([^"]+)"/);
                if (queryMatch) args.query = queryMatch[1];
                const urlMatch = inner.match(/"url"\s*:\s*"([^"]+)"/);
                if (urlMatch) args.url = urlMatch[1];
                const codeIdx = inner.search(/"code"\s*:\s*"/);
                if (codeIdx !== -1) {
                    const afterKey = inner.slice(codeIdx).replace(/^"code"\s*:\s*"/, '');
                    const trimmedCode = afterKey.replace(/"\s*\}\s*\}?\s*$/, '');
                    args.code = trimmedCode.replace(/\\n/g, '\n').replace(/\\r/g, '\r').replace(/\\t/g, '\t').replace(/\\"/g, '"').replace(/\\\\/g, '\\');
                }
                addCall(name, args);
            }
        }
    }

    // 2. DeepSeek DSML / special tokens
    const dsmlRegex = /<[｜|]?tool call begin[｜|]>(?:(?:[a-zA-Z0-9_-]+):[0-9]+\n)?([\s\S]*?)<[｜|]?tool call end[｜|]>/gi;
    while ((m = dsmlRegex.exec(text)) !== null) {
        const inner = m[1].trim();
        const sepMatch = inner.split(/<[｜|]?tool sep[｜|]>/);
        if (sepMatch.length >= 2) {
            const fn = sepMatch[1].trim();
            const args = sepMatch[2] ? sepMatch[2].trim() : '{}';
            addCall(fn, args);
        } else {
            try {
                const parsed = JSON.parse(inner);
                if (parsed.name) addCall(parsed.name, parsed.arguments || parsed);
            } catch (e) {}
        }
    }

    // 3. Balanced JSON scan for { ... } (must match explicit tool calling schema)
    let i = 0;
    const len = text.length;
    while (i < len) {
        if (text[i] === '{') {
            const start = i;
            let depth = 0;
            let inString = false;
            let escape = false;
            let end = -1;

            for (let j = start; j < len; j++) {
                const c = text[j];
                if (escape) {
                    escape = false;
                    continue;
                }
                if (c === '\\' && inString) {
                    escape = true;
                    continue;
                }
                if (c === '"') {
                    inString = !inString;
                    continue;
                }
                if (!inString) {
                    if (c === '{') depth++;
                    else if (c === '}') {
                        depth--;
                        if (depth === 0) {
                            end = j;
                            break;
                        }
                    }
                }
            }

            if (end !== -1) {
                const candidate = text.slice(start, end + 1);
                try {
                    const parsed = JSON.parse(candidate);
                    if (parsed && typeof parsed === 'object') {
                        let name = parsed.tool || parsed.action || parsed.tool_name || parsed.function_name || (typeof parsed.function === 'string' ? parsed.function : parsed.function?.name);
                        let args = parsed.arguments || parsed.parameters || parsed.args || parsed.function?.arguments;
                        // For generic "name" key: only accept if it has arguments or is an explicit function object
                        if (!name && parsed.name && typeof parsed.name === 'string') {
                            if (args || parsed.type === 'function' || activeTools.includes(parsed.name) || parsed.name === 'record_finding' || parsed.name === 'record_ruled_out' || parsed.name.startsWith('mcp__') || parsed.name.startsWith('tinobruno-')) {
                                name = parsed.name;
                            }
                        }
                        if (!args && (parsed.query || parsed.url || parsed.path || parsed.command || parsed.file || parsed.area)) {
                            const { name: _n, function: _f, type: _t, tool: _tool, action: _act, tool_name: _tn, function_name: _fn, ...rest } = parsed;
                            args = rest;
                        }
                        if (!name) {
                            if (parsed.query && typeof parsed.query === 'string' && parsed.query.length >= 2) {
                                name = (agenticSettings.tools['youtube_search'] && isMediaSearchQuery(parsed.query)) ? 'youtube_search' : 'web_search';
                            } else if (parsed.url && typeof parsed.url === 'string') {
                                name = 'fetch_url';
                            }
                        }
                        if (name && typeof name === 'string') {
                            addCall(name, args || {});
                        }
                    }
                } catch (e) {}
                i = end + 1;
                continue;
            }
        }
        i++;
    }

    return calls;
}

function isKnownToolCallIdentifier(name) {
    if (!name || typeof name !== 'string') return false;
    const n = name.trim().toLowerCase();
    const builtin = new Set([
        'web_search', 'google_search', 'youtube_search',
        'fetch_url', 'fetch_page', 'get_url',
        'create_3d_model', 'model_3d',
        'minnie_express', 'set_expression', 'avatar_expression', 'express_emotion', 'minnie_emotion',
        'read_file', 'view_file',
        'write_file', 'create_file',
        'edit_file', 'modify_file',
        'execute_command', 'run_command',
        'record_finding', 'record_ruled_out'
    ]);
    return builtin.has(n) || n.startsWith('mcp__') || n.startsWith('tinobruno-');
}

function isParsedObjectToolCall(parsed) {
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return false;
    const rawName = parsed.name || parsed.tool || parsed.tool_name || parsed.function_name ||
                    (parsed.function && (typeof parsed.function === 'string' ? parsed.function : parsed.function.name));
    if (!isKnownToolCallIdentifier(rawName)) return false;
    return (parsed.arguments !== undefined || parsed.parameters !== undefined || parsed.args !== undefined ||
            (parsed.function && typeof parsed.function === 'object') ||
            parsed.code !== undefined || parsed.content !== undefined ||
            parsed.path !== undefined || parsed.command !== undefined || parsed.query !== undefined ||
            parsed.url !== undefined || parsed.file !== undefined || parsed.area !== undefined ||
            parsed.expression !== undefined || parsed.emotion !== undefined);
}

function stripToolCallsFromText(text, preserveOuterWhitespace = false) {
    if (!text) return '';
    let out = text;

    // 1. Remove complete & trailing unclosed <tool_call> and <round_digest> tags
    out = out.replace(/<\s*round_digest\s*>[\s\S]*?(?:<\/\s*round_digest\s*>|$)/gi, '');
    out = out.replace(/<\/?\s*round_digest\s*>/gi, '');
    out = out.replace(/<\s*tool_call>[\s\S]*?(?:<\/\s*tool_call>|$)/gi, '');
    out = out.replace(/<\/?\s*tool_calls?>/gi, '');
    out = out.replace(/<\s*function_call>[\s\S]*?(?:<\/\s*function_call>|$)/gi, '');

    // 2. Remove DeepSeek tokens
    out = out.replace(/<\s*[｜|]?tool call begin[｜|]>[\s\S]*?(?:<\s*[｜|]?tool call end[｜|]>|$)/gi, '');
    out = out.replace(/<\s*[｜|]?DSML[｜|]?[^>]*>[\s\S]*?(?:<\/\s*[｜|]?DSML[｜|]?[^>]*>|$)/gi, '');
    out = out.replace(/<\/?\s*[｜|]?DSML[｜|]?[^>]*>/gi, '');
    out = out.replace(/<\s*[｜|]?tool (?:call begin|call end|sep|outputs begin|outputs end)[｜|]?>/gi, '');

    // 3. Remove ```json blocks ONLY when their payload is an actual tool call (never cross ``` fences or wipe report examples!)
    out = out.replace(/```(?:json)?\s*\n?(\{[^`]*\})\s*```/gi, (fullMatch, jsonBody) => {
        try {
            const parsed = JSON.parse(jsonBody.trim());
            if (isParsedObjectToolCall(parsed)) return '';
        } catch (_) {}
        return fullMatch;
    });
    out = out.replace(/```(?:json)?\s*\n?(\{\s*"(?:name|function|tool)"\s*:\s*"([^"]+)"[^`]*)$/gi, (fullMatch, _body, toolName) => {
        return isKnownToolCallIdentifier(toolName) ? '' : fullMatch;
    });

    // 4. Remove bare balanced JSON objects outside code fences ONLY when they represent actual tool calls
    let result = '';
    let i = 0;
    const len = out.length;
    let inCodeFence = false;
    while (i < len) {
        if (out.startsWith('```', i)) {
            inCodeFence = !inCodeFence;
            result += '```';
            i += 3;
            continue;
        }
        if (!inCodeFence && out[i] === '{') {
            const start = i;
            let depth = 0;
            let inString = false;
            let escape = false;
            let end = -1;

            for (let j = start; j < len; j++) {
                const c = out[j];
                if (escape) {
                    escape = false;
                    continue;
                }
                if (c === '\\' && inString) {
                    escape = true;
                    continue;
                }
                if (c === '"') {
                    inString = !inString;
                    continue;
                }
                if (!inString) {
                    if (c === '{') depth++;
                    else if (c === '}') {
                        depth--;
                        if (depth === 0) {
                            end = j;
                            break;
                        }
                    }
                }
            }

            if (end !== -1) {
                const candidate = out.slice(start, end + 1);
                let isTool = false;
                try {
                    const parsed = JSON.parse(candidate);
                    isTool = isParsedObjectToolCall(parsed);
                } catch (_) {
                    const m = candidate.match(/^\{\s*"(?:name|function|tool)"\s*:\s*"([^"]+)"/);
                    if (m && isKnownToolCallIdentifier(m[1])) {
                        isTool = true;
                    }
                }

                if (isTool) {
                    i = end + 1;
                    continue;
                }
            } else {
                const trailing = out.slice(start);
                const m = trailing.match(/^\{\s*"(?:name|function|tool)"\s*:\s*"([^"]+)"/);
                if (m && isKnownToolCallIdentifier(m[1])) {
                    break;
                }
            }
        }
        result += out[i];
        i++;
    }

    out = result;
    out = out.replace(/```(?:json)?\s*```/g, '');
    out = out.replace(/<\|im_start\|>(?:\s*(?:user|assistant|system))?\s*$/gi, '');
    out = out.replace(/<\|im_end\|>\s*$/gi, '');
    return preserveOuterWhitespace ? out : out.trim();
}

function isRawToolCallString(text) {
    if (!text) return false;
    const trimmed = text.trim();
    if (trimmed.startsWith('<tool_call') || trimmed.startsWith('<function_call') ||
        trimmed.startsWith('<｜tool call begin') || trimmed.startsWith('<|tool call begin') ||
        trimmed.startsWith('<｜DSML') || trimmed.startsWith('<|DSML') || trimmed.startsWith('<DSML')) {
        return true;
    }
    const bareMatch = trimmed.match(/^(?:```(?:json)?\s*)?\{\s*"(?:name|function|tool)"\s*:\s*"([^"]+)"/i);
    if (bareMatch && isKnownToolCallIdentifier(bareMatch[1])) {
        return true;
    }
    return stripToolCallsFromText(text).length === 0;
}


function extractFromLoadedDom(doc, url, mode = 'text', pattern = '', maxChars = 4000) {
    if (!doc) return { text: '', isBlocked: false, searchCount: 0 };
    const rawHtml = doc.documentElement ? doc.documentElement.outerHTML : (doc.body ? doc.body.innerHTML : '');
    const pageTitle = doc.title || extractDomain(url);
    const docTitle = (doc.title || '').toLowerCase();
    const rawBodyText = (doc.body ? (doc.body.innerText || doc.body.textContent || '') : '').toLowerCase();

    // Genuine bot / CAPTCHA block detection (avoids false positives from normal Google search scripts)
    const isSorry = (doc.location && typeof doc.location.pathname === 'string' && doc.location.pathname.includes('/sorry/')) ||
        (docTitle.includes('about this page') && rawBodyText.includes('unusual traffic')) ||
        (docTitle.includes('informazioni su questa pagina') && rawBodyText.includes('traffico insolito')) ||
        (rawHtml.includes('/sorry/index') || rawHtml.includes('unusual traffic from your computer network'));
    const isJsChallenge = rawHtml.includes('knitsail') || rawHtml.includes('/httpservice/retry/enablejs') || rawHtml.includes('emsg=SG_REL') || rawHtml.includes('having trouble accessing Google Search');
    const isBotBlocked = isSorry || (isJsChallenge && !doc.querySelector('div.g, div.MjjYud, div[data-sokoban-container], #rso, .BNeawe, div.kCrYT, div.Gx5Zad'));

    if (mode === 'raw') {
        if (pattern) {
            const idx = rawHtml.toLowerCase().indexOf(pattern.toLowerCase());
            if (idx >= 0) {
                const start = Math.max(0, idx - 400);
                const end = Math.min(rawHtml.length, idx + pattern.length + 400);
                return { text: `... ${rawHtml.slice(start, end)} ...`, isBlocked: isBotBlocked, searchCount: 0 };
            }
        }
        return { text: rawHtml.slice(0, maxChars), isBlocked: isBotBlocked, searchCount: 0 };
    }

    if (mode === 'scripts') {
        const scripts = Array.from(doc.querySelectorAll('script'));
        let found = [];
        for (const s of scripts) {
            const text = s.textContent || '';
            if (!pattern || text.toLowerCase().includes(pattern.toLowerCase())) {
                found.push(text.trim());
            }
        }
        return { text: found.join('\n---\n').slice(0, maxChars), isBlocked: isBotBlocked, searchCount: 0 };
    }

    if (mode === 'links') {
        const links = Array.from(doc.querySelectorAll('a[href]'));
        let found = [];
        for (const a of links) {
            const href = a.getAttribute('href');
            const text = a.textContent ? a.textContent.trim() : '';
            if (href && (!pattern || href.toLowerCase().includes(pattern.toLowerCase()) || text.toLowerCase().includes(pattern.toLowerCase()))) {
                found.push(`- [${text || href}](${href})`);
            }
        }
        return { text: found.slice(0, 50).join('\n'), isBlocked: isBotBlocked, searchCount: 0 };
    }

    // Default 'text' mode: Search engine result extraction
    const isGoogle = url.includes('google.');
    const isBing = url.includes('bing.com');
    const isDdg = url.includes('duckduckgo.com');
    const isYt = url.includes('youtube.com');

    let searchItems = [];

    if (isGoogle) {
        // 1. Standard Desktop and gbv=1 Google Search Cards
        const cards = doc.querySelectorAll('div.g, div.MjjYud, div[data-sokoban-container], div.tF2Cxc, #rso > div, div.kCrYT, div.Gx5Zad, div.ZINbbc, div.Gx5Zad > div');
        cards.forEach(c => {
            const h3 = c.querySelector('h3, h2, .vvjwJb, .BNeawe.vvjwJb, div[role="heading"]');
            const a = c.querySelector('a[href]');
            if (h3) {
                const title = h3.textContent.trim();
                let link = a ? (a.getAttribute('href') || '') : '';
                if (link.startsWith('/url?q=')) {
                    link = decodeURIComponent(link.slice(7).split('&')[0]);
                } else if (link.startsWith('/url?')) {
                    try {
                        const urlParams = new URLSearchParams(link.slice(5));
                        if (urlParams.has('url')) link = urlParams.get('url');
                        else if (urlParams.has('q')) link = urlParams.get('q');
                    } catch (e) { }
                }
                if (!link || link.startsWith('/') || link.includes('google.')) {
                    const cite = c.querySelector('cite');
                    if (cite && cite.textContent.trim()) {
                        link = cite.textContent.trim();
                    }
                }
                if (!link || link.startsWith('/')) {
                    link = `https://www.google.com/search?q=${encodeURIComponent(title)}&hl=en&gl=us&gbv=1`;
                }
                const snippetEl = c.querySelector('.VwiC3b, .yXK7lf, .IsZvec, div[data-sncf], .b_caption, .b_snippet, .BNeawe.s3v9rd, .s3v9rd');
                const snippet = snippetEl ? snippetEl.textContent.trim() : '';
                if (title && !title.startsWith('http') && title !== 'Google' && !searchItems.some(item => item.title === title)) {
                    searchItems.push({ title, link, snippet });
                }
            }
        });

        // 2. Fallback for basic Google markup with /url?q= links
        if (searchItems.length === 0) {
            const urlLinks = doc.querySelectorAll('a[href^="/url?q="]');
            urlLinks.forEach(a => {
                const href = a.getAttribute('href') || '';
                let cleanLink = decodeURIComponent(href.slice(7).split('&')[0]);
                const title = a.textContent.trim();
                if (title && cleanLink && cleanLink.startsWith('http') && !cleanLink.includes('google.') && !searchItems.some(item => item.link === cleanLink)) {
                    searchItems.push({ title, link: cleanLink, snippet: '' });
                }
            });
        }
    } else if (isBing) {
        const cards = doc.querySelectorAll('li.b_algo, #b_results > li');
        cards.forEach(c => {
            const h2a = c.querySelector('h2 a');
            if (h2a) {
                const title = h2a.textContent.trim();
                const link = h2a.getAttribute('href') || '';
                const snippetEl = c.querySelector('.b_caption p, .b_snippet');
                const snippet = snippetEl ? snippetEl.textContent.trim() : '';
                if (title && link && !searchItems.some(item => item.link === link)) {
                    searchItems.push({ title, link, snippet });
                }
            }
        });
    } else if (isDdg) {
        const cards = doc.querySelectorAll('article[data-testid="result"], .result__body');
        cards.forEach(c => {
            const a = c.querySelector('h2 a, .result__title a');
            if (a) {
                const title = a.textContent.trim();
                const link = a.getAttribute('href') || '';
                const snippetEl = c.querySelector('[data-result="snippet"], .result__snippet');
                const snippet = snippetEl ? snippetEl.textContent.trim() : '';
                if (title && link && !searchItems.some(item => item.link === link)) {
                    searchItems.push({ title, link, snippet });
                }
            }
        });
    } else if (isYt) {
        const links = doc.querySelectorAll('a[href*="/watch?v="]');
        links.forEach(a => {
            const href = a.getAttribute('href') || '';
            const title = (a.getAttribute('title') || a.textContent || '').trim();
            const fullLink = href.startsWith('http') ? href : ('https://www.youtube.com' + href);
            if (title && fullLink && !searchItems.some(item => item.link === fullLink)) {
                searchItems.push({ title, link: fullLink, snippet: 'YouTube Video' });
            }
        });
    }

    if (searchItems.length > 0) {
        let out = `Search Results for "${url}":\n\n`;
        searchItems.slice(0, 10).forEach((item, idx) => {
            out += `${idx + 1}. **[${item.title}](${item.link})**\n   URL: ${item.link}\n`;
            if (item.snippet) out += `   Snippet: ${item.snippet}\n`;
            out += '\n';
        });
        return { text: out.slice(0, maxChars), isBlocked: false, searchCount: searchItems.length };
    }

    // Fallback: Generic clean DOM text extraction (stripping out useless scripts, css, nav, headers)
    try {
        const bodyClone = doc.body ? doc.body.cloneNode(true) : null;
        if (bodyClone) {
            const unwanted = bodyClone.querySelectorAll('script, style, noscript, svg, nav, footer, header, form, iframe, aside');
            unwanted.forEach(el => el.remove());
            let text = bodyClone.innerText || bodyClone.textContent || '';
            text = text.replace(/[ \t]+/g, ' ').replace(/\n\s*\n\s*\n+/g, '\n\n').trim();
            if (pattern) {
                const idx = text.toLowerCase().indexOf(pattern.toLowerCase());
                if (idx >= 0) {
                    const start = Math.max(0, idx - 400);
                    const end = Math.min(text.length, idx + pattern.length + 400);
                    return { text: `... ${text.slice(start, end)} ...`, isBlocked: isBotBlocked, searchCount: 0 };
                }
            }
            return { text: `Page Title: ${pageTitle}\nURL: ${url}\n\n${text.slice(0, maxChars)}`, isBlocked: isBotBlocked, searchCount: 0 };
        }
    } catch (e) {
        console.warn('DOM clone text extraction error', e);
    }
    return { text: `Page Title: ${pageTitle}\nURL: ${url}`, isBlocked: isBotBlocked, searchCount: 0 };
}

// ============================================================================
// Direct JavaScript Tavily AI API Client (SDK Equivalent: @tavily/core)
// ============================================================================

async function executeTavilySearchJS(query, apiKey, maxResults = 5) {
    const key = (apiKey || agenticSettings.tavilyApiKey || '').trim();
    if (!key) {
        return {
            output: "[Tavily Search API Key Not Configured]\n\n" +
                    "Tavily provides 1,000 free web searches monthly without requiring a credit card.\n" +
                    "1. Get your free API key at: https://tavily.com\n" +
                    "2. Save your API key in Settings.",
            retrieved_document: null
        };
    }

    const isMedia = (agenticSettings.fastMediaSearch !== false) && isMediaSearchQuery(query);
    const effectiveMaxResults = isMedia ? Math.min(maxResults || 3, 3) : (maxResults || 5);
    const effectiveQuery = isMedia && !query.toLowerCase().includes('youtube') && !query.toLowerCase().includes('video') ? `${query} youtube` : query;

    const payload = {
        api_key: key,
        query: effectiveQuery,
        search_depth: "basic",
        include_answer: !isMedia,
        max_results: effectiveMaxResults
    };

    const res = await fetch('https://api.tavily.com/search', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(payload)
    });

    if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.error || `HTTP ${res.status} ${res.statusText}`);
    }

    const data = await res.json();
    const results = data.results || [];
    const answer = data.answer || '';

    if (isMedia) {
        let textOut = `[Media Search Results: "${query}"]\n\n`;
        let topYtDoc = null;
        let count = 0;
        for (const item of results) {
            count++;
            const title = item.title || 'Video Link';
            const link = item.url || '';
            const snippet = item.content || '';
            textOut += `${count}. [${title}](${link})\n`;
            if (snippet) textOut += `   ${snippet}\n\n`;
            if (!topYtDoc && link) {
                const m = link.match(/(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
                if (m) {
                    topYtDoc = {
                        id: 'yt_' + m[1],
                        url: `https://www.youtube.com/watch?v=${m[1]}`,
                        title: title,
                        html: createYouTubePlayerHtml(m[1], title),
                        snippet: item.content || 'Interactive YouTube Player'
                    };
                    addRetrievedDocument(topYtDoc);
                }
            }
            if (count >= 3) break;
        }
        if (count === 0) {
            textOut += `No media results found for query: "${query}"`;
        }
        return {
            output: textOut,
            retrieved_document: topYtDoc
        };
    }

    let textOut = `[Web Search Results (Tavily AI): "${query}"]\n\n`;
    if (answer) {
        textOut += `Direct AI Summary: ${answer}\n\n`;
    }

    let htmlCards = `<div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; color:#e2e8f0; background:#0f172a; padding:20px; border-radius:12px; max-width:860px; margin:0 auto;">`;
    htmlCards += `<h2 style="margin:0 0 16px 0; font-size:18px; color:#60a5fa;">Tavily AI Search: ${escapeHtml(query)}</h2>`;
    if (answer) {
        htmlCards += `<div style="background:rgba(59,130,246,0.15); border:1px solid rgba(59,130,246,0.3); border-radius:8px; padding:12px 14px; margin-bottom:16px; font-size:14px; color:#93c5fd;"><strong>AI Summary:</strong> ${escapeHtml(answer)}</div>`;
    }

    results.slice(0, maxResults || 5).forEach((item, idx) => {
        const title = item.title || 'Source';
        const link = item.url || '';
        const snippet = item.content || '';
        const score = item.score !== undefined ? ` (Score: ${(item.score * 100).toFixed(0)}%)` : '';

        textOut += `${idx + 1}. **${title}**\n   URL: ${link}\n   Snippet: ${snippet}\n\n`;

        htmlCards += `
            <div style="background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:14px 16px; margin-bottom:12px;">
                <a href="${escapeHtml(link)}" target="_blank" style="font-size:16px; font-weight:600; color:#93c5fd; text-decoration:none; display:inline-block; margin-bottom:6px;">${escapeHtml(title)}${score} &rarr;</a>
                <p style="font-size:13px; color:#cbd5e1; margin:0; line-height:1.5;">${escapeHtml(snippet)}</p>
            </div>
        `;
    });
    htmlCards += `</div>`;

    if (results.length === 0) {
        textOut += `No search results found for query: "${query}"`;
    }

    let ytDocFromSearch = null;
    for (const item of results) {
        const link = item.url || '';
        const m = link.match(/(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
        if (m) {
            ytDocFromSearch = {
                id: 'yt_' + m[1],
                url: `https://www.youtube.com/watch?v=${m[1]}`,
                title: item.title || 'YouTube Video',
                html: createYouTubePlayerHtml(m[1], item.title || 'YouTube Video'),
                snippet: item.content || 'Interactive YouTube Player'
            };
            addRetrievedDocument(ytDocFromSearch);
            break;
        }
    }

    const primaryUrl = (results.length > 0 && results[0].url) ? results[0].url : 'https://tavily.com';

    return {
        output: textOut,
        retrieved_document: ytDocFromSearch || {
            id: 'tavily_' + Date.now(),
            url: primaryUrl,
            title: (results.length > 0 && results[0].title) ? results[0].title : `Tavily Search: ${query}`,
            html: htmlCards,
            snippet: answer || (results.length > 0 ? results[0].content : '')
        }
    };
}

function executeBrowserFetch(url, mode = 'text', pattern = '', maxChars = 4000) {
    return new Promise(async (resolve) => {
        // 1. Direct Media / YouTube playback detection (Instant 0-latency player registration)
        const ytMatch = url.match(/(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
        if (ytMatch) {
            const videoId = ytMatch[1];
            const ytDocId = 'yt_' + videoId;
            const ytHtml = createYouTubePlayerHtml(videoId, 'YouTube Video');
            const ytDoc = {
                id: ytDocId,
                url: `https://www.youtube.com/watch?v=${videoId}`,
                title: 'YouTube Video',
                html: ytHtml,
                snippet: 'Interactive YouTube Player'
            };
            addRetrievedDocument(ytDoc);
            // Defers preview playback until actual content streaming starts
            resolve({
                output: `[YouTube Video: https://www.youtube.com/watch?v=${videoId} | Video player registered for preview panel. Do not fetch web page.]`,
                retrieved_document: ytDoc
            });
            return;
        }

        // 2. Audio / Video Direct File Playback detection
        if (/\.(mp4|webm|ogv|mp3|wav|ogg|m4a|aac)(\?.*)?$/i.test(url)) {
            const isVideo = /\.(mp4|webm|ogv)(\?.*)?$/i.test(url);
            const mediaHtml = `<!DOCTYPE html><html><head><meta charset="UTF-8"><title>Media Playback</title><style>body{margin:0;padding:24px;background:#0f0f0f;color:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center;font-family:sans-serif;} video,audio{max-width:90%;border-radius:12px;box-shadow:0 8px 30px rgba(0,0,0,0.7);}</style></head><body><h3>Media Stream</h3>${isVideo ? `<video controls autoplay src="${escapeHtml(url)}" style="max-height:480px;"></video>` : `<audio controls autoplay src="${escapeHtml(url)}"></audio>`}<p><a href="${escapeHtml(url)}" target="_blank" style="color:#60a5fa;">${escapeHtml(url)}</a></p></body></html>`;
            const mediaDoc = {
                id: 'media_' + Date.now(),
                url: url,
                title: 'Media Playback',
                html: mediaHtml,
                snippet: 'Media Stream Player'
            };
            addRetrievedDocument(mediaDoc);
            resolve({
                output: `[Retrieved Media Stream: ${url} | Media player registered]`,
                retrieved_document: mediaDoc
            });
            return;
        }

        // 3. Direct document / web page retrieval via backend engine tool executor
        try {
            const res = await fetch(`${getApiBase()}/api/tool/execute`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name: 'fetch_url',
                    arguments: JSON.stringify({ url, mode, pattern, max_chars: maxChars }),
                    timeout_ms: (agenticSettings.timeoutSec || 60) * 1000
                })
            });
            const data = await res.json();
            if (data.retrieved_document) {
                const docText = data.output || data.retrieved_document.clean_text || '';
                const ytMatchInDoc = docText.match(/(?:https?:\/\/)?(?:www\.)?(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
                if (ytMatchInDoc && !data.retrieved_document.html) {
                    data.retrieved_document.html = createYouTubePlayerHtml(ytMatchInDoc[1], data.retrieved_document.title || 'YouTube Video');
                }
                addRetrievedDocument(data.retrieved_document);
            }
            resolve({
                output: data.output || JSON.stringify(data),
                retrieved_document: data.retrieved_document
            });
            return;
        } catch (err) {
            console.warn('[executeBrowserFetch] Backend tool execute failed, falling back to embedded proxy:', err);
        }

        // 4. Fallback via embedded Moecher proxy (/api/proxy?url=...)
        try {
            const proxyRes = await fetch(`${getApiBase()}/api/proxy?url=${encodeURIComponent(url)}`);
            const htmlStr = await proxyRes.text();
            const parser = new DOMParser();
            const parsedDoc = parser.parseFromString(htmlStr, 'text/html');
            const res = extractFromLoadedDom(parsedDoc, url, mode, pattern, maxChars);
            const finalText = (res && res.text) ? res.text : htmlStr.slice(0, maxChars);

            let ytId = null;
            const ytMatch = (htmlStr + ' ' + url).match(/(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
            if (ytMatch) ytId = ytMatch[1];

            const fetchedDoc = {
                id: 'doc_' + Date.now(),
                url: url,
                title: parsedDoc.title || extractDomain(url),
                html: ytId ? createYouTubePlayerHtml(ytId, parsedDoc.title || 'YouTube Video') : htmlStr,
                snippet: finalText.slice(0, 300)
            };
            addRetrievedDocument(fetchedDoc);
            resolve({
                output: finalText,
                retrieved_document: fetchedDoc
            });
        } catch (proxyErr) {
            resolve({
                output: `[Fetch error for ${url}: ${proxyErr.message}]`,
                retrieved_document: null
            });
        }
    });
}

async function collectLivePreviewRuntimeFeedback(filePath, htmlSource) {
    const isWebGlCandidate = /\bwebgl2?|experimental-webgl\b/i.test(String(htmlSource || ''));
    const settleAfterLoadMs = isWebGlCandidate ? 780 : 220;
    const maxLoadWaitMs = isWebGlCandidate ? 1250 : 480;
    if (previewIframe) {
        await new Promise((resolve) => {
            let settled = false;
            const finish = () => {
                if (settled) return;
                settled = true;
                previewIframe.removeEventListener('load', onLoaded);
                setTimeout(resolve, settleAfterLoadMs);
            };
            const onLoaded = () => finish();
            previewIframe.addEventListener('load', onLoaded, { once: true });
            setTimeout(finish, maxLoadWaitMs);
        });
    } else {
        await new Promise(r => setTimeout(r, settleAfterLoadMs));
    }

    const errs = Array.isArray(consoleLogs) ? consoleLogs.filter(e => e && e.level === 'error').slice() : [];
    const srcText = String(htmlSource || '');
    const srcLines = srcText.split('\n');

    // Inspect same-origin previewIframe DOM & window for swallowed try/catch error overlays (e.g. #err-overlay) and dead rAF loops!
    let iframeRafCalls = null;
    try {
        if (previewIframe && previewIframe.contentWindow && previewIframe.contentDocument) {
            const cw = previewIframe.contentWindow;
            const cd = previewIframe.contentDocument;
            if (typeof cw.__mRafCalls === 'number') {
                iframeRafCalls = cw.__mRafCalls;
            }
            // Only fall back to scraping DOM error overlays when try/catch swallowed the error without emitting console/GLSL errors
            const errOverlayCandidates = (errs.length === 0)
                ? cd.querySelectorAll('[id*="err" i], [class*="err" i], [id*="fail" i], [class*="fail" i], [id*="fatal" i]')
                : [];
            for (const el of errOverlayCandidates) {
                if (el.children && el.children.length > 0 && el.querySelector('[id*="err" i], [class*="err" i]')) {
                    // Prefer the outer container once, skip nested duplicates via seen set below
                }
                const st = cw.getComputedStyle(el);
                if (!st || st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity || '1') <= 0.01) continue;
                const rect = el.getBoundingClientRect();
                if (rect.width <= 0 || rect.height <= 0) continue;
                const rawTxt = String(el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
                if (rawTxt.length >= 6 && /\b(?:error|failed|exception|not\s+defined|not\s+supported|missing|invalid|cannot\s+read|null|undefined|shader|compile|link)\b/i.test(rawTxt)) {
                    let guessedLine = 0;
                    const symM = rawTxt.match(/\b([A-Za-z_$][\w$]*)\s+is\s+not\s+defined\b/) ||
                                 rawTxt.match(/\b([A-Za-z_$][\w$]*)\.[A-Za-z_$][\w$]*\s+is\s+not\s+a\s+function\b/);
                    if (symM && symM[1]) {
                        const sym = symM[1];
                        for (let li = 0; li < srcLines.length; li++) {
                            if (srcLines[li].includes(sym)) { guessedLine = li + 1; break; }
                        }
                    }
                    errs.push({
                        level: 'error',
                        message: `Visible Error Overlay Active (#${el.id || el.className || 'overlay'}): ${rawTxt.slice(0, 260)}`,
                        lineno: guessedLine
                    });
                    break;
                }
            }
        }
    } catch (_) {}

    // Detect incomplete multi-part / placeholder scaffolding BEFORE declaring PASSED!
    const incompleteWarnings = [];
    const placeholderRe = /(?:__\s*(?:JS[_\s]*)?(?:CONT|PART|CHUNK|REMAINING|INSERT)[A-Za-z0-9_\s]*__|\/\*\s*(?:CONT\d*|__[A-Za-z0-9_]+__|PART[_\s]*\d+\b|TODO\s*:?\s*(?:implement|insert|remaining|part))[^*]*\*\/|<!--\s*(?:CONT\d*|__[A-Za-z0-9_]+__|PART[_\s]*\d+\b|INSERT[_\s])[-\s\w]*-->|\/\/\s*__(?:CONT|PART|CHUNK|JS_PART)[A-Za-z0-9_]*__)/i;
    for (let li = 0; li < srcLines.length; li++) {
        const pm = srcLines[li].match(placeholderRe);
        if (pm) {
            incompleteWarnings.push(`Unfilled placeholder marker still present on line ${li + 1}: \`${pm[0].trim()}\``);
            if (incompleteWarnings.length >= 3) break;
        }
    }
    const scriptBlocks = [];
    const scriptBlockRe = /<script\b[^>]*>([\s\S]*?)<\/script>/gi;
    let sbMatch;
    while ((sbMatch = scriptBlockRe.exec(srcText)) !== null) {
        if (sbMatch[1] && sbMatch[1].trim()) scriptBlocks.push(sbMatch[1]);
    }
    const allJs = scriptBlocks.join('\n');
    if (/\.getContext\s*\(\s*['"](?:webgl2?|experimental-webgl)['"]/i.test(allJs) &&
        /(?:createShader|createProgram|createFramebuffer)\s*\(/.test(allJs)) {
        if (!/\brequestAnimationFrame\s*\(/.test(allJs) && !/\.setAnimationLoop\s*\(/.test(allJs)) {
            incompleteWarnings.push('WebGL context/shaders/FBOs are initialized, but NO `requestAnimationFrame(...)` render loop exists yet in `<script>`.');
        } else if (iframeRafCalls === 0 && errs.length === 0) {
            incompleteWarnings.push('WebGL script defines `requestAnimationFrame(...)`, but 0 animation frames were scheduled at startup (execution halted or returned early before starting the render loop — check initialization / try-catch blocks).');
        }
    }
    const htmlWithoutScripts = srcText.replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, '');
    const btnIds = [];
    const btnIdRe = /<button\b[^>]*\bid\s*=\s*["']([^"']+)["'][^>]*>/gi;
    let bm;
    while ((bm = btnIdRe.exec(htmlWithoutScripts)) !== null) {
        if (!/\bonclick\s*=/i.test(bm[0])) btnIds.push(bm[1]);
    }
    if (btnIds.length >= 2 && !/querySelectorAll\s*\(\s*['"]button/i.test(allJs)) {
        const unwiredBtns = btnIds.filter(id => !allJs.includes(id));
        if (unwiredBtns.length >= 2) {
            incompleteWarnings.push(`HTML buttons have zero JS event handlers in \`<script>\`: ${unwiredBtns.slice(0, 6).map(x => '#' + x).join(', ')}`);
        }
    }

    if (errs.length === 0) {
        if (incompleteWarnings.length > 0) {
            return `\n[Live Browser & WebGL2 Runtime Check — INCOMPLETE FILE WARNING in ${filePath}]:\n` +
                   `0 JS/WebGL errors so far, BUT ${filePath} is NOT complete yet:\n` +
                   incompleteWarnings.map((w, i) => `${i + 1}. ${w}`).join('\n') +
                   `\nDo NOT stop or report completion yet — immediately call \`edit_file\` to implement the missing JavaScript logic!`;
        }
        return `\n[Live Browser & WebGL2 Runtime Check: PASSED — ${filePath} is already loaded and rendering live in the Live Preview panel with 0 JS syntax/runtime errors and 0 WebGL shader/link errors. No shell/python syntax-check scripts or duplicate full-file re-echoing needed — summarize concisely!]`;
    }

    const seen = new Set();
    const uniqueErrs = [];
    for (const item of errs) {
        const msg = String(item.message || '').trim();
        if (!msg || seen.has(msg)) continue;
        seen.add(msg);
        uniqueErrs.push(item);
        if (uniqueErrs.length >= 5) break;
    }

    const formatted = uniqueErrs.map((err, idx) => {
        const loc = resolveConsoleEntryLocation(err);
        const cLine = (err && err.callerLine) ? err.callerLine : 0;
        let entry = `${idx + 1}. ${(err.message || '').trim()}${loc && loc.line ? ` (${filePath} line ${loc.line}${cLine && Math.abs(cLine - loc.line) > 3 ? `, caller line ${cLine}` : ''})` : ''}`;
        if (loc && loc.line >= 1 && loc.line <= srcLines.length) {
            const fromL = Math.max(1, loc.line - 2);
            const toL = Math.min(srcLines.length, loc.line + 2);
            const ctx = [];
            for (let ln = fromL; ln <= toL; ln++) {
                const mk = (ln === loc.line) ? '>>' : '  ';
                ctx.push(`   ${mk} ${String(ln).padStart(4, ' ')} | ${srcLines[ln - 1]}`);
            }
            entry += `\n${ctx.join('\n')}`;
        }
        if (cLine >= 1 && cLine <= srcLines.length && (!loc || Math.abs(cLine - loc.line) > 3)) {
            const cFrom = Math.max(1, cLine - 5);
            const cTo = Math.min(srcLines.length, cLine + 2);
            const cCtx = [`   Caller call-site context (${filePath} line ${cLine}):`];
            for (let ln = cFrom; ln <= cTo; ln++) {
                const mk = (ln === cLine) ? '>>' : '  ';
                cCtx.push(`   ${mk} ${String(ln).padStart(4, ' ')} | ${srcLines[ln - 1]}`);
            }
            entry += `\n${cCtx.join('\n')}`;
        }
        return entry;
    });

    return `\n[Live Browser & WebGL2 Runtime Check — ${uniqueErrs.length} Error(s) Detected in ${filePath}]:\n${formatted.join('\n')}\nFix the error(s) above directly using \`edit_file\` (no shell commands needed).`;
}

async function executeClientToolCall(tc, turnRetrievedDocs = null) {
    const activeTools = getActiveToolsPayload();
    const isAuditLedgerTool = tc && (tc.name === 'record_finding' || tc.name === 'record_ruled_out');
    if (window.__currentAuditSliceId && tc && (tc.name === 'write_file' || tc.name === 'edit_file' || tc.name === 'create_3d_model' || tc.name === 'minnie_express')) {
        return `[Audit Slice Read-Only Guard: '${tc.name}' is disabled during security audit slices so the repository remains untouched. Call record_finding(...) to persist verified vulnerabilities into findings_ledger.jsonl.]`;
    }
    if (window.__auditHarvestOnlyMode && tc && !isAuditLedgerTool) {
        return `[Audit Slice Harvest Mode: Exploration steps for Slice ${window.__currentAuditSliceId || ''} are complete. Do NOT call '${tc.name}' now — immediately call record_finding(...) for every vulnerability you already verified in this slice (and record_ruled_out(...) for verified safe controls), or reply SLICE_CLEAN.]`;
    }
    const isMinnieAlias = tc && (tc.name === 'minnie_express' || tc.name === 'set_expression' || tc.name === 'avatar_expression' || tc.name === 'express_emotion' || tc.name === 'minnie_emotion');
    if (tc && tc.name && !isAuditLedgerTool && !activeTools.includes(tc.name) && !(isMinnieAlias && activeTools.includes('minnie_express')) && !tc.name.startsWith('mcp__') && !tc.name.startsWith('tinobruno-')) {
        console.warn(`[Tool Execution Guard] Tool '${tc.name}' is disabled in settings. Refusing execution.`);
        return `Error: Tool '${tc.name}' is disabled in user settings and cannot be executed.`;
    }

    if (tc.name === 'fetch_url') {
        let args = {};
        try {
            args = typeof tc.arguments === 'string' ? JSON.parse(tc.arguments) : (tc.arguments || {});
        } catch (e) {
            args = { url: tc.arguments };
        }
        let url = args.url || '';
        if (!url.startsWith('http://') && !url.startsWith('https://')) {
            url = `https://www.google.com/search?q=${encodeURIComponent(url)}&hl=en&gl=us`;
        }
        const mode = args.mode || 'text';
        const pattern = args.pattern || '';
        const maxChars = args.max_chars || 4000;

        const fetchRes = await executeBrowserFetch(url, mode, pattern, maxChars);
        if (typeof fetchRes === 'object' && fetchRes !== null) {
            if (fetchRes.retrieved_document && turnRetrievedDocs) {
                turnRetrievedDocs.push(fetchRes.retrieved_document);
            }
            return fetchRes.output || JSON.stringify(fetchRes);
        }
        return fetchRes;
    } else if (tc.name === 'web_search' || tc.name === 'google_search' || tc.name === 'youtube_search') {
        let args = {};
        try {
            args = typeof tc.arguments === 'string' ? JSON.parse(tc.arguments) : (tc.arguments || {});
        } catch (e) {
            args = { query: tc.arguments };
        }
        const query = args.query || '';
        let isMedia = (tc.name === 'youtube_search') || ((agenticSettings.fastMediaSearch !== false) && isMediaSearchQuery(query));

        // Disambiguate accidental youtube_search calls for general search requests (e.g. "search Tino Bruno", "who is ...")
        if (tc.name === 'youtube_search' && !isMediaSearchQuery(query)) {
            const latestUserMsg = getUserMessageText(chatHistory.filter(m => m.role === 'user').slice(-1)[0]).trim().toLowerCase();
            const hasMediaKeywords = isMediaSearchQuery(latestUserMsg);
            if (!hasMediaKeywords && (latestUserMsg.startsWith('search') || latestUserMsg.startsWith('cerca') || latestUserMsg.startsWith('who is') || latestUserMsg.startsWith('chi è') || latestUserMsg.startsWith('find'))) {
                console.log('[Tool Dispatcher] Overriding accidental youtube_search -> web_search for general search query:', query);
                isMedia = false;
            }
        }

        // 1. If fast media search is enabled or tool is youtube_search, try direct YouTube search first (0 API cost)
        if (isMedia) {
            try {
                const ytRes = await fetch(`${getApiBase()}/api/tool/execute`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        name: 'youtube_search',
                        arguments: JSON.stringify({ query: query, num_results: Math.min(args.num_results || 3, 3) }),
                        timeout_ms: 10000
                    })
                });
                const ytData = await ytRes.json();
                if (ytData && ytData.output) {
                    if (ytData.retrieved_document) {
                        addRetrievedDocument(ytData.retrieved_document);
                        if (turnRetrievedDocs) turnRetrievedDocs.push(ytData.retrieved_document);
                        // Defers preview playback until actual content streaming starts
                    }
                    return ytData.output;
                }
            } catch (ytErr) {
                console.warn('[YouTube Direct Search] Execution error:', ytErr);
            }

            // Dedicated youtube_search tool should NEVER fall through to general web search provider (e.g. Tavily)
            if (tc.name === 'youtube_search') {
                return `No YouTube videos found for query: "${query}".`;
            }
        }

        const provider = args.provider || agenticSettings.searchProvider || 'tavily';
        const tavilyKey = args.tavily_api_key || args.api_key || agenticSettings.tavilyApiKey || '';

        // Direct JavaScript Tavily AI execution (SDK Equivalent: @tavily/core)
        if (provider === 'tavily' && tavilyKey) {
            try {
                const tavilyResult = await executeTavilySearchJS(query, tavilyKey, args.num_results || 5);
                if (tavilyResult && !tavilyResult.error) {
                    if (tavilyResult.retrieved_document) {
                        addRetrievedDocument(tavilyResult.retrieved_document);
                        if (turnRetrievedDocs) turnRetrievedDocs.push(tavilyResult.retrieved_document);
                    }
                    return tavilyResult.output;
                }
            } catch (jsErr) {
                console.warn('[Tavily JS Client] Direct fetch fallback to backend:', jsErr);
            }
        }

        if (!args.provider && agenticSettings.searchProvider) args.provider = agenticSettings.searchProvider;
        if (!args.tavily_api_key && agenticSettings.tavilyApiKey) args.tavily_api_key = agenticSettings.tavilyApiKey;
        if (!args.api_key && agenticSettings.tavilyApiKey) args.api_key = agenticSettings.tavilyApiKey;
        if (!args.searxng_url && agenticSettings.searxngUrl) args.searxng_url = agenticSettings.searxngUrl;
        if (!args.brave_api_key && agenticSettings.braveApiKey) args.brave_api_key = agenticSettings.braveApiKey;
        if (!args.serper_api_key && agenticSettings.serperApiKey) args.serper_api_key = agenticSettings.serperApiKey;
        if (!args.api_key && agenticSettings.googleApiKey) args.api_key = agenticSettings.googleApiKey;
        if (!args.google_search_api_key && agenticSettings.googleApiKey) args.google_search_api_key = agenticSettings.googleApiKey;
        if (!args.cx && agenticSettings.googleCx) args.cx = agenticSettings.googleCx;
        if (!args.google_search_cx && agenticSettings.googleCx) args.google_search_cx = agenticSettings.googleCx;

        try {
            const res = await fetch(`${getApiBase()}/api/tool/execute`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name: 'web_search',
                    arguments: JSON.stringify(args),
                    timeout_ms: (agenticSettings.timeoutSec || 60) * 1000
                })
            });
            const data = await res.json();
            if (data.retrieved_document) {
                addRetrievedDocument(data.retrieved_document);
                if (turnRetrievedDocs) turnRetrievedDocs.push(data.retrieved_document);
            }
            if (typeof data.output === 'string' && data.output.trim().length > 0) {
                return data.output;
            }
            return `[Web Search Results: "${query}"]\nNo matching web results were returned for this query (0 hits or search provider rate-limited repeated queries). Do NOT repeat similar web_search calls — synthesize your answer now using any results already gathered above and your general knowledge.`;
        } catch (err) {
            return `[Failed to execute ${tc.name}: ${err.message}]`;
        }
    } else if (tc.name === 'create_3d_model' || tc.name === 'model_3d') {
        let args = {};
        try {
            args = typeof tc.arguments === 'string' ? JSON.parse(tc.arguments) : (tc.arguments || {});
        } catch (e) {
            const rawArgs = String(tc.arguments || '');
            const xmlCode = rawArgs.match(/<\s*parameter\s*(?:name\s*)?=\s*["']?code["']?[^>]*>([\s\S]*?)(?:<\/\s*parameter\s*>|$)/i);
            if (xmlCode && xmlCode[1]) {
                const xmlName = rawArgs.match(/<\s*parameter\s*(?:name\s*)?=\s*["']?name["']?[^>]*>([\s\S]*?)(?:<\/\s*parameter\s*>|$)/i);
                args = {
                    name: xmlName && xmlName[1] ? xmlName[1].trim() : '3D Model',
                    code: xmlCode[1].replace(/^\r?\n/, '').replace(/\r?\n$/, '')
                };
            } else {
                const cIdx = rawArgs.search(/"code"\s*:\s*"/);
                if (cIdx !== -1) {
                    const rawSlice = rawArgs.slice(cIdx).replace(/^"code"\s*:\s*"/, '').replace(/"\s*\}\s*\}?\s*$/, '');
                    args = { code: rawSlice.replace(/\\n/g, '\n').replace(/\\r/g, '\r').replace(/\\t/g, '\t').replace(/\\"/g, '"').replace(/\\\\/g, '\\') };
                } else {
                    args = { code: rawArgs };
                }
            }
        }
        const modelCode = (args.code || '')

            .replace(/^```(?:javascript|js)?\s*\r?\n?/i, '')

            .replace(/\r?\n?```\s*$/i, '')

            .replace(/"\s*\}\s*\}\s*,?\s*\{\s*"(?:name|tool|function|action)"[\s\S]*$/i, '')

            .replace(/"\s*\}\s*$/, '')

            .trim();
        const modelName = args.name || '3D Model';
        const isRealThreeJs = modelCode &&
            modelCode.length >= 60 &&
            !/^placeholder$/i.test(modelCode) &&
            !/^\s*<!doctype\s+html/i.test(modelCode) &&
            /(?:THREE\.|createModel|scene\.add|BufferGeometry|Mesh)/.test(modelCode);
        if (isRealThreeJs) {
            window.lastUserPromptWas3D = true;
            loadHtmlIntoPreview(modelCode, true);
            if (typeof ThreeStudio !== 'undefined') {
                ThreeStudio.openWithCode(modelCode);
            }
            return `Successfully generated and loaded 3D model "${modelName}" into 3D Studio.`;
        }
        return `Error: create_3d_model rejected because 'code' is missing, a placeholder, or not valid Three.js geometry code. Do NOT call create_3d_model for HTML pages or 2D WebGL apps — write the complete HTML file to the workspace using write_file (which automatically opens in Live Preview) or output a \`\`\`html code block.`;
    } else if (tc.name === 'minnie_express' || tc.name === 'set_expression' || tc.name === 'avatar_expression' || tc.name === 'express_emotion' || tc.name === 'minnie_emotion') {
        let args = {};
        try {
            args = typeof tc.arguments === 'string' ? JSON.parse(tc.arguments) : (tc.arguments || {});
        } catch (e) {
            args = { expression: String(tc.arguments || 'wink').trim() };
        }
        const expr = args.expression || args.emotion || 'wink';
        const dur = args.duration_sec !== undefined ? Number(args.duration_sec) : 6;
        const resolved = window.MinnieAvatar ? window.MinnieAvatar.express(expr, dur) : expr;
        return `Minnie avatar is now expressing '${resolved}' in the Web UI. Now deliver your response to the user without calling minnie_express again in this turn.`;
    } else {
        try {
            let execArgs = tc.arguments;
            if (tc.name === 'read_file') {
                try {
                    const parsed = (typeof tc.arguments === 'string') ? JSON.parse(tc.arguments) : Object.assign({}, tc.arguments || {});
                    if (parsed && typeof parsed === 'object' && !parsed.max_bytes) {
                        const modelMaxCtx = (currentModelData && currentModelData.max_context_length) ? currentModelData.max_context_length : 16384;
                        if (window.__currentAuditSliceId && modelMaxCtx <= 20480) {
                            parsed.max_bytes = 12000;
                        } else {
                            parsed.max_bytes = (modelMaxCtx <= 8192) ? 6000 : ((modelMaxCtx <= 20480) ? 18000 : 28000);
                        }
                        execArgs = JSON.stringify(parsed);
                    }
                } catch (_) {}
            }
            const res = await fetch(`${getApiBase()}/api/tool/execute`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name: tc.name,
                    arguments: execArgs,
                    session_id: currentSessionId || '',
                    slice: window.__currentAuditSliceId || '',
                    timeout_ms: (agenticSettings.timeoutSec || 60) * 1000,
                    require_external_authorization: agenticSettings.requireAuth !== false,
                    workspace_boundary_enforced: agenticSettings.boundaryEnforced !== false,
                    authorized_paths: agenticSettings.authorizedPaths || []
                })
            });
            const data = await res.json();
            if (data.authorization_required) {
                showAuthPrompt(data.authorization_required.tool, data.authorization_required.path, tc.id);
            }
            if (data.retrieved_document) {
                addRetrievedDocument(data.retrieved_document);
                if (turnRetrievedDocs) turnRetrievedDocs.push(data.retrieved_document);
            }
            let previewRuntimeNote = '';
            if (tc.name === 'write_file' && !data.authorization_required && !(typeof data.output === 'string' && data.output.startsWith('[Error'))) {
                try {
                    const wArgs = (typeof tc.arguments === 'string') ? JSON.parse(tc.arguments) : (tc.arguments || {});
                    const wPath = String(wArgs.path || '').trim();
                    const wContent = String(wArgs.content || '');
                    if (/\.html?$/i.test(wPath) && /<(?:!doctype|html|body|canvas|script)/i.test(wContent)) {
                        loadHtmlIntoPreview(wContent, true);
                        if (editorFileBadge) {
                            editorFileBadge.textContent = wPath;
                            editorFileBadge.title = wPath;
                            editorFileBadge.classList.remove('hidden');
                        }
                        previewRuntimeNote = await collectLivePreviewRuntimeFeedback(wPath, wContent);
                    }
                } catch (_) {}
            } else if (tc.name === 'edit_file' && !data.authorization_required && !(typeof data.output === 'string' && data.output.startsWith('[Error'))) {
                try {
                    const eArgs = (typeof tc.arguments === 'string') ? JSON.parse(tc.arguments) : (tc.arguments || {});
                    const ePath = String(eArgs.path || '').trim();
                    if (/\.html?$/i.test(ePath)) {
                        const openRes = await fetch(`${getApiBase()}/api/workspace/open-file`, {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({
                                path: ePath,
                                session_id: currentSessionId || '',
                                authorized_paths: (agenticSettings && Array.isArray(agenticSettings.authorizedPaths)) ? agenticSettings.authorizedPaths : []
                            })
                        });
                        const openData = await openRes.json();
                        if (openRes.ok && openData && openData.ok && openData.content) {
                            loadHtmlIntoPreview(openData.content, true);
                            if (editorFileBadge) {
                                editorFileBadge.textContent = ePath;
                                editorFileBadge.title = openData.abs_path || ePath;
                                editorFileBadge.classList.remove('hidden');
                            }
                            previewRuntimeNote = await collectLivePreviewRuntimeFeedback(ePath, openData.content);
                        }
                    }
                } catch (_) {}
            } else if (tc.name === 'execute_command' && !data.authorization_required) {
                try {
                    const cArgs = (typeof tc.arguments === 'string') ? JSON.parse(tc.arguments) : (tc.arguments || {});
                    const cmdStr = String(cArgs.command || '');
                    const htmlRefMatch = cmdStr.match(/([A-Za-z0-9_./\\-]+\.html?)\b/i);
                    const candidateHtml = htmlRefMatch ? htmlRefMatch[1].replace(/^['"]|['"]$/g, '') : ((editorFileBadge && /\.html?$/i.test(editorFileBadge.textContent.trim())) ? editorFileBadge.textContent.split('·')[0].trim() : '');
                    if (candidateHtml && !/^https?:/i.test(candidateHtml)) {
                        const openRes = await fetch(`${getApiBase()}/api/workspace/open-file`, {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({
                                path: candidateHtml,
                                session_id: currentSessionId || '',
                                authorized_paths: (agenticSettings && Array.isArray(agenticSettings.authorizedPaths)) ? agenticSettings.authorizedPaths : []
                            })
                        });
                        const openData = await openRes.json();
                        if (openRes.ok && openData && openData.ok && openData.content && openData.content !== currentHtmlCode && /<(?:!doctype|html|body|canvas|script)/i.test(openData.content)) {
                            loadHtmlIntoPreview(openData.content, true);
                            if (editorFileBadge) {
                                editorFileBadge.textContent = candidateHtml;
                                editorFileBadge.title = openData.abs_path || candidateHtml;
                                editorFileBadge.classList.remove('hidden');
                            }
                        }
                    }
                } catch (_) {}
            }
            if (typeof data.output === 'string' && data.output.length > 0) {
                return data.output + previewRuntimeNote;
            }
            return '[Tool executed successfully with no output]' + previewRuntimeNote;
        } catch (err) {
            return `[Failed to execute ${tc.name}: ${err.message}]`;
        }
    }
}

function isSecurityAuditPrompt(promptText) {
    if (!promptText || typeof promptText !== 'string') return false;
    if (promptText.includes('<security_audit_protocol>')) return true;
    const lower = promptText.toLowerCase();
    const directPhrases = [
        'security assessment', 'security audit', 'security review', 'security scan',
        'security analysis', 'security evaluation', 'vulnerability assessment',
        'vulnerability audit', 'vulnerability scan', 'vulnerability analysis',
        'find vulnerabilities', 'find security', 'check for vulnerabilities',
        'look for vulnerabilities', 'search for vulnerabilities', 'hunt for vulnerabilities',
        'code audit', 'source code audit', 'repo audit', 'repository audit',
        'audit this project', 'audit the project', 'audit this repo', 'audit the repo',
        'audit this codebase', 'audit the codebase', 'penetration test', 'pentest',
        'leaked sensitive', 'sensitive info', 'sensitive data', 'leaked secret',
        'leaked credential', 'leaked key', 'leaked token', 'secret scan',
        'check for secrets', 'check for leaks', 'check for leaked',
        'exposed secrets', 'exposed credentials', 'opsec',
        'analisi di sicurezza', 'audit di sicurezza', 'valutazione di sicurezza',
        'revisione di sicurezza', 'trova vulnerabilit', 'cerca vulnerabilit',
        'controlla vulnerabilit', 'informazioni sensibili', 'dati sensibili',
        'segreti esposti', 'credenziali esposte'
    ];
    for (const p of directPhrases) {
        if (lower.includes(p)) return true;
    }
    if (/\baudit\s+(?:in\s+|of\s+|on\s+)?(?:[a-z]:[\\/]?[a-z0-9_.-]+|\/[a-z0-9_.-]+)/.test(lower)) return true;
    const hasSecTerm = /(?:vulnerabilit|hardcoded\s+(?:secret|password|key)|clear\s*text\s+password|cleartext\s+password|security\s+(?:bug|issue|flaw))/.test(lower);
    const hasRepoTarget = /(?:project|repo|codebase|workspace|github\.com|gitlab\.com|bitbucket\.org|progetto|codice|[a-z]:[\\/]?[a-z0-9_.-]+)/.test(lower);
    const isPureDef = /^(?:what\s+is\s+|what\s+are\s+|explain\s+|cos'è\s+|cosa\s+sono\s+)/.test(lower);
    return hasSecTerm && hasRepoTarget && !isPureDef;
}

async function sendMessage(options = {}) {
    const resumeDoc = (options && options.resumeCheckpoint) ? options.resumeCheckpoint : null;
    const text = resumeDoc ? (resumeDoc.last_user_prompt || currentSessionTitle || 'Continue task') : chatInput.value.trim();
    if ((!text && !resumeDoc) || isGenerating) return;

    const existingResumeBanner = document.getElementById('active-session-resume-banner');
    if (existingResumeBanner) existingResumeBanner.remove();
    loadedResumableSession = null;

    const wasVoicePrompt = !resumeDoc && ((options && options.fromVoice === true) || isCurrentInputFromVoice || (typeof isVoiceRecording !== 'undefined' && isVoiceRecording));
    isCurrentInputFromVoice = false;

    // Immediately terminate any ongoing voice recognition and detach handlers so trailing results cannot write to input
    if (typeof terminateVoiceRecognition === 'function') {
        terminateVoiceRecognition();
    } else if (typeof stopVoiceRecognition === 'function') {
        stopVoiceRecognition(false);
    }
    if (typeof stopTtsAudio === 'function') {
        stopTtsAudio();
    }

    // Immediately hide inline preview button on sending a new message
    const previewBtn = document.getElementById('preview-btn-chatbar');
    if (previewBtn) previewBtn.classList.add('hidden');

    if (currentAbortController) {
        currentAbortController.abort();
    }
    currentAbortController = new AbortController();

    // Clean chat input and reset all dictation buffers
    if (!resumeDoc) {
        chatInput.value = '';
        preSpeechInputValue = '';
        speechFinalTranscript = '';
        chatInput.style.height = 'auto';
    }
    sendBtn.disabled = true;
    setGeneratingState(true);
    // Detect if user prompt is genuinely asking for 3D Studio / Three.js mesh creation (never trigger on 2D HTML/WebGL prompts)
    const isExplicitHtmlOr2d = /(?:\.html\b|<!doctype\s+html|\b2d\b|navier[-–]stokes|```html)/i.test(text);
    const is3dPrompt = !isExplicitHtmlOr2d && (
        /(?:\b3d\b|three\.?js|\bgltf\b|\bglb\b|3d\s+(?:model|mesh|scene|object))/i.test(text) ||
        (!resumeDoc && activeImageAttachment && /(?:3d|mesh|reconstruct)/i.test(text))
    );
    window.lastUserPromptWas3D = is3dPrompt;
    if (is3dPrompt && !resumeDoc) {
        if (!isPreviewOpen) openPreviewPanel();
        switchPreviewTab('tab-3d');
    }

    if (!currentSessionId) {
        currentSessionId = (resumeDoc && resumeDoc.id) ? resumeDoc.id : generateSessionId();
        currentSessionCreatedAt = (resumeDoc && resumeDoc.created_at) ? resumeDoc.created_at : Date.now();
    }
    if (!currentSessionTitle) {
        currentSessionTitle = (resumeDoc && resumeDoc.title) ? resumeDoc.title : (text || 'Image Analysis').slice(0, 72);
    }

    // Index where this turn starts in chatHistory
    let turnHistoryStartIndex = chatHistory.length;
    let assistantMsgDiv = null;
    let currentTurnUIRecord = null;
    let attachedImg = null;

    if (resumeDoc) {
        if (Array.isArray(resumeDoc.chat_history) && chatHistory.length === 0) {
            chatHistory = resumeDoc.chat_history.slice();
        }
        // Guard against firing a duplicate post-EOS assistant request when the last assistant message had already finished!
        if (chatHistory.length > 0 && chatHistory[chatHistory.length - 1].role === 'assistant') {
            const tailAsst = chatHistory[chatHistory.length - 1];
            const hasPendingTools = Array.isArray(tailAsst.tool_calls) && tailAsst.tool_calls.length > 0;
            if (!hasPendingTools) {
                const prevText = String(tailAsst.content || '');
                const fenceCount = (prevText.match(/```/g) || []).length;
                const looksComplete = prevText.trim().length > 0 && (fenceCount % 2 === 0);
                if (looksComplete) {
                    sendBtn.disabled = false;
                    setGeneratingState(false);
                    const turnHtmlDone = getTurnHtmlCode(null, prevText);
                    if (turnHtmlDone && shouldAllowMarkdownPreviewOverride(turnHtmlDone)) {
                        loadHtmlIntoPreview(turnHtmlDone, is3DContent(turnHtmlDone));
                    }
                    saveCurrentSessionToServer({ status: 'completed', canResume: false });
                    return;
                }
                chatHistory.pop();
            }
        }
        turnHistoryStartIndex = (typeof resumeDoc.turn_history_start_idx === 'number')
            ? resumeDoc.turn_history_start_idx
            : Math.max(0, chatHistory.findLastIndex ? chatHistory.findLastIndex(m => m.role === 'user' && !String(m.content || '').startsWith('[')) : 0);

        const allAsst = messagesContainer.querySelectorAll('.message.assistant');
        assistantMsgDiv = allAsst.length > 0 ? allAsst[allAsst.length - 1] : null;
        if (!assistantMsgDiv) {
            appendMessage('user', text);
            assistantMsgDiv = createMessageContainer('assistant');
            messagesContainer.appendChild(assistantMsgDiv);
        }
        if (currentSessionTurnsUI.length > 0) {
            currentTurnUIRecord = currentSessionTurnsUI[currentSessionTurnsUI.length - 1];
        } else {
            currentTurnUIRecord = { userText: text, wasVoice: false, assistant: { rounds: [], finalContent: '', elapsedSec: 0 } };
            currentSessionTurnsUI.push(currentTurnUIRecord);
        }
    } else {
        // Add user message (with optional image attachment)
        let userMsgContent = text;
        if (activeImageAttachment) {
            attachedImg = Object.assign({}, activeImageAttachment);
            window.__lastUploadedImage = attachedImg.dataUrl;
            if (!window.__lastUploadedImageElement || window.__lastUploadedImageElement.src !== attachedImg.dataUrl) {
                const cachedImg = new Image();
                cachedImg.crossOrigin = 'anonymous';
                cachedImg.src = attachedImg.dataUrl;
                window.__lastUploadedImageElement = cachedImg;
            }
            let sendText = text ? text.trim() : "";
            let lower = sendText.toLowerCase();
            if (!sendText || lower === "describe this image" || lower === "describe the image" || lower === "describe image" || lower === "what is this" || lower === "what is this?" || lower === "what's this") {
                sendText = "What is shown in this image?";
            }
            userMsgContent = [
                { type: "text", text: sendText },
                { type: "image_url", image_url: { url: attachedImg.dataUrl } }
            ];
            removeImageAttachment();
            if (typeof ThreeStudio !== 'undefined' && ThreeStudio.updatePhotoTextureButtons) {
                ThreeStudio.updatePhotoTextureButtons();
            }
        }
        appendMessage('user', text || "Describe this image", attachedImg, wasVoicePrompt);
        chatHistory.push({ role: 'user', content: userMsgContent });

        // Create assistant message container
        assistantMsgDiv = createMessageContainer('assistant');
        messagesContainer.appendChild(assistantMsgDiv);
        currentTurnUIRecord = {
            userText: text || "Describe this image",
            wasVoice: wasVoicePrompt,
            imageMeta: attachedImg ? { filename: attachedImg.filename || 'image.png', filesize: attachedImg.filesize || '' } : null,
            assistant: { rounds: [], finalContent: '', elapsedSec: 0 }
        };
        currentSessionTurnsUI.push(currentTurnUIRecord);
    }

    if (typeof resetStreamingTtsSession === 'function') {
        resetStreamingTtsSession(assistantMsgDiv);
    }

    const activeTools = getActiveToolsPayload();
    const isSecurityAuditTurn = resumeDoc
        ? !!resumeDoc.is_security_audit
        : (!window.serverToolsDisabled && !(zdbSettings && zdbSettings.enabled) && activeTools.length > 0 && isSecurityAuditPrompt(text));

    const isEffortNone = reasoningEffort ? (reasoningEffort.value === 'none') : false;
    const isThinkingChecked = thinkingEnabled ? thinkingEnabled.checked : true;
    const isQwen4Family = !!(typeof currentModelId === 'string' && currentModelId.toLowerCase().includes('qwen4'));
    const baseThinking = (attachedImg && !isQwen4Family) ? false : ((isThinkingChecked && !isEffortNone) || isSecurityAuditTurn);
    // Voice prompt speed optimization: disable thinking on the fly for fast conversational responses (unless running a security audit)
    const isVoiceBypassThinking = !isSecurityAuditTurn && wasVoicePrompt && (typeof voiceSettings === 'undefined' || voiceSettings.disableThinkingForVoice !== false);
    const isThinking = isVoiceBypassThinking ? false : baseThinking;
    const modelMaxCtxForTurn = (currentModelData && currentModelData.max_context_length) ? currentModelData.max_context_length : 16384;
    const autoAuditRounds = (modelMaxCtxForTurn <= 8192) ? 45 : ((modelMaxCtxForTurn <= 20480) ? 100 : 140);
    const rawSliderTemp = parseFloat(tempSlider ? tempSlider.value : 0.7);
    const turnTemperature = rawSliderTemp;
    const rawEffort = reasoningEffort ? reasoningEffort.value : 'high';
    const turnReasoningEffort = isThinking ? ((rawEffort === 'none' && isSecurityAuditTurn) ? 'high' : rawEffort) : 'none';
    const effectiveTurnMode = isSecurityAuditTurn ? 'agentic' : currentOperationalMode;
    if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
        currentTurnUIRecord.assistant.mode = effectiveTurnMode;
    }

    // Attach or create the Process Timeline / Chat Thought Drawer + Final Response Container
    let turnTimelineObj = null;
    const existingTlDetails = assistantMsgDiv.querySelector('details.agentic-process-timeline');
    if (existingTlDetails) {
        existingTlDetails.remove();
    }
    turnTimelineObj = createAgenticTimelineDOM(assistantMsgDiv, effectiveTurnMode === 'agentic', effectiveTurnMode);

    let reasoningBlock = null;
    let reasoningContent = null;
    let currentRoundCard = null;
    let mainContent = assistantMsgDiv.querySelector('.final-response-container');
    if (!mainContent) {
        mainContent = document.createElement('div');
        mainContent.className = 'final-response-container';
        assistantMsgDiv.querySelector('.msg-content').appendChild(mainContent);
    }
    // Ensure thought/timeline drawer always sits above the final response container
    if (turnTimelineObj && turnTimelineObj.details && mainContent.parentElement === turnTimelineObj.details.parentElement) {
        mainContent.parentElement.insertBefore(turnTimelineObj.details, mainContent);
    }
    let maxRounds = resumeDoc && resumeDoc.max_rounds
        ? resumeDoc.max_rounds
        : ((zdbSettings && zdbSettings.enabled)
            ? 1
            : (isSecurityAuditTurn ? Math.max(agenticSettings.maxToolRounds || 25, autoAuditRounds) : (agenticSettings.maxToolRounds || 25)));

    // Initial visual feedback while engine starts thinking/elaborating
    const liveIndicator = document.createElement('div');
    liveIndicator.className = 'elaboration-status-badge';
    liveIndicator.id = 'live-status-indicator';
    liveIndicator.innerHTML = `
        <span class="tool-pulse-spinner"></span>
        <span class="status-msg-text">${
            resumeDoc
                ? `▶️ Resuming session from Step ${(resumeDoc.round || 0) + 1}...`
                : (isSecurityAuditTurn
                    ? `🛡️ Autonomous Security Audit Protocol active (Agentic, up to ${maxRounds} tool steps)`
                    : (isVoiceBypassThinking
                        ? '⚡ Fast voice response (thinking bypassed)'
                        : ((zdbSettings && zdbSettings.enabled)
                            ? '⚡ Zero Decode Bypass: Evaluating step-0 logit distribution...'
                            : (isThinking ? 'Thinking and preparing response' : (attachedImg ? 'Analyzing image and preparing response' : 'Preparing response')))))
        }</span>
        <div class="elaboration-dots"><span></span><span></span><span></span></div>
    `;
    mainContent.appendChild(liveIndicator);
    const parsedBudget = thinkingBudget ? parseInt(thinkingBudget.value, 10) : 0;
    const rawBudget = (Number.isFinite(parsedBudget) && parsedBudget >= 0) ? parsedBudget : 0;
    const budgetVal = isThinking ? rawBudget : 0;
    const parsedMaxTok = tokensInput ? parseInt(tokensInput.value, 10) : 0;
    const turnMaxTokens = (Number.isFinite(parsedMaxTok) && parsedMaxTok >= 0) ? parsedMaxTok : 0;

    const startTime = performance.now();
    let totalPromptTokens = 0;
    let totalCompletionTokens = 0;
    let turnRetrievedDocs = [];
    let isReasoningDone = false;
    let turnMediaPreviewLoaded = false;
    let lastRoundContent = "";
    let turnZdbMetadata = null;

    // Engine performance & tool execution timing tracking
    let round1TtftMs = null;
    let totalPrefillMs = 0;
    let totalDecodeMs = 0;
    let turnToolTimeMs = 0;
    let turnToolCallsCount = resumeDoc ? (resumeDoc.tool_calls_count || 0) : 0;

    let lastTurnUsage = null;
    let turnEvaluatedTokens = 0;
    let turnCachedTokens = 0;
    let turnPrefillTps = 0;
    let turnPrefillSec = 0;
    let turnDecodeTps = 0;
    let turnDecodeSec = 0;

    const accumulateUsageStats = (u) => {
        if (!u || typeof u !== 'object') return;
        lastTurnUsage = u;
        if (typeof u.prompt_tokens === 'number' && u.prompt_tokens > 0) {
            totalPromptTokens = u.prompt_tokens;
        }
        if (typeof u.completion_tokens === 'number' && u.completion_tokens > 0) {
            totalCompletionTokens += u.completion_tokens;
        }
        if (typeof u.evaluated_prompt_tokens === 'number' && u.evaluated_prompt_tokens > 0) {
            turnEvaluatedTokens += u.evaluated_prompt_tokens;
        }
        if (typeof u.prefill_sec === 'number' && u.prefill_sec > 0) {
            turnPrefillSec += u.prefill_sec;
        }
        if (typeof u.prefill_tps === 'number' && u.prefill_tps > 0) {
            turnPrefillTps = u.prefill_tps;
        }
        if (typeof u.decode_sec === 'number' && u.decode_sec > 0) {
            turnDecodeSec += u.decode_sec;
        }
        if (typeof u.decode_tps === 'number' && u.decode_tps > 0) {
            turnDecodeTps = u.decode_tps;
        }
        const cTok = (u.prompt_tokens_details && typeof u.prompt_tokens_details.cached_tokens === 'number')
            ? u.prompt_tokens_details.cached_tokens
            : (typeof u.cached_prompt_tokens === 'number' ? u.cached_prompt_tokens : undefined);
        if (typeof cTok === 'number') {
            turnCachedTokens = Math.max(turnCachedTokens, cTok);
        }
        if (typeof u.server_tool_calls === 'number' && u.server_tool_calls > 0) {
            turnToolCallsCount += u.server_tool_calls;
        }
        if (typeof u.server_tool_sec === 'number' && u.server_tool_sec > 0) {
            turnToolTimeMs += u.server_tool_sec * 1000.0;
        }
        if (u.kv_cache && typeof renderKvCacheStatusUI === 'function') {
            renderKvCacheStatusUI(u.kv_cache);
        }
    };

    let round = resumeDoc ? (resumeDoc.round || 0) : 0;
    let totalDisplayStep = (currentTurnUIRecord && Array.isArray(currentTurnUIRecord.assistant.rounds))
        ? currentTurnUIRecord.assistant.rounds.length
        : round;
    let lastFinishReason = 'stop';
    const turnExecutedToolRounds = new Map();
    let consecutiveDuplicateRounds = 0;
    const duplicateWindowRounds = (modelMaxCtxForTurn <= 20480) ? 3 : 10;
    const clientToolOutputCap = (modelMaxCtxForTurn <= 8192) ? 8000 : ((modelMaxCtxForTurn <= 20480) ? 20500 : 32000);
    let turnExecutedSearch = false;
    let turnSearchCallsCount = 0;
    let chatSearchBudgetReached = false;
    let emptyReplyRetried = false;
    let turnEncounteredToolIssue = false;
    let preReportAuditGateDone = resumeDoc ? !!resumeDoc.pre_report_gate_done : false;
    let lastCallerGrepRound = (resumeDoc && typeof resumeDoc.last_caller_grep_round === 'number') ? resumeDoc.last_caller_grep_round : -999;
    let lastTargetedReReadRound = (resumeDoc && typeof resumeDoc.last_targeted_reread_round === 'number') ? resumeDoc.last_targeted_reread_round : -999;
    let auditMidProgressNudges = resumeDoc ? (resumeDoc.audit_nudges || 0) : 0;
    const distinctSourceFilesRead = new Set((resumeDoc && Array.isArray(resumeDoc.files_inspected_list)) ? resumeDoc.files_inspected_list : []);
    let turnWasInterrupted = false;

    if (resumeDoc) {
        const cs = resumeDoc.compaction_state || {};
        activeTurnCompactionState = {
            active: true,
            turnStartIdx: turnHistoryStartIndex,
            compactedUpToIdx: cs.compactedUpToIdx || (turnHistoryStartIndex + 1),
            compactedUpToRound: cs.compactedUpToRound || 0,
            frozenLedgerText: cs.frozenLedgerText || '',
            factLedger: Array.isArray(resumeDoc.fact_ledger) ? resumeDoc.fact_ledger.slice() : []
        };
    } else {
        activeTurnCompactionState = {
            active: true,
            turnStartIdx: turnHistoryStartIndex,
            compactedUpToIdx: turnHistoryStartIndex + 1,
            compactedUpToRound: 0,
            frozenLedgerText: '',
            factLedger: []
        };
    }

    let hasAuditExports = !!(resumeDoc && resumeDoc.has_audit_exports);
    let auditV2State = (resumeDoc && resumeDoc.audit_v2_state)
        ? JSON.parse(JSON.stringify(resumeDoc.audit_v2_state))
        : { completed_slices: [], critic_done: false };

    const buildCurrentCheckpointMeta = (statusStr, canResumeBool) => ({
        status: statusStr,
        can_resume: !!canResumeBool,
        last_user_prompt: text,
        is_security_audit: isSecurityAuditTurn,
        has_audit_exports: hasAuditExports,
        audit_v2_state: auditV2State,
        turn_history_start_idx: turnHistoryStartIndex,
        round,
        max_rounds: maxRounds,
        tool_calls_count: turnToolCallsCount,
        files_inspected_count: distinctSourceFilesRead.size,
        files_inspected_list: Array.from(distinctSourceFilesRead),
        pre_report_gate_done: preReportAuditGateDone,
        last_caller_grep_round: lastCallerGrepRound,
        last_targeted_reread_round: lastTargetedReReadRound,
        audit_nudges: auditMidProgressNudges
    });
    saveSessionCheckpoint(buildCurrentCheckpointMeta('in_progress', true));

    try {
        const apiUrl = `${getApiBase()}/v1/chat/completions`;

        function pythonJsonDumps(obj) {
            if (obj === undefined || obj === null) return 'null';
            if (typeof obj === 'boolean') return obj ? 'true' : 'false';
            if (typeof obj === 'number') return String(obj);
            if (typeof obj === 'string') return JSON.stringify(obj);
            if (Array.isArray(obj)) {
                return '[' + obj.map(pythonJsonDumps).join(', ') + ']';
            }
            if (typeof obj === 'object') {
                const entries = Object.entries(obj)
                    .filter(([_, v]) => v !== undefined)
                    .map(([k, v]) => `${JSON.stringify(k)}: ${pythonJsonDumps(v)}`);
                return '{' + entries.join(', ') + '}';
            }
            return JSON.stringify(obj) || 'null';
        }

        const clientUa = navigator.userAgent || '';
        const clientLang = (navigator.languages && navigator.languages.length) ? navigator.languages.join(',') : (navigator.language || 'en-US,en');
        const clientSecUa = (navigator.userAgentData && navigator.userAgentData.brands) ? navigator.userAgentData.brands.map(b => `"${b.brand}";v="${b.version}"`).join(', ') : '"Chromium";v="133", "Not(A:Brand";v="99", "Microsoft Edge";v="133"';
        const clientMobile = (navigator.userAgentData && navigator.userAgentData.mobile) ? '?1' : '?0';
        const clientPlatform = (navigator.userAgentData && navigator.userAgentData.platform) ? `"${navigator.userAgentData.platform}"` : '"Windows"';
        const clientCookies = document.cookie || '';

        if (isSecurityAuditTurn) {
            // ════════════════════════════════════════════════════════════════════════
            //  V2 Multi-Slice Security Audit Pipeline (Upgrades 1–6)
            //  Pass 0 Recon -> Clean-KV Slices A..D -> Critic & PoC -> Deterministic Render
            // ════════════════════════════════════════════════════════════════════════
            const baseOptMsgs = buildOptimizedMessagesPayload();
            const pinnedSystemMsg = (baseOptMsgs.length > 0 && baseOptMsgs[0].role === 'system')
                ? baseOptMsgs[0]
                : { role: 'system', content: 'You are a senior application security engineer.' };

            const isLocalAuditProvider = (currentLlmProvider || 'local') === 'local';
            const auditCloudTools = activeTools
                .filter(t => {
                    const tn = typeof t === 'string' ? t : (t?.function?.name || t?.name || '');
                    return tn !== 'write_file' && tn !== 'edit_file' && tn !== 'create_3d_model' && tn !== 'minnie_express';
                })
                .concat(['record_finding', 'record_ruled_out']);
            // On local provider, pass exact activeTools so messages[0] + tools matches the pinned 1,427-token
            // engine.system_kv_snapshot_ (<0.1ms prefix restore!); <audit_slice> already documents record_finding & record_ruled_out!
            const auditSliceTools = isLocalAuditProvider ? activeTools : auditCloudTools;

            const extractBestJsonObject = (str, preferredKey = '') => {
                if (!str || typeof str !== 'string') return null;
                const candidates = [];
                let depth = 0, startIdx = -1, inStr = false, escaped = false;
                for (let i = 0; i < str.length; i++) {
                    const ch = str[i];
                    if (inStr) {
                        if (escaped) { escaped = false; continue; }
                        if (ch === '\\') { escaped = true; continue; }
                        if (ch === '"') inStr = false;
                        continue;
                    }
                    if (ch === '"') { inStr = true; continue; }
                    if (ch === '{') {
                        if (depth === 0) startIdx = i;
                        depth++;
                    } else if (ch === '}') {
                        if (depth > 0) {
                            depth--;
                            if (depth === 0 && startIdx !== -1) {
                                try {
                                    const obj = JSON.parse(str.slice(startIdx, i + 1));
                                    if (obj && typeof obj === 'object' && !Array.isArray(obj)) {
                                        candidates.push(obj);
                                    }
                                } catch (_) {}
                                startIdx = -1;
                            }
                        }
                    }
                }
                if (candidates.length === 0) return null;
                if (preferredKey) {
                    for (let k = candidates.length - 1; k >= 0; k--) {
                        if (Object.prototype.hasOwnProperty.call(candidates[k], preferredKey)) {
                            return candidates[k];
                        }
                    }
                }
                return candidates[candidates.length - 1];
            };

            const streamAuditModelCall = async (msgs, opts = {}) => {
                const useThink = opts.enableThink !== undefined ? opts.enableThink : isThinking;
                const synthOnly = !!opts.synthesisOnly;
                const effBudget = opts.thinkingBudget !== undefined ? opts.thinkingBudget : budgetVal;
                const callStart = performance.now();
                let firstTokMs = null;
                const payload = {
                    model: currentModelId || 'deepseek-v4-flash',
                    llm_provider: currentLlmProvider || 'local',
                    messages: msgs,
                    max_tokens: opts.maxTokens !== undefined ? opts.maxTokens : turnMaxTokens,
                    temperature: turnTemperature,
                    repetition_penalty: parseFloat(repPenaltySlider ? repPenaltySlider.value : 1.00),
                    stream: true,
                    enable_thinking: useThink && !synthOnly,
                    thinking: { type: (useThink && !synthOnly) ? 'enabled' : 'disabled', budget_tokens: (useThink && !synthOnly) ? effBudget : 0 },
                    max_thinking_tokens: (useThink && !synthOnly) ? effBudget : 0,
                    reasoning_effort: (useThink && !synthOnly) ? turnReasoningEffort : 'none',
                    tools: synthOnly ? [] : (opts.toolsArr || auditSliceTools),
                    mode: 'agentic',
                    operational_mode: 'agentic',
                    intent_gating: false,
                    synthesis_only: synthOnly,
                    client_tool_execution: true,
                    disable_security_audit_auto: true
                };
                const resp = await fetch(apiUrl, {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                        'Accept': 'text/event-stream',
                        'X-Client-User-Agent': clientUa,
                        'X-Client-Accept-Language': clientLang
                    },
                    body: pythonJsonDumps(payload),
                    signal: currentAbortController.signal
                });
                if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
                const reader = resp.body.getReader();
                const dec = new TextDecoder('utf-8');
                let buf = '', rawText = '', rawReason = '', fReason = 'stop';
                let nativeCalls = [];

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    buf += dec.decode(value, { stream: true });
                    const lines = buf.split('\n');
                    buf = lines.pop();
                    for (const ln of lines) {
                        if (!ln.startsWith('data: ')) continue;
                        const ds = ln.slice(6);
                        if (ds === '[DONE]') break;
                        try {
                            const dj = JSON.parse(ds);
                            if (dj.kv_cache && typeof renderKvCacheStatusUI === 'function') renderKvCacheStatusUI(dj.kv_cache);
                            if (dj.usage) {
                                accumulateUsageStats(dj.usage);
                            }
                            if (dj.choices && dj.choices.length > 0) {
                                if (dj.choices[0].finish_reason) fReason = dj.choices[0].finish_reason;
                                const dlt = dj.choices[0].delta || {};
                                if ((dlt.reasoning_content || dlt.content || dlt.tool_calls) && firstTokMs === null) {
                                    firstTokMs = performance.now() - callStart;
                                    if (round1TtftMs === null) round1TtftMs = firstTokMs;
                                    totalPrefillMs += firstTokMs;
                                }
                                if (dlt.reasoning_content !== undefined) {
                                    rawReason += dlt.reasoning_content;
                                    if (opts.onReasoning) opts.onReasoning(rawReason);
                                }
                                if (dlt.content !== undefined) {
                                    rawText += dlt.content;
                                    if (opts.onContent) opts.onContent(rawText);
                                }
                                if (Array.isArray(dlt.tool_calls)) {
                                    for (const ntc of dlt.tool_calls) {
                                        const idx = ntc.index !== undefined ? ntc.index : nativeCalls.length;
                                        if (!nativeCalls[idx]) {
                                            nativeCalls[idx] = { id: ntc.id || `call_${Date.now()}_${idx}`, type: ntc.type || 'function', name: '', arguments: '' };
                                        }
                                        if (ntc.id) nativeCalls[idx].id = ntc.id;
                                        if (ntc.function) {
                                            if (ntc.function.name) nativeCalls[idx].name = ntc.function.name;
                                            if (ntc.function.arguments) nativeCalls[idx].arguments += ntc.function.arguments;
                                        }
                                    }
                                }
                            }
                        } catch (_) {}
                    }
                }
                nativeCalls = nativeCalls.filter(c => c && c.name);
                const endMs = performance.now() - callStart;
                if (firstTokMs !== null) totalDecodeMs += Math.max(0, endMs - firstTokMs);
                const part = partitionContentAndThinking(rawText);
                const combinedReason = (rawReason ? (rawReason + '\n' + part.thinking) : part.thinking).trim();
                const cleanVisible = stripToolCallsFromText(part.content);
                return { rawText, reasoning: combinedReason, cleanContent: cleanVisible, nativeCalls, finishReason: fReason, durationMs: endMs };
            };

            const liveBadge = document.getElementById('live-status-indicator');
            const setLiveStatus = (msg) => {
                if (liveBadge) {
                    const st = liveBadge.querySelector('.status-msg-text');
                    if (st) st.textContent = msg;
                }
            };

            // ── Stage 0: Pass-0 Deterministic Recon & Drift Map ──
            const promptHasGitUrl = /(?:https?:\/\/(?:www\.)?(?:github\.com|gitlab\.com|bitbucket\.org|codeberg\.org)\/|git@[A-Za-z0-9.-]+:)/i.test(text);
            setLiveStatus(promptHasGitUrl
                ? '🔍 Pass 0: Cloning / syncing target Git repository & running deterministic security recon...'
                : '🔍 Pass 0: Running deterministic Git pickaxe, sink indexer & config drift scan...');
            const p0Start = performance.now();
            const p0Res = await fetch(`${getApiBase()}/api/audit/pass0`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    session_id: currentSessionId,
                    prompt: text,
                    authorized_paths: agenticSettings.authorizedPaths || [],
                    require_external_authorization: agenticSettings.requireAuth !== false,
                    workspace_boundary_enforced: agenticSettings.boundaryEnforced !== false
                }),
                signal: currentAbortController.signal
            });
            const p0Data = await p0Res.json();
            const p0Dur = performance.now() - p0Start;

            if (p0Data && p0Data.authorization_required && p0Data.authorization_required.path) {
                const reqAuthPath = p0Data.authorization_required.path;
                if (liveBadge) liveBadge.remove();
                turnWasInterrupted = true;
                lastRoundContent = `🔒 **External Directory Authorization Required**\n\nThe requested target directory \`${reqAuthPath}\` is outside the active workspace sandbox (\`${agenticSettings.workspaceDir || './workspace'}\`). Use the authorization prompt to grant read access and automatically start the V2 security audit.`;
                renderMarkdownContent(lastRoundContent, mainContent);
                chatHistory.push({ role: 'assistant', content: lastRoundContent });
                showAuthPrompt(p0Data.authorization_required.tool || 'security_audit', reqAuthPath, 'pass0', text);
            } else if (!p0Data || p0Data.ok === false) {
                if (liveBadge) liveBadge.remove();
                turnWasInterrupted = true;
                lastRoundContent = `⚠️ **Security Audit Target Resolution Failed**\n\n${(p0Data && p0Data.error) ? p0Data.error : 'Could not resolve or clone the requested repository.'}`;
                renderMarkdownContent(lastRoundContent, mainContent);
                chatHistory.push({ role: 'assistant', content: lastRoundContent });
            } else {

            appendAuditStageDividerDOM(
                turnTimelineObj,
                'Pass 0 — Deterministic Repository Recon & Drift Map',
                `${p0Data.total_source_files || 0} files • ${p0Data.git_hits_count || 0} Git hits • ${p0Data.helm_drift_count || 0} Helm drift`
            );
            totalDisplayStep++;
            const p0Card = createRoundCardDOM(turnTimelineObj, totalDisplayStep, `Pass-0 Native Pre-Scanner (${p0Data.total_source_files || 0} files, ${p0Data.total_lines_of_code || 0} LOC)`);
            if (p0Card) {
                p0Card.setDigest(`Indexed ${p0Data.total_source_files || 0} files (${p0Data.total_lines_of_code || 0} LOC) | Git hits: ${p0Data.git_hits_count || 0} | Helm drift: ${p0Data.helm_drift_count || 0}${p0Data.bff_or_token_service_detected ? ' | BFF/Token Profile Active' : ''}`);
                if (p0Data.recon_markdown) p0Card.setNote(p0Data.recon_markdown);
                p0Card.complete('gate', `Pass-0 Recon Complete (${p0Data.total_source_files || 0} files, 0 LLM tokens)`, p0Dur);
                p0Card.card.open = false;
            }
            if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
                currentTurnUIRecord.assistant.rounds.push({
                    round: totalDisplayStep,
                    title: `Pass-0 Native Pre-Scanner (${p0Data.total_source_files || 0} files)`,
                    status: 'gate',
                    durationMs: p0Dur,
                    note: p0Data.recon_markdown || '',
                    tools: []
                });
            }

            // ── Stages 1–4: Clean-KV Vertical Map-Reduce Slices (Slices A, B, C, D) ──
            const slicesList = Array.isArray(p0Data.slices) ? p0Data.slices : [];
            for (const sliceSpec of slicesList) {
                if (auditV2State.completed_slices.includes(sliceSpec.id)) {
                    continue; // Already finished in an earlier checkpointed run!
                }
                window.__currentAuditSliceId = sliceSpec.id;

                // Wipe GPU KV cache back to pinned 1,427-token System Snapshot (<0.1ms!)
                await fetch(`${getApiBase()}/api/kv/reset`, { method: 'POST', signal: currentAbortController.signal }).catch(() => {});

                // Fetch already-recorded finding titles so this slice doesn't duplicate prior slices
                let priorTitlesBlock = '';
                try {
                    const lRes = await fetch(`${getApiBase()}/api/audit/ledger/${encodeURIComponent(currentSessionId)}`, { signal: currentAbortController.signal });
                    const lData = await lRes.json();
                    if (lData && Array.isArray(lData.findings) && lData.findings.length > 0) {
                        priorTitlesBlock = '\n\n[Findings Already Locked in findings_ledger.jsonl by Prior Slices — Do NOT re-record duplicates:\n' +
                            lData.findings.map(f => `- ${f.id} (${f.severity}): ${f.title} [${f.file}#L${f.start_line}]`).join('\n') + '\n]';
                    }
                } catch (_) {}

                const sliceDivider = appendAuditStageDividerDOM(turnTimelineObj, sliceSpec.title, `Clean KV • Max ${sliceSpec.max_rounds || 18} steps`);
                const sliceMessages = [
                    pinnedSystemMsg,
                    { role: 'user', content: sliceSpec.prompt + priorTitlesBlock }
                ];
                const sliceSeenCalls = new Map();
                const toolCallIdToDedupKey = new Map();
                const sliceReadCoverage = new Map(); // normPath -> { totalLines: number, intervals: Array<[number, number]> }
                const sliceFileZoomCount = new Map(); // normPath -> number of narrow re-reads of already-covered (>=70%) lines (hard cap: 1)
                const maxSliceRounds = sliceSpec.max_rounds || 18;
                let sliceRecordedCount = 0;
                let sliceCriticalCount = 0;
                let sliceRuledOutCount = 0;
                let sliceCleanConfirmed = false;

                const repoPrefixNorm = String((p0Data && p0Data.repo_rel_prefix) || '').trim().replace(/\\/g, '/').replace(/^\/+|\/+$/g, '');
                const normalizeAuditRelPath = (p) => {
                    let s = String(p || '').trim().replace(/\\/g, '/').replace(/^\.\//, '');
                    if (repoPrefixNorm && s.toLowerCase().startsWith(repoPrefixNorm.toLowerCase() + '/')) {
                        s = s.slice(repoPrefixNorm.length + 1);
                    }
                    return s;
                };
                const formatAuditHintPath = (normP) => (repoPrefixNorm ? `${repoPrefixNorm}/${normP}` : normP);

                // Extract ordered priority file paths from sliceSpec.prompt so we can guide the model to unread files!
                const slicePriorityPaths = [];
                {
                    const prioBlockMatch = String(sliceSpec.prompt || '').match(/### Priority Files in Scope[^:]*:\n([\s\S]*?)\n### Pass-0/);
                    if (prioBlockMatch && prioBlockMatch[1]) {
                        for (const rawLn of prioBlockMatch[1].split('\n')) {
                            const m = rawLn.match(/^\s*-\s+([^\s(]+)\s+\(\d+\s+lines\)/);
                            if (m && m[1]) slicePriorityPaths.push(normalizeAuditRelPath(m[1]));
                        }
                    }
                }

                const recordFileCoveredInterval = (rawPath, sLine, eLine, totalLines) => {
                    const key = normalizeAuditRelPath(rawPath);
                    if (!key) return;
                    let entry = sliceReadCoverage.get(key);
                    if (!entry) {
                        entry = { totalLines: totalLines || 0, intervals: [] };
                        sliceReadCoverage.set(key, entry);
                    }
                    if (totalLines > entry.totalLines) entry.totalLines = totalLines;
                    entry.intervals.push([Math.max(1, sLine), Math.max(sLine, eLine)]);
                    entry.intervals.sort((a, b) => a[0] - b[0]);
                    const merged = [];
                    for (const iv of entry.intervals) {
                        if (merged.length === 0 || iv[0] > merged[merged.length - 1][1] + 1) {
                            merged.push([iv[0], iv[1]]);
                        } else {
                            merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], iv[1]);
                        }
                    }
                    entry.intervals = merged;
                };

                const getReadCoverageRatio = (rawPath, reqStart, reqEnd) => {
                    const entry = sliceReadCoverage.get(normalizeAuditRelPath(rawPath));
                    if (!entry || entry.intervals.length === 0) return { ratio: 0, summary: '' };
                    const effEnd = entry.totalLines > 0 ? Math.min(reqEnd, entry.totalLines) : reqEnd;
                    const span = Math.max(1, effEnd - reqStart + 1);
                    let covered = 0;
                    for (const [is, ie] of entry.intervals) {
                        const os = Math.max(reqStart, is);
                        const oe = Math.min(effEnd, ie);
                        if (oe >= os) covered += (oe - os + 1);
                    }
                    const summary = entry.intervals.map(([is, ie]) => `${is}-${ie}`).join(', ') +
                        (entry.totalLines > 0 ? ` of ${entry.totalLines}` : '');
                    return { ratio: covered / span, summary };
                };

                const buildStructuralReadDigest = (contentStr, sliceId) => {
                    const lines = String(contentStr || '').split('\n');
                    const hdr = (lines[0] || '').trim().slice(0, 180);
                    const kept = [];
                    const sigRe = /^\s*(\d+):\s*(.*)$/;
                    const codeDeclRe = /\b(class|struct|namespace|interface|enum|record|public|private|protected|void|bool|def|func|function|export\s+async|export\s+function)\b/;
                    const secKeyRe = /(authorize|verify|processAuthorization|getBearerToken|AccessGate|opa|policy|evaluate|buildInput|hashApiKey|isSafeUri|assertSpec|cors|Origin|replaceFirst|replaceAll|normalizePath|Hazelcast|TrustManager|SSLContext|svr\.(?:Get|Post|Put|Delete)|CreateProcess|popen|system\(|execute_system_command|validate_workspace_path|is_path_authorized|innerHTML|srcdoc|postMessage|fetch_url|certificate|maxRequest|rejectDot|allowQuery|enforce|secured|protected|cookie|ticket|session|secret|password|trustStore|keyStore|return\s+|throw\s+new)/i;
                    const yamlKeyRe = /^\s{0,6}[A-Za-z0-9_.-]+\s*:\s*[^\s#]/;

                    for (let i = 1; i < lines.length && kept.length < 45; i++) {
                        const m = lines[i].match(sigRe);
                        if (!m) continue;
                        const lno = m[1];
                        const body = m[2];
                        const trimmed = body.trim();
                        if (!trimmed || trimmed.startsWith('//') || trimmed.startsWith('*') || trimmed.startsWith('import ')) continue;
                        if (codeDeclRe.test(body) || secKeyRe.test(body) || yamlKeyRe.test(body)) {
                            kept.push(`  ${lno}: ${trimmed.slice(0, 115)}`);
                        }
                    }
                    const idxBlock = kept.length > 0
                        ? ('\nPreserved line-number index (use these exact line numbers for record_finding, or read_file a narrow <=90-line start_line..end_line window if needed):\n' + kept.join('\n'))
                        : '';
                    return `[Compacted Slice ${sliceId} Structural Digest — ${hdr}${idxBlock}\n]`;
                };

                const modelMaxCtxForSlice = (currentModelData && currentModelData.max_context_length) ? currentModelData.max_context_length : 16384;
                const sliceCompactionCharTrigger = (modelMaxCtxForSlice <= 8192) ? 12000 : ((modelMaxCtxForSlice <= 20480) ? 21500 : 70000);

                const estimateSliceChars = () => {
                    let total = 0;
                    for (let mi = 1; mi < sliceMessages.length; mi++) {
                        const m = sliceMessages[mi];
                        total += (typeof m.content === 'string' ? m.content.length : 0);
                        if (Array.isArray(m.tool_calls)) total += JSON.stringify(m.tool_calls).length;
                    }
                    return total;
                };

                const compactSliceHistoryIfNeeded = (customTriggerChars, compactAllToolMsgs = false) => {
                    const trig = customTriggerChars !== undefined ? customTriggerChars : sliceCompactionCharTrigger;
                    if (!compactAllToolMsgs && estimateSliceChars() <= trig) return;
                    const cutoffIdx = compactAllToolMsgs ? sliceMessages.length : Math.max(2, sliceMessages.length - 6);
                    for (let mi = 2; mi < cutoffIdx; mi++) {
                        const m = sliceMessages[mi];
                        if (m && m.role === 'tool' && typeof m.content === 'string' && m.content.length > 650 && !m.content.startsWith('[Compacted Slice ')) {
                            m.content = buildStructuralReadDigest(m.content, sliceSpec.id);
                            // Once verbatim lines are compacted into a Structural Digest, allow a narrow <=95-line method zoom-in again!
                            if (m.tool_call_id && toolCallIdToDedupKey.has(m.tool_call_id)) {
                                const dk = toolCallIdToDedupKey.get(m.tool_call_id);
                                if (dk && dk.startsWith('read_file::')) {
                                    sliceSeenCalls.delete(dk);
                                }
                            }
                        }
                    }
                };

                const executeSliceToolBatch = async (calls, stepNum, isHarvestStep = false) => {
                    const assistantTcArr = [];
                    const roundToolRecords = [];
                    const stepTitles = [];
                    const toolReplyMsgs = [];

                    for (let ci = 0; ci < calls.length; ci++) {
                        const tc = calls[ci];
                        const tcId = tc.id || `call_${totalDisplayStep}_${ci}`;
                        const argStr = typeof tc.arguments === 'string' ? tc.arguments : JSON.stringify(tc.arguments || {});
                        let parsedA = {};
                        try { parsedA = typeof tc.arguments === 'string' ? JSON.parse(tc.arguments) : (tc.arguments || {}); } catch (_) {}

                        const dedupKey = `${tc.name}::${argStr}`;
                        const prevSeen = sliceSeenCalls.get(dedupKey);
                        let toolOut = '';
                        const tExecStart = performance.now();

                        // Anti-ping-pong interval coverage check on read_file (hard cap: AT MOST 1 targeted <=95-line zoom-in per file per slice!)
                        let blockedRedundantRead = false;
                        if (!isHarvestStep && tc.name === 'read_file' && parsedA.path) {
                            const normP = normalizeAuditRelPath(parsedA.path);
                            const existingCov = sliceReadCoverage.get(normP);
                            if (existingCov) {
                                const hasExplicitNarrowWindow = !!(parsedA.start_line && parsedA.end_line &&
                                    (parseInt(parsedA.end_line, 10) - parseInt(parsedA.start_line, 10)) >= 0 &&
                                    (parseInt(parsedA.end_line, 10) - parseInt(parsedA.start_line, 10)) <= 95);
                                const reqS = parsedA.start_line ? Math.max(1, parseInt(parsedA.start_line, 10) || 1) : 1;
                                const defaultSpan = (modelMaxCtxForSlice <= 20480) ? 235 : 400;
                                const reqE = parsedA.end_line
                                    ? Math.max(reqS, parseInt(parsedA.end_line, 10) || (reqS + defaultSpan))
                                    : (existingCov.totalLines > 0 ? Math.min(existingCov.totalLines, reqS + defaultSpan) : (reqS + defaultSpan));
                                const covInfo = getReadCoverageRatio(normP, reqS, reqE);
                                if (covInfo.ratio >= 0.70) {
                                    const zoomsUsed = sliceFileZoomCount.get(normP) || 0;
                                    if (hasExplicitNarrowWindow && !prevSeen && zoomsUsed < 1) {
                                        sliceFileZoomCount.set(normP, zoomsUsed + 1);
                                    } else {
                                        blockedRedundantRead = true;
                                        const unreadList = slicePriorityPaths.filter(pp => !sliceReadCoverage.has(pp)).slice(0, 5).map(formatAuditHintPath);
                                        const unreadHint = unreadList.length > 0
                                            ? `Unread priority files remaining in Slice ${sliceSpec.id}: ${unreadList.join(', ')}.`
                                            : `All priority files in Slice ${sliceSpec.id} have been inspected — call record_finding(...) / record_ruled_out(...) or reply SLICE_CLEAN.`;
                                        toolOut = (zoomsUsed >= 1 || (hasExplicitNarrowWindow && prevSeen))
                                            ? `[Already Read & Zoomed in Slice ${sliceSpec.id}: lines ${covInfo.summary} of '${parsedA.path}' were already inspected. STOP re-reading '${parsedA.path}' — if you confirmed a vulnerability in '${parsedA.path}', call record_finding(...) IMMEDIATELY using the line numbers already in context, then inspect unread priority files! ${unreadHint}]`
                                            : `[Already Read in Slice ${sliceSpec.id}: lines ${covInfo.summary} of '${parsedA.path}' were already read (at most ONE narrow <=90-line start_line..end_line method zoom-in is permitted if needed; otherwise do NOT re-read '${parsedA.path}'). ${unreadHint}]`;
                                    }
                                }
                            }
                        } else if (!isHarvestStep && tc.name === 'execute_command' && parsedA.command) {
                            const cmdStr = String(parsedA.command);
                            const isGitInspectCmd = /\bgit\s+(?:--no-pager\s+)?(?:show|log|diff|cat-file|blame|rev-parse)\b/.test(cmdStr);
                            const hasDiskRedirect = /(?:^|[^0-9&])>{1,2}\s*(?!\/dev\/null\b|NUL\b|&)[^\s|;&]+/i.test(cmdStr);
                            const isRawFileDump = !isGitInspectCmd && !/\bgrep\b/.test(cmdStr) &&
                                /\b(sed\s+-n|awk\s+'NR|cat\s+[^\s|]+\.(?:cpp|hpp|h|c|cu|inl|js|html|java|yaml|yml|ts|py|go|rs|xml)|head\s+-n|tail\s+-n)\b/.test(cmdStr);
                            if (hasDiskRedirect) {
                                blockedRedundantRead = true;
                                toolOut = `[Audit slices are strictly read-only — do NOT redirect command output to temporary files on disk. Run 'git show <sha>:<file> | nl -ba' or 'git show <sha> -- <file>' directly to inspect historical commits with line numbers.]`;
                            } else if (isRawFileDump) {
                                blockedRedundantRead = true;
                                toolOut = `[Use read_file(path, start_line, end_line) with a <=90-line range instead of shell sed/awk/cat so every line includes exact 1-based disk line numbers; reserve execute_command for grep -rn caller searches and git commands.]`;
                            }
                        }

                        if (blockedRedundantRead) {
                            // Already populated toolOut in 0ms
                        } else if (!isHarvestStep && tc.name !== 'record_finding' && tc.name !== 'record_ruled_out' && prevSeen) {
                            toolOut = `[Duplicate call skipped — already executed in step ${prevSeen.round} of Slice ${sliceSpec.id}. Proceed to unread files or call record_finding.]`;
                        } else {
                            if (tc.name !== 'record_finding' && tc.name !== 'record_ruled_out') {
                                sliceSeenCalls.set(dedupKey, { round: stepNum });
                                toolCallIdToDedupKey.set(tcId, dedupKey);
                            }
                            turnToolCallsCount++;
                            toolOut = await executeClientToolCall({ id: tcId, name: tc.name, arguments: argStr }, turnRetrievedDocs);
                            if (tc.name === 'read_file' && parsedA.path && typeof toolOut === 'string') {
                                const rangeMatch = toolOut.match(/\(Showing lines (\d+)-(\d+) of (\d+)\)/);
                                if (rangeMatch) {
                                    recordFileCoveredInterval(
                                        parsedA.path,
                                        parseInt(rangeMatch[1], 10),
                                        parseInt(rangeMatch[2], 10),
                                        parseInt(rangeMatch[3], 10)
                                    );
                                }
                            }
                        }
                        turnToolTimeMs += (performance.now() - tExecStart);

                        if (tc.name === 'read_file' && parsedA.path && !String(toolOut).startsWith('[Error:')) {
                            distinctSourceFilesRead.add(normalizeAuditRelPath(parsedA.path));
                        }
                        if (tc.name === 'record_finding' && String(toolOut).startsWith('[Recorded FINDING-')) {
                            sliceRecordedCount++;
                            if (/^critical$/i.test(String(parsedA.severity || '').trim())) {
                                sliceCriticalCount++;
                            }
                        }
                        if (tc.name === 'record_ruled_out' && /^\[Recorded Ruled-Out/i.test(String(toolOut))) {
                            sliceRuledOutCount++;
                        }

                        let icon = 'build_circle', label = tc.name, shortTarget = '';
                        if (tc.name === 'read_file') {
                            icon = 'description'; label = 'Read file';
                            shortTarget = (parsedA.path || '') + (parsedA.start_line ? `:${parsedA.start_line}-${parsedA.end_line || 'end'}` : '');
                        } else if (tc.name === 'execute_command') {
                            icon = 'terminal'; label = 'Executed';
                            shortTarget = String(parsedA.command || '').slice(0, 75);
                        } else if (tc.name === 'record_finding') {
                            icon = 'bug_report'; label = `Locked Finding (${parsedA.severity || 'Verified'})`;
                            shortTarget = `${parsedA.title || ''} — ${parsedA.file || ''}#L${parsedA.start_line || 1}`;
                        } else if (tc.name === 'record_ruled_out') {
                            icon = 'verified'; label = 'Ruled Out (Safe)';
                            shortTarget = `${parsedA.area || ''} (${parsedA.file || ''})`;
                        }
                        stepTitles.push(`${label}: ${shortTarget}`.slice(0, 65));

                        if (currentRoundCard) {
                            const liveSecCls = classifySecurityAccentClass(label);
                            currentRoundCard.toolsBox.insertAdjacentHTML('beforeend', `
                                <div class="tool-activity-block completed">
                                    <span class="material-symbols-outlined tool-done-icon">${escapeHtml(icon)}</span>
                                    <span class="tool-action-label${liveSecCls ? ' ' + liveSecCls : ''}">${escapeHtml(label)}</span>
                                    <span class="tool-target-subtle">${formatToolTargetHtml(shortTarget)}</span>
                                </div>
                            `);
                            currentRoundCard.appendToolOutputPreview(`${tc.name} output`, String(toolOut));
                        }

                        assistantTcArr.push({ id: tcId, type: 'function', function: { name: tc.name, arguments: argStr } });
                        toolReplyMsgs.push({
                            role: 'tool',
                            tool_call_id: tcId,
                            content: String(toolOut).length > clientToolOutputCap
                                ? (String(toolOut).slice(0, clientToolOutputCap) + '\n... [Truncated to fit slice budget]')
                                : String(toolOut)
                        });
                        roundToolRecords.push({
                            name: tc.name,
                            icon,
                            label,
                            target: shortTarget,
                            outputPreview: String(toolOut).slice(0, 4000)
                        });
                    }
                    return { assistantTcArr, roundToolRecords, stepTitles, toolReplyMsgs };
                };

                for (let sRound = 1; sRound <= maxSliceRounds; sRound++) {
                    compactSliceHistoryIfNeeded();
                    round++;
                    totalDisplayStep++;
                    setLiveStatus(`🛡️ ${sliceSpec.title} (Step ${sRound}/${maxSliceRounds})...`);
                    turnTimelineObj.updateHeader({
                        state: 'running',
                        round: totalDisplayStep,
                        filesCount: distinctSourceFilesRead.size,
                        toolCalls: turnToolCallsCount,
                        elapsedSec: (performance.now() - startTime) / 1000.0
                    });

                    currentRoundCard = createRoundCardDOM(
                        turnTimelineObj,
                        totalDisplayStep,
                        `[${sliceSpec.id}.${sRound}] Reasoning & inspecting Slice ${sliceSpec.id}...`
                    );

                    const rOut = await streamAuditModelCall(sliceMessages, {
                        enableThink: isThinking,
                        synthesisOnly: false,
                        toolsArr: auditSliceTools,
                        onReasoning: (rt) => { if (currentRoundCard) currentRoundCard.setThinking(rt); }
                    });

                    let calls = rOut.nativeCalls && rOut.nativeCalls.length > 0
                        ? rOut.nativeCalls
                        : extractToolCallsFromContent(rOut.rawText);
                    if ((!calls || calls.length === 0) && rOut.reasoning) {
                        calls = extractToolCallsFromContent(rOut.reasoning);
                    }

                    if (!calls || calls.length === 0) {
                        // If thinking exhausted the step's token budget before emitting <tool_call> (cleanContent is empty while reasoning is non-empty),
                        // recover in-place on the next round instead of prematurely ending exploration!
                        if (sRound < maxSliceRounds && (!rOut.cleanContent || !rOut.cleanContent.trim()) && rOut.reasoning && rOut.reasoning.length > 180) {
                            const recTitle = `[${sliceSpec.id}.${sRound}] Reasoning checkpoint — emitting queued tool call`;
                            if (currentRoundCard) {
                                currentRoundCard.complete('gate', recTitle, rOut.durationMs);
                            }
                            if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
                                currentTurnUIRecord.assistant.rounds.push({
                                    round: totalDisplayStep,
                                    title: recTitle,
                                    status: 'gate',
                                    durationMs: rOut.durationMs,
                                    thinking: rOut.reasoning,
                                    note: '',
                                    tools: []
                                });
                            }
                            sliceMessages.push({ role: 'assistant', content: rOut.reasoning.slice(-500) });
                            sliceMessages.push({
                                role: 'user',
                                content: `Emit your \`<tool_call>\` block(s) immediately now (\`record_finding\`, \`record_ruled_out\`, or next \`read_file\`) without repeating your reasoning.`
                            });
                            continue;
                        }

                        if (rOut.cleanContent) {
                            sliceMessages.push({ role: 'assistant', content: rOut.cleanContent });
                        }
                        if (/SLICE_CLEAN/i.test(rOut.cleanContent || '') && (sliceRecordedCount > 0 || sliceRuledOutCount > 0)) {
                            sliceCleanConfirmed = true;
                        }
                        const doneLabel = sliceCleanConfirmed
                            ? `[${sliceSpec.id}.${sRound}] Slice ${sliceSpec.id} complete (${sliceRecordedCount} finding${sliceRecordedCount === 1 ? '' : 's'} locked)`
                            : `[${sliceSpec.id}.${sRound}] Slice ${sliceSpec.id} exploration complete — proceeding to ledger harvest`;
                        if (currentRoundCard) {
                            if (rOut.cleanContent) currentRoundCard.setNote(rOut.cleanContent);
                            currentRoundCard.complete(sliceCleanConfirmed ? 'done' : 'gate', doneLabel, rOut.durationMs);
                        }
                        if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
                            currentTurnUIRecord.assistant.rounds.push({
                                round: totalDisplayStep,
                                title: doneLabel,
                                status: sliceCleanConfirmed ? 'done' : 'gate',
                                durationMs: rOut.durationMs,
                                thinking: rOut.reasoning,
                                note: rOut.cleanContent || '',
                                tools: []
                            });
                        }
                        break;
                    }

                    const batchRes = await executeSliceToolBatch(calls, sRound, false);
                    sliceMessages.push({ role: 'assistant', content: rOut.cleanContent || '', tool_calls: batchRes.assistantTcArr });
                    for (const trm of batchRes.toolReplyMsgs) sliceMessages.push(trm);

                    const cardSummary = `[${sliceSpec.id}.${sRound}] ` + batchRes.stepTitles.join(' · ');
                    const expDigest = extractExplicitRoundDigestTag(rOut.rawText) || extractExplicitRoundDigestTag(rOut.reasoning);
                    if (currentRoundCard) {
                        if (expDigest) currentRoundCard.setDigest(expDigest);
                        if (rOut.cleanContent) currentRoundCard.setNote(rOut.cleanContent);
                        currentRoundCard.complete('done', cardSummary, rOut.durationMs);
                    }
                    if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
                        currentTurnUIRecord.assistant.rounds.push({
                            round: totalDisplayStep,
                            title: cardSummary,
                            status: 'done',
                            durationMs: rOut.durationMs,
                            digest: expDigest || '',
                            thinking: rOut.reasoning,
                            note: rOut.cleanContent || '',
                            tools: batchRes.roundToolRecords
                        });
                    }
                    saveSessionCheckpoint(buildCurrentCheckpointMeta('in_progress', true));
                }

                // Mandatory Post-Slice Ledger Harvest Pass:
                // Compact all bulky tool outputs into Structural Line-Number Digests first (+10K tokens KV headroom!)
                // and run with enableThink: false so the model emits <tool_call> blocks directly in ~20s without
                // forced-</think> monologue spilling into content and hitting max_seq_len!
                if (!sliceCleanConfirmed) {
                    window.__auditHarvestOnlyMode = true;
                    try {
                        const maxHarvestRounds = 4;
                        compactSliceHistoryIfNeeded(0, true);
                        let currentLedgerBlock = '';
                        try {
                            const hlRes = await fetch(`${getApiBase()}/api/audit/ledger/${encodeURIComponent(currentSessionId)}`, { signal: currentAbortController.signal });
                            const hlData = await hlRes.json();
                            if (hlData && Array.isArray(hlData.findings) && hlData.findings.length > 0) {
                                currentLedgerBlock = '\n\nALREADY LOCKED IN `findings_ledger.jsonl` (DO NOT re-record ANY of these — if everything you verified in this slice is already listed below, reply ONLY `SLICE_CLEAN` immediately!):\n' +
                                    hlData.findings.map(f => `- ${f.id} (${f.severity}): ${f.title} [${f.git_commit_sha ? ('commit ' + f.git_commit_sha + ' ') : ''}${f.file}#L${f.start_line}]`).join('\n');
                            }
                        } catch (_) {}
                        sliceMessages.push({
                            role: 'user',
                            content: `[MANDATORY SLICE ${sliceSpec.id} LEDGER HARVEST]: Exploration steps for Slice ${sliceSpec.id} are finished (currently ${sliceRecordedCount} finding(s) locked in Slice ${sliceSpec.id}). Output \`<tool_call>\` blocks IMMEDIATELY (with ZERO prose before \`<tool_call>\`!) calling \`record_finding(...)\` ONLY for confirmed vulnerabilities, policy/code drift, or Git leaks you verified during Slice ${sliceSpec.id} that are NOT YET listed below (NOTE: for any historical Git commit leak from \`git log\`/\`git show\`, you MUST set \`"git_commit_sha": "<sha>"\`!), and \`record_ruled_out(...)\` for verified safe controls / 0-caller dead code. IMPORTANT: Emit AT MOST 1 to 2 \`<tool_call>\` blocks per turn and keep every string field (\`applicability\`, \`caller_trace\`, \`attack_mechanics\`, \`remediation\`) CONCISE (2–3 sentences max, <= 450 chars each) so your JSON tool call never truncates; if you have more items, you will get the next Harvest turn right after! Do NOT call \`read_file\` or \`execute_command\`. Once ALL confirmed findings for Slice ${sliceSpec.id} are locked (or if all of them are already listed below), reply ONLY \`SLICE_CLEAN\`.` + currentLedgerBlock
                        });

                        for (let hRound = 1; hRound <= maxHarvestRounds; hRound++) {
                            round++;
                            totalDisplayStep++;
                            setLiveStatus(`🔒 ${sliceSpec.title} — Locking Slice ${sliceSpec.id} findings (${hRound}/${maxHarvestRounds})...`);
                            turnTimelineObj.updateHeader({
                                state: 'running',
                                round: totalDisplayStep,
                                filesCount: distinctSourceFilesRead.size,
                                toolCalls: turnToolCallsCount,
                                elapsedSec: (performance.now() - startTime) / 1000.0
                            });

                            currentRoundCard = createRoundCardDOM(
                                turnTimelineObj,
                                totalDisplayStep,
                                `[${sliceSpec.id}.H${hRound}] Slice ${sliceSpec.id} Ledger Harvest...`
                            );

                            const hOut = await streamAuditModelCall(sliceMessages, {
                                enableThink: false,
                                maxTokens: 4096,
                                synthesisOnly: false,
                                toolsArr: auditSliceTools,
                                onReasoning: (rt) => { if (currentRoundCard) currentRoundCard.setThinking(rt); }
                            });

                            let hCalls = hOut.nativeCalls && hOut.nativeCalls.length > 0
                                ? hOut.nativeCalls
                                : extractToolCallsFromContent(hOut.rawText);
                            if ((!hCalls || hCalls.length === 0) && hOut.reasoning) {
                                hCalls = extractToolCallsFromContent(hOut.reasoning);
                            }

                            if (!hCalls || hCalls.length === 0) {
                                const truncatedToolCall = (hOut.finishReason === 'length');
                                const wroteUnclosedProse = (!/SLICE_CLEAN/i.test(hOut.cleanContent || '') && (hOut.cleanContent || '').trim().length > 80);
                                if (hRound < maxHarvestRounds && (truncatedToolCall || wroteUnclosedProse)) {
                                    const retryLabel = truncatedToolCall
                                        ? `[${sliceSpec.id}.H${hRound}] Harvest <tool_call> hit token limit — retrying concisely (1 finding at a time)`
                                        : `[${sliceSpec.id}.H${hRound}] Harvest prose received — requesting <tool_call> or SLICE_CLEAN`;
                                    if (currentRoundCard) {
                                        if (hOut.cleanContent) currentRoundCard.setNote((hOut.cleanContent || '').slice(0, 1200));
                                        currentRoundCard.complete('gate', retryLabel, hOut.durationMs);
                                    }
                                    if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
                                        currentTurnUIRecord.assistant.rounds.push({
                                            round: totalDisplayStep,
                                            title: retryLabel,
                                            status: 'gate',
                                            durationMs: hOut.durationMs,
                                            thinking: hOut.reasoning,
                                            note: (hOut.cleanContent || '').slice(0, 1200),
                                            tools: []
                                        });
                                    }
                                    if (!truncatedToolCall && hOut.cleanContent) {
                                        sliceMessages.push({ role: 'assistant', content: (hOut.cleanContent || '').slice(-800) });
                                    }
                                    sliceMessages.push({
                                        role: 'user',
                                        content: truncatedToolCall
                                            ? `Your previous \`<tool_call>\` JSON exceeded the output limit before closing \`</tool_call>\` and was truncated! Output ONE SINGLE \`record_finding(...)\` \`<tool_call>\` right now with SHORT, CONCISE text fields (2–3 sentences max per field — summarize omitted keys briefly instead of listing every line) so \`</tool_call>\` closes cleanly!`
                                            : `Do NOT write prose — emit the \`<tool_call>\` JSON block(s) for \`record_finding\` / \`record_ruled_out\` right now, or reply ONLY \`SLICE_CLEAN\` if nothing remains to lock.`
                                    });
                                    continue;
                                }

                                const hSummary = `[${sliceSpec.id}.H${hRound}] Slice ${sliceSpec.id} complete (${sliceRecordedCount} finding${sliceRecordedCount === 1 ? '' : 's'} locked)`;
                                if (currentRoundCard) {
                                    if (hOut.cleanContent) currentRoundCard.setNote(hOut.cleanContent);
                                    currentRoundCard.complete('done', hSummary, hOut.durationMs);
                                }
                                if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
                                    currentTurnUIRecord.assistant.rounds.push({
                                        round: totalDisplayStep,
                                        title: hSummary,
                                        status: 'done',
                                        durationMs: hOut.durationMs,
                                        thinking: hOut.reasoning,
                                        note: hOut.cleanContent || '',
                                        tools: []
                                    });
                                }
                                break;
                            }

                            const hBatch = await executeSliceToolBatch(hCalls, maxSliceRounds + hRound, true);
                            sliceMessages.push({ role: 'assistant', content: hOut.cleanContent || '', tool_calls: hBatch.assistantTcArr });
                            for (const trm of hBatch.toolReplyMsgs) sliceMessages.push(trm);

                            const hCardTitle = `[${sliceSpec.id}.H${hRound}] ` + hBatch.stepTitles.join(' · ');
                            if (currentRoundCard) {
                                if (hOut.cleanContent) currentRoundCard.setNote(hOut.cleanContent);
                                currentRoundCard.complete('done', hCardTitle, hOut.durationMs);
                            }
                            if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
                                currentTurnUIRecord.assistant.rounds.push({
                                    round: totalDisplayStep,
                                    title: hCardTitle,
                                    status: 'done',
                                    durationMs: hOut.durationMs,
                                    thinking: hOut.reasoning,
                                    note: hOut.cleanContent || '',
                                    tools: hBatch.roundToolRecords
                                });
                            }
                            saveSessionCheckpoint(buildCurrentCheckpointMeta('in_progress', true));
                        }
                    } finally {
                        window.__auditHarvestOnlyMode = false;
                    }
                }

                if (sliceDivider) {
                    const pill = sliceDivider.querySelector('.audit-finding-pill');
                    if (pill) {
                        pill.classList.remove('sev-fg-critical', 'sev-fg-high', 'sev-fg-safe');
                        if (sliceRecordedCount > 0) {
                            pill.textContent = `+${sliceRecordedCount} finding${sliceRecordedCount === 1 ? '' : 's'} locked`;
                            pill.classList.add(sliceCriticalCount > 0 ? 'sev-fg-critical' : 'sev-fg-high');
                        } else if (sliceRuledOutCount > 0 || sliceCleanConfirmed) {
                            pill.textContent = sliceRuledOutCount > 0
                                ? `✓ ${sliceRuledOutCount} verified safe`
                                : '✓ Clean';
                            pill.classList.add('sev-fg-safe');
                        }
                    }
                }
                auditV2State.completed_slices.push(sliceSpec.id);
                saveSessionCheckpoint(buildCurrentCheckpointMeta('in_progress', true));
            }
            window.__currentAuditSliceId = '';
            window.__auditHarvestOnlyMode = false;

            // ── Stage 5 (Pass 2): Root-Cause Deduplication + Clean-KV Hostile-Maintainer Critic + Optional PoC ──
            if (!auditV2State.critic_done) {
                setLiveStatus('⚖️ Pass 2: Deduplicating ledger & running Clean-KV Hostile-Maintainer Critic...');
                await fetch(`${getApiBase()}/api/audit/dedup`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ session_id: currentSessionId }),
                    signal: currentAbortController.signal
                }).catch(() => {});

                const ledRes = await fetch(`${getApiBase()}/api/audit/ledger/${encodeURIComponent(currentSessionId)}`, { signal: currentAbortController.signal });
                const ledData = await ledRes.json();
                const candidates = (ledData && Array.isArray(ledData.findings)) ? ledData.findings : [];

                appendAuditStageDividerDOM(turnTimelineObj, 'Pass 2 — Clean-KV Hostile-Maintainer Critic', `${candidates.length} candidate(s)`);

                for (const cand of candidates) {
                    const candLookupKey = cand.fingerprint || cand.id;
                    await fetch(`${getApiBase()}/api/kv/reset`, { method: 'POST', signal: currentAbortController.signal }).catch(() => {});
                    const ctxRes = await fetch(`${getApiBase()}/api/audit/critic-context`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ session_id: currentSessionId, finding_id: candLookupKey }),
                        signal: currentAbortController.signal
                    });
                    const ctxData = await ctxRes.json();
                    if (!ctxData || !ctxData.ok) continue;

                    totalDisplayStep++;
                    setLiveStatus(`⚖️ Critic reviewing ${cand.id}: ${cand.title}...`);
                    const cCard = createRoundCardDOM(turnTimelineObj, totalDisplayStep, `[Critic] Challenging ${cand.id}: ${cand.title}`);
                    const cOut = await streamAuditModelCall(
                        [pinnedSystemMsg, { role: 'user', content: ctxData.critic_prompt }],
                        { enableThink: false, synthesisOnly: !isLocalAuditProvider, toolsArr: auditSliceTools, maxTokens: 900 }
                    );
                    const parsedVerdict = extractBestJsonObject(cOut.cleanContent || cOut.rawText, 'verdict') || { verdict: 'KEEP', reason: 'Verified against verbatim disk context.' };
                    let effectiveVerdictStr = String(parsedVerdict.verdict || 'KEEP');
                    let effectiveReasonStr = String(parsedVerdict.reason || '');
                    try {
                        const vResp = await fetch(`${getApiBase()}/api/audit/critic-verdict`, {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ session_id: currentSessionId, finding_id: candLookupKey, verdict: parsedVerdict }),
                            signal: currentAbortController.signal
                        });
                        const vJson = await vResp.json();
                        if (vJson && vJson.verdict) effectiveVerdictStr = String(vJson.verdict);
                        if (vJson && vJson.reason) effectiveReasonStr = String(vJson.reason);
                    } catch (_) {}

                    const vTag = effectiveVerdictStr.toUpperCase();
                    if (cCard) {
                        cCard.setDigest(`${vTag}: ${effectiveReasonStr}`);
                        cCard.complete(vTag === 'DISPROVE' ? 'gate' : 'done', `[Critic → ${vTag}] ${cand.title}`, cOut.durationMs);
                        cCard.card.open = false;
                    }
                    if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
                        currentTurnUIRecord.assistant.rounds.push({
                            round: totalDisplayStep,
                            title: `[Critic → ${vTag}] ${cand.title}`,
                            status: 'gate',
                            durationMs: cOut.durationMs,
                            digest: `${vTag}: ${effectiveReasonStr}`,
                            tools: []
                        });
                    }
                }

                // Optional Dynamic Sandbox PoC Verification (--verify-poc)
                const runPoc = !!(agenticSettings.verifyPoc || p0Data.verify_poc_default);
                if (runPoc) {
                    const survRes = await fetch(`${getApiBase()}/api/audit/ledger/${encodeURIComponent(currentSessionId)}`, { signal: currentAbortController.signal });
                    const survData = await survRes.json();
                    const survList = (survData && Array.isArray(survData.findings)) ? survData.findings : [];
                    for (const sf of survList) {
                        if (sf.severity !== 'Critical' && sf.severity !== 'High') continue;
                        if (sf.git_commit_sha) continue;
                        const prepRes = await fetch(`${getApiBase()}/api/audit/poc-prepare`, {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ session_id: currentSessionId, finding_id: sf.id }),
                            signal: currentAbortController.signal
                        });
                        const prepData = await prepRes.json();
                        if (!prepData || !prepData.ok) continue;

                        await fetch(`${getApiBase()}/api/kv/reset`, { method: 'POST', signal: currentAbortController.signal }).catch(() => {});
                        totalDisplayStep++;
                        setLiveStatus(`🧪 Sandbox PoC (${prepData.runner}): testing ${sf.id}...`);
                        const pCard = createRoundCardDOM(turnTimelineObj, totalDisplayStep, `[PoC Sandbox] Generating & running test for ${sf.id}`);
                        const genOut = await streamAuditModelCall(
                            [pinnedSystemMsg, { role: 'user', content: prepData.poc_prompt }],
                            { enableThink: false, synthesisOnly: !isLocalAuditProvider, toolsArr: auditSliceTools, maxTokens: 2200 }
                        );
                        const pocJson = extractBestJsonObject(genOut.cleanContent || genOut.rawText, 'test_code');
                        if (pocJson && pocJson.test_rel_path && pocJson.test_code) {
                            const runRes = await fetch(`${getApiBase()}/api/audit/poc-run`, {
                                method: 'POST',
                                headers: { 'Content-Type': 'application/json' },
                                body: JSON.stringify({
                                    session_id: currentSessionId,
                                    finding_id: sf.id,
                                    test_rel_path: pocJson.test_rel_path,
                                    test_code: pocJson.test_code,
                                    test_selector: pocJson.test_selector || ''
                                }),
                                signal: currentAbortController.signal
                            });
                            const runData = await runRes.json();
                            if (pCard) {
                                pCard.appendToolOutputPreview('PoC test runner output', runData.output || '');
                                pCard.complete(runData.poc_passed ? 'done' : 'gate',
                                    runData.poc_passed ? `[PoC PASSING] ${sf.id}: ${sf.title}` : `[PoC Inconclusive] ${sf.id}`,
                                    genOut.durationMs);
                                pCard.card.open = false;
                            }
                        } else if (pCard) {
                            pCard.complete('gate', `[PoC Skipped] ${sf.id}`, genOut.durationMs);
                            pCard.card.open = false;
                        }
                    }
                    await fetch(`${getApiBase()}/api/audit/poc-cleanup`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ session_id: currentSessionId })
                    }).catch(() => {});
                }

                auditV2State.critic_done = true;
                saveSessionCheckpoint(buildCurrentCheckpointMeta('in_progress', true));
            }

            // ── Stage 6 (Pass 3): Clean-KV Executive Summary + Deterministic Multi-Format Renderer ──
            setLiveStatus('📄 Pass 3: Rendering deterministic Markdown, SARIF v2.1.0, HTML & PDF report...');
            appendAuditStageDividerDOM(turnTimelineObj, 'Pass 3 — Deterministic Verbatim Renderer (.md / .sarif / .html / .pdf)', '0.00% Fake Code');

            const finalLedRes = await fetch(`${getApiBase()}/api/audit/ledger/${encodeURIComponent(currentSessionId)}`, { signal: currentAbortController.signal });
            const finalLed = await finalLedRes.json();
            const finalFindings = (finalLed && Array.isArray(finalLed.findings)) ? finalLed.findings : [];
            const finalRuledOut = (finalLed && Array.isArray(finalLed.ruled_out)) ? finalLed.ruled_out : [];

            let execSummaryMd = '';
            let roadmapMd = '';
            if (finalFindings.length > 0) {
                await fetch(`${getApiBase()}/api/kv/reset`, { method: 'POST', signal: currentAbortController.signal }).catch(() => {});
                const compactIndex = finalFindings.map(f => `- ${f.id} [${f.severity}] ${f.title} (${f.file}#L${f.start_line}-L${f.end_line}) — ${f.applicability}`).join('\n');
                const sumPrompt =
                    `Based STRICTLY on the verified findings list below (do NOT invent any new class names, file names, or approximate line numbers, and do NOT invoke any tools), return ONLY a single raw JSON object with two concise Markdown strings:\n` +
                    `{"executive_summary": "1-2 concise paragraphs summarizing overall posture and highest-impact risks", "remediation_roadmap": "3 bullet phases (Phase 1 immediate config/perimeter, Phase 2 code patches referencing exact FINDING-IDs, Phase 3 packaging & repo hygiene)"}\n\n` +
                    `Verified Findings (${finalFindings.length}):\n${compactIndex}\n\nVerified Safe Controls Count: ${finalRuledOut.length}`;
                const sumOut = await streamAuditModelCall(
                    [pinnedSystemMsg, { role: 'user', content: sumPrompt }],
                    { enableThink: false, synthesisOnly: !isLocalAuditProvider, toolsArr: auditSliceTools, maxTokens: 1400 }
                );
                const sumJson = extractBestJsonObject(sumOut.cleanContent || sumOut.rawText, 'executive_summary');
                if (sumJson) {
                    execSummaryMd = sumJson.executive_summary || '';
                    roadmapMd = sumJson.remediation_roadmap || '';
                    // Upgrade 2: Validate summary prose through hardened citation & repo-symbol verifier!
                    try {
                        const vSumRes = await fetch(`${getApiBase()}/api/audit/verify`, {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({
                                markdown: `${execSummaryMd}\n\n${roadmapMd}`,
                                authorized_paths: agenticSettings.authorizedPaths || []
                            }),
                            signal: currentAbortController.signal
                        });
                        const vSumData = await vSumRes.json();
                        if (vSumData && !vSumData.ok && Array.isArray(vSumData.errors) && vSumData.errors.length > 0) {
                            // Strip any unverified prose summary so deterministic fallback guarantees 0% hallucinated symbols
                            console.warn('[Audit V2 Pass 3] Summary prose flagged by symbol/citation guard; using deterministic summary:', vSumData.errors);
                            execSummaryMd = '';
                            roadmapMd = '';
                        }
                    } catch (_) {}
                }
            }

            const renderRes = await fetch(`${getApiBase()}/api/audit/render`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    session_id: currentSessionId,
                    executive_summary: execSummaryMd,
                    remediation_roadmap: roadmapMd
                }),
                signal: currentAbortController.signal
            });
            const renderData = await renderRes.json();

            if (liveBadge) liveBadge.remove();
            lastRoundContent = (renderData && renderData.markdown) ? renderData.markdown : 'Security assessment complete.';
            hasAuditExports = !!(renderData && renderData.ok);
            renderMarkdownContent(lastRoundContent, mainContent);
            if (hasAuditExports) {
                appendAuditExportBarDOM(mainContent, currentSessionId);
            }
            chatHistory.push({ role: 'assistant', content: lastRoundContent });
            } // end else (authorized Pass-0 + V2 Audit pipeline)
        } else {

        let turnFallbackMinnieExpr = null;
        let unfulfilledToolPromiseRetried = false;
        const maxAuditVerifyRetries = isSecurityAuditTurn ? 2 : 0;
        for (let auditVerifyAttempt = 0; auditVerifyAttempt <= maxAuditVerifyRetries; auditVerifyAttempt++) {

        while (round < maxRounds) {
            round++;
            totalDisplayStep++;
            isReasoningDone = false;
            if (typeof streamingTtsState !== 'undefined') {
                streamingTtsState.processedCursor = 0;
            }
            const roundStartTime = performance.now();
            let roundFirstTokenTime = null;
            currentRoundCard = createRoundCardDOM(
                turnTimelineObj,
                totalDisplayStep,
                totalDisplayStep === 1 ? 'Analyzing & planning...' : `Step ${totalDisplayStep} — Reasoning & tool selection...`
            );
            reasoningContent = currentRoundCard ? currentRoundCard.thinkingBox : null;
            if (totalDisplayStep > 1 || isSecurityAuditTurn) {
                turnTimelineObj.updateHeader({
                    state: 'running',
                    round: totalDisplayStep,
                    filesCount: distinctSourceFilesRead.size,
                    toolCalls: turnToolCallsCount,
                    elapsedSec: (performance.now() - startTime) / 1000
                });
            }
            const messagesToSend = buildOptimizedMessagesPayload();

            const payload = {
                model: currentModelId || "deepseek-v4-flash",
                llm_provider: currentLlmProvider || "local",
                messages: messagesToSend,
                max_tokens: turnMaxTokens,
                temperature: turnTemperature,
                repetition_penalty: parseFloat(repPenaltySlider ? repPenaltySlider.value : 1.00),
                ...(isQwen4Family ? {
                    top_p: 0.95,
                    top_k: 20,
                    presence_penalty: 0.0
                } : {}),
                stream: true,
                enable_thinking: isThinking,
                thinking: {
                    type: isThinking ? "enabled" : "disabled",
                    budget_tokens: budgetVal
                },
                max_thinking_tokens: budgetVal,
                reasoning_effort: turnReasoningEffort,
                enable_anti_loop: (antiLoopEnabled ? antiLoopEnabled.checked : false),
                anti_loop: (antiLoopEnabled ? antiLoopEnabled.checked : false),
                enable_cpu_experts: (cpuExpertsEnabled ? cpuExpertsEnabled.checked : true),
                cpu_experts: (cpuExpertsEnabled ? cpuExpertsEnabled.checked : true),
                enable_spec: speculativeSettings.enableMtp || speculativeSettings.enablePld,
                enable_mtp: speculativeSettings.enableMtp,
                mtp: speculativeSettings.enableMtp,
                mtp_k: speculativeSettings.mtpK,
                enable_tree_mtp: speculativeSettings.enableMtp && speculativeSettings.enableTreeMtp,
                tree_mtp: speculativeSettings.enableMtp && speculativeSettings.enableTreeMtp,
                tree_nodes: speculativeSettings.treeNodes,
                enable_pld: speculativeSettings.enablePld,
                pld: speculativeSettings.enablePld,
                execution_timeout_sec: agenticSettings.timeoutSec || 60,
                workspace_boundary_enforced: agenticSettings.boundaryEnforced !== false,
                require_external_authorization: agenticSettings.requireAuth !== false,
                authorized_paths: agenticSettings.authorizedPaths || [],
                max_tool_rounds: maxRounds,
                mode: effectiveTurnMode,
                operational_mode: effectiveTurnMode,
                intent_gating: (effectiveTurnMode === 'chat'),
                client_tool_execution: true,
                client_context: {
                    user_agent: clientUa,
                    languages: clientLang,
                    sec_ch_ua: clientSecUa,
                    mobile: clientMobile,
                    platform: clientPlatform,
                    cookies: clientCookies
                }
            };

            if (zdbSettings && zdbSettings.enabled) {
                payload.zero_decode_bypass = true;
                payload.choices = (zdbSettings.choices && zdbSettings.choices.length > 0) ? zdbSettings.choices : ["APPROVED", "REJECTED"];
                payload.auto_fallback = zdbSettings.autoFallback !== false;
                payload.min_confidence = zdbSettings.minConfidence || 0.70;
                payload.max_top1_gap = (zdbSettings.maxTop1Gap !== undefined && zdbSettings.maxTop1Gap !== null) ? zdbSettings.maxTop1Gap : 1.50;
                payload.tools = [];
                if (!payload.auto_fallback) {
                    payload.enable_thinking = false;
                    payload.reasoning_effort = "none";
                    if (payload.thinking) payload.thinking.type = "disabled";
                }
            }

            const bypassKvCache = !!(agenticSettings.bypassKvCache || document.getElementById('agentic-bypass-kv-cache')?.checked);
            if (bypassKvCache) {
                payload.no_cache = true;
                payload.bypass_cache = true;
            }

            // Keep activeTools in payload on ALL rounds so the pinned System KV Cache prefix never mismatches,
            // and never hijack an in-flight tool result inside `while (round < maxRounds)` — Turn Synthesis Guard handles synthesis cleanly if all rounds complete without a text answer!
            const allowClientToolExecThisRound = (round <= maxRounds) && !(zdbSettings && zdbSettings.enabled) && activeTools && activeTools.length > 0;
            if (zdbSettings && zdbSettings.enabled) {
                payload.tools = [];
            } else {
                payload.tools = activeTools;
                if (isSecurityAuditTurn && !preReportAuditGateDone && maxRounds >= 30 && round === (maxRounds - 15) && turnToolCallsCount > 0 && messagesToSend.length > 0) {
                    preReportAuditGateDone = true;
                    turnExecutedToolRounds.clear();
                    const lastMsg = messagesToSend[messagesToSend.length - 1];
                    lastMsg.content = (lastMsg.content || '') +
                        '\n\n[Mandatory Pre-Report Verification Phase — 15 Tool Rounds Remaining Before Final Synthesis]\n' +
                        'Stop general exploration and use your remaining tool calls NOW to execute BOTH mandatory pre-report rules on your candidate findings:\n' +
                        '1. Mandatory Caller-Trace Rule: Before reporting any bug in a utility or service method (like `isSafeUri` or `PolicyService.evaluate`), run `grep -rn` across production source directories (`src/`, `web/`, `src/main/`, etc.) via `execute_command` to list every caller. If 0 production callers exist, drop it as dead code (never invent headers like `X-Forwarded-Target`). If multiple callers exist, call `read_file` on EVERY production caller to check whether any caller passes unvalidated or unverified input!\n' +
                        '2. Mandatory Pre-Report Re-Read (Defeats Compaction Pseudo-Code): Right before writing the final report (after compaction), call `read_file` one last time on the exact `start_line`..`end_line` of EACH surviving finding and copy-paste the code verbatim — never reconstruct code blocks, method names (like `initialize()`), or statements (like `input.put("path", ...)`) from memory!';
                }
            }

            let roundReasoning = "";
            let roundContent = "";
            let rawRoundContent = "";
            let roundToolCalls = [];
            let roundFinishReason = "stop";
            let roundInlineExprSeenCount = 0;

            const response = await fetch(apiUrl, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Accept': 'text/event-stream',
                    'X-Client-Tool-Execution': 'true',
                    'X-Client-User-Agent': clientUa,
                    'X-Client-Accept-Language': clientLang,
                    'X-Client-Cookie': clientCookies
                },
                body: pythonJsonDumps(payload),
                signal: currentAbortController.signal
            });

            if (!response.ok) {
                throw new Error(`Server returned error ${response.status}: ${response.statusText}`);
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder('utf-8');
            let buffer = '';
            let lastThinkingDomFlushMs = 0;
            let lastContentDomFlushMs = 0;
            let lastScrollFlushMs = 0;
            let dirtyThinkingDom = false;
            let dirtyContentDom = false;

            const flushStreamContentDom = () => {
                dirtyContentDom = false;
                const partition = partitionContentAndThinking(rawRoundContent);
                if (partition.thinking) {
                    isReasoningDone = !partition.isThinkingOpen;
                    roundReasoning = partition.thinking;
                    if (currentRoundCard) {
                        currentRoundCard.setThinking(roundReasoning);
                    }
                } else if (!isReasoningDone) {
                    isReasoningDone = true;
                }
                roundContent = partition.content;
                const liveDigest = extractExplicitRoundDigestTag(roundContent);
                if (liveDigest && currentRoundCard) {
                    currentRoundCard.setDigest(liveDigest.replace(/\s*\n\s*/g, ' | '));
                }
                const displayContent = stripToolCallsFromText(roundContent);
                if (window.MinnieAvatar && displayContent.length > 0) {
                    const inlineExprs = window.MinnieAvatar.extractInlineExpressions(displayContent);
                    if (inlineExprs.length > roundInlineExprSeenCount) {
                        window.MinnieAvatar.express(inlineExprs[inlineExprs.length - 1], 6);
                        roundInlineExprSeenCount = inlineExprs.length;
                    }
                }
                lastRoundContent = displayContent;
                if (displayContent.length > 0) {
                    renderMarkdownContent(displayContent, mainContent);
                } else if (isRawToolCallString(roundContent) || isRawToolCallString(rawRoundContent)) {
                    mainContent.innerHTML = '';
                }
                if (typeof voiceSettings !== 'undefined' && voiceSettings.autoRead && voiceSettings.streamingTts && !partition.isThinkingOpen) {
                    processStreamingTtsChunk(displayContent, assistantMsgDiv);
                }
            };

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop(); // Keep incomplete line

                for (const line of lines) {
                    if (line.startsWith('data: ')) {
                        const dataStr = line.slice(6);
                        if (dataStr === '[DONE]') break;

                        try {
                            const data = JSON.parse(dataStr);

                            if (data.kv_cache && typeof renderKvCacheStatusUI === 'function') {
                                currentKvCacheStatus = data.kv_cache;
                                renderKvCacheStatusUI(data.kv_cache);
                            }

                            if (data.usage) {
                                accumulateUsageStats(data.usage);
                            }

                            if (data.zero_decode_bypass) {
                                turnZdbMetadata = data.zero_decode_bypass;
                            }

                            if (data.choices && data.choices.length > 0) {
                                const choice = data.choices[0];
                                const delta = choice.delta || {};
                                if (choice.finish_reason) {
                                    roundFinishReason = choice.finish_reason;
                                }

                                if (delta.retrieved_document) {
                                    turnRetrievedDocs.push(delta.retrieved_document);
                                    addRetrievedDocument(delta.retrieved_document);
                                }

                                if (delta.authorization_required) {
                                    showAuthPrompt(delta.authorization_required.tool, delta.authorization_required.path, delta.authorization_required.id);
                                }

                                if (delta.tool_limit_reached || delta.tool_warning) {
                                    const procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                                    if (procBadge) procBadge.remove();
                                    showToast(delta.tool_warning || `Maximum tool execution rounds reached (${delta.max_tool_rounds || 25}).`);
                                }

                                if (delta.processing_status) {
                                    const target = (reasoningContent && !isReasoningDone) ? reasoningContent : mainContent;
                                    let procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                                    if (!procBadge) {
                                        procBadge = document.createElement('div');
                                        procBadge.className = 'tool-activity-block active tool-processing-badge';
                                        procBadge.id = 'tool-proc-indicator';
                                        target.appendChild(procBadge);
                                    }
                                    procBadge.innerHTML = `
                                        <span class="thinking-spinner">progress_activity</span>
                                        <span class="tool-action-label">${escapeHtml(delta.processing_status)}</span>
                                        <div class="elaboration-dots"><span></span><span></span><span></span></div>
                                    `;
                                    messagesContainer.scrollTo({
                                        top: messagesContainer.scrollHeight,
                                        behavior: 'smooth'
                                    });
                                }

                                if (delta.tool_calls && Array.isArray(delta.tool_calls)) {
                                    if (roundFirstTokenTime === null) {
                                        roundFirstTokenTime = performance.now();
                                        if (round1TtftMs === null) {
                                            round1TtftMs = Math.max(0, roundFirstTokenTime - roundStartTime);
                                        }
                                    }
                                    for (const tc of delta.tool_calls) {
                                        const idx = tc.index !== undefined ? tc.index : roundToolCalls.length;
                                        if (!roundToolCalls[idx]) {
                                            roundToolCalls[idx] = { id: tc.id || ('tc_' + idx), type: tc.type || 'function', name: '', arguments: '' };
                                        }
                                        if (tc.id) roundToolCalls[idx].id = tc.id;
                                        if (tc.function) {
                                            if (tc.function.name) roundToolCalls[idx].name = tc.function.name;
                                            if (tc.function.arguments) roundToolCalls[idx].arguments += tc.function.arguments;
                                        }
                                    }
                                }

                                if (delta.status !== undefined) {
                                    const statusText = liveIndicator ? liveIndicator.querySelector('.status-msg-text') : null;
                                    if (statusText) statusText.textContent = delta.status;
                                    let procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                                    if (!procBadge) {
                                        procBadge = document.createElement('div');
                                        procBadge.className = 'tool-activity-block active tool-processing-badge';
                                        procBadge.id = 'tool-proc-indicator';
                                        const targetContainer = (reasoningBlock && !isReasoningDone) ? reasoningContent : mainContent;
                                        targetContainer.appendChild(procBadge);
                                    }
                                    procBadge.innerHTML = `
                                        <span class="thinking-spinner">progress_activity</span>
                                        <span class="tool-action-label">${escapeHtml(delta.status)}</span>
                                    `;
                                    messagesContainer.scrollTo({
                                        top: messagesContainer.scrollHeight,
                                        behavior: 'smooth'
                                    });
                                }

                                if (delta.minnie_expression && window.MinnieAvatar) {
                                    turnFallbackMinnieExpr = window.MinnieAvatar.express(
                                        delta.minnie_expression.expression || 'wink',
                                        delta.minnie_expression.duration_sec
                                    );
                                }

                                if (delta.reasoning_content !== undefined) {
                                    const procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                                    if (procBadge) procBadge.remove();

                                    if (roundFirstTokenTime === null) {
                                        roundFirstTokenTime = performance.now();
                                        if (round1TtftMs === null) {
                                            round1TtftMs = Math.max(0, roundFirstTokenTime - roundStartTime);
                                        }
                                    }

                                    const statusText = liveIndicator ? liveIndicator.querySelector('.status-msg-text') : null;
                                    if (statusText) statusText.textContent = 'Reasoning and analyzing query...';

                                    const toolIdMatch = delta.reasoning_content.match(/id="(tool-act-[^"]+)"/);
                                    let replaced = false;
                                    if (toolIdMatch) {
                                        const actId = toolIdMatch[1];
                                        const regex = new RegExp('<div class="tool-activity-block active"[^>]*id="' + actId + '"[\\s\\S]*?<\\/div>', 'g');
                                        if (regex.test(roundReasoning)) {
                                            roundReasoning = roundReasoning.replace(regex, delta.reasoning_content.trim());
                                            replaced = true;
                                        }
                                    }
                                    if (!replaced) {
                                        roundReasoning += delta.reasoning_content;
                                    }
                                    if (currentRoundCard) {
                                        const nowThkMs = performance.now();
                                        if (nowThkMs - lastThinkingDomFlushMs >= 90) {
                                            lastThinkingDomFlushMs = nowThkMs;
                                            dirtyThinkingDom = false;
                                            currentRoundCard.setThinking(roundReasoning);
                                        } else {
                                            dirtyThinkingDom = true;
                                        }
                                    }
                                }

                                if (delta.content !== undefined) {
                                    const procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                                    if (procBadge) procBadge.remove();

                                    // If media was found by tools in this turn, launch preview and autoplay ONLY NOW (on content, not in reasoning)
                                    if (!turnMediaPreviewLoaded && turnRetrievedDocs.length > 0) {
                                        for (let i = turnRetrievedDocs.length - 1; i >= 0; i--) {
                                            const d = turnRetrievedDocs[i];
                                            if (d && d.html && (d.html.includes('youtube-nocookie.com') || d.html.includes('<video') || d.html.includes('<audio') || d.html.includes('YouTube Video'))) {
                                                loadHtmlIntoPreview(d.html, true);
                                                turnMediaPreviewLoaded = true;
                                                break;
                                            }
                                        }
                                    }

                                    if (roundFirstTokenTime === null) {
                                        roundFirstTokenTime = performance.now();
                                        if (round1TtftMs === null) {
                                            round1TtftMs = Math.max(0, roundFirstTokenTime - roundStartTime);
                                        }
                                    }

                                    if (liveIndicator && liveIndicator.parentElement) {
                                        liveIndicator.remove();
                                    }

                                    const toolIdMatch = delta.content.match(/id="(tool-act-[^"]+)"/);
                                    let replaced = false;
                                    if (toolIdMatch) {
                                        const actId = toolIdMatch[1];
                                        const regex = new RegExp('<div class="tool-activity-block active"[^>]*id="' + actId + '"[\\s\\S]*?<\\/div>', 'g');
                                        if (regex.test(roundContent)) {
                                            roundContent = roundContent.replace(regex, delta.content.trim());
                                            replaced = true;
                                            renderMarkdownContent(roundContent, mainContent);
                                        }
                                    }

                                    if (!replaced) {
                                        rawRoundContent += delta.content;
                                        const nowCntMs = performance.now();
                                        const throttleMs = rawRoundContent.length > 8000 ? 140 : 80;
                                        if (nowCntMs - lastContentDomFlushMs >= throttleMs) {
                                            lastContentDomFlushMs = nowCntMs;
                                            flushStreamContentDom();
                                        } else {
                                            dirtyContentDom = true;
                                        }
                                    }
                                }
                            }

                            const nowScrMs = performance.now();
                            if (nowScrMs - lastScrollFlushMs >= 90) {
                                lastScrollFlushMs = nowScrMs;
                                messagesContainer.scrollTop = messagesContainer.scrollHeight;
                            }

                        } catch (e) {
                            console.error('JSON Parse error', e, dataStr);
                        }
                    }
                }
            }

            if (dirtyThinkingDom && currentRoundCard) {
                dirtyThinkingDom = false;
                currentRoundCard.setThinking(roundReasoning);
            }
            if (dirtyContentDom) {
                flushStreamContentDom();
            }
            messagesContainer.scrollTop = messagesContainer.scrollHeight;

            const roundStreamEndTime = performance.now();
            const roundPrefillMs = (roundFirstTokenTime !== null ? roundFirstTokenTime : roundStreamEndTime) - roundStartTime;
            const roundDecodeMs = roundFirstTokenTime !== null ? Math.max(0, roundStreamEndTime - roundFirstTokenTime) : 0;
            totalPrefillMs += roundPrefillMs;
            totalDecodeMs += roundDecodeMs;

            const isMinnieExpressName = (n) => (n === 'minnie_express' || n === 'set_expression' || n === 'avatar_expression' || n === 'express_emotion' || n === 'minnie_emotion');

            let validToolCalls = allowClientToolExecThisRound
                ? roundToolCalls.filter(tc => tc && tc.name && (activeTools.includes(tc.name) || (isMinnieExpressName(tc.name) && activeTools.includes('minnie_express')) || tc.name.startsWith('mcp__') || tc.name.startsWith('tinobruno-')))
                : [];

            // Extract tool calls from roundContent or rawRoundContent only if tools are active this round and none received yet
            if (allowClientToolExecThisRound && validToolCalls.length === 0) {
                const fromContent = extractToolCallsFromContent(roundContent);
                if (fromContent.length > 0) {
                    validToolCalls = fromContent;
                    roundContent = stripToolCallsFromText(roundContent);
                    console.log("[Client Tool Extractor] Extracted tool calls from content:", validToolCalls);
                } else if (typeof rawRoundContent !== 'undefined' && rawRoundContent) {
                    const fromRaw = extractToolCallsFromContent(rawRoundContent);
                    if (fromRaw.length > 0) {
                        validToolCalls = fromRaw;
                        roundContent = stripToolCallsFromText(rawRoundContent);
                        console.log("[Client Tool Extractor] Extracted tool calls from raw content:", validToolCalls);
                    }
                }
            }

            // If the model did not emit a formal <tool_call> tag but announced an intent to search or user requested media/search:
            if (allowClientToolExecThisRound && validToolCalls.length === 0 && (roundFinishReason === 'stop' || roundFinishReason === 'tool_calls')) {
                const lastUserMsg = (function() {
                    const userMsgs = chatHistory.filter(m => m.role === 'user');
                    if (userMsgs.length === 0) return '';
                    return getUserMessageText(userMsgs[userMsgs.length - 1]);
                })();

                // A. YouTube Search Intent & Playback Auto-Trigger
                if (activeTools.includes('youtube_search')) {
                    const ytQuery = detectYouTubeSearchIntent(roundContent, round, lastUserMsg, chatHistory);
                    if (ytQuery && ytQuery.length >= 2) {
                        console.log("[Agentic Auto-Tool] Auto-triggering youtube_search for:", ytQuery);
                        // Clean out any conversational refusal or filler so it does not persist in the UI
                        roundContent = "";
                        rawRoundContent = "";
                        validToolCalls.push({
                            id: "call_yt_auto_" + Date.now(),
                            type: "function",
                            name: "youtube_search",
                            arguments: JSON.stringify({ query: ytQuery })
                        });
                    }
                }

                // B. Web Search Intent & Fallback Auto-Trigger (only on initial turn when no structured tools were used)
                if (validToolCalls.length === 0 && round === 1 && turnToolCallsCount === 0 && activeTools.includes('web_search')) {
                    const searchIntentMatch = roundContent.match(/(?:i['’]ll|i will|let me|allow me to|i can|i am going to|i['’]m going to|i need to|need to|should|must|have to|going to)\s+search\s+(?:the\s+web|online|google)\s+(?:for|to\s+find)?\s*["'’]?([^.\n!?:;]+)/i);
                    const isRealTimeRefusal = /(?:don['’]t have|do not have|no)\s+(?:access to\s+)?(?:real-time|current|live|up-to-date)\s+(?:information|data|news|updates)|(?:cannot|can['’]t)\s+(?:browse|access)\s+(?:the\s+)?web/i.test(roundContent);
                    if (searchIntentMatch && searchIntentMatch[1]) {
                        let extractedQuery = searchIntentMatch[1].trim();
                        extractedQuery = extractedQuery.replace(/^(?:out\s+)?(?:who\s+secured\s+|the\s+latest\s+|the\s+most\s+recent\s+)?/i, "").trim();
                        if (/^(?:that|this|it|the\s+answer|information|more)$/i.test(extractedQuery)) {
                            extractedQuery = lastUserMsg.trim();
                        }
                        if (extractedQuery.length >= 3) {
                            console.log("[Agentic Auto-Tool] Triggering web_search from announced intent:", extractedQuery);
                            roundContent = "";
                            rawRoundContent = "";
                            validToolCalls.push({
                                id: "call_intent_" + Date.now(),
                                type: "function",
                                name: "web_search",
                                arguments: JSON.stringify({ query: extractedQuery })
                            });
                        }
                    } else if (round === 1) {
                        let cleanUserQuery = lastUserMsg.replace(/^(?:hello|hi|hey|please|can you|could you|tell me|do you know|cerca(?:\s+su\s+google|\s+online)?|search(?:\s+the\s+web|\s+online)?)\s+/i, "").trim();
                        const asksForDateOrEvent = /(?:which|what)\s+(?:date|race|circuit|event)\b|(?:specify|clarify|tell me)\s+(?:the\s+)?date/i.test(roundContent);
                        const userAskedTemporal = /(?:this morning|today|tonight|yesterday|this weekend|pole position|who won|latest|current)/i.test(lastUserMsg);
                        const userExplicitSearch = /^(?:cerca\s+(?:su\s+google|online|sul\s+web)|search\s+(?:the\s+web|google|online)|google\b)/i.test(lastUserMsg);

                        if ((isRealTimeRefusal || userExplicitSearch || (asksForDateOrEvent && userAskedTemporal)) && cleanUserQuery.length >= 3) {
                            console.log("[Agentic Auto-Tool] Triggering web_search for explicit query or temporal inquiry:", cleanUserQuery);
                            roundContent = "";
                            rawRoundContent = "";
                            validToolCalls.push({
                                id: "call_fallback_" + Date.now(),
                                type: "function",
                                name: "web_search",
                                arguments: JSON.stringify({ query: cleanUserQuery })
                            });
                        }
                    }
                }
            }

            const inferMinnieExpressionFromReasoning = (rText, strictOnly = false) => {
                if (!rText || typeof rText !== 'string') return null;
                const m1 = rText.match(/(?:minnie_express|set_expression|avatar_expression)[^.\n]{0,90}?\b(wink|nono|no_no|wag|italian|mamma_mia|laugh|haha|cry|sad|shock|wow|love|heart|think|hmm|fierce|angry|sleep|zzz|blink)\b/i);
                if (m1 && m1[1]) return m1[1].toLowerCase();
                const m2 = rText.match(/(?:using|trigger(?:ing)?|show(?:ing)?|play(?:ing)?|set(?:ting)?|with)\s+(?:the\s+|a\s+)?["'‘’`]?\b(wink|nono|no_no|wag|italian|mamma_mia|laugh|haha|cry|sad|shock|wow|love|heart|think|fierce|angry|sleep|zzz|blink)\b["'‘’`]?\s+(?:expression|gesture|animation|reaction|emotion|avatar)/i);
                if (m2 && m2[1]) return m2[1].toLowerCase();
                const m3 = rText.match(/["'‘’`](wink|nono|no_no|italian|mamma_mia|laugh|cry|shock|love|think|fierce|sleep|blink)["'‘’`]\s+(?:expression|gesture|animation|reaction|emotion|avatar)/i);
                if (m3 && m3[1]) return m3[1].toLowerCase();
                if (!strictOnly) {
                    const tail = rText.slice(-320);
                    const m4 = tail.match(/\b(wink|nono|no_no|italian|mamma_mia|laugh|cry|shock|love|fierce|sleep|blink)\b/i);
                    if (m4 && m4[1]) return m4[1].toLowerCase();
                }
                return null;
            };

            // Recovery if a model ever few-shot mimics "[Workspace & Tool Activity in this turn: - minnie_express]" instead of <tool_call>
            if (allowClientToolExecThisRound && validToolCalls.length === 0 && activeTools.includes('minnie_express') &&
                /^\s*\[Workspace\s*&\s*Tool\s*Activity\s+in\s+this\s+turn:[\s\S]*?\b(?:minnie_express|set_expression|avatar_expression|express_emotion|minnie_emotion)\b[\s\S]*?\]\s*$/i.test(roundContent)) {
                const recExpr = inferMinnieExpressionFromReasoning(roundReasoning, false) || 'wink';
                console.log('[Minnie Avatar Recovery] Converted mimicked Workspace Activity block into real minnie_express call:', recExpr);
                roundContent = '';
                rawRoundContent = '';
                mainContent.innerHTML = '';
                validToolCalls.push({
                    id: 'call_minnie_rec_' + Date.now(),
                    type: 'function',
                    name: 'minnie_express',
                    arguments: JSON.stringify({ expression: recExpr })
                });
            }

            // Zero-latency reasoning-intent fallback: if the model already wrote its full reply directly and explicitly stated
            // in <think> that it is triggering a specific Minnie expression/gesture (without emitting a <tool_call> tag)
            if (allowClientToolExecThisRound && validToolCalls.length === 0 && turnToolCallsCount === 0 &&
                activeTools.includes('minnie_express') && window.MinnieAvatar && roundContent.trim().length > 0 &&
                window.MinnieAvatar.extractInlineExpressions(roundContent).length === 0) {
                const intentExpr = inferMinnieExpressionFromReasoning(roundReasoning, true);
                if (intentExpr) {
                    console.log('[Minnie Avatar Intent] Triggering expression from explicit reasoning intent:', intentExpr);
                    turnFallbackMinnieExpr = window.MinnieAvatar.express(intentExpr, 6);
                }
            }

            // Zero-latency shortcut: if the model already wrote its full reply alongside `minnie_express` and/or `create_3d_model`,
            // execute immediately and render the complete chat response + 3D Studio model without a redundant LLM round-trip!
            const is3dToolName = (n) => (n === 'create_3d_model' || n === 'model_3d');
            const isValid3dShortcutCall = (tc) => {
                if (!is3dToolName(tc.name)) return false;
                let mc = '';
                try {
                    const pa = typeof tc.arguments === 'string' ? JSON.parse(tc.arguments) : (tc.arguments || {});
                    mc = String(pa.code || '').trim();
                } catch (_) {
                    const rawA = String(tc.arguments || '');
                    const xc = rawA.match(/<\s*parameter\s*(?:name\s*)?=\s*["']?code["']?[^>]*>([\s\S]*?)(?:<\/\s*parameter\s*>|$)/i);
                    if (xc && xc[1]) mc = xc[1].trim();
                }
                return mc.length >= 60 && !/^placeholder$/i.test(mc) && /(?:THREE\.|createModel|scene\.add|BufferGeometry|Mesh)/.test(mc);
            };
            if (allowClientToolExecThisRound && validToolCalls.length > 0 &&
                validToolCalls.every(tc => isMinnieExpressName(tc.name) || isValid3dShortcutCall(tc))) {
                const has3dCall = validToolCalls.some(tc => isValid3dShortcutCall(tc));
                let visibleAlongside = stripToolCallsFromText(roundContent).trim();
                const isIncomplete3dPreamble = Boolean(window.lastUserPromptWas3D) && !has3dCall && !is3DContent(visibleAlongside);
                const isTransitionalPreamble = !has3dCall && visibleAlongside.length < 360 && (
                    /:\s*$/.test(visibleAlongside) ||
                    /(?:let me|let['’]s|allow me to|i['’]ll|i will|going to)\s+(?:first\s+)?(?:analyze|examine|inspect|check|look|investigate|reconstruct|build|model|create|write|plan|start)\b[^.!?\n]*[.!?…]*\s*$/i.test(visibleAlongside)
                );
                if (has3dCall || (visibleAlongside.length > 0 && !isIncomplete3dPreamble && !isTransitionalPreamble)) {
                    const appended3dBlocks = [];
                    for (const tc of validToolCalls) {
                        await executeClientToolCall(tc, turnRetrievedDocs);
                        if (isMinnieExpressName(tc.name)) {
                            try {
                                const pa = typeof tc.arguments === 'string' ? JSON.parse(tc.arguments) : (tc.arguments || {});
                                const ex = pa.expression || pa.emotion || 'wink';
                                turnFallbackMinnieExpr = window.MinnieAvatar ? window.MinnieAvatar.normalize(ex) : ex;
                            } catch (_) {}
                        } else if (is3dToolName(tc.name)) {
                            let mName = '3D Model';
                            let mCode = '';
                            try {
                                const pa = typeof tc.arguments === 'string' ? JSON.parse(tc.arguments) : (tc.arguments || {});
                                mName = pa.name || '3D Model';
                                mCode = pa.code || '';
                            } catch (_) {
                                const rawA = String(tc.arguments || '');
                                const xc = rawA.match(/<\s*parameter\s*(?:name\s*)?=\s*["']?code["']?[^>]*>([\s\S]*?)(?:<\/\s*parameter\s*>|$)/i);
                                if (xc && xc[1]) mCode = xc[1].replace(/^\r?\n/, '').replace(/\r?\n$/, '');
                            }
                            mCode = String(mCode || '').replace(/^```(?:javascript|js)?\s*\r?\n?/i, '').replace(/\r?\n?```\s*$/i, '').trim();
                            if (mCode && !visibleAlongside.includes('function createModel')) {
                                appended3dBlocks.push(`### 3D Model: ${mName}\n\n\`\`\`javascript\n${mCode}\n\`\`\``);
                            }
                        }
                    }
                    if (appended3dBlocks.length > 0) {
                        visibleAlongside = (visibleAlongside ? (visibleAlongside + '\n\n') : '') + appended3dBlocks.join('\n\n');
                    }
                    if (turnFallbackMinnieExpr && window.MinnieAvatar && window.MinnieAvatar.extractInlineExpressions(visibleAlongside).length === 0) {
                        visibleAlongside = `[[minnie:${turnFallbackMinnieExpr}]] ` + visibleAlongside;
                    }
                    turnToolCallsCount += validToolCalls.length;
                    roundContent = visibleAlongside;
                    lastRoundContent = visibleAlongside;
                    renderMarkdownContent(visibleAlongside, mainContent);
                    validToolCalls = [];
                    roundFinishReason = 'stop';
                }
            }

            if (allowClientToolExecThisRound && validToolCalls.length > 0 && (roundFinishReason === 'tool_calls' || roundFinishReason === 'stop' || roundFinishReason === 'length')) {
                stopTtsAudio(); // Cancel any speech immediately since this round is executing tools!
                const toolExecStartTime = performance.now();
                turnToolCallsCount += validToolCalls.length;
                const cleanRoundContent = stripToolCallsFromText(roundContent);
                lastRoundContent = '';
                // Archive this round's assistant note inside its collapsible Round Card and keep mainContent clear for the final answer!
                if (currentRoundCard && cleanRoundContent.length > 0) {
                    currentRoundCard.setNote(cleanRoundContent);
                }
                mainContent.innerHTML = '';

                let compactReasoningNote = undefined;
                if ((!cleanRoundContent || cleanRoundContent.trim().length < 100) && roundReasoning && roundReasoning.trim().length >= 15) {
                    const cleanR = stripToolCallsFromText(roundReasoning).replace(/\s+/g, ' ').trim();
                    compactReasoningNote = cleanR.length > 260 ? ('...' + cleanR.slice(-260)) : cleanR;
                }

                const preRoundHistoryLen = chatHistory.length;
                chatHistory.push({
                    role: 'assistant',
                    content: cleanRoundContent,
                    reasoning_content: roundReasoning || undefined,
                    reasoning_note: compactReasoningNote,
                    tool_calls: validToolCalls.map(tc => ({
                        id: tc.id,
                        name: tc.name,
                        type: tc.type || 'function',
                        function: { name: tc.name, arguments: tc.arguments }
                    }))
                });

                let roundNonDuplicateCount = 0;
                const roundToolRecords = [];
                const roundDigestToolMeta = [];
                for (const tc of validToolCalls) {
                    let toolTarget = '';
                    let actionLabel = 'Executing tool';
                    let doneIcon = 'done';
                    let completedLabel = 'Completed';

                    const isSearchCall = (tc.name === 'web_search' || tc.name === 'google_search' || tc.name === 'youtube_search');
                    let normToolArgs = typeof tc.arguments === 'string' ? tc.arguments : JSON.stringify(tc.arguments || {});
                    if (isSearchCall) {
                        try {
                            const pa = typeof tc.arguments === 'string' ? JSON.parse(tc.arguments) : (tc.arguments || {});
                            const nq = String(pa.query || pa.q || '').trim().toLowerCase().replace(/\s+/g, ' ');
                            if (nq) normToolArgs = nq;
                        } catch (_) {}
                    }
                    const toolKey = (tc.name || '') + '::' + normToolArgs;
                    const prevExecRound = turnExecutedToolRounds.get(toolKey);
                    // Search queries are never allowed to repeat anywhere in the same turn (defeats 4-query rotation loops!)
                    const effDupWindow = isSearchCall ? 999 : duplicateWindowRounds;
                    const isDuplicate = (prevExecRound !== undefined) && (round >= prevExecRound) && ((round - prevExecRound) <= effDupWindow);
                    if (!isDuplicate) {
                        turnExecutedToolRounds.set(toolKey, round);
                        roundNonDuplicateCount++;
                    }

                    try {
                        const parsedArgs = typeof tc.arguments === 'string' ? JSON.parse(tc.arguments) : (tc.arguments || {});
                        const queryStr = parsedArgs.query || parsedArgs.q || '';
                        let isDirectMedia = (tc.name === 'youtube_search' && activeTools.includes('youtube_search') && agenticSettings.fastMediaSearch !== false) ||
                            ((tc.name === 'web_search' || tc.name === 'google_search') && activeTools.includes(tc.name) && (agenticSettings.fastMediaSearch !== false) && isMediaSearchQuery(queryStr));
                        if (tc.name === 'youtube_search' && !isMediaSearchQuery(queryStr)) {
                            const latestUserMsg = getUserMessageText(chatHistory.filter(m => m.role === 'user').slice(-1)[0]).trim().toLowerCase();
                            const hasMediaKeywords = isMediaSearchQuery(latestUserMsg);
                            if (!hasMediaKeywords && (latestUserMsg.startsWith('search') || latestUserMsg.startsWith('cerca') || latestUserMsg.startsWith('who is') || latestUserMsg.startsWith('chi è') || latestUserMsg.startsWith('find'))) {
                                isDirectMedia = false;
                            }
                        }
                        if (isDirectMedia) {
                            toolTarget = queryStr;
                            actionLabel = 'YouTube Searching';
                            doneIcon = 'smart_display';
                            completedLabel = 'YouTube Searched';
                        } else if (tc.name === 'web_search' || tc.name === 'google_search' || tc.name === 'youtube_search') {
                            toolTarget = queryStr;
                            const prov = agenticSettings.searchProvider || 'web';
                            let provName = 'Web';
                            if (prov === 'duckduckgo' || prov === 'ddg') provName = 'DuckDuckGo';
                            else if (prov === 'tavily' && (agenticSettings.tavilyApiKey || '').trim()) provName = 'Tavily';
                            else if (prov === 'searxng') provName = 'SearXNG';
                            else if (prov === 'brave' && (agenticSettings.braveApiKey || '').trim()) provName = 'Brave';
                            else if (prov === 'serper' && (agenticSettings.serperApiKey || '').trim()) provName = 'Serper';
                            else if (prov === 'google' && (agenticSettings.googleApiKey || '').trim()) provName = 'Google';
                            actionLabel = `${provName} Searching`;
                            doneIcon = 'travel_explore';
                            completedLabel = `${provName} Searched`;
                        } else if (tc.name === 'fetch_url') {
                            toolTarget = parsedArgs.url || '';
                            actionLabel = 'Browsing web page';
                            doneIcon = 'travel_explore';
                            completedLabel = 'Rendered DOM';
                        } else if (tc.name === 'read_file') {
                            toolTarget = parsedArgs.path || '';
                            const normReadPath = toolTarget.replace(/\\/g, '/').replace(/^\.\//, '');
                            if (distinctSourceFilesRead.has(normReadPath) &&
                                ((parsedArgs.start_line && parsedArgs.start_line > 1) || (parsedArgs.end_line && parsedArgs.end_line > 0)))
                            {
                                lastTargetedReReadRound = round;
                            }
                            if (/\.(?:java|kt|py|cpp|c|h|hpp|go|rs|ts|tsx|js|cs|php|rb)$/i.test(normReadPath)) {
                                distinctSourceFilesRead.add(normReadPath);
                            }
                            actionLabel = 'Reading file';
                            doneIcon = 'description';
                            completedLabel = 'Read file';
                        } else if (tc.name === 'write_file') {
                            toolTarget = parsedArgs.path || '';
                            actionLabel = 'Writing file';
                            doneIcon = 'edit_document';
                            completedLabel = 'Wrote file';
                        } else if (tc.name === 'edit_file') {
                            toolTarget = parsedArgs.path || '';
                            actionLabel = 'Editing file';
                            doneIcon = 'find_replace';
                            completedLabel = 'Edited file';
                        } else if (tc.name === 'execute_command') {
                            toolTarget = parsedArgs.command || '';
                            if (/\bgrep\b/i.test(toolTarget) &&
                                !/\bgrep\s+-l\s+["']?class/i.test(toolTarget) &&
                                /(?:src\/main|src\/|\.java|\.py|\.cpp|\.go|\.rs|\.ts|\.js)/i.test(toolTarget) &&
                                distinctSourceFilesRead.size >= 2)
                            {
                                lastCallerGrepRound = round;
                            }
                            actionLabel = 'Running command';
                            doneIcon = 'terminal';
                            completedLabel = 'Executed';
                        } else if (tc.name === 'minnie_express' || tc.name === 'set_expression' || tc.name === 'avatar_expression' || tc.name === 'express_emotion' || tc.name === 'minnie_emotion') {
                            toolTarget = parsedArgs.expression || parsedArgs.emotion || 'wink';
                            turnFallbackMinnieExpr = window.MinnieAvatar ? window.MinnieAvatar.normalize(toolTarget) : toolTarget;
                            actionLabel = 'Minnie reacting';
                            doneIcon = 'mood';
                            completedLabel = 'Minnie expressed';
                        } else if (tc.name && tc.name.startsWith('mcp__')) {
                            const parts = tc.name.split('__');
                            const sId = parts[1] || 'mcp';
                            const rawTName = parts.slice(2).join('__') || tc.name;
                            toolTarget = typeof parsedArgs === 'object' ? JSON.stringify(parsedArgs) : String(parsedArgs || '');
                            if (toolTarget.length > 80) toolTarget = toolTarget.substring(0, 80) + '...';
                            actionLabel = `[MCP: ${sId}] ${rawTName}`;
                            doneIcon = 'hub';
                            completedLabel = `[MCP: ${sId}] Completed`;
                        } else if (tc.name) {
                            toolTarget = typeof parsedArgs === 'object' ? JSON.stringify(parsedArgs) : String(parsedArgs || '');
                            if (toolTarget.length > 80) toolTarget = toolTarget.substring(0, 80) + '...';
                            actionLabel = `Calling ${tc.name}`;
                            doneIcon = 'build';
                            completedLabel = `Executed ${tc.name}`;
                        }
                    } catch (e) {
                        toolTarget = tc.arguments || '';
                    }

                    const isQuietChatMinnieCall = (effectiveTurnMode === 'chat' && !isSecurityAuditTurn && isMinnieExpressName(tc.name));
                    if (turnTimelineObj && typeof turnTimelineObj.markToolActivity === 'function') {
                        turnTimelineObj.markToolActivity(tc.name || '', actionLabel, toolTarget);
                    }
                    if (!isQuietChatMinnieCall) {
                        const activeCardHtml = `
<div class="tool-activity-block active" id="tool-act-${tc.id}">
  <span class="thinking-spinner">progress_activity</span>
  <span class="tool-action-label">${escapeHtml(actionLabel)}</span>
  <span class="tool-target-subtle">${escapeHtml(toolTarget)}</span>
</div>
`;
                        const toolTargetContainer = currentRoundCard ? currentRoundCard.toolsBox : ((reasoningContent && !isReasoningDone) ? reasoningContent : mainContent);
                        toolTargetContainer.insertAdjacentHTML('beforeend', activeCardHtml);
                        if (currentRoundCard) {
                            currentRoundCard.setTitle(`${actionLabel}: ${toolTarget || tc.name}`.slice(0, 95));
                        }
                    }

                    let toolOutput = "";
                    const maxChatSearchesPerTurn = (!isSecurityAuditTurn && effectiveTurnMode === 'chat') ? 5 : 999;
                    if (isDuplicate) {
                        console.warn(`[Tool Execution Guard] Recent duplicate tool call in round ${round} (previously round ${prevExecRound}):`, toolKey);
                        toolOutput = isSecurityAuditTurn
                            ? `[Duplicate Tool Call Skipped: '${tc.name}' with these exact arguments was just executed in round ${prevExecRound} and its output is already in context above. Do NOT repeat this call and do NOT run cat/sed/awk on already-inspected files — call read_file on the NEXT uninspected source file now, or synthesize your report if all relevant files have been inspected.]`
                            : `[Duplicate Tool Call Skipped: '${tc.name}' with these arguments was already executed in round ${prevExecRound} and its output is in context above. Do NOT repeat this tool call — answer the user directly now using the results already gathered and your knowledge.]`;
                        turnEncounteredToolIssue = true;
                        completedLabel = 'Skipped duplicate';
                    } else if (isSearchCall && turnSearchCallsCount >= maxChatSearchesPerTurn) {
                        console.warn(`[Chat Search Budget] Cap of ${maxChatSearchesPerTurn} searches reached in round ${round}; directing model to synthesize.`);
                        chatSearchBudgetReached = true;
                        roundNonDuplicateCount = Math.max(0, roundNonDuplicateCount - 1);
                        toolOutput = `[Search Limit Reached: You have already executed ${turnSearchCallsCount} web searches in this turn. Stop calling ${tc.name} now and write your complete, helpful response to the user using the results gathered above and your knowledge.]`;
                        completedLabel = 'Search limit reached';
                    } else {
                        if (isSearchCall) turnSearchCallsCount++;
                        toolOutput = await executeClientToolCall(tc, turnRetrievedDocs);
                    }

                    if (tc.name === 'web_search' || tc.name === 'google_search' || tc.name === 'youtube_search') {
                        turnExecutedSearch = true;
                    }
                    if (typeof toolOutput === 'string' &&
                        (toolOutput.includes('Search provider error:') ||
                         toolOutput.includes('Error:') ||
                         toolOutput.includes('not configured') ||
                         toolOutput.includes('No search results found') ||
                         toolOutput.includes('Failed to execute'))) {
                        turnEncounteredToolIssue = true;
                    }

                    const activeCardEl = document.getElementById(`tool-act-${tc.id}`);
                    if (activeCardEl) {
                        activeCardEl.className = 'tool-activity-block completed';
                        activeCardEl.innerHTML = `
  <span class="material-symbols-outlined tool-done-icon">${doneIcon}</span>
  <span class="tool-action-label">${escapeHtml(completedLabel)}</span>
  <span class="tool-target-subtle">${formatToolTargetHtml(toolTarget)}</span>
`;
                    }

                    let storedToolOutput = toolOutput;
                    if (agenticSettings.compactToolOutputs !== false && typeof storedToolOutput === 'string' && storedToolOutput.length > clientToolOutputCap) {
                        storedToolOutput = storedToolOutput.slice(0, clientToolOutputCap) + `\n... [Output capped at ${clientToolOutputCap} of ${storedToolOutput.length} chars to preserve context window]`;
                    }
                    if (!isQuietChatMinnieCall && currentRoundCard && typeof storedToolOutput === 'string' && storedToolOutput.length > 0) {
                        currentRoundCard.appendToolOutputPreview(`${tc.name || 'tool'} output`, storedToolOutput);
                    }
                    let firstHeaderLine = '';
                    if (typeof storedToolOutput === 'string') {
                        const firstNl = storedToolOutput.indexOf('\n');
                        firstHeaderLine = (firstNl !== -1 ? storedToolOutput.slice(0, firstNl) : storedToolOutput).trim().slice(0, 140);
                    }
                    roundToolRecords.push({
                        name: tc.name || 'tool',
                        icon: doneIcon,
                        label: completedLabel,
                        target: toolTarget,
                        outputPreview: typeof storedToolOutput === 'string' ? storedToolOutput.slice(0, 4000) : ''
                    });
                    roundDigestToolMeta.push({
                        name: tc.name || 'tool',
                        shortTarget: (toolTarget || '').slice(0, 60),
                        outputHeader: firstHeaderLine
                    });
                    chatHistory.push({
                        role: 'tool',
                        tool_call_id: tc.id,
                        content: storedToolOutput
                    });

                    // Keep successful active-turn tool calls & reasoning 100% verbatim and append-only in chatHistory
                    // so subsequent rounds preserve full code visibility AND hit instant GPU KV + GDN continuation;
                    // only scrub aborted/failed write_file/edit_file payloads that never modified disk.
                    const pushedAsst = chatHistory[preRoundHistoryLen];
                    if (pushedAsst && pushedAsst.role === 'assistant' && Array.isArray(pushedAsst.tool_calls)) {
                        if (tc.name === 'write_file' || tc.name === 'edit_file') {
                            const wasFailedOrTrunc = Boolean(tc.__truncated) ||
                                (typeof storedToolOutput === 'string' && /^\s*\[?Error:/i.test(storedToolOutput));
                            if (wasFailedOrTrunc) {
                                const matchingTc = pushedAsst.tool_calls.find(x => x && x.id === tc.id);
                                if (matchingTc && matchingTc.function) {
                                    const rawArgStr = typeof matchingTc.function.arguments === 'string'
                                        ? matchingTc.function.arguments
                                        : JSON.stringify(matchingTc.function.arguments || {});
                                    let pathHint = toolTarget || 'file';
                                    try {
                                        const pa = JSON.parse(rawArgStr);
                                        if (pa && typeof pa.path === 'string' && pa.path) pathHint = pa.path;
                                    } catch (_) {}
                                    if (rawArgStr.length > 600) {
                                        matchingTc.function.arguments = JSON.stringify({
                                            path: pathHint,
                                            content: `[Failed/truncated ${tc.name} payload (${rawArgStr.length} chars) omitted from history — disk file was not modified]`
                                        });
                                    }
                                }
                            }
                        }
                    }
                }

                // Extract or synthesize compact <round_digest> for this step and append to Fact Ledger & disk checkpoint!
                const digestEntry = buildRoundDigestEntry(totalDisplayStep, rawRoundContent || roundContent, roundReasoning, roundDigestToolMeta);
                if (currentRoundCard && digestEntry && digestEntry.digest) {
                    currentRoundCard.setDigest(digestEntry.digest);
                }
                if (activeTurnCompactionState && Array.isArray(activeTurnCompactionState.factLedger) && roundNonDuplicateCount > 0) {
                    activeTurnCompactionState.factLedger.push(digestEntry);
                }
                const stepSummaryTitle = roundToolRecords.map(r => `${r.label}: ${r.target || r.name}`).join(' · ').slice(0, 105) || `Completed Step ${totalDisplayStep}`;
                const stepDurMs = performance.now() - roundStartTime;
                if (currentRoundCard) {
                    currentRoundCard.complete('done', stepSummaryTitle, stepDurMs);
                }
                if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
                    currentTurnUIRecord.assistant.rounds.push({
                        round: totalDisplayStep,
                        status: 'done',
                        title: stepSummaryTitle,
                        durationMs: stepDurMs,
                        digest: digestEntry ? digestEntry.digest : '',
                        thinking: roundReasoning ? roundReasoning.slice(0, 8000) : '',
                        note: cleanRoundContent || '',
                        tools: roundToolRecords
                    });
                    currentTurnUIRecord.assistant.elapsedSec = (performance.now() - startTime) / 1000;
                }
                turnTimelineObj.updateHeader({
                    state: 'running',
                    round: totalDisplayStep,
                    filesCount: distinctSourceFilesRead.size,
                    toolCalls: turnToolCallsCount,
                    elapsedSec: (performance.now() - startTime) / 1000
                });
                saveSessionCheckpoint(buildCurrentCheckpointMeta('in_progress', true));

                if (roundNonDuplicateCount === 0) {
                    consecutiveDuplicateRounds++;
                    if (chatSearchBudgetReached && consecutiveDuplicateRounds >= 2) {
                        console.warn('[Chat Search Budget] Model kept calling search after search budget reached; breaking cleanly to final synthesis.');
                        chatHistory.length = preRoundHistoryLen;
                        lastRoundContent = '';
                        break;
                    }
                    if (consecutiveDuplicateRounds === 2) {
                        // Prevent stacking identical duplicate pairs in chatHistory (which causes few-shot repetition lock!)
                        chatHistory.length = preRoundHistoryLen;
                        if (chatHistory.length > 0 && chatHistory[chatHistory.length - 1].role === 'tool') {
                            chatHistory[chatHistory.length - 1].content += isSecurityAuditTurn
                                ? '\n[CRITICAL LOOP WARNING: You repeated the exact same blocked call a second time. Pick a DIFFERENT uninspected production source file using read_file right now, or write your final answer immediately.]'
                                : '\n[CRITICAL LOOP WARNING: You repeated a blocked or capped tool call. Stop calling tools immediately and write your complete final response to the user now.]';
                        }
                    } else if (consecutiveDuplicateRounds >= 3) {
                        console.warn('[Tool Loop Breaker] 3 consecutive duplicate tool rounds detected; rolling back duplicate and breaking to synthesis.');
                        chatHistory.length = preRoundHistoryLen;
                        lastRoundContent = '';
                        break;
                    }
                } else {
                    consecutiveDuplicateRounds = 0;
                }

                const toolExecEndTime = performance.now();
                turnToolTimeMs += Math.max(0, toolExecEndTime - toolExecStartTime);

                if (effectiveTurnMode !== 'chat' || isSecurityAuditTurn) {
                    // Show active elaboration badge in Agentic mode while the backend prefill/encodes the tool output into KV cache
                    const activeToolTargetContainer = (reasoningContent && !isReasoningDone) ? reasoningContent : mainContent;
                    let procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                    if (!procBadge) {
                        procBadge = document.createElement('div');
                        procBadge.className = 'tool-activity-block active tool-processing-badge';
                        procBadge.id = 'tool-proc-indicator';
                        activeToolTargetContainer.appendChild(procBadge);
                    }
                    procBadge.innerHTML = `
                        <span class="thinking-spinner">progress_activity</span>
                        <span class="tool-action-label">Encoding tool output &amp; elaborating response</span>
                        <div class="elaboration-dots"><span></span><span></span><span></span></div>
                    `;
                } else if (turnTimelineObj && turnTimelineObj.labelEl && (turnTimelineObj.hasThinking || turnTimelineObj.substantiveToolsCount > 0)) {
                    turnTimelineObj.labelEl.textContent = 'Thinking...';
                }
                messagesContainer.scrollTo({
                    top: messagesContainer.scrollHeight,
                    behavior: 'smooth'
                });

                continue;
            }

            // Mid-Audit Scratchpad / Progress Note Continuation Gate:
            // Prevent stopping after a text-only scratchpad note or announced next step (e.g., 150 tokens with 0 <tool_call> tags after reading only 2 files!)
            if (isSecurityAuditTurn && turnToolCallsCount > 0 && round < maxRounds - 1 && auditMidProgressNudges < 5) {
                const trimmedAuditOut = stripToolCallsFromText(roundContent).trim();
                const announcesNextToolStep = /(?:next,?\s+(?:i\s+will|i['’]ll|let['’]?s|let\s+me)|now\s+(?:let['’]?s|let\s+me|i\s+will|i['’]ll)|let\s+me\s+(?:now\s+)?(?:read|inspect|check|examine|grep|trace|look\s+at|move\s+(?:on\s+)?to|continue|proceed)|i\s+(?:will\s+now|need\s+to|should\s+now|must\s+now)\s+(?:read|inspect|check|examine|grep|trace))/i.test(trimmedAuditOut);
                const hasFinalReportSections = /(?:summary\s+matrix|executive\s+summary|remediation|##\s+\d*\.?\s*(?:findings|vulnerabilit))/i.test(trimmedAuditOut) && /```/.test(trimmedAuditOut);
                const looksLikeMidAuditNote = announcesNextToolStep ||
                                              (trimmedAuditOut.length < 1400 && !hasFinalReportSections) ||
                                              (distinctSourceFilesRead.size < 4 && !hasFinalReportSections);
                if (looksLikeMidAuditNote) {
                    auditMidProgressNudges++;
                    console.log(`[Audit Progress Continuation] Model emitted text-only mid-audit note (${trimmedAuditOut.length} chars, filesRead=${distinctSourceFilesRead.size}, nudge=${auditMidProgressNudges}/5); resuming tool execution...`);
                    if (currentRoundCard) {
                        if (trimmedAuditOut.length > 0) currentRoundCard.setNote(trimmedAuditOut);
                        currentRoundCard.complete('gate', `Progress note (${distinctSourceFilesRead.size} files read) — continuing inspection`, performance.now() - roundStartTime);
                    }
                    mainContent.innerHTML = '';
                    if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
                        currentTurnUIRecord.assistant.rounds.push({
                            round: totalDisplayStep,
                            status: 'gate',
                            title: `Progress note (${distinctSourceFilesRead.size} files read)`,
                            durationMs: performance.now() - roundStartTime,
                            digest: '',
                            thinking: roundReasoning ? roundReasoning.slice(0, 6000) : '',
                            note: trimmedAuditOut,
                            tools: []
                        });
                    }
                    if (trimmedAuditOut.length > 0) {
                        chatHistory.push({
                            role: 'assistant',
                            content: trimmedAuditOut,
                            reasoning_content: roundReasoning || undefined
                        });
                    }
                    chatHistory.push({
                        role: 'user',
                        content:
                            '[Audit Continuation — Tools Active]\n' +
                            'Good progress note, but you did not include a `<tool_call>` tag and the codebase audit is not yet complete. ' +
                            'Emit your next `<tool_call>` (`read_file` or `execute_command`) immediately to continue inspecting all remaining entrypoints, routes, helpers, and callers across the codebase. ' +
                            'Do NOT stop with text-only updates — only write the complete final Markdown report (with Summary Matrix, exact `file#Lstart-Lend` citations, and verbatim code blocks) once all phases and mandatory pre-report `grep` + `read_file` checks are finished.'
                    });
                    saveSessionCheckpoint(buildCurrentCheckpointMeta('in_progress', true));
                    let procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                    if (!procBadge) {
                        procBadge = document.createElement('div');
                        procBadge.className = 'tool-activity-block active tool-processing-badge';
                        procBadge.id = 'tool-proc-indicator';
                        mainContent.appendChild(procBadge);
                    }
                    procBadge.innerHTML = `
                        <span class="thinking-spinner">progress_activity</span>
                        <span class="tool-action-label">Continuing codebase security audit (${distinctSourceFilesRead.size} source files inspected)...</span>
                        <div class="elaboration-dots"><span></span><span></span><span></span></div>
                    `;
                    messagesContainer.scrollTo({ top: messagesContainer.scrollHeight, behavior: 'smooth' });
                    continue;
                }
            }

            // Universal Round-1 Unfulfilled Tool-Action Promise Gate (Chat & Agentic modes, Thinking ON or OFF):
            // If the model announces "Let me check your repo!" / "I'll take a look right now!" with 0 <tool_call> tags,
            // intercept before saving to chatHistory and immediately trigger the actual <tool_call>!
            if (allowClientToolExecThisRound && validToolCalls.length === 0 && turnToolCallsCount === 0 &&
                !unfulfilledToolPromiseRetried && round < maxRounds) {
                const strippedPromise = stripToolCallsFromText(roundContent).replace(/\[\[minnie:[a-z_]+\]\]/gi, '').trim();
                const promisesToolAction =
                    strippedPromise.length > 0 && strippedPromise.length < 380 &&
                    !strippedPromise.includes('```') &&
                    !/^\s*[-*]\s+/m.test(strippedPromise) &&
                    /(?:let\s+me\s+|let['’]?s\s+fix\s+that[\s\S]{0,60}?(?:going\s+to\s+|open\b|check\b)\s*|i['’]?ll\s+(?:go\s+ahead\s+and\s+)?|i\s+will\s+(?:go\s+ahead\s+and\s+)?|i\s+am\s+(?:actually\s+)?going\s+to\s+|going\s+to\s+|allow\s+me\s+to\s+)(?:actually\s+)?(?:go\s+)?(?:take\s+a\s+(?:quick\s+)?(?:look|peek)|check(?:\s+out)?|open|fetch|search|look\s+(?:at|into|up)|inspect|read|examine)\b/i.test(strippedPromise);

                if (promisesToolAction) {
                    unfulfilledToolPromiseRetried = true;
                    // Find any explicit http(s) URL in current prompt or recent user messages to anchor fetch_url
                    let recentUrlHint = '';
                    const urlRx = /https?:\/\/[^\s<>"')`]+/i;
                    const curUrlMatch = String(text || '').match(urlRx);
                    if (curUrlMatch) {
                        recentUrlHint = curUrlMatch[0].replace(/[.,;!?]+$/, '');
                    } else {
                        for (let hi = chatHistory.length - 1; hi >= Math.max(0, chatHistory.length - 12); hi--) {
                            if (chatHistory[hi] && chatHistory[hi].role === 'user' && typeof chatHistory[hi].content === 'string') {
                                const hm = chatHistory[hi].content.match(urlRx);
                                if (hm) {
                                    recentUrlHint = hm[0].replace(/[.,;!?]+$/, '');
                                    break;
                                }
                            }
                        }
                    }
                    console.log('[Unfulfilled Tool-Promise Gate] Model promised tool action without emitting <tool_call>; forcing immediate tool invocation...', { recentUrlHint });
                    if (currentRoundCard) currentRoundCard.card.remove();
                    totalDisplayStep = Math.max(0, totalDisplayStep - 1);
                    mainContent.innerHTML = '';

                    chatHistory.push({
                        role: 'assistant',
                        content: roundContent,
                        reasoning_content: roundReasoning || undefined
                    });
                    const toolHint = recentUrlHint
                        ? `invoke \`fetch_url\` on \`${recentUrlHint}\` right now using a \`<tool_call>\` XML block`
                        : `emit the actual \`<tool_call>\` XML block (\`fetch_url\`, \`web_search\`, or \`read_file\`) right now`;
                    chatHistory.push({
                        role: 'user',
                        content: `[System Tool Reminder: You just replied "${strippedPromise.slice(0, 120)}" without emitting any <tool_call> tag! Do NOT reply with another promise — ${toolHint}: <tool_call>{"name": "${recentUrlHint ? 'fetch_url' : 'web_search'}", "arguments": ${recentUrlHint ? JSON.stringify({ url: recentUrlHint }) : '{"query": "..."}'}} </tool_call>]`
                    });

                    let procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                    if (!procBadge) {
                        procBadge = document.createElement('div');
                        procBadge.className = 'tool-activity-block active tool-processing-badge';
                        procBadge.id = 'tool-proc-indicator';
                        mainContent.appendChild(procBadge);
                    }
                    procBadge.innerHTML = `
                        <span class="thinking-spinner">progress_activity</span>
                        <span class="tool-action-label">Fetching &amp; inspecting requested resource...</span>
                        <div class="elaboration-dots"><span></span><span></span><span></span></div>
                    `;
                    messagesContainer.scrollTo({ top: messagesContainer.scrollHeight, behavior: 'smooth' });
                    continue;
                }
            }

            // If the model in synthesis generated an unfulfilled preamble after tool/search execution:
            const isUnfulfilledPreamble = !(zdbSettings && zdbSettings.enabled) && !turnZdbMetadata && (
                (turnRetrievedDocs.length > 0 || turnExecutedSearch || turnToolCallsCount > 0) &&
                roundContent.trim().length < 220 &&
                /(?:found it|got it|let me|i'll|i will|going to|one moment|allow me to)\s+(?:fetch|search|check|look|find|get|analyze|inspect|examine|review|audit|read|explore|investigate|assess|dive)\b/i.test(roundContent)
            );

            if (isUnfulfilledPreamble && round < maxRounds - 1) {
                console.log('[Agentic Auto-Continuation] Model generated incomplete preamble or truncated header; prompting completion...');
                chatHistory.push({
                    role: 'assistant',
                    content: roundContent
                });
                const continuationPrompt = (turnRetrievedDocs.length > 0 || turnExecutedSearch)
                    ? 'Please provide the answer directly based on the search results above.'
                    : 'Please provide the complete answer to my question.';
                chatHistory.push({
                    role: 'user',
                    content: continuationPrompt
                });
                let procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                if (!procBadge) {
                    procBadge = document.createElement('div');
                    procBadge.className = 'tool-activity-block active tool-processing-badge';
                    procBadge.id = 'tool-proc-indicator';
                    mainContent.appendChild(procBadge);
                }
                procBadge.innerHTML = `
                    <span class="thinking-spinner">progress_activity</span>
                    <span class="tool-action-label">Synthesizing full answer from results</span>
                    <div class="elaboration-dots"><span></span><span></span><span></span></div>
                `;
                messagesContainer.scrollTo({
                    top: messagesContainer.scrollHeight,
                    behavior: 'smooth'
                });
                continue;
            }

            // Recovery when a <tool_call> (or short preamble before a tool call) was cut off mid-stream by physical KV context limit (finish_reason === 'length')
            if (allowClientToolExecThisRound && roundFinishReason === 'length' && validToolCalls.length === 0 && round < maxRounds - 1 &&
                (/<\s*tool_call\b/i.test(rawRoundContent) || stripToolCallsFromText(roundContent).trim().length < 150))
            {
                console.warn('[Agentic Context Recovery] Tool call or preamble hit physical KV limit mid-stream; compacting context and continuing...');
                const cleanPartial = stripToolCallsFromText(roundContent);
                if (currentRoundCard) {
                    if (cleanPartial.trim().length > 0) currentRoundCard.setNote(cleanPartial);
                    currentRoundCard.complete('gate', 'Context window limit reached — compacting & continuing', performance.now() - roundStartTime);
                }
                mainContent.innerHTML = '';
                if (cleanPartial.trim().length > 0) {
                    chatHistory.push({
                        role: 'assistant',
                        content: cleanPartial,
                        reasoning_content: roundReasoning || undefined
                    });
                }
                chatHistory.push({
                    role: 'user',
                    content: '[Context Window Limit Reached Mid-Step] Your previous tool call or output hit the physical KV cache limit and was cut off before completing. Older history will now be compacted automatically — please re-issue your tool call concisely, or if your verification is complete, write your final report directly as chat Markdown (never wrap the report inside write_file or <tool_call>).'
                });
                saveSessionCheckpoint(buildCurrentCheckpointMeta('in_progress', true));
                let procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                if (!procBadge) {
                    procBadge = document.createElement('div');
                    procBadge.className = 'tool-activity-block active tool-processing-badge';
                    procBadge.id = 'tool-proc-indicator';
                    mainContent.appendChild(procBadge);
                }
                procBadge.innerHTML = `
                    <span class="thinking-spinner">progress_activity</span>
                    <span class="tool-action-label">Compacting KV context &amp; resuming step...</span>
                    <div class="elaboration-dots"><span></span><span></span><span></span></div>
                `;
                messagesContainer.scrollTo({ top: messagesContainer.scrollHeight, behavior: 'smooth' });
                continue;
            }

            // Mandatory Pre-Report Caller-Trace & Verbatim Re-Read Gate (when model stops tool calls early before running caller grep + targeted line re-reads)
            const didRecentCallerGrep = (round - lastCallerGrepRound) <= 8;
            const didRecentTargetedReRead = (round - lastTargetedReReadRound) <= 6;
            if (isSecurityAuditTurn && !preReportAuditGateDone && turnToolCallsCount > 0 &&
                roundContent.trim().length > 150 && (!didRecentCallerGrep || !didRecentTargetedReRead))
            {
                preReportAuditGateDone = true;
                turnExecutedToolRounds.clear();
                console.log(`[Pre-Report Audit Gate] Triggering mandatory caller-trace grep & verbatim start_line..end_line re-read pass (recentGrep=${didRecentCallerGrep}, recentReRead=${didRecentTargetedReRead})...`);
                const condensedGateDraft = roundContent.length > 2400
                    ? (roundContent.slice(0, 1200) + '\n[... Draft condensed pending mandatory caller-trace & verbatim re-read ...]\n' + roundContent.slice(-800))
                    : roundContent;
                if (currentRoundCard) {
                    currentRoundCard.setNote(condensedGateDraft);
                    currentRoundCard.complete('gate', 'Pre-Report Verification Gate (caller grep + verbatim re-read)', performance.now() - roundStartTime);
                }
                if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
                    currentTurnUIRecord.assistant.rounds.push({
                        round: totalDisplayStep,
                        status: 'gate',
                        title: 'Pre-Report Verification Gate (caller grep + verbatim re-read)',
                        durationMs: performance.now() - roundStartTime,
                        digest: '',
                        thinking: roundReasoning ? roundReasoning.slice(0, 6000) : '',
                        note: condensedGateDraft,
                        tools: []
                    });
                }
                chatHistory.push({
                    role: 'assistant',
                    content: condensedGateDraft,
                    reasoning_content: roundReasoning || undefined
                });
                chatHistory.push({
                    role: 'user',
                    content:
                        '[Mandatory Pre-Report Verification Step — Tools Active]\n' +
                        'Before finalizing this report, execute BOTH mandatory verification checks using your tools right now:\n' +
                        '1. Mandatory Caller-Trace Rule: Before reporting any bug in a utility or service method (like `isSafeUri` or `PolicyService.evaluate`), run `grep -rn` across production source directories (`src/`, `web/`, `src/main/`, etc.) via `execute_command` to list every caller. If 0 production callers exist, drop it as dead code (never invent headers like `X-Forwarded-Target`). If multiple callers exist, call `read_file` on EVERY production caller to check whether any caller passes unvalidated or unverified input!\n' +
                        '2. Mandatory Pre-Report Re-Read (Defeats Compaction Pseudo-Code): Right before writing the final report (after compaction), call `read_file` one last time on the exact `start_line`..`end_line` of EACH surviving finding and copy-paste the code verbatim — never reconstruct code blocks, method names (like `initialize()`), or statements (like `input.put("path", ...)`) from memory!\n' +
                        'After running those `grep` and `read_file` checks, output your complete, verified final security report.'
                });
                if (round + 16 > maxRounds) {
                    maxRounds = round + 16;
                }
                saveSessionCheckpoint(buildCurrentCheckpointMeta('in_progress', true));
                mainContent.innerHTML = '';
                const gateBadge = document.createElement('div');
                gateBadge.className = 'tool-activity-block active tool-processing-badge';
                gateBadge.id = 'tool-proc-indicator';
                gateBadge.innerHTML = `
                    <span class="thinking-spinner">progress_activity</span>
                    <span class="tool-action-label">🔍 Running mandatory caller-trace (grep) &amp; verbatim code re-read...</span>
                    <div class="elaboration-dots"><span></span><span></span><span></span></div>
                `;
                mainContent.appendChild(gateBadge);
                messagesContainer.scrollTo({ top: messagesContainer.scrollHeight, behavior: 'smooth' });
                continue;
            }

            if ((!roundContent || roundContent.trim().length === 0) && turnToolCallsCount === 0 && !emptyReplyRetried && round < maxRounds) {
                emptyReplyRetried = true;
                console.warn('[Empty Reply Guard] Model returned 0 visible characters on round', round, '— retrying cleanly...');
                if (currentRoundCard) currentRoundCard.card.remove();
                totalDisplayStep = Math.max(0, totalDisplayStep - 1);
                mainContent.innerHTML = '';
                continue;
            }

            if (turnFallbackMinnieExpr && roundContent && roundContent.trim().length > 0 &&
                window.MinnieAvatar && window.MinnieAvatar.extractInlineExpressions(roundContent).length === 0) {
                roundContent = `[[minnie:${turnFallbackMinnieExpr}]] ` + roundContent.trimStart();
                lastRoundContent = roundContent;
                renderMarkdownContent(roundContent, mainContent);
            }

            chatHistory.push({
                role: 'assistant',
                content: roundContent,
                reasoning_content: roundReasoning || undefined
            });

            // --- Turn Media & Preview Detection ---
            let turnMediaDoc = null;
            const isWebEnabled = webRetrievalEnabled ? webRetrievalEnabled.checked : true;
            const canPlayMedia = (agenticSettings.fastMediaSearch !== false) && (agenticSettings.tools['youtube_search'] !== false) && isWebEnabled;

            if (canPlayMedia) {
                // 1. Check all turnRetrievedDocs from this turn
                for (let i = turnRetrievedDocs.length - 1; i >= 0; i--) {
                    const d = turnRetrievedDocs[i];
                    if (!d) continue;
                    if (d.html && (d.html.includes('youtube-nocookie.com/embed') || d.html.includes('youtube.com/iframe_api') || d.html.includes('<video') || d.html.includes('<audio'))) {
                        turnMediaDoc = d;
                        break;
                    }
                    if (d.url && (d.url.includes('watch?v=') || d.url.includes('youtu.be') || d.url.includes('youtube.com/embed'))) {
                        const m = d.url.match(/(?:watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
                        if (m) {
                            turnMediaDoc = {
                                id: 'yt_' + m[1],
                                url: `https://www.youtube.com/watch?v=${m[1]}`,
                                title: d.title || 'YouTube Video',
                                html: createYouTubePlayerHtml(m[1], d.title || 'YouTube Video'),
                                snippet: 'Interactive YouTube Player'
                            };
                            addRetrievedDocument(turnMediaDoc);
                            break;
                        }
                    }
                }

                // 2. If not found in turnRetrievedDocs, check tool outputs ONLY from THIS turn (in reverse order)
                if (!turnMediaDoc) {
                    const currentTurnToolOutputs = chatHistory.slice(turnHistoryStartIndex).filter(m => m.role === 'tool');
                    for (let i = currentTurnToolOutputs.length - 1; i >= 0; i--) {
                        const content = currentTurnToolOutputs[i].content || '';
                        const ytMatch = content.match(/(?:https?:\/\/)?(?:www\.)?(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
                        if (ytMatch) {
                            const videoId = ytMatch[1];
                            const ytHtml = createYouTubePlayerHtml(videoId, 'YouTube Video');
                            turnMediaDoc = {
                                id: 'yt_' + videoId,
                                url: `https://www.youtube.com/watch?v=${videoId}`,
                                title: 'YouTube Video',
                                html: ytHtml,
                                snippet: 'Interactive YouTube Player'
                            };
                            addRetrievedDocument(turnMediaDoc);
                            break;
                        }
                    }
                }

                // 3. If not found in tool outputs, check the assistant response (roundContent)
                if (!turnMediaDoc) {
                    const ytMatch = roundContent.match(/(?:https?:\/\/)?(?:www\.)?(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})/i);
                    if (ytMatch) {
                        const videoId = ytMatch[1];
                        const ytHtml = createYouTubePlayerHtml(videoId, 'YouTube Video');
                        turnMediaDoc = {
                            id: 'yt_' + videoId,
                            url: `https://www.youtube.com/watch?v=${videoId}`,
                            title: 'YouTube Video',
                            html: ytHtml,
                            snippet: 'Interactive YouTube Player'
                        };
                        addRetrievedDocument(turnMediaDoc);
                    }
                }
            }

            // 4. Check if turn generated an explicit HTML code block or web app (skip during security audits; defer if finish_reason === 'length' until Seamless Auto-Continuation completes!)
            const turnHtml = (isSecurityAuditTurn || roundFinishReason === 'length') ? null : getTurnHtmlCode(assistantMsgDiv, roundContent);

            if (turnMediaDoc && turnMediaDoc.html) {
                loadHtmlIntoPreview(turnMediaDoc.html, true);
            } else if (turnHtml && turnHtml.trim().length > 0 && shouldAllowMarkdownPreviewOverride(turnHtml)) {
                const is3dTurn = is3DContent(turnHtml);
                if (is3dTurn) window.lastUserPromptWas3D = true;
                loadHtmlIntoPreview(turnHtml, is3dTurn || Boolean(window.lastUserPromptWas3D));
            }

            lastRoundContent = stripToolCallsFromText(roundContent, roundFinishReason === 'length');
            lastFinishReason = roundFinishReason;
            if (currentRoundCard) {
                const finalCardTitle = (turnToolCallsCount > 0 || totalDisplayStep > 1)
                    ? 'Synthesized final response'
                    : (roundReasoning ? 'Thought process' : 'Response ready');
                currentRoundCard.complete('done', finalCardTitle, performance.now() - roundStartTime);
                if (!roundReasoning && turnToolCallsCount === 0 && totalDisplayStep === 1) {
                    // Pure 1-step non-thinking chat response: keep timeline hidden cleanly
                    turnTimelineObj.details.style.display = 'none';
                } else if (!turnTimelineObj.isChatUi) {
                    currentRoundCard.card.open = false;
                }
            }
            if (currentTurnUIRecord && currentTurnUIRecord.assistant && (roundReasoning || turnToolCallsCount > 0 || totalDisplayStep > 1)) {
                currentTurnUIRecord.assistant.rounds.push({
                    round: totalDisplayStep,
                    status: 'done',
                    title: (turnToolCallsCount > 0 || totalDisplayStep > 1) ? 'Synthesized final response' : 'Thought process',
                    durationMs: performance.now() - roundStartTime,
                    digest: '',
                    thinking: roundReasoning ? roundReasoning.slice(0, 8000) : '',
                    note: '',
                    tools: []
                });
            }
            break;
        }

        let ranPostRoundSynthesis = false;
        const roundEndedAtLength = (lastFinishReason === 'length');

        if ((!lastRoundContent || lastRoundContent.trim().length === 0) && turnToolCallsCount > 0) {
            ranPostRoundSynthesis = true;
            console.log('[Turn Synthesis Guard] Formulating final answer for user...');
            try {
                while (chatHistory.length > 0 && chatHistory[chatHistory.length - 1].role === 'assistant' && (!chatHistory[chatHistory.length - 1].content || chatHistory[chatHistory.length - 1].content.trim().length === 0)) {
                    chatHistory.pop();
                }
                const tempSynthIdx = chatHistory.length;
                chatHistory.push({
                    role: 'user',
                    content: 'Please provide your clear, user-facing final answer based on the tool results above. Do NOT call any more tools, do NOT output <tool_call> tags, and NEVER output internal R1/R30 ledger bullets or "[... characters truncated]" markers.'
                });
                const finalMessages = buildOptimizedMessagesPayload().filter(m => {
                    const c = (m && typeof m.content === 'string') ? m.content : '';
                    return !c.startsWith('[Session Fact Ledger');
                });
                chatHistory.splice(tempSynthIdx, 1);
                const finalPayload = {
                    model: currentModelId || "deepseek-v4-flash",
                    llm_provider: currentLlmProvider || "local",
                    messages: finalMessages,
                    max_tokens: turnMaxTokens,
                    temperature: turnTemperature,
                    repetition_penalty: parseFloat(repPenaltySlider ? repPenaltySlider.value : 1.00),
                    stream: true,
                    enable_thinking: false,
                    thinking: {
                        type: "disabled",
                        budget_tokens: 0
                    },
                    max_thinking_tokens: 0,
                    reasoning_effort: "none",
                    enable_spec: speculativeSettings.enableMtp,
                    enable_mtp: speculativeSettings.enableMtp,
                    mtp: speculativeSettings.enableMtp,
                    mtp_k: speculativeSettings.mtpK,
                    enable_tree_mtp: speculativeSettings.enableMtp && speculativeSettings.enableTreeMtp,
                    tree_mtp: speculativeSettings.enableMtp && speculativeSettings.enableTreeMtp,
                    tree_nodes: speculativeSettings.treeNodes,
                    tools: [],
                    mode: effectiveTurnMode,
                    operational_mode: effectiveTurnMode,
                    intent_gating: (effectiveTurnMode === 'chat'),
                    synthesis_only: true,
                    client_tool_execution: true
                };
                const synthRes = await fetch(apiUrl, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
                    body: pythonJsonDumps(finalPayload),
                    signal: currentAbortController.signal
                });
                if (synthRes.ok) {
                    const synthReader = synthRes.body.getReader();
                    const synthDecoder = new TextDecoder('utf-8');
                    let synthBuf = '';
                    let synthRawContent = '';
                    let synthReasoning = '';
                    lastFinishReason = 'stop';
                    while (true) {
                        const { done, value } = await synthReader.read();
                        if (done) break;
                        synthBuf += synthDecoder.decode(value, { stream: true });
                        const sLines = synthBuf.split('\n');
                        synthBuf = sLines.pop();
                        for (const sl of sLines) {
                            if (sl.startsWith('data: ')) {
                                const dStr = sl.slice(6);
                                if (dStr === '[DONE]') break;
                                try {
                                    const dJson = JSON.parse(dStr);
                                    if (dJson.kv_cache && typeof renderKvCacheStatusUI === 'function') {
                                        renderKvCacheStatusUI(dJson.kv_cache);
                                    }
                                    if (dJson.usage) {
                                        accumulateUsageStats(dJson.usage);
                                    }
                                    if (dJson.choices && dJson.choices.length > 0) {
                                        if (dJson.choices[0].finish_reason) {
                                            lastFinishReason = dJson.choices[0].finish_reason;
                                        }
                                        const cDelta = dJson.choices[0].delta || {};
                                        if (cDelta.reasoning_content !== undefined) {
                                            const procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                                            if (procBadge) procBadge.remove();
                                            synthReasoning += cDelta.reasoning_content;
                                            if (reasoningContent) {
                                                reasoningContent.innerHTML = marked.parse(stripToolCallsFromText(synthReasoning));
                                            }
                                        }
                                        if (cDelta.content !== undefined) {
                                            const procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                                            if (procBadge) procBadge.remove();
                                            synthRawContent += cDelta.content;
                                            const part = partitionContentAndThinking(synthRawContent);
                                            const cleanSynth = stripToolCallsFromText(part.content);
                                            lastRoundContent = cleanSynth;
                                            if (cleanSynth.length > 0) {
                                                const nearBottom = (messagesContainer.scrollHeight - messagesContainer.scrollTop - messagesContainer.clientHeight) < 280;
                                                renderMarkdownContent(cleanSynth, mainContent);
                                                if (nearBottom) {
                                                    messagesContainer.scrollTop = messagesContainer.scrollHeight;
                                                }
                                            }
                                        }
                                    }
                                } catch (_) {}
                            }
                        }
                    }
                    if (reasoningBlock) {
                        isReasoningDone = true;
                        reasoningBlock.open = false;
                        const summary = reasoningBlock.querySelector('summary');
                        if (summary) summary.innerHTML = 'Thought process';
                    }
                    if (lastFinishReason === 'stop' && /<\s*tool_call\b/i.test(synthRawContent) && lastRoundContent && lastRoundContent.trim().length > 100) {
                        lastFinishReason = 'length';
                    }
                }

                // Fallback Pass: If synthesis still yielded 0 visible chars (e.g. stripped <tool_call> lock or empty stream),
                // flatten this turn's gathered tool outputs into plain user context (0 <tool_call> turns) so natural prose is 100% guaranteed!
                if ((!lastRoundContent || lastRoundContent.trim().length === 0) && !currentAbortController.signal.aborted) {
                    console.warn('[Turn Synthesis Guard] First synthesis returned empty; running tool-free flattened synthesis fallback...');
                    const gatheredSnippets = [];
                    for (let gi = turnHistoryStartIndex + 1; gi < chatHistory.length; gi++) {
                        const gm = chatHistory[gi];
                        if (gm && gm.role === 'tool' && typeof gm.content === 'string' && gm.content.trim().length > 0 &&
                            !gm.content.startsWith('Minnie avatar is now expressing ') &&
                            !gm.content.startsWith('[Duplicate Tool Call Skipped') &&
                            !gm.content.startsWith('[Search Limit Reached')) {
                            gatheredSnippets.push(gm.content.slice(0, 2600));
                        }
                    }
                    const baseMsgs = buildOptimizedMessagesPayload().filter((m, idx, arr) => {
                        // Strip intermediate tool_calls / tool messages from the tail of the current turn
                        if (m.role === 'tool' || m.role === 'function') return false;
                        if (m.role === 'assistant' && m.tool_calls && (!m.content || !m.content.trim())) return false;
                        return true;
                    });
                    const notesBlock = gatheredSnippets.length > 0
                        ? `\n\n[Collected Search & Tool Results for Your Answer:\n${gatheredSnippets.slice(-5).join('\n---\n')}\n]\n\nUsing the information above and your knowledge, write your complete, helpful response directly to the user now.`
                        : `\n\nPlease write your complete, helpful response directly to the user now.`;
                    if (baseMsgs.length > 0 && baseMsgs[baseMsgs.length - 1].role === 'user') {
                        baseMsgs[baseMsgs.length - 1] = {
                            role: 'user',
                            content: (baseMsgs[baseMsgs.length - 1].content || '') + notesBlock
                        };
                    } else {
                        baseMsgs.push({ role: 'user', content: notesBlock.trim() });
                    }
                    const flatPayload = Object.assign({}, finalPayload, {
                        messages: baseMsgs,
                        temperature: Math.max(0.4, turnTemperature || 0.7)
                    });
                    const flatRes = await fetch(apiUrl, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
                        body: pythonJsonDumps(flatPayload),
                        signal: currentAbortController.signal
                    });
                    if (flatRes.ok) {
                        const fReader = flatRes.body.getReader();
                        const fDec = new TextDecoder('utf-8');
                        let fBuf = '', fRaw = '';
                        while (true) {
                            const { done, value } = await fReader.read();
                            if (done) break;
                            fBuf += fDec.decode(value, { stream: true });
                            const fLines = fBuf.split('\n');
                            fBuf = fLines.pop();
                            for (const fl of fLines) {
                                if (!fl.startsWith('data: ')) continue;
                                const dStr = fl.slice(6);
                                if (dStr === '[DONE]') break;
                                try {
                                    const dJson = JSON.parse(dStr);
                                    if (dJson.usage) {
                                        accumulateUsageStats(dJson.usage);
                                    }
                                    const cDelta = dJson.choices && dJson.choices[0] && dJson.choices[0].delta;
                                    if (cDelta && cDelta.content !== undefined) {
                                        const procBadge = assistantMsgDiv.querySelector('#tool-proc-indicator');
                                        if (procBadge) procBadge.remove();
                                        fRaw += cDelta.content;
                                        const part = partitionContentAndThinking(fRaw);
                                        const cleanF = stripToolCallsFromText(part.content);
                                        if (cleanF.length > 0) {
                                            const nearBottom = (messagesContainer.scrollHeight - messagesContainer.scrollTop - messagesContainer.clientHeight) < 280;
                                            lastRoundContent = cleanF;
                                            renderMarkdownContent(cleanF, mainContent);
                                            if (nearBottom) {
                                                messagesContainer.scrollTop = messagesContainer.scrollHeight;
                                            }
                                        }
                                    }
                                } catch (_) {}
                            }
                        }
                    }
                }

                if (lastRoundContent && lastRoundContent.trim().length > 0) {
                    if (turnFallbackMinnieExpr && window.MinnieAvatar &&
                        window.MinnieAvatar.extractInlineExpressions(lastRoundContent).length === 0) {
                        lastRoundContent = `[[minnie:${turnFallbackMinnieExpr}]] ` + lastRoundContent.trimStart();
                        renderMarkdownContent(lastRoundContent, mainContent);
                    }
                    chatHistory.push({ role: 'assistant', content: lastRoundContent });
                }
            } catch (synthErr) {
                console.warn('[Turn Synthesis Guard] Synthesis request failed:', synthErr);
            }
        }

        // Seamless Context-Limit Auto-Continuation:
        // When a comprehensive report or HTML/3D app hits 100% physical KV cache (finish_reason === 'length'),
        // prune older intermediate history on the server and continue directly from the exact token boundary via native assistant-prefix completion!
        let contAttempt = 0;
        const useNativeAssistantPrefix = (!currentLlmProvider || currentLlmProvider === 'local');
        while (lastFinishReason === 'length' && lastRoundContent && lastRoundContent.trim().length > 0 && contAttempt < 4 && !currentAbortController.signal.aborted) {
            contAttempt++;
            console.log(`[Context Auto-Continuation] KV limit reached (pass ${contAttempt}/4, prefixMode=${useNativeAssistantPrefix}); pruning old history and continuing response seamlessly...`);
            try {
                let contMessages;
                if (useNativeAssistantPrefix && chatHistory.length > 0 && chatHistory[chatHistory.length - 1].role === 'assistant') {
                    chatHistory[chatHistory.length - 1].content = lastRoundContent;
                    chatHistory[chatHistory.length - 1].prefix = true;
                    contMessages = buildOptimizedMessagesPayload();
                    delete chatHistory[chatHistory.length - 1].prefix;
                } else {
                    const tempUserIdx = chatHistory.length;
                    chatHistory.push({
                        role: 'user',
                        content: 'Continue writing your response directly from the exact character where you stopped above. Do NOT open or close a new ``` code fence if one is already open, do NOT repeat previous text, and do NOT invoke any tools.'
                    });
                    contMessages = buildOptimizedMessagesPayload();
                    chatHistory.splice(tempUserIdx, 1);
                }

                const contPayload = {
                    model: currentModelId || "deepseek-v4-flash",
                    llm_provider: currentLlmProvider || "local",
                    messages: contMessages,
                    max_tokens: turnMaxTokens,
                    temperature: turnTemperature,
                    repetition_penalty: parseFloat(repPenaltySlider ? repPenaltySlider.value : 1.00),
                    stream: true,
                    enable_thinking: false,
                    thinking: { type: "disabled", budget_tokens: 0 },
                    max_thinking_tokens: 0,
                    reasoning_effort: "none",
                    enable_spec: speculativeSettings.enableMtp,
                    enable_mtp: speculativeSettings.enableMtp,
                    mtp: speculativeSettings.enableMtp,
                    mtp_k: speculativeSettings.mtpK,
                    enable_tree_mtp: speculativeSettings.enableMtp && speculativeSettings.enableTreeMtp,
                    tree_mtp: speculativeSettings.enableMtp && speculativeSettings.enableTreeMtp,
                    tree_nodes: speculativeSettings.treeNodes,
                    tools: [],
                    mode: effectiveTurnMode,
                    operational_mode: effectiveTurnMode,
                    intent_gating: (effectiveTurnMode === 'chat'),
                    synthesis_only: true,
                    client_tool_execution: true
                };
                let contStatusBadge = assistantMsgDiv.querySelector('#cont-proc-indicator');
                if (!contStatusBadge) {
                    contStatusBadge = document.createElement('div');
                    contStatusBadge.className = 'tool-activity-block active tool-processing-badge';
                    contStatusBadge.id = 'cont-proc-indicator';
                    contStatusBadge.innerHTML = `
                        <span class="thinking-spinner">progress_activity</span>
                        <span class="tool-action-label">Context compacted — continuing generation seamlessly (pass ${contAttempt})...</span>
                        <div class="elaboration-dots"><span></span><span></span><span></span></div>
                    `;
                    mainContent.appendChild(contStatusBadge);
                    messagesContainer.scrollTop = messagesContainer.scrollHeight;
                }

                const contRes = await fetch(apiUrl, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
                    body: pythonJsonDumps(contPayload),
                    signal: currentAbortController.signal
                });
                if (!contRes.ok) {
                    if (contStatusBadge) contStatusBadge.remove();
                    break;
                }

                const contReader = contRes.body.getReader();
                const contDecoder = new TextDecoder('utf-8');
                let contBuf = '';
                let contRawChunk = '';
                const prefixBeforeCont = lastRoundContent;
                const prefixInOpenFence = ((prefixBeforeCont.match(/```/g) || []).length % 2) === 1;
                lastFinishReason = 'stop';
                let contAutoFollowScroll = true;

                while (true) {
                    const { done, value } = await contReader.read();
                    if (done) break;
                    contBuf += contDecoder.decode(value, { stream: true });
                    const cLines = contBuf.split('\n');
                    contBuf = cLines.pop();
                    for (const cl of cLines) {
                        if (cl.startsWith('data: ')) {
                            const dStr = cl.slice(6);
                            if (dStr === '[DONE]') break;
                            try {
                                const dJson = JSON.parse(dStr);
                                if (dJson.kv_cache && typeof renderKvCacheStatusUI === 'function') {
                                    renderKvCacheStatusUI(dJson.kv_cache);
                                }
                                if (dJson.choices && dJson.choices.length > 0) {
                                    if (dJson.choices[0].finish_reason) {
                                        lastFinishReason = dJson.choices[0].finish_reason;
                                    }
                                    const cDelta = dJson.choices[0].delta || {};
                                    if (cDelta.content !== undefined) {
                                        contRawChunk += cDelta.content;
                                        const part = partitionContentAndThinking(contRawChunk);
                                        let cleanChunk = stripToolCallsFromText(part.content, true);
                                        // Guard against non-prefix providers opening a duplicate ``` fence while already inside an open ```html block
                                        if (prefixInOpenFence) {
                                            cleanChunk = cleanChunk.replace(/^\s*```[a-zA-Z0-9_-]*\r?\n/, '');
                                        }
                                        if (cleanChunk.length > 0) {
                                            // Measure scroll proximity BEFORE renderMarkdownContent replaces mainContent.innerHTML
                                            const distFromBottom = messagesContainer.scrollHeight - messagesContainer.scrollTop - messagesContainer.clientHeight;
                                            contAutoFollowScroll = (distFromBottom < 320);
                                            lastRoundContent = prefixBeforeCont + cleanChunk;
                                            renderMarkdownContent(lastRoundContent, mainContent);
                                            if (contAutoFollowScroll) {
                                                messagesContainer.scrollTop = messagesContainer.scrollHeight;
                                            }
                                        }
                                    }
                                }
                            } catch (_) {}
                        }
                    }
                }
                const leftoverBadge = assistantMsgDiv.querySelector('#cont-proc-indicator');
                if (leftoverBadge) leftoverBadge.remove();
                if (chatHistory.length > 0 && chatHistory[chatHistory.length - 1].role === 'assistant') {
                    chatHistory[chatHistory.length - 1].content = lastRoundContent;
                }
            } catch (contErr) {
                console.warn('[Context Auto-Continuation] Continuation failed:', contErr);
                break;
            }
        }

        // Refresh Live HTML / 3D Preview Panel once Seamless Auto-Continuation (or Synthesis Guard) finishes assembling the complete document!
        if (!isSecurityAuditTurn && lastRoundContent && lastRoundContent.trim().length > 0 && (contAttempt > 0 || ranPostRoundSynthesis || roundEndedAtLength)) {
            const completedTurnHtml = getTurnHtmlCode(assistantMsgDiv, lastRoundContent);
            if (completedTurnHtml && completedTurnHtml.trim().length > 0 && shouldAllowMarkdownPreviewOverride(completedTurnHtml)) {
                const is3dTurn = is3DContent(completedTurnHtml);
                if (is3dTurn) window.lastUserPromptWas3D = true;
                loadHtmlIntoPreview(completedTurnHtml, is3dTurn || Boolean(window.lastUserPromptWas3D));
            }
        }

        // Deterministic Security Audit Citation & Snippet Verifier (Pre-Output Gate)
        if (!isSecurityAuditTurn || turnToolCallsCount === 0 || !lastRoundContent || lastRoundContent.trim().length < 150 || currentAbortController.signal.aborted) {
            break;
        }
        try {
            const verifyRes = await fetch(`${getApiBase()}/api/audit/verify`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    markdown: lastRoundContent,
                    authorized_paths: agenticSettings.authorizedPaths || []
                }),
                signal: currentAbortController.signal
            });
            if (!verifyRes.ok) break;
            const verifyData = await verifyRes.json();
            if (!verifyData.skipped_no_local_repo && (verifyData.checked_citations || 0) === 0) {
                verifyData.ok = false;
                verifyData.errors = [
                    'Draft report contains 0 verifiable file/line citations (e.g. `path/to/File.ext#Lstart-Lend`) or verbatim code quotes. Use `read_file` on the relevant source files and write the complete security report with exact `file#Lstart-Lend` citations and verbatim fenced code blocks.'
                ];
            }
            if (verifyData.ok || verifyData.skipped_no_local_repo || !Array.isArray(verifyData.errors) || verifyData.errors.length === 0) {
                if (verifyData.checked_citations > 0) {
                    console.log(`[Audit Verifier] Passed! Verified ${verifyData.checked_citations} citation(s) and ${verifyData.checked_snippets || 0} code quote(s) — 0 errors.`);
                }
                break;
            }
            if (auditVerifyAttempt >= maxAuditVerifyRetries) {
                console.warn(`[Audit Verifier] Max self-correction retries (${maxAuditVerifyRetries}) reached with ${verifyData.errors.length} remaining warning(s).`, verifyData.errors);
                break;
            }

            console.warn(`[Audit Verifier] Caught ${verifyData.errors.length} citation/snippet mismatch(es) (pass ${auditVerifyAttempt + 1}/${maxAuditVerifyRetries}); triggering corrective pass:`, verifyData.errors);
            const errBullets = verifyData.errors.map(e => `- ${e}`).join('\n');
            const corrPrompt =
                `[Citation & Snippet Verification Gate Failed]\n` +
                `Deterministic repository verification found ${verifyData.errors.length} inaccurate file/line citation(s) or non-verbatim code quote(s) in your draft report:\n` +
                `${errBullets}\n\n` +
                `Instructions:\n` +
                `1. Call read_file on the flagged file(s) to check exact total line counts, line numbers, and verbatim source lines.\n` +
                `2. Drop any candidate finding that is disproved by the real code, or fix its exact file#Lstart-Lend citation and verbatim code quote.\n` +
                `3. Output the complete, corrected final security report.`;

            // Condense superseded draft in chatHistory so a 15K+ char draft doesn't consume half of 16K KV window during verification
            if (chatHistory.length > 0 && chatHistory[chatHistory.length - 1].role === 'assistant' &&
                typeof chatHistory[chatHistory.length - 1].content === 'string' &&
                chatHistory[chatHistory.length - 1].content.length > 2600)
            {
                const prevDraft = chatHistory[chatHistory.length - 1].content;
                chatHistory[chatHistory.length - 1].content =
                    prevDraft.slice(0, 1200) +
                    '\n[... Prior draft condensed pending citation verification ...]\n' +
                    prevDraft.slice(-1000);
            }
            if (currentRoundCard) {
                currentRoundCard.setNote(`Citation Verification Gate caught ${verifyData.errors.length} issue(s):\n` + errBullets);
                currentRoundCard.complete('gate', `Citation Verification Gate (${verifyData.errors.length} fix${verifyData.errors.length === 1 ? '' : 'es'})`, 0);
            }
            turnExecutedToolRounds.clear();
            chatHistory.push({ role: 'user', content: corrPrompt });
            round = 0;
            maxRounds = 25;
            lastRoundContent = '';
            lastFinishReason = 'stop';
            mainContent.innerHTML = '';
            saveSessionCheckpoint(buildCurrentCheckpointMeta('in_progress', true));
            const corrBadge = document.createElement('div');
            corrBadge.className = 'tool-activity-block active tool-processing-badge';
            corrBadge.id = 'tool-proc-indicator';
            corrBadge.innerHTML = `
                <span class="thinking-spinner">progress_activity</span>
                <span class="tool-action-label">🔍 Verifying repository citations: fixing ${verifyData.errors.length} line/snippet reference(s)...</span>
                <div class="elaboration-dots"><span></span><span></span><span></span></div>
            `;
            mainContent.appendChild(corrBadge);
            messagesContainer.scrollTo({ top: messagesContainer.scrollHeight, behavior: 'smooth' });
        } catch (verifyErr) {
            console.warn('[Audit Verifier] Verification check skipped due to error:', verifyErr);
            break;
        }
        } // end for (auditVerifyAttempt)
        } // end else (standard chat / non-audit agentic loop)

        const ttftMs = (round1TtftMs !== null ? round1TtftMs : totalPrefillMs);
        const ttftSec = ttftMs / 1000.0;
        const prefillSec = (turnPrefillSec > 0) ? turnPrefillSec : (totalPrefillMs / 1000.0);
        const decodeSec = (turnDecodeSec > 0) ? turnDecodeSec : (totalDecodeMs / 1000.0);
        const toolTimeSec = turnToolTimeMs / 1000.0;

        const evaluatedTokens = (turnEvaluatedTokens > 0)
            ? turnEvaluatedTokens
            : (totalPromptTokens > turnCachedTokens ? (totalPromptTokens - turnCachedTokens) : totalPromptTokens);
        const cachedTokens = turnCachedTokens;

        const actualCompletionTokens = totalCompletionTokens > 0 ? totalCompletionTokens : 1;
        const prefillTps = (turnPrefillSec > 0 && turnEvaluatedTokens > 0)
            ? (turnEvaluatedTokens / turnPrefillSec)
            : ((turnPrefillTps > 0)
                ? turnPrefillTps
                : ((prefillSec > 0 && evaluatedTokens > 0) ? (evaluatedTokens / prefillSec) : 0.0));
        const decodeTps = (turnDecodeSec > 0 && totalCompletionTokens > 0)
            ? (totalCompletionTokens / turnDecodeSec)
            : ((turnDecodeTps > 0)
                ? turnDecodeTps
                : ((decodeSec > 0 && actualCompletionTokens > 1)
                    ? ((actualCompletionTokens - 1) / decodeSec)
                    : (decodeSec > 0 ? (actualCompletionTokens / decodeSec) : 0.0)));

        const lastStats = {
            ttftSec,
            prefillSec,
            decodeSec,
            promptTokens: totalPromptTokens,
            completionTokens: actualCompletionTokens,
            evaluatedTokens,
            cachedTokens,
            prefillTps,
            decodeTps,
            toolTimeSec,
            toolCalls: turnToolCallsCount
        };

        sessionStats.totalTurns++;
        sessionStats.totalPromptTokens += totalPromptTokens;
        sessionStats.totalCompletionTokens += actualCompletionTokens;
        sessionStats.totalEvaluatedPromptTokens = (sessionStats.totalEvaluatedPromptTokens || 0) + evaluatedTokens;
        sessionStats.totalCachedPromptTokens = (sessionStats.totalCachedPromptTokens || 0) + cachedTokens;
        sessionStats.totalPrefillHardwareSec = (sessionStats.totalPrefillHardwareSec || 0) + prefillSec;
        sessionStats.totalTtftMs += ttftMs;
        sessionStats.totalPrefillMs += (prefillSec * 1000.0);
        sessionStats.totalDecodeTimeMs += (decodeSec * 1000.0);
        sessionStats.totalToolTimeMs += turnToolTimeMs;
        sessionStats.totalToolCalls += turnToolCallsCount;

        updateStatsUI(lastStats);

        const totalElapsedSec = (performance.now() - startTime) / 1000.0;
        const isCloud = !!(currentLlmProvider && currentLlmProvider !== 'local');
        const turnInferenceMeta = {
            backend: isCloud ? `Hybrid Cloud (${currentLlmProvider})` : 'Local GPU',
            isCloud,
            provider: currentLlmProvider || 'local',
            modelName: currentModelName || currentModelId || 'Local Model',
            modelId: currentModelId || '',
            mode: effectiveTurnMode === 'agentic' ? (isSecurityAuditTurn ? 'Agentic (Security Audit)' : 'Agentic') : 'Chat',
            decodeTps: Number(decodeTps.toFixed(1)),
            prefillTps: Number(prefillTps.toFixed(1)),
            ttftSec: Number(ttftSec.toFixed(2)),
            prefillSec: Number(prefillSec.toFixed(2)),
            decodeSec: Number(decodeSec.toFixed(2)),
            elapsedSec: Number(totalElapsedSec.toFixed(2)),
            promptTokens: totalPromptTokens,
            cachedTokens: cachedTokens,
            evaluatedTokens: evaluatedTokens,
            completionTokens: actualCompletionTokens,
            thinking: isThinking ? `On (${turnReasoningEffort}, ${budgetVal > 0 ? `budget ${budgetVal}` : 'Auto'})` : 'Off',
            temperature: turnTemperature,
            repPenalty: parseFloat(repPenaltySlider ? repPenaltySlider.value : 1.00),
            maxTokens: turnMaxTokens > 0 ? turnMaxTokens : 'Auto',
            cpuExperts: !isCloud ? ((typeof cpuExpertsEnabled !== 'undefined' && cpuExpertsEnabled && cpuExpertsEnabled.checked) ? 'On' : 'Off') : undefined,
            speculative: !isCloud ? (
                speculativeSettings.enableMtp
                    ? (speculativeSettings.enableTreeMtp ? `Tree MTP (${speculativeSettings.treeNodes} nodes)` : `MTP (k=${speculativeSettings.mtpK})`)
                    : (speculativeSettings.enablePld ? 'PLD' : 'Off')
            ) : undefined,
            antiLoop: (typeof antiLoopEnabled !== 'undefined' && antiLoopEnabled && antiLoopEnabled.checked) ? 'On' : 'Off',
            toolCalls: turnToolCallsCount
        };

        if (turnTimelineObj) {
            turnTimelineObj.updateHeader({
                state: 'completed',
                round: totalDisplayStep,
                filesCount: distinctSourceFilesRead.size,
                toolCalls: turnToolCallsCount,
                elapsedSec: totalElapsedSec
            });
            // Auto-collapse outer timeline bar once final response is rendered so report is front & center (expandable anytime!)
            if (lastRoundContent && lastRoundContent.trim().length > 200) {
                turnTimelineObj.details.open = false;
            }
        }
        if (currentTurnUIRecord && currentTurnUIRecord.assistant) {
            currentTurnUIRecord.assistant.finalContent = lastRoundContent || '';
            currentTurnUIRecord.assistant.elapsedSec = totalElapsedSec;
            currentTurnUIRecord.assistant.inferenceMeta = turnInferenceMeta;
        }
        activeTurnCompactionState.active = false;
        saveSessionCheckpoint(buildCurrentCheckpointMeta('completed', false));

        // Render sleek ZDB confirmation badge if this turn was completed via Zero Decode Bypass
        if (turnZdbMetadata && turnZdbMetadata.enabled) {
            const existingBadge = assistantMsgDiv.querySelector('.zdb-completion-badge');
            if (!existingBadge) {
                const zdbBadge = document.createElement('div');
                zdbBadge.className = 'zdb-completion-badge';
                zdbBadge.style.cssText = 'display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; margin-top: 10px; border-radius: 8px; font-size: 11px; font-weight: 500; background: rgba(168, 85, 247, 0.12); border: 1px solid rgba(168, 85, 247, 0.35); color: #e9d5ff; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;';
                const confPct = (turnZdbMetadata.confidence * 100).toFixed(1);
                const latMs = turnZdbMetadata.timing ? turnZdbMetadata.timing.total_ms.toFixed(0) : (totalPrefillMs.toFixed(0));
                const isSys1 = turnZdbMetadata.arbiter ? turnZdbMetadata.arbiter.gate_passed : (turnZdbMetadata.decode_passes === 0);
                const gateStr = isSys1 ? '<span style="color: #4ade80;">⚡ System 1 Fast Path</span>' : '<span style="color: #f59e0b;">🔄 System 2 Fallback</span>';
                zdbBadge.innerHTML = `<b>ZDB</b> | ${gateStr} | Winner: <b style="color: #f8fafc;">${escapeHtml(turnZdbMetadata.selected_choice || lastRoundContent)}</b> (${confPct}% conf) | 0 decodes | ${latMs}ms`;
                mainContent.appendChild(zdbBadge);
            }
        }

        // Attach interactive message actions (Read aloud, Copy & subtle expandable tok/s inference details)
        if (typeof attachAssistantMessageActions === 'function') {
            attachAssistantMessageActions(assistantMsgDiv, lastRoundContent, turnInferenceMeta);
        }

        // If Voice Mode / Auto-read is enabled, flush remaining streaming speech or speak full response
        if (typeof voiceSettings !== 'undefined' && voiceSettings.autoRead && lastRoundContent) {
            if (voiceSettings.streamingTts && typeof flushStreamingTts === 'function') {
                flushStreamingTts(lastRoundContent, assistantMsgDiv);
            } else {
                speakAssistantMessage(lastRoundContent, assistantMsgDiv);
            }
        }

    } catch (err) {
        turnWasInterrupted = true;
        activeTurnCompactionState.active = false;
        window.__currentAuditSliceId = '';
        window.__auditHarvestOnlyMode = false;
        const interruptedElapsedSec = (performance.now() - startTime) / 1000.0;
        if (currentRoundCard) {
            currentRoundCard.complete('interrupted', `Interrupted at Step ${totalDisplayStep}`, 0);
        }
        if (turnTimelineObj) {
            turnTimelineObj.updateHeader({
                state: 'interrupted',
                round: Math.max(1, totalDisplayStep),
                filesCount: distinctSourceFilesRead.size,
                toolCalls: turnToolCallsCount,
                elapsedSec: interruptedElapsedSec
            });
        }
        const interruptedMeta = buildCurrentCheckpointMeta('interrupted', true);
        // Set resume round to last fully completed round (before the interrupted in-flight request)
        interruptedMeta.round = Math.max(0, round - 1);
        await saveSessionCheckpoint(interruptedMeta);
        const resumeSnapshot = Object.assign({
            id: currentSessionId,
            title: currentSessionTitle,
            created_at: currentSessionCreatedAt,
            chat_history: chatHistory,
            turns_ui: currentSessionTurnsUI,
            fact_ledger: activeTurnCompactionState.factLedger || [],
            compaction_state: {
                turnStartIdx: activeTurnCompactionState.turnStartIdx || 0,
                compactedUpToIdx: activeTurnCompactionState.compactedUpToIdx || 0,
                compactedUpToRound: activeTurnCompactionState.compactedUpToRound || 0,
                frozenLedgerText: activeTurnCompactionState.frozenLedgerText || ''
            }
        }, interruptedMeta);
        appendResumeBannerDOM(assistantMsgDiv.querySelector('.msg-content'), resumeSnapshot);

        if (err.name === 'AbortError') {
            console.log('Request aborted by user — checkpoint saved on disk.');
            return;
        }
        console.error(err);
        mainContent.innerHTML += `<br><br><b>Error:</b> ${escapeHtml(err.message || "Failed to connect to engine. Make sure it's running.")}`;
    } finally {
        activeTurnCompactionState.active = false;
        currentAbortController = null;
        setGeneratingState(false);
        const liveEl = assistantMsgDiv.querySelector('#live-status-indicator');
        if (liveEl && liveEl.parentElement) liveEl.remove();
        const procEl = assistantMsgDiv.querySelector('#tool-proc-indicator');
        if (procEl && procEl.parentElement) procEl.remove();
        updateChatbarPreviewButtonVisibility();
        fetchExpertProfile();
        if (typeof fetchKvCacheStatus === 'function') fetchKvCacheStatus();
        // Guaranteed cleanup: ensure input field never retains the sent prompt
        if (chatInput.value.trim() === text.trim()) {
            chatInput.value = '';
            chatInput.style.height = 'auto';
            sendBtn.disabled = true;
        }
    }
}

function createMessageContainer(role) {
    const div = document.createElement('div');
    div.className = `message ${role}`;

    const contentWrapper = document.createElement('div');
    contentWrapper.className = 'msg-content';

    div.appendChild(contentWrapper);
    return div;
}

function appendMessage(role, text, attachedImg = null, isVoice = false) {
    if (welcomeScreen) welcomeScreen.style.display = 'none';
    const div = createMessageContainer(role);
    if (role === 'user') {
        const contentEl = div.querySelector('.msg-content');
        contentEl.textContent = '';
        if (isVoice) {
            const voiceBadge = document.createElement('div');
            voiceBadge.className = 'voice-prompt-pill';
            voiceBadge.innerHTML = `<span class="material-symbols-outlined" style="font-size: 13px;">mic</span> Spoken prompt`;
            contentEl.appendChild(voiceBadge);
        }
        if (attachedImg && attachedImg.dataUrl) {
            const thumbCard = document.createElement('div');
            thumbCard.className = 'attachment-thumb-card user-msg-attachment';
            thumbCard.style.marginBottom = '8px';
            thumbCard.title = 'Click to view full size';
            thumbCard.dataset.filename = attachedImg.filename || 'image.png';
            thumbCard.dataset.filesize = attachedImg.filesize || '';
            thumbCard.innerHTML = `
                <img src="${attachedImg.dataUrl}" alt="Attached thumbnail" style="width: 52px; height: 52px; object-fit: cover; border-radius: 4px;">
                <div class="attachment-meta">
                    <span style="font-size: 12px; font-weight: 500; color: var(--text-primary);">${escapeHtml(attachedImg.filename || 'image.png')}</span>
                    <span style="font-size: 11px; color: var(--text-muted);">${escapeHtml(attachedImg.filesize || '')}</span>
                </div>
            `;
            contentEl.appendChild(thumbCard);
        }
        const rawUserStr = String(text || '');
        if (rawUserStr.length > 0) {
            const textSpan = document.createElement('div');
            textSpan.className = 'user-msg-text';
            // Safely escape HTML first, then style single-line inline `code` tokens cleanly
            const formattedUserHtml = escapeHtml(rawUserStr).replace(/`([^`\n]{1,120})`/g, '<code class="user-inline-code">$1</code>');
            textSpan.innerHTML = formattedUserHtml;
            const isLongPrompt = rawUserStr.length > 380 || rawUserStr.split('\n').length > 6;
            if (isLongPrompt) {
                textSpan.classList.add('is-clamped');
            }
            contentEl.appendChild(textSpan);
            if (isLongPrompt) {
                const expBtn = document.createElement('button');
                expBtn.type = 'button';
                expBtn.className = 'user-msg-expand-btn';
                expBtn.textContent = 'Show full prompt ▾';
                expBtn.addEventListener('click', (ev) => {
                    ev.stopPropagation();
                    const clamped = textSpan.classList.toggle('is-clamped');
                    expBtn.textContent = clamped ? 'Show full prompt ▾' : 'Show less ▴';
                });
                contentEl.appendChild(expBtn);
            }
        }
    } else {
        const contentEl = div.querySelector('.msg-content');
        renderMarkdownContent(text, contentEl);
        if (typeof attachAssistantMessageActions === 'function') {
            attachAssistantMessageActions(div, text);
        }
    }
    messagesContainer.appendChild(div);
    messagesContainer.scrollTo({
        top: messagesContainer.scrollHeight,
        behavior: 'smooth'
    });
}

// ════════════════════════════════════════════════════════════════════════════════
//  Expert Specialization & Analytics UI Handlers
// ════════════════════════════════════════════════════════════════════════════════

let currentExpertProfileData = null;
let currentExpertFilter = 'all';

function isActiveModelMoE() {
    const prov = (typeof llmProviderSettings !== 'undefined' && (llmProviderSettings.llm_provider || llmProviderSettings.active_provider))
        || (typeof currentLlmProvider !== 'undefined' && currentLlmProvider)
        || 'local';
    if (prov !== 'local') return false;

    if (typeof localGpuModelData !== 'undefined' && localGpuModelData) {
        if (typeof localGpuModelData.is_moe === 'boolean') {
            return localGpuModelData.is_moe;
        }
        if (typeof localGpuModelData.n_routed_experts === 'number') {
            return localGpuModelData.n_routed_experts > 1;
        }
    }
    if (currentExpertProfileData && typeof currentExpertProfileData.is_moe === 'boolean') {
        return currentExpertProfileData.is_moe;
    }

    const probe = [
        (typeof localGpuModelData !== 'undefined' && localGpuModelData && localGpuModelData.architecture) || '',
        (typeof localGpuModelData !== 'undefined' && localGpuModelData && localGpuModelData.id) || '',
        (typeof localGpuModelData !== 'undefined' && localGpuModelData && (localGpuModelData.display_name || localGpuModelData.name)) || '',
        (document.getElementById('model-name') ? document.getElementById('model-name').textContent : '')
    ].join(' ');
    return /\bmoe\b|\bexperts?\b|flash[-_\s]?next|deepseek[-\s]?v[34]|nemotron|mixtral|\ba\d+b\b/i.test(probe);
}

function syncExpertSpecializationVisibility() {
    const el = document.getElementById('expert-profile-details');
    if (!el) return;
    if (isActiveModelMoE()) {
        el.style.display = '';
    } else {
        el.style.display = 'none';
        el.open = false;
    }
}

async function fetchExpertProfile(event) {
    if (event) {
        event.stopPropagation();
        event.preventDefault();
    }
    if (typeof localGpuModelData !== 'undefined' && localGpuModelData && localGpuModelData.is_moe === false) {
        syncExpertSpecializationVisibility();
        return;
    }
    const apiUrl = `${getApiBase()}/v1/experts/profile`;
    try {
        const res = await fetch(apiUrl);
        if (!res.ok) throw new Error(`HTTP error ${res.status}`);
        const data = await res.json();
        currentExpertProfileData = data;
        syncExpertSpecializationVisibility();
        if (isActiveModelMoE()) {
            renderExpertProfileUI(data, currentExpertFilter);
        }
    } catch (err) {
        console.warn('Could not fetch expert profile:', err);
        syncExpertSpecializationVisibility();
    }
}

function getCategoryClass(category) {
    switch (category) {
        case 'Coding / Syntax': return 'cat-code';
        case 'Math / Logic': return 'cat-math';
        case 'Reasoning': return 'cat-reasoning';
        case 'General Prose': return 'cat-prose';
        case 'Format / Syntax': return 'cat-format';
        case 'Multilingual': return 'cat-multi';
        default: return 'cat-prose';
    }
}

let currentFilterType = 'cat';

function renderExpertProfileUI(data) {
    const elTokens = document.getElementById('expert-tracked-tokens-val');
    const elActive = document.getElementById('expert-active-count-val');
    const elL1 = document.getElementById('res-l1-label');
    const elL2 = document.getElementById('res-l2-label');
    const elSSD = document.getElementById('res-ssd-label');
    const listContainer = document.getElementById('expert-list-container');

    if (data) {
        if (elL1 && data.l1_resident !== undefined) elL1.textContent = `L1: ${data.l1_resident.toLocaleString()}`;
        if (elL2 && data.l2_resident !== undefined) elL2.textContent = `L2: ${data.l2_resident.toLocaleString()}`;
        if (elSSD && data.ssd_count !== undefined) elSSD.textContent = `SSD: ${data.ssd_count.toLocaleString()}`;
    }

    if (!data || !data.experts || data.experts.length === 0) {
        if (elTokens) elTokens.textContent = '0 tokens';
        if (elActive) elActive.textContent = '0 active';
        if (listContainer) {
            listContainer.innerHTML = `
                <div class="expert-empty-hint">
                    <span class="material-symbols-outlined">info</span>
                    <span>No expert profile data loaded yet.</span>
                </div>`;
        }
        return;
    }

    if (elTokens) elTokens.textContent = `${data.total_tokens.toLocaleString()} tokens`;
    if (elActive) elActive.textContent = `${data.total_active_experts || data.experts.length} active`;

    if (!listContainer) return;

    let filtered = data.experts;
    if (currentFilterType === 'tier' && currentExpertFilter !== 'all') {
        filtered = data.experts.filter(e => (e.tier || 'l1') === currentExpertFilter);
    } else if (currentFilterType === 'cat' && currentExpertFilter !== 'all') {
        filtered = data.experts.filter(e => e.category === currentExpertFilter);
    }

    if (filtered.length === 0) {
        listContainer.innerHTML = `
            <div class="expert-empty-hint">
                <span class="material-symbols-outlined">filter_alt_off</span>
                <span>No active experts matching filter: <b>${currentExpertFilter}</b></span>
            </div>`;
        return;
    }

    // Render up to 60 top experts
    const maxShow = Math.min(filtered.length, 60);
    let html = '';

    for (let i = 0; i < maxShow; i++) {
        const exp = filtered[i];
        const catClass = getCategoryClass(exp.category);
        const hitPctClamped = Math.min(Math.max(exp.hit_pct, 0.5), 100);
        const tierClass = exp.tier || 'l1';
        const locLabel = exp.location || (tierClass === 'l1' ? 'L1 (VRAM)' : tierClass === 'l2' ? 'L2 (DRAM)' : 'SSD (Disk)');

        let pillsHtml = '';
        if (exp.top_tokens && exp.top_tokens.length > 0) {
            pillsHtml = '<div class="token-pills-row">';
            for (const t of exp.top_tokens.slice(0, 6)) {
                const cleanTok = t.token.replace(/\n/g, '\\n').replace(/\t/g, '\\t');
                const safeTok = cleanTok.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
                pillsHtml += `<span class="token-pill" title="Token: ${safeTok} (${t.count} hits)">${safeTok}</span>`;
            }
            pillsHtml += '</div>';
        }

        html += `
            <div class="expert-card" data-cat="${exp.category}" data-tier="${tierClass}">
                <div class="expert-card-top">
                    <div class="expert-badge">
                        <span class="expert-rank-num">#${exp.rank || (i + 1)}</span>
                        <span class="layer-tag">L${exp.layer}</span>
                        <span>·</span>
                        <span>E${exp.expert_id}</span>
                    </div>
                    <div style="display:flex; gap:4px; align-items:center;">
                        <span class="tier-badge ${tierClass}" title="Preload Residency: ${locLabel}">${locLabel}</span>
                        <span class="cat-badge ${catClass}">${exp.category}</span>
                    </div>
                </div>
                <div class="hit-bar-wrapper">
                    <div class="hit-bar-labels">
                        <span>Hit Rate: <b>${exp.hit_pct.toFixed(1)}%</b></span>
                        <span class="hit-count">${exp.count.toLocaleString()} hits</span>
                    </div>
                    <div class="hit-bar-bg">
                        <div class="hit-bar-fill" style="width: ${hitPctClamped}%;"></div>
                    </div>
                </div>
                ${pillsHtml}
            </div>
        `;
    }

    listContainer.innerHTML = html;
}

function initExpertProfileUI() {
    const filterContainer = document.getElementById('expert-category-filters');
    if (filterContainer) {
        filterContainer.addEventListener('click', (e) => {
            const btn = e.target.closest('.cat-filter-btn');
            if (!btn) return;

            filterContainer.querySelectorAll('.cat-filter-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            currentFilterType = btn.getAttribute('data-filter-type') || 'cat';
            currentExpertFilter = btn.getAttribute('data-filter') || btn.getAttribute('data-cat') || 'all';
            if (currentExpertProfileData) {
                renderExpertProfileUI(currentExpertProfileData);
            }
        });
    }

    // Initial fetch & continuous real-time polling (every 2s)
    fetchExpertProfile();
    fetchKvCacheStatus();
    if (!window.kvBackgroundPollInterval) {
        window.kvBackgroundPollInterval = setInterval(() => {
            fetchKvCacheStatus();
        }, 2000);
    }
}

// ════════════════════════════════════════════════════════════════════════════════
//  KV Cache & Context Window Telemetry UI Handlers
// ════════════════════════════════════════════════════════════════════════════════

let currentKvCacheStatus = null;

function formatKvBytes(bytes) {
    if (bytes === undefined || bytes === null || isNaN(bytes) || bytes <= 0) return '0 B';
    const gb = bytes / (1024 * 1024 * 1024);
    if (gb >= 1.0) return `${gb.toFixed(2)} GB`;
    const mb = bytes / (1024 * 1024);
    if (mb >= 1.0) return `${mb.toFixed(1)} MB`;
    const kb = bytes / 1024;
    if (kb >= 1.0) return `${kb.toFixed(1)} KB`;
    return `${bytes} B`;
}

function formatCompactCount(n) {
    if (n === undefined || n === null || isNaN(n)) return '-';
    if (n >= 1000000) {
        const m = n / 1000000;
        return (n === 1048576 || n === 1048578) ? '1M (1,048,576)' : `${m.toFixed(2)}M`;
    }
    return Number(n).toLocaleString();
}

async function fetchKvCacheStatus(event) {
    if (event) {
        event.stopPropagation();
        event.preventDefault();
    }
    try {
        const res = await fetch(`${getApiBase()}/api/kv/status`);
        if (!res.ok) return;
        const data = await res.json();
        currentKvCacheStatus = data;
        renderKvCacheStatusUI(data);
    } catch (err) {
        console.debug('Could not fetch KV cache status:', err);
    }
}

async function resetKvCacheFromBox(event) {
    if (event) {
        event.stopPropagation();
        event.preventDefault();
    }
    try {
        const res = await fetch(`${getApiBase()}/api/kv/reset`, { method: 'POST' });
        if (res.ok) {
            const data = await res.json();
            if (data && data.kv_cache) {
                renderKvCacheStatusUI(data.kv_cache);
            } else {
                await fetchKvCacheStatus();
            }
            const restored = data && data.system_snapshot_restored;
            showToast(
                restored
                    ? `KV Cache flushed — Pinned System Prefix (${(data.cached_tokens || 0).toLocaleString()} tok) restored.`
                    : 'KV Cache flushed to 0 tokens.',
                'success',
                3000
            );
        }
    } catch (err) {
        console.warn('Failed to reset KV cache:', err);
    }
}

function renderKvCacheStatusUI(data) {
    if (!data) return;

    const liveDot = document.getElementById('kv-live-dot');
    if (liveDot) {
        liveDot.classList.add('pulse');
        setTimeout(() => liveDot.classList.remove('pulse'), 260);
    }

    const maxSeq = Math.max(1, data.max_seq_len || 65536);
    const activeTok = data.active_tokens || 0;
    const sysTok = data.system_snapshot_valid ? (data.system_snapshot_tokens || 0) : 0;
    const lastCachedTok = data.last_cached_tokens || 0;
    const lastEvalTok = data.last_evaluated_tokens || 0;
    const lastCompTok = data.last_completion_tokens || 0;

    // Breakdown of active tokens into System Prefix, Reused Conversation Prefix, and New Turn Delta
    const segSysTok = Math.min(activeTok, sysTok);
    const reusedTotal = Math.min(activeTok, Math.max(segSysTok, lastCachedTok));
    const segCachedTok = Math.max(0, reusedTotal - segSysTok);
    const segNewTok = Math.max(0, activeTok - segSysTok - segCachedTok);

    const rawUsagePct = (100.0 * activeTok) / maxSeq;

    // Badge: Architecture
    const elArchBadge = document.getElementById('kv-arch-badge');
    if (elArchBadge && data.kv_arch) {
        if (data.kv_arch.includes('Shared KV Compressor')) {
            elArchBadge.textContent = maxSeq >= 1000000 ? '1M MLA · Top-512' : 'MLA · Top-512';
        } else if (data.kv_arch.includes('MLA')) {
            elArchBadge.textContent = 'MLA · Top-512';
        } else if (data.kv_arch.includes('QSA')) {
            elArchBadge.textContent = 'GDN + QSA BF16';
        } else if (data.kv_arch.includes('Mamba-2')) {
            elArchBadge.textContent = 'Mamba-2 + GQA';
        } else if (data.kv_arch.includes('DeltaNet')) {
            elArchBadge.textContent = 'DeltaNet + GQA';
        } else {
            elArchBadge.textContent = data.kv_dtype || 'GQA KV';
        }
        elArchBadge.title = `${data.kv_arch} (${data.kv_dtype || 'BF16'}, ${data.num_layers || 40} layers)`;
    }

    // Usage % Badge
    const elUsageBadge = document.getElementById('kv-usage-pct-badge');
    if (elUsageBadge) {
        elUsageBadge.textContent = rawUsagePct < 0.01 && activeTok > 0
            ? `${rawUsagePct.toFixed(3)}%`
            : `${rawUsagePct.toFixed(2)}%`;
        elUsageBadge.title = `${activeTok.toLocaleString()} / ${maxSeq.toLocaleString()} tokens used (${rawUsagePct.toFixed(4)}%)`;
    }

    // Segmented progress bar (use subtle visual floor when activeTok > 0 on 1M context so segments remain visible)
    const visualTotalPct = activeTok > 0 ? Math.min(100, Math.max(rawUsagePct, Math.min(100, Math.log10(activeTok + 1) / Math.log10(maxSeq + 1) * 18))) : 0;
    const elBarSys = document.getElementById('kv-bar-system');
    const elBarCached = document.getElementById('kv-bar-cached');
    const elBarNew = document.getElementById('kv-bar-new');
    const elTrack = document.getElementById('kv-progress-track');

    if (activeTok > 0) {
        const sysShare = (segSysTok / activeTok) * visualTotalPct;
        const cachedShare = (segCachedTok / activeTok) * visualTotalPct;
        const newShare = (segNewTok / activeTok) * visualTotalPct;
        if (elBarSys) elBarSys.style.width = `${sysShare.toFixed(2)}%`;
        if (elBarCached) elBarCached.style.width = `${cachedShare.toFixed(2)}%`;
        if (elBarNew) elBarNew.style.width = `${newShare.toFixed(2)}%`;
    } else {
        if (elBarSys) elBarSys.style.width = '0%';
        if (elBarCached) elBarCached.style.width = '0%';
        if (elBarNew) elBarNew.style.width = '0%';
    }
    if (elTrack) {
        elTrack.title = `Active Context: ${activeTok.toLocaleString()} / ${maxSeq.toLocaleString()} tokens\n` +
                        `• System Snapshot: ${segSysTok.toLocaleString()} tok\n` +
                        `• Cached History: ${segCachedTok.toLocaleString()} tok\n` +
                        `• Latest Turn Delta: ${segNewTok.toLocaleString()} tok`;
    }

    // Summary row & Legend
    const elActiveVal = document.getElementById('kv-active-tokens-val');
    const elMaxVal = document.getElementById('kv-max-tokens-val');
    if (elActiveVal) elActiveVal.textContent = activeTok.toLocaleString();
    if (elMaxVal) elMaxVal.textContent = maxSeq === 1048576 ? '1,048,576 (1M)' : maxSeq.toLocaleString();

    const elLegSys = document.getElementById('kv-leg-system');
    const elLegCached = document.getElementById('kv-leg-cached');
    const elLegNew = document.getElementById('kv-leg-new');
    if (elLegSys) elLegSys.textContent = `Sys: ${segSysTok.toLocaleString()}`;
    if (elLegCached) elLegCached.textContent = `Cached: ${segCachedTok.toLocaleString()}`;
    if (elLegNew) elLegNew.textContent = `Delta: +${segNewTok.toLocaleString()}`;

    // Memory breakdown cards
    const mem = data.memory || {};
    const kvAlloc = mem.total_kv_allocated_bytes || 0;
    const kvActive = mem.total_kv_active_bytes || 0;
    const ropeAlloc = mem.rope_allocated_bytes || 0;
    const rawAlloc = mem.raw_window_allocated_bytes || 0;
    const rawActive = mem.raw_window_active_bytes || 0;
    const compAlloc = mem.compressed_kv_allocated_bytes || 0;
    const compActive = mem.compressed_kv_active_bytes || 0;
    const idxAlloc = mem.indexer_kv_allocated_bytes || 0;
    const idxActive = mem.indexer_kv_active_bytes || 0;
    const snapAlloc = mem.snapshots_allocated_bytes || 0;

    // Card 1: KV VRAM Size
    const elAlloc = document.getElementById('stat-kv-allocated');
    const elAllocSub = document.getElementById('stat-kv-allocated-sub');
    const cardAlloc = document.getElementById('card-kv-allocated');
    if (elAlloc) elAlloc.textContent = formatKvBytes(kvAlloc);
    if (elAllocSub) {
        elAllocSub.textContent = ropeAlloc > 0 ? `+${formatKvBytes(ropeAlloc)} RoPE` : `${data.num_layers || 40} layers`;
    }
    if (cardAlloc) {
        cardAlloc.title =
            `Total KV Cache VRAM Allocated: ${formatKvBytes(kvAlloc)}\n` +
            `• Raw Window / GQA KV: ${formatKvBytes(rawAlloc)}\n` +
            `• Compressed MLA KV: ${formatKvBytes(compAlloc)}\n` +
            `• Top-K Indexer K-Cache: ${formatKvBytes(idxAlloc)}\n` +
            `• RoPE Frequency Tables: ${formatKvBytes(ropeAlloc)}`;
    }

    // Card 2: Active KV Data
    const elActiveBytes = document.getElementById('stat-kv-active-bytes');
    const elActiveBytesSub = document.getElementById('stat-kv-active-bytes-sub');
    const cardActiveBytes = document.getElementById('card-kv-active-bytes');
    if (elActiveBytes) elActiveBytes.textContent = formatKvBytes(kvActive);
    if (elActiveBytesSub) {
        const memPct = kvAlloc > 0 ? ((100.0 * kvActive) / kvAlloc) : 0;
        elActiveBytesSub.textContent = compActive > 0
            ? `Win ${formatKvBytes(rawActive)} · Cmp ${formatKvBytes(compActive + idxActive)}`
            : `${memPct.toFixed(1)}% of KV pool`;
    }
    if (cardActiveBytes) {
        cardActiveBytes.title =
            `Active Populated KV Data: ${formatKvBytes(kvActive)} / ${formatKvBytes(kvAlloc)}\n` +
            `• Raw Sliding Window: ${formatKvBytes(rawActive)}\n` +
            `• Compressed KV Entries: ${formatKvBytes(compActive)}\n` +
            `• Indexer K-Cache Entries: ${formatKvBytes(idxActive)}`;
    }

    // Card 3: Prefix Hit Rate
    const elHitRate = document.getElementById('stat-kv-hit-rate');
    const elHitRateSub = document.getElementById('stat-kv-hit-rate-sub');
    const cardHitRate = document.getElementById('card-kv-hit-rate');
    const hitPct = data.cache_hit_pct || 0;
    const lastPrompt = data.last_prompt_tokens || 0;
    if (elHitRate) {
        if (lastPrompt > 0) {
            elHitRate.textContent = `${hitPct.toFixed(1)}%`;
        } else if (sysTok > 0) {
            elHitRate.textContent = 'Pinned';
        } else {
            elHitRate.textContent = '-';
        }
    }
    if (elHitRateSub) {
        if (lastPrompt > 0) {
            elHitRateSub.textContent = `${lastCachedTok.toLocaleString()} / ${lastPrompt.toLocaleString()} tok`;
        } else if (sysTok > 0) {
            elHitRateSub.textContent = `${sysTok.toLocaleString()} sys tok ready`;
        } else {
            elHitRateSub.textContent = 'Cold cache';
        }
    }
    if (cardHitRate) {
        cardHitRate.title = lastPrompt > 0
            ? `Last Turn Prefix Cache Hit Rate: ${hitPct.toFixed(1)}%\nReused from KV cache: ${lastCachedTok.toLocaleString()} tokens\nNewly evaluated: ${lastEvalTok.toLocaleString()} tokens\nTotal prompt: ${lastPrompt.toLocaleString()} tokens`
            : `Pinned System Prefix ready (${sysTok.toLocaleString()} tokens)`;
    }

    // Card 4: Attention Window
    const elAttnWin = document.getElementById('stat-kv-attn-window');
    const elAttnWinSub = document.getElementById('stat-kv-attn-window-sub');
    const cardAttnWin = document.getElementById('card-kv-attn-window');
    const winSize = data.sliding_window || 0;
    const topK = data.indexer_top_k || 0;
    const maxAttended = data.max_attended_per_step || maxSeq;
    if (elAttnWin) {
        if (winSize > 0 && topK > 0) {
            elAttnWin.textContent = `${winSize} + Top-${topK}`;
        } else if (topK > 0) {
            elAttnWin.textContent = `Top-${topK} QSA`;
        } else if (winSize > 0) {
            elAttnWin.textContent = `${winSize.toLocaleString()} win`;
        } else {
            elAttnWin.textContent = 'Full Attn';
        }
    }
    if (elAttnWinSub) {
        if (winSize > 0 && topK > 0) {
            const curAttended = Math.min(activeTok, winSize) + Math.min(data.active_compressed_entries || 0, topK);
            elAttnWinSub.textContent = `${curAttended} / ${maxAttended} tok/step`;
        } else {
            elAttnWinSub.textContent = `${data.kv_dtype || 'BF16'}`;
        }
    }
    if (cardAttnWin) {
        cardAttnWin.title = winSize > 0 && topK > 0
            ? `O(640) Sparse MLA Attention:\n• Local Sliding Window: ${winSize} exact tokens\n• Lightning Indexer Top-K: up to ${topK} compressed entries\n• Max attended tokens per decode step: ${maxAttended} (even at 1M context!)`
            : `Attention Mode: ${data.kv_arch || 'Standard'}`;
    }

    // Card 5: Compressed KV Slots
    const elCompEntries = document.getElementById('stat-kv-comp-entries');
    const elCompEntriesSub = document.getElementById('stat-kv-comp-entries-sub');
    const cardCompEntries = document.getElementById('card-kv-comp-entries');
    const actComp = data.active_compressed_entries || 0;
    const maxComp = data.max_compressed_entries || 0;
    const compLayers = data.compressed_source_layers || 0;
    if (elCompEntries) {
        if (maxComp > 0) {
            elCompEntries.textContent = `${actComp.toLocaleString()} / ${ maxComp >= 1000000 ? '1M' : maxComp.toLocaleString() }`;
        } else {
            elCompEntries.textContent = 'N/A (Dense)';
        }
    }
    if (elCompEntriesSub) {
        if (compLayers > 0) {
            elCompEntriesSub.textContent = `${compLayers} shared groups (2×/1×)`;
        } else {
            elCompEntriesSub.textContent = 'Direct KV state';
        }
    }
    if (cardCompEntries) {
        cardCompEntries.title = maxComp > 0
            ? `Compressed KV Cache Entries: ${actComp.toLocaleString()} active / ${maxComp.toLocaleString()} max per 1× group\nShared across ${compLayers} source compressor layers (${formatKvBytes(compAlloc + idxAlloc)} total)`
            : 'No KV compression active for this model architecture';
    }

    // Card 6: KV Snapshots
    const elSnaps = document.getElementById('stat-kv-snapshots');
    const elSnapsSub = document.getElementById('stat-kv-snapshots-sub');
    const cardSnaps = document.getElementById('card-kv-snapshots');
    const hasSys = !!data.system_snapshot_valid;
    const hasTurn = !!data.turn_snapshot_valid;
    if (elSnaps) {
        if (hasSys && hasTurn) elSnaps.textContent = 'Sys + Turn';
        else if (hasSys) elSnaps.textContent = 'System Pinned';
        else if (hasTurn) elSnaps.textContent = 'Turn Saved';
        else elSnaps.textContent = 'None';
    }
    if (elSnapsSub) {
        elSnapsSub.textContent = snapAlloc > 0
            ? `${formatKvBytes(snapAlloc)} (${(data.turn_snapshot_tokens || sysTok).toLocaleString()} tok)`
            : '0 B allocated';
    }
    if (cardSnaps) {
        cardSnaps.title =
            `Pinned KV Snapshots (${formatKvBytes(snapAlloc)} total):\n` +
            `• System Snapshot: ${hasSys ? `${sysTok.toLocaleString()} tok (${formatKvBytes(data.system_snapshot_bytes || 0)})` : 'Inactive'}\n` +
            `• Rolling Turn Snapshot: ${hasTurn ? `${(data.turn_snapshot_tokens || 0).toLocaleString()} tok (${formatKvBytes(data.turn_snapshot_bytes || 0)})` : 'Inactive'}`;
    }
}

function downloadExpertProfileJson() {
    if (!currentExpertProfileData) {
        alert('No expert profile data loaded yet. Run inference with --track first.');
        return;
    }
    const blob = new Blob([JSON.stringify(currentExpertProfileData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `expert_profile_${Date.now()}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

// Sidebar toggle
const menuBtn = document.querySelector('.menu-btn');
const sidebar = document.querySelector('.sidebar');
if (menuBtn && sidebar) {
    menuBtn.addEventListener('click', () => {
        sidebar.classList.toggle('collapsed');
    });
}

// ════════════════════════════════════════════════════════════════════════════
//  Minnie Live Header Avatar Engine (M·O·E Neon Eyes + Expressions + Blink)
//  Defaults: M slant -11, Eye size 77px, Pupil 75%, UI fore color, Soft tip,
//            Straight M, Silicon Neon (black pupils), Glow On, human blinking
// ════════════════════════════════════════════════════════════════════════════
const MinnieAvatar = (function () {
    const svgEl = document.getElementById('minnie-header-svg');
    const brandWrap = document.getElementById('minnie-sidebar-brand');

    const yBase = 768;
    const config = {
        slantPx: -11,
        eyeRx: 77,
        pupilPct: 75,
        softTip: true,
        straightMode: true,
        neonMode: true,
        glowOn: true,
        fgColor: '#e3e3e3',
        bgColor: '#1e1f20',
        chatBgColor: '#131314'
    };

    let exprResetTimer = null;
    let targetNormX = 0.0, targetNormY = 0.08;
    let humanBlinkTimer = null;
    let inlineSeq = 0;

    const headerInst = {
        uid: 'mh',
        svg: svgEl,
        isInline: false,
        expr: 'normal',
        exprStart: performance.now(),
        activeUntil: Infinity,
        curNormX: 0.0,
        curNormY: 0.08,
        blinkScale: 1.0,
        blinking: false,
        hovered: false,
        settled: false,
        lastSeenConnected: performance.now(),
        refs: {}
    };
    const inlineInstances = new Set();

    function syncThemeColors() {
        try {
            const cs = getComputedStyle(document.documentElement);
            const fg = cs.getPropertyValue('--text-primary').trim();
            const chatBg = cs.getPropertyValue('--bg-main').trim();
            if (fg) config.fgColor = fg;
            if (chatBg) {
                config.bgColor = chatBg;
                config.chatBgColor = chatBg;
            }
        } catch (_) {}
    }

    function hexToRgbNorm(hex) {
        const h = (hex || '#e3e3e3').replace('#', '').trim();
        if (h.length === 3) {
            return [
                (parseInt(h[0] + h[0], 16) || 227) / 255,
                (parseInt(h[1] + h[1], 16) || 227) / 255,
                (parseInt(h[2] + h[2], 16) || 227) / 255
            ];
        }
        return [
            (parseInt(h.slice(0, 2), 16) || 227) / 255,
            (parseInt(h.slice(2, 4), 16) || 227) / 255,
            (parseInt(h.slice(4, 6), 16) || 227) / 255
        ];
    }

    function hexToRgba(hex, alpha) {
        const [r, g, b] = hexToRgbNorm(hex);
        return `rgba(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)}, ${alpha})`;
    }

    function smoothstep(a, b, x) {
        const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
        return t * t * (3 - 2 * t);
    }

    function normalizeExpressionName(raw) {
        const s = String(raw || 'normal').trim().toLowerCase().replace(/[\s_-]+/g, '');
        const map = {
            normal: 'normal', idle: 'normal', neutral: 'normal', reset: 'normal', default: 'normal',
            wink: 'wink', winking: 'wink', nod: 'wink', nodwink: 'wink',
            nono: 'nono', nonono: 'nono', no: 'nono', wag: 'nono', fingerwag: 'nono', refuse: 'nono', stop: 'nono',
            italian: 'italian', mache: 'italian', machevuoi: 'italian', mamamia: 'italian', mammamia: 'italian', pinch: 'italian', pinchedfingers: 'italian', manoaborsa: 'italian', wtf: 'italian',
            laugh: 'laugh', laughing: 'laugh', happy: 'laugh', joy: 'laugh', haha: 'laugh', lol: 'laugh', giggle: 'laugh', smile: 'laugh',
            cry: 'cry', crying: 'cry', sad: 'cry', tears: 'cry', sob: 'cry',
            shock: 'shock', shocked: 'shock', surprise: 'shock', surprised: 'shock', omg: 'shock', wow: 'shock', gasp: 'shock',
            love: 'love', heart: 'love', hearts: 'love', hearteyes: 'love', adore: 'love', affection: 'love',
            think: 'think', thinking: 'think', ponder: 'think', hmm: 'think', curious: 'think',
            fierce: 'fierce', angry: 'fierce', mad: 'fierce', determined: 'fierce', focus: 'fierce', stern: 'fierce',
            sleep: 'sleep', sleepy: 'sleep', tired: 'sleep', zzz: 'sleep',
            blink: 'blink'
        };
        return map[s] || 'wink';
    }

    function buildEmojiTintFilterDef(uid, haloCol) {
        const [r, g, b] = hexToRgbNorm(config.fgColor);
        const m = 2.35, c = -0.82;
        const r1 = (r * 0.2126 * m).toFixed(3), r2 = (r * 0.7152 * m).toFixed(3), r3 = (r * 0.0722 * m).toFixed(3), r5 = (r * c + 0.035).toFixed(3);
        const g1 = (g * 0.2126 * m).toFixed(3), g2 = (g * 0.7152 * m).toFixed(3), g3 = (g * 0.0722 * m).toFixed(3), g5 = (g * c + 0.047).toFixed(3);
        const b1 = (b * 0.2126 * m).toFixed(3), b2 = (b * 0.7152 * m).toFixed(3), b3 = (b * 0.0722 * m).toFixed(3), b5 = (b * c + 0.055).toFixed(3);
        return `
          <filter id="${uid}-ita-tint" x="-35%" y="-35%" width="170%" height="170%" color-interpolation-filters="sRGB">
            <feColorMatrix in="SourceGraphic" type="matrix"
              values="${r1} ${r2} ${r3} 0 ${r5}
                      ${g1} ${g2} ${g3} 0 ${g5}
                      ${b1} ${b2} ${b3} 0 ${b5}
                      0 0 0 1 0" result="tinted"/>
            <feMorphology in="SourceAlpha" operator="dilate" radius="6" result="haloAlpha"/>
            <feFlood flood-color="${haloCol}" result="haloCol"/>
            <feComposite in="haloCol" in2="haloAlpha" operator="in" result="halo"/>
            <feMerge>
              <feMergeNode in="halo"/>
              <feMergeNode in="tinted"/>
            </feMerge>
          </filter>
        `;
    }

    function buildStraightFoxM(uid, expr, strokeCol) {
        const mW = 30;
        const xMidLeg = 222;
        const xFootL = xMidLeg - config.slantPx * 0.42;
        const xPeakL = xMidLeg + config.slantPx * 0.58;
        const yPeak = (config.softTip ? 282 : 292) + (expr === 'cry' ? 10 : 0);
        const yVal = 488 + (expr === 'fierce' ? 24 : 0);
        const xPeakR = 1024 - xPeakL, xFootR = 1024 - xFootL;
        const xExtL = xPeakL + (xFootL - xPeakL) * 1.15;
        const yExt = yPeak + (yBase - yPeak) * 1.15;
        const xExtR = 1024 - xExtL;

        const fullD = `M ${xExtL.toFixed(1)} ${yExt.toFixed(1)} L ${xPeakL.toFixed(1)} ${yPeak} L 512 ${yVal} L ${xPeakR.toFixed(1)} ${yPeak} L ${xExtR.toFixed(1)} ${yExt.toFixed(1)}`;
        if (!config.softTip) {
            return `<path d="${fullD}" fill="none" stroke="${strokeCol}" stroke-width="${mW}" stroke-linejoin="miter" stroke-miterlimit="8" clip-path="url(#${uid}-mcut)"/>`;
        }
        const vD = `M ${xPeakL.toFixed(1)} ${yPeak} L 512 ${yVal} L ${xPeakR.toFixed(1)} ${yPeak}`;
        return `
          <g clip-path="url(#${uid}-mcut)">
            <path d="${fullD}" fill="none" stroke="${strokeCol}" stroke-width="${mW}" stroke-linejoin="round"/>
            <g clip-path="url(#${uid}-vclip)">
              <path d="${vD}" fill="none" stroke="${strokeCol}" stroke-width="${mW}" stroke-linejoin="miter" stroke-miterlimit="8"/>
            </g>
          </g>
        `;
    }

    function buildSideLashes(cx, cyLash, dir, kx, ky, col) {
        function p(ox, oy) { return `${(cx - dir * ox * kx).toFixed(1)} ${(cyLash - oy * ky).toFixed(1)}`; }
        return `
          <path d="M ${p(74,134)} C ${p(96,148)}, ${p(110,166)}, ${p(114,184)} C ${p(101,170)}, ${p(85,157)}, ${p(58,148)} Z" fill="${col}"/>
          <path d="M ${p(92,96)} C ${p(111,104)}, ${p(124,118)}, ${p(128,134)} C ${p(114,123)}, ${p(100,114)}, ${p(80,112)} Z" fill="${col}"/>
        `;
    }

    function buildHappyClosedEye(cx, cy, rx, ry, dir, col) {
        const w = rx * 0.88;
        const y0 = cy + ry * 0.14;
        const hOut = ry * 0.88;
        const hIn = ry * 0.44;
        const lx = cx - dir * w * 0.82;
        const ly = y0 - hOut * 0.16;
        const lashD1 = `M ${lx.toFixed(1)} ${ly.toFixed(1)} Q ${(lx - dir * 24).toFixed(1)} ${(ly - 18).toFixed(1)} ${(lx - dir * 34).toFixed(1)} ${(ly - 38).toFixed(1)} Q ${(lx - dir * 18).toFixed(1)} ${(ly - 10).toFixed(1)} ${(lx + dir * 10).toFixed(1)} ${(ly - 12).toFixed(1)} Z`;
        const lashD2 = `M ${(lx - dir * 6).toFixed(1)} ${(ly + 14).toFixed(1)} Q ${(lx - dir * 28).toFixed(1)} ${(ly + 8).toFixed(1)} ${(lx - dir * 40).toFixed(1)} ${(ly - 8).toFixed(1)} Q ${(lx - dir * 22).toFixed(1)} ${(ly + 14).toFixed(1)} ${(lx + dir * 4).toFixed(1)} ${(ly + 4).toFixed(1)} Z`;
        return `
          <path d="M ${(cx - w).toFixed(1)} ${y0.toFixed(1)} Q ${cx.toFixed(1)} ${(y0 - hOut).toFixed(1)} ${(cx + w).toFixed(1)} ${y0.toFixed(1)} Q ${cx.toFixed(1)} ${(y0 - hIn).toFixed(1)} ${(cx - w).toFixed(1)} ${y0.toFixed(1)} Z"
                fill="${col}" stroke="${col}" stroke-width="14" stroke-linejoin="round"/>
          <path d="${lashD1}" fill="${col}"/>
          <path d="${lashD2}" fill="${col}"/>
        `;
    }

    function buildWaggingFingerGlove(col, innerCol, haloCol) {
        const handD = `
          M -34 -8
          C -44 -48, -36 -82, -32 -168
          C -31 -192, -1 -192, 0 -168
          L 0 -98
          C 4 -116, 26 -116, 26 -94
          C 32 -108, 52 -106, 50 -84
          C 66 -92, 70 -50, 38 -8
          Z
        `;
        const cuffD = `M -46 8 C -52 34, 52 34, 46 8 C 42 -8, -42 -8, -46 8 Z`;
        const thumbD = `M -36 -52 C -26 -86, 16 -88, 24 -66 C 28 -50, -6 -40, -32 -44 Z`;
        return `
          <g data-mr="noHand">
            <path d="${handD}" fill="none" stroke="${haloCol}" stroke-width="20" stroke-linejoin="round"/>
            <path d="${cuffD}" fill="none" stroke="${haloCol}" stroke-width="20" stroke-linejoin="round"/>
            <path d="${handD}" fill="${col}"/>
            <path d="M 0 -98 L 0 -64 M 26 -94 L 24 -62 M 48 -84 L 44 -58" fill="none" stroke="${innerCol}" stroke-width="8" stroke-linecap="round"/>
            <path d="${thumbD}" fill="${col}" stroke="${innerCol}" stroke-width="8.5" stroke-linejoin="round"/>
            <path d="${cuffD}" fill="${col}" stroke="${innerCol}" stroke-width="9" stroke-linejoin="round"/>
            <path data-mr="wagArcL" d="M -52 -182 Q -68 -160 -54 -136" fill="none" stroke="${col}" stroke-width="8" stroke-linecap="round" opacity="0.8"/>
            <path data-mr="wagArcR" d="M 20 -182 Q 36 -160 22 -136" fill="none" stroke="${col}" stroke-width="8" stroke-linecap="round" opacity="0.8"/>
          </g>
        `;
    }

    function buildItalianEmojiHand(uid, col) {
        return `
          <g data-mr="itaHand">
            <g filter="url(#${uid}-ita-tint)">
              <text x="8" y="-92" font-size="210" text-anchor="middle" dominant-baseline="central"
                    font-family="'Segoe UI Emoji', 'Apple Color Emoji', 'Noto Color Emoji', sans-serif">🤌</text>
            </g>
            <g data-mr="itaAccents" opacity="0">
              <path d="M -26 -212 Q 12 -232 52 -210" fill="none" stroke="${col}" stroke-width="8" stroke-linecap="round"/>
              <path d="M -10 -232 Q 14 -246 42 -230" fill="none" stroke="${col}" stroke-width="6.5" stroke-linecap="round"/>
            </g>
          </g>
        `;
    }

    function buildSparkPath(s) {
        const q = (s * 0.24).toFixed(1);
        return `M 0 ${-s} Q ${q} ${-q} ${s} 0 Q ${q} ${q} 0 ${s} Q ${-q} ${q} ${-s} 0 Q ${-q} ${-q} 0 ${-s} Z`;
    }

    function buildPupilRightPath(rxP, ryP) {
        const cosT = 0.9510565, sinT = 0.3090170;
        const x1 = (-rxP * cosT).toFixed(2);
        const y1 = (-ryP * sinT).toFixed(2);
        const y2 = (ryP * sinT).toFixed(2);
        const xTip = (rxP * 0.26).toFixed(2);
        return `M ${x1} ${y1} A ${rxP} ${ryP} 0 1 1 ${x1} ${y2} L ${xTip} 0 Z`;
    }

    function buildHeartPath(s) {
        return `M 0 ${(0.96*s).toFixed(1)}
                C ${(-0.16*s).toFixed(1)} ${(0.78*s).toFixed(1)}, ${(-1.14*s).toFixed(1)} ${(0.18*s).toFixed(1)}, ${(-1.14*s).toFixed(1)} ${(-0.42*s).toFixed(1)}
                C ${(-1.14*s).toFixed(1)} ${(-0.96*s).toFixed(1)}, ${(-0.62*s).toFixed(1)} ${(-1.16*s).toFixed(1)}, 0 ${(-0.54*s).toFixed(1)}
                C ${(0.62*s).toFixed(1)} ${(-1.16*s).toFixed(1)}, ${(1.14*s).toFixed(1)} ${(-0.96*s).toFixed(1)}, ${(1.14*s).toFixed(1)} ${(-0.42*s).toFixed(1)}
                C ${(1.14*s).toFixed(1)} ${(0.18*s).toFixed(1)}, ${(0.16*s).toFixed(1)} ${(0.78*s).toFixed(1)}, 0 ${(0.96*s).toFixed(1)} Z`;
    }

    function buildTeardropPath(s) {
        return `M 0 ${(-1.2*s).toFixed(1)} C ${(0.55*s).toFixed(1)} ${(-0.2*s).toFixed(1)}, ${(0.85*s).toFixed(1)} ${(0.35*s).toFixed(1)}, ${(0.85*s).toFixed(1)} ${(0.75*s).toFixed(1)} A ${(0.85*s).toFixed(1)} ${(0.85*s).toFixed(1)} 0 1 1 ${(-0.85*s).toFixed(1)} ${(0.75*s).toFixed(1)} C ${(-0.85*s).toFixed(1)} ${(0.35*s).toFixed(1)}, ${(-0.55*s).toFixed(1)} ${(-0.2*s).toFixed(1)}, 0 ${(-1.2*s).toFixed(1)} Z`;
    }

    function buildEyelidDefsAndBars(uid, expr, cxL, cxR, cy, rx, ry, lidCol) {
        let polyL = `0,0 1024,0 1024,1024 0,1024`;
        let polyR = `0,0 1024,0 1024,1024 0,1024`;
        let bars = '';

        if (expr === 'fierce') {
            const xL1 = cxL - rx * 1.35, yL1 = cy - ry * 0.85;
            const xL2 = cxL + rx * 1.25, yL2 = cy - ry * 0.12;
            const xR1 = cxR - rx * 1.25, yR1 = cy - ry * 0.12;
            const xR2 = cxR + rx * 1.35, yR2 = cy - ry * 0.85;
            polyL = `${xL1},${yL1} ${xL2},${yL2} ${xL2},1024 ${xL1},1024`;
            polyR = `${xR1},${yR1} ${xR2},${yR2} ${xR2},1024 ${xR1},1024`;
            bars = `
              <line x1="${(cxL - rx*1.05).toFixed(1)}" y1="${(cy - ry*0.70).toFixed(1)}" x2="${(cxL + rx*1.05).toFixed(1)}" y2="${(cy - ry*0.18).toFixed(1)}" stroke="${lidCol}" stroke-width="22" stroke-linecap="round"/>
              <line x1="${(cxR - rx*1.05).toFixed(1)}" y1="${(cy - ry*0.18).toFixed(1)}" x2="${(cxR + rx*1.05).toFixed(1)}" y2="${(cy - ry*0.70).toFixed(1)}" stroke="${lidCol}" stroke-width="22" stroke-linecap="round"/>
            `;
        } else if (expr === 'cry') {
            const xL1 = cxL - rx * 1.35, yL1 = cy - ry * 0.18;
            const xL2 = cxL + rx * 1.25, yL2 = cy - ry * 0.86;
            const xR1 = cxR - rx * 1.25, yR1 = cy - ry * 0.86;
            const xR2 = cxR + rx * 1.35, yR2 = cy - ry * 0.18;
            polyL = `${xL1},${yL1} ${xL2},${yL2} ${xL2},1024 ${xL1},1024`;
            polyR = `${xR1},${yR1} ${xR2},${yR2} ${xR2},1024 ${xR1},1024`;
            bars = `
              <line x1="${(cxL - rx*1.06).toFixed(1)}" y1="${(cy - ry*0.26).toFixed(1)}" x2="${(cxL + rx*0.92).toFixed(1)}" y2="${(cy - ry*0.76).toFixed(1)}" stroke="${lidCol}" stroke-width="20" stroke-linecap="round"/>
              <line x1="${(cxR - rx*0.92).toFixed(1)}" y1="${(cy - ry*0.76).toFixed(1)}" x2="${(cxR + rx*1.06).toFixed(1)}" y2="${(cy - ry*0.26).toFixed(1)}" stroke="${lidCol}" stroke-width="20" stroke-linecap="round"/>
            `;
        } else if (expr === 'sleep') {
            const yLid = cy + ry * 0.04;
            polyL = `0,${yLid} 1024,${yLid} 1024,1024 0,1024`;
            polyR = `0,${yLid} 1024,${yLid} 1024,1024 0,1024`;
            bars = `
              <line x1="${(cxL - rx*1.08).toFixed(1)}" y1="${yLid.toFixed(1)}" x2="${(cxL + rx*1.08).toFixed(1)}" y2="${yLid.toFixed(1)}" stroke="${lidCol}" stroke-width="22" stroke-linecap="round"/>
              <line x1="${(cxR - rx*1.08).toFixed(1)}" y1="${yLid.toFixed(1)}" x2="${(cxR + rx*1.08).toFixed(1)}" y2="${yLid.toFixed(1)}" stroke="${lidCol}" stroke-width="22" stroke-linecap="round"/>
            `;
        } else if (expr === 'nono') {
            const yLid = cy - ry * 0.34;
            polyL = `0,${yLid} 1024,${yLid} 1024,1024 0,1024`;
            polyR = `0,${yLid} 1024,${yLid} 1024,1024 0,1024`;
            bars = `
              <line x1="${(cxL - rx*1.04).toFixed(1)}" y1="${yLid.toFixed(1)}" x2="${(cxL + rx*1.04).toFixed(1)}" y2="${yLid.toFixed(1)}" stroke="${lidCol}" stroke-width="21" stroke-linecap="round"/>
              <line x1="${(cxR - rx*1.04).toFixed(1)}" y1="${yLid.toFixed(1)}" x2="${(cxR + rx*1.04).toFixed(1)}" y2="${yLid.toFixed(1)}" stroke="${lidCol}" stroke-width="21" stroke-linecap="round"/>
            `;
        } else if (expr === 'think' || expr === 'italian') {
            const yLidL = cy - ry * (expr === 'italian' ? 0.34 : 0.42);
            polyL = `0,${yLidL} 1024,${yLidL} 1024,1024 0,1024`;
            bars = `<line x1="${(cxL - rx*1.04).toFixed(1)}" y1="${yLidL.toFixed(1)}" x2="${(cxL + rx*1.04).toFixed(1)}" y2="${(yLidL + 14).toFixed(1)}" stroke="${lidCol}" stroke-width="21" stroke-linecap="round"/>`;
        }

        return {
            defs: `<clipPath id="${uid}-lidL"><polygon points="${polyL}"/></clipPath><clipPath id="${uid}-lidR"><polygon points="${polyR}"/></clipPath>`,
            bars
        };
    }

    function getActiveGeometry(expr) {
        const exprEyeBoost = expr === 'shock' ? 1.05 : 1.0;
        const exprPupilMul = expr === 'shock' ? 0.44 : 1.0;
        const scaleP = (config.pupilPct / 100) * exprPupilMul;

        const rx = Math.round(config.eyeRx * exprEyeBoost);
        const ry = Math.round(rx * 1.617);
        const strokeW = 20;
        const cy = yBase - ry - strokeW / 2;
        const halfSep = config.eyeRx + 48;
        const cxL = 512 - halfSep, cxR = 512 + halfSep;

        const rxNeon = rx + 4, ryNeon = ry + 6, cyNeon = yBase - ryNeon;
        const pRx = Math.max(12, Math.round(rx * 0.595 * scaleP));
        const pRy = Math.max(20, Math.round(ry * 0.685 * scaleP));

        return { rx, ry, strokeW, cy, cxL, cxR, rxNeon, ryNeon, cyNeon, pRx, pRy, kx: rx / 112, ky: ry / 190 };
    }

    function buildPupilInnerMarkup(expr, isLeft, pRx, pRy, pupilFill) {
        if (expr === 'love') {
            const hs = Math.max(pRx, config.eyeRx * 0.54);
            return `<g data-mr="${isLeft ? 'hl' : 'hr'}"><path d="${buildHeartPath(hs)}" fill="${pupilFill}"/></g>`;
        }
        if (isLeft) {
            return `<ellipse cx="0" cy="0" rx="${pRx}" ry="${pRy}" fill="${pupilFill}"/>`;
        }
        return `<path d="${buildPupilRightPath(pRx, pRy)}" fill="${pupilFill}"/>`;
    }

    function buildExpressionExtras(expr, cxL, cxR, cy, rx, ry, col) {
        if (expr === 'wink') {
            return `<g data-mr="wspark" transform="translate(${(cxR + rx * 1.16).toFixed(1)}, ${(cy - ry * 0.28).toFixed(1)}) scale(0)" opacity="0"><path d="${buildSparkPath(24)}" fill="${col}"/></g>`;
        }
        if (expr === 'cry') {
            const dTear = buildTeardropPath(18);
            return `
              <g data-mr="tearL" transform="translate(${(cxL - rx*0.62).toFixed(1)}, ${(cy + ry*0.55).toFixed(1)})"><path d="${dTear}" fill="#38bdf8"/></g>
              <g data-mr="tearR" transform="translate(${(cxR + rx*0.62).toFixed(1)}, ${(cy + ry*0.55).toFixed(1)})"><path d="${dTear}" fill="#38bdf8"/></g>
            `;
        }
        if (expr === 'love') {
            return `
              <g data-mr="floatH1" transform="translate(230, 250)"><path d="${buildHeartPath(18)}" fill="#f472b6"/></g>
              <g data-mr="floatH2" transform="translate(796, 240)"><path d="${buildHeartPath(15)}" fill="#f472b6"/></g>
            `;
        }
        if (expr === 'sleep') {
            return `
              <g data-mr="zzz1" fill="${col}" font-weight="800" font-size="42" font-family="sans-serif"><text x="770" y="275">z</text></g>
              <g data-mr="zzz2" fill="${col}" font-weight="800" font-size="56" font-family="sans-serif"><text x="815" y="238">Z</text></g>
            `;
        }
        return '';
    }

    function renderInstanceMarkup(inst) {
        if (!inst || !inst.svg) return;
        syncThemeColors();
        const uid = inst.uid;
        const expr = inst.expr;
        const g = getActiveGeometry(expr);
        const isLightTheme = document.documentElement.getAttribute('data-theme') === 'light';
        const col = isLightTheme ? '#1f2328' : '#d8dce4';
        const scleraFill = isLightTheme ? '#ffffff' : col;
        const scleraStroke = isLightTheme ? ` stroke="${col}" stroke-width="18"` : '';
        const pupilCol = isLightTheme ? '#1f2328' : '#111215';
        const tearHighlightCol = isLightTheme ? '#ffffff' : col;
        const haloCol = inst.isInline ? config.chatBgColor : config.bgColor;
        const glowBlur = inst.isInline ? 4 : 5;
        const glowFilter = (!isLightTheme && config.glowOn) ? `filter: drop-shadow(0 0 ${glowBlur}px ${hexToRgba(col, 0.16)});` : '';

        const cY = g.cyNeon, rX = g.rxNeon, rY = g.ryNeon;
        const clipRx = g.rxNeon - 7, clipRy = g.ryNeon - 9;

        const isLaugh = expr === 'laugh';
        const isWink = expr === 'wink';
        const hideLashesL = expr === 'fierce' || expr === 'sleep' || expr === 'nono' || expr === 'italian';
        const hideLashesR = expr === 'fierce' || expr === 'sleep' || expr === 'nono';

        const mMarkup = buildStraightFoxM(uid, expr, col);
        const { defs: lidDefs, bars: lidBars } = buildEyelidDefsAndBars(uid, expr, g.cxL, g.cxR, cY, rX, rY, col);
        const emojiFilterDef = expr === 'italian' ? buildEmojiTintFilterDef(uid, haloCol) : '';
        const extras = buildExpressionExtras(expr, g.cxL, g.cxR, cY, rX, rY, col);

        let handLayer = '';
        if (expr === 'nono') {
            handLayer = `<g style="${glowFilter}">${buildWaggingFingerGlove(col, isLightTheme ? '#ffffff' : pupilCol, haloCol)}</g>`;
        } else if (expr === 'italian') {
            handLayer = `<g style="${glowFilter}">${buildItalianEmojiHand(uid, col)}</g>`;
        }

        let leftEyeGlow = '', leftPupilLayer = '';
        if (isLaugh) {
            leftEyeGlow = buildHappyClosedEye(g.cxL, cY, rX, rY, 1, col);
        } else {
            const lLashes = hideLashesL ? '' : buildSideLashes(g.cxL, g.cy, 1, g.kx, g.ky, col);
            leftEyeGlow = `<g data-mr="lOpenG" style="transform-origin:${g.cxL}px ${cY}px" clip-path="url(#${uid}-lidL)">${lLashes}<ellipse cx="${g.cxL}" cy="${cY}" rx="${rX}" ry="${rY}" fill="${scleraFill}"${scleraStroke}/></g>`;
            leftPupilLayer = `
              <g data-mr="lOpenP" style="transform-origin:${g.cxL}px ${cY}px" clip-path="url(#${uid}-lidL)">
                <g clip-path="url(#${uid}-el)">
                  <g data-mr="pl" transform="translate(${g.cxL}, ${cY})">${buildPupilInnerMarkup(expr, true, g.pRx, g.pRy, pupilCol)}</g>
                </g>
                ${expr === 'cry' ? `<circle cx="${(g.cxL - g.pRx*0.42).toFixed(1)}" cy="${(cY + g.pRy*0.45).toFixed(1)}" r="10" fill="${tearHighlightCol}" opacity="0.9"/>` : ''}
              </g>
            `;
        }

        let rightEyeGlow = '', rightPupilLayer = '';
        if (isLaugh) {
            rightEyeGlow = buildHappyClosedEye(g.cxR, cY, rX, rY, -1, col);
        } else {
            const rLashes = hideLashesR ? '' : buildSideLashes(g.cxR, g.cy, -1, g.kx, g.ky, col);
            const winkArch = isWink
                ? `<g data-mr="rWinkArch" style="transform-origin:${g.cxR}px ${cY}px" opacity="0">${buildHappyClosedEye(g.cxR, cY, rX, rY, -1, col)}</g>`
                : '';
            rightEyeGlow = `
              <g data-mr="rOpenG" style="transform-origin:${g.cxR}px ${cY}px" clip-path="url(#${uid}-lidR)">
                ${rLashes}
                <ellipse cx="${g.cxR}" cy="${cY}" rx="${rX}" ry="${rY}" fill="${scleraFill}"${scleraStroke}/>
              </g>
              ${winkArch}
            `;
            rightPupilLayer = `
              <g data-mr="rOpenP" style="transform-origin:${g.cxR}px ${cY}px" clip-path="url(#${uid}-lidR)">
                <g clip-path="url(#${uid}-er)">
                  <g data-mr="pr" transform="translate(${g.cxR}, ${cY})">${buildPupilInnerMarkup(expr, false, g.pRx, g.pRy, pupilCol)}</g>
                </g>
                ${expr === 'cry' ? `<circle cx="${(g.cxR + g.pRx*0.42).toFixed(1)}" cy="${(cY + g.pRy*0.45).toFixed(1)}" r="10" fill="${tearHighlightCol}" opacity="0.9"/>` : ''}
              </g>
            `;
        }

        inst.svg.innerHTML = `
          <defs>
            <clipPath id="${uid}-mcut"><rect x="0" y="0" width="1024" height="${yBase}"/></clipPath>
            <clipPath id="${uid}-vclip"><rect x="442" y="428" width="140" height="175"/></clipPath>
            <clipPath id="${uid}-el"><ellipse cx="${g.cxL}" cy="${cY}" rx="${clipRx}" ry="${clipRy}"/></clipPath>
            <clipPath id="${uid}-er"><ellipse cx="${g.cxR}" cy="${cY}" rx="${clipRx}" ry="${clipRy}"/></clipPath>
            ${lidDefs}
            ${emojiFilterDef}
          </defs>
          <g data-mr="whole" style="transform-origin: 512px 540px;">
            <g data-mr="mgroup" style="${glowFilter} transform-origin: 512px 500px;">
              ${mMarkup}
            </g>
            <g data-mr="blinkG" style="${glowFilter} transform-origin: 512px ${cY}px;">
              ${leftEyeGlow}
              ${rightEyeGlow}
              ${lidBars}
            </g>
            <g data-mr="blinkP" style="transform-origin: 512px ${cY}px;">
              ${leftPupilLayer}
              ${rightPupilLayer}
            </g>
            <g style="${glowFilter}">
              ${extras}
            </g>
          </g>
          ${handLayer}
        `;

        const refs = {};
        inst.svg.querySelectorAll('[data-mr]').forEach(el => {
            refs[el.getAttribute('data-mr')] = el;
        });
        inst.refs = refs;
        inst.settled = false;
    }

    function triggerBlink(allowDouble = false) {
        if (headerInst.blinking || headerInst.expr === 'laugh' || headerInst.expr === 'sleep' || headerInst.expr === 'wink') return;
        headerInst.blinking = true;
        const start = performance.now(), dur = 185;
        function step(now) {
            const t = Math.min(1, (now - start) / dur);
            headerInst.blinkScale = t < 0.45 ? 1 - (t / 0.45) * 0.92 : 0.08 + ((t - 0.45) / 0.55) * 0.92;
            if (t < 1) {
                requestAnimationFrame(step);
            } else {
                headerInst.blinkScale = 1.0;
                headerInst.blinking = false;
                if (allowDouble && Math.random() < 0.18) {
                    setTimeout(() => triggerBlink(false), 140);
                }
            }
        }
        requestAnimationFrame(step);
    }

    function scheduleNextHumanBlink() {
        if (humanBlinkTimer) clearTimeout(humanBlinkTimer);
        const nextDelayMs = 2400 + Math.random() * 4200;
        humanBlinkTimer = setTimeout(() => {
            if (!document.hidden && headerInst.expr === 'normal') {
                triggerBlink(true);
            }
            scheduleNextHumanBlink();
        }, nextDelayMs);
    }

    function express(rawExpr, durationSec = 6) {
        const norm = normalizeExpressionName(rawExpr);
        if (exprResetTimer) {
            clearTimeout(exprResetTimer);
            exprResetTimer = null;
        }
        if (norm === 'blink') {
            if (headerInst.expr !== 'normal') {
                headerInst.expr = 'normal';
                renderInstanceMarkup(headerInst);
            }
            triggerBlink(true);
            return 'blink';
        }
        headerInst.expr = norm;
        headerInst.exprStart = performance.now();
        renderInstanceMarkup(headerInst);

        if (norm !== 'normal') {
            const sec = (typeof durationSec === 'number' && !isNaN(durationSec) && durationSec > 0)
                ? Math.min(Math.max(durationSec, 2), 30)
                : 6;
            exprResetTimer = setTimeout(() => {
                headerInst.expr = 'normal';
                exprResetTimer = null;
                renderInstanceMarkup(headerInst);
            }, sec * 1000);
        }
        return norm;
    }

    function computeWinkNodState(elapsedSec) {
        const u = elapsedSec % 2.35;
        const closeIn = smoothstep(0.04, 0.16, u);
        const openOut = 1 - smoothstep(1.02, 1.18, u);
        const winkAmt = closeIn * openOut;

        let headY = 0, headX = 0, headRot = 0, headScaleY = 1.0, mExtraParallaxY = 0, leftBounceScale = 1.0;
        if (u < 0.11) {
            const p = Math.sin((u / 0.11) * Math.PI * 0.5);
            headY = -9 * p; headRot = 1.8 * p; mExtraParallaxY = -4 * p;
        } else if (u < 0.46) {
            const p = smoothstep(0.11, 0.34, u);
            const settle = smoothstep(0.34, 0.46, u);
            const nod = p - 0.38 * settle;
            headY = -9 * (1 - smoothstep(0.11, 0.20, u)) + 24 * nod;
            headX = 6 * nod;
            headRot = 1.8 * (1 - smoothstep(0.11, 0.20, u)) - 4.8 * nod;
            headScaleY = 1 - 0.042 * nod;
            mExtraParallaxY = 13 * nod;
            leftBounceScale = 1 + 0.035 * Math.sin(p * Math.PI);
        } else if (u < 0.78) {
            const p2 = Math.sin(((u - 0.46) / 0.32) * Math.PI);
            const base = 0.62 * (1 - smoothstep(0.62, 0.78, u));
            const nod2 = base + 0.32 * p2;
            headY = 24 * nod2; headX = 6 * nod2; headRot = -4.8 * nod2;
            headScaleY = 1 - 0.035 * nod2; mExtraParallaxY = 12 * nod2;
        } else if (u < 1.25) {
            const rem = 1 - smoothstep(0.78, 1.18, u);
            headY = 6 * rem; headRot = -1.4 * rem; mExtraParallaxY = 3 * rem;
        } else {
            headY = Math.sin((u - 1.25) * 2.8) * 2.5;
        }

        let sparkScale = 0, sparkRot = 0, sparkOpacity = 0;
        if (u > 0.14 && u < 0.70) {
            const sp = (u - 0.14) / 0.56;
            sparkOpacity = Math.sin(sp * Math.PI);
            sparkScale = 0.45 + Math.sin(sp * Math.PI) * 0.65;
            sparkRot = -25 + sp * 70;
        }
        return { winkAmt, headX, headY, headRot, headScaleY, mExtraParallaxY, leftBounceScale, sparkScale, sparkRot, sparkOpacity };
    }

    function computeItalianState(elapsedSec) {
        const u = elapsedSec % 1.95;
        let chop = 0;
        if (u < 1.26) {
            const s = Math.sin((u / 1.26) * Math.PI * 3);
            chop = Math.pow(Math.abs(s), 0.75);
        }
        return {
            handRot: -6 - chop * 20,
            handX: 835 - chop * 16,
            handY: 762 + chop * 24,
            accentOp: chop > 0.55 ? ((chop - 0.55) / 0.45) : 0,
            headX: -54 - chop * 6,
            headY: -4 + chop * 8,
            headRot: -4.2 - chop * 1.8,
            mExtraY: -8 + chop * 5
        };
    }

    function tickInstance(inst, now, resting) {
        if (!inst || !inst.svg) return;
        const r = inst.refs || {};
        const expr = inst.expr;
        const t = resting ? 0.42 : (now * 0.001);
        let exprElapsed = (now - inst.exprStart) * 0.001;
        if (resting) {
            if (expr === 'wink') exprElapsed = 0.34;
            else if (expr === 'nono') exprElapsed = 0.16;
            else if (expr === 'italian') exprElapsed = 0.21;
            else exprElapsed = 0.0;
        }

        let goalX = inst.isInline ? 0.18 : targetNormX;
        let goalY = inst.isInline ? 0.0 : targetNormY;
        if (expr === 'think') {
            goalX = resting ? 0.52 : (Math.sin(t * 1.6) * 0.72);
            goalY = resting ? -0.60 : (-0.62 + Math.cos(t * 3.2) * 0.1);
        } else if (expr === 'nono') {
            goalX = resting ? -0.32 : (Math.sin(exprElapsed * 12.5) * 0.65);
            goalY = 0.08;
        } else if (expr === 'italian') {
            goalX = 0.38;
            goalY = -0.06;
        } else if (expr === 'cry') {
            goalX = (inst.isInline ? 0.1 : targetNormX) * 0.35;
            goalY = 0.35;
        } else if (expr === 'sleep') {
            goalX = 0.0;
            goalY = 0.45;
        }

        if (resting) {
            inst.curNormX = goalX;
            inst.curNormY = goalY;
        } else {
            inst.curNormX += (goalX - inst.curNormX) * 0.18;
            inst.curNormY += (goalY - inst.curNormY) * 0.18;
        }

        const g = getActiveGeometry(expr);
        const boundRx = g.rxNeon - 10;
        const boundRy = g.ryNeon - 14;
        const centerY = g.cyNeon;

        const maxDx = Math.max(4, boundRx - g.pRx);
        const maxDy = Math.max(6, boundRy - g.pRy);

        let jitX = 0, jitY = 0;
        if (!resting) {
            if (expr === 'shock') {
                jitX = Math.sin(t * 55) * 3.2;
                jitY = Math.cos(t * 63) * 3.2;
            } else if (expr === 'cry') {
                jitX = Math.sin(t * 32) * 1.8;
                jitY = Math.cos(t * 27) * 1.5;
            }
        }

        const dx = inst.curNormX * maxDx + jitX;
        const dy = inst.curNormY * maxDy + jitY;

        let mTrans = '';
        let wholeTrans = '';
        let winkState = null;
        let itaState = null;

        if (expr === 'wink') {
            winkState = computeWinkNodState(exprElapsed);
            wholeTrans = `translate(${winkState.headX.toFixed(1)}px, ${winkState.headY.toFixed(1)}px) rotate(${winkState.headRot.toFixed(2)}deg) scale(1, ${winkState.headScaleY.toFixed(3)})`;
            mTrans = `translate(0px, ${winkState.mExtraParallaxY.toFixed(1)}px)`;
        } else if (expr === 'nono') {
            if (resting) {
                wholeTrans = `translate(-6px, 0px) rotate(-1.2deg)`;
            } else {
                const uNo = exprElapsed % 1.85;
                const env = uNo < 1.25 ? Math.sin((uNo / 1.25) * Math.PI) : 0;
                const shakeX = Math.sin(uNo * 17.5) * 26 * (0.25 + 0.75 * env);
                const shakeRot = Math.sin(uNo * 17.5) * 3.2 * (0.25 + 0.75 * env);
                wholeTrans = `translate(${shakeX.toFixed(1)}px, 0px) rotate(${shakeRot.toFixed(2)}deg)`;
            }
        } else if (expr === 'italian') {
            itaState = computeItalianState(exprElapsed);
            wholeTrans = `translate(${itaState.headX.toFixed(1)}px, ${itaState.headY.toFixed(1)}px) rotate(${itaState.headRot.toFixed(2)}deg)`;
            mTrans = `translate(0px, ${itaState.mExtraY.toFixed(1)}px)`;
        } else if (expr === 'laugh') {
            const bounce = resting ? -4 : (-Math.abs(Math.sin(t * 10.5)) * 18);
            const sq = resting ? 1.01 : (1 + Math.abs(Math.sin(t * 10.5)) * 0.035);
            wholeTrans = `translate(0px, ${bounce.toFixed(1)}px) scale(${sq.toFixed(3)}, ${(2 - sq).toFixed(3)})`;
            mTrans = `translate(0px, ${(bounce * 0.35).toFixed(1)}px)`;
        } else if (expr === 'shock') {
            mTrans = `translate(0px, -22px)`;
        } else if (expr === 'think') {
            mTrans = `rotate(2.4deg) translate(0px, -6px)`;
        } else if (expr === 'fierce') {
            mTrans = `translate(0px, 8px)`;
        } else if (expr === 'sleep') {
            const breath = resting ? 0 : (Math.sin(t * 1.8) * 5);
            wholeTrans = `translate(0px, ${breath.toFixed(1)}px)`;
        }

        const beatPhase = (t * 2.1) % 1;
        const heartPulse = expr === 'love'
            ? (resting ? 1.06 : (1 + (beatPhase < 0.14 ? Math.sin((beatPhase / 0.14) * Math.PI) * 0.22 : (beatPhase > 0.22 && beatPhase < 0.36 ? Math.sin(((beatPhase - 0.22) / 0.14) * Math.PI) * 0.15 : 0))))
            : 1;

        if (r.whole) r.whole.style.transform = wholeTrans;
        if (r.mgroup) r.mgroup.style.transform = mTrans;
        if (r.pl) r.pl.setAttribute('transform', `translate(${(g.cxL + dx).toFixed(2)}, ${(centerY + dy).toFixed(2)})`);
        if (r.pr) r.pr.setAttribute('transform', `translate(${(g.cxR + dx).toFixed(2)}, ${(centerY + dy).toFixed(2)})`);

        if (expr === 'nono') {
            const wagSin = resting ? -0.48 : Math.sin(exprElapsed * 15.5);
            if (r.noHand) r.noHand.setAttribute('transform', `translate(530, 792) rotate(${(wagSin * 24).toFixed(1)}) scale(1.12)`);
            if (r.wagArcL) r.wagArcL.setAttribute('opacity', resting ? '0.45' : (wagSin > 0.2 ? '0.85' : '0.12'));
            if (r.wagArcR) r.wagArcR.setAttribute('opacity', resting ? '0.45' : (wagSin < -0.2 ? '0.85' : '0.12'));
        }

        if (itaState) {
            if (r.itaHand) r.itaHand.setAttribute('transform', `translate(${itaState.handX.toFixed(1)}, ${itaState.handY.toFixed(1)}) rotate(${itaState.handRot.toFixed(1)})`);
            if (r.itaAccents) r.itaAccents.setAttribute('opacity', resting ? '0.65' : itaState.accentOp.toFixed(2));
        }

        if (winkState) {
            if (winkState.winkAmt > 0.62) {
                if (r.rOpenG) r.rOpenG.setAttribute('opacity', '0');
                if (r.rOpenP) r.rOpenP.setAttribute('opacity', '0');
                if (r.rWinkArch) {
                    const sqX = 1 + 0.06 * winkState.winkAmt;
                    const sqY = 0.88 + 0.12 * winkState.winkAmt;
                    r.rWinkArch.setAttribute('opacity', '1');
                    r.rWinkArch.style.transform = `scale(${sqX.toFixed(3)}, ${sqY.toFixed(3)})`;
                }
            } else {
                const openSy = Math.max(0.08, 1 - (winkState.winkAmt / 0.62) * 0.90);
                if (r.rOpenG) { r.rOpenG.setAttribute('opacity', '1'); r.rOpenG.style.transform = `scale(1, ${openSy.toFixed(3)})`; }
                if (r.rOpenP) { r.rOpenP.setAttribute('opacity', '1'); r.rOpenP.style.transform = `scale(1, ${openSy.toFixed(3)})`; }
                if (r.rWinkArch) r.rWinkArch.setAttribute('opacity', '0');
            }
            if (r.lOpenG) r.lOpenG.style.transform = `scale(${winkState.leftBounceScale.toFixed(3)})`;
            if (r.wspark) {
                r.wspark.setAttribute('opacity', winkState.sparkOpacity.toFixed(2));
                r.wspark.setAttribute('transform', `translate(${(g.cxR + g.rxNeon * 1.15).toFixed(1)}, ${(centerY - g.ryNeon * 0.30).toFixed(1)}) rotate(${winkState.sparkRot.toFixed(1)}) scale(${winkState.sparkScale.toFixed(2)})`);
            }
        }

        if (expr === 'love') {
            if (r.hl) r.hl.setAttribute('transform', `scale(${heartPulse.toFixed(3)})`);
            if (r.hr) r.hr.setAttribute('transform', `scale(${heartPulse.toFixed(3)})`);
            const p1 = resting ? 0.45 : ((t * 0.7) % 1);
            const p2 = resting ? 0.68 : (((t * 0.7) + 0.5) % 1);
            if (r.floatH1) {
                r.floatH1.setAttribute('transform', `translate(226, ${(265 - p1 * 55).toFixed(1)}) scale(${(0.7 + p1 * 0.4).toFixed(2)})`);
                r.floatH1.setAttribute('opacity', `${Math.sin(p1 * Math.PI).toFixed(2)}`);
            }
            if (r.floatH2) {
                r.floatH2.setAttribute('transform', `translate(798, ${(258 - p2 * 55).toFixed(1)}) scale(${(0.7 + p2 * 0.4).toFixed(2)})`);
                r.floatH2.setAttribute('opacity', `${Math.sin(p2 * Math.PI).toFixed(2)}`);
            }
        }

        if (expr === 'cry') {
            const pL = resting ? 0.42 : ((t * 1.15) % 1);
            const pR = resting ? 0.68 : (((t * 1.15) + 0.48) % 1);
            if (r.tearL) {
                r.tearL.setAttribute('transform', `translate(${(g.cxL - g.rxNeon * 0.65).toFixed(1)}, ${(centerY + g.ryNeon * 0.35 + pL * 140).toFixed(1)}) scale(${(0.75 + pL * 0.3).toFixed(2)})`);
                r.tearL.setAttribute('opacity', `${Math.sin(pL * Math.PI).toFixed(2)}`);
            }
            if (r.tearR) {
                r.tearR.setAttribute('transform', `translate(${(g.cxR + g.rxNeon * 0.65).toFixed(1)}, ${(centerY + g.ryNeon * 0.35 + pR * 140).toFixed(1)}) scale(${(0.75 + pR * 0.3).toFixed(2)})`);
                r.tearR.setAttribute('opacity', `${Math.sin(pR * Math.PI).toFixed(2)}`);
            }
        }

        if (expr === 'sleep') {
            const pz1 = resting ? 0.42 : ((t * 0.55) % 1);
            const pz2 = resting ? 0.68 : (((t * 0.55) + 0.5) % 1);
            if (r.zzz1) {
                r.zzz1.setAttribute('transform', `translate(${(pz1 * 18).toFixed(1)}, ${(-pz1 * 36).toFixed(1)})`);
                r.zzz1.setAttribute('opacity', `${Math.sin(pz1 * Math.PI).toFixed(2)}`);
            }
            if (r.zzz2) {
                r.zzz2.setAttribute('transform', `translate(${(pz2 * 22).toFixed(1)}, ${(-pz2 * 42).toFixed(1)})`);
                r.zzz2.setAttribute('opacity', `${Math.sin(pz2 * Math.PI).toFixed(2)}`);
            }
        }

        if (r.blinkG) r.blinkG.style.transform = `scaleY(${inst.blinkScale.toFixed(3)})`;
        if (r.blinkP) r.blinkP.style.transform = `scaleY(${inst.blinkScale.toFixed(3)})`;
    }

    function tick(now) {
        if (headerInst.svg) {
            tickInstance(headerInst, now, false);
        }
        if (inlineInstances.size > 0) {
            for (const inst of inlineInstances) {
                if (!inst.svg || !inst.svg.isConnected) {
                    if (now - inst.lastSeenConnected > 15000) {
                        inlineInstances.delete(inst);
                    }
                    continue;
                }
                inst.lastSeenConnected = now;
                if (now < inst.activeUntil || inst.hovered) {
                    inst.settled = false;
                    tickInstance(inst, now, false);
                } else if (!inst.settled) {
                    tickInstance(inst, now, true);
                    inst.settled = true;
                }
            }
        }
        requestAnimationFrame(tick);
    }

    function createInlineBadge(rawExpr, mode = 'flow') {
        const expr = normalizeExpressionName(rawExpr);
        const uid = 'mi' + (++inlineSeq);
        const span = document.createElement('span');
        span.className = `minnie-inline-expr minnie-inline-${mode}`;
        span.setAttribute('aria-hidden', 'true');
        span.title = `Minnie (${expr}) — click to replay`;

        const svgNS = 'http://www.w3.org/2000/svg';
        const svg = document.createElementNS(svgNS, 'svg');
        svg.setAttribute('viewBox', '115 205 794 635');
        svg.setAttribute('class', 'minnie-inline-svg');
        span.appendChild(svg);

        const now = performance.now();
        const inst = {
            uid,
            svg,
            isInline: true,
            expr,
            exprStart: now,
            activeUntil: now + 8500,
            curNormX: 0.18,
            curNormY: 0.0,
            blinkScale: 1.0,
            blinking: false,
            hovered: false,
            settled: false,
            lastSeenConnected: now,
            refs: {}
        };

        renderInstanceMarkup(inst);
        tickInstance(inst, now, false);
        inlineInstances.add(inst);

        span.addEventListener('pointerenter', () => {
            inst.hovered = true;
            inst.settled = false;
            inst.exprStart = performance.now();
        });
        span.addEventListener('pointerleave', () => {
            inst.hovered = false;
            inst.activeUntil = performance.now() + 1800;
        });
        span.addEventListener('click', (e) => {
            e.stopPropagation();
            const tNow = performance.now();
            inst.exprStart = tNow;
            inst.activeUntil = tNow + 6500;
            inst.settled = false;
            express(expr, 5);
        });

        span._minnieInst = inst;
        return span;
    }

    function transformOutsideCodeBlocks(rawText, fn) {
        if (!rawText || typeof rawText !== 'string') return '';
        const parts = rawText.split(/(```[\s\S]*?(?:```|$)|`[^`\n]+`)/g);
        let out = '';
        for (let i = 0; i < parts.length; i++) {
            if (i % 2 === 1) {
                out += parts[i];
            } else {
                out += fn(parts[i], i === parts.length - 1);
            }
        }
        return out;
    }

    const COMPLETE_MINNIE_TAG_RE = /(?:\[\[\s*minnie\s*:\s*([a-zA-Z_-]+)\s*\]\]|\[\s*minnie\s*:\s*([a-zA-Z_-]+)\s*\]|<\s*minnie\s*:\s*([a-zA-Z_-]+)\s*\/?>)/gi;
    const TRAILING_PARTIAL_MINNIE_TAG_RE = /(?:\[\[\s*(?:m(?:i(?:n(?:n(?:i(?:e(?:\s*:\s*[a-zA-Z_-]*)?)?)?)?)?)?)?\s*\]?|\[\s*minnie(?:\s*:\s*[a-zA-Z_-]*)?|<\s*minnie(?:\s*:\s*[a-zA-Z_-]*)?\s*\/?)$/i;

    function extractInlineExpressions(rawText) {
        const found = [];
        if (!rawText || typeof rawText !== 'string') return found;
        transformOutsideCodeBlocks(rawText, (seg) => {
            COMPLETE_MINNIE_TAG_RE.lastIndex = 0;
            let m;
            while ((m = COMPLETE_MINNIE_TAG_RE.exec(seg)) !== null) {
                const rawName = m[1] || m[2] || m[3];
                if (rawName) found.push(normalizeExpressionName(rawName));
            }
            return seg;
        });
        return found;
    }

    function stripInlineExpressions(rawText) {
        return transformOutsideCodeBlocks(rawText, (seg, isLast) => {
            let s = seg.replace(COMPLETE_MINNIE_TAG_RE, '');
            if (isLast) s = s.replace(TRAILING_PARTIAL_MINNIE_TAG_RE, '');
            return s;
        });
    }

    function prepareMarkdownWithSlots(rawText) {
        if (!rawText || typeof rawText !== 'string') return '';
        let slotIdx = 0;
        return transformOutsideCodeBlocks(rawText, (seg, isLast) => {
            let s = seg;
            if (isLast) {
                s = s.replace(TRAILING_PARTIAL_MINNIE_TAG_RE, '');
            }
            return s.replace(COMPLETE_MINNIE_TAG_RE, (fullMatch, g1, g2, g3, offset, wholeSeg) => {
                const expr = normalizeExpressionName(g1 || g2 || g3 || 'wink');
                const before = wholeSeg.slice(0, offset);
                const lastParaBreak = before.lastIndexOf('\n\n');
                const sinceBreak = lastParaBreak === -1 ? before : before.slice(lastParaBreak + 2);
                const isLead = sinceBreak.trim().length === 0;
                const idx = slotIdx++;
                return `<span class="minnie-inline-slot" data-minnie-slot="${idx}" data-minnie-expr="${expr}" data-minnie-lead="${isLead ? '1' : '0'}"></span>`;
            });
        });
    }

    function hydrateInlineSlots(containerEl) {
        if (!containerEl) return;
        const slots = containerEl.querySelectorAll('.minnie-inline-slot');
        if (!slots.length) return;
        if (!containerEl._minnieLiveCache) {
            containerEl._minnieLiveCache = new Map();
        }
        const cache = containerEl._minnieLiveCache;

        slots.forEach(slotEl => {
            const slotIdx = slotEl.getAttribute('data-minnie-slot') || '0';
            const expr = slotEl.getAttribute('data-minnie-expr') || 'wink';
            const isLead = slotEl.getAttribute('data-minnie-lead') === '1';

            let isSolo = false;
            const parent = slotEl.parentElement;
            if (parent && parent.tagName === 'P') {
                const siblingText = Array.from(parent.childNodes)
                    .filter(n => n !== slotEl)
                    .map(n => n.textContent || '')
                    .join('')
                    .trim();
                const otherEls = Array.from(parent.children).filter(el => el !== slotEl && el.tagName !== 'BR');
                if (siblingText.length === 0 && otherEls.length === 0) {
                    isSolo = true;
                }
            }
            const mode = (isSolo || isLead) ? 'lead' : 'flow';
            const key = `${slotIdx}:${expr}`;

            let badge = cache.get(key);
            if (badge) {
                badge.className = `minnie-inline-expr minnie-inline-${mode}`;
            } else {
                badge = createInlineBadge(expr, mode);
                cache.set(key, badge);
            }

            // If the LLM placed [[minnie:expr]] on its own paragraph above or below text, merge it inline!
            if (isSolo && parent) {
                const nextEl = parent.nextElementSibling;
                const prevEl = parent.previousElementSibling;
                let inlineHost = null;
                let prependToHost = true;

                if (nextEl) {
                    if (/^(?:P|H[1-6]|BLOCKQUOTE)$/.test(nextEl.tagName)) {
                        inlineHost = (nextEl.tagName === 'BLOCKQUOTE' && nextEl.firstElementChild) ? nextEl.firstElementChild : nextEl;
                        prependToHost = true;
                    } else if ((nextEl.tagName === 'UL' || nextEl.tagName === 'OL') && nextEl.firstElementChild) {
                        inlineHost = nextEl.firstElementChild;
                        prependToHost = true;
                    }
                } else if (prevEl && /^(?:P|H[1-6])$/.test(prevEl.tagName)) {
                    inlineHost = prevEl;
                    prependToHost = false;
                }

                if (inlineHost) {
                    if (prependToHost) {
                        inlineHost.insertBefore(document.createTextNode(' '), inlineHost.firstChild);
                        inlineHost.insertBefore(badge, inlineHost.firstChild);
                    } else {
                        badge.className = 'minnie-inline-expr minnie-inline-flow';
                        inlineHost.appendChild(document.createTextNode(' '));
                        inlineHost.appendChild(badge);
                    }
                    parent.remove();
                    return;
                }
            }

            slotEl.replaceWith(badge);

            // Also strip any immediate line-break (<br>) after a leading inline Minnie badge so text stays on the same line
            let sib = badge.nextSibling;
            while (sib && sib.nodeType === Node.TEXT_NODE && !(sib.nodeValue || '').trim()) {
                sib = sib.nextSibling;
            }
            if (sib && sib.nodeType === Node.ELEMENT_NODE && sib.tagName === 'BR') {
                sib.remove();
                if (!badge.nextSibling || badge.nextSibling.nodeType !== Node.TEXT_NODE || !/^\s/.test(badge.nextSibling.nodeValue || '')) {
                    badge.after(document.createTextNode(' '));
                }
            }
        });
    }

    if (svgEl) {
        window.addEventListener('pointermove', (e) => {
            const rect = svgEl.getBoundingClientRect();
            if (!rect.width) return;
            const rawX = (e.clientX - (rect.left + rect.width * 0.5)) / 360;
            const rawY = (e.clientY - (rect.top + rect.height * 0.62)) / 300;
            const mag = Math.hypot(rawX, rawY);
            const scale = mag > 1 ? 1 / mag : 1;
            targetNormX = rawX * scale;
            targetNormY = rawY * scale;
        }, { passive: true });

        document.addEventListener('mouseleave', () => {
            targetNormX = 0.0;
            targetNormY = 0.08;
        });

        if (brandWrap) {
            brandWrap.addEventListener('click', () => {
                if (headerInst.expr === 'normal') triggerBlink(false);
                else headerInst.exprStart = performance.now();
            });
        }

        renderInstanceMarkup(headerInst);
        scheduleNextHumanBlink();
    }
    requestAnimationFrame(tick);

    function refreshTheme() {
        const now = performance.now();
        if (svgEl) {
            renderInstanceMarkup(headerInst);
            tickInstance(headerInst, now, false);
        }
        for (const inst of inlineInstances) {
            if (inst && inst.svg && inst.svg.isConnected) {
                renderInstanceMarkup(inst);
                tickInstance(inst, now, now >= inst.activeUntil && !inst.hovered);
            }
        }
    }

    return {
        express,
        refreshTheme,
        blink: () => triggerBlink(false),
        getExpression: () => headerInst.expr,
        normalize: normalizeExpressionName,
        createInlineBadge,
        extractInlineExpressions,
        stripInlineExpressions,
        prepareMarkdownWithSlots,
        hydrateInlineSlots
    };
})();
window.MinnieAvatar = MinnieAvatar;

// ── UI Theme Switcher (Dark & Light) ──
function getUiTheme() {
    const attr = document.documentElement.getAttribute('data-theme');
    if (attr === 'light' || attr === 'dark') return attr;
    try {
        return localStorage.getItem('moecher_ui_theme') === 'light' ? 'light' : 'dark';
    } catch (_) {
        return 'dark';
    }
}

function syncUiThemeControls(theme) {
    const isLight = (theme === 'light');
    const topIcon = document.getElementById('theme-toggle-icon');
    const topBtn = document.getElementById('theme-toggle-btn');
    if (topIcon) {
        topIcon.textContent = isLight ? 'dark_mode' : 'light_mode';
    }
    if (topBtn) {
        topBtn.title = isLight ? 'Switch to Dark theme' : 'Switch to Light theme';
    }
    const btnDark = document.getElementById('theme-btn-dark');
    const btnLight = document.getElementById('theme-btn-light');
    if (btnDark) btnDark.classList.toggle('active', !isLight);
    if (btnLight) btnLight.classList.toggle('active', isLight);
}

function setUiTheme(theme) {
    const resolved = (theme === 'light') ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', resolved);
    try {
        localStorage.setItem('moecher_ui_theme', resolved);
    } catch (_) {}
    syncUiThemeControls(resolved);
    if (window.MinnieAvatar && typeof window.MinnieAvatar.refreshTheme === 'function') {
        window.MinnieAvatar.refreshTheme();
    }
    if (typeof ThreeStudio !== 'undefined' && typeof ThreeStudio.syncViewportTheme === 'function') {
        ThreeStudio.syncViewportTheme();
    }
}

function toggleUiTheme() {
    setUiTheme(getUiTheme() === 'light' ? 'dark' : 'light');
}

document.addEventListener('DOMContentLoaded', () => {
    syncUiThemeControls(getUiTheme());
    if (window.MinnieAvatar && typeof window.MinnieAvatar.refreshTheme === 'function') {
        window.MinnieAvatar.refreshTheme();
    }
});

// Clean up any legacy Service Worker interceptors
function initProxyServiceWorker() {
    if ('serviceWorker' in navigator) {
        navigator.serviceWorker.getRegistrations().then(registrations => {
            for (const r of registrations) {
                r.unregister();
            }
        }).catch(err => {
            console.debug('[SW] ServiceWorker unregister error:', err);
        });
    }
}

// ── Model Selector, Hybrid Cloud APIs & Dropdown ──────────────────────────────

let currentModelId = "deepseek-v4-flash";
let currentModelName = "DeepSeek V4-Flash";
let currentModelData = null;
let localGpuModelData = null;
let currentLlmProvider = "local";
let selectedFormLlmProvider = "local";
let llmProviderSettings = {
    active_provider: "local",
    google_auth_mode: "api_key",
    gemini_cli_installed: false,
    gemini_cli_authenticated: false,
    gemini_cli_email: "",
    gemini_model: "gemini-3.8-flash",
    gemini_api_key_set: false,
    gemini_api_key_masked: "",
    claude_model: "claude-sonnet-4-20250514",
    claude_api_key_set: false,
    claude_api_key_masked: "",
    openai_model: "gpt-4o",
    openai_base_url: "https://api.openai.com/v1",
    openai_api_key_set: false,
    openai_api_key_masked: "",
    hybrid_local_zdb: true
};
let selectedGoogleAuthMode = "api_key";
let geminiCliPollTimer = null;

function setGoogleAuthModeUI(mode) {
    selectedGoogleAuthMode = (mode === 'gemini_cli') ? 'gemini_cli' : 'api_key';
    llmProviderSettings.google_auth_mode = selectedGoogleAuthMode;
    const btnApiKey = document.getElementById('google-auth-mode-apikey');
    const btnCli = document.getElementById('google-auth-mode-cli');
    const panelApiKey = document.getElementById('google-auth-panel-apikey');
    const panelCli = document.getElementById('google-auth-panel-cli');
    const isCli = (selectedGoogleAuthMode === 'gemini_cli');

    if (btnApiKey) {
        btnApiKey.style.borderColor = !isCli ? 'var(--accent)' : 'var(--border-strong)';
        btnApiKey.style.background = !isCli ? 'var(--accent-soft)' : 'var(--bg-input)';
    }
    if (btnCli) {
        btnCli.style.borderColor = isCli ? 'var(--accent)' : 'var(--border-strong)';
        btnCli.style.background = isCli ? 'var(--accent-soft)' : 'var(--bg-input)';
    }
    if (panelApiKey) panelApiKey.style.display = !isCli ? '' : 'none';
    if (panelCli) panelCli.style.display = isCli ? '' : 'none';
}

function updateGeminiCliBadgeUI() {
    const badge = document.getElementById('gemini-cli-auth-badge');
    const loginBtn = document.getElementById('gemini-cli-login-btn');
    const logoutBtn = document.getElementById('gemini-cli-logout-btn');
    const runtimePill = document.getElementById('gemini-cli-runtime-pill');
    const urlBox = document.getElementById('gemini-cli-auth-url-box');

    const authed = !!llmProviderSettings.gemini_cli_authenticated;
    const email = llmProviderSettings.gemini_cli_email || '';
    const installed = !!llmProviderSettings.gemini_cli_installed;

    if (runtimePill) {
        runtimePill.textContent = installed ? '✓ Runtime Ready' : 'Auto-Bootstrap';
    }
    if (badge) {
        if (authed) {
            badge.textContent = email ? `✓ Signed in (${email})` : '✓ Google Ultra Signed In';
            badge.style.background = 'rgba(34, 197, 94, 0.16)';
            badge.style.color = '#4ade80';
            badge.style.borderColor = 'rgba(34, 197, 94, 0.35)';
        } else {
            badge.textContent = 'Not signed in';
            badge.style.background = 'rgba(245, 158, 11, 0.16)';
            badge.style.color = '#fbbf24';
            badge.style.borderColor = 'rgba(245, 158, 11, 0.35)';
        }
    }
    if (loginBtn) {
        loginBtn.textContent = authed ? '🔄 Re-authenticate' : '⚡ Sign in with Google Ultra';
    }
    if (logoutBtn) {
        logoutBtn.style.display = authed ? '' : 'none';
    }
    if (authed && urlBox) {
        urlBox.style.display = 'none';
    }
}

async function startGeminiCliOAuthLoginUI() {
    setLlmProviderFormSelection('google');
    setGoogleAuthModeUI('gemini_cli');
    const loginBtn = document.getElementById('gemini-cli-login-btn');
    const urlBox = document.getElementById('gemini-cli-auth-url-box');
    const urlLink = document.getElementById('gemini-cli-auth-url-link');
    if (loginBtn) {
        loginBtn.disabled = true;
        loginBtn.textContent = '⏳ Starting OAuth...';
    }
    showLlmProviderStatusBanner(true, 'Launching sandboxed @google/gemini-cli OAuth flow — check your browser...');

    try {
        const res = await fetch(`${getApiBase()}/api/settings/gemini_cli/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: '{}'
        });
        const data = await res.json();
        if (loginBtn) {
            loginBtn.disabled = false;
            loginBtn.textContent = '⚡ Sign in with Google Ultra';
        }
        if (data && data.authenticated) {
            await saveLlmProviderSettingsUI();
            showLlmProviderStatusBanner(true, `✅ Signed in to Google Ultra${data.email ? ' as ' + data.email : ''}!`);
            return;
        }
        if (data && data.auth_url) {
            if (urlBox && urlLink) {
                urlLink.href = data.auth_url;
                urlBox.style.display = 'block';
            }
            showLlmProviderStatusBanner(true, '🌐 Google Sign-In opened in your browser! Complete sign-in there — Moecher will detect it automatically.');
        } else if (data && data.error) {
            showLlmProviderStatusBanner(false, `❌ OAuth launch error: ${data.error}`);
            return;
        }

        if (geminiCliPollTimer) clearInterval(geminiCliPollTimer);
        let attempts = 0;
        geminiCliPollTimer = setInterval(async () => {
            attempts++;
            if (attempts > 90) {
                clearInterval(geminiCliPollTimer);
                geminiCliPollTimer = null;
                return;
            }
            try {
                const stRes = await fetch(`${getApiBase()}/api/settings/gemini_cli/status`);
                if (!stRes.ok) return;
                const st = await stRes.json();
                if (st && st.authenticated) {
                    clearInterval(geminiCliPollTimer);
                    geminiCliPollTimer = null;
                    llmProviderSettings.gemini_cli_authenticated = true;
                    llmProviderSettings.gemini_cli_email = st.email || '';
                    updateGeminiCliBadgeUI();
                    await saveLlmProviderSettingsUI();
                    showLlmProviderStatusBanner(true, `✅ Google Ultra OAuth connected${st.email ? ' (' + st.email + ')' : ''}!`);
                    showToast(`Signed in to Google Ultra${st.email ? ' as ' + st.email : ''}`);
                }
            } catch {}
        }, 2000);
    } catch (e) {
        if (loginBtn) {
            loginBtn.disabled = false;
            loginBtn.textContent = '⚡ Sign in with Google Ultra';
        }
        showLlmProviderStatusBanner(false, `Failed to start OAuth login: ${e.message}`);
    }
}

async function logoutGeminiCliOAuthUI() {
    if (geminiCliPollTimer) {
        clearInterval(geminiCliPollTimer);
        geminiCliPollTimer = null;
    }
    try {
        await fetch(`${getApiBase()}/api/settings/gemini_cli/logout`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: '{}'
        });
        await fetchLlmProviderSettings();
        showLlmProviderStatusBanner(true, 'Signed out of sandboxed Google Ultra OAuth session.');
    } catch (e) {
        showLlmProviderStatusBanner(false, `Logout error: ${e.message}`);
    }
}

function toggleSecretInput(inputId) {
    const el = document.getElementById(inputId);
    if (!el) return;
    if (el.classList.contains('masked-api-key')) {
        if (el.classList.contains('revealed')) {
            el.classList.remove('revealed');
            el.style.webkitTextSecurity = 'disc';
        } else {
            el.classList.add('revealed');
            el.style.webkitTextSecurity = 'none';
        }
    } else {
        el.type = (el.type === 'password') ? 'text' : 'password';
    }
}

function setLlmProviderFormSelection(provider) {
    selectedFormLlmProvider = provider || 'local';
    ['local', 'google', 'claude', 'openai'].forEach(p => {
        const btn = document.getElementById(`provider-pill-${p}`);
        if (btn) {
            const isSel = (p === selectedFormLlmProvider);
            btn.classList.toggle('active', isSel);
            btn.style.borderColor = '';
            btn.style.background = '';
        }
    });
}

function toggleHybridCloudCard(forceExpand) {
    const body = document.getElementById('hybrid-cloud-card-body');
    const chevron = document.getElementById('hybrid-cloud-card-chevron');
    if (!body) return;
    const isCurrentlyHidden = (body.style.display === 'none');
    const shouldExpand = (typeof forceExpand === 'boolean') ? forceExpand : isCurrentlyHidden;
    body.style.display = shouldExpand ? '' : 'none';
    if (chevron) {
        chevron.textContent = shouldExpand ? 'expand_less' : 'expand_more';
    }
}

function openHybridCloudSettings(focusProvider) {
    const dropdownEl = document.getElementById('model-dropdown');
    const selectorEl = document.getElementById('model-selector');
    if (dropdownEl) dropdownEl.classList.add('hidden');
    if (selectorEl) selectorEl.classList.remove('open');

    if (typeof settingsPanel !== 'undefined' && settingsPanel) {
        settingsPanel.classList.remove('hidden');
        settingsPanel.classList.remove('collapsed');
    } else {
        const sp = document.getElementById('settings-panel');
        if (sp) {
            sp.classList.remove('hidden');
            sp.classList.remove('collapsed');
        }
    }
    if (typeof switchSettingsTab === 'function') {
        switchSettingsTab('general');
    }
    toggleHybridCloudCard(true);
    if (focusProvider) {
        setLlmProviderFormSelection(focusProvider);
    }
    setTimeout(() => {
        const card = document.getElementById('hybrid-cloud-settings-card');
        if (card) card.scrollIntoView({ behavior: 'smooth', block: 'start' });
        if (focusProvider === 'google') document.getElementById('gemini-api-key-input')?.focus();
        else if (focusProvider === 'claude') document.getElementById('claude-api-key-input')?.focus();
        else if (focusProvider === 'openai') document.getElementById('openai-api-key-input')?.focus();
    }, 80);
}

function normalizeLlmProviderSettings(data) {
    if (!data || typeof data !== 'object') return;
    const active = data.llm_provider || data.active_provider || llmProviderSettings.active_provider || 'local';
    const gAuthMode = data.google_auth_mode || llmProviderSettings.google_auth_mode || 'api_key';
    const rawKeySet = !!(data.gemini_api_key_set || (data.gemini_api_key && data.gemini_api_key.length > 0));
    const cliAuthed = !!data.gemini_cli_authenticated;
    llmProviderSettings = Object.assign({}, llmProviderSettings, data, {
        active_provider: active,
        llm_provider: active,
        google_auth_mode: gAuthMode,
        gemini_cli_installed: !!data.gemini_cli_installed,
        gemini_cli_authenticated: cliAuthed,
        gemini_cli_email: data.gemini_cli_email || '',
        gemini_api_key_set: rawKeySet,
        gemini_configured: (gAuthMode === 'gemini_cli') ? cliAuthed : rawKeySet,
        gemini_api_key_masked: data.gemini_api_key_masked || (data.gemini_api_key && data.gemini_api_key.length > 8 ? (data.gemini_api_key.slice(0, 4) + '...' + data.gemini_api_key.slice(-4)) : (data.gemini_api_key ? '****' : '')),
        claude_api_key_set: !!(data.claude_configured || data.claude_api_key_set || (data.claude_api_key && data.claude_api_key.length > 0)),
        claude_api_key_masked: data.claude_api_key_masked || (data.claude_api_key && data.claude_api_key.length > 8 ? (data.claude_api_key.slice(0, 4) + '...' + data.claude_api_key.slice(-4)) : (data.claude_api_key ? '****' : '')),
        openai_api_key_set: !!(data.openai_configured || data.openai_api_key_set || (data.openai_api_key && data.openai_api_key.length > 0)),
        openai_api_key_masked: data.openai_api_key_masked || (data.openai_api_key && data.openai_api_key.length > 8 ? (data.openai_api_key.slice(0, 4) + '...' + data.openai_api_key.slice(-4)) : (data.openai_api_key ? '****' : ''))
    });
}

function syncLlmProviderSettingsUI() {
    const p = llmProviderSettings.llm_provider || llmProviderSettings.active_provider || 'local';
    currentLlmProvider = p;
    setLlmProviderFormSelection(p);
    setGoogleAuthModeUI(llmProviderSettings.google_auth_mode || 'api_key');
    updateGeminiCliBadgeUI();
    if (typeof syncExpertSpecializationVisibility === 'function') {
        syncExpertSpecializationVisibility();
    }

    // Update Settings form inputs (preserve typed keys if user is currently editing)
    const geminiKeyInput = document.getElementById('gemini-api-key-input');
    if (geminiKeyInput && !geminiKeyInput.value) {
        geminiKeyInput.placeholder = llmProviderSettings.gemini_api_key_set
            ? `Saved (${llmProviderSettings.gemini_api_key_masked}) — paste new key to replace`
            : 'AIzaSy... (paste Google AI Studio API key)';
    }
    const geminiModelInput = document.getElementById('gemini-model-input');
    if (geminiModelInput && llmProviderSettings.gemini_model) {
        geminiModelInput.value = llmProviderSettings.gemini_model;
    }
    const geminiPreset = document.getElementById('gemini-model-preset');
    if (geminiPreset && llmProviderSettings.gemini_model) {
        const hasOpt = Array.from(geminiPreset.options).some(o => o.value === llmProviderSettings.gemini_model);
        geminiPreset.value = hasOpt ? llmProviderSettings.gemini_model : '';
    }

    const claudeKeyInput = document.getElementById('claude-api-key-input');
    if (claudeKeyInput && !claudeKeyInput.value) {
        claudeKeyInput.placeholder = llmProviderSettings.claude_api_key_set
            ? `Saved (${llmProviderSettings.claude_api_key_masked}) — paste new key to replace`
            : 'sk-ant-api03-...';
    }
    const claudeModelInput = document.getElementById('claude-model-input');
    if (claudeModelInput && llmProviderSettings.claude_model) {
        claudeModelInput.value = llmProviderSettings.claude_model;
    }
    const claudePreset = document.getElementById('claude-model-preset');
    if (claudePreset && llmProviderSettings.claude_model) {
        const hasOpt = Array.from(claudePreset.options).some(o => o.value === llmProviderSettings.claude_model);
        claudePreset.value = hasOpt ? llmProviderSettings.claude_model : '';
    }

    const openaiKeyInput = document.getElementById('openai-api-key-input');
    if (openaiKeyInput && !openaiKeyInput.value) {
        openaiKeyInput.placeholder = llmProviderSettings.openai_api_key_set
            ? `Saved (${llmProviderSettings.openai_api_key_masked}) — paste new key to replace`
            : 'sk-proj-...';
    }
    const openaiModelInput = document.getElementById('openai-model-input');
    if (openaiModelInput && llmProviderSettings.openai_model) {
        openaiModelInput.value = llmProviderSettings.openai_model;
    }
    const openaiPreset = document.getElementById('openai-model-preset');
    if (openaiPreset && llmProviderSettings.openai_model) {
        const hasOpt = Array.from(openaiPreset.options).some(o => o.value === llmProviderSettings.openai_model);
        openaiPreset.value = hasOpt ? llmProviderSettings.openai_model : '';
    }
    const openaiBaseInput = document.getElementById('openai-base-url-input');
    if (openaiBaseInput && llmProviderSettings.openai_base_url) {
        openaiBaseInput.value = llmProviderSettings.openai_base_url;
    }

    const hybridZdbCheckbox = document.getElementById('hybrid-local-zdb-enabled');
    if (hybridZdbCheckbox) {
        hybridZdbCheckbox.checked = (llmProviderSettings.hybrid_local_zdb !== false);
    }

    // Update Dropdown badges & tags
    const updateKeyBadge = (badgeId, isSet, customLabel) => {
        const el = document.getElementById(badgeId);
        if (!el) return;
        el.textContent = customLabel || (isSet ? 'API Key Ready' : 'Set API Key');
        el.style.background = isSet ? 'rgba(34, 197, 94, 0.16)' : 'rgba(245, 158, 11, 0.16)';
        el.style.color = isSet ? '#4ade80' : '#fbbf24';
        el.style.borderColor = isSet ? 'rgba(34, 197, 94, 0.35)' : 'rgba(245, 158, 11, 0.35)';
    };
    const isGoogleCliMode = (llmProviderSettings.google_auth_mode === 'gemini_cli');
    const googleReady = isGoogleCliMode ? !!llmProviderSettings.gemini_cli_authenticated : !!llmProviderSettings.gemini_api_key_set;
    const googleBadgeText = isGoogleCliMode
        ? (googleReady ? 'Ultra OAuth Ready' : 'Sign In Required')
        : (googleReady ? 'API Key Ready' : 'Set API Key');
    updateKeyBadge('dropdown-google-key-badge', googleReady, googleBadgeText);
    updateKeyBadge('dropdown-claude-key-badge', !!llmProviderSettings.claude_api_key_set);
    updateKeyBadge('dropdown-openai-key-badge', !!llmProviderSettings.openai_api_key_set);

    const gTag = document.getElementById('dropdown-google-model-tag');
    if (gTag) gTag.textContent = llmProviderSettings.gemini_model || 'gemini-3.8-flash';
    const cTag = document.getElementById('dropdown-claude-model-tag');
    if (cTag) cTag.textContent = llmProviderSettings.claude_model || 'claude-sonnet-4-20250514';
    const oTag = document.getElementById('dropdown-openai-model-tag');
    if (oTag) oTag.textContent = llmProviderSettings.openai_model || 'gpt-4o';

    // Highlight active card in dropdown
    const cardMap = {
        local: document.getElementById('model-item-card'),
        google: document.getElementById('dropdown-provider-google'),
        claude: document.getElementById('dropdown-provider-claude'),
        openai: document.getElementById('dropdown-provider-openai')
    };
    const checkMap = {
        local: document.getElementById('dropdown-local-check'),
        google: document.getElementById('dropdown-google-check'),
        claude: document.getElementById('dropdown-claude-check'),
        openai: document.getElementById('dropdown-openai-check')
    };
    Object.keys(cardMap).forEach(k => {
        if (cardMap[k]) cardMap[k].classList.toggle('active', k === p);
        if (checkMap[k]) checkMap[k].style.display = (k === p) ? '' : 'none';
    });

    // Update topbar model name, cloud/local pill indicator & active model ID
    const modelNameEl = document.getElementById('model-name');
    const selectorEl = document.getElementById('model-selector');
    const isCloud = (p === 'google' || p === 'claude' || p === 'openai');
    if (p === 'google') {
        currentModelId = llmProviderSettings.gemini_model || 'gemini-3.8-flash';
        currentModelName = `Google Gemini (${currentModelId})`;
        currentModelHasVision = true;
    } else if (p === 'claude') {
        currentModelId = llmProviderSettings.claude_model || 'claude-sonnet-4-20250514';
        currentModelName = `Anthropic Claude (${currentModelId})`;
        currentModelHasVision = true;
    } else if (p === 'openai') {
        currentModelId = llmProviderSettings.openai_model || 'gpt-4o';
        currentModelName = `OpenAI (${currentModelId})`;
        currentModelHasVision = true;
    } else if (localGpuModelData) {
        currentModelId = localGpuModelData.id;
        currentModelName = localGpuModelData.display_name || localGpuModelData.name || localGpuModelData.id;
        currentModelHasVision = (localGpuModelData.has_vision === true || localGpuModelData.has_vision === 'true');
    }
    if (modelNameEl) {
        const pillBadge = isCloud
            ? `<span class="topbar-provider-badge is-cloud">CLOUD</span>`
            : `<span class="topbar-provider-badge is-local">LOCAL</span>`;
        modelNameEl.innerHTML = `${pillBadge}${escapeHtml(currentModelName)}`;
    }
    if (selectorEl) {
        selectorEl.style.borderColor = '';
        selectorEl.style.boxShadow = '';
    }
    updateVisionUploadVisibility();
}

async function fetchLlmProviderSettings() {
    try {
        const res = await fetch(`${getApiBase()}/api/settings/llm_providers`);
        if (!res.ok) return;
        const data = await res.json();
        if (data && typeof data === 'object') {
            normalizeLlmProviderSettings(data);
            syncLlmProviderSettingsUI();
        }
    } catch (e) {
        console.debug('[LLM Providers] Could not fetch provider settings:', e);
    }
}

async function selectActiveLlmProvider(provider) {
    const p = provider || 'local';
    const googleReady = (llmProviderSettings.google_auth_mode === 'gemini_cli')
        ? !!llmProviderSettings.gemini_cli_authenticated
        : !!llmProviderSettings.gemini_api_key_set;
    if (p === 'google' && !googleReady) {
        showToast('Please configure Google Gemini API key or sign in with Google Ultra OAuth.');
        openHybridCloudSettings('google');
        return;
    }
    if (p === 'claude' && !llmProviderSettings.claude_api_key_set) {
        showToast('Please enter your Anthropic Claude API key to activate Hybrid Cloud mode.');
        openHybridCloudSettings('claude');
        return;
    }
    if (p === 'openai' && !llmProviderSettings.openai_api_key_set) {
        showToast('Please enter your OpenAI API key to activate Hybrid Cloud mode.');
        openHybridCloudSettings('openai');
        return;
    }

    try {
        const res = await fetch(`${getApiBase()}/api/settings/llm_providers`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ llm_provider: p, active_provider: p })
        });
        if (res.ok) {
            await fetchLlmProviderSettings();
            const dropdownEl = document.getElementById('model-dropdown');
            const selectorEl = document.getElementById('model-selector');
            if (dropdownEl) dropdownEl.classList.add('hidden');
            if (selectorEl) selectorEl.classList.remove('open');
            showToast(`Switched active backend to ${currentModelName}`);
        }
    } catch (e) {
        showToast(`Failed to switch provider: ${e.message}`);
    }
}

function showLlmProviderStatusBanner(ok, message) {
    const banner = document.getElementById('llm-provider-status-msg');
    if (!banner) return;
    banner.style.display = 'block';
    banner.style.background = ok ? 'rgba(34, 197, 94, 0.14)' : 'rgba(239, 68, 68, 0.15)';
    banner.style.border = ok ? '1px solid rgba(34, 197, 94, 0.4)' : '1px solid rgba(239, 68, 68, 0.4)';
    banner.style.color = ok ? '#4ade80' : '#f87171';
    banner.textContent = message;
}

async function saveLlmProviderSettingsUI() {
    const geminiKey = document.getElementById('gemini-api-key-input')?.value.trim() || '';
    const geminiModel = document.getElementById('gemini-model-input')?.value.trim() || 'gemini-3.8-flash';
    const claudeKey = document.getElementById('claude-api-key-input')?.value.trim() || '';
    const claudeModel = document.getElementById('claude-model-input')?.value.trim() || 'claude-sonnet-4-20250514';
    const openaiKey = document.getElementById('openai-api-key-input')?.value.trim() || '';
    const openaiModel = document.getElementById('openai-model-input')?.value.trim() || 'gpt-4o';
    const openaiBaseUrl = document.getElementById('openai-base-url-input')?.value.trim() || 'https://api.openai.com/v1';
    const hybridLocalZdb = document.getElementById('hybrid-local-zdb-enabled')?.checked !== false;

    // Auto-select provider if user just pasted an API key while form was still on 'local'
    let targetProvider = selectedFormLlmProvider || 'local';
    if (targetProvider === 'local') {
        if (geminiKey || selectedGoogleAuthMode === 'gemini_cli') targetProvider = 'google';
        else if (claudeKey) targetProvider = 'claude';
        else if (openaiKey) targetProvider = 'openai';
    }
    setLlmProviderFormSelection(targetProvider);

    const payload = {
        llm_provider: targetProvider,
        active_provider: targetProvider,
        google_auth_mode: selectedGoogleAuthMode || 'api_key',
        gemini_model: geminiModel,
        claude_model: claudeModel,
        openai_model: openaiModel,
        openai_base_url: openaiBaseUrl,
        hybrid_local_zdb: hybridLocalZdb
    };
    if (geminiKey) payload.gemini_api_key = geminiKey;
    if (claudeKey) payload.claude_api_key = claudeKey;
    if (openaiKey) payload.openai_api_key = openaiKey;

    try {
        const res = await fetch(`${getApiBase()}/api/settings/llm_providers`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) {
            showLlmProviderStatusBanner(false, data.error || `HTTP ${res.status}`);
            return;
        }
        if (geminiKey) document.getElementById('gemini-api-key-input').value = '';
        if (claudeKey) document.getElementById('claude-api-key-input').value = '';
        if (openaiKey) document.getElementById('openai-api-key-input').value = '';
        await fetchLlmProviderSettings();
        showLlmProviderStatusBanner(true, `Saved! Active provider: ${currentModelName}`);
        showToast(`Active provider set to ${currentModelName}`);
    } catch (e) {
        showLlmProviderStatusBanner(false, `Failed to save settings: ${e.message}`);
    }
}

async function testLlmProviderConnectionUI(provider) {
    setLlmProviderFormSelection(provider);
    showLlmProviderStatusBanner(true, `Testing ${provider.toUpperCase()} connection...`);
    // Save any newly typed key/model first so the backend has it
    const geminiKey = document.getElementById('gemini-api-key-input')?.value.trim() || '';
    const geminiModel = document.getElementById('gemini-model-input')?.value.trim() || 'gemini-2.5-flash';
    const claudeKey = document.getElementById('claude-api-key-input')?.value.trim() || '';
    const claudeModel = document.getElementById('claude-model-input')?.value.trim() || 'claude-sonnet-4-20250514';
    const openaiKey = document.getElementById('openai-api-key-input')?.value.trim() || '';
    const openaiModel = document.getElementById('openai-model-input')?.value.trim() || 'gpt-4o';
    const openaiBaseUrl = document.getElementById('openai-base-url-input')?.value.trim() || 'https://api.openai.com/v1';

    const saveBody = {
        llm_provider: provider,
        active_provider: provider,
        google_auth_mode: selectedGoogleAuthMode || 'api_key',
        gemini_model: geminiModel,
        claude_model: claudeModel,
        openai_model: openaiModel,
        openai_base_url: openaiBaseUrl
    };
    if (geminiKey) saveBody.gemini_api_key = geminiKey;
    if (claudeKey) saveBody.claude_api_key = claudeKey;
    if (openaiKey) saveBody.openai_api_key = openaiKey;

    try {
        await fetch(`${getApiBase()}/api/settings/llm_providers`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(saveBody)
        });
        const modelForTest = (provider === 'google') ? geminiModel : (provider === 'claude' ? claudeModel : openaiModel);
        const res = await fetch(`${getApiBase()}/api/settings/llm_providers/test`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ provider, model: modelForTest })
        });
        const data = await res.json();
        await fetchLlmProviderSettings();
        if (data && data.ok) {
            showLlmProviderStatusBanner(true, `✅ ${provider.toUpperCase()} (${data.model}) connected in ${Math.round(data.latency_ms || 0)}ms — Reply: "${(data.reply || '').trim()}"`);
        } else {
            showLlmProviderStatusBanner(false, `❌ ${provider.toUpperCase()} error: ${data.error || 'Connection failed'}`);
        }
    } catch (e) {
        showLlmProviderStatusBanner(false, `❌ Connection test error: ${e.message}`);
    }
}

async function initModelSelector() {
    const selectorEl = document.getElementById('model-selector');
    const dropdownEl = document.getElementById('model-dropdown');
    const modelNameEl = document.getElementById('model-name');
    const dropdownModelName = document.getElementById('dropdown-model-name');
    const dropdownModelArch = document.getElementById('dropdown-model-arch');
    const dropdownModelId = document.getElementById('dropdown-model-id');
    const dropdownModelCtx = document.getElementById('dropdown-model-ctx');
    const dropdownVisionBadge = document.getElementById('dropdown-model-vision');
    const dropdownVisionText = document.getElementById('dropdown-vision-text');
    const dropdownVramText = document.getElementById('dropdown-vram-text');
    const dropdownRamText = document.getElementById('dropdown-ram-text');
    const dropdownSsdText = document.getElementById('dropdown-ssd-text');
    const dropdownResVram = document.getElementById('dropdown-res-vram');
    const dropdownResRam = document.getElementById('dropdown-res-ram');
    const dropdownResSsd = document.getElementById('dropdown-res-ssd');

    if (!selectorEl || !modelNameEl) return;

    function formatGb(val) {
        if (val === undefined || val === null || isNaN(val)) return '--';
        if (val >= 1000) {
            return (val / 1024).toFixed(1) + ' TB';
        }
        return val.toFixed(1) + ' GB';
    }

    async function fetchModelInfo() {
        try {
            const res = await fetch(`${getApiBase()}/v1/models`);
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            if (data && data.llm_providers) {
                normalizeLlmProviderSettings(data.llm_providers);
            }
            if (data && data.data && data.data.length > 0) {
                const localEntry = data.data.find(m => m.provider === 'local') || data.data[0];
                const active = data.data.find(m => m.active) || localEntry;
                if (localEntry) {
                    localGpuModelData = localEntry;
                    if (dropdownModelName) dropdownModelName.textContent = localEntry.display_name || localEntry.name || localEntry.id;
                    if (dropdownModelId) dropdownModelId.textContent = localEntry.id;
                    if (dropdownModelArch && localEntry.architecture) dropdownModelArch.textContent = localEntry.architecture;
                    if (dropdownModelCtx && localEntry.max_context_length) {
                        dropdownModelCtx.textContent = `${Number(localEntry.max_context_length).toLocaleString()} ctx`;
                    }
                    const localHasVision = (localEntry.has_vision === true || localEntry.has_vision === 'true');
                    if (dropdownVisionBadge && dropdownVisionText) {
                        if (localHasVision) {
                            dropdownVisionBadge.className = 'model-badge-vision enabled';
                            dropdownVisionText.textContent = 'Vision Enabled';
                            dropdownVisionBadge.title = 'Multimodal visual perception and OCR enabled';
                        } else {
                            dropdownVisionBadge.className = 'model-badge-vision disabled';
                            dropdownVisionText.textContent = 'Vision Disabled';
                            dropdownVisionBadge.title = 'Text-only model profile';
                        }
                    }
                    if (systemPromptInput && (!systemPromptInput.value || systemPromptInput.value === "You are a helpful assistant." || systemPromptInput.value.trim() === "")) {
                        systemPromptInput.value = (localEntry.default_system_prompt !== undefined) ? localEntry.default_system_prompt : "";
                    }
                }
                if (active) {
                    currentModelData = active;
                    syncLlmProviderSettingsUI();

                    // Update System Resources (VRAM, RAM, SSD)
                    let resources = (localEntry && localEntry.resources) || active.resources || data.resources;
                    if (!resources) {
                        try {
                            const sysRes = await fetch(`${getApiBase()}/api/system/resources`);
                            if (sysRes.ok) resources = await sysRes.json();
                        } catch (_) {}
                    }

                    if (resources) {
                        if (resources.vram && dropdownVramText) {
                            dropdownVramText.textContent = `${formatGb(resources.vram.free_gb)} free`;
                            if (dropdownResVram) {
                                dropdownResVram.title = `GPU VRAM: ${resources.vram.free_gb.toFixed(1)} GB free / ${resources.vram.total_gb.toFixed(1)} GB total (${resources.vram.used_gb.toFixed(1)} GB used)`;
                            }
                        }
                        if (resources.ram && dropdownRamText) {
                            dropdownRamText.textContent = `${formatGb(resources.ram.available_gb)} free`;
                            if (dropdownResRam) {
                                dropdownResRam.title = `System RAM: ${resources.ram.available_gb.toFixed(1)} GB available / ${resources.ram.total_gb.toFixed(1)} GB total`;
                            }
                        }
                        if (resources.storage && dropdownSsdText) {
                            dropdownSsdText.textContent = `${formatGb(resources.storage.available_gb)} free`;
                            if (dropdownResSsd) {
                                dropdownResSsd.title = `SSD Storage: ${formatGb(resources.storage.available_gb)} available / ${formatGb(resources.storage.total_gb)} total`;
                            }
                        }
                    }
                }
            }
        } catch (e) {
            console.debug('[Model] Could not fetch active model from /v1/models:', e);
        }
    }

    // Toggle dropdown
    selectorEl.addEventListener('click', (e) => {
        e.stopPropagation();
        if (!dropdownEl) return;
        const isHidden = dropdownEl.classList.contains('hidden');
        if (isHidden) {
            dropdownEl.classList.remove('hidden');
            selectorEl.classList.add('open');
            fetchModelInfo();
        } else {
            dropdownEl.classList.add('hidden');
            selectorEl.classList.remove('open');
        }
    });

    selectorEl.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            selectorEl.click();
        } else if (e.key === 'Escape' && dropdownEl && !dropdownEl.classList.contains('hidden')) {
            dropdownEl.classList.add('hidden');
            selectorEl.classList.remove('open');
        }
    });

    document.addEventListener('click', (e) => {
        if (dropdownEl && !dropdownEl.classList.contains('hidden')) {
            if (!dropdownEl.contains(e.target) && !selectorEl.contains(e.target)) {
                dropdownEl.classList.add('hidden');
                selectorEl.classList.remove('open');
            }
        }
    });

    // Initial fetch
    await fetchModelInfo();
}

// ── MCP (Model Context Protocol) UI Management ────────────────────────────────

let mcpServersList = [];

async function fetchMCPServers() {
    try {
        const res = await fetch(`${getApiBase()}/v1/mcp/servers`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (data && data.data) {
            mcpServersList = data.data;
            renderMCPServers(mcpServersList);
        }
    } catch (e) {
        console.debug('[MCP UI] Could not fetch servers:', e);
    }
}

function renderMCPServers(servers) {
    const listEl = document.getElementById('mcp-server-list');
    const activeCountEl = document.getElementById('mcp-active-servers-count');
    const totalToolsEl = document.getElementById('mcp-total-tools-count');

    if (!listEl) return;

    let activeCount = 0;
    let totalTools = 0;

    servers.forEach(s => {
        if (s.running) activeCount++;
        totalTools += (s.tools_count || (s.tools ? s.tools.length : 0));
    });

    if (activeCountEl) activeCountEl.textContent = String(activeCount);
    if (totalToolsEl) totalToolsEl.textContent = String(totalTools);

    if (!servers || servers.length === 0) {
        listEl.innerHTML = `
            <div class="mcp-empty-state">
                <span class="material-symbols-outlined" style="font-size: 32px; color: var(--text-muted); opacity: 0.6;">dns</span>
                <p>No MCP servers configured yet.</p>
                <span style="font-size: 11px; color: var(--text-muted);">Click "Add Server" to connect standard MCP servers (Filesystem, SQLite, Memory, GitHub, etc.)</span>
            </div>
        `;
        return;
    }

    let html = '';
    for (const s of servers) {
        const statusClass = !s.enabled ? 'disabled' : (s.running ? 'running' : 'stopped');
        const statusTitle = !s.enabled ? 'Disabled' : (s.running ? (s.pid > 0 ? `Running (PID ${s.pid})` : 'Connected (Remote)') : (s.error ? `Error: ${s.error}` : 'Stopped'));
        const argsStr = Array.isArray(s.args) ? s.args.join(' ') : String(s.args || '');
        const fullCmd = s.url ? `[${s.transport_type || 'streamable-http'}] ${s.url}` : `${s.command} ${argsStr}`.trim();
        const tools = s.tools || [];

        let toolsHtml = '';
        if (tools.length > 0) {
            toolsHtml = `
                <div class="mcp-server-tools-section">
                    <div class="mcp-tools-label">
                        <span class="material-symbols-outlined" style="font-size: 14px;">build</span>
                        <span>Exposed Tools (${tools.length})</span>
                    </div>
                    <div class="mcp-tools-grid">
                        ${tools.map(t => `<span class="mcp-tool-pill" title="${escapeHtml(t.description || '')}">${escapeHtml(t.name)}</span>`).join('')}
                    </div>
                </div>
            `;
        }

        html += `
            <div class="mcp-server-card ${statusClass}" id="mcp-card-${escapeHtml(s.id)}" onclick="editMCPServer('${escapeHtml(s.id)}')" title="Click to view or edit server parameters">
                <div class="mcp-server-header">
                    <div class="mcp-server-title-group">
                        <span class="mcp-status-dot ${statusClass}" title="${escapeHtml(statusTitle)}"></span>
                        <span class="mcp-server-name">${escapeHtml(s.id)}</span>
                        ${s.running && s.pid > 0 ? `<span class="mcp-server-pid">PID ${s.pid}</span>` : (s.running && s.url ? `<span class="mcp-server-pid" style="color: #93c5fd; background: rgba(59, 130, 246, 0.15);">Remote</span>` : '')}
                        ${s.error ? `<span class="mcp-server-pid" style="color: #fca5a5; background: rgba(239, 68, 68, 0.15);" title="${escapeHtml(s.error)}">Error</span>` : ''}
                    </div>
                    <div class="mcp-server-actions">
                        <button type="button" class="mcp-action-icon-btn edit" onclick="event.stopPropagation(); editMCPServer('${escapeHtml(s.id)}')" title="Edit Parameters & Settings">
                            <span class="material-symbols-outlined" style="font-size: 16px;">tune</span>
                        </button>
                        <button type="button" class="mcp-action-icon-btn" onclick="event.stopPropagation(); restartMCPServer('${escapeHtml(s.id)}')" title="Restart Server">
                            <span class="material-symbols-outlined" style="font-size: 16px;">restart_alt</span>
                        </button>
                        <input type="checkbox" class="agentic-toggle" ${s.enabled ? 'checked' : ''} onclick="event.stopPropagation();" onchange="toggleMCPServer('${escapeHtml(s.id)}', this.checked)" title="${s.enabled ? 'Disable Server' : 'Enable Server'}">
                        <button type="button" class="mcp-action-icon-btn delete" onclick="event.stopPropagation(); deleteMCPServer('${escapeHtml(s.id)}')" title="Delete Server">
                            <span class="material-symbols-outlined" style="font-size: 16px;">delete</span>
                        </button>
                    </div>
                </div>
                ${s.description ? `<div class="mcp-server-desc">${escapeHtml(s.description)}</div>` : ''}
                <div class="mcp-server-cmd" title="${escapeHtml(fullCmd)}">${escapeHtml(fullCmd)}</div>
                ${toolsHtml}
                <div class="mcp-card-footer-hint">
                    <span class="material-symbols-outlined" style="font-size: 13px;">tune</span>
                    <span>Click card to configure parameters</span>
                </div>
            </div>
        `;
    }

    listEl.innerHTML = html;
}

async function refreshMCPServersUI() {
    await fetchMCPServers();
}

async function toggleMCPServer(id, enabled) {
    try {
        const res = await fetch(`${getApiBase()}/v1/mcp/servers/toggle`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id, enabled })
        });
        const data = await res.json();
        if (data && data.servers) {
            mcpServersList = data.servers;
            renderMCPServers(mcpServersList);
        } else {
            await fetchMCPServers();
        }
    } catch (e) {
        console.error('[MCP UI] Error toggling server:', e);
        await fetchMCPServers();
    }
}

async function restartMCPServer(id) {
    try {
        const res = await fetch(`${getApiBase()}/v1/mcp/servers/restart`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id })
        });
        const data = await res.json();
        if (data && data.servers) {
            mcpServersList = data.servers;
            renderMCPServers(mcpServersList);
        } else {
            await fetchMCPServers();
        }
    } catch (e) {
        console.error('[MCP UI] Error restarting server:', e);
        await fetchMCPServers();
    }
}

async function deleteMCPServer(id) {
    if (!confirm(`Are you sure you want to remove MCP server '${id}'?`)) return;
    try {
        const res = await fetch(`${getApiBase()}/v1/mcp/servers?id=${encodeURIComponent(id)}`, {
            method: 'DELETE'
        });
        const data = await res.json();
        if (data && data.servers) {
            mcpServersList = data.servers;
            renderMCPServers(mcpServersList);
        } else {
            await fetchMCPServers();
        }
    } catch (e) {
        console.error('[MCP UI] Error deleting server:', e);
        await fetchMCPServers();
    }
}

let currentMCPModalMode = 'form';
let currentParsedMCPConfig = null;

const SAMPLE_TEAMS_MCP_JSON = `{
  "server": {
    "$schema": "https://static.modelcontextprotocol.io/schemas/2025-10-17/server.schema.json",
    "name": "com.microsoft/workiq-teamsserver",
    "description": "Manage Microsoft Teams chats, channels, users, and messages via Graph API.",
    "title": "Work IQ Teams MCP Server",
    "repository": {
      "url": "https://github.com/bap-microsoft/MCP-Platform/",
      "source": "github"
    },
    "version": "1.0.0",
    "remotes": [
      {
        "type": "streamable-http",
        "url": "https://agent365.svc.cloud.microsoft/agents/tenants/{tenant_id}/servers/mcp_TeamsServer",
        "variables": {
          "tenant_id": {
            "description": "Microsoft Entra tenant ID",
            "isRequired": true
          }
        }
      }
    ]
  },
  "_meta": {
    "io.modelcontextprotocol.registry/official": {
      "status": "active",
      "statusChangedAt": "2026-03-25T09:26:37.371959Z",
      "publishedAt": "2026-03-25T09:26:37.371959Z",
      "updatedAt": "2026-03-25T09:26:37.371959Z",
      "isLatest": true
    }
  }
}`;

let currentRegistryServers = [];
let searchRegistryDebounceTimer = null;

function switchMCPModalMode(mode) {
    currentMCPModalMode = mode;
    const searchTabBtn = document.getElementById('mcp-tab-btn-search');
    const formTabBtn = document.getElementById('mcp-tab-btn-form');
    const jsonTabBtn = document.getElementById('mcp-tab-btn-json');
    const searchPane = document.getElementById('mcp-modal-search-pane');
    const formPane = document.getElementById('mcp-modal-form-pane');
    const jsonPane = document.getElementById('mcp-modal-json-pane');
    const jsonInput = document.getElementById('mcp-server-json-input');
    const saveBtn = document.getElementById('mcp-save-btn');

    // Reset tab active states
    if (searchTabBtn) searchTabBtn.classList.remove('active');
    if (formTabBtn) formTabBtn.classList.remove('active');
    if (jsonTabBtn) jsonTabBtn.classList.remove('active');

    // Reset pane display states
    if (searchPane) searchPane.style.display = 'none';
    if (formPane) formPane.style.display = 'none';
    if (jsonPane) jsonPane.style.display = 'none';

    if (mode === 'search') {
        if (searchTabBtn) searchTabBtn.classList.add('active');
        if (searchPane) searchPane.style.display = 'block';
        if (saveBtn) saveBtn.style.display = 'none';

        // Auto trigger search if container is empty
        const resultsContainer = document.getElementById('mcp-registry-results-container');
        if (resultsContainer && resultsContainer.children.length === 0) {
            performMCPRegistrySearch();
        }
    } else if (mode === 'json') {
        if (jsonTabBtn) jsonTabBtn.classList.add('active');
        if (jsonPane) jsonPane.style.display = 'block';
        if (saveBtn) saveBtn.style.display = 'inline-flex';

        // If json input is empty, populate from form fields
        if (jsonInput && !jsonInput.value.trim()) {
            const id = document.getElementById('mcp-server-id-input')?.value.trim() || 'custom-server';
            const transport = document.getElementById('mcp-transport-type-select')?.value || 'stdio';
            const cmd = document.getElementById('mcp-server-cmd-input')?.value.trim() || '';
            const rawArgs = document.getElementById('mcp-server-args-input')?.value.trim() || '';
            const url = document.getElementById('mcp-server-url-input')?.value.trim() || '';
            const desc = document.getElementById('mcp-server-desc-input')?.value.trim() || '';
            let args = [];
            if (rawArgs.startsWith('[') && rawArgs.endsWith(']')) {
                try { args = JSON.parse(rawArgs); } catch (e) { args = rawArgs.split(/\s+/).filter(Boolean); }
            } else if (rawArgs) {
                args = rawArgs.split(/\s+/).filter(Boolean);
            }

            let env = {};
            try {
                const rawEnv = document.getElementById('mcp-server-env-input')?.value.trim();
                if (rawEnv) env = JSON.parse(rawEnv);
            } catch (e) {}

            let sampleObj;
            if (transport === 'streamable-http' || transport === 'sse' || url) {
                sampleObj = {
                    server: {
                        name: id,
                        title: desc || id,
                        description: desc,
                        remotes: [
                            {
                                type: transport,
                                url: url || "https://..."
                            }
                        ]
                    }
                };
            } else {
                sampleObj = {
                    mcpServers: {
                        [id]: {
                            command: cmd || "npx",
                            args: args.length > 0 ? args : ["-y", "@modelcontextprotocol/server-filesystem", "."],
                            env: env,
                            description: desc
                        }
                    }
                };
            }
            jsonInput.value = JSON.stringify(sampleObj, null, 2);
        }
        onMCPJsonInputChange();
    } else {
        // mode === 'form'
        if (formTabBtn) formTabBtn.classList.add('active');
        if (formPane) formPane.style.display = 'block';
        if (saveBtn) saveBtn.style.display = 'inline-flex';

        // If JSON input has valid parsed data, sync to form fields
        if (currentParsedMCPConfig) {
            populateFormFromParsedMCP(currentParsedMCPConfig);
        }
    }
}

async function performMCPRegistrySearch(query) {
    const searchInput = document.getElementById('mcp-registry-search-input');
    const statusEl = document.getElementById('mcp-registry-search-status');
    const statusTextEl = document.getElementById('mcp-registry-search-text');
    const statusIconEl = document.getElementById('mcp-registry-search-icon');
    const container = document.getElementById('mcp-registry-results-container');

    if (query === undefined) {
        query = searchInput ? searchInput.value.trim() : '';
    } else if (searchInput && searchInput.value !== query) {
        searchInput.value = query;
    }

    // If user pasted a full URL from registry.modelcontextprotocol.io
    if (query.includes('?q=')) {
        query = query.split('?q=')[1].split('&')[0];
    } else if (query.includes('&q=')) {
        query = query.split('&q=')[1].split('&')[0];
    } else if (query.startsWith('http')) {
        try {
            const urlObj = new URL(query);
            query = urlObj.searchParams.get('q') || urlObj.searchParams.get('search') || '';
        } catch (e) {}
    }
    query = decodeURIComponent(query).trim();

    if (statusEl) {
        statusEl.style.display = 'flex';
        statusEl.className = 'mcp-json-status info';
        if (statusIconEl) statusIconEl.textContent = 'progress_activity';
        if (statusTextEl) statusTextEl.textContent = query 
            ? `Searching registry for "${query}"...` 
            : 'Loading featured MCP servers from registry...';
    }

    try {
        const res = await fetch(`${getApiBase()}/v1/mcp/registry/search?q=${encodeURIComponent(query)}`);
        if (!res.ok) {
            if (res.status === 404) {
                throw new Error(`Server endpoint /v1/mcp/registry/search returned HTTP 404. Please restart the backend server with the newly built binary.`);
            }
            throw new Error(`Registry search service responded with HTTP ${res.status}`);
        }
        const data = await res.json();
        const servers = data.servers || (Array.isArray(data) ? data : []);
        currentRegistryServers = servers;

        if (statusEl) {
            statusEl.className = 'mcp-json-status valid';
            if (statusIconEl) statusIconEl.textContent = 'check_circle';
            if (statusTextEl) {
                statusTextEl.textContent = `Found ${servers.length} server${servers.length === 1 ? '' : 's'} in registry${query ? ` matching "${query}"` : ''}`;
            }
        }

        renderMCPRegistryResults(servers);
    } catch (e) {
        console.error('[MCP Registry Search Error]', e);
        if (statusEl) {
            statusEl.className = 'mcp-json-status error';
            if (statusIconEl) statusIconEl.textContent = 'error';
            if (statusTextEl) statusTextEl.textContent = `Search error: ${e.message}. Check network connection.`;
        }
        if (container) {
            container.innerHTML = `
                <div style="text-align: center; padding: 20px; color: #f87171; font-size: 12px;">
                    Failed to contact registry.modelcontextprotocol.io (${escapeHtml(e.message)}).
                    <div style="margin-top: 8px;">
                        <button type="button" class="editor-btn" onclick="performMCPRegistrySearch()" style="font-size: 11px;">Retry</button>
                    </div>
                </div>
            `;
        }
    }
}

function onMCPRegistrySearchInput() {
    clearTimeout(searchRegistryDebounceTimer);
    searchRegistryDebounceTimer = setTimeout(() => {
        performMCPRegistrySearch();
    }, 350);
}

function searchRegistryTag(tag) {
    const input = document.getElementById('mcp-registry-search-input');
    if (input) input.value = tag;
    performMCPRegistrySearch(tag);
}

function renderMCPRegistryResults(servers) {
    const container = document.getElementById('mcp-registry-results-container');
    if (!container) return;

    if (!Array.isArray(servers) || servers.length === 0) {
        container.innerHTML = `
            <div style="text-align: center; padding: 28px 16px; color: var(--text-muted);">
                <span class="material-symbols-outlined" style="font-size: 36px; opacity: 0.5; margin-bottom: 6px;">search_off</span>
                <p style="font-size: 13px; margin: 0 0 4px; color: var(--text-secondary);">No MCP servers found.</p>
                <span style="font-size: 11px;">Try searching for popular servers like "teams", "github", "filesystem", "sqlite", or "fetch".</span>
            </div>
        `;
        return;
    }

    let html = '';
    servers.forEach((item, index) => {
        const s = item.server || item;
        const meta = item._meta || {};
        const title = s.title || s.name || 'Unnamed Server';
        const name = s.name || '';
        const desc = s.description || 'No description provided';
        const version = s.version ? `v${s.version}` : '';

        // Determine transport badges
        let badgesHtml = '';
        if (Array.isArray(s.remotes) && s.remotes.length > 0) {
            s.remotes.forEach(r => {
                const t = r.type || 'remote';
                const cls = t === 'streamable-http' ? 'http' : (t === 'sse' ? 'sse' : 'http');
                badgesHtml += `<span class="mcp-badge-transport ${cls}">${escapeHtml(t)}</span>`;
            });
        }
        if (Array.isArray(s.packages) && s.packages.length > 0) {
            s.packages.forEach(p => {
                const reg = (p.registryType || 'cli').toLowerCase();
                badgesHtml += `<span class="mcp-badge-transport stdio">${escapeHtml(reg)}</span>`;
            });
        }
        if (!badgesHtml) {
            badgesHtml = `<span class="mcp-badge-transport stdio">stdio</span>`;
        }

        const repoUrl = s.repository?.url || '';
        const repoHtml = repoUrl ? `
            <a href="${escapeHtml(repoUrl)}" target="_blank" rel="noopener noreferrer" class="mcp-reg-link" title="Open repository in new tab">
                <span class="material-symbols-outlined" style="font-size: 13px;">open_in_new</span>
                <span>GitHub / Repo</span>
            </a>
        ` : '<span></span>';

        html += `
            <div class="mcp-registry-card" id="mcp-reg-card-${index}">
                <div class="mcp-registry-card-header">
                    <div>
                        <span class="mcp-reg-title">${escapeHtml(title)}</span>
                        ${version ? `<span style="font-size: 10px; color: var(--text-muted); margin-left: 6px; font-family: monospace;">${escapeHtml(version)}</span>` : ''}
                        <div class="mcp-reg-name">${escapeHtml(name)}</div>
                    </div>
                    <div class="mcp-reg-badges">
                        ${badgesHtml}
                    </div>
                </div>
                <div class="mcp-reg-desc">${escapeHtml(desc)}</div>
                <div class="mcp-reg-footer">
                    ${repoHtml}
                    <button type="button" class="mcp-reg-select-btn" onclick="selectMCPRegistryServer(${index})" title="Configure and install this server">
                        <span class="material-symbols-outlined" style="font-size: 14px;">check_circle</span>
                        <span>Select & Configure</span>
                    </button>
                </div>
            </div>
        `;
    });

    container.innerHTML = html;
}

function selectMCPRegistryServer(index) {
    if (!currentRegistryServers || !currentRegistryServers[index]) return;
    const item = currentRegistryServers[index];

    // Create complete official registry manifest structure
    const manifest = {
        server: item.server || item,
        _meta: item._meta || {
            "io.modelcontextprotocol.registry/official": {
                "status": "active"
            }
        }
    };

    // Populate JSON input
    const jsonInput = document.getElementById('mcp-server-json-input');
    if (jsonInput) {
        jsonInput.value = JSON.stringify(manifest, null, 2);
    }

    // Trigger parse & update UI
    onMCPJsonInputChange();

    // Also sync to Form fields
    if (currentParsedMCPConfig) {
        populateFormFromParsedMCP(currentParsedMCPConfig);
    }

    // Check if this server has variables that need filling (e.g. {tenant_id})
    const hasVariables = currentParsedMCPConfig && Object.keys(currentParsedMCPConfig.variables || {}).length > 0;
    
    // Switch to JSON tab so user can review parameters & fill template variables
    switchMCPModalMode('json');

    // If variables exist, scroll to variables container and focus first input
    if (hasVariables) {
        const varsContainer = document.getElementById('mcp-json-variables-container');
        if (varsContainer) {
            varsContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            const firstVarKey = Object.keys(currentParsedMCPConfig.variables)[0];
            const firstInput = document.getElementById(`mcp-var-val-${firstVarKey}`);
            if (firstInput) setTimeout(() => firstInput.focus(), 150);
        }
    }
}

function openSearchMCPServerModal(query = '') {
    openAddMCPServerModal();
    switchMCPModalMode('search');
    const searchInput = document.getElementById('mcp-registry-search-input');
    if (searchInput) {
        if (query) searchInput.value = query;
        searchInput.focus();
    }
    performMCPRegistrySearch(query);
}

function onMCPTransportTypeChange() {
    const transport = document.getElementById('mcp-transport-type-select').value;
    const cmdGroup = document.getElementById('mcp-server-cmd-group');
    const argsGroup = document.getElementById('mcp-server-args-group');
    const urlGroup = document.getElementById('mcp-server-url-group');

    if (transport === 'streamable-http' || transport === 'sse') {
        if (cmdGroup) cmdGroup.style.display = 'none';
        if (argsGroup) argsGroup.style.display = 'none';
        if (urlGroup) urlGroup.style.display = 'block';
    } else {
        if (cmdGroup) cmdGroup.style.display = 'block';
        if (argsGroup) argsGroup.style.display = 'block';
        if (urlGroup) urlGroup.style.display = 'none';
    }
}

function pasteSampleTeamsMCPJson() {
    const jsonInput = document.getElementById('mcp-server-json-input');
    if (!jsonInput) return;
    jsonInput.value = SAMPLE_TEAMS_MCP_JSON;
    onMCPJsonInputChange();
}

function formatMCPJsonInput() {
    const jsonInput = document.getElementById('mcp-server-json-input');
    if (!jsonInput || !jsonInput.value.trim()) return;
    try {
        const obj = JSON.parse(jsonInput.value);
        jsonInput.value = JSON.stringify(obj, null, 2);
        onMCPJsonInputChange();
    } catch (e) {
        alert('Invalid JSON syntax: ' + e.message);
    }
}

function clearMCPJsonInput() {
    const jsonInput = document.getElementById('mcp-server-json-input');
    if (jsonInput) jsonInput.value = '';
    const statusEl = document.getElementById('mcp-json-status');
    if (statusEl) statusEl.style.display = 'none';
    const varsContainer = document.getElementById('mcp-json-variables-container');
    if (varsContainer) varsContainer.style.display = 'none';
    currentParsedMCPConfig = null;
}

function parseMCPConfig(rawText) {
    const raw = JSON.parse(rawText);
    let id = '';
    let name = '';
    let title = '';
    let description = '';
    let command = '';
    let args = [];
    let url = '';
    let transport_type = 'stdio';
    let env = {};
    let variables = {};
    let detectedType = 'Standard MCP Config';

    // Case 1: Official Registry Manifest Schema (server.schema.json)
    if (raw && typeof raw === 'object' && raw.server && typeof raw.server === 'object') {
        detectedType = 'Official Registry Manifest (server.schema.json)';
        const s = raw.server;
        name = s.name || '';
        title = s.title || '';
        description = s.description || title || '';
        id = name ? (name.includes('/') ? name.split('/').pop() : name) : 'mcp-server';

        if (Array.isArray(s.remotes) && s.remotes.length > 0) {
            const rem = s.remotes[0];
            transport_type = rem.type || 'streamable-http';
            url = rem.url || '';
            if (rem.variables && typeof rem.variables === 'object') {
                variables = Object.assign({}, rem.variables);
            }
            if (rem.headers && typeof rem.headers === 'object') {
                env = Object.assign({}, rem.headers);
            }
        } else if (Array.isArray(s.packages) && s.packages.length > 0) {
            const pkg = s.packages[0];
            const regType = (pkg.registryType || '').toLowerCase();
            const ident = pkg.identifier || '';
            if (regType === 'npm') {
                command = 'npx';
                args = ['-y', ident];
            } else if (regType === 'pypi') {
                command = 'uvx';
                args = [ident];
            } else {
                command = ident || 'npx';
            }
            if (Array.isArray(pkg.packageArguments)) {
                args = args.concat(pkg.packageArguments);
            }
            if (pkg.environmentVariables && typeof pkg.environmentVariables === 'object') {
                env = Object.assign({}, pkg.environmentVariables);
            }
            transport_type = 'stdio';
        }
        if (s.command) command = s.command;
        if (Array.isArray(s.args)) args = s.args;
        if (s.env && typeof s.env === 'object') env = Object.assign(env, s.env);
    }
    // Case 2: Claude Desktop / Cursor mcpServers format
    else if (raw && typeof raw === 'object' && raw.mcpServers && typeof raw.mcpServers === 'object') {
        detectedType = 'Claude / Cursor Config (mcpServers)';
        const keys = Object.keys(raw.mcpServers);
        if (keys.length > 0) {
            id = keys[0];
            const s = raw.mcpServers[id];
            command = s.command || '';
            args = Array.isArray(s.args) ? s.args : [];
            url = s.url || '';
            transport_type = s.transport || s.transport_type || (url ? 'streamable-http' : 'stdio');
            description = s.description || '';
            if (s.env && typeof s.env === 'object') env = s.env;
        }
    }
    // Case 3: Direct single server object
    else if (raw && typeof raw === 'object') {
        detectedType = 'Single Server Configuration';
        id = raw.id || raw.name || 'custom-server';
        command = raw.command || '';
        args = Array.isArray(raw.args) ? raw.args : [];
        url = raw.url || '';
        transport_type = raw.transport_type || raw.transport || (url ? 'streamable-http' : 'stdio');
        description = raw.description || raw.title || '';
        if (raw.env && typeof raw.env === 'object') env = raw.env;
        if (raw.variables && typeof raw.variables === 'object') variables = Object.assign({}, raw.variables);
    }

    // Also scan url for any template variables {var_name}
    if (url) {
        const matches = url.match(/\{([a-zA-Z0-9_-]+)\}/g);
        if (matches) {
            matches.forEach(m => {
                const varName = m.slice(1, -1);
                if (!variables[varName]) {
                    variables[varName] = { description: `Value for {${varName}} in remote URL`, isRequired: true };
                }
            });
        }
    }

    return {
        raw,
        id,
        name,
        title,
        description,
        command,
        args,
        url,
        transport_type,
        env,
        variables,
        detectedType
    };
}

function onMCPJsonInputChange() {
    const jsonInput = document.getElementById('mcp-server-json-input');
    const statusEl = document.getElementById('mcp-json-status');
    const statusTextEl = document.getElementById('mcp-json-status-text');
    const statusIconEl = document.getElementById('mcp-json-status-icon');
    const varsContainer = document.getElementById('mcp-json-variables-container');
    const varsFieldsEl = document.getElementById('mcp-json-variables-fields');

    if (!jsonInput) return;
    const text = jsonInput.value.trim();
    if (!text) {
        if (statusEl) statusEl.style.display = 'none';
        if (varsContainer) varsContainer.style.display = 'none';
        currentParsedMCPConfig = null;
        return;
    }

    try {
        const parsed = parseMCPConfig(text);
        currentParsedMCPConfig = parsed;

        if (statusEl) {
            statusEl.style.display = 'flex';
            statusEl.className = 'mcp-json-status valid';
            if (statusIconEl) statusIconEl.textContent = 'check_circle';
            const transportLabel = parsed.url ? `${parsed.transport_type}` : 'CLI stdio';
            statusTextEl.textContent = `Valid ${parsed.detectedType}: "${parsed.id || 'unnamed'}" [${transportLabel}]`;
        }

        // Render URL variables container if variables exist
        const varKeys = Object.keys(parsed.variables || {});
        if (varKeys.length > 0) {
            if (varsContainer) varsContainer.style.display = 'block';
            let varsHtml = '';
            for (const key of varKeys) {
                const meta = parsed.variables[key] || {};
                const desc = meta.description || key;
                const reqBadge = meta.isRequired ? '<span style="color:#f87171; margin-left:3px;">*</span>' : '';
                varsHtml += `
                    <div class="mcp-var-input-row" style="margin-bottom: 8px;">
                        <label style="display:block; font-size:11px; color:#c4b5fd; font-family:monospace; margin-bottom: 2px;">
                            {${escapeHtml(key)}}${reqBadge} <span style="color:var(--text-muted); font-family:var(--font-body); font-size:11px;">(${escapeHtml(desc)})</span>
                        </label>
                        <input type="text" id="mcp-var-val-${escapeHtml(key)}" class="agentic-text-field" placeholder="Enter ${escapeHtml(key)}..." oninput="updateMCPResolvedUrl()" style="font-family:monospace; font-size:12px; padding: 6px 8px;">
                    </div>
                `;
            }
            if (varsFieldsEl) varsFieldsEl.innerHTML = varsHtml;
            updateMCPResolvedUrl();
        } else {
            if (varsContainer) varsContainer.style.display = 'none';
        }
    } catch (e) {
        currentParsedMCPConfig = null;
        if (statusEl) {
            statusEl.style.display = 'flex';
            statusEl.className = 'mcp-json-status error';
            if (statusIconEl) statusIconEl.textContent = 'error';
            statusTextEl.textContent = `JSON Error: ${e.message}`;
        }
        if (varsContainer) varsContainer.style.display = 'none';
    }
}

function updateMCPResolvedUrl() {
    if (!currentParsedMCPConfig || !currentParsedMCPConfig.url) return;
    const previewBox = document.getElementById('mcp-json-resolved-preview-box');
    const previewText = document.getElementById('mcp-json-resolved-url-text');
    if (!previewBox || !previewText) return;

    let resolvedUrl = currentParsedMCPConfig.url;
    const varKeys = Object.keys(currentParsedMCPConfig.variables || {});
    for (const key of varKeys) {
        const input = document.getElementById(`mcp-var-val-${key}`);
        const val = input ? input.value.trim() : '';
        const replacement = val || `{${key}}`;
        resolvedUrl = resolvedUrl.split(`{${key}}`).join(replacement);
    }

    previewText.textContent = resolvedUrl;
    previewBox.style.display = 'block';
}

function populateFormFromParsedMCP(parsed) {
    if (!parsed) return;
    const idInput = document.getElementById('mcp-server-id-input');
    const transportSelect = document.getElementById('mcp-transport-type-select');
    const cmdInput = document.getElementById('mcp-server-cmd-input');
    const argsInput = document.getElementById('mcp-server-args-input');
    const urlInput = document.getElementById('mcp-server-url-input');
    const envInput = document.getElementById('mcp-server-env-input');
    const descInput = document.getElementById('mcp-server-desc-input');

    if (idInput) idInput.value = parsed.id || '';
    if (transportSelect) {
        transportSelect.value = parsed.transport_type || (parsed.url ? 'streamable-http' : 'stdio');
        onMCPTransportTypeChange();
    }
    if (cmdInput) cmdInput.value = parsed.command || '';
    if (argsInput) argsInput.value = Array.isArray(parsed.args) ? parsed.args.join(' ') : '';
    if (urlInput) urlInput.value = parsed.url || '';
    if (envInput) envInput.value = (parsed.env && Object.keys(parsed.env).length > 0) ? JSON.stringify(parsed.env, null, 2) : '';
    if (descInput) descInput.value = parsed.description || parsed.title || '';
}

let editingMCPServerId = null;

function editMCPServer(id) {
    const s = mcpServersList.find(x => x.id === id);
    if (!s) {
        console.warn('[MCP UI] Server not found for editing:', id);
        return;
    }

    editingMCPServerId = s.id;
    const modal = document.getElementById('mcp-server-modal');
    if (!modal) return;

    // Update modal header
    const titleEl = document.getElementById('mcp-modal-title');
    const subEl = modal.querySelector('.modal-sub');
    if (titleEl) titleEl.textContent = `Configure MCP Server: ${s.id}`;
    if (subEl) subEl.textContent = `Edit parameters, command arguments, remote URL, or environment variables`;

    // Populate Form Fields
    const idInput = document.getElementById('mcp-server-id-input');
    const transportSelect = document.getElementById('mcp-transport-type-select');
    const cmdInput = document.getElementById('mcp-server-cmd-input');
    const argsInput = document.getElementById('mcp-server-args-input');
    const urlInput = document.getElementById('mcp-server-url-input');
    const envInput = document.getElementById('mcp-server-env-input');
    const descInput = document.getElementById('mcp-server-desc-input');
    const enabledInput = document.getElementById('mcp-server-enabled-input');

    if (idInput) idInput.value = s.id || '';
    if (transportSelect) {
        transportSelect.value = s.transport_type || (s.url ? 'streamable-http' : 'stdio');
        onMCPTransportTypeChange();
    }
    if (cmdInput) cmdInput.value = s.command || '';
    if (argsInput) {
        if (Array.isArray(s.args)) {
            argsInput.value = s.args.join(' ');
        } else {
            argsInput.value = s.args || '';
        }
    }
    if (urlInput) urlInput.value = s.url || '';
    if (envInput) {
        if (s.env && typeof s.env === 'object' && Object.keys(s.env).length > 0) {
            envInput.value = JSON.stringify(s.env, null, 2);
        } else {
            envInput.value = '';
        }
    }
    if (descInput) descInput.value = s.description || '';
    if (enabledInput) enabledInput.checked = s.enabled ?? true;

    // Match preset if known, otherwise custom
    const presetSelect = document.getElementById('mcp-preset-select');
    if (presetSelect) {
        if (s.id === 'filesystem' || (s.command === 'npx' && String(s.args).includes('server-filesystem'))) {
            presetSelect.value = 'filesystem';
        } else if (s.id === 'sqlite' || String(s.args).includes('mcp-server-sqlite')) {
            presetSelect.value = 'sqlite';
        } else if (s.id === 'fetch' || String(s.args).includes('mcp-server-fetch')) {
            presetSelect.value = 'fetch';
        } else if (s.id === 'git' || String(s.args).includes('mcp-server-git')) {
            presetSelect.value = 'git';
        } else if (s.id === 'memory' || String(s.args).includes('server-memory')) {
            presetSelect.value = 'memory';
        } else {
            presetSelect.value = 'custom';
        }
    }

    // Populate Raw JSON editor
    let sampleObj;
    if (s.transport_type === 'streamable-http' || s.transport_type === 'sse' || s.url) {
        sampleObj = {
            server: {
                name: s.id,
                title: s.description || s.id,
                description: s.description || '',
                remotes: [
                    {
                        type: s.transport_type || 'streamable-http',
                        url: s.url || ''
                    }
                ]
            }
        };
        if (s.env && typeof s.env === 'object' && Object.keys(s.env).length > 0) {
            sampleObj.server.remotes[0].headers = s.env;
        }
    } else {
        let cleanArgs = [];
        if (Array.isArray(s.args)) {
            cleanArgs = s.args;
        } else if (s.args) {
            cleanArgs = String(s.args).split(/\s+/).filter(Boolean);
        }
        sampleObj = {
            mcpServers: {
                [s.id]: {
                    command: s.command || 'npx',
                    args: cleanArgs,
                    env: s.env || {},
                    description: s.description || ''
                }
            }
        };
    }

    const jsonInput = document.getElementById('mcp-server-json-input');
    if (jsonInput) {
        jsonInput.value = JSON.stringify(sampleObj, null, 2);
    }
    onMCPJsonInputChange();

    // Update Save button text
    const saveBtn = document.getElementById('mcp-save-btn');
    if (saveBtn) {
        saveBtn.innerHTML = `
            <span class="material-symbols-outlined" style="font-size: 16px;">save</span>
            <span>Save & Reconnect</span>
        `;
    }

    // Start in Form mode
    switchMCPModalMode('form');
    modal.style.display = 'flex';
}

function openAddMCPServerModal() {
    editingMCPServerId = null;
    const modal = document.getElementById('mcp-server-modal');
    if (!modal) return;

    // Reset title and subtitle
    const titleEl = document.getElementById('mcp-modal-title');
    const subEl = modal.querySelector('.modal-sub');
    if (titleEl) titleEl.textContent = 'Configure MCP Server';
    if (subEl) subEl.textContent = 'Add a Model Context Protocol tool server (Local CLI or Remote Streamable-HTTP)';

    // Reset save button text
    const saveBtn = document.getElementById('mcp-save-btn');
    if (saveBtn) {
        saveBtn.innerHTML = `
            <span class="material-symbols-outlined" style="font-size: 16px;">save</span>
            <span>Save & Connect</span>
        `;
    }

    document.getElementById('mcp-preset-select').value = 'custom';
    document.getElementById('mcp-transport-type-select').value = 'stdio';
    onMCPTransportTypeChange();
    document.getElementById('mcp-server-id-input').value = '';
    document.getElementById('mcp-server-cmd-input').value = '';
    document.getElementById('mcp-server-args-input').value = '';
    document.getElementById('mcp-server-url-input').value = '';
    document.getElementById('mcp-server-env-input').value = '';
    document.getElementById('mcp-server-desc-input').value = '';
    document.getElementById('mcp-server-enabled-input').checked = true;
    clearMCPJsonInput();
    switchMCPModalMode('form');
    modal.style.display = 'flex';
}

function closeAddMCPServerModal() {
    editingMCPServerId = null;
    const modal = document.getElementById('mcp-server-modal');
    if (modal) modal.style.display = 'none';
}

function onMCPPresetSelect() {
    const preset = document.getElementById('mcp-preset-select').value;
    if (preset === 'search-registry') {
        switchMCPModalMode('search');
        return;
    }
    if (preset === 'json-custom') {
        switchMCPModalMode('json');
        const jsonInput = document.getElementById('mcp-server-json-input');
        if (jsonInput && !jsonInput.value.trim()) {
            pasteSampleTeamsMCPJson();
        }
        return;
    }

    switchMCPModalMode('form');
    const idInput = document.getElementById('mcp-server-id-input');
    const transportSelect = document.getElementById('mcp-transport-type-select');
    const cmdInput = document.getElementById('mcp-server-cmd-input');
    const argsInput = document.getElementById('mcp-server-args-input');
    const urlInput = document.getElementById('mcp-server-url-input');
    const envInput = document.getElementById('mcp-server-env-input');
    const descInput = document.getElementById('mcp-server-desc-input');

    if (transportSelect) {
        transportSelect.value = 'stdio';
        onMCPTransportTypeChange();
    }
    if (urlInput) urlInput.value = '';

    if (preset === 'filesystem') {
        idInput.value = 'filesystem';
        cmdInput.value = 'npx';
        argsInput.value = '-y @modelcontextprotocol/server-filesystem .';
        descInput.value = 'Workspace filesystem operations via official MCP server';
    } else if (preset === 'sqlite') {
        idInput.value = 'sqlite';
        cmdInput.value = 'uvx';
        argsInput.value = 'mcp-server-sqlite --db-path ./database.db';
        descInput.value = 'SQLite database querying and schema inspection';
    } else if (preset === 'fetch') {
        idInput.value = 'fetch';
        cmdInput.value = 'uvx';
        argsInput.value = 'mcp-server-fetch';
        descInput.value = 'Web page fetching and Markdown conversion';
    } else if (preset === 'git') {
        idInput.value = 'git';
        cmdInput.value = 'uvx';
        argsInput.value = 'mcp-server-git --repository .';
        descInput.value = 'Git repository version control and commits';
    } else if (preset === 'memory') {
        idInput.value = 'memory';
        cmdInput.value = 'npx';
        argsInput.value = '-y @modelcontextprotocol/server-memory';
        descInput.value = 'Knowledge graph memory server';
    }
}

async function saveMCPServerForm() {
    let payload = null;

    if (currentMCPModalMode === 'json') {
        const jsonInput = document.getElementById('mcp-server-json-input');
        const rawText = jsonInput ? jsonInput.value.trim() : '';
        if (!rawText) {
            alert('Please paste or enter an MCP configuration JSON.');
            return;
        }

        let parsed;
        try {
            parsed = parseMCPConfig(rawText);
        } catch (e) {
            alert('Invalid JSON syntax: ' + e.message);
            return;
        }

        let finalUrl = parsed.url;
        // Resolve variables
        const varKeys = Object.keys(parsed.variables || {});
        for (const key of varKeys) {
            const meta = parsed.variables[key] || {};
            const input = document.getElementById(`mcp-var-val-${key}`);
            const val = input ? input.value.trim() : '';
            if (meta.isRequired && !val) {
                alert(`Please provide a value for required variable: {${key}} (${meta.description || key})`);
                if (input) input.focus();
                return;
            }
            if (val) {
                finalUrl = finalUrl.split(`{${key}}`).join(val);
            }
        }

        const id = parsed.id || 'mcp-server';
        payload = {
            id,
            command: parsed.command || '',
            args: parsed.args || [],
            url: finalUrl || '',
            transport_type: parsed.transport_type || (finalUrl ? 'streamable-http' : 'stdio'),
            env: parsed.env || {},
            description: parsed.description || parsed.title || '',
            enabled: document.getElementById('mcp-server-enabled-input')?.checked ?? true
        };
    } else {
        const id = document.getElementById('mcp-server-id-input').value.trim();
        const transport = document.getElementById('mcp-transport-type-select').value;
        const cmd = document.getElementById('mcp-server-cmd-input').value.trim();
        const rawArgs = document.getElementById('mcp-server-args-input').value.trim();
        const url = document.getElementById('mcp-server-url-input').value.trim();
        const rawEnv = document.getElementById('mcp-server-env-input').value.trim();
        const desc = document.getElementById('mcp-server-desc-input').value.trim();
        const enabled = document.getElementById('mcp-server-enabled-input')?.checked ?? true;

        if (!id) {
            alert('Server ID / Name is required.');
            return;
        }

        if (transport === 'streamable-http' || transport === 'sse') {
            if (!url) {
                alert('Remote Server URL is required for remote transport.');
                return;
            }
        } else {
            if (!cmd) {
                alert('Command is required for local stdio transport.');
                return;
            }
        }

        let args = [];
        if (rawArgs.startsWith('[') && rawArgs.endsWith(']')) {
            try { args = JSON.parse(rawArgs); } catch (e) { args = rawArgs.split(/\s+/).filter(Boolean); }
        } else if (rawArgs) {
            args = rawArgs.split(/\s+/).filter(Boolean);
        }

        let env = {};
        if (rawEnv) {
            try {
                env = JSON.parse(rawEnv);
            } catch (e) {
                console.warn('[MCP UI] Invalid JSON for env, ignoring');
            }
        }

        payload = {
            id,
            command: cmd,
            args,
            url: (transport === 'streamable-http' || transport === 'sse') ? url : '',
            transport_type: transport,
            env,
            description: desc,
            enabled
        };
    }

    if (editingMCPServerId) {
        payload.old_id = editingMCPServerId;
    }

    try {
        const res = await fetch(`${getApiBase()}/v1/mcp/servers`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await res.json();
        closeAddMCPServerModal();
        if (data && data.servers) {
            mcpServersList = data.servers;
            renderMCPServers(mcpServersList);
        } else {
            await fetchMCPServers();
        }
    } catch (e) {
        alert(`Failed to save MCP server: ${e.message}`);
    }
}

function initMCPUI() {
    fetchMCPServers();
}

// ════════════════════════════════════════════════════════════════════════════════
//  3D Detection & Content Classifier
// ════════════════════════════════════════════════════════════════════════════════

function is3DContent(code, lang) {
    if (!code || typeof code !== 'string') return false;

    const trimmed = code.trim();
    if (trimmed.length < 20) return false;
    // Full standalone HTML documents (`<!DOCTYPE html>` / `<html>...</html>`) belong in Live Preview (`tab-preview`)
    if (isFullHtmlDocument(trimmed)) return false;

    // Check for an explicit 3D scene/model creation function (createScene, createModel, initModel)
    const funcPattern = /(?:(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+(?:createModel|createScene|initModel)\s*\(|(?:const|let|var)\s+(?:createModel|createScene|initModel)\s*=\s*(?:async\s*)?(?:function\b|\([^)]*\)\s*=>|[a-zA-Z0-9_$]+\s*=>))/i;
    if (funcPattern.test(trimmed)) {
        // Ensure the function body actually references 3D constructs (THREE, scene, helpers, geometry, mesh)
        if (/\b(?:THREE|scene|helpers|geometry|material|mesh)\b/i.test(trimmed)) {
            return true;
        }
    }

    // Direct scene construction fallback: explicit scene.add(...) with new THREE.* objects
    if (/\bscene\.add\s*\(/.test(trimmed) && (/\bnew\s+THREE\./.test(trimmed) || /\bTHREE\.(?:Mesh|Group|Points|Line|LineSegments)\b/.test(trimmed))) {
        return true;
    }

    return false;
}

// ════════════════════════════════════════════════════════════════════════════════
//  Vision Capabilities & Image Attachment Handling
// ════════════════════════════════════════════════════════════════════════════════

let activeImageAttachment = null;
let currentModelHasVision = false;

function updateVisionUploadVisibility() {
    const uploadBtn = document.getElementById('vision-upload-btn');
    if (!uploadBtn) return;
    if (currentModelHasVision) {
        uploadBtn.classList.remove('hidden');
    } else {
        uploadBtn.classList.add('hidden');
        removeImageAttachment();
    }
}

function triggerVisionUpload() {
    const fileInput = document.getElementById('vision-file-input');
    if (fileInput) fileInput.click();
}

function handleVisionFileSelect(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    processImageFile(file);
    event.target.value = '';
}

function processImageFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please select an image file (PNG, JPG, WebP, BMP).');
        return;
    }
    const reader = new FileReader();
    reader.onload = function(e) {
        const dataUrl = e.target.result;
        const img = new Image();
        img.onload = function() {
            activeImageAttachment = {
                filename: file.name,
                filesize: `${img.width}x${img.height}`,
                dataUrl: dataUrl
            };
            window.__lastUploadedImage = dataUrl;
            window.__lastUploadedImageElement = img;
            renderImageAttachmentChip();
            if (typeof ThreeStudio !== 'undefined' && ThreeStudio.updatePhotoTextureButtons) {
                ThreeStudio.updatePhotoTextureButtons();
            }
        };
        img.src = dataUrl;
    };
    reader.readAsDataURL(file);
}

function renderImageAttachmentChip() {
    const chip = document.getElementById('image-attachment-preview');
    const thumb = document.getElementById('attachment-thumb-img');
    const nameEl = document.getElementById('attachment-filename');
    const sizeEl = document.getElementById('attachment-filesize');
    if (!chip || !thumb) return;

    if (activeImageAttachment) {
        thumb.src = activeImageAttachment.dataUrl;
        if (nameEl) nameEl.textContent = activeImageAttachment.filename;
        if (sizeEl) sizeEl.textContent = activeImageAttachment.filesize;
        chip.classList.remove('hidden');
    } else {
        chip.classList.add('hidden');
    }
}

function removeImageAttachment() {
    activeImageAttachment = null;
    const chip = document.getElementById('image-attachment-preview');
    if (chip) chip.classList.add('hidden');
}

// ── Full-Size Image Lightbox Viewer (Dropped / Attached / Chat Images) ──
function openImageLightbox(src, filename = 'image.png', dimensionsStr = '') {
    if (!src) return;
    const modal = document.getElementById('image-lightbox-modal');
    const stage = document.getElementById('image-lightbox-stage');
    const imgEl = document.getElementById('image-lightbox-img');
    const nameEl = document.getElementById('lightbox-filename');
    const dimsEl = document.getElementById('lightbox-dimensions');
    const zoomBtn = document.getElementById('lightbox-zoom-btn');
    if (!modal || !imgEl || !stage) return;

    stage.classList.remove('actual-size');
    if (zoomBtn) {
        zoomBtn.classList.remove('active');
        zoomBtn.textContent = '1:1';
    }
    if (nameEl) nameEl.textContent = filename || 'image.png';
    if (dimsEl) dimsEl.textContent = dimensionsStr ? `· ${dimensionsStr}` : '';

    imgEl.onload = () => {
        if (dimsEl && imgEl.naturalWidth && imgEl.naturalHeight) {
            dimsEl.textContent = `· ${imgEl.naturalWidth}×${imgEl.naturalHeight}`;
        }
    };
    imgEl.src = src;
    imgEl.dataset.downloadName = filename || 'image.png';
    modal.classList.remove('hidden');
}

function closeImageLightbox() {
    const modal = document.getElementById('image-lightbox-modal');
    const imgEl = document.getElementById('image-lightbox-img');
    if (!modal) return;
    modal.classList.add('hidden');
    if (imgEl) imgEl.removeAttribute('src');
}

function toggleLightboxActualSize() {
    const stage = document.getElementById('image-lightbox-stage');
    const zoomBtn = document.getElementById('lightbox-zoom-btn');
    if (!stage) return;
    const isActual = stage.classList.toggle('actual-size');
    if (zoomBtn) {
        zoomBtn.classList.toggle('active', isActual);
        zoomBtn.textContent = isActual ? 'Fit' : '1:1';
    }
}

function downloadLightboxImage() {
    const imgEl = document.getElementById('image-lightbox-img');
    if (!imgEl || !imgEl.src) return;
    const a = document.createElement('a');
    a.href = imgEl.src;
    a.download = imgEl.dataset.downloadName || 'image.png';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
}

document.addEventListener('click', (ev) => {
    const target = ev.target;
    if (!target || !target.closest) return;

    // 1. Inside lightbox: clicking backdrop closes; clicking image toggles 1:1 native pixel size
    const lbStage = target.closest('#image-lightbox-stage');
    if (lbStage) {
        if (target.id === 'image-lightbox-img') {
            ev.stopPropagation();
            toggleLightboxActualSize();
        } else {
            closeImageLightbox();
        }
        return;
    }

    // 2. Dropped/attached image preview chip above prompt box (ignore action buttons)
    const pendingPreview = target.closest('#image-attachment-preview');
    if (pendingPreview && !target.closest('button')) {
        if (activeImageAttachment && activeImageAttachment.dataUrl) {
            ev.preventDefault();
            openImageLightbox(
                activeImageAttachment.dataUrl,
                activeImageAttachment.filename || 'image.png',
                activeImageAttachment.filesize || ''
            );
        }
        return;
    }

    // 3. Sent user message image attachment card
    const userImgCard = target.closest('.user-msg-attachment');
    if (userImgCard) {
        const img = userImgCard.querySelector('img');
        if (img && img.src) {
            ev.preventDefault();
            openImageLightbox(
                img.src,
                userImgCard.dataset.filename || 'image.png',
                userImgCard.dataset.filesize || ''
            );
        }
        return;
    }

    // 4. Standalone images rendered inside chat content (excluding Minnie avatar slots & linked thumbnails)
    if (target.tagName === 'IMG' && target.closest('.msg-content') &&
        !target.closest('a, button, .minnie-inline-slot, .minnie-avatar-wrap, .yt-card')) {
        if (target.src) {
            ev.preventDefault();
            openImageLightbox(target.src, target.alt || 'image.png', '');
        }
    }
});

document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') {
        const modal = document.getElementById('image-lightbox-modal');
        if (modal && !modal.classList.contains('hidden')) {
            ev.preventDefault();
            closeImageLightbox();
        }
    }
});

function getLastUploadedPhoto() {
    if (window.__lastUploadedImage) return window.__lastUploadedImage;
    if (typeof chatHistory !== 'undefined' && Array.isArray(chatHistory)) {
        for (let i = chatHistory.length - 1; i >= 0; i--) {
            const m = chatHistory[i];
            if (m.role === 'user' && Array.isArray(m.content)) {
                for (const part of m.content) {
                    if (part.type === 'image_url' && part.image_url && part.image_url.url) {
                        window.__lastUploadedImage = part.image_url.url;
                        return part.image_url.url;
                    }
                }
            }
        }
    }
    const imgs = document.querySelectorAll('.user-msg-attachment img, .message.user img, #attachment-thumb, .msg-user img');
    if (imgs.length > 0) {
        const lastImg = imgs[imgs.length - 1];
        if (lastImg.src && lastImg.src.startsWith('data:image/')) {
            window.__lastUploadedImage = lastImg.src;
            return lastImg.src;
        }
    }
    return '';
}

function quickPromptModel3D() {
    window.lastUserPromptWas3D = true;
    if (!isPreviewOpen) openPreviewPanel();
    switchPreviewTab('tab-3d');
    if (chatInput) {
        chatInput.value = 'Reconstruct an accurate, watertight 3D model matching the exact shape, silhouette, proportions, and layout of every object visible in this attached image (do not add flat background wall planes unless part of the object).\n\nMODELING & TEXTURING RULES:\n1. Semantic Part Decomposition: Model every distinct object and structural part (body, stem, tip, handle, base, etc.) as a separate named Mesh (`helpers.createPart(name, geometry, material, scene)`).\n2. Part-Specific Textures & Safe Color Sampling: Crop clean sub-regions with `helpers.cropTexture(inputImage, uMin, vMin, uMax, vMax)` or sample regions with `helpers.sampleRegionColor(inputImage, uMin, vMin, uMax, vMax)`. For tiny/thin parts (<5% width like stems/tips) assign realistic PBR colors directly rather than risking background pixel hits.\n3. Organic Tapering & Zero Double-Translation: Use `helpers.createCappedSweep(pts, { radialSegments: 48 })` (tapering `r -> 0.025` at tips/necks), `helpers.createWatertightLathe`, or `helpers.createCappedTube`. NEVER set `mesh.position` on sweep/tube geometries whose `pts` are already in parent coordinates (keep `mesh.position.set(0,0,0)`), and attach origin-centered primitives at the exact `pts[0]` / `pts[pts.length - 1]` endpoints embedded 5-10% into the body.\n\nOutput Three.js `function createModel(scene, THREE, inputImage, helpers) { ... }` directly inside a ```javascript code block.';
        chatInput.focus();
        sendBtn.disabled = false;
    }
}

function setupVisionDragAndDrop() {
    window.addEventListener('dragover', (e) => {
        const types = e.dataTransfer?.types;
        if (types && (types.includes('Files') || types.includes('public.file-url'))) {
            e.preventDefault();
        }
    });
    window.addEventListener('drop', (e) => {
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            const file = e.dataTransfer.files[0];
            if (file.type.startsWith('image/')) {
                e.preventDefault();
                currentModelHasVision = true;
                updateVisionUploadVisibility();
                processImageFile(file);
            }
        }
    });

    const handlePasteEvent = (e) => {
        const items = (e.clipboardData || e.originalEvent?.clipboardData)?.items;
        if (!items) return;
        for (let i = 0; i < items.length; i++) {
            if (items[i].type && items[i].type.indexOf('image') !== -1) {
                const file = items[i].getAsFile();
                if (file) {
                    currentModelHasVision = true;
                    updateVisionUploadVisibility();
                    processImageFile(file);
                    e.preventDefault();
                    if (chatInput) chatInput.focus();
                    break;
                }
            }
        }
    };

    if (chatInput) {
        chatInput.addEventListener('paste', handlePasteEvent);
    }
    window.addEventListener('paste', (e) => {
        // Fallback: If not already focused in another text input, catch paste on window
        const activeTag = document.activeElement ? document.activeElement.tagName.toLowerCase() : '';
        if (activeTag !== 'textarea' && activeTag !== 'input') {
            handlePasteEvent(e);
        }
    });
}

// ════════════════════════════════════════════════════════════════════════════════
//  Interactive 3D Studio (Three.js Visualizer & Editor)
// ════════════════════════════════════════════════════════════════════════════════

const ThreeStudio = {
    isInitialized: false,
    scene: null,
    camera: null,
    renderer: null,
    controls: null,
    transformControls: null,
    modelGroup: null,
    selectedObject: null,
    vertexMode: false,
    vertexHandlesGroup: null,
    wireframeMode: false,
    gridHelper: null,
    raycaster: null,
    mouse: null,
    canvasEl: null,
    currentCode: '',

    helpers: {
        /**
         * Ensures a LatheGeometry profile starts strictly at x=0 and ends at x=0,
         * completely sealing top and bottom holes.
         */
        createWatertightLathe(points, segments = 32, phiStart = 0, phiLength = Math.PI * 2) {
            if (!Array.isArray(points) || points.length < 2) {
                return new THREE.BufferGeometry();
            }
            const pts = points.map(p => (p instanceof THREE.Vector2 ? p.clone() : new THREE.Vector2(p.x, p.y)));

            // Ensure bottom point starts at x=0
            if (pts[0].x > 0.001) {
                pts.unshift(new THREE.Vector2(0, pts[0].y));
            }
            // Ensure top point ends at x=0
            if (pts[pts.length - 1].x > 0.001) {
                pts.push(new THREE.Vector2(0, pts[pts.length - 1].y));
            }

            const LatheCtor = THREE.LatheBufferGeometry || THREE.LatheGeometry;
            let geom = new LatheCtor(pts, Math.max(segments, 16), phiStart, phiLength);
            if (geom.vertices && !geom.attributes && THREE.BufferGeometry) {
                geom = new THREE.BufferGeometry().fromGeometry(geom);
            }
            geom.computeVertexNormals();
            return geom;
        },

        /**
         * Creates a vessel (cup, mug, bowl, vase, bottle) with TRUE solid wall thickness
         * (outer shell + rounded rim + inner shell + solid bottom), eliminating paper-thin hollow geometry!
         */
        createHollowVessel(points, wallThickness = 0.08, segments = 32) {
            if (!Array.isArray(points) || points.length < 2) {
                return new THREE.BufferGeometry();
            }
            const outer = points.map(p => (p instanceof THREE.Vector2 ? p.clone() : new THREE.Vector2(p.x, p.y)));

            // Ensure outer starts at x=0
            if (outer[0].x > 0.001) {
                outer.unshift(new THREE.Vector2(0, outer[0].y));
            }

            const t = Math.max(0.01, wallThickness);
            const closedProfile = [];

            // 1. Add outer profile points from bottom to top rim
            for (let i = 0; i < outer.length; i++) {
                closedProfile.push(outer[i]);
            }

            // 2. Add rim connector (rounded or flat inward offset)
            const rimTop = outer[outer.length - 1];
            const innerRimX = Math.max(0.02, rimTop.x - t);
            closedProfile.push(new THREE.Vector2(innerRimX, rimTop.y));

            // 3. Generate inner profile points going downward
            for (let i = outer.length - 2; i >= 1; i--) {
                const p = outer[i];
                const innerX = Math.max(0.01, p.x - t);
                const innerY = p.y;
                closedProfile.push(new THREE.Vector2(innerX, innerY));
            }

            // 4. Inner bottom closure at x=0
            const innerBottomY = outer[0].y + t;
            closedProfile.push(new THREE.Vector2(0, innerBottomY));

            const geom = new THREE.LatheGeometry(closedProfile, Math.max(segments, 24));
            geom.computeVertexNormals();
            return geom;
        },

        /**
         * Creates a tube along a 3D curve with sealed hemispherical/disc end caps.
         * Solves the open-ended tube problem for handles, spouts, wires, and pipes.
         */
        /**
         * Sweeps a variable-radius circular/elliptical cross-section along an array of spine points
         * [{x, y, z?, r?, rx?, ry?}, ...] or [THREE.Vector3, ...] with watertight end caps and clean cylindrical UVs.
         */
        createCappedSweep(points, options = {}) {
            if (!Array.isArray(points) || points.length < 2) {
                return new THREE.CylinderGeometry(0.15, 0.15, 1.0, 24);
            }
            const opts = (typeof options === 'number') ? { radialSegments: options } : (options || {});
            const radialSegments = Math.max(8, Math.floor(opts.radialSegments || opts.segments || 32));
            const defaultR = typeof opts.radius === 'number' ? opts.radius : 0.15;

            const spine = points.map((p, idx) => {
                const t = points.length > 1 ? idx / (points.length - 1) : 0;
                if (Array.isArray(p)) {
                    return {
                        pos: new THREE.Vector3(Number(p[0]) || 0, Number(p[1]) || 0, Number(p[2]) || 0),
                        rx: Number(p[3] !== undefined ? p[3] : defaultR),
                        ry: Number(p[4] !== undefined ? p[4] : (p[3] !== undefined ? p[3] : defaultR))
                    };
                }
                const pos = p.isVector3 ? p.clone() : new THREE.Vector3(Number(p.x) || 0, Number(p.y) || 0, Number(p.z) || 0);
                let rVal = (typeof opts.radiusFn === 'function') ? opts.radiusFn(t, idx) : (p.r !== undefined ? Number(p.r) : (p.radius !== undefined ? Number(p.radius) : defaultR));
                if (!Number.isFinite(rVal) || rVal < 0) rVal = defaultR;
                const rx = p.rx !== undefined ? Number(p.rx) : rVal;
                const ry = p.ry !== undefined ? Number(p.ry) : rVal;
                return { pos, rx: Math.max(1e-4, rx), ry: Math.max(1e-4, ry) };
            });

            // Smoothly subdivide sparse control cages (3..28 points) via Catmull-Rom so 8-12 point curves render silky-smooth
            if (opts.smooth !== false && spine.length >= 3 && spine.length <= 28) {
                const targetSamples = Math.max(48, spine.length * 5);
                const posCurve = new THREE.CatmullRomCurve3(spine.map(s => s.pos), false, 'centripetal');
                const sampleScalar = (arr, tNorm) => {
                    const f = tNorm * (arr.length - 1);
                    const i1 = Math.min(arr.length - 1, Math.max(0, Math.floor(f)));
                    const i0 = Math.max(0, i1 - 1);
                    const i2 = Math.min(arr.length - 1, i1 + 1);
                    const i3 = Math.min(arr.length - 1, i1 + 2);
                    const u = f - i1;
                    const p0 = arr[i0], p1 = arr[i1], p2 = arr[i2], p3 = arr[i3];
                    // Monotone-safe Catmull-Rom clamped to local segment bounds so radii never overshoot negative
                    const cr = 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u * u * u);
                    const lo = Math.min(p0, p1, p2) * 0.85;
                    const hi = Math.max(p0, p1, p2) * 1.15;
                    return Math.max(1e-4, Math.min(hi, Math.max(lo, cr)));
                };
                const rxArr = spine.map(s => s.rx);
                const ryArr = spine.map(s => s.ry);
                const smoothSpine = [];
                for (let k = 0; k <= targetSamples; k++) {
                    const tNorm = k / targetSamples;
                    smoothSpine.push({
                        pos: posCurve.getPoint(tNorm),
                        rx: sampleScalar(rxArr, tNorm),
                        ry: sampleScalar(ryArr, tNorm)
                    });
                }
                spine.length = 0;
                spine.push(...smoothSpine);
            }

            // Auto-round blunt open-cut ends (rx/ry > 0.035) with smooth hemispherical dome rings unless flatCaps: true
            if (opts.flatCaps !== true && spine.length >= 2) {
                const s0 = spine[0];
                const s1 = spine[1];
                const startDir = new THREE.Vector3().subVectors(s0.pos, s1.pos);
                if (startDir.lengthSq() > 1e-10) startDir.normalize(); else startDir.set(0, -1, 0);
                const r0Avg = 0.5 * (s0.rx + s0.ry);
                if (r0Avg > 0.035) {
                    const b1 = { pos: s0.pos.clone().addScaledVector(startDir, r0Avg * 0.30), rx: s0.rx * 0.74, ry: s0.ry * 0.74 };
                    const b2 = { pos: s0.pos.clone().addScaledVector(startDir, r0Avg * 0.54), rx: s0.rx * 0.38, ry: s0.ry * 0.38 };
                    spine.unshift(b2, b1);
                }

                const sLast = spine[spine.length - 1];
                const sPrev = spine[spine.length - 2];
                const endDir = new THREE.Vector3().subVectors(sLast.pos, sPrev.pos);
                if (endDir.lengthSq() > 1e-10) endDir.normalize(); else endDir.set(0, 1, 0);
                const rEndAvg = 0.5 * (sLast.rx + sLast.ry);
                if (rEndAvg > 0.035) {
                    const e1 = { pos: sLast.pos.clone().addScaledVector(endDir, rEndAvg * 0.30), rx: sLast.rx * 0.74, ry: sLast.ry * 0.74 };
                    const e2 = { pos: sLast.pos.clone().addScaledVector(endDir, rEndAvg * 0.54), rx: sLast.rx * 0.38, ry: sLast.ry * 0.38 };
                    spine.push(e1, e2);
                }
            }

            const N = spine.length;
            const tangents = [];
            for (let i = 0; i < N; i++) {
                const prev = spine[Math.max(0, i - 1)].pos;
                const next = spine[Math.min(N - 1, i + 1)].pos;
                const tan = new THREE.Vector3().subVectors(next, prev);
                if (tan.lengthSq() < 1e-10) tan.set(0, 1, 0);
                else tan.normalize();
                tangents.push(tan);
            }

            // Parallel-transport frames so curved sweeps (like bananas, horns, handles) never twist or flip
            const normals = [];
            const binormals = [];
            let initUp = new THREE.Vector3(0, 0, 1);
            if (Math.abs(tangents[0].dot(initUp)) > 0.92) initUp.set(1, 0, 0);
            let curN = new THREE.Vector3().crossVectors(initUp, tangents[0]).normalize();
            let curB = new THREE.Vector3().crossVectors(tangents[0], curN).normalize();
            normals.push(curN.clone());
            binormals.push(curB.clone());

            for (let i = 1; i < N; i++) {
                const prevT = tangents[i - 1];
                const curT = tangents[i];
                const axis = new THREE.Vector3().crossVectors(prevT, curT);
                if (axis.lengthSq() > 1e-10) {
                    axis.normalize();
                    const angle = Math.acos(Math.max(-1, Math.min(1, prevT.dot(curT))));
                    curN = curN.clone().applyAxisAngle(axis, angle).normalize();
                }
                curB = new THREE.Vector3().crossVectors(curT, curN).normalize();
                curN = new THREE.Vector3().crossVectors(curB, curT).normalize();
                normals.push(curN);
                binormals.push(curB);
            }

            const positions = [];
            const uvs = [];
            const indices = [];
            const ringStride = radialSegments + 1;

            for (let i = 0; i < N; i++) {
                const v = i / (N - 1);
                const { pos, rx, ry } = spine[i];
                const nVec = normals[i];
                const bVec = binormals[i];
                for (let j = 0; j <= radialSegments; j++) {
                    const u = j / radialSegments;
                    const theta = u * Math.PI * 2;
                    const ct = Math.cos(theta);
                    const st = Math.sin(theta);
                    positions.push(
                        pos.x + ct * rx * nVec.x + st * ry * bVec.x,
                        pos.y + ct * rx * nVec.y + st * ry * bVec.y,
                        pos.z + ct * rx * nVec.z + st * ry * bVec.z
                    );
                    uvs.push(u, v);
                }
            }

            for (let i = 0; i < N - 1; i++) {
                for (let j = 0; j < radialSegments; j++) {
                    const a = i * ringStride + j;
                    const b = (i + 1) * ringStride + j;
                    const c = (i + 1) * ringStride + (j + 1);
                    const d = i * ringStride + (j + 1);
                    indices.push(a, b, d);
                    indices.push(b, c, d);
                }
            }

            // Start cap
            const startCapOut = opts.flatCaps === true ? 0 : (0.32 * (spine[0].rx + spine[0].ry) * 0.5);
            const startPole = spine[0].pos.clone().addScaledVector(tangents[0], -startCapOut);
            const startCenterIdx = positions.length / 3;
            positions.push(startPole.x, startPole.y, startPole.z);
            uvs.push(0.5, 0.0);
            for (let j = 0; j < radialSegments; j++) {
                indices.push(startCenterIdx, j + 1, j);
            }

            // End cap
            const endCapOut = opts.flatCaps === true ? 0 : (0.32 * (spine[N - 1].rx + spine[N - 1].ry) * 0.5);
            const endPole = spine[N - 1].pos.clone().addScaledVector(tangents[N - 1], endCapOut);
            const endCenterIdx = positions.length / 3;
            const lastRingOffset = (N - 1) * ringStride;
            positions.push(endPole.x, endPole.y, endPole.z);
            uvs.push(0.5, 1.0);
            for (let j = 0; j < radialSegments; j++) {
                indices.push(endCenterIdx, lastRingOffset + j, lastRingOffset + j + 1);
            }

            const geom = new THREE.BufferGeometry();
            geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
            geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
            geom.setIndex(indices);
            geom.computeVertexNormals();
            // Self-alias .geometry so both `const geo = createCappedSweep(...)` AND `const { geometry } = createCappedSweep(...)` work!
            try { Object.defineProperty(geom, 'geometry', { value: geom, configurable: true }); } catch (_) {}
            return geom;
        },

        createTaperedTube(points, options = {}) {
            return this.createCappedSweep(points, options);
        },

        createSweptTube(points, options = {}) {
            return this.createCappedSweep(points, options);
        },

        createCappedTube(curveOrRadius, tubularSegmentsOrHeight = 64, radiusOrMat = 0.1, radialSegments = 16, closed = false, targetScene = null) {
            // Handle numeric cylinder / capped tube invocation: helpers.createCappedTube(radius, height, material, scene)
            if (typeof curveOrRadius === 'number') {
                const radius = Math.max(0.01, curveOrRadius);
                const height = typeof tubularSegmentsOrHeight === 'number' ? Math.max(0.01, tubularSegmentsOrHeight) : 1.0;
                const mat = (radiusOrMat && (radiusOrMat.isMaterial || (typeof radiusOrMat === 'object' && !radiusOrMat.isBufferGeometry && !radiusOrMat.isGeometry))) ? radiusOrMat : null;
                const radSegs = typeof radialSegments === 'number' ? radialSegments : 24;
                const cylGeom = new THREE.CylinderGeometry(radius, radius, height, radSegs, 1, false);
                cylGeom.computeVertexNormals();
                if (mat) {
                    const mesh = new THREE.Mesh(cylGeom, mat);
                    const sceneToAdd = (targetScene && typeof targetScene.add === 'function') ? targetScene : ((closed && typeof closed.add === 'function') ? closed : null);
                    if (sceneToAdd) sceneToAdd.add(mesh);
                    return mesh;
                }
                return cylGeom;
            }

            // Handle variable-radius point objects passed to createCappedTube
            if (Array.isArray(curveOrRadius) && curveOrRadius.length >= 2 && curveOrRadius[0] && !curveOrRadius[0].isVector3 && (curveOrRadius[0].r !== undefined || curveOrRadius[0].radius !== undefined)) {
                const opts = (typeof radiusOrMat === 'object' && radiusOrMat !== null) ? radiusOrMat : (typeof tubularSegmentsOrHeight === 'object' && tubularSegmentsOrHeight !== null ? tubularSegmentsOrHeight : {});
                return this.createCappedSweep(curveOrRadius, opts);
            }

            // Convert Array of points ([Vector3, ...] or [{x,y,z}, ...] or [[x,y,z], ...]) into a THREE.Curve automatically!
            let curve = curveOrRadius;
            if (Array.isArray(curveOrRadius)) {
                const vecs = curveOrRadius.map(p => {
                    if (p && p.isVector3) return p.clone();
                    if (Array.isArray(p)) return new THREE.Vector3(Number(p[0]) || 0, Number(p[1]) || 0, Number(p[2]) || 0);
                    if (p && typeof p === 'object') return new THREE.Vector3(Number(p.x) || 0, Number(p.y) || 0, Number(p.z) || 0);
                    return new THREE.Vector3();
                });
                if (vecs.length < 2) {
                    return new THREE.CylinderGeometry(0.1, 0.1, 0.5, 16);
                } else if (vecs.length === 2) {
                    curve = new THREE.LineCurve3(vecs[0], vecs[1]);
                } else {
                    curve = new THREE.CatmullRomCurve3(vecs);
                }
            }

            if (!curve || typeof curve.getPoint !== 'function') {
                return new THREE.CylinderGeometry(0.1, 0.1, 0.5, 16);
            }

            // Smart signature resolution:
            // Standard: (curve, tubularSegments = 64, radius = 0.1, radialSegments = 16, closed = false)
            // LLM shorthand: (curveOrPts, radiusFloat, { radialSegments, tubularSegments, closed })
            let tubularSegments = 64;
            let radius = 0.1;
            let radSegs = 16;
            let isClosed = Boolean(closed);

            if (typeof tubularSegmentsOrHeight === 'object' && tubularSegmentsOrHeight !== null) {
                const o = tubularSegmentsOrHeight;
                tubularSegments = Math.max(4, Math.floor(o.tubularSegments || o.segments || 48));
                radius = typeof o.radius === 'number' ? o.radius : 0.1;
                radSegs = Math.max(6, Math.floor(o.radialSegments || 20));
                isClosed = Boolean(o.closed);
            } else if (typeof tubularSegmentsOrHeight === 'number' && (!Number.isInteger(tubularSegmentsOrHeight) || tubularSegmentsOrHeight < 4) &&
                       (radiusOrMat === undefined || typeof radiusOrMat === 'object')) {
                // 2nd arg is float radius, e.g. createCappedTube(pts, 0.07, { radialSegments: 24 })
                radius = Math.max(0.002, tubularSegmentsOrHeight);
                const o = (typeof radiusOrMat === 'object' && radiusOrMat !== null) ? radiusOrMat : {};
                tubularSegments = Math.max(4, Math.floor(o.tubularSegments || o.segments || (Array.isArray(curveOrRadius) && curveOrRadius.length === 2 ? 8 : 48)));
                radSegs = Math.max(6, Math.floor(o.radialSegments || (typeof radialSegments === 'number' ? radialSegments : 20)));
                if (o.closed !== undefined) isClosed = Boolean(o.closed);
            } else {
                tubularSegments = typeof tubularSegmentsOrHeight === 'number' ? Math.max(4, Math.floor(tubularSegmentsOrHeight)) : 64;
                radius = typeof radiusOrMat === 'number' ? Math.max(0.002, radiusOrMat) : 0.1;
                if (typeof radialSegments === 'object' && radialSegments !== null) {
                    radSegs = Math.max(6, Math.floor(radialSegments.radialSegments || 16));
                    if (radialSegments.closed !== undefined) isClosed = Boolean(radialSegments.closed);
                } else {
                    radSegs = typeof radialSegments === 'number' ? Math.max(6, Math.floor(radialSegments)) : 16;
                }
            }

            const tubeGeom = new THREE.TubeGeometry(curve, tubularSegments, radius, radSegs, isClosed);
            if (isClosed) {
                tubeGeom.computeVertexNormals();
                return tubeGeom;
            }

            // Generate start and end spherical caps
            try {
                const p0 = curve.getPointAt(0);
                const p1 = curve.getPointAt(1);

                const cap0 = new THREE.SphereGeometry(radius, radSegs, Math.max(4, Math.floor(radSegs / 2)));
                cap0.translate(p0.x, p0.y, p0.z);

                const cap1 = new THREE.SphereGeometry(radius, radSegs, Math.max(4, Math.floor(radSegs / 2)));
                cap1.translate(p1.x, p1.y, p1.z);

                if (THREE.BufferGeometryUtils && typeof THREE.BufferGeometryUtils.mergeBufferGeometries === 'function') {
                    const merged = THREE.BufferGeometryUtils.mergeBufferGeometries([tubeGeom, cap0, cap1]);
                    if (merged) {
                        merged.computeVertexNormals();
                        return merged;
                    }
                }
            } catch(e) {
                console.warn('[3D Studio helpers.createCappedTube] merge fallback:', e);
            }
            tubeGeom.computeVertexNormals();
            return tubeGeom;
        },

        /**
         * Creates a smooth beveled / rounded box without razor-sharp polygon edges.
         */
        createRoundedBox(width = 1, height = 1, depth = 1, radius = 0.08, smoothness = 4) {
            const r = Math.min(radius, width / 2 - 0.001, height / 2 - 0.001, depth / 2 - 0.001);
            if (r <= 0) {
                return new THREE.BoxGeometry(width, height, depth);
            }
            const shape = new THREE.Shape();
            const w = width - 2 * r;
            const h = height - 2 * r;
            shape.moveTo(-w / 2, -h / 2 - r);
            shape.lineTo(w / 2, -h / 2 - r);
            shape.absarc(w / 2, -h / 2, r, -Math.PI / 2, 0, false);
            shape.lineTo(w / 2 + r, h / 2);
            shape.absarc(w / 2, h / 2, r, 0, Math.PI / 2, false);
            shape.lineTo(-w / 2, h / 2 + r);
            shape.absarc(-w / 2, h / 2, r, Math.PI / 2, Math.PI, false);
            shape.lineTo(-w / 2 - r, -h / 2);
            shape.absarc(-w / 2, -h / 2, r, Math.PI, Math.PI * 1.5, false);
            shape.closePath();

            const extrudeSettings = {
                depth: Math.max(0.01, depth - 2 * r),
                bevelEnabled: true,
                bevelSegments: Math.max(2, smoothness),
                steps: 1,
                bevelSize: r,
                bevelThickness: r
            };
            const geom = new THREE.ExtrudeGeometry(shape, extrudeSettings);
            geom.center();
            geom.computeVertexNormals();
            return geom;
        },

        /**
         * Creates a watertight capsule (cylinder with hemispherical caps).
         */
        createCapsule(radius = 0.2, length = 0.8, capSegments = 8, radialSegments = 24) {
            const cylH = Math.max(0.01, length);
            const cyl = new THREE.CylinderGeometry(radius, radius, cylH, radialSegments, 1, true);
            const topCap = new THREE.SphereGeometry(radius, radialSegments, capSegments, 0, Math.PI * 2, 0, Math.PI / 2);
            topCap.translate(0, cylH / 2, 0);
            const botCap = new THREE.SphereGeometry(radius, radialSegments, capSegments, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2);
            botCap.translate(0, -cylH / 2, 0);

            if (THREE.BufferGeometryUtils && typeof THREE.BufferGeometryUtils.mergeBufferGeometries === 'function') {
                const merged = THREE.BufferGeometryUtils.mergeBufferGeometries([cyl, topCap, botCap]);
                if (merged) {
                    const welded = THREE.BufferGeometryUtils.mergeVertices(merged, 1e-4);
                    welded.computeVertexNormals();
                    return welded;
                }
            }
            const fallback = new THREE.CylinderGeometry(radius, radius, cylH, radialSegments, 1, false);
            fallback.computeVertexNormals();
            return fallback;
        },

        /**
         * Welds duplicate vertices to eliminate seam cracks and recalculates smooth normals.
         */
        weldAndSmooth(geometry, tolerance = 1e-4) {
            if (!geometry) return geometry;
            let res = geometry;
            if (THREE.BufferGeometryUtils && typeof THREE.BufferGeometryUtils.mergeVertices === 'function') {
                try {
                    res = THREE.BufferGeometryUtils.mergeVertices(geometry, tolerance);
                } catch(e) {}
            }
            try {
                res.computeVertexNormals();
            } catch(e) {}
            return res;
        },

        /**
         * Helper to create a production-quality PBR material with DoubleSide enabled.
         */
        createPBRMaterial(options = {}) {
            return new THREE.MeshStandardMaterial({
                color: options.color !== undefined ? options.color : 0x3b82f6,
                roughness: options.roughness !== undefined ? options.roughness : 0.35,
                metalness: options.metalness !== undefined ? options.metalness : 0.1,
                side: THREE.DoubleSide,
                shadowSide: THREE.DoubleSide,
                ...options
            });
        },

        /**
         * Generates cylindrical UV coordinates around the Y-axis.
         */
        applyCylindricalUV(geometry) {
            if (!geometry) return geometry;
            try {
                if (geometry.vertices && !geometry.attributes && typeof THREE.BufferGeometry === 'function') {
                    geometry = new THREE.BufferGeometry().fromGeometry(geometry);
                }
                geometry.computeBoundingBox();
                const bbox = geometry.boundingBox || new THREE.Box3();
                const pos = geometry.attributes ? geometry.attributes.position : null;
                if (!pos) return geometry;
                const uvs = [];
                const minY = bbox.min.y;
                const rangeY = (bbox.max.y - bbox.min.y) || 1.0;
                for (let i = 0; i < pos.count; i++) {
                    const x = pos.getX(i);
                    const y = pos.getY(i);
                    const z = pos.getZ(i);
                    let u = (Math.atan2(x, z) / (2 * Math.PI)) + 0.5;
                    let v = (y - minY) / rangeY;
                    uvs.push(u, v);
                }
                const attr = new THREE.Float32BufferAttribute(uvs, 2);
                if (typeof geometry.setAttribute === 'function') {
                    geometry.setAttribute('uv', attr);
                } else if (typeof geometry.addAttribute === 'function') {
                    geometry.addAttribute('uv', attr);
                } else if (geometry.attributes) {
                    geometry.attributes.uv = attr;
                }
                geometry.uvsNeedUpdate = true;
            } catch(e) {
                console.warn('[3D Studio applyCylindricalUV]', e);
            }
            return geometry;
        },

        /**
         * Generates 2D planar projection UV coordinates along the specified axis ('x', 'y', or 'z').
         */
        applyPlanarUV(geometry, axis = 'z') {
            if (!geometry) return geometry;
            try {
                if (geometry.vertices && !geometry.attributes && typeof THREE.BufferGeometry === 'function') {
                    geometry = new THREE.BufferGeometry().fromGeometry(geometry);
                }
                geometry.computeBoundingBox();
                const bbox = geometry.boundingBox || new THREE.Box3();
                const pos = geometry.attributes ? geometry.attributes.position : null;
                if (!pos) return geometry;
                const uvs = [];
                const minX = bbox.min.x, rangeX = (bbox.max.x - bbox.min.x) || 1.0;
                const minY = bbox.min.y, rangeY = (bbox.max.y - bbox.min.y) || 1.0;
                const minZ = bbox.min.z, rangeZ = (bbox.max.z - bbox.min.z) || 1.0;
                const ax = (axis || 'z').toLowerCase();
                for (let i = 0; i < pos.count; i++) {
                    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
                    let u, v;
                    if (ax === 'x') {
                        u = (z - minZ) / rangeZ;
                        v = (y - minY) / rangeY;
                    } else if (ax === 'y') {
                        u = (x - minX) / rangeX;
                        v = (z - minZ) / rangeZ;
                    } else {
                        u = (x - minX) / rangeX;
                        v = (y - minY) / rangeY;
                    }
                    uvs.push(Math.max(0, Math.min(1, u)), Math.max(0, Math.min(1, v)));
                }
                const attr = new THREE.Float32BufferAttribute(uvs, 2);
                if (typeof geometry.setAttribute === 'function') {
                    geometry.setAttribute('uv', attr);
                } else if (typeof geometry.addAttribute === 'function') {
                    geometry.addAttribute('uv', attr);
                } else if (geometry.attributes) {
                    geometry.attributes.uv = attr;
                }
                geometry.uvsNeedUpdate = true;
            } catch(e) {
                console.warn('[3D Studio applyPlanarUV]', e);
            }
            return geometry;
        },

        /**
         * Generates triplanar box projection UV coordinates.
         */
        applyBoxUV(geometry) {
            if (!geometry) return geometry;
            try {
                geometry.computeBoundingBox();
                geometry.computeVertexNormals();
                const bbox = geometry.boundingBox || new THREE.Box3();
                const pos = geometry.attributes.position;
                const norm = geometry.attributes.normal;
                if (!pos) return geometry;
                const uvs = [];
                const minX = bbox.min.x, rangeX = (bbox.max.x - bbox.min.x) || 1.0;
                const minY = bbox.min.y, rangeY = (bbox.max.y - bbox.min.y) || 1.0;
                const minZ = bbox.min.z, rangeZ = (bbox.max.z - bbox.min.z) || 1.0;
                for (let i = 0; i < pos.count; i++) {
                    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
                    let nx = 0, ny = 0, nz = 1;
                    if (norm) {
                        nx = Math.abs(norm.getX(i));
                        ny = Math.abs(norm.getY(i));
                        nz = Math.abs(norm.getZ(i));
                    }
                    let u, v;
                    if (nx >= ny && nx >= nz) {
                        u = (z - minZ) / rangeZ;
                        v = (y - minY) / rangeY;
                    } else if (ny >= nx && ny >= nz) {
                        u = (x - minX) / rangeX;
                        v = (z - minZ) / rangeZ;
                    } else {
                        u = (x - minX) / rangeX;
                        v = (y - minY) / rangeY;
                    }
                    uvs.push(u, v);
                }
                geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
                geometry.uvsNeedUpdate = true;
            } catch(e) {
                console.warn('[3D Studio applyBoxUV]', e);
            }
            return geometry;
        },

        /**
         * Samples pixel RGB color from the input photo or image.
         */
        _findReadyImageElement(src) {
            if (!src || typeof document === 'undefined') return null;
            if (ThreeStudio._cachedSampleImg && ThreeStudio._cachedSampleImg.src === src && ThreeStudio._cachedSampleImg.complete && ThreeStudio._cachedSampleImg.naturalWidth > 0) {
                return ThreeStudio._cachedSampleImg;
            }
            const domImgs = document.querySelectorAll('.user-msg-attachment img, .message.user img, #attachment-thumb, .msg-user img');
            for (let i = domImgs.length - 1; i >= 0; i--) {
                const el = domImgs[i];
                if (el && el.src === src && el.complete && el.naturalWidth > 0) {
                    ThreeStudio._cachedSampleImg = el;
                    return el;
                }
            }
            return null;
        },

        _ensureSampleCanvas(inputImage) {
            const src = inputImage || (typeof getLastUploadedPhoto === 'function' ? getLastUploadedPhoto() : window.__lastUploadedImage);
            if (!src || typeof document === 'undefined') return null;
            if (!ThreeStudio._sampleCanvas) {
                ThreeStudio._sampleCanvas = document.createElement('canvas');
                ThreeStudio._sampleCtx = ThreeStudio._sampleCanvas.getContext('2d', { willReadFrequently: true });
            }
            const readyImg = this._findReadyImageElement(src);
            if (readyImg) {
                const iw = readyImg.naturalWidth || 256;
                const ih = readyImg.naturalHeight || 256;
                if (ThreeStudio._sampleDrawnSrc !== src || ThreeStudio._sampleCanvas.width !== iw) {
                    ThreeStudio._sampleCanvas.width = iw;
                    ThreeStudio._sampleCanvas.height = ih;
                    ThreeStudio._sampleCtx.drawImage(readyImg, 0, 0);
                    ThreeStudio._sampleDrawnSrc = src;
                }
                return { ctx: ThreeStudio._sampleCtx, iw, ih, src };
            }
            if (typeof src === 'string' && src.startsWith('data:image/') && ThreeStudio._pendingSampleSrc !== src) {
                ThreeStudio._pendingSampleSrc = src;
                const img = new Image();
                img.crossOrigin = 'anonymous';
                img.onload = () => {
                    ThreeStudio._sampleCanvas.width = img.naturalWidth || 256;
                    ThreeStudio._sampleCanvas.height = img.naturalHeight || 256;
                    ThreeStudio._sampleCtx.drawImage(img, 0, 0);
                    ThreeStudio._sampleDrawnSrc = src;
                    ThreeStudio._cachedSampleImg = img;
                    ThreeStudio._pendingSampleSrc = '';
                    if (ThreeStudio.currentCode && ThreeStudio._reloadAfterImageDecode !== src) {
                        ThreeStudio._reloadAfterImageDecode = src;
                        ThreeStudio.loadModelCode(ThreeStudio.currentCode);
                    }
                };
                img.src = src;
            }
            return null;
        },

        _readPatchRGB(ctx, iw, ih, u, v, halfPatch = 1) {
            const clU = Math.max(0, Math.min(1, Number(u) || 0));
            const clV = Math.max(0, Math.min(1, Number(v) || 0));
            const cx = Math.min(iw - 1, Math.max(0, Math.floor(clU * iw)));
            const cy = Math.min(ih - 1, Math.max(0, Math.floor(clV * ih)));
            const x0 = Math.max(0, cx - halfPatch);
            const y0 = Math.max(0, cy - halfPatch);
            const w = Math.min(iw - x0, halfPatch * 2 + 1);
            const h = Math.min(ih - y0, halfPatch * 2 + 1);
            const data = ctx.getImageData(x0, y0, w, h).data;
            let r = 0, g = 0, b = 0, n = 0;
            for (let i = 0; i < data.length; i += 4) {
                r += data[i]; g += data[i + 1]; b += data[i + 2]; n++;
            }
            return n > 0 ? [r / (255 * n), g / (255 * n), b / (255 * n)] : [0.9, 0.9, 0.9];
        },

        _measureCornerBackground(ctx, iw, ih) {
            const corners = [
                this._readPatchRGB(ctx, iw, ih, 0.03, 0.03, 2),
                this._readPatchRGB(ctx, iw, ih, 0.97, 0.03, 2),
                this._readPatchRGB(ctx, iw, ih, 0.03, 0.97, 2),
                this._readPatchRGB(ctx, iw, ih, 0.97, 0.97, 2)
            ];
            const mean = [
                (corners[0][0] + corners[1][0] + corners[2][0] + corners[3][0]) * 0.25,
                (corners[0][1] + corners[1][1] + corners[2][1] + corners[3][1]) * 0.25,
                (corners[0][2] + corners[1][2] + corners[2][2]) * 0.25 + corners[3][2] * 0.25
            ];
            let maxDev = 0;
            for (const c of corners) {
                const d = Math.hypot(c[0] - mean[0], c[1] - mean[1], c[2] - mean[2]);
                if (d > maxDev) maxDev = d;
            }
            return { rgb: mean, uniform: maxDev < 0.32 };
        },

        sampleBackgroundColor(inputImage) {
            try {
                const state = this._ensureSampleCanvas(inputImage);
                if (state) {
                    const bg = this._measureCornerBackground(state.ctx, state.iw, state.ih);
                    return new THREE.Color(bg.rgb[0], bg.rgb[1], bg.rgb[2]);
                }
            } catch (e) {}
            return new THREE.Color(0xf2f2f2);
        },

        sampleRegionColor(inputImage, uMin = 0.2, vMin = 0.2, uMax = 0.8, vMax = 0.8) {
            try {
                const state = this._ensureSampleCanvas(inputImage);
                if (state) {
                    const bg = this._measureCornerBackground(state.ctx, state.iw, state.ih);
                    let fgR = 0, fgG = 0, fgB = 0, fgN = 0;
                    let allR = 0, allG = 0, allB = 0, allN = 0;
                    const steps = 7;
                    for (let iu = 0; iu < steps; iu++) {
                        for (let iv = 0; iv < steps; iv++) {
                            const uu = uMin + ((iu + 0.5) / steps) * (uMax - uMin);
                            const vv = vMin + ((iv + 0.5) / steps) * (vMax - vMin);
                            const rgb = this._readPatchRGB(state.ctx, state.iw, state.ih, uu, vv, 1);
                            allR += rgb[0]; allG += rgb[1]; allB += rgb[2]; allN++;
                            const distBg = Math.hypot(rgb[0] - bg.rgb[0], rgb[1] - bg.rgb[1], rgb[2] - bg.rgb[2]);
                            if (!bg.uniform || distBg > 0.10) {
                                fgR += rgb[0]; fgG += rgb[1]; fgB += rgb[2]; fgN++;
                            }
                        }
                    }
                    if (fgN > 0) return new THREE.Color(fgR / fgN, fgG / fgN, fgB / fgN);
                    if (allN > 0) return new THREE.Color(allR / allN, allG / allN, allB / allN);
                }
            } catch (e) {}
            return new THREE.Color(0xd6d3d1);
        },

        sampleColor(inputImage, u = 0.5, v = 0.5, options = {}) {
            try {
                const state = this._ensureSampleCanvas(inputImage);
                if (state) {
                    const clU = Math.max(0, Math.min(1, Number(u) || 0));
                    const clV = Math.max(0, Math.min(1, Number(v) || 0));
                    let rgb = this._readPatchRGB(state.ctx, state.iw, state.ih, clU, clV, 2);

                    // If caller sampled an interior coordinate (0.07..0.93 — aiming for an object part like a stem/tip)
                    // and accidentally hit uniform background, spiral outward up to ±10% to snap onto foreground!
                    const isInterior = (clU > 0.07 && clU < 0.93 && clV > 0.07 && clV < 0.93);
                    if (isInterior && (!options || options.allowBackground !== true)) {
                        const bg = this._measureCornerBackground(state.ctx, state.iw, state.ih);
                        const distToBg = Math.hypot(rgb[0] - bg.rgb[0], rgb[1] - bg.rgb[1], rgb[2] - bg.rgb[2]);
                        if (bg.uniform && distToBg < 0.09) {
                            const radii = [0.02, 0.04, 0.06, 0.08, 0.10];
                            let foundFg = null;
                            for (const rad of radii) {
                                let accR = 0, accG = 0, accB = 0, hits = 0;
                                for (let k = 0; k < 12; k++) {
                                    const ang = (k / 12) * Math.PI * 2;
                                    const su = clU + Math.cos(ang) * rad;
                                    const sv = clV + Math.sin(ang) * rad;
                                    if (su < 0.02 || su > 0.98 || sv < 0.02 || sv > 0.98) continue;
                                    const cand = this._readPatchRGB(state.ctx, state.iw, state.ih, su, sv, 1);
                                    if (Math.hypot(cand[0] - bg.rgb[0], cand[1] - bg.rgb[1], cand[2] - bg.rgb[2]) > 0.12) {
                                        accR += cand[0]; accG += cand[1]; accB += cand[2]; hits++;
                                    }
                                }
                                if (hits > 0) {
                                    foundFg = [accR / hits, accG / hits, accB / hits];
                                    break;
                                }
                            }
                            if (foundFg) rgb = foundFg;
                        }
                    }
                    return new THREE.Color(rgb[0], rgb[1], rgb[2]);
                }
            } catch(e) {
                console.warn('[3D Studio sampleColor]', e);
            }
            return new THREE.Color(0xe5e5e5);
        },

        /**
         * Crops and returns a THREE.CanvasTexture from the input photo or image.
         */
        cropTexture(inputImage, uMin = 0, vMin = 0, uMax = 1, vMax = 1, options = {}) {
            const canvas = document.createElement('canvas');
            canvas.width = 512;
            canvas.height = 512;
            const ctx = canvas.getContext('2d');
            ctx.fillStyle = '#e5e5e5';
            ctx.fillRect(0, 0, 512, 512);

            const texture = new THREE.CanvasTexture(canvas);
            texture.wrapS = options.wrapS !== undefined ? options.wrapS : THREE.ClampToEdgeWrapping;
            texture.wrapT = options.wrapT !== undefined ? options.wrapT : THREE.ClampToEdgeWrapping;

            const drawCropped = (img) => {
                const iw = img.naturalWidth || 512;
                const ih = img.naturalHeight || 512;
                const sx = Math.max(0, uMin * iw);
                const sy = Math.max(0, vMin * ih);
                const sw = Math.max(1, (uMax - uMin) * iw);
                const sh = Math.max(1, (vMax - vMin) * ih);
                canvas.width = Math.min(1024, Math.max(64, Math.round(sw)));
                canvas.height = Math.min(1024, Math.max(64, Math.round(sh)));
                ctx.drawImage(img, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
                texture.needsUpdate = true;
            };

            const src = inputImage || (typeof getLastUploadedPhoto === 'function' ? getLastUploadedPhoto() : window.__lastUploadedImage);
            const readyImg = this._findReadyImageElement(src);
            if (readyImg) {
                drawCropped(readyImg);
            } else if (src && typeof src === 'string' && src.startsWith('data:image/')) {
                const img = new Image();
                img.crossOrigin = 'anonymous';
                img.onload = () => {
                    ThreeStudio._cachedSampleImg = img;
                    drawCropped(img);
                };
                img.src = src;
            }
            return texture;
        },

        /**
         * Creates and returns a named THREE.Mesh.
         */
        createPart(name, geometryOrMesh, material, targetScene) {
            let mesh;
            if (geometryOrMesh && geometryOrMesh.isObject3D) {
                mesh = geometryOrMesh;
                if (material && material.isMaterial && mesh.isMesh) mesh.material = material;
            } else {
                const geom = (geometryOrMesh && geometryOrMesh.geometry && geometryOrMesh.geometry.isBufferGeometry)
                    ? geometryOrMesh.geometry
                    : geometryOrMesh;
                mesh = new THREE.Mesh(geom, material || this.createPBRMaterial());
            }
            if (name) mesh.name = name;
            if (targetScene && typeof targetScene.add === 'function') {
                targetScene.add(mesh);
            }
            return mesh;
        }
    },

    getSafeHelpers() {
        const target = this.helpers;
        return new Proxy(target, {
            get(t, prop, receiver) {
                if (prop in t) {
                    const val = t[prop];
                    if (typeof val === 'function') {
                        return function(...args) {
                            const res = val.apply(t, args);
                            if (res && res.isBufferGeometry && !('geometry' in res)) {
                                try { Object.defineProperty(res, 'geometry', { value: res, configurable: true }); } catch (_) {}
                            }
                            return res;
                        };
                    }
                    return val;
                }
                // Return undefined so standard JS feature checks like `helpers.foo ? helpers.foo() : fallback` work properly!
                return undefined;
            }
        });
    },

    showErrorNotification(msg) {
        const banner = document.getElementById('three-error-banner');
        const text = document.getElementById('three-error-message');
        if (banner && text) {
            text.textContent = msg || '3D Execution Error';
            banner.style.display = 'flex';
        }
    },

    clearErrorNotification() {
        const banner = document.getElementById('three-error-banner');
        if (banner) banner.style.display = 'none';
    },

    postProcessModelGeometries(rootGroup) {
        if (!rootGroup) return;

        // Pass 0: Prune empty 0-vertex ghost meshes & accidental duplicate `createPart(...) + scene.add(mesh)` clones!
        const emptyMeshes = [];
        rootGroup.traverse(obj => {
            if (obj.isMesh && (!obj.children || obj.children.length === 0)) {
                const posAttr = obj.geometry && obj.geometry.attributes ? obj.geometry.attributes.position : null;
                if (!posAttr || posAttr.count === 0) {
                    emptyMeshes.push(obj);
                }
            }
        });
        for (const em of emptyMeshes) {
            if (em.parent) em.parent.remove(em);
        }

        rootGroup.traverse(parent => {
            if (!parent.children || parent.children.length < 2) return;
            const byKey = new Map();
            for (const c of parent.children) {
                if (!c.isMesh || !c.name || !c.geometry || !c.geometry.attributes?.position) continue;
                const key = `${c.name}::${c.geometry.uuid || c.geometry.attributes.position.count}`;
                if (!byKey.has(key)) byKey.set(key, []);
                byKey.get(key).push(c);
            }
            for (const [, list] of byKey.entries()) {
                if (list.length < 2) continue;
                const isIdentityTransform = (m) =>
                    m.position.lengthSq() < 1e-7 &&
                    Math.abs(m.rotation.x) < 1e-5 && Math.abs(m.rotation.y) < 1e-5 && Math.abs(m.rotation.z) < 1e-5 &&
                    Math.abs(m.scale.x - 1) < 1e-5 && Math.abs(m.scale.y - 1) < 1e-5 && Math.abs(m.scale.z - 1) < 1e-5;
                const transformed = list.filter(m => !isIdentityTransform(m));
                if (transformed.length > 0) {
                    // Keep the positioned mesh(es) and remove untransformed (0,0,0) duplicate(s) from redundant createPart() calls!
                    for (const m of list) {
                        if (isIdentityTransform(m) && m.parent) {
                            console.log(`[3D Studio Healer] Removed redundant origin-clone of "${m.name}"`);
                            m.parent.remove(m);
                        }
                    }
                } else {
                    // All copies sit at the exact same transform — keep the first, remove z-fighting duplicates!
                    for (let i = 1; i < list.length; i++) {
                        if (list[i].parent) {
                            console.log(`[3D Studio Healer] Removed overlapping duplicate of "${list[i].name}"`);
                            list[i].parent.remove(list[i]);
                        }
                    }
                }
            }
        });

        // Pass A: Weld vertices, smooth normals, double-sided PBR materials
        rootGroup.traverse(child => {
            if (child.isMesh && child.geometry) {
                let geom = child.geometry;

                if (typeof THREE.BufferGeometryUtils !== 'undefined' && typeof THREE.BufferGeometryUtils.mergeVertices === 'function') {
                    try {
                        const welded = THREE.BufferGeometryUtils.mergeVertices(geom, 1e-4);
                        if (welded) {
                            child.geometry = welded;
                            geom = welded;
                        }
                    } catch(e) {
                        console.warn('[3D Studio Healer] Vertex weld note:', e);
                    }
                }

                try {
                    geom.computeVertexNormals();
                    geom.computeBoundingBox();
                } catch(e) {}

                if (child.material) {
                    const mats = Array.isArray(child.material) ? child.material : [child.material];
                    mats.forEach(m => {
                        m.side = THREE.DoubleSide;
                        m.shadowSide = THREE.DoubleSide;
                    });
                }

                child.castShadow = true;
                child.receiveShadow = true;
            }
        });

        // Helper: sample up to maxSamples transformed vertices of a sibling mesh in parent-group coordinates
        const sampleLocalVerts = (mesh, maxSamples = 260) => {
            const pts = [];
            const posAttr = mesh.geometry && mesh.geometry.attributes ? mesh.geometry.attributes.position : null;
            if (!posAttr || posAttr.count === 0) return pts;
            mesh.updateMatrix();
            const mat4 = mesh.matrix;
            const stride = Math.max(1, Math.floor(posAttr.count / maxSamples));
            for (let i = 0; i < posAttr.count; i += stride) {
                pts.push(new THREE.Vector3(posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i)).applyMatrix4(mat4));
            }
            if ((posAttr.count - 1) % stride !== 0) {
                const last = posAttr.count - 1;
                pts.push(new THREE.Vector3(posAttr.getX(last), posAttr.getY(last), posAttr.getZ(last)).applyMatrix4(mat4));
            }
            return pts;
        };

        const isBackdropName = (n) => /(?:^|_|-)(?:board|floor|ground|wall|backdrop|background|plane|table|baseplate)(?:$|_|-)/i.test(n || '');
        const isAttachmentName = (n) => /(?:^|_|-)(?:stem|tip|cap|knob|handle|spout|leaf|neck|stalk|finial|lid|ear|nose|tail|top)(?:$|_|-)/i.test(n || '');

        // Pass B: Heal Double-Translated Tube/Sweep Parts & Snap Detached Sibling Attachments onto Parent Body
        rootGroup.traverse(grp => {
            if (!grp.children || grp.children.length < 2) return;
            // Only inspect single-object assembly groups whose direct children are Meshes (not multi-object scene containers)
            const directSubGroups = grp.children.filter(c => c.isGroup && !c.isMesh);
            const directMeshes = grp.children.filter(c => c.isMesh && c.geometry && !isBackdropName(c.name));
            if (directSubGroups.length > 0 || directMeshes.length < 2) return;

            // Identify primary body mesh (explicit *_body name or largest bounding-box diagonal)
            let bodyMesh = directMeshes.find(m => /(?:^|_|-)(?:body|hull|torso|vessel|shell|main|trunk)(?:$|_|-)/i.test(m.name || ''));
            let maxDiag = 0;
            for (const m of directMeshes) {
                m.geometry.computeBoundingBox();
                const sz = m.geometry.boundingBox ? m.geometry.boundingBox.getSize(new THREE.Vector3()).multiply(m.scale).length() : 0;
                if (sz > maxDiag) {
                    maxDiag = sz;
                    if (!bodyMesh) bodyMesh = m;
                }
            }
            if (!bodyMesh || maxDiag <= 1e-4) return;

            const bodyVerts = sampleLocalVerts(bodyMesh, 320);
            if (bodyVerts.length === 0) return;
            const bodyCenter = new THREE.Vector3();
            for (const v of bodyVerts) bodyCenter.add(v);
            bodyCenter.multiplyScalar(1 / bodyVerts.length);

            for (const att of directMeshes) {
                if (att === bodyMesh) continue;
                att.geometry.computeBoundingBox();
                const gBox = att.geometry.boundingBox;
                if (!gBox) continue;
                const geomCenter = gBox.getCenter(new THREE.Vector3());
                const attDiag = gBox.getSize(new THREE.Vector3()).multiply(att.scale).length();
                if (attDiag > maxDiag * 0.75) continue;

                // Measure current minimum vertex-to-vertex surface gap to bodyMesh
                const minSurfaceGap = () => {
                    const attVerts = sampleLocalVerts(att, 120);
                    let bestDist = Infinity, bestAtt = null, bestBody = null;
                    for (const va of attVerts) {
                        for (const vb of bodyVerts) {
                            const d = va.distanceTo(vb);
                            if (d < bestDist) {
                                bestDist = d;
                                bestAtt = va;
                                bestBody = vb;
                            }
                        }
                    }
                    return { dist: bestDist, vAtt: bestAtt, vBody: bestBody };
                };

                let gapInfo = minSurfaceGap();

                // 1. Undo Double-Translation: geometry vertices were already built at offset `geomCenter`
                //    AND `att.position` pushed it a second time in the same direction!
                if (gapInfo.dist > maxDiag * 0.05 && geomCenter.length() > maxDiag * 0.10 && att.position.length() > maxDiag * 0.10) {
                    const align = geomCenter.clone().normalize().dot(att.position.clone().normalize());
                    if (align > 0.65) {
                        const savedPos = att.position.clone();
                        att.position.set(0, 0, 0);
                        const zeroGap = minSurfaceGap();
                        if (zeroGap.dist < gapInfo.dist * 0.55) {
                            console.log(`[3D Studio Healer] Removed double-translation on "${att.name}" (gap ${gapInfo.dist.toFixed(3)} -> ${zeroGap.dist.toFixed(3)})`);
                            gapInfo = zeroGap;
                        } else {
                            att.position.copy(savedPos);
                        }
                    }
                }

                // 2. Snap still-detached semantic attachments (stems, tips, handles, caps) flush + 5% embedded into body
                if (isAttachmentName(att.name) && gapInfo.dist > maxDiag * 0.025 && gapInfo.vAtt && gapInfo.vBody) {
                    const delta = new THREE.Vector3().subVectors(gapInfo.vBody, gapInfo.vAtt);
                    const inward = new THREE.Vector3().subVectors(bodyCenter, gapInfo.vBody);
                    if (inward.lengthSq() > 1e-8) {
                        inward.normalize().multiplyScalar(Math.min(attDiag * 0.15, maxDiag * 0.02));
                        delta.add(inward);
                    }
                    att.position.add(delta);
                    att.updateMatrix();
                    console.log(`[3D Studio Healer] Snapped detached attachment "${att.name}" onto "${bodyMesh.name}"`);
                }
            }
        });

        // Pass C: Heal Backdrop/Board Planes That Accidentally Sampled the Center Subject (0.5, 0.5) Instead of Photo Corners
        try {
            const state = this.helpers && this.helpers._ensureSampleCanvas ? this.helpers._ensureSampleCanvas(null) : null;
            if (state) {
                const bg = this.helpers._measureCornerBackground(state.ctx, state.iw, state.ih);
                if (bg.uniform) {
                    rootGroup.traverse(child => {
                        if (child.isMesh && isBackdropName(child.name) && child.material && !child.material.map && child.material.color) {
                            const c = child.material.color;
                            const dist = Math.hypot(c.r - bg.rgb[0], c.g - bg.rgb[1], c.b - bg.rgb[2]);
                            if (dist > 0.25) {
                                c.setRGB(bg.rgb[0], bg.rgb[1], bg.rgb[2]);
                                child.material.needsUpdate = true;
                                console.log(`[3D Studio Healer] Restored backdrop "${child.name}" color to true photo corner background`);
                            }
                        }
                    });
                }
            }
        } catch (e) {}
    },

    init() {
        if (this.isInitialized) return;
        this.canvasEl = document.getElementById('three-viewport-canvas');
        if (!this.canvasEl) return;
        if (typeof THREE === 'undefined') {
            console.warn('[3D Studio] THREE is not loaded.');
            return;
        }

        // Global Three.js compatibility aliases for LLM generated code
        if (!THREE.CatmullRomCurve && THREE.CatmullRomCurve3) THREE.CatmullRomCurve = THREE.CatmullRomCurve3;
        if (!THREE.SplineCurve3 && THREE.CatmullRomCurve3) THREE.SplineCurve3 = THREE.CatmullRomCurve3;
        if (!THREE.CubicBezierCurve && THREE.CubicBezierCurve3) THREE.CubicBezierCurve = THREE.CubicBezierCurve3;
        if (!THREE.QuadraticBezierCurve && THREE.QuadraticBezierCurve3) THREE.QuadraticBezierCurve = THREE.QuadraticBezierCurve3;
        if (!THREE.LineCurve && THREE.LineCurve3) THREE.LineCurve = THREE.LineCurve3;
        if (!THREE.Geometry && THREE.BufferGeometry) THREE.Geometry = THREE.BufferGeometry;
        if (THREE.BufferGeometry && !THREE.BufferGeometry.prototype.setAttribute && THREE.BufferGeometry.prototype.addAttribute) {
            THREE.BufferGeometry.prototype.setAttribute = THREE.BufferGeometry.prototype.addAttribute;
        }

        const wrapper = document.getElementById('three-canvas-wrapper');
        const width = wrapper ? wrapper.clientWidth : 600;
        const height = wrapper ? wrapper.clientHeight : 400;

        // Scene
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x0f1115);

        // Camera
        this.camera = new THREE.PerspectiveCamera(45, width / (height || 1), 0.1, 1000);
        this.camera.position.set(4, 4, 6);

        // Renderer
        this.renderer = new THREE.WebGLRenderer({ canvas: this.canvasEl, antialias: true, alpha: true });
        this.renderer.setSize(width, height);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.shadowMap.enabled = true;
        this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

        // Lighting
        const hemiLight = new THREE.HemisphereLight(0xffffff, 0x334155, 0.7);
        this.scene.add(hemiLight);

        const dirLight = new THREE.DirectionalLight(0xffffff, 0.85);
        dirLight.position.set(6, 12, 8);
        dirLight.castShadow = true;
        dirLight.shadow.mapSize.width = 1024;
        dirLight.shadow.mapSize.height = 1024;
        this.scene.add(dirLight);

        const fillLight = new THREE.DirectionalLight(0x60a5fa, 0.35);
        fillLight.position.set(-6, -4, -6);
        this.scene.add(fillLight);

        // Ground Grid (calm studio slate; updated dynamically by syncViewportTheme)
        this.gridHelper = new THREE.GridHelper(20, 20, 0x384152, 0x22262e);
        this.gridHelper.position.y = -0.01;
        this.scene.add(this.gridHelper);
        this.syncViewportTheme();

        // Model Group Container
        this.modelGroup = new THREE.Group();
        this.modelGroup.name = 'UserScene';
        this.scene.add(this.modelGroup);

        // Vertex Handles Group
        this.vertexHandlesGroup = new THREE.Group();
        this.vertexHandlesGroup.name = 'VertexHandles';
        this.scene.add(this.vertexHandlesGroup);

        // OrbitControls
        if (typeof THREE.OrbitControls !== 'undefined') {
            this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
            this.controls.enableDamping = true;
            this.controls.dampingFactor = 0.05;
            this.controls.target.set(0, 0, 0);
        }

        // TransformControls
        if (typeof THREE.TransformControls !== 'undefined') {
            this.transformControls = new THREE.TransformControls(this.camera, this.renderer.domElement);
            this.transformControls.size = 0.75;
            this.transformControls.addEventListener('dragging-changed', (event) => {
                if (this.controls) this.controls.enabled = !event.value;
            });
            this.transformControls.addEventListener('change', () => {
                this.syncInspectorFromTransform();
            });
            this.scene.add(this.transformControls);
        }

        // Raycasting for object selection
        this.raycaster = new THREE.Raycaster();
        this.mouse = new THREE.Vector2();

        this.canvasEl.addEventListener('pointerdown', (e) => {
            this.onPointerDown(e);
        });

        // Window resize
        window.addEventListener('resize', () => {
            this.onResize();
        });

        this.isInitialized = true;
        this.animate();
    },

    animate() {
        requestAnimationFrame(() => this.animate());
        if (this.modelGroup) {
            if (this.modelGroup.userData && typeof this.modelGroup.userData.animate === 'function') {
                try { this.modelGroup.userData.animate(); } catch (_) {}
            }
            for (let i = 0; i < this.modelGroup.children.length; i++) {
                const ch = this.modelGroup.children[i];
                if (ch && ch.userData && typeof ch.userData.animate === 'function') {
                    try { ch.userData.animate(); } catch (_) {}
                }
            }
        }
        if (this.controls) this.controls.update();
        if (this.renderer && this.scene && this.camera) {
            this.renderer.render(this.scene, this.camera);
        }
    },

    syncViewportTheme() {
        if (!this.scene || typeof THREE === 'undefined') return;
        const isLight = document.documentElement.getAttribute('data-theme') === 'light';
        if (!this._hasCustomSceneBg) {
            this.scene.background = new THREE.Color(isLight ? 0xeef0f4 : 0x131519);
        }
        if (this.gridHelper) {
            const wasVisible = this.gridHelper.visible;
            this.scene.remove(this.gridHelper);
            if (this.gridHelper.geometry) this.gridHelper.geometry.dispose();
            this.gridHelper = new THREE.GridHelper(
                20,
                20,
                isLight ? 0xb8c0cc : 0x384152,
                isLight ? 0xd8dde6 : 0x22262e
            );
            this.gridHelper.position.y = -0.01;
            this.gridHelper.visible = wasVisible;
            this.scene.add(this.gridHelper);
        }
    },

    onTabActivated() {
        if (!this.isInitialized) {
            this.init();
        } else {
            this.syncViewportTheme();
        }
        setTimeout(() => this.onResize(), 60);
    },

    onResize() {
        const wrapper = document.getElementById('three-canvas-wrapper');
        if (!wrapper || !this.renderer || !this.camera) return;
        const width = wrapper.clientWidth;
        const height = wrapper.clientHeight;
        if (width <= 0 || height <= 0) return;
        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(width, height);
    },

    onPointerDown(event) {
        if (this.transformControls && this.transformControls.dragging) return;
        const rect = this.canvasEl.getBoundingClientRect();
        this.mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        this.mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

        this.raycaster.setFromCamera(this.mouse, this.camera);

        // Check vertex handles first if vertex mode is active
        if (this.vertexMode && this.vertexHandlesGroup.children.length > 0) {
            const vertexHits = this.raycaster.intersectObjects(this.vertexHandlesGroup.children);
            if (vertexHits.length > 0) {
                const handle = vertexHits[0].object;
                if (this.transformControls) {
                    this.transformControls.attach(handle);
                    this.transformControls.setMode('translate');
                }
                return;
            }
        }

        // Check meshes in modelGroup
        const intersects = this.raycaster.intersectObjects(this.modelGroup.children, true);
        if (intersects.length > 0) {
            let hit = intersects[0].object;
            while (hit.parent && hit.parent !== this.modelGroup && hit.parent.type === 'Group') {
                hit = hit.parent;
            }
            this.selectObject(hit);
        } else {
            // Clicked empty space
            if (this.transformControls && !this.vertexMode) {
                this.transformControls.detach();
            }
            this.selectedObject = null;
            this.updateInspectorUI(null);
            this.highlightOutliner(null);
        }
    },

    selectObject(obj) {
        this.selectedObject = obj;
        if (this.transformControls) {
            this.transformControls.attach(obj);
            const activeTool = document.querySelector('.three-tool-btn.active');
            const toolId = activeTool ? activeTool.id : '';
            if (toolId === 'btn-tool-rotate') this.transformControls.setMode('rotate');
            else if (toolId === 'btn-tool-scale') this.transformControls.setMode('scale');
            else this.transformControls.setMode('translate');
        }
        this.updateInspectorUI(obj);
        this.highlightOutliner(obj);
        if (this.vertexMode) {
            this.rebuildVertexHandles(obj);
        }
    },

    setTransformMode(mode) {
        document.querySelectorAll('.three-toolbar #btn-tool-select, #btn-tool-translate, #btn-tool-rotate, #btn-tool-scale').forEach(b => b.classList.remove('active'));
        const btn = document.getElementById(`btn-tool-${mode}`);
        if (btn) btn.classList.add('active');

        if (!this.transformControls) return;
        if (mode === 'select') {
            this.transformControls.detach();
        } else if (this.selectedObject) {
            this.transformControls.attach(this.selectedObject);
            this.transformControls.setMode(mode);
        }
    },

    toggleVertexMode() {
        this.vertexMode = !this.vertexMode;
        const btn = document.getElementById('btn-tool-vertex');
        if (btn) btn.classList.toggle('active', this.vertexMode);

        if (this.vertexMode) {
            if (this.selectedObject) {
                this.rebuildVertexHandles(this.selectedObject);
            }
        } else {
            this.clearVertexHandles();
            if (this.selectedObject && this.transformControls) {
                this.transformControls.attach(this.selectedObject);
            }
        }
    },

    rebuildVertexHandles(mesh) {
        this.clearVertexHandles();
        if (!mesh || !mesh.geometry) return;

        const geom = mesh.geometry;
        const posAttr = geom.attributes.position;
        if (!posAttr) return;

        const handleGeom = new THREE.SphereGeometry(0.06, 8, 8);
        const handleMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });

        const count = Math.min(posAttr.count, 256); // clamp for performance
        for (let i = 0; i < count; i++) {
            const v = new THREE.Vector3().fromBufferAttribute(posAttr, i);
            mesh.localToWorld(v);
            const handle = new THREE.Mesh(handleGeom, handleMat);
            handle.position.copy(v);
            handle.userData = { vertexIndex: i, targetMesh: mesh };
            this.vertexHandlesGroup.add(handle);
        }
    },

    clearVertexHandles() {
        if (!this.vertexHandlesGroup) return;
        while (this.vertexHandlesGroup.children.length > 0) {
            const h = this.vertexHandlesGroup.children.pop();
            if (h.geometry) h.geometry.dispose();
        }
    },

    syncInspectorFromTransform() {
        if (!this.selectedObject) return;

        // If dragging vertex handle
        if (this.vertexMode && this.transformControls && this.transformControls.object && this.transformControls.object.userData.targetMesh) {
            const handle = this.transformControls.object;
            const mesh = handle.userData.targetMesh;
            const idx = handle.userData.vertexIndex;
            const localPos = handle.position.clone();
            mesh.worldToLocal(localPos);
            mesh.geometry.attributes.position.setXYZ(idx, localPos.x, localPos.y, localPos.z);
            mesh.geometry.attributes.position.needsUpdate = true;
            mesh.geometry.computeVertexNormals();
            return;
        }

        const posX = document.getElementById('mesh-pos-x');
        const posY = document.getElementById('mesh-pos-y');
        const posZ = document.getElementById('mesh-pos-z');
        if (posX && posY && posZ) {
            posX.value = this.selectedObject.position.x.toFixed(2);
            posY.value = this.selectedObject.position.y.toFixed(2);
            posZ.value = this.selectedObject.position.z.toFixed(2);
        }
    },

    toggleWireframe() {
        this.wireframeMode = !this.wireframeMode;
        const btn = document.getElementById('btn-tool-wireframe');
        if (btn) btn.classList.toggle('active', this.wireframeMode);

        if (this.modelGroup) {
            this.modelGroup.traverse((child) => {
                if (child.isMesh && child.material) {
                    if (Array.isArray(child.material)) {
                        child.material.forEach(m => m.wireframe = this.wireframeMode);
                    } else {
                        child.material.wireframe = this.wireframeMode;
                    }
                }
            });
        }
    },

    toggleAutoRotate() {
        if (!this.controls) return;
        this.controls.autoRotate = !this.controls.autoRotate;
        const btn = document.getElementById('btn-tool-autorotate');
        if (btn) btn.classList.toggle('active', this.controls.autoRotate);
    },

    toggleGrid() {
        if (!this.gridHelper) return;
        this.gridHelper.visible = !this.gridHelper.visible;
        const btn = document.getElementById('btn-tool-grid');
        if (btn) btn.classList.toggle('active', this.gridHelper.visible);
    },

    resetCamera() {
        if (!this.camera || !this.controls) return;
        this.camera.position.set(4, 4, 6);
        this.camera.lookAt(0, 0, 0);
        this.controls.target.set(0, 0, 0);
        this.controls.update();
    },

    updateSelectedPosition() {
        if (!this.selectedObject) return;
        const x = parseFloat(document.getElementById('mesh-pos-x')?.value || 0);
        const y = parseFloat(document.getElementById('mesh-pos-y')?.value || 0);
        const z = parseFloat(document.getElementById('mesh-pos-z')?.value || 0);
        this.selectedObject.position.set(x, y, z);
    },

    updateSelectedMaterial() {
        if (!this.selectedObject || !this.selectedObject.material) return;
        const mat = Array.isArray(this.selectedObject.material) ? this.selectedObject.material[0] : this.selectedObject.material;
        
        const colorInput = document.getElementById('mesh-color-picker');
        const colorHex = document.getElementById('mesh-color-hex');
        if (colorInput && mat.color) {
            mat.color.set(colorInput.value);
            if (colorHex) colorHex.textContent = colorInput.value;
        }

        const emissiveInput = document.getElementById('mesh-emissive-picker');
        const emissiveHex = document.getElementById('mesh-emissive-hex');
        if (emissiveInput && mat.emissive) {
            mat.emissive.set(emissiveInput.value);
            if (emissiveHex) emissiveHex.textContent = emissiveInput.value;
        }

        const roughSlider = document.getElementById('mesh-roughness-slider');
        const roughVal = document.getElementById('mesh-roughness-val');
        if (roughSlider && 'roughness' in mat) {
            mat.roughness = parseFloat(roughSlider.value);
            if (roughVal) roughVal.textContent = parseFloat(roughSlider.value).toFixed(2);
        }

        const metalSlider = document.getElementById('mesh-metalness-slider');
        const metalVal = document.getElementById('mesh-metalness-val');
        if (metalSlider && 'metalness' in mat) {
            mat.metalness = parseFloat(metalSlider.value);
            if (metalVal) metalVal.textContent = parseFloat(metalSlider.value).toFixed(2);
        }

        const opacSlider = document.getElementById('mesh-opacity-slider');
        const opacVal = document.getElementById('mesh-opacity-val');
        if (opacSlider) {
            const opVal = parseFloat(opacSlider.value);
            mat.opacity = opVal;
            mat.transparent = opVal < 1.0;
            if (opacVal) opacVal.textContent = opVal.toFixed(2);
        }

        const wireToggle = document.getElementById('mesh-wireframe-toggle');
        if (wireToggle) {
            mat.wireframe = wireToggle.checked;
        }
        mat.needsUpdate = true;
    },

    changeSelectedMaterialType(newType) {
        if (!this.selectedObject || !this.selectedObject.material || !THREE[newType]) return;
        const oldMat = Array.isArray(this.selectedObject.material) ? this.selectedObject.material[0] : this.selectedObject.material;
        const params = {
            color: oldMat.color ? oldMat.color.clone() : new THREE.Color(0x3b82f6),
            map: oldMat.map || null,
            wireframe: !!oldMat.wireframe,
            opacity: oldMat.opacity !== undefined ? oldMat.opacity : 1.0,
            transparent: oldMat.transparent !== undefined ? oldMat.transparent : false
        };
        if (newType === 'MeshStandardMaterial' || newType === 'MeshPhysicalMaterial') {
            params.roughness = oldMat.roughness !== undefined ? oldMat.roughness : 0.5;
            params.metalness = oldMat.metalness !== undefined ? oldMat.metalness : 0.2;
        }
        if (oldMat.emissive) {
            params.emissive = oldMat.emissive.clone();
        }

        const newMat = new THREE[newType](params);
        this.selectedObject.material = newMat;
        this.updateInspectorUI(this.selectedObject);
    },

    updateInspectorUI(mesh) {
        const nameEl = document.getElementById('selected-mesh-name');
        const posX = document.getElementById('mesh-pos-x');
        const posY = document.getElementById('mesh-pos-y');
        const posZ = document.getElementById('mesh-pos-z');
        const matTypeSelect = document.getElementById('mesh-material-type');
        const colorInput = document.getElementById('mesh-color-picker');
        const colorHex = document.getElementById('mesh-color-hex');
        const emissiveInput = document.getElementById('mesh-emissive-picker');
        const emissiveHex = document.getElementById('mesh-emissive-hex');
        const roughSlider = document.getElementById('mesh-roughness-slider');
        const roughVal = document.getElementById('mesh-roughness-val');
        const metalSlider = document.getElementById('mesh-metalness-slider');
        const metalVal = document.getElementById('mesh-metalness-val');
        const opacSlider = document.getElementById('mesh-opacity-slider');
        const opacVal = document.getElementById('mesh-opacity-val');
        const wireToggle = document.getElementById('mesh-wireframe-toggle');

        const btnCrop = document.getElementById('btn-crop-chat-photo');
        const btnApplyPhoto = document.getElementById('btn-apply-full-photo');
        const btnCustomTex = document.getElementById('btn-upload-custom-tex');
        const btnRemoveTex = document.getElementById('btn-remove-tex');

        const previewImg = document.getElementById('texture-preview-img');
        const placeholder = document.getElementById('no-texture-placeholder');
        const metaDim = document.getElementById('texture-meta-dim');

        const uvInputs = [
            document.getElementById('uv-repeat-u'),
            document.getElementById('uv-repeat-v'),
            document.getElementById('uv-offset-u'),
            document.getElementById('uv-offset-v'),
            document.getElementById('uv-rotation-slider'),
            document.getElementById('uv-wrap-mode'),
            document.getElementById('btn-reset-uv')
        ];

        if (!mesh) {
            if (nameEl) nameEl.textContent = 'None';
            [posX, posY, posZ, matTypeSelect, colorInput, emissiveInput, roughSlider, metalSlider, opacSlider, wireToggle, btnCrop, btnApplyPhoto, btnCustomTex, btnRemoveTex, ...uvInputs].forEach(el => {
                if (el) el.disabled = true;
            });
            if (previewImg) previewImg.style.display = 'none';
            if (placeholder) placeholder.style.display = 'flex';
            if (metaDim) metaDim.textContent = 'Solid Material';
            return;
        }

        [posX, posY, posZ, matTypeSelect, colorInput, emissiveInput, roughSlider, metalSlider, opacSlider, wireToggle, btnCustomTex].forEach(el => {
            if (el) el.disabled = false;
        });

        const hasPhoto = !!window.__lastUploadedImage;
        if (btnCrop) btnCrop.disabled = !hasPhoto;
        if (btnApplyPhoto) btnApplyPhoto.disabled = !hasPhoto;

        if (nameEl) nameEl.textContent = mesh.name || mesh.type || 'Object';
        if (posX) posX.value = mesh.position.x.toFixed(2);
        if (posY) posY.value = mesh.position.y.toFixed(2);
        if (posZ) posZ.value = mesh.position.z.toFixed(2);

        const mat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
        if (mat) {
            if (matTypeSelect) matTypeSelect.value = mat.type || 'MeshStandardMaterial';
            if (mat.color && colorInput) {
                const hex = '#' + mat.color.getHexString();
                colorInput.value = hex;
                if (colorHex) colorHex.textContent = hex;
            }
            if (mat.emissive && emissiveInput) {
                const hex = '#' + mat.emissive.getHexString();
                emissiveInput.value = hex;
                if (emissiveHex) emissiveHex.textContent = hex;
            }
            if ('roughness' in mat && roughSlider) {
                roughSlider.value = mat.roughness;
                if (roughVal) roughVal.textContent = mat.roughness.toFixed(2);
                roughSlider.disabled = false;
            } else if (roughSlider) {
                roughSlider.disabled = true;
            }
            if ('metalness' in mat && metalSlider) {
                metalSlider.value = mat.metalness;
                if (metalVal) metalVal.textContent = mat.metalness.toFixed(2);
                metalSlider.disabled = false;
            } else if (metalSlider) {
                metalSlider.disabled = true;
            }
            if (opacSlider) {
                opacSlider.value = mat.opacity !== undefined ? mat.opacity : 1.0;
                if (opacVal) opacVal.textContent = (mat.opacity !== undefined ? mat.opacity : 1.0).toFixed(2);
            }
            if (wireToggle) {
                wireToggle.checked = !!mat.wireframe;
            }

            // Texture Map Inspection
            if (mat.map) {
                const tex = mat.map;
                if (btnRemoveTex) btnRemoveTex.disabled = false;
                uvInputs.forEach(el => { if (el) el.disabled = false; });

                let imgSrc = '';
                if (tex.image) {
                    if (tex.image.src) imgSrc = tex.image.src;
                    else if (tex.image.toDataURL) imgSrc = tex.image.toDataURL();
                }
                if (previewImg && imgSrc) {
                    previewImg.src = imgSrc;
                    previewImg.style.display = 'block';
                    if (placeholder) placeholder.style.display = 'none';
                }
                if (metaDim) {
                    const w = tex.image ? (tex.image.naturalWidth || tex.image.width || 512) : 512;
                    const h = tex.image ? (tex.image.naturalHeight || tex.image.height || 512) : 512;
                    metaDim.textContent = `${w}x${h} Map`;
                }

                const repU = document.getElementById('uv-repeat-u');
                const repV = document.getElementById('uv-repeat-v');
                if (repU && tex.repeat) repU.value = tex.repeat.x.toFixed(1);
                if (repV && tex.repeat) repV.value = tex.repeat.y.toFixed(1);

                const offU = document.getElementById('uv-offset-u');
                const offV = document.getElementById('uv-offset-v');
                if (offU && tex.offset) offU.value = tex.offset.x.toFixed(2);
                if (offV && tex.offset) offV.value = tex.offset.y.toFixed(2);

                const rotSlider = document.getElementById('uv-rotation-slider');
                const rotVal = document.getElementById('uv-rotation-val');
                const deg = Math.round(((tex.rotation || 0) * (180 / Math.PI)) % 360);
                const posDeg = deg >= 0 ? deg : deg + 360;
                if (rotSlider) rotSlider.value = posDeg;
                if (rotVal) rotVal.textContent = `${posDeg}°`;

                const wrapSelect = document.getElementById('uv-wrap-mode');
                if (wrapSelect) {
                    if (tex.wrapS === THREE.ClampToEdgeWrapping) wrapSelect.value = 'ClampToEdgeWrapping';
                    else if (tex.wrapS === THREE.MirroredRepeatWrapping) wrapSelect.value = 'MirroredRepeatWrapping';
                    else wrapSelect.value = 'RepeatWrapping';
                }
            } else {
                if (btnRemoveTex) btnRemoveTex.disabled = true;
                uvInputs.forEach(el => { if (el) el.disabled = true; });
                if (previewImg) previewImg.style.display = 'none';
                if (placeholder) placeholder.style.display = 'flex';
                if (metaDim) metaDim.textContent = 'Solid Material';
            }
        }
    },

    updateUVMapping() {
        if (!this.selectedObject || !this.selectedObject.material) return;
        const mat = Array.isArray(this.selectedObject.material) ? this.selectedObject.material[0] : this.selectedObject.material;
        if (!mat.map) return;
        const tex = mat.map;

        const repU = parseFloat(document.getElementById('uv-repeat-u')?.value || 1.0);
        const repV = parseFloat(document.getElementById('uv-repeat-v')?.value || 1.0);
        tex.repeat.set(repU, repV);

        const offU = parseFloat(document.getElementById('uv-offset-u')?.value || 0.0);
        const offV = parseFloat(document.getElementById('uv-offset-v')?.value || 0.0);
        tex.offset.set(offU, offV);

        const rotDeg = parseFloat(document.getElementById('uv-rotation-slider')?.value || 0);
        const rotVal = document.getElementById('uv-rotation-val');
        if (rotVal) rotVal.textContent = `${rotDeg}°`;
        tex.center.set(0.5, 0.5);
        tex.rotation = rotDeg * (Math.PI / 180);

        const wrapMode = document.getElementById('uv-wrap-mode')?.value || 'RepeatWrapping';
        tex.wrapS = THREE[wrapMode] || THREE.RepeatWrapping;
        tex.wrapT = THREE[wrapMode] || THREE.RepeatWrapping;
        tex.needsUpdate = true;
    },

    setUVRepeatPreset(u, v) {
        const inputU = document.getElementById('uv-repeat-u');
        const inputV = document.getElementById('uv-repeat-v');
        if (inputU) inputU.value = u;
        if (inputV) inputV.value = v;
        this.updateUVMapping();
    },

    resetUVMapping() {
        const inputU = document.getElementById('uv-repeat-u');
        const inputV = document.getElementById('uv-repeat-v');
        const offU = document.getElementById('uv-offset-u');
        const offV = document.getElementById('uv-offset-v');
        const rotSlider = document.getElementById('uv-rotation-slider');
        const wrapSelect = document.getElementById('uv-wrap-mode');
        if (inputU) inputU.value = 1.0;
        if (inputV) inputV.value = 1.0;
        if (offU) offU.value = 0.0;
        if (offV) offV.value = 0.0;
        if (rotSlider) rotSlider.value = 0;
        if (wrapSelect) wrapSelect.value = 'RepeatWrapping';
        this.updateUVMapping();
    },

    applyTextureToSelected(url) {
        if (!this.selectedObject || !this.selectedObject.material) return;
        const mat = Array.isArray(this.selectedObject.material) ? this.selectedObject.material[0] : this.selectedObject.material;
        const loader = new THREE.TextureLoader();
        loader.load(url, (texture) => {
            texture.wrapS = THREE.RepeatWrapping;
            texture.wrapT = THREE.RepeatWrapping;
            texture.repeat.set(1, 1);
            texture.center.set(0.5, 0.5);
            if (mat.map) mat.map.dispose();
            mat.map = texture;
            mat.needsUpdate = true;
            this.updateInspectorUI(this.selectedObject);
        });
    },

    applyChatPhotoToSelected() {
        const photo = getLastUploadedPhoto();
        if (!this.selectedObject || !photo) return;
        this.applyTextureToSelected(photo);
    },

    handleCustomTextureUpload(input) {
        if (!input.files || !input.files[0] || !this.selectedObject) return;
        const file = input.files[0];
        const reader = new FileReader();
        reader.onload = (e) => {
            this.applyTextureToSelected(e.target.result);
        };
        reader.readAsDataURL(file);
        input.value = '';
    },

    removeTextureFromSelected() {
        if (!this.selectedObject || !this.selectedObject.material) return;
        const mat = Array.isArray(this.selectedObject.material) ? this.selectedObject.material[0] : this.selectedObject.material;
        if (mat.map) {
            mat.map.dispose();
            mat.map = null;
            mat.needsUpdate = true;
        }
        this.updateInspectorUI(this.selectedObject);
    },

    updatePhotoTextureButtons() {
        const hasPhoto = !!getLastUploadedPhoto();
        const hasMesh = !!this.selectedObject;
        const btnCrop = document.getElementById('btn-crop-chat-photo');
        const btnApply = document.getElementById('btn-apply-full-photo');
        if (btnCrop) btnCrop.disabled = !(hasPhoto && hasMesh);
        if (btnApply) btnApply.disabled = !(hasPhoto && hasMesh);
    },

    /* Photo Texture Cropper State & Methods */
    cropper: {
        img: null,
        cropX: 0,
        cropY: 0,
        cropW: 100,
        cropH: 100,
        ratio: 'free',
        scale: 1,
        isDragging: false,
        dragMode: null,
        startX: 0,
        startY: 0,
        origX: 0,
        origY: 0,
        origW: 0,
        origH: 0
    },

    openPhotoCropper() {
        const photo = getLastUploadedPhoto();
        if (!photo) {
            alert('No photo was attached or uploaded in chat yet.');
            return;
        }
        if (!this.selectedObject) {
            alert('Please select a 3D mesh first to apply the cropped texture.');
            return;
        }
        const modal = document.getElementById('photo-texture-crop-modal');
        if (modal) modal.style.display = 'flex';

        const canvas = document.getElementById('photo-crop-canvas');
        const img = new Image();
        img.onload = () => {
            this.cropper.img = img;
            const maxW = Math.min(620, window.innerWidth * 0.85);
            const maxH = Math.min(380, window.innerHeight * 0.5);
            const scaleW = maxW / img.naturalWidth;
            const scaleH = maxH / img.naturalHeight;
            const scale = Math.min(scaleW, scaleH, 1.0);
            this.cropper.scale = scale;

            canvas.width = Math.round(img.naturalWidth * scale);
            canvas.height = Math.round(img.naturalHeight * scale);

            const initW = Math.round(canvas.width * 0.6);
            const initH = this.cropper.ratio === '1:1' ? initW : Math.round(canvas.height * 0.6);
            this.cropper.cropW = Math.min(initW, canvas.width);
            this.cropper.cropH = Math.min(initH, canvas.height);
            this.cropper.cropX = Math.round((canvas.width - this.cropper.cropW) / 2);
            this.cropper.cropY = Math.round((canvas.height - this.cropper.cropH) / 2);

            this.setupCropCanvasListeners(canvas);
            this.renderCropCanvas();
        };
        img.src = window.__lastUploadedImage;
    },

    setupCropCanvasListeners(canvas) {
        if (canvas._hasCropListeners) return;
        canvas._hasCropListeners = true;

        const getPos = (e) => {
            const rect = canvas.getBoundingClientRect();
            return {
                x: (e.clientX - rect.left) * (canvas.width / rect.width),
                y: (e.clientY - rect.top) * (canvas.height / rect.height)
            };
        };

        const getHandle = (x, y) => {
            const { cropX, cropY, cropW, cropH } = this.cropper;
            const pad = 16;
            if (Math.hypot(x - cropX, y - cropY) < pad) return 'nw';
            if (Math.hypot(x - (cropX + cropW), y - cropY) < pad) return 'ne';
            if (Math.hypot(x - (cropX + cropW), y - (cropY + cropH)) < pad) return 'se';
            if (Math.hypot(x - cropX, y - (cropY + cropH)) < pad) return 'sw';
            if (x >= cropX && x <= cropX + cropW && y >= cropY && y <= cropY + cropH) return 'move';
            return null;
        };

        canvas.addEventListener('pointerdown', (e) => {
            const pos = getPos(e);
            const handle = getHandle(pos.x, pos.y);
            if (!handle) return;
            canvas.setPointerCapture(e.pointerId);
            this.cropper.isDragging = true;
            this.cropper.dragMode = handle;
            this.cropper.startX = pos.x;
            this.cropper.startY = pos.y;
            this.cropper.origX = this.cropper.cropX;
            this.cropper.origY = this.cropper.cropY;
            this.cropper.origW = this.cropper.cropW;
            this.cropper.origH = this.cropper.cropH;
        });

        canvas.addEventListener('pointermove', (e) => {
            const pos = getPos(e);
            if (!this.cropper.isDragging) {
                const handle = getHandle(pos.x, pos.y);
                if (handle === 'nw' || handle === 'se') canvas.style.cursor = 'nwse-resize';
                else if (handle === 'ne' || handle === 'sw') canvas.style.cursor = 'nesw-resize';
                else if (handle === 'move') canvas.style.cursor = 'move';
                else canvas.style.cursor = 'crosshair';
                return;
            }

            const dx = pos.x - this.cropper.startX;
            const dy = pos.y - this.cropper.startY;
            let { origX, origY, origW, origH, dragMode, ratio } = this.cropper;

            if (dragMode === 'move') {
                this.cropper.cropX = Math.max(0, Math.min(canvas.width - origW, origX + dx));
                this.cropper.cropY = Math.max(0, Math.min(canvas.height - origH, origY + dy));
            } else if (dragMode === 'se') {
                let newW = Math.max(24, Math.min(canvas.width - origX, origW + dx));
                let newH = Math.max(24, Math.min(canvas.height - origY, origH + dy));
                if (ratio === '1:1') newH = newW = Math.min(newW, newH);
                else if (ratio === '2:1') newH = Math.round(newW / 2);
                else if (ratio === '1:2') newW = Math.round(newH / 2);
                this.cropper.cropW = newW;
                this.cropper.cropH = newH;
            } else if (dragMode === 'nw') {
                let newX = Math.max(0, Math.min(origX + origW - 24, origX + dx));
                let newY = Math.max(0, Math.min(origY + origH - 24, origY + dy));
                this.cropper.cropW = origX + origW - newX;
                this.cropper.cropH = origY + origH - newY;
                if (ratio === '1:1') this.cropper.cropH = this.cropper.cropW;
                this.cropper.cropX = newX;
                this.cropper.cropY = newY;
            }
            this.renderCropCanvas();
        });

        const stopDrag = (e) => {
            if (this.cropper.isDragging) {
                this.cropper.isDragging = false;
                this.cropper.dragMode = null;
                try { canvas.releasePointerCapture(e.pointerId); } catch(ex) {}
                this.renderCropCanvas();
            }
        };
        canvas.addEventListener('pointerup', stopDrag);
        canvas.addEventListener('pointercancel', stopDrag);
    },

    renderCropCanvas() {
        const canvas = document.getElementById('photo-crop-canvas');
        if (!canvas || !this.cropper.img) return;
        const ctx = canvas.getContext('2d');
        const { cropX, cropY, cropW, cropH } = this.cropper;

        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(this.cropper.img, 0, 0, canvas.width, canvas.height);

        // Dark dim overlay outside crop area
        ctx.fillStyle = 'rgba(0, 0, 0, 0.6)';
        ctx.fillRect(0, 0, canvas.width, cropY);
        ctx.fillRect(0, cropY, cropX, cropH);
        ctx.fillRect(cropX + cropW, cropY, canvas.width - (cropX + cropW), cropH);
        ctx.fillRect(0, cropY + cropH, canvas.width, canvas.height - (cropY + cropH));

        // Crop rect outline
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 4]);
        ctx.strokeRect(cropX, cropY, cropW, cropH);
        ctx.setLineDash([]);

        // Corner handles
        const handleSize = 8;
        ctx.fillStyle = '#ffffff';
        ctx.strokeStyle = '#0284c7';
        ctx.lineWidth = 2;
        const corners = [
            [cropX, cropY],
            [cropX + cropW, cropY],
            [cropX + cropW, cropY + cropH],
            [cropX, cropY + cropH]
        ];
        corners.forEach(([cx, cy]) => {
            ctx.fillRect(cx - handleSize / 2, cy - handleSize / 2, handleSize, handleSize);
            ctx.strokeRect(cx - handleSize / 2, cy - handleSize / 2, handleSize, handleSize);
        });
    },

    setCropRatio(ratio, btn) {
        this.cropper.ratio = ratio;
        document.querySelectorAll('.crop-ratio-btn').forEach(b => b.classList.remove('active'));
        if (btn) btn.classList.add('active');

        const canvas = document.getElementById('photo-crop-canvas');
        if (!canvas) return;
        let { cropX, cropY, cropW } = this.cropper;
        if (ratio === '1:1') {
            this.cropper.cropH = Math.min(cropW, canvas.height - cropY);
            this.cropper.cropW = this.cropper.cropH;
        } else if (ratio === '2:1') {
            this.cropper.cropH = Math.min(Math.round(cropW / 2), canvas.height - cropY);
        } else if (ratio === '1:2') {
            this.cropper.cropW = Math.min(Math.round(this.cropper.cropH / 2), canvas.width - cropX);
        }
        this.renderCropCanvas();
    },

    resetCropToFull() {
        const canvas = document.getElementById('photo-crop-canvas');
        if (!canvas) return;
        this.cropper.cropX = 0;
        this.cropper.cropY = 0;
        this.cropper.cropW = canvas.width;
        this.cropper.cropH = canvas.height;
        this.renderCropCanvas();
    },

    closePhotoCropper() {
        const modal = document.getElementById('photo-texture-crop-modal');
        if (modal) modal.style.display = 'none';
    },

    applyCroppedTexture() {
        if (!this.selectedObject || !this.cropper.img) return;
        const scale = this.cropper.scale || 1.0;
        const sx = Math.max(0, Math.round(this.cropper.cropX / scale));
        const sy = Math.max(0, Math.round(this.cropper.cropY / scale));
        const sw = Math.min(this.cropper.img.naturalWidth - sx, Math.round(this.cropper.cropW / scale));
        const sh = Math.min(this.cropper.img.naturalHeight - sy, Math.round(this.cropper.cropH / scale));

        if (sw <= 0 || sh <= 0) return;

        const offCanvas = document.createElement('canvas');
        offCanvas.width = sw;
        offCanvas.height = sh;
        const offCtx = offCanvas.getContext('2d');
        offCtx.drawImage(this.cropper.img, sx, sy, sw, sh, 0, 0, sw, sh);

        const tex = new THREE.CanvasTexture(offCanvas);
        tex.wrapS = THREE.RepeatWrapping;
        tex.wrapT = THREE.RepeatWrapping;
        tex.repeat.set(1, 1);
        tex.center.set(0.5, 0.5);

        const mat = Array.isArray(this.selectedObject.material) ? this.selectedObject.material[0] : this.selectedObject.material;
        if (mat.map) mat.map.dispose();
        mat.map = tex;
        mat.needsUpdate = true;

        this.closePhotoCropper();
        this.updateInspectorUI(this.selectedObject);
    },

    updateOutliner() {
        const outliner = document.getElementById('outliner-tree');
        if (!outliner || !this.modelGroup) return;

        outliner.innerHTML = '';
        const meshes = [];
        this.modelGroup.traverse((child) => {
            if (child.isMesh) meshes.push(child);
        });

        if (meshes.length === 0) {
            outliner.innerHTML = '<div class="outliner-empty">No objects in scene</div>';
            return;
        }

        meshes.forEach((m, idx) => {
            if (!m.name) m.name = `Mesh_${idx + 1}`;
            const item = document.createElement('div');
            item.className = 'outliner-item' + (this.selectedObject === m ? ' selected' : '');
            item.dataset.uuid = m.uuid;
            item.innerHTML = `
                <span class="material-symbols-outlined">deployed_code</span>
                <span>${escapeHtml(m.name)}</span>
            `;
            item.addEventListener('click', () => {
                this.selectObject(m);
            });
            outliner.appendChild(item);
        });
    },

    highlightOutliner(mesh) {
        document.querySelectorAll('.outliner-item').forEach(el => {
            el.classList.toggle('selected', mesh && el.dataset.uuid === mesh.uuid);
        });
    },

    toggleInspector() {
        const drawer = document.getElementById('three-inspector-drawer');
        if (drawer) {
            drawer.classList.toggle('collapsed');
            setTimeout(() => this.onResize(), 260);
        }
    },

    isModelGroupEmpty() {
        return !this.modelGroup || this.modelGroup.children.length === 0;
    },

    openCodeEditor() {
        if (this.currentCode && previewCodeEditor) {
            previewCodeEditor.value = this.currentCode;
            updateEditorLineNumbers();
        }
        switchPreviewTab('tab-code');
    },

    sanitizeModuleCode(code) {
        if (!code) return '';
        let result = code;

        // 1. Remove side-effect imports: import "something"; or import 'something';
        result = result.replace(/^[\t ]*import\s+['"][^'"]+['"];?/gm, '// [studio side-effect import removed]');

        // 2. Transform mixed default and named imports: import THREE, { OrbitControls } from "..."
        result = result.replace(/^[\t ]*import\s+([a-zA-Z0-9_$]+)\s*,\s*\{([\s\S]*?)\}\s*from\s*['"][^'"]+['"];?/gm, (match, defaultName, namedList) => {
            let defCode = '';
            if (defaultName === 'THREE') {
                defCode = '// [studio THREE mixed import]\n';
            } else {
                defCode = `const ${defaultName} = (typeof ${defaultName} !== "undefined" ? ${defaultName} : ((typeof THREE !== "undefined" && THREE.${defaultName}) || (typeof window !== "undefined" && window.${defaultName}) || __studioThree || {}));\n`;
            }
            const parts = namedList.split(',').map(s => s.trim()).filter(Boolean);
            const mapped = [];
            for (const part of parts) {
                const m = part.match(/^([a-zA-Z0-9_$]+)(?:\s+as\s+([a-zA-Z0-9_$]+))?$/);
                if (m) {
                    const orig = m[1];
                    const alias = m[2] || orig;
                    mapped.push(`${orig}: ${alias}`);
                }
            }
            const namedCode = mapped.length > 0
                ? `const { ${mapped.join(', ')} } = (typeof THREE !== "undefined" ? THREE : __studioThree);\n`
                : '';
            return defCode + namedCode;
        });

        // 3. Transform namespace imports: import * as Foo from "..."
        result = result.replace(/^[\t ]*import\s+\*\s+as\s+([a-zA-Z0-9_$]+)\s+from\s+['"][^'"]+['"];?/gm, (match, p1) => {
            if (p1 === 'THREE') return '// [studio THREE namespace import]';
            return `const ${p1} = (typeof ${p1} !== "undefined" ? ${p1} : ((typeof THREE !== "undefined" && THREE.${p1}) || (typeof window !== "undefined" && window.${p1}) || __studioThree || {}));`;
        });

        // 4. Transform default imports: import Foo from "..."
        result = result.replace(/^[\t ]*import\s+([a-zA-Z0-9_$]+)\s+from\s+['"][^'"]+['"];?/gm, (match, p1) => {
            if (p1 === 'THREE') return '// [studio THREE default import]';
            return `const ${p1} = (typeof ${p1} !== "undefined" ? ${p1} : ((typeof THREE !== "undefined" && THREE.${p1}) || (typeof window !== "undefined" && window.${p1}) || __studioThree || {}));`;
        });

        // 5. Transform named imports: import { A, B as C } from "..." (single or multi-line)
        result = result.replace(/^[\t ]*import\s*\{([\s\S]*?)\}\s*from\s*['"][^'"]+['"];?/gm, (match, names) => {
            const parts = names.split(',').map(s => s.trim()).filter(Boolean);
            const mapped = [];
            for (const part of parts) {
                const m = part.match(/^([a-zA-Z0-9_$]+)(?:\s+as\s+([a-zA-Z0-9_$]+))?$/);
                if (m) {
                    const orig = m[1];
                    const alias = m[2] || orig;
                    mapped.push(`${orig}: ${alias}`);
                }
            }
            if (mapped.length === 0) return '// [studio empty import]';
            return `const { ${mapped.join(', ')} } = (typeof THREE !== "undefined" ? THREE : __studioThree);`;
        });

        // 6. Transform export default
        result = result.replace(/^[\t ]*export\s+default\s+function\s*\(/gm, 'function createModel(');
        result = result.replace(/^[\t ]*export\s+default\s+function\s+([a-zA-Z0-9_$]+)/gm, (match, fnName) => {
            return `function ${fnName}`;
        });
        result = result.replace(/^[\t ]*export\s+default\s+class\s+([a-zA-Z0-9_$]+)?/gm, (match, clsName) => {
            return clsName ? `class ${clsName}` : 'const __studioExportedClass = class';
        });
        result = result.replace(/^[\t ]*export\s+default\s+([a-zA-Z0-9_$]+);?/gm, (match, name) => {
            return `if (typeof createModel === "undefined" && typeof ${name} === "function") { var createModel = ${name}; }`;
        });
        result = result.replace(/^[\t ]*export\s+default\s+/gm, '// [studio export default removed] ');

        // 7. Transform named exports
        result = result.replace(/^[\t ]*export\s+(?:async\s+)?function\s+/gm, 'function ');
        result = result.replace(/^[\t ]*export\s+class\s+/gm, 'class ');
        result = result.replace(/^[\t ]*export\s+(?:const|let|var)\s+/gm, (match) => match.replace('export', '').trim() + ' ');
        result = result.replace(/^[\t ]*export\s*\{[\s\S]*?\};?/gm, '// [studio removed export]');

        return result;
    },

    extractModelCode(code) {
        if (!code) return '';
        let cleaned = code.trim();

        // Extract embedded ```javascript / ``` code block even when surrounded by Markdown prose/headings
        if (cleaned.includes('```')) {
            const fenceRegex = /```(?:javascript|js|ts|html)?[ \t]*\r?\n([\s\S]*?)(?:```|$)/gi;
            let fm, bestBlock = '';
            while ((fm = fenceRegex.exec(cleaned)) !== null) {
                const candidateBlock = (fm[1] || '').trim();
                if (candidateBlock.includes('createModel') || candidateBlock.includes('THREE')) {
                    bestBlock = candidateBlock;
                    break;
                }
                if (!bestBlock && candidateBlock.length > 0) bestBlock = candidateBlock;
            }
            if (bestBlock) cleaned = bestBlock;
            else cleaned = cleaned.replace(/^```[a-zA-Z0-9_-]*\r?\n?/, '').replace(/\r?\n?```$/, '').trim();
        }

        // If it's a full HTML document or contains <script> tags, extract the Three.js script body
        if (cleaned.includes('<script') || cleaned.includes('<!DOCTYPE') || cleaned.includes('<html')) {
            const scriptMatches = cleaned.match(/<script\b[^>]*>([\s\S]*?)<\/script>/gi);
            if (scriptMatches && scriptMatches.length > 0) {
                let candidate = '';
                for (const sm of scriptMatches) {
                    const inner = sm.replace(/<script\b[^>]*>/i, '').replace(/<\/script>/i, '').trim();
                    if (inner.includes('THREE') || inner.includes('createModel') || inner.includes('scene.add') || inner.includes('from \'three\'') || inner.includes('from "three"')) {
                        candidate += '\n' + inner;
                    }
                }
                if (candidate.trim().length > 0) {
                    cleaned = candidate.trim();
                }
            }
        }

        // Sanitize ES module import/export statements
        cleaned = this.sanitizeModuleCode(cleaned);

        // Auto-balance unclosed functions, braces, and repair truncated statements
        cleaned = this.balanceAndRepairCode(cleaned);

        return cleaned;
    },

    /**
     * Balances unclosed braces, brackets, and parentheses in generated JavaScript code.
     * Also detects and repairs unclosed strings/template literals and truncated trailing lines.
     */
    balanceAndRepairCode(code) {
        if (!code || typeof code !== 'string') return '';
        const cleaned = code.trim();

        function tryBalance(source) {
            let inSingle = false;
            let inDouble = false;
            let inTemplate = false;
            let inLineComment = false;
            let inBlockComment = false;
            const stack = [];

            for (let i = 0; i < source.length; i++) {
                const c = source[i];
                const next = source[i + 1] || '';

                if (inLineComment) {
                    if (c === '\n') inLineComment = false;
                    continue;
                }
                if (inBlockComment) {
                    if (c === '*' && next === '/') {
                        inBlockComment = false;
                        i++;
                    }
                    continue;
                }

                // Count preceding backslashes to check if quote is escaped
                let backslashCount = 0;
                for (let j = i - 1; j >= 0 && source[j] === '\\'; j--) {
                    backslashCount++;
                }
                const isEscaped = (backslashCount % 2 === 1);

                if (inSingle) {
                    if (c === '\'' && !isEscaped) inSingle = false;
                    continue;
                }
                if (inDouble) {
                    if (c === '"' && !isEscaped) inDouble = false;
                    continue;
                }
                if (inTemplate) {
                    if (c === '`' && !isEscaped) inTemplate = false;
                    continue;
                }

                // Comment starts
                if (c === '/' && next === '/') {
                    inLineComment = true;
                    i++;
                    continue;
                }
                if (c === '/' && next === '*') {
                    inBlockComment = true;
                    i++;
                    continue;
                }

                // String starts
                if (c === '\'') { inSingle = true; continue; }
                if (c === '"') { inDouble = true; continue; }
                if (c === '`') { inTemplate = true; continue; }

                if (c === '{' || c === '(' || c === '[') {
                    stack.push(c);
                } else if (c === '}') {
                    if (stack.length > 0 && stack[stack.length - 1] === '{') stack.pop();
                } else if (c === ')') {
                    if (stack.length > 0 && stack[stack.length - 1] === '(') stack.pop();
                } else if (c === ']') {
                    if (stack.length > 0 && stack[stack.length - 1] === '[') stack.pop();
                }
            }

            let completion = '';
            if (inSingle) completion += '\'';
            if (inDouble) completion += '"';
            if (inTemplate) completion += '`';

            while (stack.length > 0) {
                const open = stack.pop();
                if (open === '{') completion += '\n}';
                else if (open === '[') completion += ']';
                else if (open === '(') completion += ')';
            }

            return source + completion;
        }

        function testParses(src) {
            try {
                new Function('scene', 'THREE', 'inputImage', 'helpers', src);
                return true;
            } catch (e) {
                return false;
            }
        }

        // 1. Direct bracket balancing
        const candidate = tryBalance(cleaned);
        if (testParses(candidate)) {
            return candidate;
        }

        // 2. Truncation recovery: if the snippet was cut off mid-statement, peel back incomplete trailing lines
        const lines = cleaned.split('\n');
        for (let removeCount = 1; removeCount <= Math.min(10, lines.length - 1); removeCount++) {
            const truncatedLines = lines.slice(0, lines.length - removeCount);
            const truncatedCandidate = tryBalance(truncatedLines.join('\n'));
            if (testParses(truncatedCandidate)) {
                console.log(`[3D Studio] Recovered truncated code by trimming ${removeCount} trailing unparsed line(s).`);
                return truncatedCandidate;
            }
        }

        return candidate;
    },

    loadModelCode(code) {
        this.init();
        if (!this.modelGroup) return;

        this.currentCode = code || '';

        // Clean model group
        while (this.modelGroup.children.length > 0) {
            const obj = this.modelGroup.children.pop();
            if (obj.geometry) obj.geometry.dispose();
        }
        this.clearVertexHandles();
        this.clearErrorNotification();

        const cleaned = this.extractModelCode(code);
        if (!cleaned) return;

        const targetGroup = this.modelGroup;

        // Create proxy around THREE to intercept scene creation and renderer
        const ThreeProxy = new Proxy(THREE, {
            get(target, prop, receiver) {
                if (prop === 'Scene') {
                    return function() {
                        const grp = new THREE.Group();
                        targetGroup.add(grp);
                        return grp;
                    };
                }
                if (prop === 'WebGLRenderer') {
                    return function() {
                        return {
                            setSize: () => {},
                            render: () => {},
                            setPixelRatio: () => {},
                            shadowMap: {},
                            domElement: document.createElement('div')
                        };
                    };
                }
                // Common LLM curve/geometry naming fallbacks
                if (prop === 'CatmullRomCurve' && target.CatmullRomCurve3) return target.CatmullRomCurve3;
                if (prop === 'SplineCurve3' && target.CatmullRomCurve3) return target.CatmullRomCurve3;
                if (prop === 'CubicBezierCurve' && target.CubicBezierCurve3) return target.CubicBezierCurve3;
                if (prop === 'QuadraticBezierCurve' && target.QuadraticBezierCurve3) return target.QuadraticBezierCurve3;
                if (prop === 'LineCurve' && target.LineCurve3) return target.LineCurve3;
                if (prop === 'Geometry' && target.BufferGeometry) return target.BufferGeometry;

                // Polyfill THREE.CapsuleGeometry (introduced in Three.js r139, missing in r128!)
                if (prop === 'CapsuleGeometry' || prop === 'CapsuleBufferGeometry') {
                    if (typeof target[prop] === 'function') return target[prop];
                    return function(radius = 1, length = 1, capSegments = 8, radialSegments = 16) {
                        const r = Math.max(1e-4, Number(radius) || 1);
                        const len = Math.max(0, Number(length) || 0);
                        const capSegs = Math.max(4, Math.floor(Number(capSegments) || 8));
                        const radSegs = Math.max(8, Math.floor(Number(radialSegments) || 16));
                        const halfLen = len * 0.5;
                        const profile = [];
                        for (let i = 0; i <= capSegs; i++) {
                            const a = -Math.PI * 0.5 + (i / capSegs) * (Math.PI * 0.5);
                            profile.push(new THREE.Vector2(i === 0 ? 0 : Math.cos(a) * r, -halfLen + Math.sin(a) * r));
                        }
                        for (let i = 0; i <= capSegs; i++) {
                            const a = (i / capSegs) * (Math.PI * 0.5);
                            if (i === 0 && len <= 1e-6) continue;
                            profile.push(new THREE.Vector2(i === capSegs ? 0 : Math.cos(a) * r, halfLen + Math.sin(a) * r));
                        }
                        const ctor = target.LatheBufferGeometry || target.LatheGeometry;
                        const geom = new ctor(profile, radSegs);
                        geom.computeVertexNormals();
                        return geom;
                    };
                }

                // Polyfill THREE.RoundedBoxGeometry via helpers.createRoundedBox
                if (prop === 'RoundedBoxGeometry') {
                    if (typeof target.RoundedBoxGeometry === 'function') return target.RoundedBoxGeometry;
                    return function(width = 1, height = 1, depth = 1, segments = 4, radius = 0.08) {
                        return ThreeStudio.helpers.createRoundedBox(width, height, depth, radius, segments);
                    };
                }

                // Route MeshStandardMaterial with clearcoat/transmission/sheen/ior to MeshPhysicalMaterial in r128
                if (prop === 'MeshStandardMaterial' && typeof target.MeshPhysicalMaterial === 'function') {
                    return function(params) {
                        if (params && typeof params === 'object' &&
                            (params.clearcoat !== undefined || params.clearcoatRoughness !== undefined ||
                             params.transmission !== undefined || params.ior !== undefined ||
                             params.sheen !== undefined || params.thickness !== undefined)) {
                            const cleanedParams = Object.assign({}, params);
                            delete cleanedParams.thickness;
                            delete cleanedParams.specularIntensity;
                            return new target.MeshPhysicalMaterial(cleanedParams);
                        }
                        return new target.MeshStandardMaterial(params);
                    };
                }

                // Auto-close open Lathe profiles to prevent holes
                if (prop === 'LatheGeometry' || prop === 'LatheBufferGeometry') {
                    return function(points, segments, phiStart, phiLength) {
                        if (Array.isArray(points) && points.length > 1) {
                            return ThreeStudio.helpers.createWatertightLathe(points, segments, phiStart, phiLength);
                        }
                        const ctor = target.LatheBufferGeometry || target.LatheGeometry;
                        return new ctor(points, segments, phiStart, phiLength);
                    };
                }

                // In Three.js r128, automatically route legacy Geometry constructors to modern BufferGeometry constructors
                if (typeof prop === 'string' && prop.endsWith('Geometry') && !prop.includes('Buffer')) {
                    const bufProp = prop.replace('Geometry', 'BufferGeometry');
                    if (typeof target[bufProp] === 'function') {
                        return target[bufProp];
                    }
                }

                if (prop === 'SRGBColorSpace') return target.sRGBEncoding || 'srgb';
                if (prop === 'helpers') return ThreeStudio.helpers;
                if (prop === 'BufferGeometryUtils') {
                    return target.BufferGeometryUtils || (typeof window !== 'undefined' && window.THREE?.BufferGeometryUtils) || null;
                }

                return Reflect.get(target, prop, receiver);
            }
        });

        // Dummy environment preventing HTML scripts from polluting the DOM or hanging
        const dummyElement = document.createElement('div');
        const fakeDoc = {
            body: {
                appendChild: () => {},
                style: {}
            },
            createElement: (tag) => document.createElement(tag),
            getElementById: (id) => dummyElement,
            querySelector: (sel) => dummyElement,
            querySelectorAll: (sel) => [],
            addEventListener: () => {},
            removeEventListener: () => {}
        };
        const fakeWin = {
            innerWidth: 600,
            innerHeight: 400,
            addEventListener: () => {},
            removeEventListener: () => {}
        };
        const fakeRaf = (cb) => {
            try { cb(0); } catch(e) {}
            return 1;
        };

        const hasThreeDecl = /(?:const|let|var)\s+THREE\b/.test(cleaned);
        const threeInjection = hasThreeDecl ? '' : 'let THREE = __studioThree;\n';

        const hasSceneDecl = /(?:const|let|var)\s+scene\b/.test(cleaned);
        const sceneInjection = hasSceneDecl ? '' : 'let scene = __studioScene;\n';

        const hasInputImageDecl = /(?:const|let|var)\s+inputImage\b/.test(cleaned);
        const inputImageInjection = hasInputImageDecl ? '' : 'let inputImage = __studioInputImage;\n';

        const hasHelpersDecl = /(?:const|let|var)\s+helpers\b/.test(cleaned);
        const helpersInjection = hasHelpersDecl ? '' : 'let helpers = __studioHelpers;\n';

        const inputPhoto = typeof getLastUploadedPhoto === 'function' ? getLastUploadedPhoto() : (window.__lastUploadedImage || '');

        try {
            const runner = new Function(
                '__studioScene', '__studioThree', '__studioInputImage', '__studioHelpers', 'document', 'window', 'requestAnimationFrame', '__reportRuntimeErr',
                `
                try {
                    ${threeInjection}
                    ${sceneInjection}
                    ${inputImageInjection}
                    ${helpersInjection}
                    ${cleaned}
                    let res = null;
                    if (typeof createModel === 'function') {
                        res = createModel(__studioScene, THREE, __studioInputImage, __studioHelpers);
                    } else if (typeof createScene === 'function') {
                        res = createScene(__studioScene, THREE, __studioInputImage, __studioHelpers);
                    } else if (typeof initModel === 'function') {
                        res = initModel(__studioScene, THREE, __studioInputImage, __studioHelpers);
                    }
                    if (Array.isArray(res)) {
                        for (const item of res) {
                            if (item && item.isObject3D && item !== __studioScene && !__studioScene.children.includes(item)) {
                                __studioScene.add(item);
                            }
                        }
                    } else if (res && res.isObject3D && res !== __studioScene && !__studioScene.children.includes(res)) {
                        __studioScene.add(res);
                    }
                } catch(e) {
                    console.error('[3D Studio Runtime Error]', e);
                    __reportRuntimeErr(e);
                }
                `
            );
            let runtimeErr = null;
            runner(targetGroup, ThreeProxy, inputPhoto, (this.getSafeHelpers ? this.getSafeHelpers() : this.helpers), fakeDoc, fakeWin, fakeRaf, (e) => { runtimeErr = e; });
            if (runtimeErr && this.modelGroup.children.length === 0) {
                this.showErrorNotification('3D Runtime Error: ' + (runtimeErr.message || runtimeErr));
                return;
            }
        } catch (err) {
            console.error('[3D Studio Compilation Error]', err);
            this.showErrorNotification(`3D Code Syntax Error: ${err.message}`);
            return;
        }

        if (this.modelGroup.children.length === 0) {
            this.showErrorNotification('Notice: 3D model script executed, but no objects were added to the scene.');
        } else {
            this.clearErrorNotification();
        }

        // Apply automatic geometry healing: weld duplicate vertices, cap open tubes, compute smooth normals, double-side
        this.postProcessModelGeometries(this.modelGroup);

        // Center and fit model
        const box = new THREE.Box3().setFromObject(this.modelGroup);
        const size = box.getSize(new THREE.Vector3());
        const center = box.getCenter(new THREE.Vector3());
        this.modelGroup.position.sub(center);

        const maxDim = Math.max(size.x, size.y, size.z);
        if (maxDim > 0 && this.camera && this.controls) {
            const dist = maxDim * 2.2;
            this.camera.position.set(dist * 0.7, dist * 0.7, dist);
            this.controls.target.set(0, 0, 0);
            this.controls.update();
        }

        // Hide empty state
        const emptyState = document.getElementById('three-empty-state');
        if (emptyState) emptyState.style.display = 'none';

        this.updateOutliner();

        // Double-side all meshes and find primary mesh / textures
        let firstMesh = null;
        let hasAnyTexture = false;
        this.modelGroup.traverse(c => {
            if (c.isMesh) {
                if (!firstMesh) firstMesh = c;
                if (c.material) {
                    const mats = Array.isArray(c.material) ? c.material : [c.material];
                    mats.forEach(m => {
                        if (m && m.map) hasAnyTexture = true;
                        if (m && m.side === THREE.FrontSide) {
                            m.side = THREE.DoubleSide;
                        }
                    });
                }
            }
        });

        // Auto-apply chat photo texture if uploaded and model lacks textures
        if (!hasAnyTexture && inputPhoto && firstMesh && firstMesh.material) {
            console.log('[3D Studio] Auto-applying chat photo texture to primary mesh:', firstMesh.name || 'Body');
            const mat = Array.isArray(firstMesh.material) ? firstMesh.material[0] : firstMesh.material;
            const loader = new THREE.TextureLoader();
            loader.load(inputPhoto, (texture) => {
                texture.wrapS = THREE.RepeatWrapping;
                texture.wrapT = THREE.RepeatWrapping;
                texture.repeat.set(1, 1);
                texture.center.set(0.5, 0.5);
                mat.map = texture;
                mat.needsUpdate = true;
                if (this.selectedObject === firstMesh) {
                    this.updateInspectorUI(firstMesh);
                }
                if (typeof showNotification === 'function') {
                    showNotification('📷 Applied chat photo texture to model', 'success');
                }
            });
        }

        if (firstMesh) {
            this.selectObject(firstMesh);
        } else {
            this.updateInspectorUI(null);
        }
    },

    openWithCode(code) {
        openPreviewPanel();
        switchPreviewTab('tab-3d');
        this.loadModelCode(code);
    },

    loadDemoModel() {
        const demoCode = `
            function createModel(scene, THREE) {
                // Sci-Fi Energy Crate with Glowing Core
                const root = new THREE.Group();
                root.name = 'SciFiCrate';

                // Outer Armor Frame
                const frameGeom = new THREE.BoxGeometry(2, 2, 2);
                const frameMat = new THREE.MeshStandardMaterial({
                    color: 0x1e293b,
                    metalness: 0.85,
                    roughness: 0.25
                });
                const frame = new THREE.Mesh(frameGeom, frameMat);
                frame.name = 'OuterFrame';
                frame.castShadow = true;
                frame.receiveShadow = true;
                root.add(frame);

                // Glowing Reactor Core
                const coreGeom = new THREE.SphereGeometry(0.7, 32, 32);
                const coreMat = new THREE.MeshStandardMaterial({
                    color: 0x38bdf8,
                    emissive: 0x0284c7,
                    emissiveIntensity: 0.9,
                    metalness: 0.1,
                    roughness: 0.1,
                    transparent: true,
                    opacity: 0.92
                });
                const core = new THREE.Mesh(coreGeom, coreMat);
                core.name = 'PlasmaCore';
                root.add(core);

                // Corner Bevel Accents
                const cornerGeom = new THREE.BoxGeometry(0.4, 0.4, 0.4);
                const cornerMat = new THREE.MeshStandardMaterial({
                    color: 0xf59e0b,
                    metalness: 0.9,
                    roughness: 0.2
                });
                const offsets = [-1, 1];
                offsets.forEach(x => {
                    offsets.forEach(y => {
                        offsets.forEach(z => {
                            const corner = new THREE.Mesh(cornerGeom, cornerMat);
                            corner.position.set(x, y, z);
                            corner.name = \`Corner_\${x}_\${y}_\${z}\`;
                            root.add(corner);
                        });
                    });
                });

                scene.add(root);
            }
        `;
        this.loadModelCode(demoCode);
    },

    exportGLTF() {
        if (!this.modelGroup || typeof THREE.GLTFExporter === 'undefined') {
            alert('GLTFExporter is not available or scene is empty.');
            return;
        }
        const exporter = new THREE.GLTFExporter();
        exporter.parse(this.modelGroup, (gltf) => {
            const blob = new Blob([gltf], { type: 'application/octet-stream' });
            const link = document.createElement('a');
            link.href = URL.createObjectURL(blob);
            link.download = 'model_3d.glb';
            link.click();
            URL.revokeObjectURL(link.href);
        }, { binary: true });
    },

    exportOBJ() {
        if (!this.modelGroup || typeof THREE.OBJExporter === 'undefined') {
            alert('OBJExporter is not available or scene is empty.');
            return;
        }
        const exporter = new THREE.OBJExporter();
        const result = exporter.parse(this.modelGroup);
        const blob = new Blob([result], { type: 'text/plain' });
        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.download = 'model_3d.obj';
        link.click();
        URL.revokeObjectURL(link.href);
    }
};

// ════════════════════════════════════════════════════════════════════════════════
//  Voice Recognition & Text-To-Speech (Web Speech API)
// ════════════════════════════════════════════════════════════════════════════════

let voiceSettings = {
    lang: localStorage.getItem('moecher_voice_lang') || 'auto',
    autoSend: localStorage.getItem('moecher_voice_auto_send') === 'true',
    silenceDelay: parseFloat(localStorage.getItem('moecher_voice_silence_delay') || '2.0'),
    autoRead: localStorage.getItem('moecher_voice_auto_read') === 'true',
    streamingTts: localStorage.getItem('moecher_voice_streaming_tts') !== 'false',
    disableThinkingForVoice: localStorage.getItem('moecher_voice_disable_thinking') !== 'false',
    ttsVoice: localStorage.getItem('moecher_tts_voice') || 'default',
    ttsRate: parseFloat(localStorage.getItem('moecher_tts_rate') || '1.0')
};

let speechRecognitionInstance = null;
let isVoiceRecording = false;
let isCurrentInputFromVoice = false;
let preSpeechInputValue = '';
let speechFinalTranscript = '';
let speechSilenceTimer = null;
let speechCountdownInterval = null;
let currentPlayingUtterance = null;
let currentPlayingMessageDiv = null;

function isSpeechRecognitionSupported() {
    return typeof window !== 'undefined' && ('SpeechRecognition' in window || 'webkitSpeechRecognition' in window);
}

function getSpeechRecognitionClass() {
    if (typeof window === 'undefined') return null;
    return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

function initVoiceRecognitionUI() {
    const micBtn = document.getElementById('mic-btn');
    const langSelect = document.getElementById('voice-lang-select');
    const autoSendCheck = document.getElementById('voice-auto-send');
    const autoReadCheck = document.getElementById('voice-auto-read');
    const silenceSlider = document.getElementById('voice-silence-delay-slider');
    const silenceVal = document.getElementById('voice-silence-delay-val');
    const streamingCheck = document.getElementById('voice-streaming-tts');
    const disableThinkingCheck = document.getElementById('voice-disable-thinking');
    const rateSlider = document.getElementById('tts-rate-slider');
    const rateVal = document.getElementById('tts-rate-val');

    if (langSelect) langSelect.value = voiceSettings.lang;
    if (autoSendCheck) autoSendCheck.checked = voiceSettings.autoSend;
    if (autoReadCheck) autoReadCheck.checked = voiceSettings.autoRead;
    if (silenceSlider) silenceSlider.value = voiceSettings.silenceDelay;
    if (silenceVal) silenceVal.textContent = `${voiceSettings.silenceDelay.toFixed(2).replace(/\.?0+$/, '')}s`;
    if (streamingCheck) streamingCheck.checked = voiceSettings.streamingTts !== false;
    if (disableThinkingCheck) disableThinkingCheck.checked = voiceSettings.disableThinkingForVoice !== false;
    if (rateSlider) rateSlider.value = voiceSettings.ttsRate;
    if (rateVal) rateVal.textContent = `${voiceSettings.ttsRate.toFixed(1)}x`;

    updateVoiceModeButtonUI();

    if (!isSpeechRecognitionSupported()) {
        if (micBtn) {
            micBtn.title = "Voice recognition not supported in this browser (Use Chrome, Edge, or Safari)";
            micBtn.style.opacity = '0.5';
        }
    }

    initTtsVoices();
}

function updateVoiceModeButtonUI() {
    const voiceModeBtn = document.getElementById('voice-mode-btn');
    const voiceModeIcon = document.getElementById('voice-mode-icon');
    if (!voiceModeBtn || !voiceModeIcon) return;

    if (voiceSettings.autoRead) {
        voiceModeBtn.classList.add('active');
        voiceModeIcon.textContent = 'volume_up';
        voiceModeBtn.title = 'Voice Mode ON (Model responses are read aloud while streaming)';
    } else {
        voiceModeBtn.classList.remove('active');
        voiceModeIcon.textContent = 'volume_off';
        voiceModeBtn.title = 'Voice Mode OFF (Click to enable auto read-aloud)';
    }
}

function toggleVoiceMode() {
    voiceSettings.autoRead = !voiceSettings.autoRead;
    localStorage.setItem('moecher_voice_auto_read', voiceSettings.autoRead);
    const autoReadCheck = document.getElementById('voice-auto-read');
    if (autoReadCheck) autoReadCheck.checked = voiceSettings.autoRead;
    updateVoiceModeButtonUI();
    showToast(voiceSettings.autoRead ? "Voice Mode enabled: Responses will stream aloud in real-time." : "Voice Mode disabled.");
    if (!voiceSettings.autoRead) {
        stopTtsAudio();
    }
}

function onVoiceLanguageChange(val) {
    voiceSettings.lang = val;
    localStorage.setItem('moecher_voice_lang', val);
    if (isVoiceRecording && speechRecognitionInstance) {
        stopVoiceRecognition();
        setTimeout(startVoiceRecognition, 200);
    }
}

function onVoiceAutoSendChange(checked) {
    voiceSettings.autoSend = checked;
    localStorage.setItem('moecher_voice_auto_send', checked);
}

function onVoiceSilenceDelayChange(val) {
    voiceSettings.silenceDelay = parseFloat(val) || 2.0;
    localStorage.setItem('moecher_voice_silence_delay', voiceSettings.silenceDelay);
    const delayVal = document.getElementById('voice-silence-delay-val');
    if (delayVal) delayVal.textContent = `${voiceSettings.silenceDelay.toFixed(2).replace(/\.?0+$/, '')}s`;
}

function onVoiceAutoReadChange(checked) {
    voiceSettings.autoRead = checked;
    localStorage.setItem('moecher_voice_auto_read', checked);
    updateVoiceModeButtonUI();
}

function onVoiceStreamingTtsChange(checked) {
    voiceSettings.streamingTts = checked;
    localStorage.setItem('moecher_voice_streaming_tts', checked);
    showToast(checked ? "Low-Latency Streaming TTS enabled (speaks while generating)." : "Streaming speech disabled (speaks at end).");
}

function onVoiceDisableThinkingChange(checked) {
    voiceSettings.disableThinkingForVoice = checked;
    localStorage.setItem('moecher_voice_disable_thinking', checked);
    showToast(checked ? "Fast Voice Mode: Thinking disabled on the fly for voice prompts." : "Thinking enabled for voice prompts.");
}

function onTtsVoiceChange(val) {
    voiceSettings.ttsVoice = val;
    localStorage.setItem('moecher_tts_voice', val);
}

function onTtsRateChange(val) {
    voiceSettings.ttsRate = parseFloat(val) || 1.0;
    localStorage.setItem('moecher_tts_rate', voiceSettings.ttsRate);
    const rateVal = document.getElementById('tts-rate-val');
    if (rateVal) rateVal.textContent = `${voiceSettings.ttsRate.toFixed(1)}x`;
}

function toggleVoiceRecognition() {
    if (isVoiceRecording) {
        stopVoiceRecognition();
    } else {
        startVoiceRecognition();
    }
}

async function startVoiceRecognition() {
    if (isGenerating) return;
    const SpeechClass = getSpeechRecognitionClass();
    if (!SpeechClass) {
        showToast("Voice recognition is not supported in this browser. Please use Chrome, Edge, or Safari.", "error", 5000);
        return;
    }

    // Stop any ongoing speech playback so microphone doesn't pick it up
    stopTtsAudio();

    // Check secure context
    if (typeof window !== 'undefined' && window.isSecureContext === false) {
        showToast("Microphone dictation requires a secure origin (http://localhost or https://).", "error", 6000);
        return;
    }

    // Check for connected audio input devices first if enumerateDevices is available
    if (navigator.mediaDevices && navigator.mediaDevices.enumerateDevices) {
        try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const audioInputs = devices.filter(d => d.kind === 'audioinput');
            if (devices.length > 0 && audioInputs.length === 0) {
                showToast("No microphone detected on this computer. Please connect a microphone, AirPods, or headset.", "error", 7000);
                return;
            }
        } catch (e) {
            // Proceed to getUserMedia check
        }
    }

    // Explicitly prompt for mic permission via getUserMedia if available
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            stream.getTracks().forEach(track => track.stop());
        } catch (permErr) {
            console.warn("getUserMedia permission error:", permErr);
            if (permErr.name === 'NotFoundError' || permErr.name === 'DevicesNotFoundError') {
                showToast("No microphone detected on this computer. Please connect a microphone, AirPods, or headset.", "error", 7000);
                return;
            }
            if (permErr.name === 'NotAllowedError' || permErr.name === 'PermissionDeniedError') {
                showToast("Microphone permission blocked. Click the lock/tune icon in the browser address bar to allow microphone access.", "warn", 6000);
                return;
            }
            showToast("Microphone access error: " + (permErr.message || permErr.name), "error", 6000);
            return;
        }
    }

    try {
        if (speechRecognitionInstance) {
            try { speechRecognitionInstance.abort(); } catch (e) {}
        }

        speechRecognitionInstance = new SpeechClass();
        speechRecognitionInstance.continuous = true;
        speechRecognitionInstance.interimResults = true;
        speechRecognitionInstance.maxAlternatives = 1;

        if (voiceSettings.lang && voiceSettings.lang !== 'auto') {
            speechRecognitionInstance.lang = voiceSettings.lang;
        } else {
            speechRecognitionInstance.lang = navigator.language || 'en-US';
        }

        preSpeechInputValue = chatInput.value;
        speechFinalTranscript = '';

        speechRecognitionInstance.onstart = () => {
            isVoiceRecording = true;
            updateVoiceRecordingUI(true);
        };

        speechRecognitionInstance.onresult = (event) => {
            if (!isVoiceRecording || isGenerating) return;
            let interimTranscript = '';
            for (let i = event.resultIndex; i < event.results.length; ++i) {
                const transcript = event.results[i][0].transcript;
                if (event.results[i].isFinal) {
                    speechFinalTranscript += (speechFinalTranscript ? ' ' : '') + transcript.trim();
                } else {
                    interimTranscript += transcript;
                }
            }

            if (!isVoiceRecording || isGenerating) return;

            const currentSpoken = (speechFinalTranscript + (interimTranscript ? ' ' + interimTranscript : '')).trim();
            const prefix = preSpeechInputValue.trim();
            
            if (prefix && currentSpoken) {
                chatInput.value = prefix + ' ' + currentSpoken;
            } else {
                chatInput.value = currentSpoken || prefix;
            }
            if (currentSpoken) {
                isCurrentInputFromVoice = true;
            }

            chatInput.style.height = 'auto';
            chatInput.style.height = Math.min(chatInput.scrollHeight, 200) + 'px';
            sendBtn.disabled = chatInput.value.trim() === '';

            // Handle silence auto-send if enabled
            if (voiceSettings.autoSend && currentSpoken.length > 0) {
                if (speechSilenceTimer) clearTimeout(speechSilenceTimer);
                if (speechCountdownInterval) clearInterval(speechCountdownInterval);

                const countdownBadge = document.getElementById('voice-silence-countdown');
                const delayMs = Math.max(500, Math.round((voiceSettings.silenceDelay || 2.0) * 1000));
                const startTime = performance.now();

                if (countdownBadge) {
                    countdownBadge.textContent = `${(delayMs / 1000).toFixed(1)}s`;
                    countdownBadge.classList.remove('hidden');
                }

                speechCountdownInterval = setInterval(() => {
                    const elapsed = performance.now() - startTime;
                    const remaining = Math.max(0, (delayMs - elapsed) / 1000);
                    if (countdownBadge) {
                        countdownBadge.textContent = `${remaining.toFixed(1)}s`;
                    }
                    if (remaining <= 0) {
                        clearInterval(speechCountdownInterval);
                        speechCountdownInterval = null;
                    }
                }, 100);

                speechSilenceTimer = setTimeout(() => {
                    if (countdownBadge) countdownBadge.classList.add('hidden');
                    if (speechCountdownInterval) {
                        clearInterval(speechCountdownInterval);
                        speechCountdownInterval = null;
                    }
                    if (isVoiceRecording && chatInput.value.trim().length > 0) {
                        isCurrentInputFromVoice = true;
                        terminateVoiceRecognition();
                        sendMessage({ fromVoice: true });
                    }
                }, delayMs);
            }
        };

        speechRecognitionInstance.onerror = (event) => {
            console.warn("Speech recognition error:", event.error);
            if (event.error === 'not-allowed') {
                if (typeof window !== 'undefined' && window.isSecureContext === false) {
                    showToast("Microphone requires a secure origin (http://localhost or https://).", "error", 6000);
                } else {
                    showToast("Microphone access blocked. Click the lock/tune icon in the browser address bar to allow microphone access.", "warn", 6000);
                }
                stopVoiceRecognition();
            } else if (event.error === 'network') {
                showToast("Speech service network error. (Note: Chromium browsers require an internet connection for built-in speech recognition).", "warn", 6000);
                stopVoiceRecognition();
            } else if (event.error === 'audio-capture') {
                showToast("No microphone detected. Please check your system audio input device.", "error", 5000);
                stopVoiceRecognition();
            } else if (event.error === 'service-not-allowed') {
                showToast("Speech recognition service is disabled or blocked in your browser.", "error", 5000);
                stopVoiceRecognition();
            } else if (event.error === 'no-speech') {
                // Ignore silent intervals or brief pauses without spamming the user
            } else if (event.error === 'aborted') {
                // Handled gracefully when user or stop() cancels
            } else {
                showToast(`Speech error: ${event.error}`, "warn", 4000);
                stopVoiceRecognition();
            }
        };

        speechRecognitionInstance.onend = () => {
            if (isVoiceRecording) {
                isVoiceRecording = false;
                updateVoiceRecordingUI(false);
            }
        };

        speechRecognitionInstance.start();
    } catch (err) {
        console.error("Failed to start speech recognition:", err);
        isVoiceRecording = false;
        updateVoiceRecordingUI(false);
        showToast("Could not start microphone: " + (err.message || err), "error");
    }
}

function terminateVoiceRecognition() {
    isVoiceRecording = false;

    if (speechSilenceTimer) {
        clearTimeout(speechSilenceTimer);
        speechSilenceTimer = null;
    }
    if (speechCountdownInterval) {
        clearInterval(speechCountdownInterval);
        speechCountdownInterval = null;
    }
    const countdownBadge = document.getElementById('voice-silence-countdown');
    if (countdownBadge) countdownBadge.classList.add('hidden');

    if (speechRecognitionInstance) {
        const inst = speechRecognitionInstance;
        speechRecognitionInstance = null;
        inst.onresult = null;
        inst.onerror = null;
        inst.onend = null;
        inst.onstart = null;
        try {
            inst.abort();
        } catch (e) {}
    }

    speechFinalTranscript = '';
    preSpeechInputValue = '';
    updateVoiceRecordingUI(false);
}

function stopVoiceRecognition(sendNow = false) {
    if (speechSilenceTimer) {
        clearTimeout(speechSilenceTimer);
        speechSilenceTimer = null;
    }
    if (speechCountdownInterval) {
        clearInterval(speechCountdownInterval);
        speechCountdownInterval = null;
    }
    const countdownBadge = document.getElementById('voice-silence-countdown');
    if (countdownBadge) countdownBadge.classList.add('hidden');

    isVoiceRecording = false;
    updateVoiceRecordingUI(false);

    if (speechRecognitionInstance) {
        const inst = speechRecognitionInstance;
        inst.onresult = null;
        inst.onerror = null;
        inst.onend = null;
        inst.onstart = null;
        try {
            inst.abort();
        } catch (e) {}
        speechRecognitionInstance = null;
    }

    speechFinalTranscript = '';
    preSpeechInputValue = '';
    chatInput.focus();

    if (sendNow && chatInput.value.trim().length > 0) {
        isCurrentInputFromVoice = true;
        sendMessage({ fromVoice: true });
    }
}

function cancelVoiceRecognition() {
    isCurrentInputFromVoice = false;
    const restoreVal = preSpeechInputValue || '';
    terminateVoiceRecognition();
    chatInput.value = restoreVal;
    chatInput.style.height = 'auto';
    chatInput.style.height = Math.min(chatInput.scrollHeight, 200) + 'px';
    sendBtn.disabled = chatInput.value.trim() === '';
    updateVoiceRecordingUI(false);
    chatInput.focus();
}

function updateVoiceRecordingUI(recording) {
    const micBtn = document.getElementById('mic-btn');
    const micIcon = document.getElementById('mic-icon');
    const indicator = document.getElementById('voice-indicator');

    if (recording) {
        if (micBtn) {
            micBtn.classList.add('recording');
            micBtn.title = "Listening... (Click to stop)";
        }
        if (micIcon) micIcon.textContent = 'mic';
        if (indicator) indicator.classList.remove('hidden');
    } else {
        if (micBtn) {
            micBtn.classList.remove('recording');
            micBtn.title = "Voice input / Dictation (Click to talk)";
        }
        if (micIcon) micIcon.textContent = 'mic';
        if (indicator) indicator.classList.add('hidden');
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Text-To-Speech (TTS) Engine
// ─────────────────────────────────────────────────────────────────────────────

function cleanTextForSpeech(raw) {
    if (!raw) return '';
    let text = raw;

    // Never speak thinking blocks or unclosed think tags
    text = text.replace(/<think>[\s\S]*?(?:<\/think>|$)/gi, '');

    // Never speak tool activity markup
    text = text.replace(/<div class="tool-activity-block[\s\S]*?<\/div>/gi, '');
    
    // Never speak raw tool calls, DSML, or JSON tool signatures
    text = stripToolCallsFromText(text);

    // Strip inline Minnie expression tags ([[minnie:...]], [minnie:...], <minnie:...>)
    text = text.replace(/\[\[?\s*minnie\s*:\s*[a-zA-Z_-]+\s*\]?\]/gi, ' ');
    text = text.replace(/<\s*minnie\s*:\s*[a-zA-Z_-]+\s*\/?>/gi, ' ');

    // Replace full code blocks with a brief spoken placeholder
    text = text.replace(/```[\s\S]*?```/g, ' [code snippet omitted] ');
    text = text.replace(/```[\s\S]*$/g, '');
    
    // Remove inline code ticks
    text = text.replace(/`([^`]+)`/g, '$1');
    
    // Remove HTML tags
    text = text.replace(/<\/?[^>]+(>|$)/g, ' ');
    
    // Clean markdown links [label](url) -> label
    text = text.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1');
    
    // Remove markdown headers, bold, italics, quotes
    text = text.replace(/#{1,6}\s+/g, '');
    text = text.replace(/[*_]{1,3}([^*_]+)[*_]{1,3}/g, '$1');
    text = text.replace(/^\s*>\s*/gm, '');
    text = text.replace(/^[-*+]\s+/gm, '');
    
    // Clean URLs
    text = text.replace(/https?:\/\/\S+/gi, 'web link');
    
    // Collapse excess whitespace
    text = text.replace(/\s+/g, ' ').trim();
    
    // Truncate if gigantic to avoid endless speaking
    if (text.length > 2500) {
        text = text.slice(0, 2500) + '... and more details in the message.';
    }
    
    return text;
}

function initTtsVoices() {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;

    const select = document.getElementById('tts-voice-select');
    if (!select) return;

    function populate() {
        const voices = window.speechSynthesis.getVoices();
        if (!voices || voices.length === 0) return;

        select.innerHTML = '<option value="default">Default System Voice</option>';
        voices.forEach(voice => {
            const opt = document.createElement('option');
            opt.value = voice.voiceURI;
            opt.textContent = `${voice.name} (${voice.lang})${voice.default ? ' — Default' : ''}`;
            if (voice.voiceURI === voiceSettings.ttsVoice) {
                opt.selected = true;
            }
            select.appendChild(opt);
        });
    }

    populate();
    if (window.speechSynthesis.onvoiceschanged !== undefined) {
        window.speechSynthesis.onvoiceschanged = populate;
    }
}

function stopTtsAudio() {
    streamingTtsQueue = [];
    isStreamingTtsPlaying = false;
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
    }
    currentPlayingUtterance = null;
    const voiceModeBtn = document.getElementById('voice-mode-btn');
    if (voiceModeBtn) voiceModeBtn.classList.remove('speaking');

    if (currentPlayingMessageDiv) {
        const playBtn = currentPlayingMessageDiv.querySelector('.read-aloud-btn');
        if (playBtn) {
            playBtn.classList.remove('playing');
            const icon = playBtn.querySelector('.material-symbols-outlined');
            if (icon) icon.textContent = 'volume_up';
        }
        currentPlayingMessageDiv = null;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Real-Time Streaming Text-To-Speech (TTS) Engine
// ─────────────────────────────────────────────────────────────────────────────

let streamingTtsState = {
    processedCursor: 0,
    targetDiv: null,
    isGenerationDone: false
};

let streamingTtsQueue = [];
let isStreamingTtsPlaying = false;

function resetStreamingTtsSession(targetDiv) {
    stopTtsAudio();
    streamingTtsState = {
        processedCursor: 0,
        targetDiv: targetDiv,
        isGenerationDone: false
    };
    streamingTtsQueue = [];
    isStreamingTtsPlaying = false;
}

function findSentenceCut(text) {
    // 1. Primary sentence terminators: . ! ? followed by space, newline, or paragraph break
    const primaryRegex = /([.!?]+(?:\s+|\n+)|(?:\n\s*\n)|(?::\s*\n+))/;
    const match = primaryRegex.exec(text);
    if (match && match.index !== undefined) {
        return match.index + match[0].length;
    }

    // 2. Secondary break: if buffer is getting long (> 90 chars), break cleanly at comma, semicolon, or dash
    if (text.length > 90) {
        const secondaryRegex = /([,;—]\s+|\n+)/;
        const secMatch = secondaryRegex.exec(text);
        if (secMatch && secMatch.index >= 35) {
            return secMatch.index + secMatch[0].length;
        }
    }

    return -1;
}

function processStreamingTtsChunk(currentFullText, assistantMsgDiv) {
    if (!voiceSettings.autoRead || !voiceSettings.streamingTts) return;
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;

    // Never process or speak while inside an open think block
    if (currentFullText.lastIndexOf('<think>') > currentFullText.lastIndexOf('</think>')) {
        return;
    }

    // Check if currently inside an open code block (odd number of ```)
    const tripleTicks = (currentFullText.match(/```/g) || []).length;
    const isInsideCodeBlock = (tripleTicks % 2 === 1);

    while (true) {
        const textFromCursor = currentFullText.slice(streamingTtsState.processedCursor);
        if (!textFromCursor || textFromCursor.length === 0) break;

        // If inside code block, wait until the code block is closed
        if (isInsideCodeBlock) {
            break;
        }

        const cutLength = findSentenceCut(textFromCursor);
        if (cutLength <= 0) {
            break; // No complete sentence boundary yet, wait for more incoming tokens
        }

        const rawSentence = textFromCursor.slice(0, cutLength);
        streamingTtsState.processedCursor += cutLength;

        const cleaned = cleanTextForSpeech(rawSentence);
        if (cleaned && cleaned.trim().length > 0 && /[a-zA-Z0-9\u00C0-\u024F\u4e00-\u9fa5]/.test(cleaned)) {
            enqueueStreamingTts(cleaned.trim(), assistantMsgDiv);
        }
    }
}

function flushStreamingTts(finalFullText, assistantMsgDiv) {
    if (!voiceSettings.autoRead) return;
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;

    if (!voiceSettings.streamingTts) {
        // Fallback to reading entire message
        speakAssistantMessage(finalFullText, assistantMsgDiv);
        return;
    }

    streamingTtsState.isGenerationDone = true;

    // Grab any remaining tail text after the last sentence cut
    const remaining = finalFullText.slice(streamingTtsState.processedCursor);
    if (remaining && remaining.trim().length > 0) {
        const cleaned = cleanTextForSpeech(remaining);
        if (cleaned && cleaned.trim().length > 0 && /[a-zA-Z0-9\u00C0-\u024F\u4e00-\u9fa5]/.test(cleaned)) {
            enqueueStreamingTts(cleaned.trim(), assistantMsgDiv);
        }
    }
    streamingTtsState.processedCursor = finalFullText.length;
}

function enqueueStreamingTts(textChunk, assistantMsgDiv) {
    streamingTtsQueue.push({ text: textChunk, msgDiv: assistantMsgDiv });
    if (!isStreamingTtsPlaying) {
        playNextStreamingChunk();
    }
}

function playNextStreamingChunk() {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;

    if (streamingTtsQueue.length === 0) {
        isStreamingTtsPlaying = false;
        const voiceModeBtn = document.getElementById('voice-mode-btn');
        if (voiceModeBtn) voiceModeBtn.classList.remove('speaking');
        if (currentPlayingMessageDiv) {
            const playBtn = currentPlayingMessageDiv.querySelector('.read-aloud-btn');
            if (playBtn) {
                playBtn.classList.remove('playing');
                const icon = playBtn.querySelector('.material-symbols-outlined');
                if (icon) icon.textContent = 'volume_up';
            }
            currentPlayingMessageDiv = null;
        }
        return;
    }

    isStreamingTtsPlaying = true;
    const item = streamingTtsQueue.shift();

    const utterance = new SpeechSynthesisUtterance(item.text);
    utterance.rate = voiceSettings.ttsRate || 1.0;

    // Pick voice if selected
    if (voiceSettings.ttsVoice && voiceSettings.ttsVoice !== 'default') {
        const voices = window.speechSynthesis.getVoices();
        const matched = voices.find(v => v.voiceURI === voiceSettings.ttsVoice);
        if (matched) utterance.voice = matched;
    } else if (voiceSettings.lang && voiceSettings.lang !== 'auto') {
        utterance.lang = voiceSettings.lang;
    }

    const voiceModeBtn = document.getElementById('voice-mode-btn');
    if (voiceModeBtn) voiceModeBtn.classList.add('speaking');

    if (item.msgDiv) {
        currentPlayingMessageDiv = item.msgDiv;
        const playBtn = item.msgDiv.querySelector('.read-aloud-btn');
        if (playBtn) {
            playBtn.classList.add('playing');
            const icon = playBtn.querySelector('.material-symbols-outlined');
            if (icon) icon.textContent = 'pause';
        }
    }

    utterance.onend = () => {
        playNextStreamingChunk();
    };

    utterance.onerror = (e) => {
        console.warn("Streaming TTS error on utterance:", e);
        playNextStreamingChunk();
    };

    currentPlayingUtterance = utterance;
    window.speechSynthesis.speak(utterance);
}

function speakAssistantMessage(rawText, messageElement = null) {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
        showToast("Text-to-speech is not supported in this browser.");
        return;
    }

    stopTtsAudio();

    const spokenText = cleanTextForSpeech(rawText);
    if (!spokenText) return;

    const utterance = new SpeechSynthesisUtterance(spokenText);
    utterance.rate = voiceSettings.ttsRate || 1.0;

    // Pick voice if selected
    if (voiceSettings.ttsVoice && voiceSettings.ttsVoice !== 'default') {
        const voices = window.speechSynthesis.getVoices();
        const matched = voices.find(v => v.voiceURI === voiceSettings.ttsVoice);
        if (matched) utterance.voice = matched;
    } else if (voiceSettings.lang && voiceSettings.lang !== 'auto') {
        utterance.lang = voiceSettings.lang;
    }

    const voiceModeBtn = document.getElementById('voice-mode-btn');
    let btnIcon = null;
    let playBtn = null;

    if (messageElement) {
        currentPlayingMessageDiv = messageElement;
        playBtn = messageElement.querySelector('.read-aloud-btn');
        if (playBtn) {
            playBtn.classList.add('playing');
            btnIcon = playBtn.querySelector('.material-symbols-outlined');
            if (btnIcon) btnIcon.textContent = 'pause';
        }
    }

    utterance.onstart = () => {
        if (voiceModeBtn) voiceModeBtn.classList.add('speaking');
    };

    utterance.onend = () => {
        stopTtsAudio();
    };

    utterance.onerror = (e) => {
        console.warn("TTS error:", e);
        stopTtsAudio();
    };

    currentPlayingUtterance = utterance;
    window.speechSynthesis.speak(utterance);
}

function toggleReadAloudMessage(btn) {
    const msgDiv = btn.closest('.message.assistant');
    if (!msgDiv) return;

    // If this message is already playing, toggle stop
    if (currentPlayingMessageDiv === msgDiv) {
        stopTtsAudio();
        return;
    }

    const contentEl = msgDiv.querySelector('.final-response-container') || msgDiv.querySelector('.msg-content');
    let textToSpeak = '';
    if (contentEl) {
        const clone = contentEl.cloneNode(true);
        clone.querySelectorAll('.minnie-inline-expr').forEach(el => el.remove());
        textToSpeak = clone.innerText;
    }
    if (textToSpeak) {
        speakAssistantMessage(textToSpeak, msgDiv);
    }
}

function copyMessageText(btn) {
    const msgDiv = btn.closest('.message');
    if (!msgDiv) return;
    const contentEl = msgDiv.querySelector('.msg-content');
    if (!contentEl) return;

    // Get plain text of the final response, omitting timeline traces, badges, inline Minnie SVGs, and footer actions
    const clone = contentEl.cloneNode(true);
    clone.querySelectorAll('.msg-footer-actions, .agentic-process-timeline, .session-resume-banner, .backend-provenance-badge, .minnie-inline-expr').forEach(el => el.remove());
    const text = clone.innerText.trim();

    if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(() => {
            btn.classList.add('copied');
            const origHtml = btn.innerHTML;
            btn.innerHTML = `<span class="material-symbols-outlined">done</span> Copied!`;
            setTimeout(() => {
                btn.classList.remove('copied');
                btn.innerHTML = origHtml;
            }, 1800);
        });
    }
}

function attachAssistantMessageActions(assistantMsgDiv, rawContent, inferenceMeta = null) {
    if (!assistantMsgDiv) return;
    const contentWrapper = assistantMsgDiv.querySelector('.msg-content');
    if (!contentWrapper) return;

    // Avoid duplicate actions bar
    if (contentWrapper.querySelector('.msg-footer-actions')) return;

    const meta = inferenceMeta || {
        backend: (currentLlmProvider && currentLlmProvider !== 'local') ? `Hybrid Cloud (${currentLlmProvider})` : 'Local GPU',
        isCloud: !!(currentLlmProvider && currentLlmProvider !== 'local'),
        provider: currentLlmProvider || 'local',
        modelName: currentModelName || currentModelId || 'Local Model',
        mode: (typeof currentOperationalMode !== 'undefined' && currentOperationalMode === 'agentic') ? 'Agentic' : 'Chat'
    };

    const hasTps = typeof meta.decodeTps === 'number' && meta.decodeTps > 0;
    const tpsBtnLabel = hasTps
        ? `${meta.decodeTps.toFixed(1)} tok/s`
        : (typeof meta.elapsedSec === 'number' && meta.elapsedSec > 0 ? `${formatElapsedDuration(meta.elapsedSec)}` : 'Details');

    const footerWrap = document.createElement('div');
    footerWrap.className = 'msg-footer-wrap';

    const footer = document.createElement('div');
    footer.className = 'msg-footer-actions';
    footer.innerHTML = `
        <button type="button" class="msg-action-btn read-aloud-btn" onclick="toggleReadAloudMessage(this)" title="Read message aloud (Text-to-Speech)">
            <span class="material-symbols-outlined">volume_up</span>
            <span>Read</span>
        </button>
        <button type="button" class="msg-action-btn copy-msg-btn" onclick="copyMessageText(this)" title="Copy message text">
            <span class="material-symbols-outlined">content_copy</span>
            <span>Copy</span>
        </button>
        <span class="msg-footer-sep">&middot;</span>
        <button type="button" class="msg-tps-toggle-btn" title="Show inference backend, model &amp; parameters">
            <span>${escapeHtml(tpsBtnLabel)}</span>
            <svg class="msg-tps-chevron" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"></polyline></svg>
        </button>
    `;

    const infoPanel = document.createElement('div');
    infoPanel.className = 'msg-inference-panel';
    infoPanel.style.display = 'none';

    const rows = [];
    rows.push(['Execution', meta.backend || (meta.isCloud ? 'Hybrid Cloud' : 'Local GPU')]);
    if (meta.modelName) {
        rows.push(['Model', meta.modelId && meta.modelId !== meta.modelName ? `${meta.modelName} (${meta.modelId})` : meta.modelName]);
    }
    const perfParts = [];
    if (hasTps) perfParts.push(`${meta.decodeTps.toFixed(1)} tok/s decode`);
    if (typeof meta.prefillTps === 'number' && meta.prefillTps > 0) perfParts.push(`${meta.prefillTps.toFixed(1)} tok/s prefill`);
    if (typeof meta.ttftSec === 'number' && meta.ttftSec > 0) perfParts.push(`TTFT ${meta.ttftSec.toFixed(2)}s`);
    if (typeof meta.elapsedSec === 'number' && meta.elapsedSec > 0) perfParts.push(`Total ${formatElapsedDuration(meta.elapsedSec)}`);
    if (perfParts.length > 0) rows.push(['Performance', perfParts.join(' · ')]);

    if (typeof meta.promptTokens === 'number' && meta.promptTokens > 0) {
        const kvDetail = (typeof meta.cachedTokens === 'number' && meta.cachedTokens > 0)
            ? ` (${meta.cachedTokens.toLocaleString()} KV cached, ${(meta.evaluatedTokens || 0).toLocaleString()} evaluated)`
            : '';
        const outDetail = (typeof meta.completionTokens === 'number' && meta.completionTokens > 0)
            ? ` · Output ${meta.completionTokens.toLocaleString()} tok`
            : '';
        rows.push(['Tokens', `Prompt ${meta.promptTokens.toLocaleString()} tok${kvDetail}${outDetail}`]);
    }

    const paramParts = [];
    if (meta.mode) paramParts.push(`Mode: ${meta.mode}`);
    if (meta.thinking !== undefined) paramParts.push(`Thinking: ${meta.thinking}`);
    if (meta.temperature !== undefined) paramParts.push(`Temp: ${meta.temperature}`);
    if (meta.repPenalty !== undefined) paramParts.push(`Rep penalty: ${Number(meta.repPenalty).toFixed(2)}`);
    if (meta.maxTokens !== undefined) paramParts.push(`Max tokens: ${(typeof meta.maxTokens === 'number' && meta.maxTokens > 0) ? meta.maxTokens.toLocaleString() : (Number(meta.maxTokens) > 0 ? Number(meta.maxTokens).toLocaleString() : 'Auto')}`);
    if (meta.cpuExperts !== undefined) paramParts.push(`CPU experts: ${meta.cpuExperts}`);
    if (meta.speculative !== undefined) paramParts.push(`Speculative: ${meta.speculative}`);
    if (meta.antiLoop !== undefined) paramParts.push(`Anti-loop: ${meta.antiLoop}`);
    if (typeof meta.toolCalls === 'number' && meta.toolCalls > 0) paramParts.push(`Tool calls: ${meta.toolCalls}`);
    if (paramParts.length > 0) rows.push(['Parameters', paramParts.join(' · ')]);

    infoPanel.innerHTML = rows.map(([k, v]) => `
        <div class="msg-inf-row">
            <span class="msg-inf-key">${escapeHtml(k)}</span>
            <span class="msg-inf-val">${escapeHtml(String(v))}</span>
        </div>
    `).join('');

    const toggleBtn = footer.querySelector('.msg-tps-toggle-btn');
    if (toggleBtn) {
        toggleBtn.addEventListener('click', () => {
            const openNow = infoPanel.style.display === 'none';
            infoPanel.style.display = openNow ? 'grid' : 'none';
            toggleBtn.classList.toggle('open', openNow);
        });
    }

    footerWrap.appendChild(footer);
    footerWrap.appendChild(infoPanel);
    contentWrapper.appendChild(footerWrap);
}

// Run initialization on DOM load
document.addEventListener('DOMContentLoaded', () => {
    initProxyServiceWorker();
    initPreviewPanel();
    initExpertProfileUI();
    initAgenticSettingsUI();
    loadSpeculativeSettings();
    loadZdbSettings();
    initSystemPromptSync();
    initModelSelector();
    initMCPUI();
    setupVisionDragAndDrop();
    ThreeStudio.init();
    initVoiceRecognitionUI();
    fetchSessionsList();
});

