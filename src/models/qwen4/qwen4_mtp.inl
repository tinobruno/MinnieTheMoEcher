// ============================================================================
//  Qwen4 Family Native NextN Multi-Token Prediction (MTP) Speculative Engine
// ============================================================================
//  Included inside `MoecherEngine` by `src/models/qwen4/model_qwen4_family.inl`.
//
//  Exact NextN MTP State Invariant at decode step `position = P` with `next_token = t_P`:
//    1. Trunk (layers 0 .. num_layers - 1) holds recurrent/KV state for positions [0 .. P - 1].
//    2. `st.d_mtp_R_last` holds trunk pre-mixer 4-stream state `R_trunk[P - 1]`.
//    3. MTP layer (`st.layers[num_layers]`) holds QSA KV & sparse indexer state for positions [0 .. P - 2].
//
//  Speculative `mtp_k = 1` Cycle (RULES.md Rule #5 default for <=18GB GPUs):
//    Step A (Draft): Run MTP at `pos = P - 1` with `(h = R_trunk[P - 1], tok = t_P)` -> predicts `draft_tok`.
//                    MTP KV cache now holds [0 .. P - 1] (already valid regardless of accept/reject!).
//    Step B (Verify): Run 40-layer Trunk batched `M = 2` on `[t_P, draft_tok]` at `pos = [P, P + 1]`,
//                     saving `m = 0` recurrent snapshots (`conv_after_m0`, `ssm_after_m0`, `ple_after_m0`, `tail_after_m0`)
//                     directly from registers with zero extra kernel launches.
//      * Accepted (`ver_tok == draft_tok`):
//          - Trunk state at [0 .. P + 1] is already committed!
//          - Advance MTP KV cache at `pos = P` with `(h = R_trunk[P], tok = draft_tok)` (no `lm_head`).
//          - Set `d_mtp_R_last = R_trunk[P + 1]`, advance `position += 2`, emit `draft_tok` + `bonus_tok`!
//      * Rejected (`ver_tok != draft_tok`):
//          - Async D2D restore of Trunk `m = 0` recurrent snapshots (~63 MiB, <0.1 ms) -> Trunk holds [0 .. P].
//          - MTP KV cache already holds [0 .. P - 1] -> zero MTP rollback needed!
//          - Set `d_mtp_R_last = R_trunk[P]`, advance `position += 1`, emit `ver_tok`!
// ============================================================================

void advance_mtp_kv_qwen4_family(
    const float* d_R_trunk_batch,
    const int32_t* next_tokens_host,
    int pos_start,
    int M,
    const int32_t* d_mrope_pos = nullptr)
{
    if (!qwen4_family_state_ || !qwen4_family_state_->loaded || M <= 0) return;
    auto& st = *qwen4_family_state_;
    if (!st.has_mtp || (int)st.layers.size() <= st.qcfg.num_layers) return;

    const int mtp_l = st.qcfg.num_layers;
    auto& lw = st.layers[mtp_l];
    const int dev = lw.device_id;
    if (st.num_gpus > 1 && active_pp_dev_ != dev) set_active_pp_device(dev);
    moecher::qwen4::qf4_bind_workspace_cuda(dev, cublas_handle_, st.d_bf16_ws_dev[dev], st.bf16_ws_bytes);

    int rem = M;
    int off = 0;
    while (rem > 0) {
        const int mc = std::min(rem, Qwen4FamilyRuntimeState::MAX_PREFILL_CHUNK);
        // Stage next_tokens_host[off .. off + mc - 1] embedding rows to device
        for (int m = 0; m < mc; ++m) {
            int tok = next_tokens_host[off + m];
            if (tok < 0 || tok >= st.qcfg.vocab_size) tok = 0;
            std::memcpy(
                st.h_embd_stage + (size_t)m * st.token_embd_row_bytes,
                st.h_token_embd + (size_t)tok * st.token_embd_row_bytes,
                st.token_embd_row_bytes);
        }
        CUDA_CHECK(cudaMemcpyAsync(
            st.d_embd_stage_dev[dev],
            st.h_embd_stage,
            (size_t)mc * st.token_embd_row_bytes,
            cudaMemcpyHostToDevice,
            main_stream_));

        // Fuse R_trunk[m] + embed(tok[m+1]) -> d_mtp_R_work
        moecher::qwen4::qf4_mtp_eh_proj_cuda(
            st.dims,
            d_R_trunk_batch + (size_t)off * st.dims.hc_total(),
            (const float*)st.d_mtp_pre_norm_emb,
            st.token_embd_type,
            st.d_embd_stage_dev[dev],
            mc,
            (const float*)st.d_mtp_pre_norm_hid,
            st.d_mtp_fc_emb, st.mtp_fc_emb_type,
            st.d_mtp_fc_hid, st.mtp_fc_hid_type,
            st.d_mtp_R_work,
            st.d_scratch_dev[dev],
            st.d_q8_scratch_dev[dev],
            st.qcfg.rms_norm_eps,
            main_stream_);

        const int32_t* d_mrope_sub = (d_mrope_pos != nullptr) ? (d_mrope_pos + (size_t)off * 3) : nullptr;
        int32_t mrope_tmp[3];
        if (d_mrope_sub == nullptr && st.mrope_delta != 0 && mc == 1) {
            const int rp = (pos_start + off) + st.mrope_delta;
            mrope_tmp[0] = rp; mrope_tmp[1] = rp; mrope_tmp[2] = rp;
            CUDA_CHECK(cudaMemcpyAsync(st.d_mrope_pos_dev[dev], mrope_tmp, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));
            d_mrope_sub = st.d_mrope_pos_dev[dev];
        }

        // Run MTP QSA KV/Indexer update ONLY (`skip_ffn = true` skips dead 256-expert `mtp.layers.0.mlp` MoE!)
        run_single_layer_qwen4_family(mtp_l, st.d_mtp_R_work, pos_start + off, mc, d_mrope_sub, /*save_m0_snap=*/false, /*skip_ffn=*/true);

        off += mc;
        rem -= mc;
    }
}

// Chained Multi-Step NextN MTP Drafter (`max_k = 1..4`):
// Returns number of valid drafted tokens written to `out_drafts[0 .. n_drafted - 1]`.
int draft_mtp_tokens_qwen4_family(
    int accepted_token,
    int accepted_pos,
    int max_k,
    int think_start_id,
    int think_end_id,
    bool in_think_block,
    int eos2_id,
    int im_end_id,
    int* out_drafts,
    bool& out_dirty_tail_after_k0)
{
    out_dirty_tail_after_k0 = false;
    if (!qwen4_family_state_ || !qwen4_family_state_->loaded || max_k <= 0) return 0;
    auto& st = *qwen4_family_state_;
    if (!st.has_mtp || !st.mtp_R_valid || accepted_pos <= 0) return 0;

    max_k = std::min(max_k, Qwen4FamilyRuntimeState::MAX_MTP_K);
    const int mtp_l = st.qcfg.num_layers;
    const int dev = st.layers[mtp_l].device_id;
    if (st.num_gpus > 1 && active_pp_dev_ != dev) set_active_pp_device(dev);
    moecher::qwen4::qf4_bind_workspace_cuda(dev, cublas_handle_, st.d_bf16_ws_dev[dev], st.bf16_ws_bytes);

    // Consuming `d_mtp_R_last` at `accepted_pos - 1` into MTP KV cache now!
    st.mtp_R_valid = false;

    int n_drafted = 0;

    for (int k = 0; k < max_k; ++k) {
        const int in_tok_raw = (k == 0) ? accepted_token : out_drafts[k - 1];
        const int32_t tok = (in_tok_raw >= 0 && in_tok_raw < st.qcfg.vocab_size) ? in_tok_raw : 0;
        std::memcpy(st.h_embd_stage, st.h_token_embd + (size_t)tok * st.token_embd_row_bytes, st.token_embd_row_bytes);
        CUDA_CHECK(cudaMemcpyAsync(st.d_embd_stage_dev[dev], st.h_embd_stage, st.token_embd_row_bytes, cudaMemcpyHostToDevice, main_stream_));

        const float* d_R_in = (k == 0) ? st.d_mtp_R_last : st.d_mtp_R_chain;
        moecher::qwen4::qf4_mtp_eh_proj_cuda(
            st.dims,
            d_R_in,
            (const float*)st.d_mtp_pre_norm_emb,
            st.token_embd_type,
            st.d_embd_stage_dev[dev],
            1,
            (const float*)st.d_mtp_pre_norm_hid,
            st.d_mtp_fc_emb, st.mtp_fc_emb_type,
            st.d_mtp_fc_hid, st.mtp_fc_hid_type,
            st.d_mtp_R_work,
            st.d_scratch_dev[dev],
            st.d_q8_scratch_dev[dev],
            st.qcfg.rms_norm_eps,
            main_stream_);

        const int mtp_pos = (accepted_pos - 1) + k;
        const int32_t* d_mrope_ptr = nullptr;
        if (st.mrope_delta != 0) {
            const int rp = mtp_pos + st.mrope_delta;
            int32_t mp[3] = {rp, rp, rp};
            CUDA_CHECK(cudaMemcpyAsync(st.d_mrope_pos_dev[dev], mp, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));
            d_mrope_ptr = st.d_mrope_pos_dev[dev];
        }

        if (k > 0) out_dirty_tail_after_k0 = true;
        run_single_layer_qwen4_family(mtp_l, st.d_mtp_R_work, mtp_pos, 1, d_mrope_ptr, /*save_m0_snap=*/(k == 0), /*skip_ffn=*/false);

        if (k + 1 < max_k) {
            CUDA_CHECK(cudaMemcpyAsync(
                st.d_mtp_R_chain, st.d_mtp_R_work,
                (size_t)st.dims.hc_total() * sizeof(float),
                cudaMemcpyDeviceToDevice, main_stream_));
        }

        moecher::qwen4::qf4_hc_read_batchM_cuda(
            st.dims,
            st.d_mtp_R_work,
            (const float*)st.d_mtp_hc_head_norm,
            (const uint16_t*)st.d_mtp_hc_head_down,
            (const uint16_t*)st.d_mtp_hc_head_up,
            nullptr,
            st.d_x_dev[dev],
            st.d_x_q8_1_dev[dev],
            nullptr,
            st.d_scratch_dev[dev],
            1,
            st.qcfg.rms_norm_eps,
            main_stream_);

        const bool use_fast_draft_head = (st.d_mtp_draft_head_dev[dev] != nullptr && st.mtp_draft_head_type != 0);
        moecher::qwen4::qf4_project_cuda(
            use_fast_draft_head ? st.mtp_draft_head_type : st.output_type,
            use_fast_draft_head ? st.d_mtp_draft_head_dev[dev] : st.d_output_dev[dev],
            st.d_x_dev[dev],
            st.d_x_q8_1_dev[dev],
            st.d_mtp_logits,
            st.qcfg.vocab_size,
            st.qcfg.hidden_size,
            main_stream_);

        const int m_id0 = think_start_id;
        const int m_id1 = (!in_think_block) ? think_end_id : -1;
        moecher::qwen4::qf4_masked_argmax_batchM_cuda(
            st.d_mtp_logits, st.qcfg.vocab_size, 1,
            m_id0, m_id1, -1, -1, -1,
            st.d_scratch_dev[dev], buf_argmax_out_.i32(), main_stream_);
        CUDA_CHECK(cudaMemcpyAsync(&st.h_mtp_draft_tok[k], buf_argmax_out_.i32(), sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream_));
        CUDA_CHECK(cudaStreamSynchronize(main_stream_));

        const int dt = st.h_mtp_draft_tok[k];
        if (eos2_id != -999) {
            // Live engine validation: stop chaining if draft hits EOS / control boundary
            const bool valid = (dt >= 0 &&
                                dt != cfg_.eos_token_id &&
                                (eos2_id < 0 || dt != eos2_id) &&
                                (im_end_id < 0 || dt != im_end_id) &&
                                dt != think_start_id && dt != think_end_id);
            if (!valid) break;
        }
        out_drafts[n_drafted++] = dt;
    }

    if (st.num_gpus > 1 && active_pp_dev_ != 0) set_active_pp_device(0);
    return n_drafted;
}

int draft_mtp_token_qwen4_family(
    int accepted_token,
    int accepted_pos,
    int think_start_id,
    int think_end_id,
    bool in_think_block)
{
    int dt = -1;
    bool dirty_tail = false;
    const int n = draft_mtp_tokens_qwen4_family(
        accepted_token, accepted_pos, 1, think_start_id, think_end_id, in_think_block, -999, -999, &dt, dirty_tail);
    return (n > 0) ? dt : -1;
}

void verify_mtp_multi_qwen4_family(
    int accepted_token,
    const int* draft_tokens,
    int n_drafts,
    bool dirty_mtp_tail_after_k0,
    int pos_start,
    float temperature,
    const std::vector<int>& history_after_accepted,
    bool in_think_block,
    int top_k,
    float top_p,
    float min_p,
    int content_start_idx,
    int think_start_id,
    int think_end_id,
    bool disallow_tools,
    int tc_start_id,
    int tc_end_id,
    int& out_n_accepted,
    int& out_next_token)
{
    out_n_accepted = 0;
    out_next_token = -1;
    auto& st = *qwen4_family_state_;
    const int K = std::clamp(n_drafts, 1, Qwen4FamilyRuntimeState::MAX_MTP_K);
    const int M = K + 1;

    // If `k >= 1` chained drafting touched MTP's `idx_tail`, restore MTP's exact `k = 0` (`pos_start - 1`) tail snapshot!
    if (dirty_mtp_tail_after_k0 && st.has_mtp && (int)st.layers.size() > st.qcfg.num_layers) {
        auto& mlw = st.layers[st.qcfg.num_layers];
        if (mlw.d_qsa_idx_tail && mlw.d_qsa_idx_tail_m0_snap) {
            if (st.num_gpus > 1 && active_pp_dev_ != mlw.device_id) set_active_pp_device(mlw.device_id);
            const size_t qsa_tail_bytes = (size_t)st.dims.idx_block_size * (st.dims.idx_head_dim + 3) * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(mlw.d_qsa_idx_tail, mlw.d_qsa_idx_tail_m0_snap, qsa_tail_bytes, cudaMemcpyDeviceToDevice, main_stream_));
        }
    }

    if (st.num_gpus > 1 && active_pp_dev_ != 0) set_active_pp_device(0);
    moecher::qwen4::qf4_bind_workspace_cuda(0, cublas_handle_, st.d_bf16_ws_dev[0], st.bf16_ws_bytes);

    int32_t batch_toks[Qwen4FamilyRuntimeState::MAX_MTP_VERIFY];
    batch_toks[0] = accepted_token;
    for (int j = 0; j < K; ++j) batch_toks[j + 1] = draft_tokens[j];

    for (int m = 0; m < M; ++m) {
        int tok = (batch_toks[m] >= 0 && batch_toks[m] < st.qcfg.vocab_size) ? batch_toks[m] : 0;
        std::memcpy(
            st.h_embd_stage + (size_t)m * st.token_embd_row_bytes,
            st.h_token_embd + (size_t)tok * st.token_embd_row_bytes,
            st.token_embd_row_bytes);
        st.h_embd_row_idx[m] = m;
        st.token_history.push_back(batch_toks[m]);
    }
    CUDA_CHECK(cudaMemcpyAsync(st.d_embd_stage_dev[0], st.h_embd_stage, (size_t)M * st.token_embd_row_bytes, cudaMemcpyHostToDevice, main_stream_));
    CUDA_CHECK(cudaMemcpyAsync(st.d_embd_row_idx_dev[0], st.h_embd_row_idx, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));

    moecher::qwen4::qf4_embed_to_hc_batchM_cuda(
        st.token_embd_type,
        st.d_embd_stage_dev[0],
        st.token_embd_row_bytes,
        st.d_embd_row_idx_dev[0],
        nullptr, -1, 0,
        st.d_R_dev[0],
        M,
        st.qcfg.hidden_size,
        st.qcfg.hc_count,
        main_stream_);

    if (st.has_ple) {
        stage_ple_rows_qwen4_family((int)st.token_history.size() - M, M);
    }

    int32_t mrope_batch[Qwen4FamilyRuntimeState::MAX_MTP_VERIFY * 3];
    const bool use_mrope = (st.mrope_delta != 0);
    if (use_mrope) {
        for (int m = 0; m < M; ++m) {
            const int rp = pos_start + m + st.mrope_delta;
            mrope_batch[m * 3 + 0] = rp;
            mrope_batch[m * 3 + 1] = rp;
            mrope_batch[m * 3 + 2] = rp;
        }
        for (int dev = 0; dev < st.num_gpus; ++dev) {
            if (st.num_gpus > 1) set_active_pp_device(dev);
            CUDA_CHECK(cudaMemcpyAsync(st.d_mrope_pos_dev[dev], mrope_batch, (size_t)M * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));
        }
        if (st.num_gpus > 1) set_active_pp_device(0);
    }

    // 2. Run all 40 Trunk layers once for M = K + 1 with `save_m0_snap = true` (and `save_m1_snap = true` when M >= 3)!
    const bool save_m1 = st.has_m1_snap && (M >= 3);
    for (int l = 0; l < st.qcfg.num_layers; ++l) {
        const int dev = st.layers[l].device_id;
        if (st.num_gpus > 1 && active_pp_dev_ != dev) {
            CUDA_CHECK(cudaEventRecord(st.stage_ready_event_dev[active_pp_dev_], main_stream_));
            const int prev_dev = active_pp_dev_;
            set_active_pp_device(dev);
            CUDA_CHECK(cudaStreamWaitEvent(main_stream_, st.stage_ready_event_dev[prev_dev], 0));
            CUDA_CHECK(cudaMemcpyAsync(
                st.d_R_dev[dev], st.d_R_dev[prev_dev],
                (size_t)M * st.dims.hc_total() * sizeof(float),
                cudaMemcpyDefault, main_stream_));
            moecher::qwen4::qf4_bind_workspace_cuda(dev, cublas_handle_, st.d_bf16_ws_dev[dev], st.bf16_ws_bytes);
        }
        const int32_t* d_mp = use_mrope ? st.d_mrope_pos_dev[dev] : nullptr;
        run_single_layer_qwen4_family(l, st.d_R_dev[dev], pos_start, M, d_mp, /*save_m0_snap=*/true, /*skip_ffn=*/false, /*save_m1_snap=*/save_m1);
    }

    // 3. Save R_trunk[0 .. K] before final hc_head!
    const int out_dev = (st.num_gpus > 1) ? 1 : 0;
    CUDA_CHECK(cudaMemcpyAsync(
        st.d_mtp_verify_R_pair,
        st.d_R_dev[out_dev],
        (size_t)M * st.dims.hc_total() * sizeof(float),
        cudaMemcpyDeviceToDevice,
        main_stream_));

    // 4. Final HC Head + LM Head once for all M = K + 1 tokens -> d_verify_logits [M, vocab_size]
    moecher::qwen4::qf4_hc_read_batchM_cuda(
        st.dims,
        st.d_R_dev[out_dev],
        (const float*)st.d_out_hc_norm,
        (const uint16_t*)st.d_out_hc_down,
        (const uint16_t*)st.d_out_hc_up,
        nullptr,
        st.d_x_dev[out_dev],
        st.d_x_q8_1_dev[out_dev],
        nullptr,
        st.d_scratch_dev[out_dev],
        M,
        st.qcfg.rms_norm_eps,
        main_stream_);

    moecher::qwen4::qf4_project_batchM_cuda(
        st.output_type,
        st.d_output_dev[out_dev],
        st.d_x_dev[out_dev],
        st.d_x_q8_1_dev[out_dev],
        st.d_verify_logits,
        M,
        st.qcfg.vocab_size,
        st.qcfg.hidden_size,
        main_stream_);

    if (st.num_gpus > 1) {
        CUDA_CHECK(cudaStreamSynchronize(main_stream_));
        set_active_pp_device(0);
    }

    if (st.cached_im_end_id == -2) {
        st.cached_im_end_id = tokenizer_.get_token_id("<|im_end|>");
    }
    const int m_id0 = disallow_tools ? tc_start_id : -1;
    const int m_id1 = disallow_tools ? tc_end_id   : -1;
    const int m_id2 = think_start_id;
    const int m_id3 = (!in_think_block) ? think_end_id : cfg_.eos_token_id;
    const int m_id4 = (!in_think_block) ? -1           : st.cached_im_end_id;

    int n_acc = 0;
    int final_slot = 0;
    const bool fast_greedy = (temperature <= 0.0f) &&
                             (current_rep_penalty_ <= 1.0f) &&
                             (in_think_block || current_presence_penalty_ <= 0.0f);

    if (fast_greedy) {
        moecher::qwen4::qf4_masked_argmax_batchM_cuda(
            st.d_verify_logits, st.qcfg.vocab_size, M,
            m_id0, m_id1, m_id2, m_id3, m_id4,
            st.d_scratch_dev[0], st.d_top_idx_dev[0], main_stream_);
        CUDA_CHECK(cudaMemcpyAsync(st.h_top_idx, st.d_top_idx_dev[0], (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream_));
        CUDA_CHECK(cudaStreamSynchronize(main_stream_));

        for (int j = 0; j < K; ++j) {
            const int ver_tok = st.h_top_idx[j];
            if (ver_tok == draft_tokens[j]) {
                n_acc++;
            } else {
                out_next_token = ver_tok;
                final_slot = j;
                break;
            }
        }
        if (n_acc == K) {
            out_next_token = st.h_top_idx[K];
            final_slot = K;
        }
    } else {
        std::vector<int> hist_cur = history_after_accepted;
        for (int j = 0; j < K; ++j) {
            float* logits_j = st.d_verify_logits + (size_t)j * st.qcfg.vocab_size;
            moecher::qwen4::qf4_mask_logits_cuda(logits_j, st.qcfg.vocab_size, m_id0, m_id1, m_id2, m_id3, m_id4, main_stream_);
            const int ver_tok = sample_from_logits_ptr(
                logits_j, temperature, hist_cur, 0, in_think_block, top_k, top_p, min_p, content_start_idx);
            if (ver_tok == draft_tokens[j]) {
                n_acc++;
                hist_cur.push_back(draft_tokens[j]);
            } else {
                out_next_token = ver_tok;
                final_slot = j;
                break;
            }
        }
        if (n_acc == K) {
            float* logits_K = st.d_verify_logits + (size_t)K * st.qcfg.vocab_size;
            moecher::qwen4::qf4_mask_logits_cuda(logits_K, st.qcfg.vocab_size, m_id0, m_id1, m_id2, m_id3, m_id4, main_stream_);
            out_next_token = sample_from_logits_ptr(
                logits_K, temperature, hist_cur, 0, in_think_block, top_k, top_p, min_p, content_start_idx);
            final_slot = K;
        }
    }

    out_n_accepted = n_acc;

    if (n_acc == K) {
        // ==================== ALL K DRAFTS ACCEPTED! ====================
        advance_mtp_kv_qwen4_family(st.d_mtp_verify_R_pair, draft_tokens, pos_start, K);

        CUDA_CHECK(cudaMemcpyAsync(
            st.d_mtp_R_last,
            st.d_mtp_verify_R_pair + (size_t)K * st.dims.hc_total(),
            (size_t)st.dims.hc_total() * sizeof(float),
            cudaMemcpyDefault,
            main_stream_));
        st.mtp_R_valid = true;
    } else {
        // ==================== 0 <= n_acc < K (ROLLBACK TO m = 0 OR m = 1 SNAPSHOT) ====================
        // When `n_acc >= 1` and `st.has_m1_snap` is active, restore the `m = 1` snapshot directly:
        //   - For `K = 2` (`mtp_k = 2`), BOTH `n_acc = 0` AND `n_acc = 1` execute ZERO Trunk re-advance layers!
        //   - For `K = 3..4`, `n_acc >= 2` only re-advances `n_acc - 1` tokens instead of `n_acc`.
        const int snap_slot = (n_acc >= 1 && st.has_m1_snap) ? 1 : 0;
        for (int p = snap_slot; p < K; ++p) {
            if (!st.token_history.empty()) st.token_history.pop_back();
        }

        if (st.has_ple && st.d_ple_conv_state) {
            const float* ple_src = (snap_slot == 1) ? st.d_ple_conv_m1_snap : st.d_ple_conv_m0_snap;
            if (ple_src != nullptr) {
                if (st.num_gpus > 1) set_active_pp_device(st.layers[st.qcfg.ple_layer_idx].device_id);
                CUDA_CHECK(cudaMemcpyAsync(
                    st.d_ple_conv_state, ple_src,
                    (size_t)st.qcfg.ple_hist_len() * st.dims.hc_total() * sizeof(float),
                    cudaMemcpyDeviceToDevice, main_stream_));
            }
        }
        const size_t gdn_conv_bytes = 3 * (size_t)st.dims.gdn_qkv_dim() * sizeof(float);
        const size_t gdn_ssm_bytes  = (size_t)st.dims.gdn_v_heads * st.dims.gdn_head_dim * st.dims.gdn_head_dim * sizeof(float);
        const size_t qsa_tail_bytes = (size_t)st.dims.idx_block_size * (st.dims.idx_head_dim + 3) * sizeof(float);

        for (int l = 0; l < st.qcfg.num_layers; ++l) {
            auto& lw = st.layers[l];
            if (st.num_gpus > 1 && active_pp_dev_ != lw.device_id) set_active_pp_device(lw.device_id);
            if (!lw.is_qsa) {
                const float* c_src = (snap_slot == 1) ? lw.d_gdn_conv_m1_snap : lw.d_gdn_conv_m0_snap;
                const float* s_src = (snap_slot == 1) ? lw.d_gdn_ssm_m1_snap  : lw.d_gdn_ssm_m0_snap;
                CUDA_CHECK(cudaMemcpyAsync(lw.d_gdn_conv_state, c_src, gdn_conv_bytes, cudaMemcpyDeviceToDevice, main_stream_));
                CUDA_CHECK(cudaMemcpyAsync(lw.d_gdn_ssm_state,  s_src, gdn_ssm_bytes,  cudaMemcpyDeviceToDevice, main_stream_));
            } else {
                const float* t_src = (snap_slot == 1) ? lw.d_qsa_idx_tail_m1_snap : lw.d_qsa_idx_tail_m0_snap;
                CUDA_CHECK(cudaMemcpyAsync(lw.d_qsa_idx_tail, t_src, qsa_tail_bytes, cudaMemcpyDeviceToDevice, main_stream_));
            }
        }
        if (st.num_gpus > 1 && active_pp_dev_ != 0) {
            CUDA_CHECK(cudaStreamSynchronize(main_stream_));
            set_active_pp_device(0);
        }

        if (n_acc > 0) {
            // Advance MTP KV cache using already-computed exact `d_mtp_verify_R_pair[0 .. n_acc - 1]`
            advance_mtp_kv_qwen4_family(st.d_mtp_verify_R_pair, draft_tokens, pos_start, n_acc);
        }

        const int rem_adv = n_acc - snap_slot;
        if (rem_adv > 0) {
            // Re-advance Trunk recurrent/KV states ONLY for un-snapshotted `draft_tokens[snap_slot .. n_acc - 1]`
            moecher::qwen4::qf4_bind_workspace_cuda(0, cublas_handle_, st.d_bf16_ws_dev[0], st.bf16_ws_bytes);
            for (int j = 0; j < rem_adv; ++j) {
                const int d_tok = draft_tokens[snap_slot + j];
                const int tok = (d_tok >= 0 && d_tok < st.qcfg.vocab_size) ? d_tok : 0;
                std::memcpy(
                    st.h_embd_stage + (size_t)j * st.token_embd_row_bytes,
                    st.h_token_embd + (size_t)tok * st.token_embd_row_bytes,
                    st.token_embd_row_bytes);
                st.h_embd_row_idx[j] = j;
                st.token_history.push_back(d_tok);
            }
            CUDA_CHECK(cudaMemcpyAsync(st.d_embd_stage_dev[0], st.h_embd_stage, (size_t)rem_adv * st.token_embd_row_bytes, cudaMemcpyHostToDevice, main_stream_));
            CUDA_CHECK(cudaMemcpyAsync(st.d_embd_row_idx_dev[0], st.h_embd_row_idx, (size_t)rem_adv * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));
            moecher::qwen4::qf4_embed_to_hc_batchM_cuda(
                st.token_embd_type, st.d_embd_stage_dev[0], st.token_embd_row_bytes, st.d_embd_row_idx_dev[0],
                nullptr, -1, 0, st.d_R_dev[0], rem_adv, st.qcfg.hidden_size, st.qcfg.hc_count, main_stream_);
            if (st.has_ple) stage_ple_rows_qwen4_family((int)st.token_history.size() - rem_adv, rem_adv);
            if (use_mrope) {
                for (int dev = 0; dev < st.num_gpus; ++dev) {
                    if (st.num_gpus > 1) set_active_pp_device(dev);
                    CUDA_CHECK(cudaMemcpyAsync(st.d_mrope_pos_dev[dev], mrope_batch + 3 * (1 + snap_slot), (size_t)rem_adv * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream_));
                }
                if (st.num_gpus > 1) set_active_pp_device(0);
            }
            for (int l = 0; l < st.qcfg.num_layers; ++l) {
                const int dev = st.layers[l].device_id;
                if (st.num_gpus > 1 && active_pp_dev_ != dev) {
                    CUDA_CHECK(cudaEventRecord(st.stage_ready_event_dev[active_pp_dev_], main_stream_));
                    const int prev_dev = active_pp_dev_;
                    set_active_pp_device(dev);
                    CUDA_CHECK(cudaStreamWaitEvent(main_stream_, st.stage_ready_event_dev[prev_dev], 0));
                    CUDA_CHECK(cudaMemcpyAsync(st.d_R_dev[dev], st.d_R_dev[prev_dev], (size_t)rem_adv * st.dims.hc_total() * sizeof(float), cudaMemcpyDefault, main_stream_));
                    moecher::qwen4::qf4_bind_workspace_cuda(dev, cublas_handle_, st.d_bf16_ws_dev[dev], st.bf16_ws_bytes);
                }
                run_single_layer_qwen4_family(l, st.d_R_dev[dev], pos_start + 1 + snap_slot, rem_adv, use_mrope ? st.d_mrope_pos_dev[dev] : nullptr, /*save_m0_snap=*/false);
            }
            if (st.num_gpus > 1 && active_pp_dev_ != 0) {
                CUDA_CHECK(cudaStreamSynchronize(main_stream_));
                set_active_pp_device(0);
            }
        }

        CUDA_CHECK(cudaMemcpyAsync(
            st.d_mtp_R_last,
            st.d_mtp_verify_R_pair + (size_t)n_acc * st.dims.hc_total(),
            (size_t)st.dims.hc_total() * sizeof(float),
            cudaMemcpyDefault,
            main_stream_));
        st.mtp_R_valid = true;
    }

    CUDA_CHECK(cudaMemcpyAsync(
        buf_logits_.f32(),
        st.d_verify_logits + (size_t)final_slot * st.qcfg.vocab_size,
        (size_t)st.qcfg.vocab_size * sizeof(float),
        cudaMemcpyDefault,
        main_stream_));
    CUDA_CHECK(cudaStreamSynchronize(main_stream_));
}

void verify_mtp_step_qwen4_family(
    int accepted_token,
    int draft_token,
    int pos_start,
    float temperature,
    const std::vector<int>& history_after_accepted,
    bool in_think_block,
    int top_k,
    float top_p,
    float min_p,
    int content_start_idx,
    int think_start_id,
    int think_end_id,
    bool disallow_tools,
    int tc_start_id,
    int tc_end_id,
    bool& out_accepted,
    int& out_next_token)
{
    int n_acc = 0;
    verify_mtp_multi_qwen4_family(
        accepted_token, &draft_token, 1, false, pos_start,
        temperature, history_after_accepted, in_think_block,
        top_k, top_p, min_p, content_start_idx,
        think_start_id, think_end_id, disallow_tools, tc_start_id, tc_end_id,
        n_acc, out_next_token);
    out_accepted = (n_acc == 1);
}
