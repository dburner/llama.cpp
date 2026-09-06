#include "models.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"

#include <cinttypes>
#include <limits>

// The hash itself is intentionally implemented in qwen4exp.cpp and shared
// here.  This input only adapts it to qwen35's ordinary hybrid memory.
class llm_graph_input_qwen35_ngram : public llm_graph_input_i {
public:
    llm_graph_input_qwen35_ngram(const llama_model_qwen35 & pmodel,
            const llama_kv_cache_context * mctx) : pmodel(pmodel), mctx(mctx) {}

    void set_input(const llama_ubatch * ubatch) override {
        llama_ple_hash_indices(pmodel.hparams, ubatch, mctx, indices);
        ggml_backend_tensor_set(rows, indices.data(), 0,
                indices.size()*ggml_element_size(rows));
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx)->get_attn();
        return rows->ne[0] == (int64_t) pmodel.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;
    const llama_model_qwen35 & pmodel;
    const llama_kv_cache_context * mctx;
    std::vector<int32_t> indices;
};

void llama_model_qwen35::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Optional Flash-Next n-gram metadata.  Reuse only the host-side hash
    // contract from qwen4exp; Qwen3.5 consumes the table directly because
    // 16 heads * 160 channels already equals this model's 2560-wide hidden
    // state.  The PLE projection/convolution tensors are intentionally not
    // loaded or executed by this graft.
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;
    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        GGML_ASSERT(n_ple == 1 && "qwen35 supports only one n-gram hook layer");
        hparams.qwen35_ngram_layer = ple_layers[0];
        // A dedicated key permits an A/B override without rewriting the
        // source PLE layer list; absent means the list remains authoritative.
        ml.get_key(LLM_KV_QWEN35_NGRAM_LAYER, hparams.qwen35_ngram_layer, false);
        if (hparams.qwen35_ngram_layer >= hparams.n_layer()) {
            throw std::runtime_error(format("Qwen3.5 n-gram layer %u is out of range",
                    hparams.qwen35_ngram_layer));
        }
        hparams.is_ple_impl.set(hparams.qwen35_ngram_layer);

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.ple_head_dim);
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID, hparams.ple_image_token_id, false);
        // The merged model is inert by default.  --ngram-gate overrides this
        // metadata value through the normal GGUF KV override mechanism.
        ml.get_key(LLM_KV_QWEN35_NGRAM_GATE, hparams.qwen35_ngram_gate, false);
        std::string adapter_type;
        ml.get_key(LLM_KV_QWEN35_PLE_ADAPTER_TYPE, adapter_type, false);
        hparams.qwen35_ple_native_bridge_v3 = adapter_type == "native_bridge_v3";
        const bool has_adapter_metadata = ml.get_key(LLM_KV_QWEN35_PLE_ADAPTER_LAYER,
                hparams.qwen35_ngram_layer, false);
        if (hparams.qwen35_ple_native_bridge_v3) {
            LLAMA_LOG_INFO("Qwen3.5: native-bridge V3 inference scale = %.6g (set with --ngram-gate)\n",
                    hparams.qwen35_ngram_gate);
            if (!has_adapter_metadata) {
                throw std::runtime_error("native_bridge_v3 GGUF is missing qwen35.ple.adapter.layer");
            }
            // V3 retains all four Qwen3.8 HyperConnection PLE lanes.  This
            // also reserves a 10240-wide causal-convolution history row.
            hparams.ple_conv_kernel = 4;
            hparams.dsv4_hc_mult = 4;
        } else if (has_adapter_metadata) {
            // llama_hparams owns allocation of the causal-history row.  The
            // one-stream adapter has one hidden-width stream and kernel 4.
            hparams.ple_conv_kernel = 4;
            hparams.dsv4_hc_mult = 1;
        }

        hparams.ple_n_heads = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM ||
                hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS ||
                hparams.ple_head_dim == 0) {
            throw std::runtime_error("invalid Qwen3.5 PLE n-gram dimensions");
        }

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> offsets = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS, offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (sizes[h] == 0 || offsets[h] > INT32_MAX || sizes[h] > INT32_MAX ||
                    offsets[h] + sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("Qwen3.5 PLE head %u range is invalid", h));
            }
            hparams.ple_head_offsets[h] = (uint32_t) offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) sizes[h];
        }
    }

    // NextN/MTP (Qwen3.5/3.6): extra decoder block appended beyond the main stack
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.n_layer_nextn, false);
    GGML_ASSERT(hparams.n_layer_nextn < hparams.n_layer_all && "n_layer_nextn must be < n_layer_impl");

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_8B : LLM_TYPE_2B; break;
        case 32: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_9B; break;
        case 64: type = LLM_TYPE_27B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const bool mtp_only = (hparams.n_layer_nextn > 0) && (ml.get_weight("blk.0.attn_norm.weight") == nullptr);
    const int trunk_flags = mtp_only ? TENSOR_NOT_REQUIRED : 0;
    int mtp_flags = !ml.load_mtp ? TENSOR_SKIP : 0;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    if (hparams.ple_n_heads > 0) {
        const std::string name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        const auto & weight = ml.require_weight(name.c_str());
        const int64_t table_width = weight.tensor->ne[0];
        const int64_t rows = weight.tensor->ne[1];
        if (table_width != hparams.ple_head_dim ||
                hparams.ple_head_dim * hparams.ple_n_heads != n_embd) {
            throw std::runtime_error(format(
                    "Qwen3.5 n-gram table width is incompatible: table=%" PRId64
                    ", heads=%u, head_dim=%u, hidden=%" PRId64,
                    table_width, hparams.ple_n_heads, hparams.ple_head_dim, n_embd));
        }
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                { hparams.ple_head_dim, rows }, TENSOR_READ_LAZY);
    }

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            layer.wqkv           = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", il), { n_embd, key_dim * 2 + value_dim }, TENSOR_NOT_REQUIRED);
            layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", il), { n_embd, value_dim }, TENSOR_NOT_REQUIRED);
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta       = create_tensor(tn(LLM_TENSOR_SSM_BETA,       "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_alpha      = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,      "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, flags);

        if (il == (int) hparams.qwen35_ngram_layer && hparams.qwen35_ple_native_bridge_v3) {
            // GGUF matrices use [input, output] dimensions.  These tensors
            // are required: accepting a partial V3 graph would silently run
            // a different adapter than the checkpoint that was evaluated.
            layer.ple_v3_native_key = create_tensor(tn(LLM_TENSOR_PLE_V3_NATIVE_KEY, "weight", il),
                    { n_embd, 4*n_embd }, flags);
            layer.ple_v3_native_value = create_tensor(tn(LLM_TENSOR_PLE_V3_NATIVE_VALUE, "weight", il),
                    { n_embd, n_embd }, flags);
            layer.ple_v3_native_norm_key = create_tensor(tn(LLM_TENSOR_PLE_V3_NATIVE_NORM_KEY, "weight", il),
                    { 4*n_embd }, flags);
            layer.ple_v3_native_norm_query = create_tensor(tn(LLM_TENSOR_PLE_V3_NATIVE_NORM_QUERY, "weight", il),
                    { 4*n_embd }, flags);
            layer.ple_v3_native_norm_conv = create_tensor(tn(LLM_TENSOR_PLE_V3_NATIVE_NORM_CONV, "weight", il),
                    { 4*n_embd }, flags);
            layer.ple_v3_native_conv1d = create_tensor(tn(LLM_TENSOR_PLE_V3_NATIVE_CONV1D, "weight", il),
                    { 4, 4*n_embd }, flags);
            layer.ple_v3_query = create_tensor(tn(LLM_TENSOR_PLE_V3_QUERY, "weight", il),
                    { n_embd, n_embd }, flags);
            layer.ple_v3_query_lane_scale = create_tensor(tn(LLM_TENSOR_PLE_V3_QUERY_LANE_SCALE, "weight", il),
                    { n_embd, 4 }, flags);
            layer.ple_v3_query_lane_bias = create_tensor(tn(LLM_TENSOR_PLE_V3_QUERY_LANE_BIAS, "weight", il),
                    { n_embd, 4 }, flags);
            layer.ple_v3_output_lane_logits = create_tensor(tn(LLM_TENSOR_PLE_V3_OUTPUT_LANE_LOGITS, "weight", il),
                    { n_embd, 4 }, flags);
            layer.ple_v3_output = create_tensor(tn(LLM_TENSOR_PLE_V3_OUTPUT, "weight", il),
                    { n_embd, n_embd }, flags);
            layer.ple_v3_gate_bias = create_tensor(tn(LLM_TENSOR_PLE_V3_GATE_BIAS, "weight", il), { 1 }, flags);
            layer.ple_v3_gate_temperature = create_tensor(tn(LLM_TENSOR_PLE_V3_GATE_TEMPERATURE, "weight", il), { 1 }, flags);
            layer.ple_v3_residual_budget = create_tensor(tn(LLM_TENSOR_PLE_V3_RESIDUAL_BUDGET, "weight", il), { 1 }, flags);
            layer.ple_v3_alpha = create_tensor(tn(LLM_TENSOR_PLE_V3_ALPHA, "weight", il), { 1 }, flags);
            const bool complete = layer.ple_v3_native_key && layer.ple_v3_native_value &&
                layer.ple_v3_native_norm_key && layer.ple_v3_native_norm_query && layer.ple_v3_native_norm_conv &&
                layer.ple_v3_native_conv1d && layer.ple_v3_query && layer.ple_v3_query_lane_scale &&
                layer.ple_v3_query_lane_bias && layer.ple_v3_output_lane_logits && layer.ple_v3_output &&
                layer.ple_v3_gate_bias && layer.ple_v3_gate_temperature && layer.ple_v3_residual_budget &&
                layer.ple_v3_alpha;
            if (!complete) {
                throw std::runtime_error("native_bridge_v3 GGUF is missing required adapter tensors");
            }
            LLAMA_LOG_INFO("Qwen3.5: enabling native-bridge V3 PLE adapter at layer %u\n",
                           hparams.qwen35_ngram_layer);
        // The one-stream Qwen35 adapter is optional and is exported only at
        // its hook layer.  Keep every field optional so legacy table-only
        // models retain the direct scale-and-add path.
        } else if (il == (int) hparams.qwen35_ngram_layer && hparams.ple_n_heads > 0) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, n_embd }, flags | TENSOR_NOT_REQUIRED);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags | TENSOR_NOT_REQUIRED);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd }, flags | TENSOR_NOT_REQUIRED);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd }, flags | TENSOR_NOT_REQUIRED);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd }, flags | TENSOR_NOT_REQUIRED);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { 4, n_embd }, flags | TENSOR_NOT_REQUIRED);
            layer.ple_alpha      = create_tensor(tn(LLM_TENSOR_PLE_ALPHA,      "weight", il), { 1 }, flags | TENSOR_NOT_REQUIRED);
            hparams.qwen35_ple_adapter = layer.ple_key && layer.ple_value &&
                layer.ple_norm_key && layer.ple_norm_query && layer.ple_norm_conv &&
                layer.ple_conv1d && layer.ple_alpha;
            if (hparams.qwen35_ple_adapter) {
                LLAMA_LOG_INFO("Qwen3.5: enabling one-stream PLE adapter at layer %u\n",
                               hparams.qwen35_ngram_layer);
            }
        }
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        // MTP block looks like a full-attention Qwen3.5 decoder block.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, mtp_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, mtp_flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, mtp_flags);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

llama_model_qwen35::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * ngram_emb = nullptr;
    if (hparams.ple_n_heads > 0 && model.per_layer_tok_embd != nullptr) {
        const auto * mctx_hyb = static_cast<const llama_memory_hybrid_context *>(inp->mctx);
        ngram_emb = build_inp_ngram(mctx_hyb->get_attn());
        // Keep the host-filled gather input in the graph just like qwen4exp.
        ggml_build_forward_expand(gf, ngram_emb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        // The graft enters the residual stream feeding blk.2 (after blk.0
        // and blk.1), before that block's input norm.  This is deliberately
        // different from Flash-Next's PLE path: no key/value projections,
        // norms, convolution, or 2560->5120 glue are involved.
        ggml_tensor * inpSA = inpL;
        if (ngram_emb != nullptr && il == (int) hparams.qwen35_ngram_layer) {
            ggml_tensor * ngram_delta = hparams.qwen35_ple_native_bridge_v3
                ? build_ple_native_bridge_v3(inp->get_recr(), ngram_emb, inpL, il)
                : hparams.qwen35_ple_adapter
                    ? build_ple_adapter(inp->get_recr(), ngram_emb, inpL, il)
                    : ggml_scale(ctx0, ngram_emb, hparams.qwen35_ngram_gate);
            cb(ngram_delta, "qwen35_ngram_delta", il);
            inpSA = ggml_add(ctx0, inpSA, ngram_delta);
            cb(inpSA, "qwen35_input_with_ngram", il);
        }

        cur = build_norm(inpSA, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recr(il)) {
            // Linear attention layer (gated delta net)
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            // Full attention layer
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, sections, il);
        }

        if (il == n_layer - 1 && inp_out_ids && cparams.embeddings_nextn_masked) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = cur;

        // Post-attention norm
        ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        // Dense FFN layer - without residual connection
        cur = build_layer_ffn(attn_post_norm, il);
        cb(cur, "ffn_out", il);

        // Residual connection for FFN - add to the tensor from before post_attention_layernorm
        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_ffn", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // Input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (!cparams.embeddings_nextn_masked && inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // LM head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

ggml_tensor * llama_model_qwen35::graph::build_conv_state_at(
        llm_graph_input_rs * inp, ggml_tensor * conv_states_all, ggml_tensor * x,
        int64_t state_cols, int64_t channels, int il) {
    const int64_t n_seqs = ubatch.n_seqs;
    GGML_ASSERT(state_cols * channels == conv_states_all->ne[0]);
    auto it = ple_rs_rows.find(conv_states_all);
    if (it == ple_rs_rows.end()) {
        it = ple_rs_rows.emplace(conv_states_all,
            build_rs(inp, conv_states_all, state_cols * channels, n_seqs)).first;
    }
    ggml_tensor * state = ggml_reshape_3d(ctx0, it->second, state_cols, channels, n_seqs);
    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);
    const size_t row_size = ggml_row_size(conv_states_all->type, state_cols * channels);
    ggml_tensor * tail = ggml_view_3d(ctx0, conv_input, state_cols, channels, n_seqs,
            conv_input->nb[1], conv_input->nb[2],
            ggml_row_size(conv_input->type, conv_input->ne[0] - state_cols));
    ggml_tensor * dst = ggml_view_2d(ctx0, conv_states_all, state_cols * channels, n_seqs,
            conv_states_all->nb[1], inp->mctx->get_head() * row_size);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_cont(ctx0, tail), dst));
    return conv_input;
}

ggml_tensor * llama_model_qwen35::graph::build_ple_adapter(
        llm_graph_input_rs * inp, ggml_tensor * emb, ggml_tensor * hidden, int il) {
    auto & l = model.layers[il];
    auto f32 = [&](ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx0, t, GGML_TYPE_F32);
    };
    auto rms_norm = [&](ggml_tensor * x, ggml_tensor * weight) {
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), f32(weight));
    };
    ggml_tensor * key = build_lora_mm(l.ple_key, emb);
    ggml_tensor * value = build_lora_mm(l.ple_value, emb);
    key = rms_norm(key, l.ple_norm_key);
    ggml_tensor * query = rms_norm(hidden, l.ple_norm_query);
    ggml_tensor * score = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query)),
            1.0f / sqrtf((float) n_embd));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, score),
            ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, score), 1e-6f, INFINITY))));
    ggml_tensor * gated = ggml_mul(ctx0, value, gate);
    ggml_tensor * conv_norm = rms_norm(gated, l.ple_norm_conv);
    const int64_t dil = hparams.ple_ngram_size;
    const int64_t kern = 4;
    const int64_t hist = (kern - 1) * dil;
    const int64_t n_seqs = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, conv_norm, n_embd, n_seq_tokens, n_seqs), hist, n_embd, il);
    ggml_tensor * conv_out = nullptr;
    for (int64_t k = 0; k < kern; ++k) {
        const int64_t start = hist - (kern - 1 - k) * dil;
        ggml_tensor * shifted = ggml_cont(ctx0, ggml_transpose(ctx0,
            ggml_view_3d(ctx0, padded, n_seq_tokens, n_embd, n_seqs,
                padded->nb[1], padded->nb[2], ggml_row_size(padded->type, start))));
        ggml_tensor * wk = ggml_cont(ctx0, ggml_view_2d(ctx0, l.ple_conv1d, 1, n_embd,
                l.ple_conv1d->nb[1], k * l.ple_conv1d->nb[0]));
        wk = ggml_reshape_1d(ctx0, wk, n_embd);
        if (wk->type != GGML_TYPE_F32) wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
        ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }
    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_2d(ctx0, ggml_cont(ctx0, conv_out), n_embd, n_tokens);
    return ggml_mul(ctx0, ggml_add(ctx0, gated, conv_out), f32(l.ple_alpha));
}

ggml_tensor * llama_model_qwen35::graph::build_ple_native_bridge_v3(
        llm_graph_input_rs * inp, ggml_tensor * emb, ggml_tensor * hidden, int il) {
    // This graph mirrors qwen_mash/ple_adapter/native_bridge.py.  Unlike the
    // earlier one-stream adapter, the source Qwen3.8 PLE keeps four 2560-wide
    // lanes until the trainable output bridge mixes them back into Qwen3.5.
    auto & l = model.layers[il];
    const int64_t hc = 4;
    const int64_t hc_dim = hc*n_embd;
    auto f32 = [&](ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 ? t : ggml_cast(ctx0, t, GGML_TYPE_F32);
    };
    auto rms_norm = [&](ggml_tensor * x, ggml_tensor * weight) {
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), f32(weight));
    };
    auto repeat_lanes = [&](ggml_tensor * x) {
        // x is [n_embd, n_tokens]; return [n_embd, 4, n_tokens].
        return ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, n_embd, 1, n_tokens),
                n_embd, hc, n_tokens, 1);
    };
    auto repeat_lane_parameter = [&](ggml_tensor * x) {
        // Parameter storage is [n_embd, 4]; broadcast it over tokens.
        return ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, f32(x), n_embd, hc, 1),
                n_embd, hc, n_tokens, 1);
    };

    // Frozen native key and the trainable Qwen3.5 query translator.
    ggml_tensor * key = rms_norm(build_lora_mm(l.ple_v3_native_key, emb), l.ple_v3_native_norm_key);
    ggml_tensor * query_shared = build_lora_mm(l.ple_v3_query, hidden);
    ggml_tensor * query = repeat_lanes(query_shared);
    query = ggml_add(ctx0, ggml_mul(ctx0, query, repeat_lane_parameter(l.ple_v3_query_lane_scale)),
            repeat_lane_parameter(l.ple_v3_query_lane_bias));
    query = rms_norm(ggml_reshape_2d(ctx0, query, hc_dim, n_tokens), l.ple_v3_native_norm_query);

    // Independent sigmoid gate for each token/lane.  It is deliberately
    // applied before the causal convolution, so closed entries cannot pollute
    // future positions in that lane's convolution state.
    ggml_tensor * key3 = ggml_reshape_3d(ctx0, key, n_embd, hc, n_tokens);
    ggml_tensor * query3 = ggml_reshape_3d(ctx0, query, n_embd, hc, n_tokens);
    // sum_rows has an F32-only CPU kernel.  Keep this explicit because a
    // backend partition may place the reduction on CPU even when the matrix
    // multiplies are offloaded to Vulkan.
    ggml_tensor * score = ggml_scale(ctx0, ggml_sum_rows(ctx0, f32(ggml_mul(ctx0, key3, query3))),
            1.0f / sqrtf((float) n_embd));
    ggml_tensor * magnitude = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, score),
            std::numeric_limits<float>::min(), INFINITY));
    ggml_tensor * signed_sqrt = ggml_mul(ctx0, ggml_sgn(ctx0, score), magnitude);
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_div(ctx0,
            ggml_add(ctx0, signed_sqrt, f32(l.ple_v3_gate_bias)), f32(l.ple_v3_gate_temperature)));
    cb(gate, "qwen35_ple_v3_gate", il);

    ggml_tensor * value = build_lora_mm(l.ple_v3_native_value, emb);
    ggml_tensor * value_hc = repeat_lanes(value);
    ggml_tensor * value_norm = rms_norm(ggml_reshape_2d(ctx0, value_hc, hc_dim, n_tokens),
            l.ple_v3_native_norm_conv);
    ggml_tensor * z = ggml_mul(ctx0, ggml_reshape_3d(ctx0, value_norm, n_embd, hc, n_tokens), gate);
    cb(z, "qwen35_ple_v3_gated_value", il);

    // Four-lane, 10240-channel causal depthwise convolution, using the PLE
    // recurrent-state row allocated from hparams.dsv4_hc_mult = 4.
    const int64_t kern = 4;
    const int64_t dil = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1)*dil;
    const int64_t n_seqs = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, z, hc_dim, n_seq_tokens, n_seqs), hist, hc_dim, il);
    ggml_tensor * conv = nullptr;
    for (int64_t k = 0; k < kern; ++k) {
        const int64_t start = hist - (kern - 1 - k)*dil;
        ggml_tensor * shifted = ggml_cont(ctx0, ggml_transpose(ctx0,
                ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                        padded->nb[1], padded->nb[2], ggml_row_size(padded->type, start))));
        ggml_tensor * wk = ggml_cont(ctx0, ggml_view_2d(ctx0, l.ple_v3_native_conv1d, 1, hc_dim,
                l.ple_v3_native_conv1d->nb[1], k*l.ple_v3_native_conv1d->nb[0]));
        wk = ggml_reshape_1d(ctx0, f32(wk), hc_dim);
        ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
        conv = conv ? ggml_add(ctx0, conv, term) : term;
    }
    conv = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_silu(ctx0, conv)), n_embd, hc, n_tokens);
    ggml_tensor * feature_hc = ggml_add(ctx0, z, conv);
    cb(feature_hc, "qwen35_ple_v3_feature", il);

    // Softmax over lanes independently for every hidden feature, then collapse
    // [n_embd, 4, tokens] to the 2560-wide output bridge input.
    ggml_tensor * lane_logits = ggml_cont(ctx0, ggml_transpose(ctx0, f32(l.ple_v3_output_lane_logits)));
    lane_logits = ggml_soft_max(ctx0, lane_logits);
    lane_logits = ggml_cont(ctx0, ggml_transpose(ctx0, lane_logits));
    ggml_tensor * lane_weights = repeat_lane_parameter(lane_logits);
    // The transpose makes the four lane values the reduction dimension, but
    // sum_rows requires that dimension to have a unit element stride on CPU.
    // Materialize it before reducing: this also makes CPU/Vulkan partitioning
    // deterministic for this small [4, 2560, tokens] intermediate.
    ggml_tensor * mixed_t = ggml_sum_rows(ctx0, ggml_cont(ctx0, f32(ggml_transpose(ctx0,
            ggml_mul(ctx0, feature_hc, lane_weights)))));
    ggml_tensor * mixed = ggml_reshape_2d(ctx0, ggml_cont(ctx0, mixed_t), n_embd, n_tokens);
    ggml_tensor * feature35 = build_lora_mm(l.ple_v3_output, mixed);

    // PyTorch uses RMS(hidden) per token as a detached scale.  At inference
    // detaching is irrelevant; compute sqrt(mean(hidden^2)) explicitly.
    ggml_tensor * hidden_rms = ggml_sqrt(ctx0, ggml_scale(ctx0,
            ggml_sum_rows(ctx0, ggml_sqr(ctx0, f32(hidden))), 1.0f / (float) n_embd));
    ggml_tensor * delta = ggml_mul(ctx0, feature35, hidden_rms);
    delta = ggml_mul(ctx0, delta, f32(l.ple_v3_residual_budget));
    delta = ggml_mul(ctx0, delta, f32(l.ple_v3_alpha));
    // Reuse --ngram-gate as an inference-only V3 strength multiplier.  This
    // is intentionally outside the learned adapter: 0 is an exact base-model
    // control, while intermediate values allow generation-stability A/B tests
    // without rewriting the multi-gigabyte GGUF.
    delta = ggml_scale(ctx0, delta, hparams.qwen35_ngram_gate);
    cb(delta, "qwen35_ple_v3_delta", il);
    return delta;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35::graph::build_inp_ngram(
        const llama_kv_cache_context * mctx) {
    auto input = std::make_unique<llm_graph_input_qwen35_ngram>(
            static_cast<const llama_model_qwen35 &>(model), mctx);
    input->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32,
            hparams.ple_n_heads * n_tokens);
    ggml_set_input(input->rows);
    ggml_tensor * rows = input->rows;
    res->add_input(std::move(input));

    // This is the same flat PLE gather used by qwen4exp.  Keeping the table
    // as a regular GGUF tensor lets the loader mmap it and avoids putting the
    // Flash-Next table in VRAM until a backend explicitly needs a page.
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * hparams.ple_n_heads,
            n_tokens);
    cb(emb, "qwen35_ngram_emb", -1);
    return emb;
}

ggml_tensor * llama_model_qwen35::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply MRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);

    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = ggml_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = ggml_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // if head keys and value keys are different, repeat to force tensors into matching shapes
    // note: need explicit repeat only if we are not using the fused GDN.
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_tokens, n_seqs, n_heads * head_dim]
    ggml_tensor * final_output = ggml_reshape_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens, n_seqs);
    cb(final_output, "final_output", il);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    // Reshape back to original dimensions
    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens * n_seqs);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

    cur = build_ffn(cur,
        model.layers[il].ffn_up, NULL, model.layers[il].ffn_up_s,
        model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
        model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
        NULL,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "ffn_out", il);

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 dense series
llama_model_qwen35::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35 MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // hparams.n_layer includes both main model layers and MTP layers. The MTP
    // layer is stored immediately after the main layers in model.layers[].
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens);
    ggml_set_input(inp->h);
    ggml_set_name(inp->h, "mtp_h_input");

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat, layer.nextn.eh_proj_s);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    ggml_tensor * Qcur_full = build_lora_mm(layer.wq, cur, layer.wq_s);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    ggml_tensor * Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    ggml_tensor * Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = build_ffn(cur,
            layer.ffn_up,   nullptr, layer.ffn_up_s,
            layer.ffn_gate, nullptr, layer.ffn_gate_s,
            layer.ffn_down, nullptr, layer.ffn_down_s,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35 MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model.output_s;
    GGML_ASSERT(head_w && "QWEN35 MTP: missing LM head (nextn.shared_head_head or model.output)");
    cur = build_lora_mm(head_w, cur, head_s);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
