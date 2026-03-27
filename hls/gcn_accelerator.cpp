#include "gcn_accelerator.h"
#include <hls_math.h>

// ─── ReLU Activation ─────────────────────────────────────────────────────────
static inline fp32_t relu(fp32_t x) { return (x > 0.0f) ? x : 0.0f; }

// ─── BRAM Feature Cache ───────────────────────────────────────────────────────
// Prefetches hot node features into on-chip BRAM to reduce off-chip DDR traffic.
void bram_feature_cache(
    NodeFeature    global_features[MAX_NODES],
    NodeFeature    cache[BRAM_CACHE_SIZE],
    int*           cache_index,
    int            num_nodes
) {
#pragma HLS INLINE off
#pragma HLS RESOURCE variable=cache core=RAM_2P_BRAM

    int limit = (num_nodes < BRAM_CACHE_SIZE) ? num_nodes : BRAM_CACHE_SIZE;
    CACHE_FILL: for (int i = 0; i < limit; i++) {
#pragma HLS PIPELINE II=1
        cache[i] = global_features[i];
    }
    *cache_index = limit;
}

// ─── Sparse Message Passing ───────────────────────────────────────────────────
// Iterates over edges; skips edges whose weight is below the prune threshold.
void sparse_message_passing(
    NodeFeature    features[MAX_NODES],
    EdgeEntry      edges[MAX_EDGES],
    fp32_t         aggregated[MAX_NODES][FEATURE_DIM],
    int            num_nodes,
    int            num_edges,
    float          threshold
) {
#pragma HLS INLINE off

    // Zero-initialize aggregation buffer
    INIT_NODES: for (int n = 0; n < num_nodes; n++) {
#pragma HLS PIPELINE II=1
        INIT_FEATS: for (int f = 0; f < FEATURE_DIM; f++) {
            aggregated[n][f] = 0.0f;
        }
    }

    // Accumulate neighbor features (pruned sparse)
    EDGE_LOOP: for (int e = 0; e < num_edges; e++) {
#pragma HLS PIPELINE II=1
        EdgeEntry edge = edges[e];

        // Pruning: skip low-weight edges
        if ((float)edge.weight < threshold) continue;

        int src = edge.src;
        int dst = edge.dst;
        fp16_t w = edge.weight;

        FEAT_ACC: for (int f = 0; f < FEATURE_DIM; f++) {
#pragma HLS UNROLL factor=8
            aggregated[dst][f] += (fp32_t)(features[src].data[f] * w);
        }
    }
}

// ─── Mixed-Precision Matrix Multiply ─────────────────────────────────────────
// Input/weights in FP16; accumulation in FP32 to preserve numerical precision.
void mixed_precision_matmul(
    fp32_t         input[MAX_NODES][FEATURE_DIM],
    fp16_t         weights[FEATURE_DIM][HIDDEN_DIM],
    fp32_t         output[MAX_NODES][HIDDEN_DIM],
    int            rows,
    int            in_dim,
    int            out_dim
) {
#pragma HLS INLINE off
#pragma HLS RESOURCE variable=weights core=RAM_2P_BRAM

    ROW_LOOP: for (int r = 0; r < rows; r++) {
        COL_LOOP: for (int c = 0; c < out_dim; c++) {
#pragma HLS PIPELINE II=1
            fp32_t acc = 0.0f;
            K_LOOP: for (int k = 0; k < in_dim; k++) {
#pragma HLS UNROLL factor=4
                // FP16 → FP32 promotion for accumulation
                acc += input[r][k] * (fp32_t)weights[k][c];
            }
            output[r][c] = relu(acc);
        }
    }
}

// ─── Top-Level Accelerator ────────────────────────────────────────────────────
void gcn_accelerator(
    NodeFeature    node_features[MAX_NODES],
    EdgeEntry      edge_list[MAX_EDGES],
    fp16_t         weight_h[FEATURE_DIM][HIDDEN_DIM],
    fp16_t         weight_o[HIDDEN_DIM][OUTPUT_DIM],
    fp32_t         output[MAX_NODES][OUTPUT_DIM],
    int            num_nodes,
    int            num_edges,
    float          prune_threshold
) {
#pragma HLS INTERFACE m_axi port=node_features  offset=slave bundle=mem0
#pragma HLS INTERFACE m_axi port=edge_list      offset=slave bundle=mem1
#pragma HLS INTERFACE m_axi port=weight_h       offset=slave bundle=mem2
#pragma HLS INTERFACE m_axi port=weight_o       offset=slave bundle=mem3
#pragma HLS INTERFACE m_axi port=output         offset=slave bundle=mem4
#pragma HLS INTERFACE s_axilite port=num_nodes
#pragma HLS INTERFACE s_axilite port=num_edges
#pragma HLS INTERFACE s_axilite port=prune_threshold
#pragma HLS INTERFACE s_axilite port=return

    // On-chip BRAM cache for hot node features
    static NodeFeature feature_cache[BRAM_CACHE_SIZE];
#pragma HLS RESOURCE variable=feature_cache core=RAM_2P_BRAM

    // Intermediate buffers
    static fp32_t aggregated[MAX_NODES][FEATURE_DIM];
    static fp32_t hidden[MAX_NODES][HIDDEN_DIM];

    int cache_idx = 0;

    // Stage 1: Prefetch features to BRAM
    bram_feature_cache(node_features, feature_cache, &cache_idx, num_nodes);

    // Stage 2: Sparse message passing (with pruning)
    sparse_message_passing(
        node_features, edge_list, aggregated,
        num_nodes, num_edges, prune_threshold
    );

    // Stage 3: Layer 1 — Aggregated features × W_hidden (FP16 × FP32 acc)
    mixed_precision_matmul(
        aggregated, weight_h, hidden,
        num_nodes, FEATURE_DIM, HIDDEN_DIM
    );

    // Stage 4: Layer 2 — Hidden × W_output
    mixed_precision_matmul(
        hidden, weight_o, output,
        num_nodes, HIDDEN_DIM, OUTPUT_DIM
    );
}
