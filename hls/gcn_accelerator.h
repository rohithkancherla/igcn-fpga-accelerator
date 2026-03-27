#ifndef GCN_ACCELERATOR_H
#define GCN_ACCELERATOR_H

#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_stream.h>

// ─── Precision Typedefs ──────────────────────────────────────────────────────
typedef ap_fixed<16, 6>  fp16_t;   // FP16 feature/weight representation
typedef ap_int<8>        int8_t;   // INT8 quantized weights
typedef float            fp32_t;   // FP32 accumulator

// ─── Dimensions (configurable per dataset) ────────────────────────────────────
#define MAX_NODES       20000
#define MAX_EDGES       50000
#define FEATURE_DIM     500
#define HIDDEN_DIM      256
#define OUTPUT_DIM      7          // Max classes (Cora)
#define BRAM_CACHE_SIZE 4096       // On-chip feature cache size (entries)

// ─── Pruning / Threshold ─────────────────────────────────────────────────────
#define DEFAULT_THRESHOLD  0.5f
#define THRESHOLD_STEP     0.05f
#define MAX_THRESHOLD      0.95f

// ─── Structs ─────────────────────────────────────────────────────────────────
struct EdgeEntry {
    ap_uint<16> src;
    ap_uint<16> dst;
    fp16_t      weight;
};

struct NodeFeature {
    fp16_t data[FEATURE_DIM];
};

// ─── Top-Level Function ───────────────────────────────────────────────────────
void gcn_accelerator(
    NodeFeature    node_features[MAX_NODES],
    EdgeEntry      edge_list[MAX_EDGES],
    fp16_t         weight_h[FEATURE_DIM][HIDDEN_DIM],
    fp16_t         weight_o[HIDDEN_DIM][OUTPUT_DIM],
    fp32_t         output[MAX_NODES][OUTPUT_DIM],
    int            num_nodes,
    int            num_edges,
    float          prune_threshold
);

// ─── Sub-module Declarations ─────────────────────────────────────────────────
void sparse_message_passing(
    NodeFeature    features[MAX_NODES],
    EdgeEntry      edges[MAX_EDGES],
    fp32_t         aggregated[MAX_NODES][FEATURE_DIM],
    int            num_nodes,
    int            num_edges,
    float          threshold
);

void mixed_precision_matmul(
    fp32_t         input[MAX_NODES][FEATURE_DIM],
    fp16_t         weights[FEATURE_DIM][HIDDEN_DIM],
    fp32_t         output[MAX_NODES][HIDDEN_DIM],
    int            rows,
    int            in_dim,
    int            out_dim
);

void bram_feature_cache(
    NodeFeature    global_features[MAX_NODES],
    NodeFeature    cache[BRAM_CACHE_SIZE],
    int*           cache_index,
    int            num_nodes
);

#endif // GCN_ACCELERATOR_H
