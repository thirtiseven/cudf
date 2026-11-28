/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/whole_stage_jit.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda.h>
#include <cuda/functional>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <nvJitLink.h>
#include <nvrtc.h>
#include <thrust/scan.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace CUDF_EXPORT cudf {
namespace whole_stage {

namespace {

constexpr uint64_t kMaxLutSpan = 2097152ULL;  // 8 MiB max L2 direct-address LUT

// Dynamic CUDA driver API loader so libcudf does not introduce a hard link dependency on libcuda.
struct WholeStageDriverApi {
  using fn_mod_load   = CUresult (*)(CUmodule*, void const*);
  using fn_mod_unload = CUresult (*)(CUmodule);
  using fn_mod_func   = CUresult (*)(CUfunction*, CUmodule, char const*);
  using fn_launch     = CUresult (*)(CUfunction,
                                 unsigned int,
                                 unsigned int,
                                 unsigned int,
                                 unsigned int,
                                 unsigned int,
                                 unsigned int,
                                 unsigned int,
                                 CUstream,
                                 void**,
                                 void**);

  fn_mod_load mod_load{nullptr};
  fn_mod_unload mod_unload{nullptr};
  fn_mod_func mod_func{nullptr};
  fn_launch launch{nullptr};

  static WholeStageDriverApi const& get()
  {
    static WholeStageDriverApi api = []() {
      WholeStageDriverApi a{};
      void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
      if (h == nullptr) { h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL); }
      CUDF_EXPECTS(h != nullptr, "whole_stage_jit: unable to dlopen libcuda.so");
      a.mod_load   = reinterpret_cast<fn_mod_load>(dlsym(h, "cuModuleLoadData"));
      a.mod_unload = reinterpret_cast<fn_mod_unload>(dlsym(h, "cuModuleUnload"));
      a.mod_func   = reinterpret_cast<fn_mod_func>(dlsym(h, "cuModuleGetFunction"));
      a.launch     = reinterpret_cast<fn_launch>(dlsym(h, "cuLaunchKernel"));
      CUDF_EXPECTS(a.mod_load && a.mod_unload && a.mod_func && a.launch,
                   "whole_stage_jit: missing CUDA driver symbols");
      return a;
    }();
    return api;
  }
};

// ---------------- Broadcast Probe Table Kernels (L2 Direct LUT + 1:N Chained Hash) ----------------

__device__ __forceinline__ uint64_t ws_mix64(uint64_t k)
{
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33;
  return k;
}

__device__ __forceinline__ bool raw_bit_valid(uint32_t const* mask, uint32_t off, uint32_t row)
{
  if (mask == nullptr) { return true; }
  uint32_t const b = row + off;
  return ((mask[b >> 5] >> (b & 31u)) & 1u) != 0u;
}

__global__ void ws_minmax_keys_kernel(void const* data,
                                      uint32_t const* mask,
                                      uint32_t off,
                                      uint8_t is_i64,
                                      int32_t nrows,
                                      int64_t* out_min,
                                      int64_t* out_max,
                                      uint32_t* out_valid_cnt)
{
  int64_t lmin  = LLONG_MAX;
  int64_t lmax  = LLONG_MIN;
  uint32_t lcnt = 0;
  for (int32_t r = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x); r < nrows;
       r += static_cast<int32_t>(gridDim.x * blockDim.x)) {
    if (!raw_bit_valid(mask, off, static_cast<uint32_t>(r))) { continue; }
    int64_t const v = is_i64 ? static_cast<int64_t const*>(data)[r + off]
                             : static_cast<int64_t>(static_cast<int32_t const*>(data)[r + off]);
    if (v < lmin) lmin = v;
    if (v > lmax) lmax = v;
    ++lcnt;
  }
  using BlockReduce = cub::BlockReduce<int64_t, 256>;
  __shared__ typename BlockReduce::TempStorage ts_min;
  __shared__ typename BlockReduce::TempStorage ts_max;
  __shared__ typename cub::BlockReduce<uint32_t, 256>::TempStorage ts_cnt;
  int64_t const bmin  = BlockReduce(ts_min).Reduce(lmin, cuda::minimum<>{});
  int64_t const bmax  = BlockReduce(ts_max).Reduce(lmax, cuda::maximum<>{});
  uint32_t const bcnt = cub::BlockReduce<uint32_t, 256>(ts_cnt).Sum(lcnt);
  if (threadIdx.x == 0 && bcnt > 0) {
    atomicMin(reinterpret_cast<unsigned long long*>(out_min), static_cast<unsigned long long>(bmin));
    // Signed atomicMax via signed-to-unsigned offset handled in two-step below for general int64
    atomicAdd(out_valid_cnt, bcnt);
    // Use CAS loop for exact signed int64 min/max
    auto* pmin = reinterpret_cast<unsigned long long*>(out_min);
    unsigned long long old_v = *pmin;
    while (bmin < static_cast<int64_t>(old_v)) {
      unsigned long long prev = atomicCAS(pmin, old_v, static_cast<unsigned long long>(bmin));
      if (prev == old_v) break;
      old_v = prev;
    }
    auto* pmax = reinterpret_cast<unsigned long long*>(out_max);
    old_v      = *pmax;
    while (bmax > static_cast<int64_t>(old_v)) {
      unsigned long long prev = atomicCAS(pmax, old_v, static_cast<unsigned long long>(bmax));
      if (prev == old_v) break;
      old_v = prev;
    }
  }
}

__global__ void ws_build_lut_kernel(void const* data,
                                    uint32_t const* mask,
                                    uint32_t off,
                                    uint8_t is_i64,
                                    int32_t nrows,
                                    int64_t lut_min,
                                    int32_t* lut,
                                    uint32_t* dup_flag)
{
  for (int32_t r = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x); r < nrows;
       r += static_cast<int32_t>(gridDim.x * blockDim.x)) {
    if (!raw_bit_valid(mask, off, static_cast<uint32_t>(r))) { continue; }
    int64_t const v = is_i64 ? static_cast<int64_t const*>(data)[r + off]
                             : static_cast<int64_t>(static_cast<int32_t const*>(data)[r + off]);
    uint64_t const idx = static_cast<uint64_t>(v - lut_min);
    int32_t const prev = atomicCAS(&lut[idx], -1, r);
    if (prev != -1) { *dup_flag = 1u; }
  }
}

__global__ void ws_build_hash_kernel(void const* data,
                                     uint32_t const* mask,
                                     uint32_t off,
                                     uint8_t is_i64,
                                     int32_t nrows,
                                     uint32_t ht_mask,
                                     int64_t* ht_keys,
                                     int32_t* ht_head,
                                     int32_t* ht_next)
{
  constexpr long long kEmpty = LLONG_MIN;
  for (int32_t r = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x); r < nrows;
       r += static_cast<int32_t>(gridDim.x * blockDim.x)) {
    if (!raw_bit_valid(mask, off, static_cast<uint32_t>(r))) { continue; }
    int64_t const k = is_i64 ? static_cast<int64_t const*>(data)[r + off]
                             : static_cast<int64_t>(static_cast<int32_t const*>(data)[r + off]);
    uint32_t slot   = static_cast<uint32_t>(ws_mix64(static_cast<uint64_t>(k))) & ht_mask;
    while (true) {
      int64_t const prev = static_cast<int64_t>(atomicCAS(
        reinterpret_cast<unsigned long long*>(&ht_keys[slot]),
        static_cast<unsigned long long>(kEmpty),
        static_cast<unsigned long long>(k)));
      if (prev == kEmpty || prev == k) {
        int32_t const old_h = atomicExch(&ht_head[slot], r);
        ht_next[r]          = old_h;
        break;
      }
      slot = (slot + 1u) & ht_mask;
    }
  }
}

// ---------------- Native Whole-Stage GPU Open-Addressing Hash-Agg Compaction Kernels ----------------

struct alignas(8) WsStageArgs {
  col_source_desc fact_cols[kMaxStageFactCols];
  device_probe_table dims[kMaxStageDims];
  col_source_desc dim_cols[kMaxStageDimCols];
  uint32_t num_rows;
  uint32_t num_fact_cols;
  uint32_t num_dims;
  uint32_t num_dim_cols;
  uint32_t num_group_keys;
  uint32_t num_aggs;
  uint32_t ht_mask;       // capacity - 1 (power of 2)
  uint32_t ht_max_load;   // 65% of capacity
  // Native Open-Addressing Hash-Agg Sink device buffers
  uint32_t* ht_state;     // 0 = empty, 1 = claiming, 2 = occupied
  uint64_t* ht_keys;      // [capacity * nk]
  uint16_t* ht_null_bits; // [capacity] (bit k = 1 if group key k is NULL)
  double* ht_f64;         // [capacity * num_aggs]
  long long* ht_i64;      // [capacity * num_aggs]
  unsigned long long* ht_cnt;  // [capacity * num_aggs]
  uint32_t* ht_used_cnt;  // scalar count of claimed groups
  uint32_t* overflow_flag;
  uint32_t* row_progress; // [num_rows] count of already-emitted 1:N matches (0xFFFFFFFFu = row done)
  uint64_t const_bits[kMaxStageConsts];  // parameterized literal pool (int64 / bit-cast double)
};

__global__ void ws_init_hash_agg_kernel(uint32_t capacity,
                                        uint32_t num_aggs,
                                        uint8_t const* agg_kinds,
                                        uint32_t* ht_state,
                                        double* ht_f64,
                                        long long* ht_i64,
                                        unsigned long long* ht_cnt)
{
  for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < capacity;
       s += gridDim.x * blockDim.x) {
    ht_state[s] = 0u;
    for (uint32_t a = 0; a < num_aggs; ++a) {
      uint32_t const off = s * num_aggs + a;
      uint8_t const k    = agg_kinds[a];
      ht_cnt[off]        = 0ULL;
      if (k == 3u) ht_f64[off] = INFINITY;
      else if (k == 4u) ht_f64[off] = -INFINITY;
      else if (k == 7u) reinterpret_cast<long long*>(ht_f64)[off] = 0LL;
      else ht_f64[off] = 0.0;
      if (k == 5u) ht_i64[off] = LLONG_MAX;
      else if (k == 6u) ht_i64[off] = LLONG_MIN;
      else ht_i64[off] = 0LL;
    }
  }
}

__global__ void ws_mark_occupied_kernel(uint32_t const* ht_state,
                                        uint32_t capacity,
                                        uint32_t* out_flags)
{
  for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < capacity;
       s += gridDim.x * blockDim.x) {
    out_flags[s] = (ht_state[s] == 2u) ? 1u : 0u;
  }
}

__global__ void ws_compact_slots_kernel(uint32_t const* ht_state,
                                        uint32_t const* scan_offs,
                                        uint32_t capacity,
                                        uint32_t* occupied_slots)
{
  for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < capacity;
       s += gridDim.x * blockDim.x) {
    if (ht_state[s] == 2u) { occupied_slots[scan_offs[s]] = s; }
  }
}

template <typename T>
__global__ void ws_extract_key_col_kernel(uint32_t const* occupied_slots,
                                          uint32_t n_occ,
                                          uint64_t const* ht_keys,
                                          uint16_t const* ht_null_bits,
                                          uint32_t num_keys,
                                          uint32_t key_idx,
                                          T* out_data,
                                          uint32_t* out_null_mask,
                                          uint32_t* out_null_cnt)
{
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_occ;
       i += gridDim.x * blockDim.x) {
    uint32_t const s   = occupied_slots[i];
    bool const is_null = ((ht_null_bits[s] >> key_idx) & 1u) != 0u;
    out_data[i]        = is_null ? static_cast<T>(0)
                                 : static_cast<T>(static_cast<int64_t>(ht_keys[static_cast<size_t>(s) * num_keys + key_idx]));
    if (out_null_mask != nullptr) {
      if (!is_null) {
        atomicOr(&out_null_mask[i >> 5], 1u << (i & 31u));
      } else {
        atomicAdd(out_null_cnt, 1u);
      }
    }
  }
}

__global__ void ws_extract_agg_f64_kernel(uint32_t const* occupied_slots,
                                          uint32_t n_occ,
                                          double const* ht_f64,
                                          unsigned long long const* ht_cnt,
                                          uint32_t num_aggs,
                                          uint32_t agg_idx,
                                          double* out_data,
                                          uint32_t* out_null_mask,
                                          uint32_t* out_null_cnt)
{
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_occ;
       i += gridDim.x * blockDim.x) {
    uint32_t const s   = occupied_slots[i];
    uint32_t const off = s * num_aggs + agg_idx;
    bool const valid   = ht_cnt[off] > 0ULL;
    out_data[i]        = valid ? ht_f64[off] : 0.0;
    if (valid) {
      atomicOr(&out_null_mask[i >> 5], 1u << (i & 31u));
    } else {
      atomicAdd(out_null_cnt, 1u);
    }
  }
}

__global__ void ws_extract_agg_i64_kernel(uint32_t const* occupied_slots,
                                          uint32_t n_occ,
                                          long long const* ht_i64,
                                          unsigned long long const* ht_cnt,
                                          uint32_t num_aggs,
                                          uint32_t agg_idx,
                                          uint8_t is_count,
                                          int64_t* out_data,
                                          uint32_t* out_null_mask,
                                          uint32_t* out_null_cnt)
{
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_occ;
       i += gridDim.x * blockDim.x) {
    uint32_t const s   = occupied_slots[i];
    uint32_t const off = s * num_aggs + agg_idx;
    if (is_count) {
      out_data[i] = static_cast<int64_t>(ht_cnt[off]);
      atomicOr(&out_null_mask[i >> 5], 1u << (i & 31u));
    } else {
      bool const valid = ht_cnt[off] > 0ULL;
      out_data[i]      = valid ? static_cast<int64_t>(ht_i64[off]) : 0LL;
      if (valid) {
        atomicOr(&out_null_mask[i >> 5], 1u << (i & 31u));
      } else {
        atomicAdd(out_null_cnt, 1u);
      }
    }
  }
}

__global__ void ws_extract_agg_i128_kernel(uint32_t const* occupied_slots,
                                           uint32_t n_occ,
                                           long long const* ht_lo,
                                           long long const* ht_hi,
                                           unsigned long long const* ht_cnt,
                                           uint32_t num_aggs,
                                           uint32_t agg_idx,
                                           __int128* out_data,
                                           uint32_t* out_null_mask,
                                           uint32_t* out_null_cnt)
{
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_occ;
       i += gridDim.x * blockDim.x) {
    uint32_t const s   = occupied_slots[i];
    uint32_t const off = s * num_aggs + agg_idx;
    bool const valid   = ht_cnt[off] > 0ULL;
    if (valid) {
      unsigned __int128 lo = static_cast<unsigned long long>(ht_lo[off]);
      unsigned __int128 hi = static_cast<unsigned long long>(ht_hi[off]);
      out_data[i]          = static_cast<__int128>((hi << 64) | lo);
      atomicOr(&out_null_mask[i >> 5], 1u << (i & 31u));
    } else {
      out_data[i] = 0;
      atomicAdd(out_null_cnt, 1u);
    }
  }
}

// ---------------- Standalone Generic FSST Decode-to-Register Filter Kernel (Phase 2!) ----------------

__device__ __forceinline__ uint64_t fsst_read_offset(void const* offs, uint8_t width, uint32_t idx)
{
  if (width == 1u) return static_cast<uint64_t>(static_cast<uint8_t const*>(offs)[idx]);
  if (width == 2u) return static_cast<uint64_t>(static_cast<uint16_t const*>(offs)[idx]);
  if (width == 4u) return static_cast<uint64_t>(static_cast<uint32_t const*>(offs)[idx]);
  return static_cast<uint64_t const*>(offs)[idx];
}

__device__ __forceinline__ bool fsst_eval_predicate_dev(col_source_desc const& c,
                                                        uint32_t row,
                                                        uint8_t op_kind,
                                                        uint8_t const* lit,
                                                        uint32_t lit_len)
{
  uint64_t const c_beg = fsst_read_offset(c.fsst_offsets, c.elem_width, row);
  uint64_t const c_end = fsst_read_offset(c.fsst_offsets, c.elem_width, row + 1u);
  uint8_t const* codes = c.fsst_codes;
  uint64_t const* syms = c.fsst_symbols;
  uint8_t const* slens = c.fsst_sym_lens;

  // Register-only streaming match (ZERO HBM string allocation!).
  // For EQ (0) and STARTS_WITH (1): early-exit on the VERY FIRST mismatched byte!
  if (op_kind == 0u || op_kind == 1u) {
    uint32_t pos = 0u;
    uint64_t ci  = c_beg;
    while (ci < c_end) {
      uint8_t const code = codes[ci++];
      if (code == 255u) {
        if (ci >= c_end) break;
        uint8_t const b = codes[ci++];
        if (pos < lit_len) {
          if (b != lit[pos]) return false;
          ++pos;
        } else if (op_kind == 0u) {
          return false;
        } else {
          return true;
        }
      } else {
        uint64_t sym       = syms[code];
        uint32_t const sl  = slens[code];
        for (uint32_t j = 0u; j < sl; ++j) {
          uint8_t const b = static_cast<uint8_t>((sym >> (j * 8u)) & 0xFFu);
          if (pos < lit_len) {
            if (b != lit[pos]) return false;
            ++pos;
          } else if (op_kind == 0u) {
            return false;
          } else {
            return true;
          }
        }
      }
      if (op_kind == 1u && pos == lit_len) { return true; }
    }
    return (pos == lit_len);
  }

  // CONTAINS (2) / NOT_CONTAINS (3): streaming KMP-free sliding register window (up to 64B lit)
  if (lit_len == 0u) { return (op_kind == 2u); }
  uint8_t win[64];
  uint32_t wcnt = 0u;
  uint32_t wpos = 0u;
  uint64_t ci   = c_beg;
  bool matched  = false;

  auto push_byte = [&](uint8_t b) {
    if (matched) return;
    if (lit_len <= 64u) {
      win[wpos] = b;
      wpos      = (wpos + 1u == lit_len) ? 0u : (wpos + 1u);
      if (wcnt < lit_len) {
        ++wcnt;
        if (wcnt < lit_len) return;
      }
      if (b == lit[lit_len - 1u]) {
        bool ok = true;
        for (uint32_t k = 0u; k < lit_len; ++k) {
          uint32_t const idx = (wpos + k >= lit_len) ? (wpos + k - lit_len) : (wpos + k);
          if (win[idx] != lit[k]) {
            ok = false;
            break;
          }
        }
        if (ok) matched = true;
      }
    }
  };

  while (ci < c_end && !matched) {
    uint8_t const code = codes[ci++];
    if (code == 255u) {
      if (ci >= c_end) break;
      push_byte(codes[ci++]);
    } else {
      uint64_t const sym = syms[code];
      uint32_t const sl  = slens[code];
      for (uint32_t j = 0u; j < sl && !matched; ++j) {
        push_byte(static_cast<uint8_t>((sym >> (j * 8u)) & 0xFFu));
      }
    }
  }
  return (op_kind == 2u) ? matched : !matched;
}

__global__ void ws_fsst_filter_kernel(col_source_desc src,
                                      uint8_t op_kind,
                                      uint8_t const* lit,
                                      uint32_t lit_len,
                                      uint8_t* out_bool)
{
  for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r < src.num_rows;
       r += gridDim.x * blockDim.x) {
    if (src.has_nulls && !raw_bit_valid(src.null_mask, src.col_offset, r)) {
      out_bool[r] = 0u;
    } else {
      out_bool[r] = fsst_eval_predicate_dev(src, r, op_kind, lit, lit_len) ? 1u : 0u;
    }
  }
}

}  // namespace

// ---------------- Shared NVRTC Whole-Stage Device Preamble ----------------
// Exposes pluggable Sources (RAW, DICT, LSHF_FOR256, VORTEX_BITPACKED_FOR, VORTEX_ALP, VORTEX_FSST),
// BroadcastProbe (L2 LUT / 1:N Chained Hash), and Native Open-Addressing Hash-Agg Sink primitives!

std::string const& whole_stage_device_preamble()
{
  static std::string const kPreamble = R"CUDA(
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

#define WS_MAX_FACT_COLS 24
#define WS_MAX_DIMS 6
#define WS_MAX_DIM_COLS 24
#define WS_MAX_GROUP_KEYS 12
#define WS_MAX_CONSTS 64

struct __align__(8) WsColSource {
  uint8_t kind;
  uint8_t has_nulls;
  uint8_t elem_width;
  uint8_t bit_width;
  uint32_t col_offset;
  const void* raw_ptr;
  const uint32_t* null_mask;
  const int64_t* min_vals;
  const uint8_t* bit_widths;
  const uint32_t* blk_word_offs;
  const uint64_t* packed_words;
  const int32_t* dict_remap;
  int64_t for_ref_val;
  double inv_scale;
  const uint64_t* fsst_symbols;
  const uint8_t* fsst_sym_lens;
  const uint8_t* fsst_codes;
  const void* fsst_offsets;
  uint32_t num_rows;
  uint32_t extra_flags;
};

struct __align__(8) WsProbeTable {
  const int32_t* lut;
  int64_t lut_min;
  uint64_t lut_span;
  const int64_t* ht_keys;
  const int32_t* ht_head;
  const int32_t* ht_next;
  uint32_t ht_mask;
  uint8_t mode;
  uint8_t key_is_i64;
  uint8_t pad[2];
};

struct __align__(8) WsStageArgs {
  WsColSource fact_cols[WS_MAX_FACT_COLS];
  WsProbeTable dims[WS_MAX_DIMS];
  WsColSource dim_cols[WS_MAX_DIM_COLS];
  uint32_t num_rows;
  uint32_t num_fact_cols;
  uint32_t num_dims;
  uint32_t num_dim_cols;
  uint32_t num_group_keys;
  uint32_t num_aggs;
  uint32_t ht_mask;
  uint32_t ht_max_load;
  uint32_t* ht_state;
  uint64_t* ht_keys;
  uint16_t* ht_null_bits;
  double* ht_f64;
  long long* ht_i64;
  unsigned long long* ht_cnt;
  uint32_t* ht_used_cnt;
  uint32_t* overflow_flag;
  uint32_t* row_progress;
  uint64_t const_bits[WS_MAX_CONSTS];
};

__device__ __forceinline__ int64_t ws_const_i64(const uint64_t* cp, uint32_t idx) {
  return (int64_t)cp[idx];
}
__device__ __forceinline__ int32_t ws_const_i32(const uint64_t* cp, uint32_t idx) {
  return (int32_t)(int64_t)cp[idx];
}
__device__ __forceinline__ double ws_const_f64(const uint64_t* cp, uint32_t idx) {
  return __longlong_as_double((long long)cp[idx]);
}
__device__ __forceinline__ float ws_const_f32(const uint64_t* cp, uint32_t idx) {
  return (float)__longlong_as_double((long long)cp[idx]);
}

__device__ __forceinline__ bool ws_valid(const WsColSource& c, uint32_t row) {
  if (c.kind == 10u) return c.has_nulls == 0u;  // CONSTANT scalar source: has_nulls=1 => SQL NULL
  if (!c.has_nulls || c.null_mask == nullptr) return true;
  uint32_t bit = row + c.col_offset;
  return ((c.null_mask[bit >> 5] >> (bit & 31u)) & 1u) != 0u;
}

#ifdef WS_ENABLE_FOR256
__device__ __forceinline__ uint32_t ws_ld_u32_u(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
__device__ __forceinline__ uint64_t ws_ld_u64_u(const uint8_t* p) {
  return (uint64_t)ws_ld_u32_u(p) | ((uint64_t)ws_ld_u32_u(p + 4) << 32);
}

__device__ __forceinline__ int64_t ws_unpack_for256(const WsColSource& c, uint32_t row) {
  uint32_t b = row >> 8;
  uint32_t bw = c.bit_widths[b];
  int64_t base = (int64_t)ws_ld_u64_u(((const uint8_t*)c.min_vals) + (size_t)b * 8u);
  if (bw == 0u) return base;
  uint32_t local = row & 255u;
  uint32_t bp = local * bw;
  uint32_t wi = ws_ld_u32_u(((const uint8_t*)c.blk_word_offs) + (size_t)b * 4u) + (bp >> 6);
  uint32_t bo = bp & 63u;
  const uint8_t* pw = (const uint8_t*)c.packed_words;
  uint64_t v = ws_ld_u64_u(pw + (size_t)wi * 8u) >> bo;
  if (bo + bw > 64u) v |= ws_ld_u64_u(pw + (size_t)(wi + 1u) * 8u) << (64u - bo);
  uint64_t mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
  return base + (int64_t)(v & mask);
}
#else
__device__ __forceinline__ int64_t ws_unpack_for256(const WsColSource&, uint32_t) { return 0LL; }
#endif

#ifdef WS_ENABLE_VORTEX_BP
// Exact FastLanes 1024-element random-access register unpacker (zero shared mem, zero HBM write!)
// Matches Vortex fastlanes_common.cuh: INDEX(r, lane) = FL_ORDER[r/8]*16 + (r%8)*128 + lane.
__device__ __forceinline__ int64_t ws_unpack_vortex_bp(const WsColSource& c, uint32_t row) {
  uint32_t bw = (uint32_t)c.bit_width;
  if (bw == 0u) return c.for_ref_val;
  uint32_t chunk = row >> 10;
  uint32_t pos = row & 1023u;
  uint32_t w = (c.extra_flags != 0u) ? c.extra_flags : (uint32_t)c.elem_width;
  if (w == 4u) {
    const uint32_t fl_inv4[4] = {0u, 2u, 1u, 3u};
    uint32_t fl_row = (fl_inv4[(pos >> 5) & 3u] << 3) | (pos >> 7);
    uint32_t lane = pos & 31u;
    uint32_t bp = fl_row * bw;
    uint32_t wi = bp >> 5;
    uint32_t bo = bp & 31u;
    const uint32_t* base = ((const uint32_t*)c.packed_words) + (size_t)chunk * (32u * bw);
    uint32_t v = base[wi * 32u + lane] >> bo;
    if (bo + bw > 32u) v |= base[(wi + 1u) * 32u + lane] << (32u - bo);
    uint32_t mask = (bw == 32u) ? ~0u : ((1u << bw) - 1u);
    return (int64_t)(int32_t)((v & mask) + (uint32_t)c.for_ref_val);
  }
  if (w == 8u) {
    const uint32_t fl_ord[8] = {0u, 4u, 2u, 6u, 1u, 5u, 3u, 7u};
    uint32_t fl_row = (fl_ord[(pos >> 4) & 7u] << 3) | (pos >> 7);
    uint32_t lane = pos & 15u;
    uint32_t bp = fl_row * bw;
    uint32_t wi = bp >> 6;
    uint32_t bo = bp & 63u;
    const uint64_t* base = c.packed_words + (size_t)chunk * (16u * bw);
    uint64_t v = base[wi * 16u + lane] >> bo;
    if (bo + bw > 64u) v |= base[(wi + 1u) * 16u + lane] << (64u - bo);
    uint64_t mask = (bw == 64u) ? ~0ULL : ((1ULL << bw) - 1ULL);
    return (int64_t)((v & mask) + (uint64_t)c.for_ref_val);
  }
  if (w == 2u) {
    uint32_t fl_row = (((pos >> 6) & 1u) << 3) | (pos >> 7);
    uint32_t lane = pos & 63u;
    uint32_t bp = fl_row * bw;
    uint32_t wi = bp >> 4;
    uint32_t bo = bp & 15u;
    const uint16_t* base = ((const uint16_t*)c.packed_words) + (size_t)chunk * (64u * bw);
    uint32_t v = (uint32_t)base[wi * 64u + lane] >> bo;
    if (bo + bw > 16u) v |= (uint32_t)base[(wi + 1u) * 64u + lane] << (16u - bo);
    uint32_t mask = (bw == 16u) ? 0xFFFFu : ((1u << bw) - 1u);
    return (int64_t)(int16_t)((v & mask) + (uint32_t)c.for_ref_val);
  }
  uint32_t fl_row = pos >> 7;
  uint32_t lane = pos & 127u;
  uint32_t bp = fl_row * bw;
  uint32_t wi = bp >> 3;
  uint32_t bo = bp & 7u;
  const uint8_t* base = ((const uint8_t*)c.packed_words) + (size_t)chunk * (128u * bw);
  uint32_t v = (uint32_t)base[wi * 128u + lane] >> bo;
  if (bo + bw > 8u) v |= (uint32_t)base[(wi + 1u) * 128u + lane] << (8u - bo);
  uint32_t mask = (bw == 8u) ? 0xFFu : ((1u << bw) - 1u);
  return (int64_t)(int8_t)((v & mask) + (uint32_t)c.for_ref_val);
}
#else
__device__ __forceinline__ int64_t ws_unpack_vortex_bp(const WsColSource&, uint32_t) { return 0LL; }
#endif

__device__ __forceinline__ int64_t ws_load_i64(const WsColSource& c, uint32_t row) {
  if (c.kind == 10u) return c.for_ref_val;
  if (c.kind == 6u) return ws_unpack_for256(c, row);
  if (c.kind == 7u) return ws_unpack_vortex_bp(c, row);
  uint32_t idx = row + c.col_offset;
  if (c.elem_width == 8u) return ((const int64_t*)c.raw_ptr)[idx];
  if (c.elem_width == 4u) return (int64_t)((const int32_t*)c.raw_ptr)[idx];
  if (c.elem_width == 2u) return (int64_t)((const int16_t*)c.raw_ptr)[idx];
  return (int64_t)((const int8_t*)c.raw_ptr)[idx];
}

__device__ __forceinline__ int32_t ws_load_i32(const WsColSource& c, uint32_t row) {
  if (c.kind == 10u) return (int32_t)c.for_ref_val;
  if (c.kind == 6u) return (int32_t)ws_unpack_for256(c, row);
  if (c.kind == 7u) return (int32_t)ws_unpack_vortex_bp(c, row);
  uint32_t idx = row + c.col_offset;
  int32_t v;
  if (c.kind == 1u) v = (int32_t)((const uint8_t*)c.raw_ptr)[idx];
  else if (c.kind == 2u) v = (int32_t)((const uint16_t*)c.raw_ptr)[idx];
  else if (c.kind == 3u) v = (int32_t)((const int8_t*)c.raw_ptr)[idx];
  else if (c.kind == 4u) v = (int32_t)((const int16_t*)c.raw_ptr)[idx];
  else if (c.elem_width == 4u) v = ((const int32_t*)c.raw_ptr)[idx];
  else if (c.elem_width == 2u) v = (int32_t)((const int16_t*)c.raw_ptr)[idx];
  else if (c.elem_width == 1u) v = (int32_t)((const int8_t*)c.raw_ptr)[idx];
  else v = (int32_t)((const int64_t*)c.raw_ptr)[idx];
  return (c.dict_remap != nullptr) ? c.dict_remap[v] : v;
}

__device__ __forceinline__ double ws_load_f64(const WsColSource& c, uint32_t row) {
  if (c.kind == 10u) return c.inv_scale;
  if (c.kind == 6u) return (double)ws_unpack_for256(c, row) * c.inv_scale;
  if (c.kind == 7u || c.kind == 8u) return (double)ws_unpack_vortex_bp(c, row) * c.inv_scale;
  uint32_t idx = row + c.col_offset;
  if (c.elem_width == 8u) return ((const double*)c.raw_ptr)[idx];
  return (double)((const float*)c.raw_ptr)[idx];
}

__device__ __forceinline__ float ws_load_f32(const WsColSource& c, uint32_t row) {
  if (c.kind == 10u) return (float)c.inv_scale;
  if (c.kind == 6u) return (float)((double)ws_unpack_for256(c, row) * c.inv_scale);
  if (c.kind == 7u || c.kind == 8u) return (float)((double)ws_unpack_vortex_bp(c, row) * c.inv_scale);
  return ((const float*)c.raw_ptr)[row + c.col_offset];
}

#ifdef WS_ENABLE_FSST
// Generic FSST Decode-to-Register ByteStream (early-exit prefix/eq + compressed eq + streaming contains)
__device__ __forceinline__ uint64_t ws_fsst_off(const WsColSource& c, uint32_t idx) {
  if (c.elem_width == 1u) return (uint64_t)((const uint8_t*)c.fsst_offsets)[idx];
  if (c.elem_width == 2u) return (uint64_t)((const uint16_t*)c.fsst_offsets)[idx];
  if (c.elem_width == 4u) return (uint64_t)((const uint32_t*)c.fsst_offsets)[idx];
  return ((const uint64_t*)c.fsst_offsets)[idx];
}

__device__ __forceinline__ bool ws_fsst_starts_with(const WsColSource& c, uint32_t row,
                                                     const char* lit, uint32_t lit_len) {
  uint64_t ci = ws_fsst_off(c, row), ce = ws_fsst_off(c, row + 1u);
  uint32_t pos = 0u;
  while (ci < ce && pos < lit_len) {
    uint8_t code = c.fsst_codes[ci++];
    if (code == 255u) {
      if (ci >= ce) return false;
      if (c.fsst_codes[ci++] != (uint8_t)lit[pos++]) return false;
    } else {
      uint64_t sym = c.fsst_symbols[code];
      uint32_t sl = c.fsst_sym_lens[code];
      for (uint32_t j = 0u; j < sl && pos < lit_len; ++j) {
        if ((uint8_t)((sym >> (j * 8u)) & 0xFFu) != (uint8_t)lit[pos++]) return false;
      }
    }
  }
  return pos == lit_len;
}

__device__ __forceinline__ bool ws_fsst_equals(const WsColSource& c, uint32_t row,
                                                const char* lit, uint32_t lit_len) {
  uint64_t ci = ws_fsst_off(c, row), ce = ws_fsst_off(c, row + 1u);
  uint32_t pos = 0u;
  while (ci < ce) {
    uint8_t code = c.fsst_codes[ci++];
    if (code == 255u) {
      if (ci >= ce || pos >= lit_len) return false;
      if (c.fsst_codes[ci++] != (uint8_t)lit[pos++]) return false;
    } else {
      uint64_t sym = c.fsst_symbols[code];
      uint32_t sl = c.fsst_sym_lens[code];
      if (pos + sl > lit_len) return false;
      for (uint32_t j = 0u; j < sl; ++j) {
        if ((uint8_t)((sym >> (j * 8u)) & 0xFFu) != (uint8_t)lit[pos++]) return false;
      }
    }
  }
  return pos == lit_len;
}

__device__ __forceinline__ bool ws_fsst_codes_equals(const WsColSource& c, uint32_t row,
                                                      const uint8_t* enc_lit, uint32_t enc_len) {
  uint64_t ci = ws_fsst_off(c, row), ce = ws_fsst_off(c, row + 1u);
  if ((ce - ci) != (uint64_t)enc_len) return false;
  for (uint32_t i = 0u; i < enc_len; ++i) {
    if (c.fsst_codes[ci + i] != enc_lit[i]) return false;
  }
  return true;
}

__device__ __forceinline__ bool ws_fsst_contains(const WsColSource& c, uint32_t row,
                                                  const char* lit, uint32_t lit_len) {
  if (lit_len == 0u) return true;
  uint8_t win[64];
  uint32_t wcnt = 0u, wpos = 0u;
  uint64_t ci = ws_fsst_off(c, row), ce = ws_fsst_off(c, row + 1u);
  while (ci < ce) {
    uint8_t code = c.fsst_codes[ci++];
    if (code == 255u) {
      if (ci >= ce) break;
      uint8_t b = c.fsst_codes[ci++];
      win[wpos] = b; wpos = (wpos + 1u == lit_len) ? 0u : (wpos + 1u);
      if (wcnt < lit_len) ++wcnt;
      if (wcnt == lit_len && b == (uint8_t)lit[lit_len - 1u]) {
        bool ok = true;
        for (uint32_t k = 0u; k < lit_len; ++k) {
          uint32_t idx = (wpos + k >= lit_len) ? (wpos + k - lit_len) : (wpos + k);
          if (win[idx] != (uint8_t)lit[k]) { ok = false; break; }
        }
        if (ok) return true;
      }
    } else {
      uint64_t sym = c.fsst_symbols[code];
      uint32_t sl = c.fsst_sym_lens[code];
      for (uint32_t j = 0u; j < sl; ++j) {
        uint8_t b = (uint8_t)((sym >> (j * 8u)) & 0xFFu);
        win[wpos] = b; wpos = (wpos + 1u == lit_len) ? 0u : (wpos + 1u);
        if (wcnt < lit_len) ++wcnt;
        if (wcnt == lit_len && b == (uint8_t)lit[lit_len - 1u]) {
          bool ok = true;
          for (uint32_t k = 0u; k < lit_len; ++k) {
            uint32_t idx = (wpos + k >= lit_len) ? (wpos + k - lit_len) : (wpos + k);
            if (win[idx] != (uint8_t)lit[k]) { ok = false; break; }
          }
          if (ok) return true;
        }
      }
    }
  }
  return false;
}

__device__ __forceinline__ uint32_t ws_fsst_byte_len(const WsColSource& c, uint32_t row) {
  uint64_t ci = ws_fsst_off(c, row), ce = ws_fsst_off(c, row + 1u);
  uint32_t total = 0u;
  while (ci < ce) {
    uint8_t code = c.fsst_codes[ci++];
    if (code == 255u) { if (ci < ce) { ++ci; ++total; } }
    else { total += (uint32_t)c.fsst_sym_lens[code]; }
  }
  return total;
}

__device__ __forceinline__ uint64_t ws_fsst_fnv1a64(const WsColSource& c, uint32_t row) {
  uint64_t h = 14695981039346656037ULL;
  uint64_t ci = ws_fsst_off(c, row), ce = ws_fsst_off(c, row + 1u);
  while (ci < ce) {
    uint8_t code = c.fsst_codes[ci++];
    if (code == 255u) {
      if (ci >= ce) break;
      h ^= (uint64_t)c.fsst_codes[ci++];
      h *= 1099511628211ULL;
    } else {
      uint64_t sym = c.fsst_symbols[code];
      uint32_t sl = c.fsst_sym_lens[code];
      for (uint32_t j = 0u; j < sl; ++j) {
        h ^= (uint64_t)((sym >> (j * 8u)) & 0xFFu);
        h *= 1099511628211ULL;
      }
    }
  }
  return h;
}

// Unified String Predicate Helpers: transparently dispatch between ZERO-HBM VORTEX_FSST (kind==9)
// and standard uncompressed cuDF STRING (kind==0, fsst_offsets=int32_t* offs, raw_ptr=char* chars)!
__device__ __forceinline__ bool ws_str_starts_with(const WsColSource& c, uint32_t row,
                                                    const char* lit, uint32_t lit_len) {
  if (c.kind == 9u) return ws_fsst_starts_with(c, row, lit, lit_len);
  const int32_t* offs = (const int32_t*)c.fsst_offsets;
  uint32_t idx = row + c.col_offset;
  int32_t beg = offs[idx], end = offs[idx + 1u];
  if ((uint32_t)(end - beg) < lit_len) return false;
  const char* s = ((const char*)c.raw_ptr) + beg;
  for (uint32_t i = 0u; i < lit_len; ++i) {
    if (s[i] != lit[i]) return false;
  }
  return true;
}

__device__ __forceinline__ bool ws_str_equals(const WsColSource& c, uint32_t row,
                                               const char* lit, uint32_t lit_len) {
  if (c.kind == 9u) return ws_fsst_equals(c, row, lit, lit_len);
  const int32_t* offs = (const int32_t*)c.fsst_offsets;
  uint32_t idx = row + c.col_offset;
  int32_t beg = offs[idx], end = offs[idx + 1u];
  if ((uint32_t)(end - beg) != lit_len) return false;
  const char* s = ((const char*)c.raw_ptr) + beg;
  for (uint32_t i = 0u; i < lit_len; ++i) {
    if (s[i] != lit[i]) return false;
  }
  return true;
}

__device__ __forceinline__ bool ws_str_contains(const WsColSource& c, uint32_t row,
                                                 const char* lit, uint32_t lit_len) {
  if (c.kind == 9u) return ws_fsst_contains(c, row, lit, lit_len);
  if (lit_len == 0u) return true;
  const int32_t* offs = (const int32_t*)c.fsst_offsets;
  uint32_t idx = row + c.col_offset;
  int32_t beg = offs[idx], end = offs[idx + 1u];
  uint32_t slen = (uint32_t)(end - beg);
  if (slen < lit_len) return false;
  const char* s = ((const char*)c.raw_ptr) + beg;
  uint32_t limit = slen - lit_len;
  char first = lit[0];
  for (uint32_t i = 0u; i <= limit; ++i) {
    if (s[i] == first) {
      bool ok = true;
      for (uint32_t j = 1u; j < lit_len; ++j) {
        if (s[i + j] != lit[j]) { ok = false; break; }
      }
      if (ok) return true;
    }
  }
  return false;
}
#endif

// Broadcast Probe Helpers (L2 Direct LUT + 1:N Chained Hash)
__device__ __forceinline__ uint64_t ws_hash64(uint64_t k) {
  k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33; return k;
}

__device__ __forceinline__ int32_t ws_probe_first(const WsProbeTable& t, int64_t key) {
  if (t.mode == 0u) return -1;
  if (t.mode == 1u) {
    uint64_t off = (uint64_t)(key - t.lut_min);
    return (off < t.lut_span) ? t.lut[off] : -1;
  }
  uint32_t slot = (uint32_t)ws_hash64((uint64_t)key) & t.ht_mask;
  while (true) {
    int64_t k = t.ht_keys[slot];
    if (k == key) return t.ht_head[slot];
    if (k == (-9223372036854775807LL - 1LL)) return -1;
    slot = (slot + 1u) & t.ht_mask;
  }
}

__device__ __forceinline__ int32_t ws_probe_next(const WsProbeTable& t, int32_t cur_row) {
  if (t.mode != 2u || cur_row < 0) return -1;
  return t.ht_next[cur_row];
}

// Atomic helpers for native GPU Hash-Agg Sink
__device__ __forceinline__ void ws_atomic_min_f64(double* addr, double val) {
  unsigned long long* ull = (unsigned long long*)addr;
  unsigned long long old = *ull, assumed;
  do {
    assumed = old;
    if (__longlong_as_double(assumed) <= val) break;
    old = atomicCAS(ull, assumed, __double_as_longlong(val));
  } while (assumed != old);
}

__device__ __forceinline__ void ws_atomic_max_f64(double* addr, double val) {
  unsigned long long* ull = (unsigned long long*)addr;
  unsigned long long old = *ull, assumed;
  do {
    assumed = old;
    if (__longlong_as_double(assumed) >= val) break;
    old = atomicCAS(ull, assumed, __double_as_longlong(val));
  } while (assumed != old);
}

__device__ __forceinline__ void ws_atomic_min_i64(long long* addr, long long val) {
  unsigned long long* ull = (unsigned long long*)addr;
  unsigned long long old = *ull, assumed;
  do {
    assumed = old;
    if ((long long)assumed <= val) break;
    old = atomicCAS(ull, assumed, (unsigned long long)val);
  } while (assumed != old);
}

__device__ __forceinline__ void ws_atomic_max_i64(long long* addr, long long val) {
  unsigned long long* ull = (unsigned long long*)addr;
  unsigned long long old = *ull, assumed;
  do {
    assumed = old;
    if ((long long)assumed >= val) break;
    old = atomicCAS(ull, assumed, (unsigned long long)val);
  } while (assumed != old);
}

// Lock-free 128-bit two's-complement atomic SUM (lo in ht_i64, signed hi in ht_f64 bits — zero CAS!)
__device__ __forceinline__ void ws_atomic_add_i128(
    const WsStageArgs* a, uint32_t off, int64_t v) {
  unsigned long long u_lo = (unsigned long long)v;
  long long s_hi = (v < 0LL) ? -1LL : 0LL;
  unsigned long long old_lo = atomicAdd((unsigned long long*)&a->ht_i64[off], u_lo);
  long long carry = ((old_lo + u_lo) < old_lo) ? 1LL : 0LL;
  long long dh = s_hi + carry;
  if (dh != 0LL) {
    atomicAdd((unsigned long long*)&((long long*)a->ht_f64)[off], (unsigned long long)dh);
  }
}

// Native GPU Open-Addressing Hash-Agg Upsert (up to 12 group keys; returns slot >= 0, or -1 on load overflow!)
__device__ __forceinline__ int32_t ws_hash_agg_upsert_n(
    const WsStageArgs* a, const uint64_t* keys, uint16_t nbits) {
  uint32_t nk = a->num_group_keys;
  if (nk == 0u) {
    if (atomicAdd(&a->ht_state[0], 0u) != 2u) {
      a->ht_null_bits[0] = 0u;
      __threadfence();
      atomicExch(&a->ht_state[0], 2u);
    }
    return 0;
  }
  uint64_t h = ws_hash64(keys[0] ^ ((uint64_t)nbits * 0x9e3779b97f4a7c15ULL));
  for (uint32_t i = 1u; i < nk; ++i) {
    h ^= ws_hash64(keys[i] + (uint64_t)i * 0x517cc1b727220a95ULL);
  }

  uint32_t slot = (uint32_t)h & a->ht_mask;
  uint32_t probes = 0u;
  uint32_t max_probes = a->ht_mask + 1u;
  if (max_probes > 2048u) max_probes = 2048u;

  while (probes < max_probes) {
    uint32_t st = atomicAdd(&a->ht_state[slot], 0u);
    if (st == 2u) {
      uint64_t* sk = &a->ht_keys[(size_t)slot * nk];
      bool match = (a->ht_null_bits[slot] == nbits);
      for (uint32_t i = 0u; i < nk && match; ++i) {
        if (sk[i] != keys[i]) match = false;
      }
      if (match) return (int32_t)slot;
      slot = (slot + 1u) & a->ht_mask;
      ++probes;
      continue;
    }
    if (st == 0u) {
      if (atomicAdd(a->ht_used_cnt, 0u) >= a->ht_max_load) {
        *a->overflow_flag = 1u;
        return -1;
      }
      if (atomicCAS(&a->ht_state[slot], 0u, 1u) == 0u) {
        uint64_t* sk = &a->ht_keys[(size_t)slot * nk];
        for (uint32_t i = 0u; i < nk; ++i) sk[i] = keys[i];
        a->ht_null_bits[slot] = nbits;
        atomicAdd(a->ht_used_cnt, 1u);
        __threadfence();
        atomicExch(&a->ht_state[slot], 2u);
        return (int32_t)slot;
      }
    }
    __nanosleep(32);
  }
  *a->overflow_flag = 1u;
  return -1;
}

#ifdef WS_ENABLE_SMEM
// High-Card Agg Step 2: Lock-Free 256-Slot Block Shared-Mem Hot-Key Pre-Agg Cache (~6 KiB SRAM/block)!
// Absorbs skewed & ROLLUP top-level NULL key contention into 15 TB/s SMEM with zero deadlock!
struct WsSmemHotCacheI64 {
  int32_t slot[256];
  long long sum[256];
  unsigned long long cnt[256];
};
__device__ __forceinline__ void ws_smem_init_i64(WsSmemHotCacheI64& sm) {
  for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
    sm.slot[i] = -1;
    sm.sum[i] = 0LL;
    sm.cnt[i] = 0ULL;
  }
  __syncthreads();
}
__device__ __forceinline__ void ws_smem_acc_i64(
    WsSmemHotCacheI64& sm, const WsStageArgs* a, int32_t gslot, uint32_t agg_idx, int64_t val, bool is_sum) {
  uint32_t h = ((uint32_t)gslot * 2654435761u) >> 24;
  int32_t cur = sm.slot[h];
  if (cur == -1) {
    int32_t prev = atomicCAS(&sm.slot[h], -1, gslot);
    cur = (prev == -1) ? gslot : prev;
  }
  if (cur == gslot) {
    if (is_sum) atomicAdd((unsigned long long*)&sm.sum[h], (unsigned long long)val);
    atomicAdd(&sm.cnt[h], 1ULL);
  } else {
    uint32_t off = (uint32_t)gslot * a->num_aggs + agg_idx;
    if (is_sum) atomicAdd((unsigned long long*)&a->ht_i64[off], (unsigned long long)val);
    atomicAdd(&a->ht_cnt[off], 1ULL);
  }
}
__device__ __forceinline__ void ws_smem_flush_i64(
    WsSmemHotCacheI64& sm, const WsStageArgs* a, uint32_t agg_idx, bool is_sum) {
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
    int32_t s = sm.slot[i];
    if (s >= 0 && sm.cnt[i] > 0ULL) {
      uint32_t off = (uint32_t)s * a->num_aggs + agg_idx;
      if (is_sum) atomicAdd((unsigned long long*)&a->ht_i64[off], (unsigned long long)sm.sum[i]);
      atomicAdd(&a->ht_cnt[off], sm.cnt[i]);
    }
  }
}

struct WsSmemHotCacheF64 {
  int32_t slot[256];
  double sum[256];
  unsigned long long cnt[256];
};
__device__ __forceinline__ void ws_smem_init_f64(WsSmemHotCacheF64& sm) {
  for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
    sm.slot[i] = -1;
    sm.sum[i] = 0.0;
    sm.cnt[i] = 0ULL;
  }
  __syncthreads();
}
__device__ __forceinline__ void ws_smem_acc_f64(
    WsSmemHotCacheF64& sm, const WsStageArgs* a, int32_t gslot, uint32_t agg_idx, double val) {
  uint32_t h = ((uint32_t)gslot * 2654435761u) >> 24;
  int32_t cur = sm.slot[h];
  if (cur == -1) {
    int32_t prev = atomicCAS(&sm.slot[h], -1, gslot);
    cur = (prev == -1) ? gslot : prev;
  }
  if (cur == gslot) {
    atomicAdd(&sm.sum[h], val);
    atomicAdd(&sm.cnt[h], 1ULL);
  } else {
    uint32_t off = (uint32_t)gslot * a->num_aggs + agg_idx;
    atomicAdd(&a->ht_f64[off], val);
    atomicAdd(&a->ht_cnt[off], 1ULL);
  }
}
__device__ __forceinline__ void ws_smem_flush_f64(
    WsSmemHotCacheF64& sm, const WsStageArgs* a, uint32_t agg_idx) {
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
    int32_t s = sm.slot[i];
    if (s >= 0 && sm.cnt[i] > 0ULL) {
      uint32_t off = (uint32_t)s * a->num_aggs + agg_idx;
      atomicAdd(&a->ht_f64[off], sm.sum[i]);
      atomicAdd(&a->ht_cnt[off], sm.cnt[i]);
    }
  }
}
#endif

#ifdef WS_ENABLE_MURMUR3
// Exact Spark Murmur3_x86_32 (seed = 42) + nonNegativeMod for Fused Stage Hash-Partitioning!
__device__ __forceinline__ uint32_t ws_rotl32(uint32_t x, int r) {
  return (x << r) | (x >> (32 - r));
}
__device__ __forceinline__ uint32_t ws_murmur3_mix_k1(uint32_t k1) {
  k1 *= 0xcc9e2d51u;
  k1 = ws_rotl32(k1, 15);
  k1 *= 0x1b873593u;
  return k1;
}
__device__ __forceinline__ uint32_t ws_murmur3_mix_h1(uint32_t h1, uint32_t k1) {
  h1 ^= k1;
  h1 = ws_rotl32(h1, 13);
  h1 = h1 * 5u + 0xe6546b64u;
  return h1;
}
__device__ __forceinline__ uint32_t ws_murmur3_fmix(uint32_t h1, uint32_t len) {
  h1 ^= len;
  h1 ^= h1 >> 16;
  h1 *= 0x85ebca6bu;
  h1 ^= h1 >> 13;
  h1 *= 0xc2b2ae35u;
  h1 ^= h1 >> 16;
  return h1;
}
__device__ __forceinline__ uint32_t ws_spark_murmur3_i32(int32_t v, uint32_t seed) {
  uint32_t k1 = ws_murmur3_mix_k1((uint32_t)v);
  uint32_t h1 = ws_murmur3_mix_h1(seed, k1);
  return ws_murmur3_fmix(h1, 4u);
}
__device__ __forceinline__ uint32_t ws_spark_murmur3_i64(int64_t v, uint32_t seed) {
  uint32_t lo = (uint32_t)((uint64_t)v & 0xFFFFFFFFULL);
  uint32_t hi = (uint32_t)((uint64_t)v >> 32);
  uint32_t h1 = ws_murmur3_mix_h1(seed, ws_murmur3_mix_k1(lo));
  h1 = ws_murmur3_mix_h1(h1, ws_murmur3_mix_k1(hi));
  return ws_murmur3_fmix(h1, 8u);
}
__device__ __forceinline__ int32_t ws_spark_part_id(uint32_t hash_val, int32_t num_parts) {
  int32_t r = ((int32_t)hash_val) % num_parts;
  return (r < 0) ? (r + num_parts) : r;
}
#endif

// Warp-aggregated atomic helpers for peak coalesced MaterializeSink bandwidth (32x fewer atomics!)
__device__ __forceinline__ uint32_t ws_warp_alloc_slot(uint32_t* counter) {
  uint32_t mask = __activemask();
  int32_t leader = __ffs(mask) - 1;
  int32_t lane = (int32_t)(threadIdx.x & 31u);
  uint32_t total = (uint32_t)__popc(mask);
  uint32_t rank = (uint32_t)__popc(mask & ((1u << lane) - 1u));
  uint32_t base = 0u;
  if (lane == leader) { base = atomicAdd(counter, total); }
  base = __shfl_sync(mask, base, leader);
  return base + rank;
}

__device__ __forceinline__ void ws_warp_add_count(uint32_t* counter, uint32_t val) {
  uint32_t mask = __activemask();
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(mask, val, offset);
  }
  if ((threadIdx.x & 31u) == 0u && val > 0u) {
    atomicAdd(counter, val);
  }
}

struct __align__(8) WsPartScatterArgs {
  WsColSource fact_cols[WS_MAX_FACT_COLS];
  WsProbeTable dims[WS_MAX_DIMS];
  WsColSource dim_cols[WS_MAX_DIM_COLS];
  uint32_t num_rows;
  uint32_t num_parts;
  uint32_t num_out_cols;
  uint32_t pad;
  uint32_t* part_counts;       // [num_parts] atomic counts (pass 1) or running write cursors (pass 2)
  void* out_data[WS_MAX_FACT_COLS];
  uint32_t* out_masks[WS_MAX_FACT_COLS];
  uint64_t const_bits[WS_MAX_CONSTS];
};
)CUDA";
  return kPreamble;
}

// ---------------- Public Source Builders ----------------

col_source_desc make_raw_source(cudf::column_view const& cv)
{
  col_source_desc cd{};
  cd.num_rows   = static_cast<uint32_t>(cv.size());
  cd.has_nulls  = (cv.nullable() && cv.null_count() > 0) ? 1u : 0u;
  cd.null_mask  = cd.has_nulls ? reinterpret_cast<uint32_t const*>(cv.null_mask()) : nullptr;
  cd.col_offset = static_cast<uint32_t>(cv.offset());

  if (cv.type().id() == cudf::type_id::DICTIONARY32) {
    cudf::dictionary_column_view const dcv(cv);
    auto const idx_col = dcv.indices();
    switch (idx_col.type().id()) {
      case cudf::type_id::UINT8:
        cd.kind       = static_cast<uint8_t>(source_kind::DICT_U8);
        cd.elem_width = 1u;
        cd.raw_ptr    = idx_col.head();
        break;
      case cudf::type_id::UINT16:
        cd.kind       = static_cast<uint8_t>(source_kind::DICT_U16);
        cd.elem_width = 2u;
        cd.raw_ptr    = idx_col.head();
        break;
      case cudf::type_id::INT8:
        cd.kind       = static_cast<uint8_t>(source_kind::DICT_I8);
        cd.elem_width = 1u;
        cd.raw_ptr    = idx_col.head();
        break;
      case cudf::type_id::INT16:
        cd.kind       = static_cast<uint8_t>(source_kind::DICT_I16);
        cd.elem_width = 2u;
        cd.raw_ptr    = idx_col.head();
        break;
      default:
        cd.kind       = static_cast<uint8_t>(source_kind::DICT_I32);
        cd.elem_width = 4u;
        cd.raw_ptr    = idx_col.head();
        break;
    }
    return cd;
  }

  cd.kind = static_cast<uint8_t>(source_kind::RAW);
  if (cv.type().id() == cudf::type_id::STRING) {
    cd.elem_width = 4u;
    if (cv.size() > 0) {
      cudf::strings_column_view const scv(cv);
      cd.fsst_offsets = scv.offsets().head();
      cd.raw_ptr      = scv.chars_begin(cudf::get_default_stream());
    }
  } else {
    cd.elem_width = static_cast<uint8_t>(cudf::size_of(cv.type()));
    cd.raw_ptr    = cv.head();
  }
  return cd;
}

col_source_desc make_lshf_for256_source(int64_t const* min_vals,
                                        uint8_t const* bit_widths,
                                        uint32_t const* blk_word_offs,
                                        uint64_t const* packed_words,
                                        uint32_t const* null_mask,
                                        uint32_t num_rows,
                                        uint8_t elem_width,
                                        double inv_scale)
{
  col_source_desc cd{};
  cd.kind          = static_cast<uint8_t>(source_kind::LSHF_FOR256);
  cd.has_nulls     = (null_mask != nullptr) ? 1u : 0u;
  cd.null_mask     = null_mask;
  cd.elem_width    = elem_width;
  cd.min_vals      = min_vals;
  cd.bit_widths    = bit_widths;
  cd.blk_word_offs = blk_word_offs;
  cd.packed_words  = packed_words;
  cd.inv_scale     = inv_scale;
  cd.num_rows      = num_rows;
  return cd;
}

col_source_desc make_vortex_fsst_source(uint64_t const* symbols,
                                        uint8_t const* sym_lens,
                                        uint8_t const* codes,
                                        void const* offsets,
                                        uint8_t offset_width,
                                        uint32_t const* null_mask,
                                        uint32_t num_rows)
{
  col_source_desc cd{};
  cd.kind          = static_cast<uint8_t>(source_kind::VORTEX_FSST);
  cd.has_nulls     = (null_mask != nullptr) ? 1u : 0u;
  cd.null_mask     = null_mask;
  cd.elem_width    = offset_width;
  cd.fsst_symbols  = symbols;
  cd.fsst_sym_lens = sym_lens;
  cd.fsst_codes    = codes;
  cd.fsst_offsets  = offsets;
  cd.num_rows      = num_rows;
  return cd;
}

col_source_desc make_constant_i64_source(int64_t val,
                                         bool is_null,
                                         uint8_t elem_width,
                                         uint32_t num_rows)
{
  col_source_desc cd{};
  cd.kind        = static_cast<uint8_t>(source_kind::CONSTANT);
  cd.has_nulls   = is_null ? 1u : 0u;
  cd.elem_width  = elem_width;
  cd.for_ref_val = val;
  cd.inv_scale   = static_cast<double>(val);
  cd.num_rows    = num_rows;
  return cd;
}

// ---------------- Broadcast Probe Table Implementation ----------------

struct broadcast_probe_table {
  device_probe_table dev{};
  rmm::device_uvector<int32_t> lut_buf;
  rmm::device_uvector<int64_t> ht_keys;
  rmm::device_uvector<int32_t> ht_head;
  rmm::device_uvector<int32_t> ht_next;

  broadcast_probe_table(cuda::stream_ref stream, rmm::device_async_resource_ref mr)
    : lut_buf(0, stream, mr),
      ht_keys(0, stream, mr),
      ht_head(0, stream, mr),
      ht_next(0, stream, mr)
  {
  }
};

broadcast_probe_table* build_broadcast_probe_table(
  cudf::column_view const& key_col,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto tbl = std::make_unique<broadcast_probe_table>(stream, mr);
  auto const tid = key_col.type().id();
  bool const is_i64 =
    (tid == cudf::type_id::INT64 || tid == cudf::type_id::DECIMAL64 || tid == cudf::type_id::TIMESTAMP_MICROSECONDS);
  CUDF_EXPECTS(is_i64 || tid == cudf::type_id::INT32 || tid == cudf::type_id::DECIMAL32 ||
                 tid == cudf::type_id::TIMESTAMP_DAYS,
               "whole_stage::build_broadcast_probe_table requires INT32/INT64/DATE/DECIMAL32/64 key");
  tbl->dev.key_is_i64 = is_i64 ? 1u : 0u;

  int32_t const nrows = key_col.size();
  if (nrows == 0) {
    tbl->dev.mode = 0u;
    return tbl.release();
  }

  uint32_t const* mask =
    (key_col.nullable() && key_col.null_count() > 0)
      ? reinterpret_cast<uint32_t const*>(key_col.null_mask())
      : nullptr;
  uint32_t const off = static_cast<uint32_t>(key_col.offset());

  rmm::device_uvector<int64_t> d_mm(2, stream, mr);
  rmm::device_uvector<uint32_t> d_cnt(1, stream, mr);
  int64_t h_init[2] = {LLONG_MAX, LLONG_MIN};
  CUDF_CUDA_TRY(cudaMemcpyAsync(d_mm.data(), h_init, sizeof(h_init), cudaMemcpyHostToDevice, stream.get()));
  CUDF_CUDA_TRY(cudaMemsetAsync(d_cnt.data(), 0, sizeof(uint32_t), stream.get()));

  uint32_t const grid = std::min<uint32_t>((static_cast<uint32_t>(nrows) + 255u) / 256u, 512u);
  ws_minmax_keys_kernel<<<grid, 256, 0, stream.get()>>>(
    key_col.head(), mask, off, tbl->dev.key_is_i64, nrows, d_mm.data(), d_mm.data() + 1, d_cnt.data());

  int64_t h_mm[2] = {0, 0};
  uint32_t h_vcnt = 0;
  CUDF_CUDA_TRY(cudaMemcpyAsync(h_mm, d_mm.data(), sizeof(h_mm), cudaMemcpyDeviceToHost, stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(&h_vcnt, d_cnt.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();

  if (h_vcnt == 0u || h_mm[0] > h_mm[1]) {
    tbl->dev.mode = 0u;
    return tbl.release();
  }

  uint64_t const span = static_cast<uint64_t>(h_mm[1] - h_mm[0]) + 1ULL;
  if (span <= kMaxLutSpan) {
    tbl->lut_buf.resize(span, stream);
    CUDF_CUDA_TRY(cudaMemsetAsync(tbl->lut_buf.data(), 0xFF, span * sizeof(int32_t), stream.get()));
    rmm::device_uvector<uint32_t> d_dup(1, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(d_dup.data(), 0, sizeof(uint32_t), stream.get()));
    ws_build_lut_kernel<<<grid, 256, 0, stream.get()>>>(
      key_col.head(), mask, off, tbl->dev.key_is_i64, nrows, h_mm[0], tbl->lut_buf.data(), d_dup.data());
    uint32_t h_dup = 0;
    CUDF_CUDA_TRY(cudaMemcpyAsync(&h_dup, d_dup.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    if (h_dup == 0u) {
      tbl->dev.mode     = 1u;
      tbl->dev.lut      = tbl->lut_buf.data();
      tbl->dev.lut_min  = h_mm[0];
      tbl->dev.lut_span = span;
      return tbl.release();
    }
    tbl->lut_buf.resize(0, stream);
  }

  // Fallback: Open-Addressing Chained Hash Table supporting arbitrary 1:N duplicate keys!
  uint32_t cap = 64u;
  while (cap < h_vcnt * 2u) { cap <<= 1u; }
  tbl->ht_keys.resize(cap, stream);
  tbl->ht_head.resize(cap, stream);
  tbl->ht_next.resize(static_cast<size_t>(nrows), stream);

  std::vector<int64_t> empty_k(cap, LLONG_MIN);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    tbl->ht_keys.data(), empty_k.data(), cap * sizeof(int64_t), cudaMemcpyHostToDevice, stream.get()));
  CUDF_CUDA_TRY(cudaMemsetAsync(tbl->ht_head.data(), 0xFF, cap * sizeof(int32_t), stream.get()));
  CUDF_CUDA_TRY(cudaMemsetAsync(
    tbl->ht_next.data(), 0xFF, static_cast<size_t>(nrows) * sizeof(int32_t), stream.get()));

  ws_build_hash_kernel<<<grid, 256, 0, stream.get()>>>(
    key_col.head(), mask, off, tbl->dev.key_is_i64, nrows, cap - 1u,
    tbl->ht_keys.data(), tbl->ht_head.data(), tbl->ht_next.data());

  tbl->dev.mode    = 2u;
  tbl->dev.ht_keys = tbl->ht_keys.data();
  tbl->dev.ht_head = tbl->ht_head.data();
  tbl->dev.ht_next = tbl->ht_next.data();
  tbl->dev.ht_mask = cap - 1u;
  return tbl.release();
}

void destroy_broadcast_probe_table(broadcast_probe_table* tbl) { delete tbl; }

device_probe_table get_device_probe_view(broadcast_probe_table const& tbl) { return tbl.dev; }

// ---------------- NVRTC Whole-Stage Program Compiler & Cache ----------------

struct whole_stage_program {
  CUmodule mod{nullptr};
  CUfunction func{nullptr};
  bool cached{false};
};

// P4: Compact declarations-only header (~90 lines vs 720 lines) for fast per-query LTOIR compile
// linked against pre-compiled whole_stage_helpers.ltoir via nvJitLink (full cross-module LTO inline!).
static std::string const& whole_stage_lto_decls()
{
  static std::string const kDecls = R"CUDA(
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#define WS_MAX_FACT_COLS 24
#define WS_MAX_DIMS 6
#define WS_MAX_DIM_COLS 24
#define WS_MAX_GROUP_KEYS 12
#define WS_MAX_CONSTS 64

struct __align__(8) WsColSource {
  uint8_t kind; uint8_t has_nulls; uint8_t elem_width; uint8_t bit_width;
  uint32_t col_offset;
  const void* raw_ptr; const uint32_t* null_mask;
  const int64_t* min_vals; const uint8_t* bit_widths; const uint32_t* blk_word_offs;
  const uint64_t* packed_words; const int32_t* dict_remap;
  int64_t for_ref_val; double inv_scale;
  const uint64_t* fsst_symbols; const uint8_t* fsst_sym_lens;
  const uint8_t* fsst_codes; const void* fsst_offsets;
  uint32_t num_rows; uint32_t extra_flags;
};
struct __align__(8) WsProbeTable {
  const int32_t* lut; int64_t lut_min; uint64_t lut_span;
  const int64_t* ht_keys; const int32_t* ht_head; const int32_t* ht_next;
  uint32_t ht_mask; uint8_t mode; uint8_t key_is_i64; uint8_t pad[2];
};
struct __align__(8) WsStageArgs {
  WsColSource fact_cols[WS_MAX_FACT_COLS]; WsProbeTable dims[WS_MAX_DIMS];
  WsColSource dim_cols[WS_MAX_DIM_COLS];
  uint32_t num_rows; uint32_t num_fact_cols; uint32_t num_dims; uint32_t num_dim_cols;
  uint32_t num_group_keys; uint32_t num_aggs; uint32_t ht_mask; uint32_t ht_max_load;
  uint32_t* ht_state; uint64_t* ht_keys; uint16_t* ht_null_bits;
  double* ht_f64; long long* ht_i64; unsigned long long* ht_cnt;
  uint32_t* ht_used_cnt; uint32_t* overflow_flag; uint32_t* row_progress;
  uint64_t const_bits[WS_MAX_CONSTS];
};
struct __align__(8) WsPartScatterArgs {
  WsColSource fact_cols[WS_MAX_FACT_COLS]; WsProbeTable dims[WS_MAX_DIMS];
  WsColSource dim_cols[WS_MAX_DIM_COLS];
  uint32_t num_rows; uint32_t num_parts; uint32_t num_out_cols; uint32_t pad;
  uint32_t* part_counts; void* out_data[WS_MAX_FACT_COLS];
  uint32_t* out_masks[WS_MAX_FACT_COLS]; uint64_t const_bits[WS_MAX_CONSTS];
};
struct WsSmemHotCacheI64 { int32_t slot[256]; long long sum[256]; unsigned long long cnt[256]; };
struct WsSmemHotCacheF64 { int32_t slot[256]; double sum[256]; unsigned long long cnt[256]; };

__device__ __forceinline__ int64_t ws_const_i64(const uint64_t* cp, uint32_t idx) { return (int64_t)cp[idx]; }
__device__ __forceinline__ int32_t ws_const_i32(const uint64_t* cp, uint32_t idx) { return (int32_t)(int64_t)cp[idx]; }
__device__ __forceinline__ double ws_const_f64(const uint64_t* cp, uint32_t idx) { return __longlong_as_double((long long)cp[idx]); }
__device__ __forceinline__ float ws_const_f32(const uint64_t* cp, uint32_t idx) { return (float)__longlong_as_double((long long)cp[idx]); }

extern "C" {
__device__ bool ws_lto_valid(const WsColSource& c, uint32_t row);
__device__ int64_t ws_lto_load_i64(const WsColSource& c, uint32_t row);
__device__ int32_t ws_lto_load_i32(const WsColSource& c, uint32_t row);
__device__ double ws_lto_load_f64(const WsColSource& c, uint32_t row);
__device__ float ws_lto_load_f32(const WsColSource& c, uint32_t row);
__device__ bool ws_lto_str_starts_with(const WsColSource& c, uint32_t row, const char* lit, uint32_t lit_len);
__device__ bool ws_lto_str_equals(const WsColSource& c, uint32_t row, const char* lit, uint32_t lit_len);
__device__ bool ws_lto_str_contains(const WsColSource& c, uint32_t row, const char* lit, uint32_t lit_len);
__device__ int32_t ws_lto_probe_first(const WsProbeTable& t, int64_t key);
__device__ int32_t ws_lto_probe_next(const WsProbeTable& t, int32_t cur_row);
__device__ void ws_lto_atomic_min_f64(double* addr, double val);
__device__ void ws_lto_atomic_max_f64(double* addr, double val);
__device__ void ws_lto_atomic_min_i64(long long* addr, long long val);
__device__ void ws_lto_atomic_max_i64(long long* addr, long long val);
__device__ void ws_lto_atomic_add_i128(const WsStageArgs* a, uint32_t off, int64_t v);
__device__ int32_t ws_lto_hash_agg_upsert_n(const WsStageArgs* a, const uint64_t* keys, uint16_t nbits);
__device__ void ws_lto_smem_init_i64(WsSmemHotCacheI64& sm);
__device__ void ws_lto_smem_acc_i64(WsSmemHotCacheI64& sm, const WsStageArgs* a, int32_t gslot, uint32_t agg_idx, long long val, bool do_sum);
__device__ void ws_lto_smem_flush_i64(WsSmemHotCacheI64& sm, const WsStageArgs* a, uint32_t agg_idx, bool do_sum);
__device__ void ws_lto_smem_init_f64(WsSmemHotCacheF64& sm);
__device__ void ws_lto_smem_acc_f64(WsSmemHotCacheF64& sm, const WsStageArgs* a, int32_t gslot, uint32_t agg_idx, double val);
__device__ void ws_lto_smem_flush_f64(WsSmemHotCacheF64& sm, const WsStageArgs* a, uint32_t agg_idx);
__device__ uint32_t ws_lto_spark_murmur3_i32(int32_t v, uint32_t seed);
__device__ uint32_t ws_lto_spark_murmur3_i64(int64_t v, uint32_t seed);
__device__ int32_t ws_lto_spark_part_id(uint32_t hash_val, int32_t num_parts);
__device__ uint32_t ws_lto_warp_alloc_slot(uint32_t* counter);
__device__ void ws_lto_warp_add_count(uint32_t* counter, uint32_t val);
}
)CUDA";
  return kDecls;
}

static std::string build_helpers_lto_source()
{
  // Wrap all exported helper symbols in extern "C" wrappers calling the inline preamble implementations!
  static std::string const kExports = R"CUDA(
extern "C" {
__device__ bool ws_lto_valid(const WsColSource& c, uint32_t row) { return ws_valid(c, row); }
__device__ int64_t ws_lto_load_i64(const WsColSource& c, uint32_t row) { return ws_load_i64(c, row); }
__device__ int32_t ws_lto_load_i32(const WsColSource& c, uint32_t row) { return ws_load_i32(c, row); }
__device__ double ws_lto_load_f64(const WsColSource& c, uint32_t row) { return ws_load_f64(c, row); }
__device__ float ws_lto_load_f32(const WsColSource& c, uint32_t row) { return ws_load_f32(c, row); }
__device__ bool ws_lto_str_starts_with(const WsColSource& c, uint32_t row, const char* lit, uint32_t lit_len) { return ws_str_starts_with(c, row, lit, lit_len); }
__device__ bool ws_lto_str_equals(const WsColSource& c, uint32_t row, const char* lit, uint32_t lit_len) { return ws_str_equals(c, row, lit, lit_len); }
__device__ bool ws_lto_str_contains(const WsColSource& c, uint32_t row, const char* lit, uint32_t lit_len) { return ws_str_contains(c, row, lit, lit_len); }
__device__ int32_t ws_lto_probe_first(const WsProbeTable& t, int64_t key) { return ws_probe_first(t, key); }
__device__ int32_t ws_lto_probe_next(const WsProbeTable& t, int32_t cur_row) { return ws_probe_next(t, cur_row); }
__device__ void ws_lto_atomic_min_f64(double* addr, double val) { ws_atomic_min_f64(addr, val); }
__device__ void ws_lto_atomic_max_f64(double* addr, double val) { ws_atomic_max_f64(addr, val); }
__device__ void ws_lto_atomic_min_i64(long long* addr, long long val) { ws_atomic_min_i64(addr, val); }
__device__ void ws_lto_atomic_max_i64(long long* addr, long long val) { ws_atomic_max_i64(addr, val); }
__device__ void ws_lto_atomic_add_i128(const WsStageArgs* a, uint32_t off, int64_t v) { ws_atomic_add_i128(a, off, v); }
__device__ int32_t ws_lto_hash_agg_upsert_n(const WsStageArgs* a, const uint64_t* keys, uint16_t nbits) { return ws_hash_agg_upsert_n(a, keys, nbits); }
__device__ void ws_lto_smem_init_i64(WsSmemHotCacheI64& sm) { ws_smem_init_i64(sm); }
__device__ void ws_lto_smem_acc_i64(WsSmemHotCacheI64& sm, const WsStageArgs* a, int32_t gslot, uint32_t agg_idx, long long val, bool do_sum) { ws_smem_acc_i64(sm, a, gslot, agg_idx, val, do_sum); }
__device__ void ws_lto_smem_flush_i64(WsSmemHotCacheI64& sm, const WsStageArgs* a, uint32_t agg_idx, bool do_sum) { ws_smem_flush_i64(sm, a, agg_idx, do_sum); }
__device__ void ws_lto_smem_init_f64(WsSmemHotCacheF64& sm) { ws_smem_init_f64(sm); }
__device__ void ws_lto_smem_acc_f64(WsSmemHotCacheF64& sm, const WsStageArgs* a, int32_t gslot, uint32_t agg_idx, double val) { ws_smem_acc_f64(sm, a, gslot, agg_idx, val); }
__device__ void ws_lto_smem_flush_f64(WsSmemHotCacheF64& sm, const WsStageArgs* a, uint32_t agg_idx) { ws_smem_flush_f64(sm, a, agg_idx); }
__device__ uint32_t ws_lto_spark_murmur3_i32(int32_t v, uint32_t seed) { return ws_spark_murmur3_i32(v, seed); }
__device__ uint32_t ws_lto_spark_murmur3_i64(int64_t v, uint32_t seed) { return ws_spark_murmur3_i64(v, seed); }
__device__ int32_t ws_lto_spark_part_id(uint32_t hash_val, int32_t num_parts) { return ws_spark_part_id(hash_val, num_parts); }
__device__ uint32_t ws_lto_warp_alloc_slot(uint32_t* counter) { return ws_warp_alloc_slot(counter); }
__device__ void ws_lto_warp_add_count(uint32_t* counter, uint32_t val) { ws_warp_add_count(counter, val); }
}
)CUDA";
  return whole_stage_device_preamble() + "\n" + kExports;
}

static std::string const& whole_stage_lto_query_header()
{
  static std::string const kHdr = whole_stage_lto_decls() + R"CUDA(
#define ws_valid ws_lto_valid
#define ws_load_i64 ws_lto_load_i64
#define ws_load_i32 ws_lto_load_i32
#define ws_load_f64 ws_lto_load_f64
#define ws_load_f32 ws_lto_load_f32
#define ws_str_starts_with ws_lto_str_starts_with
#define ws_str_equals ws_lto_str_equals
#define ws_str_contains ws_lto_str_contains
#define ws_probe_first ws_lto_probe_first
#define ws_probe_next ws_lto_probe_next
#define ws_atomic_min_f64 ws_lto_atomic_min_f64
#define ws_atomic_max_f64 ws_lto_atomic_max_f64
#define ws_atomic_min_i64 ws_lto_atomic_min_i64
#define ws_atomic_max_i64 ws_lto_atomic_max_i64
#define ws_atomic_add_i128 ws_lto_atomic_add_i128
#define ws_hash_agg_upsert_n ws_lto_hash_agg_upsert_n
#define ws_smem_init_i64 ws_lto_smem_init_i64
#define ws_smem_acc_i64 ws_lto_smem_acc_i64
#define ws_smem_flush_i64 ws_lto_smem_flush_i64
#define ws_smem_init_f64 ws_lto_smem_init_f64
#define ws_smem_acc_f64 ws_lto_smem_acc_f64
#define ws_smem_flush_f64 ws_lto_smem_flush_f64
#define ws_spark_murmur3_i32 ws_lto_spark_murmur3_i32
#define ws_spark_murmur3_i64 ws_lto_spark_murmur3_i64
#define ws_spark_part_id ws_lto_spark_part_id
#define ws_warp_alloc_slot ws_lto_warp_alloc_slot
#define ws_warp_add_count ws_lto_warp_add_count
)CUDA";
  return kHdr;
}

static std::string const& get_or_build_helpers_ltoir(std::string const& compute_arch)
{
  static std::mutex lto_mtx;
  static std::unordered_map<std::string, std::string> lto_cache;
  {
    std::lock_guard<std::mutex> lk(lto_mtx);
    auto it = lto_cache.find(compute_arch);
    if (it != lto_cache.end()) { return it->second; }
  }

  std::string const src      = build_helpers_lto_source();
  std::string const arch_opt = "--gpu-architecture=" + compute_arch;
  char const* opts[]         = {arch_opt.c_str(),
                                "--std=c++17",
                                "--use_fast_math",
                                "--device-int128",
                                "-dlto",
                                "--relocatable-device-code=true",
                                "-DWS_ENABLE_FOR256",
                                "-DWS_ENABLE_VORTEX_BP",
                                "-DWS_ENABLE_FSST",
                                "-DWS_ENABLE_SMEM",
                                "-DWS_ENABLE_MURMUR3"};
  nvrtcProgram prog{};
  std::string ir;
  if (nvrtcCreateProgram(&prog, src.c_str(), "ws_helpers.cu", 0, nullptr, nullptr) == NVRTC_SUCCESS) {
    if (nvrtcCompileProgram(prog, 11, opts) == NVRTC_SUCCESS) {
      size_t ir_sz = 0;
      if (nvrtcGetLTOIRSize(prog, &ir_sz) == NVRTC_SUCCESS && ir_sz > 0) {
        ir.resize(ir_sz);
        if (nvrtcGetLTOIR(prog, ir.data()) != NVRTC_SUCCESS) { ir.clear(); }
      }
    }
    nvrtcDestroyProgram(&prog);
  }
  std::lock_guard<std::mutex> lk(lto_mtx);
  auto [it, _] = lto_cache.emplace(compute_arch, std::move(ir));
  return it->second;
}

static bool try_compile_via_ltoir_nvjitlink(std::string const& body_cuda_src,
                                            std::string const& compute_arch,
                                            std::string& out_ptx)
{
  std::string const& helpers_ir = get_or_build_helpers_ltoir(compute_arch);
  if (helpers_ir.empty()) { return false; }

  // 1. Compile ONLY tiny ~100-line decls + ~25-line query body into LTOIR!
  std::string const qsrc     = whole_stage_lto_query_header() + "\n" + body_cuda_src;
  std::string const arch_opt = "--gpu-architecture=" + compute_arch;
  char const* qopts[]        = {arch_opt.c_str(),
                                "--std=c++17",
                                "--use_fast_math",
                                "--device-int128",
                                "-dlto",
                                "--relocatable-device-code=true"};
  nvrtcProgram qprog{};
  if (nvrtcCreateProgram(&qprog, qsrc.c_str(), "ws_query.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) {
    return false;
  }
  if (nvrtcCompileProgram(qprog, 6, qopts) != NVRTC_SUCCESS) {
    nvrtcDestroyProgram(&qprog);
    return false;
  }
  size_t qir_sz = 0;
  std::string qir;
  if (nvrtcGetLTOIRSize(qprog, &qir_sz) != NVRTC_SUCCESS || qir_sz == 0) {
    nvrtcDestroyProgram(&qprog);
    return false;
  }
  qir.resize(qir_sz);
  bool got_qir = (nvrtcGetLTOIR(qprog, qir.data()) == NVRTC_SUCCESS);
  nvrtcDestroyProgram(&qprog);
  if (!got_qir) { return false; }

  // 2. Link [query_ltoir, helpers_ltoir] with full cross-module LTO inlining -> PTX (100% pure CPU!)
  std::string sm_arch = compute_arch;
  if (sm_arch.rfind("compute_", 0) == 0) { sm_arch = "sm_" + sm_arch.substr(8); }
  std::string const link_arch = "-arch=" + sm_arch;
  char const* lopts[]         = {"-lto", "-ptx", link_arch.c_str()};
  nvJitLinkHandle h{};
  if (nvJitLinkCreate(&h, 3, lopts) != NVJITLINK_SUCCESS) { return false; }
  bool ok =
    (nvJitLinkAddData(h, NVJITLINK_INPUT_LTOIR, qir.data(), qir.size(), "ws_query") ==
     NVJITLINK_SUCCESS) &&
    (nvJitLinkAddData(h, NVJITLINK_INPUT_LTOIR, helpers_ir.data(), helpers_ir.size(), "ws_helpers") ==
     NVJITLINK_SUCCESS) &&
    (nvJitLinkComplete(h) == NVJITLINK_SUCCESS);
  if (ok) {
    size_t ptx_sz = 0;
    if (nvJitLinkGetLinkedPtxSize(h, &ptx_sz) == NVJITLINK_SUCCESS && ptx_sz > 0) {
      out_ptx.resize(ptx_sz);
      ok = (nvJitLinkGetLinkedPtx(h, out_ptx.data()) == NVJITLINK_SUCCESS);
    } else {
      ok = false;
    }
  }
  nvJitLinkDestroy(&h);
  return ok;
}

void warmup_whole_stage_lto_helpers(std::string const& compute_arch)
{
  (void)get_or_build_helpers_ltoir(compute_arch);
  // Also pre-initialize nvJitLink runtime once in background (eliminates ~600 ms Query-0 spike!)
  std::string sm_arch = compute_arch;
  if (sm_arch.rfind("compute_", 0) == 0) { sm_arch = "sm_" + sm_arch.substr(8); }
  std::string const link_arch = "-arch=" + sm_arch;
  char const* lopts[]         = {"-lto", "-ptx", link_arch.c_str()};
  nvJitLinkHandle h{};
  if (nvJitLinkCreate(&h, 3, lopts) == NVJITLINK_SUCCESS) { nvJitLinkDestroy(&h); }
}

std::string compile_whole_stage_to_ptx_cpu_only(std::string const& body_cuda_src,
                                                std::string const& kernel_name,
                                                uint32_t preamble_flags,
                                                std::string const& compute_arch)
{
  static std::mutex ptx_mtx;
  static std::unordered_map<std::string, std::string> ptx_cache;

  std::string const key =
    compute_arch + ":" + std::to_string(preamble_flags) + ":" + kernel_name + "\n" + body_cuda_src;
  {
    std::lock_guard<std::mutex> lk(ptx_mtx);
    auto it = ptx_cache.find(key);
    if (it != ptx_cache.end()) { return it->second; }
  }

  // P4 Fast Path: Compile tiny query body to LTOIR + link against pre-compiled helpers LTOIR via nvJitLink!
  std::string ptx;
  if (try_compile_via_ltoir_nvjitlink(body_cuda_src, compute_arch, ptx)) {
    std::lock_guard<std::mutex> lk(ptx_mtx);
    auto [it, _] = ptx_cache.emplace(key, std::move(ptx));
    return it->second;
  }

  // Graceful fallback: single-TU NVRTC compile
  std::string const full_src = whole_stage_device_preamble() + "\n" + body_cuda_src;
  std::string const arch_opt = "--gpu-architecture=" + compute_arch;

  std::vector<char const*> opts;
  opts.reserve(10);
  opts.push_back(arch_opt.c_str());
  opts.push_back("--std=c++17");
  opts.push_back("--use_fast_math");
  opts.push_back("--device-int128");
  if ((preamble_flags & kWsPreambleFor256) != 0u) opts.push_back("-DWS_ENABLE_FOR256");
  if ((preamble_flags & kWsPreambleVortexBp) != 0u) opts.push_back("-DWS_ENABLE_VORTEX_BP");
  if ((preamble_flags & kWsPreambleFsst) != 0u) opts.push_back("-DWS_ENABLE_FSST");
  if ((preamble_flags & kWsPreambleSmem) != 0u) opts.push_back("-DWS_ENABLE_SMEM");
  if ((preamble_flags & kWsPreambleMurmur3) != 0u) opts.push_back("-DWS_ENABLE_MURMUR3");

  nvrtcProgram nprog{};
  CUDF_EXPECTS(nvrtcCreateProgram(&nprog, full_src.c_str(), "whole_stage_jit.cu", 0, nullptr, nullptr) ==
                 NVRTC_SUCCESS,
               "nvrtcCreateProgram failed in compile_whole_stage_to_ptx_cpu_only");
  nvrtcResult cr = nvrtcCompileProgram(nprog, static_cast<int>(opts.size()), opts.data());
  if (cr != NVRTC_SUCCESS) {
    size_t log_sz = 0;
    nvrtcGetProgramLogSize(nprog, &log_sz);
    std::string log(log_sz, '\0');
    nvrtcGetProgramLog(nprog, log.data());
    nvrtcDestroyProgram(&nprog);
    CUDF_FAIL("NVRTC compile failed for whole_stage kernel " + kernel_name + ":\n" + log);
  }
  size_t ptx_sz = 0;
  nvrtcGetPTXSize(nprog, &ptx_sz);
  ptx.resize(ptx_sz);
  nvrtcGetPTX(nprog, ptx.data());
  nvrtcDestroyProgram(&nprog);

  std::lock_guard<std::mutex> lk(ptx_mtx);
  auto [it, _] = ptx_cache.emplace(key, std::move(ptx));
  return it->second;
}

whole_stage_program* load_whole_stage_program_from_ptx(std::string const& ptx,
                                                       std::string const& kernel_name)
{
  static std::mutex load_mtx;
  static std::unordered_map<std::string, whole_stage_program*> loaded_cache;

  std::string const key = kernel_name + "\n" + ptx;
  {
    std::lock_guard<std::mutex> lk(load_mtx);
    auto it = loaded_cache.find(key);
    if (it != loaded_cache.end()) { return it->second; }
  }

  auto* wp        = new whole_stage_program();
  wp->cached      = true;
  auto const& api = WholeStageDriverApi::get();
  CUDF_EXPECTS(api.mod_load(&wp->mod, ptx.data()) == CUDA_SUCCESS, "cuModuleLoadData failed");
  CUDF_EXPECTS(api.mod_func(&wp->func, wp->mod, kernel_name.c_str()) == CUDA_SUCCESS,
               "cuModuleGetFunction failed for " + kernel_name);

  std::lock_guard<std::mutex> lk(load_mtx);
  auto [it, inserted] = loaded_cache.emplace(key, wp);
  if (!inserted) {
    api.mod_unload(wp->mod);
    delete wp;
    return it->second;
  }
  return wp;
}

whole_stage_program* compile_whole_stage_program(std::string const& body_cuda_src,
                                                 std::string const& kernel_name,
                                                 uint32_t preamble_flags)
{
  static std::mutex cache_mtx;
  static std::unordered_map<std::string, whole_stage_program*> prog_cache;

  std::string const cache_key = std::to_string(preamble_flags) + ":" + kernel_name + "\n" + body_cuda_src;
  {
    std::lock_guard<std::mutex> lk(cache_mtx);
    auto it = prog_cache.find(cache_key);
    if (it != prog_cache.end()) { return it->second; }
  }

  int dev = 0, major = 8, minor = 0;
  CUDF_CUDA_TRY(cudaGetDevice(&dev));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  std::string const arch = "compute_" + std::to_string(major * 10 + minor);

  std::string const ptx =
    compile_whole_stage_to_ptx_cpu_only(body_cuda_src, kernel_name, preamble_flags, arch);
  auto* wp = load_whole_stage_program_from_ptx(ptx, kernel_name);

  std::lock_guard<std::mutex> lk(cache_mtx);
  auto [it, _] = prog_cache.emplace(cache_key, wp);
  return it->second;
}

void destroy_whole_stage_program(whole_stage_program* prog)
{
  if (prog != nullptr && !prog->cached) {
    if (prog->mod != nullptr) { WholeStageDriverApi::get().mod_unload(prog->mod); }
    delete prog;
  }
}

// ---------------- Standalone Generic FSST Fused Filter Entry Point ----------------

std::unique_ptr<cudf::column> run_fsst_fused_filter(col_source_desc const& fsst_src,
                                                    uint8_t op_kind,
                                                    std::string const& literal,
                                                    cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr)
{
  auto const n = static_cast<cudf::size_type>(fsst_src.num_rows);
  auto null_buf = (fsst_src.has_nulls && fsst_src.null_mask != nullptr)
                    ? cudf::copy_bitmask(reinterpret_cast<cudf::bitmask_type const*>(fsst_src.null_mask),
                                         static_cast<cudf::size_type>(fsst_src.col_offset),
                                         static_cast<cudf::size_type>(fsst_src.col_offset) + n,
                                         stream,
                                         mr)
                    : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr);
  auto const nc = (null_buf.size() > 0)
                    ? cudf::null_count(static_cast<cudf::bitmask_type const*>(null_buf.data()), 0, n, stream)
                    : 0;
  auto out_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::BOOL8}, n, std::move(null_buf), nc, stream, mr);
  if (n > 0) {
    rmm::device_uvector<uint8_t> d_lit(std::max<size_t>(literal.size(), 1u), stream, mr);
    if (!literal.empty()) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        d_lit.data(), literal.data(), literal.size(), cudaMemcpyHostToDevice, stream.get()));
    }
    uint32_t const grid = std::min<uint32_t>((fsst_src.num_rows + 255u) / 256u, 2048u);
    ws_fsst_filter_kernel<<<grid, 256, 0, stream.get()>>>(
      fsst_src, op_kind, d_lit.data(), static_cast<uint32_t>(literal.size()),
      reinterpret_cast<uint8_t*>(out_col->mutable_view().head()));
  }
  return out_col;
}

// ---------------- Native GPU Open-Addressing Hash-Agg Task State ----------------

struct hash_agg_task_state {
  whole_stage_program* prog{nullptr};
  std::vector<cudf::data_type> key_dtypes;
  std::vector<agg_kind> agg_kinds;
  std::vector<uint64_t> const_bits;
  uint32_t capacity{65536u};
  uint32_t max_load{42598u};
  bool any_rows{false};

  rmm::device_uvector<uint8_t> d_agg_kinds;
  rmm::device_uvector<uint32_t> ht_state;
  rmm::device_uvector<uint64_t> ht_keys;
  rmm::device_uvector<uint16_t> ht_null_bits;
  rmm::device_uvector<double> ht_f64;
  rmm::device_uvector<long long> ht_i64;
  rmm::device_uvector<unsigned long long> ht_cnt;
  rmm::device_uvector<uint32_t> ht_used_cnt;
  rmm::device_uvector<uint32_t> overflow_flag;
  rmm::device_buffer d_args;
  std::vector<std::unique_ptr<cudf::table>> flushed_tables;

  hash_agg_task_state(whole_stage_program& p,
                      std::vector<cudf::data_type> const& kd,
                      std::vector<agg_kind> const& ak,
                      uint32_t init_cap,
                      std::vector<uint64_t> const& cb,
                      cuda::stream_ref stream,
                      rmm::device_async_resource_ref mr)
    : prog(&p),
      key_dtypes(kd),
      agg_kinds(ak),
      const_bits(cb),
      d_agg_kinds(ak.size(), stream, mr),
      ht_state(0, stream, mr),
      ht_keys(0, stream, mr),
      ht_null_bits(0, stream, mr),
      ht_f64(0, stream, mr),
      ht_i64(0, stream, mr),
      ht_cnt(0, stream, mr),
      ht_used_cnt(1, stream, mr),
      overflow_flag(1, stream, mr),
      d_args(sizeof(WsStageArgs), stream, mr)
  {
    CUDF_EXPECTS(kd.size() <= kMaxStageGroupKeys, "whole_stage hash_agg supports up to 4 composite key words");
    CUDF_EXPECTS(!ak.empty() && ak.size() <= kMaxStageAggs, "whole_stage hash_agg supports 1..32 aggs");

    uint32_t cap = 64u;
    if (kd.empty()) {
      cap = 1u;
    } else {
      while (cap < init_cap && cap < (1u << 23)) { cap <<= 1u; }
    }
    capacity = cap;
    max_load = (cap == 1u) ? 1u : static_cast<uint32_t>(cap * 0.55);

    std::vector<uint8_t> h_ak(ak.size());
    for (size_t i = 0; i < ak.size(); ++i) { h_ak[i] = static_cast<uint8_t>(ak[i]); }
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      d_agg_kinds.data(), h_ak.data(), h_ak.size(), cudaMemcpyHostToDevice, stream.get()));

    allocate_and_reset(stream);
  }

  void allocate_and_reset(cuda::stream_ref stream)
  {
    size_t const na = agg_kinds.size();
    size_t const nk = std::max<size_t>(key_dtypes.size(), 1u);
    ht_state.resize(capacity, stream);
    ht_keys.resize(static_cast<size_t>(capacity) * nk, stream);
    ht_null_bits.resize(capacity, stream);
    ht_f64.resize(static_cast<size_t>(capacity) * na, stream);
    ht_i64.resize(static_cast<size_t>(capacity) * na, stream);
    ht_cnt.resize(static_cast<size_t>(capacity) * na, stream);
    reset_buffers(stream);
  }

  void reset_buffers(cuda::stream_ref stream)
  {
    CUDF_CUDA_TRY(cudaMemsetAsync(ht_used_cnt.data(), 0, sizeof(uint32_t), stream.get()));
    CUDF_CUDA_TRY(cudaMemsetAsync(overflow_flag.data(), 0, sizeof(uint32_t), stream.get()));
    uint32_t const grid = std::min<uint32_t>((capacity + 255u) / 256u, 2048u);
    ws_init_hash_agg_kernel<<<grid, 256, 0, stream.get()>>>(
      capacity,
      static_cast<uint32_t>(agg_kinds.size()),
      d_agg_kinds.data(),
      ht_state.data(),
      ht_f64.data(),
      ht_i64.data(),
      ht_cnt.data());
  }

  std::unique_ptr<cudf::table> extract_occupied_table(cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr)
  {
    rmm::device_uvector<uint32_t> d_flags(capacity, stream, mr);
    rmm::device_uvector<uint32_t> d_scan(capacity + 1u, stream, mr);
    uint32_t const grid = std::min<uint32_t>((capacity + 255u) / 256u, 2048u);
    ws_mark_occupied_kernel<<<grid, 256, 0, stream.get()>>>(ht_state.data(), capacity, d_flags.data());
    CUDF_CUDA_TRY(cudaMemsetAsync(d_scan.data() + capacity, 0, sizeof(uint32_t), stream.get()));
    thrust::exclusive_scan(
      rmm::exec_policy_nosync(stream), d_flags.begin(), d_flags.end(), d_scan.begin());

    uint32_t last_flag = 0u, last_scan = 0u;
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &last_flag, d_flags.data() + capacity - 1u, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &last_scan, d_scan.data() + capacity - 1u, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();

    uint32_t const n_occ = last_scan + last_flag;
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.reserve(key_dtypes.size() + agg_kinds.size());

    if (n_occ == 0u) {
      for (auto const& dt : key_dtypes) { cols.push_back(cudf::make_empty_column(dt)); }
      for (auto k : agg_kinds) {
        auto dt = (k == agg_kind::SUM_F64 || k == agg_kind::MIN_F64 || k == agg_kind::MAX_F64)
                    ? cudf::data_type{cudf::type_id::FLOAT64}
                    : cudf::data_type{cudf::type_id::INT64};
        cols.push_back(cudf::make_empty_column(dt));
      }
      return std::make_unique<cudf::table>(std::move(cols));
    }

    rmm::device_uvector<uint32_t> occ_slots(n_occ, stream, mr);
    ws_compact_slots_kernel<<<grid, 256, 0, stream.get()>>>(
      ht_state.data(), d_scan.data(), capacity, occ_slots.data());

    uint32_t const eg = std::min<uint32_t>((n_occ + 255u) / 256u, 1024u);
    rmm::device_uvector<uint32_t> d_nc(1, stream, mr);

    for (size_t ki = 0; ki < key_dtypes.size(); ++ki) {
      auto const dt  = key_dtypes[ki];
      auto nmask     = cudf::create_null_mask(static_cast<cudf::size_type>(n_occ), cudf::mask_state::ALL_NULL, stream, mr);
      auto col       = cudf::make_fixed_width_column(dt, static_cast<cudf::size_type>(n_occ), std::move(nmask), 0, stream, mr);
      auto* mptr     = reinterpret_cast<uint32_t*>(col->mutable_view().null_mask());
      CUDF_CUDA_TRY(cudaMemsetAsync(d_nc.data(), 0, sizeof(uint32_t), stream.get()));
      auto const tid = dt.id();
      uint32_t const nk_u = static_cast<uint32_t>(key_dtypes.size());
      if (tid == cudf::type_id::INT64 || tid == cudf::type_id::DECIMAL64 ||
          tid == cudf::type_id::TIMESTAMP_MICROSECONDS) {
        ws_extract_key_col_kernel<int64_t><<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_keys.data(), ht_null_bits.data(), nk_u, static_cast<uint32_t>(ki),
          static_cast<int64_t*>(col->mutable_view().head()), mptr, d_nc.data());
      } else if (tid == cudf::type_id::INT32 || tid == cudf::type_id::DECIMAL32 ||
                 tid == cudf::type_id::TIMESTAMP_DAYS) {
        ws_extract_key_col_kernel<int32_t><<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_keys.data(), ht_null_bits.data(), nk_u, static_cast<uint32_t>(ki),
          static_cast<int32_t*>(col->mutable_view().head()), mptr, d_nc.data());
      } else if (tid == cudf::type_id::INT16) {
        ws_extract_key_col_kernel<int16_t><<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_keys.data(), ht_null_bits.data(), nk_u, static_cast<uint32_t>(ki),
          static_cast<int16_t*>(col->mutable_view().head()), mptr, d_nc.data());
      } else {
        ws_extract_key_col_kernel<int8_t><<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_keys.data(), ht_null_bits.data(), nk_u, static_cast<uint32_t>(ki),
          static_cast<int8_t*>(col->mutable_view().head()), mptr, d_nc.data());
      }
      uint32_t h_nc = 0u;
      CUDF_CUDA_TRY(cudaMemcpyAsync(&h_nc, d_nc.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
      stream.sync();
      col->set_null_count(static_cast<cudf::size_type>(h_nc));
      cols.push_back(std::move(col));
    }

    for (size_t ai = 0; ai < agg_kinds.size(); ++ai) {
      auto const k       = agg_kinds[ai];
      bool const is_f64  = (k == agg_kind::SUM_F64 || k == agg_kind::MIN_F64 || k == agg_kind::MAX_F64);
      bool const is_d128 = (k == agg_kind::SUM_DEC128);
      auto nmask = cudf::create_null_mask(static_cast<cudf::size_type>(n_occ), cudf::mask_state::ALL_NULL, stream, mr);
      auto col   = is_d128
        ? cudf::make_fixed_width_column(
            cudf::data_type{cudf::type_id::DECIMAL128, 0}, static_cast<cudf::size_type>(n_occ), std::move(nmask), 0, stream, mr)
        : cudf::make_numeric_column(
            cudf::data_type{is_f64 ? cudf::type_id::FLOAT64 : cudf::type_id::INT64},
            static_cast<cudf::size_type>(n_occ), std::move(nmask), 0, stream, mr);
      auto* mptr = reinterpret_cast<uint32_t*>(col->mutable_view().null_mask());
      CUDF_CUDA_TRY(cudaMemsetAsync(d_nc.data(), 0, sizeof(uint32_t), stream.get()));
      if (is_d128) {
        ws_extract_agg_i128_kernel<<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_i64.data(), reinterpret_cast<long long const*>(ht_f64.data()),
          ht_cnt.data(), static_cast<uint32_t>(agg_kinds.size()), static_cast<uint32_t>(ai),
          static_cast<__int128*>(col->mutable_view().head()), mptr, d_nc.data());
      } else if (is_f64) {
        ws_extract_agg_f64_kernel<<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_f64.data(), ht_cnt.data(),
          static_cast<uint32_t>(agg_kinds.size()), static_cast<uint32_t>(ai),
          col->mutable_view().data<double>(), mptr, d_nc.data());
      } else {
        ws_extract_agg_i64_kernel<<<eg, 256, 0, stream.get()>>>(
          occ_slots.data(), n_occ, ht_i64.data(), ht_cnt.data(),
          static_cast<uint32_t>(agg_kinds.size()), static_cast<uint32_t>(ai),
          (k == agg_kind::COUNT_I64) ? 1u : 0u,
          col->mutable_view().data<int64_t>(), mptr, d_nc.data());
      }
      uint32_t h_nc = 0u;
      CUDF_CUDA_TRY(cudaMemcpyAsync(&h_nc, d_nc.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
      stream.sync();
      col->set_null_count(static_cast<cudf::size_type>(h_nc));
      cols.push_back(std::move(col));
    }
    return std::make_unique<cudf::table>(std::move(cols));
  }
};

hash_agg_task_state* open_hash_agg_task(whole_stage_program& prog,
                                        std::vector<cudf::data_type> const& key_dtypes,
                                        std::vector<agg_kind> const& agg_kinds,
                                        uint32_t initial_capacity,
                                        std::vector<uint64_t> const& const_bits,
                                        cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr)
{
  CUDF_EXPECTS(const_bits.size() <= kMaxStageConsts, "too many const_bits in open_hash_agg_task");
  return new hash_agg_task_state(prog, key_dtypes, agg_kinds, initial_capacity, const_bits, stream, mr);
}

void add_batch_whole_stage_agg(hash_agg_task_state& state,
                               std::vector<col_source_desc> const& fact_sources,
                               uint32_t num_rows,
                               std::vector<broadcast_probe_table const*> const& probe_tables,
                               std::vector<col_source_desc> const& dim_payload_sources,
                               std::vector<uint64_t> const& const_bits,
                               cuda::stream_ref stream,
                               rmm::device_async_resource_ref mr)
{
  if (num_rows == 0u) { return; }
  CUDF_EXPECTS(fact_sources.size() <= kMaxStageFactCols, "too many fact cols in whole_stage");
  CUDF_EXPECTS(probe_tables.size() <= kMaxStageDims, "too many broadcast dims in whole_stage");
  CUDF_EXPECTS(dim_payload_sources.size() <= kMaxStageDimCols, "too many dim payload cols in whole_stage");
  auto const& active_consts = const_bits.empty() ? state.const_bits : const_bits;
  CUDF_EXPECTS(active_consts.size() <= kMaxStageConsts, "too many const_bits in whole_stage");

  rmm::device_uvector<uint32_t> d_row_progress(num_rows, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(d_row_progress.data(), 0, static_cast<size_t>(num_rows) * sizeof(uint32_t), stream.get()));

  uint32_t const grid = std::min<uint32_t>((num_rows + 255u) / 256u, 2048u);

  for (int attempt = 0; attempt < 64; ++attempt) {
    WsStageArgs args{};
    for (size_t i = 0; i < fact_sources.size(); ++i) { args.fact_cols[i] = fact_sources[i]; }
    for (size_t i = 0; i < probe_tables.size(); ++i) { args.dims[i] = probe_tables[i]->dev; }
    for (size_t i = 0; i < dim_payload_sources.size(); ++i) { args.dim_cols[i] = dim_payload_sources[i]; }
    for (size_t i = 0; i < active_consts.size(); ++i) { args.const_bits[i] = active_consts[i]; }
    args.num_rows       = num_rows;
    args.num_fact_cols  = static_cast<uint32_t>(fact_sources.size());
    args.num_dims       = static_cast<uint32_t>(probe_tables.size());
    args.num_dim_cols   = static_cast<uint32_t>(dim_payload_sources.size());
    args.num_group_keys = static_cast<uint32_t>(state.key_dtypes.size());
    args.num_aggs       = static_cast<uint32_t>(state.agg_kinds.size());
    args.ht_mask        = state.capacity - 1u;
    args.ht_max_load    = state.max_load;
    args.ht_state       = state.ht_state.data();
    args.ht_keys        = state.ht_keys.data();
    args.ht_null_bits   = state.ht_null_bits.data();
    args.ht_f64         = state.ht_f64.data();
    args.ht_i64         = state.ht_i64.data();
    args.ht_cnt         = state.ht_cnt.data();
    args.ht_used_cnt    = state.ht_used_cnt.data();
    args.overflow_flag  = state.overflow_flag.data();
    args.row_progress   = d_row_progress.data();

    CUDF_CUDA_TRY(cudaMemsetAsync(state.overflow_flag.data(), 0, sizeof(uint32_t), stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      state.d_args.data(), &args, sizeof(WsStageArgs), cudaMemcpyHostToDevice, stream.get()));

    void* arg_ptr   = state.d_args.data();
    void* kparams[] = {&arg_ptr};
    CUresult cr     = WholeStageDriverApi::get().launch(
      state.prog->func, grid, 1, 1, 256, 1, 1, 0, static_cast<CUstream>(stream.get()), kparams, nullptr);
    CUDF_EXPECTS(cr == CUDA_SUCCESS, "cuLaunchKernel failed in add_batch_whole_stage_agg");
    state.any_rows = true;

    if (state.key_dtypes.empty()) {
      // Global reduce (1 slot): never overflows, ZERO stream.sync() per batch!
      return;
    }

    uint32_t h_ovf = 0u;
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &h_ovf, state.overflow_flag.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    if (h_ovf == 0u) { return; }

    // High-Card Agg Step 1: Grow cleanly up to 8M slots (1 << 23) to eliminate flush/rescan churn!
    auto flushed = state.extract_occupied_table(stream, mr);
    if (flushed->num_rows() > 0) { state.flushed_tables.push_back(std::move(flushed)); }
    if (state.capacity < (1u << 23)) {
      state.capacity = std::min<uint32_t>(std::max<uint32_t>(state.capacity << 2u, 1u << 20), 1u << 23);
      state.max_load = static_cast<uint32_t>(state.capacity * 0.55);
      state.allocate_and_reset(stream);
    } else {
      state.reset_buffers(stream);
    }
  }
  CUDF_FAIL("whole_stage hash_agg exceeded max overflow flush retries");
}

std::unique_ptr<cudf::table> finish_hash_agg_task(hash_agg_task_state& state,
                                                  cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::table>> parts;
  for (auto& ft : state.flushed_tables) {
    if (ft && ft->num_rows() > 0) { parts.push_back(std::move(ft)); }
  }
  state.flushed_tables.clear();

  if (state.any_rows) {
    auto cur = state.extract_occupied_table(stream, mr);
    if (cur->num_rows() > 0 || parts.empty()) { parts.push_back(std::move(cur)); }
  } else {
    return state.extract_occupied_table(stream, mr);
  }
  if (parts.size() == 1) { return std::move(parts[0]); }
  std::vector<cudf::table_view> views;
  views.reserve(parts.size());
  for (auto const& t : parts) { views.push_back(t->view()); }
  return cudf::concatenate(views, stream, mr);
}

void destroy_hash_agg_task(hash_agg_task_state* state) { delete state; }

// ---------------- Phase 3 (Pillar 4-Read): Zero-Unpack LSHF Frame -> Whole-Stage Agg ----------------

namespace {

constexpr uint32_t kWsLshfMagic = 0x4648534Cu;

struct WsShufColMeta {
  uint64_t payload_offset;
  uint64_t payload_size;
  uint64_t null_offset;
  uint32_t null_size;
  uint32_t null_count;
  uint32_t extra;
  uint8_t encoding;
  uint8_t has_nulls;
  int8_t scale;
  uint8_t type_id;
};
static_assert(sizeof(WsShufColMeta) == 40);

struct WsLshfHeader {
  uint32_t magic;
  uint32_t num_rows;
  uint32_t num_cols;
  uint32_t pad;
};
static_assert(sizeof(WsLshfHeader) == 16);

constexpr uint64_t ws_align8(uint64_t v) { return (v + 7ULL) & ~7ULL; }

struct alignas(8) WsPartScatterArgsHost {
  col_source_desc fact_cols[kMaxStageFactCols];
  device_probe_table dims[kMaxStageDims];
  col_source_desc dim_cols[kMaxStageDimCols];
  uint32_t num_rows;
  uint32_t num_parts;
  uint32_t num_out_cols;
  uint32_t pad;
  uint32_t* part_counts;
  void* out_data[kMaxStageFactCols];
  uint32_t* out_masks[kMaxStageFactCols];
  uint64_t const_bits[kMaxStageConsts];
};

}  // namespace

bool try_add_lshf_frame_whole_stage_agg(
  hash_agg_task_state& state,
  uint8_t const* host_lshf_hdr,
  size_t host_hdr_len,
  uint8_t const* dev_lshf_base,
  size_t dev_frame_len,
  std::vector<int32_t> const& selected_cols,
  std::vector<broadcast_probe_table const*> const& probe_tables,
  std::vector<col_source_desc> const& dim_payload_sources,
  std::vector<uint64_t> const& const_bits,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  if (host_hdr_len < sizeof(WsLshfHeader)) { return false; }
  WsLshfHeader hdr{};
  std::memcpy(&hdr, host_lshf_hdr, sizeof(WsLshfHeader));
  if (hdr.magic != kWsLshfMagic) { return false; }
  if (hdr.num_rows == 0u) { return true; }
  size_t const meta_bytes = sizeof(WsLshfHeader) + static_cast<size_t>(hdr.num_cols) * sizeof(WsShufColMeta);
  if (host_hdr_len < meta_bytes) { return false; }

  std::vector<WsShufColMeta> metas(hdr.num_cols);
  std::memcpy(metas.data(), host_lshf_hdr + sizeof(WsLshfHeader), hdr.num_cols * sizeof(WsShufColMeta));

  uint32_t const nblks = (hdr.num_rows + 255u) >> 8;
  std::vector<col_source_desc> fact_srcs;
  fact_srcs.reserve(selected_cols.size());

  for (int32_t ci : selected_cols) {
    if (ci < 0 || static_cast<uint32_t>(ci) >= hdr.num_cols) { return false; }
    WsShufColMeta const& m = metas[static_cast<size_t>(ci)];
    if (m.payload_offset + m.payload_size > dev_frame_len) { return false; }

    auto const tid = static_cast<cudf::type_id>(m.type_id);
    if (tid == cudf::type_id::STRING || tid == cudf::type_id::DICTIONARY32 ||
        tid == cudf::type_id::DECIMAL128) {
      return false;
    }
    uint8_t const ew = static_cast<uint8_t>(cudf::size_of(cudf::data_type{tid}));
    uint32_t const* nmask =
      (m.has_nulls != 0u && m.null_size > 0u)
        ? reinterpret_cast<uint32_t const*>(dev_lshf_base + m.null_offset)
        : nullptr;
    uint8_t const* payload = dev_lshf_base + m.payload_offset;

    if (m.encoding == 0u) {  // RAW_FIXED
      col_source_desc cd{};
      cd.kind       = static_cast<uint8_t>(source_kind::RAW);
      cd.has_nulls  = (nmask != nullptr) ? 1u : 0u;
      cd.null_mask  = nmask;
      cd.elem_width = ew;
      cd.raw_ptr    = payload;
      cd.num_rows   = hdr.num_rows;
      fact_srcs.push_back(cd);
    } else if (m.encoding == 1u || m.encoding == 7u) {  // FOR_BITPACK or FLOAT_ALP
      double inv_sc = 1.0;
      uint8_t const* for_ptr = payload;
      if (m.encoding == 7u) {
        // FLOAT_ALP stores an 8-byte scale header (double inv_scale = 10^-f) in extra/scale
        int32_t const f_exp = static_cast<int32_t>(m.extra);
        inv_sc              = std::pow(10.0, -static_cast<double>(f_exp));
      }
      size_t const off_min  = 0u;
      size_t const off_bw   = off_min + static_cast<size_t>(nblks) * sizeof(int64_t);
      size_t const off_cwo  = static_cast<size_t>(ws_align8(off_bw + static_cast<size_t>(nblks)));
      size_t const off_pack = static_cast<size_t>(ws_align8(off_cwo + static_cast<size_t>(nblks) * sizeof(uint32_t)));
      fact_srcs.push_back(make_lshf_for256_source(
        reinterpret_cast<int64_t const*>(for_ptr + off_min),
        reinterpret_cast<uint8_t const*>(for_ptr + off_bw),
        reinterpret_cast<uint32_t const*>(for_ptr + off_cwo),
        reinterpret_cast<uint64_t const*>(for_ptr + off_pack),
        nmask,
        hdr.num_rows,
        ew,
        inv_sc));
    } else {
      return false;  // fallback to full LSHF decode for LZ4 / DICT_BITPACK / BIGRAM
    }
  }

  add_batch_whole_stage_agg(state, fact_srcs, hdr.num_rows, probe_tables, dim_payload_sources, const_bits, stream, mr);
  return true;
}

// ---------------- Phase 4 (Pillar 4-Write): Fused Stage -> Murmur3 Partition Scatter ----------------

stage_partition_result run_whole_stage_partition_scatter(
  whole_stage_program& count_prog,
  whole_stage_program& scatter_prog,
  std::vector<col_source_desc> const& fact_sources,
  uint32_t num_rows,
  std::vector<broadcast_probe_table const*> const& probe_tables,
  std::vector<col_source_desc> const& dim_payload_sources,
  std::vector<cudf::data_type> const& out_dtypes,
  int32_t num_partitions,
  std::vector<uint64_t> const& const_bits,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  CUDF_EXPECTS(num_partitions > 0, "num_partitions must be > 0");
  CUDF_EXPECTS(out_dtypes.size() <= kMaxStageFactCols, "too many output cols in stage partition");
  CUDF_EXPECTS(const_bits.size() <= kMaxStageConsts, "too many const_bits in stage partition");

  stage_partition_result res{};
  res.splits.assign(static_cast<size_t>(num_partitions), 0);

  if (num_rows == 0u) {
    std::vector<std::unique_ptr<cudf::column>> empty_cols;
    empty_cols.reserve(out_dtypes.size());
    for (auto const& dt : out_dtypes) { empty_cols.push_back(cudf::make_empty_column(dt)); }
    res.partitioned_table = std::make_unique<cudf::table>(std::move(empty_cols));
    return res;
  }

  rmm::device_uvector<uint32_t> d_counts(static_cast<size_t>(num_partitions), stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(
    d_counts.data(), 0, static_cast<size_t>(num_partitions) * sizeof(uint32_t), stream.get()));

  WsPartScatterArgsHost args{};
  for (size_t i = 0; i < fact_sources.size(); ++i) { args.fact_cols[i] = fact_sources[i]; }
  for (size_t i = 0; i < probe_tables.size(); ++i) { args.dims[i] = probe_tables[i]->dev; }
  for (size_t i = 0; i < dim_payload_sources.size(); ++i) { args.dim_cols[i] = dim_payload_sources[i]; }
  for (size_t i = 0; i < const_bits.size(); ++i) { args.const_bits[i] = const_bits[i]; }
  args.num_rows     = num_rows;
  args.num_parts    = static_cast<uint32_t>(num_partitions);
  args.num_out_cols = static_cast<uint32_t>(out_dtypes.size());
  args.part_counts  = d_counts.data();

  rmm::device_buffer d_args(sizeof(WsPartScatterArgsHost), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    d_args.data(), &args, sizeof(WsPartScatterArgsHost), cudaMemcpyHostToDevice, stream.get()));

  uint32_t const grid = std::min<uint32_t>((num_rows + 255u) / 256u, 2048u);
  void* arg_ptr       = d_args.data();
  void* kparams[]     = {&arg_ptr};

  // Pass 1: Fused Filter + Probe + Murmur3 partition count (ZERO intermediate HBM!)
  CUresult cr1 = WholeStageDriverApi::get().launch(
    count_prog.func, grid, 1, 1, 256, 1, 1, 0, static_cast<CUstream>(stream.get()), kparams, nullptr);
  CUDF_EXPECTS(cr1 == CUDA_SUCCESS, "cuLaunchKernel failed in whole_stage partition count");

  std::vector<uint32_t> h_counts(static_cast<size_t>(num_partitions), 0u);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    h_counts.data(), d_counts.data(), h_counts.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();

  std::vector<uint32_t> h_offsets(static_cast<size_t>(num_partitions), 0u);
  uint32_t total_out = 0u;
  for (int32_t p = 0; p < num_partitions; ++p) {
    h_offsets[static_cast<size_t>(p)] = total_out;
    total_out += h_counts[static_cast<size_t>(p)];
    res.splits[static_cast<size_t>(p)] = static_cast<int32_t>(total_out);
  }

  std::vector<std::unique_ptr<cudf::column>> out_cols;
  out_cols.reserve(out_dtypes.size());
  if (total_out == 0u) {
    for (auto const& dt : out_dtypes) { out_cols.push_back(cudf::make_empty_column(dt)); }
    res.partitioned_table = std::make_unique<cudf::table>(std::move(out_cols));
    return res;
  }

  for (size_t c = 0; c < out_dtypes.size(); ++c) {
    auto nmask = cudf::create_null_mask(
      static_cast<cudf::size_type>(total_out), cudf::mask_state::ALL_NULL, stream, mr);
    auto col = cudf::make_fixed_width_column(
      out_dtypes[c], static_cast<cudf::size_type>(total_out), std::move(nmask), 0, stream, mr);
    args.out_data[c]  = col->mutable_view().head();
    args.out_masks[c] = reinterpret_cast<uint32_t*>(col->mutable_view().null_mask());
    out_cols.push_back(std::move(col));
  }

  // Load starting per-partition write cursors into d_counts and launch Pass 2 Fused Scatter!
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    d_counts.data(), h_offsets.data(), h_offsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    d_args.data(), &args, sizeof(WsPartScatterArgsHost), cudaMemcpyHostToDevice, stream.get()));

  CUresult cr2 = WholeStageDriverApi::get().launch(
    scatter_prog.func, grid, 1, 1, 256, 1, 1, 0, static_cast<CUstream>(stream.get()), kparams, nullptr);
  CUDF_EXPECTS(cr2 == CUDA_SUCCESS, "cuLaunchKernel failed in whole_stage partition scatter");

  for (auto& col : out_cols) {
    auto const nc = cudf::null_count(
      reinterpret_cast<cudf::bitmask_type const*>(col->view().null_mask()),
      0,
      static_cast<cudf::size_type>(total_out),
      stream);
    col->set_null_count(nc);
  }
  res.partitioned_table = std::make_unique<cudf::table>(std::move(out_cols));
  return res;
}

std::unique_ptr<cudf::table> run_whole_stage_materialize(
  whole_stage_program& count_prog,
  whole_stage_program& scatter_prog,
  std::vector<col_source_desc> const& fact_sources,
  uint32_t num_rows,
  std::vector<broadcast_probe_table const*> const& probe_tables,
  std::vector<col_source_desc> const& dim_payload_sources,
  std::vector<cudf::data_type> const& out_dtypes,
  std::vector<uint64_t> const& const_bits,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  // Single-partition specialization of run_whole_stage_partition_scatter:
  // 2-pass count + compact scatter directly into output cudf::table (zero intermediate HBM!)
  auto res = run_whole_stage_partition_scatter(
    count_prog, scatter_prog, fact_sources, num_rows, probe_tables, dim_payload_sources, out_dtypes, 1, const_bits, stream, mr);
  return std::move(res.partitioned_table);
}

}  // namespace whole_stage
}  // namespace cudf
