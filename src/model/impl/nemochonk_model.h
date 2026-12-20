// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// NemoChonk (Mistral Large 5 architecture) on Metal, docs/nemochonk.md: the tier-0 forward pass of one sequence
// on the consolidated checkpoint as Mistral publishes it, and the engine's model around it.
//
// Per block (docs/nemochonk.md 1): the block's inputs read from the S residual streams (nc_read: a fixed mix of
// the streams, RMSNorm; a MoE block also reads its shortcut there, before the mixer), the mixer (a Gated
// DeltaProduct, nc_gdp_*; or the sparse MQA: DeepSeek-V4.1's latent attention over [k | v] rows of 512, the
// lightning indexer's top-2048 above 2048 visible tokens), its write into the streams (nc_write); then the FFN
// (dense, or the shortcut latent MoE: router and down projection on the shortcut, the MXFP4 experts in the
// latent space, its RMSNorm and up projection, plus the shared expert on the FFN input) and its write.
// Weights: bf16 as stored (Gated DeltaProduct, routers, latent projections, embeddings, head); the MXFP8
// matrices (bf16 values with a power-of-two fp32 scale per 32 inputs in the checkpoint) quantized at load as
// vLLM does (e4m3 codes, e8m0 scales: ink_gemv_mxfp8); the MXFP4 experts as stored (ds4_gemv_f4), resident when
// they fit, else read from the SSD into an LRU pool (GLM-5's expert cache).
#pragma once

#include <map>

#include "glm5_model.h"  // glm5::Enc; the expert cache's pattern
#include "nemochonk.h"

namespace espetero::native::nemochonk {

// glm5::Enc, and with ESPETERO_NEMOCHONK_PROF set a command buffer per dispatch whose GPU time is summed by kernel
// (printed by prof_report(); development only: every dispatch waits for the GPU).
struct Enc : glm5::Enc {
  using glm5::Enc::Enc;
  static bool prof() {
    static const bool on = std::getenv("ESPETERO_NEMOCHONK_PROF") != nullptr;
    return on;
  }
  static std::map<std::string, std::pair<double, long>>& table() {
    static std::map<std::string, std::pair<double, long>> t;
    return t;
  }
  std::string last;
  void pipe(const char* n) {
    if (prof()) {
      if (!last.empty()) {
        const double g0 = gpu_ms;
        flush();
        auto& t = table()[last];
        t.first += gpu_ms - g0;
        t.second += 1;
      }
      last = n;
    }
    glm5::Enc::pipe(n);
  }
  static void prof_report() {
    if (!prof()) return;
    std::vector<std::pair<double, std::string>> v;
    double all = 0;
    for (auto& [k, x] : table()) v.push_back({x.first, k}), all += x.first;
    std::sort(v.rbegin(), v.rend());
    std::fprintf(stderr, "kernel GPU time (%.1f ms in all):\n", all);
    for (auto& [ms, k] : v) std::fprintf(stderr, "  %-22s %9.2f ms %6ld dispatches\n", k.c_str(), ms, table()[k].second);
    table().clear();
  }
};

enum Fmt : int { kBF16 = 2, kF32 = 3, kMX8 = 6, kMX4 = 7 };
struct Mat {
  int fmt = kBF16, N = 0, K = 0;
  Buf w, s;
};

// fp32 -> e4m3 (fn), round to nearest even; |x| <= 448 (the callers clamp).
inline uint8_t e4m3_of(float x) {
  const uint8_t sign = std::signbit(x) ? 0x80 : 0;
  float a = std::fabs(x);
  if (!(a > 0.0f)) return sign;
  a = std::min(a, 448.0f);
  int e = 0;
  std::frexp(a, &e);  // a = m * 2^e, m in [0.5, 1): floor(log2 a) = e - 1
  const float step = a < 0.015625f ? 0.001953125f : std::ldexp(1.0f, e - 1 - 3);
  const float q = std::nearbyint(a / step) * step;
  if (q == 0.0f) return sign;
  std::frexp(q, &e);
  const int E = e - 1;
  if (E < -6) return uint8_t(sign | uint8_t(q / 0.001953125f));  // subnormal: m * 2^-9
  const int mant = int(std::ldexp(q, -E) * 8.0f) - 8;
  return uint8_t(sign | uint8_t((E + 7) << 3) | uint8_t(mant));
}

// A sequence's state (a slot): per Gated DeltaProduct block the recurrent state [gH][gV][128] and the conv state
// [3][C3] (fp32); per attention block the [k | v] rows (half [cap][512]) and the indexer keys (half [cap][128]).
// The MTP block's caches are the last entry (index nb), with their own length.
struct Seq {
  bool used = false;
  int len = 0;
  int mtp_len = 0;
  std::vector<id<MTLBuffer>> st, conv, kv, ik;
  // MTP drafts (TreeSpec::mtp): the MTP caches hold the pairs (h_t, x_{t+1}) of positions t < len - 1; mh is the
  // final-normed state of row len - 1, lh those of the last pass's leaf rows (n_lh of them, forest.h's numbering).
  // Pairs of entries [mtp_len, mtp_len + nq) not yet in the caches (mq_h [nq][D], mq_x [nq]): the next draft runs
  // them with its own rows, a long backlog runs at once. Entries [dbase, ...) a draft wrote for tokens dtok.
  bool mtp_ok = false;
  int n_lh = 0, nq = 0, dbase = -1;
  std::vector<float> mh, lh, mq_h;
  std::vector<int32_t> mq_x, dtok;
};

struct LayerW {
  int mixer = kGdp, ffn = kNone;
  Buf f_a, n_a, c_a;  // attention_connection: read weights, attention_norm, (retention, write)
  Buf f_f, n_f, c_f;  // ffn_connection
  Buf f_s, n_s;       // the MoE shortcut: read weights, shortcut_moe_pre_norm
  // Gated DeltaProduct
  Mat proj, wo;  // proj: [wq | wk | wv | wo_gate | w_beta | w_decay] rows
  Buf conv_w, a, dt, o_norm;
  // sparse MQA
  Mat wq, wkv, wo_attn, iq, ik, iw;  // wkv: [wk | wv] rows (the [k | v] cache row); iq: indexer wq_b; ik: indexer wk
  Buf iq_nw, iq_nb, ik_nw, ik_nb;
  // FFN
  Mat w1, w2;            // dense, or the shared expert
  Mat router, down, up;  // bf16: gate [E, D], routed_expert_down_proj [LAT, D], routed_expert_up_proj [D, LAT]
  Buf bias, lat_norm;
  int xl = -1;  // the routed experts' entry in the expert cache
  // the MTP block also has
  Mat mtp_linear;
  Buf norm_e, norm_h, mtp_norm;
};

// The routed experts (GLM-5's cache, glm5_model.h): a slot holds one expert as stored, w1 codes | w1 scales |
// w2 codes | w2 scales; resident (one slot per expert) when every expert fits, else an LRU pool filled with
// parallel preads (F_NOCACHE) after each layer's routing.
struct XMat {
  int N = 0, K = 0;
  uint64_t woff = 0, soff = 0;
};
struct XPiece {
  int fd = -1;
  uint64_t off = 0, nbytes = 0, dst = 0;
};
struct XLayer {
  XMat m[2];  // w1 [IE, LAT], w2 [LAT, IE]
  std::vector<std::vector<XPiece>> pieces;
  uint64_t bytes = 0;
};
struct ExpertCache {
  std::vector<XLayer> layers;
  uint64_t slot_bytes = 0, total_bytes = 0;
  int n = 0, per_buf = 0, total_experts = 0, E = 0;
  bool resident = false;
  std::vector<int> sbuf;
  std::vector<uint64_t> soff;
  std::vector<id<MTLBuffer>> bufs;
  std::vector<int> key;
  std::vector<uint64_t> stamp;
  std::unordered_map<int, int> where;
  uint64_t clock = 0, hits = 0, misses = 0;
  double read_ms = 0, read_gb = 0;
  int buf_of(int s) const { return resident ? sbuf[size_t(s)] : s / per_buf; }
  uint64_t off_of(int s) const { return resident ? soff[size_t(s)] : uint64_t(s % per_buf) * slot_bytes; }
  uint8_t* host(int s) const { return static_cast<uint8_t*>([bufs[size_t(buf_of(s))] contents]) + off_of(s); }
  Buf at(int s, uint64_t off) const { return Buf{bufs[size_t(buf_of(s))], size_t(off_of(s) + off)}; }
};

class DevModel {
 public:
  // blocks: the first `blocks` (0: all; fewer: development, no head); slots: sequence states (the first one is
  // prefill()'s); max_rows: rows per GPU pass; cache_gb / cache_slots: the expert cache (0: automatic).
  DevModel(const std::string& dir, const std::string& kernels, int blocks, int max_ctx, int slots = 1, int max_rows = 4096,
           double cache_gb = 0, int cache_slots = 0, int max_reads = 64, int eager = 0) {
    idx_.open(dir);
    c_ = idx_.c;
    NB_ = std::min(blocks > 0 ? blocks : int(c_.blocks.size()), int(c_.blocks.size()));
    mtp_ = NB_ == int(c_.blocks.size()) && c_.n_mtp > 0 && idx_.ck.has("mtp_linear.weight") && !env_on("ESPETERO_NEMOCHONK_NO_MTP");
    max_ctx_ = max_ctx;
    T_ = std::max(16, std::min(max_rows, max_ctx));
    max_reads_ = std::max(1, max_reads);
    rt_.init(kernels);
    rt_.serial = true;
    const auto t0 = Clock::now();
    load();
    const double wgb = double(rt_.arena->total()) / 1e9;
    alloc_common();
    seqs_.resize(size_t(std::max(1, slots)));
    for (int i = 0; i < int(seqs_.size()); ++i)
      if (eager <= 0 || i < eager) alloc_seq(seqs_[size_t(i)]);
    ensure_scratch(T_);
    make_cache(cache_gb, cache_slots);
    std::fprintf(stderr, "nemochonk: GPU allocations %.1f GB of a %.1f GB working set (sequences %.2f GB each)\n",
                 double([rt_.dev currentAllocatedSize]) / 1e9, double([rt_.dev recommendedMaxWorkingSetSize]) / 1e9,
                 double(seq_bytes_) / 1e9);
    std::fprintf(stderr, "nemochonk: %d of %d blocks%s, %.2f GB of weights in memory (%.1f s); experts: %s %d (%.1f GB)\n", NB_,
                 int(c_.blocks.size()), mtp_ ? " + MTP" : "", wgb, ms_since(t0) / 1e3, xc_.resident ? "all resident," : "LRU pool of",
                 xc_.n, double(xc_.resident ? xc_.total_bytes : uint64_t(xc_.n) * xc_.slot_bytes) / 1e9);
  }

  int blocks() const { return NB_; }
  const Cfg& cfg() const { return c_; }
  bool has_head() const { return NB_ == int(c_.blocks.size()); }
  bool has_mtp() const { return mtp_; }
  int nseq() const { return int(seqs_.size()); }
  Seq& seq(int i) {
    Seq& q = seqs_.at(size_t(i));
    if (q.st.empty()) alloc_seq(q);
    return q;
  }
  const Seq& seq(int i) const { return seqs_.at(size_t(i)); }
  int max_ctx() const { return max_ctx_; }
  int max_rows() const { return T_; }
  int max_reads() const { return max_reads_; }
  size_t seq_bytes() const { return seq_bytes_; }
  size_t weight_bytes() const { return rt_.arena->total(); }
  Runtime& rt() { return rt_; }
  double gpu_ms() const { return gpu_ms_; }
  std::string cache_json() const {
    char b[256];
    std::snprintf(b, sizeof b, "{\"resident\":%s,\"slots\":%d,\"slot_mb\":%.2f,\"hits\":%llu,\"misses\":%llu,\"read_gb\":%.3f,\"read_ms\":%.1f}",
                  xc_.resident ? "true" : "false", xc_.n, double(xc_.slot_bytes) / 1e6, (unsigned long long)xc_.hits,
                  (unsigned long long)xc_.misses, xc_.read_gb, xc_.read_ms);
    return b;
  }

  // Development: one forward over `ids` continuing sequence 0 (every block's streams dumped when dump_dir is set);
  // the logits of its last `nlog` rows when every block is loaded.
  std::vector<float> prefill(const std::vector<int32_t>& ids, const std::string& dump_dir, int nlog = 1) {
    std::vector<float> out(size_t(std::clamp(nlog, 1, std::max(1, int(ids.size())))) * size_t(c_.V));
    forward(seqs_[0], ids.data(), int(ids.size()), has_head() ? out.data() : nullptr, int(out.size() / size_t(c_.V)), dump_dir);
    if (!has_head()) out.clear();
    return out;
  }

  void reset(Seq& q) {
    for (size_t l = 0; l < q.st.size(); ++l) {
      if (q.st[l]) std::memset([q.st[l] contents], 0, [q.st[l] length]);
      if (q.conv[l]) std::memset([q.conv[l] contents], 0, [q.conv[l] length]);
    }
    q.len = 0, q.mtp_len = 0;
    q.mtp_ok = false, q.n_lh = 0, q.nq = 0, q.dbase = -1;
    q.dtok.clear();
  }
  void fork(Seq& d, const Seq& s) {
    if (&d == &s) return;
    auto cp = [](id<MTLBuffer> dst, id<MTLBuffer> src, size_t n) {
      if (src && n) parallel_copy([dst contents], [src contents], n);
    };
    for (size_t l = 0; l < s.st.size(); ++l) {
      if (s.st[l]) cp(d.st[l], s.st[l], [s.st[l] length]);
      if (s.conv[l]) cp(d.conv[l], s.conv[l], [s.conv[l] length]);
      const int n = int(l) == NB_ ? s.mtp_len : s.len;
      if (s.kv[l]) cp(d.kv[l], s.kv[l], size_t(n) * 512 * 2);
      if (s.ik[l]) cp(d.ik[l], s.ik[l], size_t(n) * size_t(c_.IHD) * 2);
    }
    d.len = s.len, d.mtp_len = s.mtp_len;
    d.mtp_ok = s.mtp_ok, d.n_lh = s.n_lh, d.mh = s.mh, d.lh = s.lh;
    d.nq = s.nq, d.mq_h = s.mq_h, d.mq_x = s.mq_x, d.dbase = s.dbase, d.dtok = s.dtok;
  }

  // The MTP entries a pass's n kept rows complete (positions P.., tokens toks, final-normed states hid [n][D]):
  // (h_e, x_{e+1}) for e in [P - 1, P + n - 1) (h_{P-1}: q.mh), queued; those a draft already wrote for these
  // tokens are kept. Without the entries before P - 1 (a pass without mtp since) the drafts stay off.
  void mtp_rows(Seq& q, int P, const int32_t* toks, int n, const float* hid) {
    const int D = c_.D, start = P > 0 ? P - 1 : 0, end = P + n - 1;
    if (!mtp_ || n <= 0) return;
    if (P > 0 && !q.mtp_ok) return;
    if (q.mtp_len + q.nq > start) {
      if (q.nq > 0) {  // queued entries past start (no draft since): keep those before it
        q.nq = std::clamp(start - q.mtp_len, 0, q.nq);
        q.mq_h.resize(size_t(q.nq) * D), q.mq_x.resize(size_t(q.nq));
      }
      if (q.mtp_len > start) {  // a draft's entries from start: keep those for these tokens
        int e = start;
        if (q.dbase == start)
          while (e < std::min(q.mtp_len, end) && q.dtok[size_t(e - start)] == toks[e + 1 - P]) ++e;
        q.mtp_len = e;
      }
    }
    q.dtok.clear(), q.dbase = -1;
    if (q.mtp_len + q.nq < start) {
      q.mtp_ok = false;
      return;
    }
    for (int e = q.mtp_len + q.nq; e < end; ++e) {
      const float* h = e == P - 1 ? q.mh.data() : hid + size_t(e - P) * D;
      q.mq_h.insert(q.mq_h.end(), h, h + D);
      q.mq_x.push_back(toks[e + 1 - P]);
      ++q.nq;
    }
    if (q.nq > kMtpBacklog) mtp_flush(q);
    q.mh.assign(hid + size_t(n - 1) * D, hid + size_t(n) * D);
    q.mtp_ok = true;
  }
  void mtp_flush(Seq& q) {
    for (int i = 0; i < q.nq; i += T_) {
      const int m = std::min(T_, q.nq - i);
      mtp(q, q.mq_h.data() + size_t(i) * c_.D, q.mq_x.data() + i, m, nullptr, 0);
    }
    q.nq = 0;
    q.mq_h.clear(), q.mq_x.clear();
  }
  static constexpr int kMtpBacklog = 64;
  std::vector<std::pair<id<MTLBuffer>, size_t>> state_parts(const Seq& q, int len, int mtp_len = 0) const {
    std::vector<std::pair<id<MTLBuffer>, size_t>> v;
    for (size_t l = 0; l < q.st.size(); ++l) {
      const int n = int(l) == NB_ ? mtp_len : len;
      if (q.st[l]) v.push_back({q.st[l], [q.st[l] length]}), v.push_back({q.conv[l], [q.conv[l] length]});
      if (q.kv[l]) v.push_back({q.kv[l], size_t(n) * 512 * 2}), v.push_back({q.ik[l], size_t(n) * size_t(c_.IHD) * 2});
    }
    return v;
  }

  // n tokens continuing q, in passes of up to max_rows rows; `logits` (when given) gets the last `nlog` rows'
  // logits [nlog][V] (they must lie in the last pass); `hidden` the last `nlog` rows' final-normed states.
  // keep: the first `keep` rows become part of q (default all); the rest (a leaf chain) are computed in the same
  // pass, their K/V written past q's end and the recurrent state taken after row keep - 1. hidden: the last `nhid`
  // rows' final-normed states (default: the logits rows'), across passes.
  void forward(Seq& q, const int32_t* toks, int n, float* logits, int nlog, const std::string& dump_dir = "", float* hidden = nullptr,
               int keep = -1, int nhid = -1) {
    if (n <= 0) return;
    keep = keep < 0 ? n : std::min(keep, n);
    nlog = std::clamp(nlog, 1, n);
    if (nhid < 0) nhid = hidden ? nlog : 0;
    nhid = hidden ? std::clamp(nhid, 0, n) : 0;
    // passes of up to T_ rows, the last one [n - T_, n) holding the unkept rows and the logits rows
    if (std::max(n - keep, logits ? nlog : 0) > T_) fail("nemochonk: unkept rows or readouts beyond max_rows");
    const int last0 = std::max(0, n - T_);
    std::vector<int> cut;
    for (int i = 0; i < last0; i += T_) cut.push_back(i);
    cut.push_back(last0);
    for (size_t c = 0; c < cut.size(); ++c) {
      const int i = cut[c], e = c + 1 < cut.size() ? std::min(cut[c + 1], i + T_) : n, m = e - i;
      if (m <= 0) continue;
      const bool last = e == n;
      const int h0 = std::max(i, n - nhid), hn = std::max(0, e - h0);
      pass(q, toks + i, m, last ? logits : nullptr, last ? std::min(nlog, m) : 1, dump_dir,
           hn > 0 ? hidden + size_t(h0 - (n - nhid)) * size_t(c_.D) : nullptr, std::clamp(keep - i, 0, m), hn);
    }
  }

  // The MTP block over (normed hidden h_t, token x_{t+1}) pairs continuing its own caches: `hid` [T][D] (host),
  // `next` [T]; the logits of its last `nlog` rows, its final-normed states into `hout` (host, [T][D]) when given.
  void mtp(Seq& q, const float* hid, const int32_t* next, int T, float* logits, int nlog, float* hout = nullptr,
           const std::string& dump_dir = "", bool draft_head = false) {
    if (!mtp_) fail("nemochonk: no MTP block loaded");
    const int D = c_.D, p0 = q.mtp_len;
    if (T <= 0) return;
    if (T > T_) fail("nemochonk: MTP pass longer than max_rows");
    if (p0 + T > max_ctx_) fail("nemochonk: MTP context full");
    for (int i = 0; i < T; ++i) {
      static_cast<int32_t*>([ids_ contents])[i] = next[i];
      static_cast<int32_t*>([pos_ contents])[i] = p0 + i;
    }
    std::memcpy([HN_ contents], hid, size_t(T) * D * 4);
    S_ = &q;
    Enc E(rt_);
    mtp_block(E, T, p0, dump_dir);
    nlog = std::clamp(nlog, 1, T);
    if (logits) gemv(E, draft_head && dhead_.w.b ? dhead_ : head_m_, Y_, size_t(T - nlog) * D * 4, D, LOG_, 0, c_.V, nlog);
    E.end();
    if (logits) std::memcpy(logits, [LOG_ contents], size_t(nlog) * size_t(c_.V) * 4);
    if (hout) std::memcpy(hout, [Y_ contents], size_t(T) * D * 4);
    q.mtp_len += T;
    S_ = nullptr;
    gpu_ms_ += E.gpu_ms;
  }

  // The MTP block over T rows (tokens in ids_, states in HN_) continuing S_'s MTP caches at p0: x =
  // mtp_linear([norm_e(embed(next)) | norm_h(h)]), attention + shortcut MoE, its final-normed states into Y_.
  void mtp_block(Enc& E, int T, int p0, const std::string& dump_dir = "") {
    const int D = c_.D;
    const LayerW& w = L[size_t(NB_)];
    // x = mtp_linear([norm_e(embed(next)) | norm_h(h)])
    {
      const int32_t p[2] = {D, 1};
      E.pipe("ds4_embed");
      E.set(0, ids_);
      E.set(1, embed_);
      E.set(2, P4_);
      E.bytes(3, p);
      E.threads(size_t(D), size_t(T), 1, 256);
    }
    copy_rows(E, P4_, 0, D, P5W_, 0, 2 * D, D, T);
    copy_rows(E, HN_, 0, D, P5W_, size_t(D) * 4, 2 * D, D, T);
    norm(E, P5W_, 0, w.norm_e, T, 1, D, 2 * D);
    norm(E, P5W_, size_t(D) * 4, w.norm_h, T, 1, D, 2 * D);
    gemv(E, w.mtp_linear, P5W_, 0, 2 * D, RESID_, 0, D, T);
    // attention on norm(x), the shortcut norm(x), residual x + a; the MoE on norm(residual); out = norm(f + residual)
    copy_rows(E, RESID_, 0, D, X_, 0, D, D, T);
    norm(E, X_, 0, w.n_a, T, 1, D, D);
    if (w.n_s.b) {  // shortcut MoE: the routed experts read the block input, normed
      copy_rows(E, RESID_, 0, D, SC_, 0, D, D, T);
      norm(E, SC_, 0, w.n_s, T, 1, D, D);
    }
    attention(E, w, NB_, T, p0, dump_dir);
    add_rows(E, Y_, 0, D, RESID_, 0, D, D, T);
    copy_rows(E, RESID_, 0, D, X_, 0, D, D, T);
    norm(E, X_, 0, w.n_f, T, 1, D, D);
    if (!w.n_s.b) copy_rows(E, X_, 0, D, SC_, 0, D, D, T);  // else they read the FFN input
    moe(E, w, NB_, T, "");
    add_rows(E, RESID_, 0, D, Y_, 0, D, D, T);
    norm(E, Y_, 0, w.mtp_norm, T, 1, D, D);
  }

  // Greedy drafts in one command buffer: the MTP block over T rows (hid [T][D], next [T]), the drafts' head on its
  // last row and that row's argmax and runner-up on the GPU, then steps - 1 one-row steps on (the last state, the
  // argmax). out / out2 [steps]; q's MTP caches advance by T + steps - 1.
  void mtp_chain(Seq& q, const float* hid, const int32_t* next, int T, int steps, int32_t* out, int32_t* out2) {
    if (!mtp_) fail("nemochonk: no MTP block loaded");
    const int D = c_.D, V = c_.V, p0 = q.mtp_len;
    if (T <= 0 || steps <= 0) return;
    if (T > T_ || steps > 16) fail("nemochonk: MTP chain too long");
    if (p0 + T + steps - 1 > max_ctx_) fail("nemochonk: MTP context full");
    if (!DR_) DR_ = rt_.buffer(32 * 4);
    for (int i = 0; i < T; ++i) {
      static_cast<int32_t*>([ids_ contents])[i] = next[i];
      static_cast<int32_t*>([pos_ contents])[i] = p0 + i;
    }
    std::memcpy([HN_ contents], hid, size_t(T) * D * 4);
    S_ = &q;
    const Mat& head = dhead_.w.b ? dhead_ : head_m_;
    Enc E(rt_);
    int rows = T, at = p0;
    for (int j = 0; j < steps; ++j) {
      if (j > 0) {
        copy_rows(E, Y_, size_t(rows - 1) * D * 4, D, HN_, 0, D, D, 1);
        const int32_t a[2] = {j - 1, at};
        E.pipe("nc_draft_next");
        E.set(0, DR_);
        E.set(1, ids_);
        E.set(2, pos_);
        E.bytes(3, a);
        E.threads(1, 1, 1, 1);
        rows = 1;
      }
      mtp_block(E, rows, at);
      gemv(E, head, Y_, size_t(rows - 1) * D * 4, D, LOG_, 0, V, 1);
      E.pipe("argmax2_rows");
      E.set(0, LOG_);
      E.set(1, DR_, size_t(j) * 4);
      E.bytes(2, V);
      E.bytes(3, V);
      E.set(4, DR_, size_t(16 + j) * 4);
      E.groups(1, 1, 1, 1024);
      at += rows;
    }
    E.end();
    const int32_t* dr = static_cast<const int32_t*>([DR_ contents]);
    for (int j = 0; j < steps; ++j) {
      out[j] = dr[j];
      if (out2) out2[j] = dr[16 + j];
    }
    q.mtp_len = at;
    S_ = nullptr;
    gpu_ms_ += E.gpu_ms;
  }

  void pass(Seq& q, const int32_t* toks, int T, float* logits, int nlog, const std::string& dump_dir, float* hidden = nullptr,
            int keep = -1, int nhid = -1) {
    const int D = c_.D, p0 = q.len;
    if (T <= 0) return;
    keep_ = keep < 0 ? T : std::clamp(keep, 0, T);
    if (p0 + T > max_ctx_) fail("nemochonk: context full (" + std::to_string(max_ctx_) + " tokens)");
    for (int i = 0; i < T; ++i) {
      if (toks[i] < 0 || toks[i] >= c_.V) fail("nemochonk: token id out of range");
      static_cast<int32_t*>([ids_ contents])[i] = toks[i];
      static_cast<int32_t*>([pos_ contents])[i] = p0 + i;
    }
    S_ = &q;
    Enc E(rt_);
    {
      const int32_t p[2] = {D, c_.S};
      E.pipe("ds4_embed");
      E.set(0, ids_);
      E.set(1, embed_);
      E.set(2, H_);
      E.bytes(3, p);
      E.threads(size_t(D), size_t(T), 1, 256);
    }
    if (!ov_.empty()) {  // image tokens take their embeddings from the tower
      int32_t* pr = static_cast<int32_t*>([IPR_ contents]);
      int n = 0;
      for (int i = 0; i < T; ++i) {
        const long r = long(p0) + i - ov_base_;
        if (r >= 0 && r < long(ov_.size()) && ov_[size_t(r)] >= 0) pr[2 * n] = i, pr[2 * n + 1] = ov_[size_t(r)], ++n;
      }
      if (n > 0) {
        const int32_t p[3] = {D, c_.S, n};
        E.pipe("nc_place_rows");
        E.set(0, IMG_);
        E.set(1, H_);
        E.set(2, IPR_);
        E.bytes(3, p);
        E.threads(size_t(D), size_t(n), 1, 256);
      }
    }
    for (int b = 0; b < NB_; ++b) {
      const LayerW& w = L[size_t(b)];
      read(E, w.f_a, w.n_a, X_, T);
      if (w.ffn == kMoe) read(E, w.f_s, w.n_s, SC_, T);
      if (w.mixer == kGdp) gdp(E, w, b, T);
      else attention(E, w, b, T, p0, dump_dir);
      write(E, w.c_a, T);
      if (w.ffn != kNone) {
        read(E, w.f_f, w.n_f, X_, T);
        if (w.ffn == kMoe) moe(E, w, b, T, dump_dir);
        else mlp(E, w.w1, w.w2, X_, T);
        write(E, w.c_f, T);
      }
      dump(E, dump_dir, "h" + std::to_string(b), H_, size_t(T) * c_.S * D * 4);
    }
    nlog = std::clamp(nlog, 1, T);
    if (nhid < 0) nhid = hidden ? nlog : 0;
    nhid = hidden ? std::clamp(nhid, 0, T) : 0;
    const int nread = std::max(logits ? nlog : 0, nhid);
    if (nread > 0 && has_head()) {
      E.pipe("nc_read");
      const NcReadP p{D, c_.S, D, c_.eps};
      E.set(0, H_, size_t(T - nread) * c_.S * D * 4);
      E.set(1, f_out_);
      E.set(2, norm_);
      E.set(3, HN_);
      E.bytes(4, p);
      E.groups(size_t(nread), 1, 1, 256);
      if (logits) gemv(E, head_m_, HN_, size_t(nread - nlog) * D * 4, D, LOG_, 0, c_.V, nlog);
      E.end();
      if (logits) std::memcpy(logits, [LOG_ contents], size_t(nlog) * size_t(c_.V) * 4);
      if (hidden) std::memcpy(hidden, static_cast<const float*>([HN_ contents]) + size_t(nread - nhid) * D, size_t(nhid) * D * 4);
      if (!dump_dir.empty() && logits) write_file(dump_dir + "/logits.f32", logits, size_t(nlog) * size_t(c_.V) * 4);
    } else {
      E.end();
    }
    q.len += keep_;
    S_ = nullptr;
    gpu_ms_ += E.gpu_ms;
  }

 private:
  Index idx_;
  Cfg c_;
  int NB_ = 0, max_ctx_ = 4096, T_ = 4096, T_cap_ = 0, max_reads_ = 64;
  int gemm_min_ = [] {  // rows from which a matmul is the tiled GEMM (ESPETERO_NEMOCHONK_GEMM_MIN; 0: never)
    const char* e = std::getenv("ESPETERO_NEMOCHONK_GEMM_MIN");
    const int v = e ? std::atoi(e) : 16;
    return v > 0 ? v : 1 << 30;
  }();
  bool mtp_ = false;
  Runtime rt_;
  std::vector<LayerW> L;  // the blocks, then the MTP block (index NB_)
  std::vector<Seq> seqs_;
  Seq* S_ = nullptr;
  size_t seq_bytes_ = 0;
  double gpu_ms_ = 0;
  Buf embed_, norm_, f_out_;
  Mat head_m_, dhead_;      // the LM head (bf16) and its MXFP8 copy for the MTP drafts
  id<MTLBuffer> DR_ = nil;  // the GPU draft chain's argmax ids [16] and runner-ups [16]
  ExpertCache xc_;
  id<MTLBuffer> zeros_ = nil, ninf_ = nil, ident_ = nil, ones_ = nil;
  // pass scratch
  id<MTLBuffer> ids_ = nil, pos_ = nil, H_ = nil, X_ = nil, SC_ = nil, Y_ = nil, P1_ = nil, P2_ = nil, P3_ = nil, P4_ = nil,
                P5_ = nil, P5W_ = nil, P6_ = nil, G_ = nil, B_ = nil, RL_ = nil, RSEL_ = nil, RW_ = nil, XR_ = nil, LAT_ = nil,
                ACC_ = nil, LOG_ = nil, SCB_ = nil, HN_ = nil, RESID_ = nil;
  // Routed experts by address (resident experts): the table, slot rows of w1 / w2 outputs, the host's sorted rows
  // (xr | orig | ws) and tiles of the grouped GEMM, for up to XC_ tokens at a time.
  id<MTLBuffer> XT_ = nil, XP1_ = nil, XO_ = nil, XQ_ = nil, XTILE_ = nil;
  // vision: weights, tower scratch for up to vcap_ patch rows, the current root's image embeddings (IMG_) with per
  // root row (from ov_base_) the embedding row that replaces its token's, and a pass's (row, embedding) pairs (IPR_)
  struct VisLayer {
    Buf n1, n2;
    Mat qkv, wo, w13, w2;
  };
  struct Vis {
    bool on = false;
    int D = 0, H = 0, HD = 0, I = 0, P = 0, M = 0, KP = 0;
    Mat patch, merge, w_in, w_out;
    Buf ln_pre, pre_mm, fp;
    std::vector<VisLayer> L;
  } vis_;
  struct NcVitPrepP {
    int N, H, HD;
    float scale;
  };
  struct NcSwiP {
    int rows, n;
    float sc;
  };
  id<MTLBuffer> VPX_ = nil, VX_ = nil, VXN_ = nil, VQKV_ = nil, VQ_ = nil, VK_ = nil, VV_ = nil, VO_ = nil, VH_ = nil, VPOS_ = nil,
                VSEG_ = nil, IMG_ = nil, IPR_ = nil;
  int vcap_ = 0;
  size_t img_bytes_ = 0;
  std::vector<int> ov_;
  int ov_base_ = 0;
  int XC_ = 0;
  int xgemv_max_ = [] {  // tokens up to which the routed experts are the direct GEMV (no host round trip)
    const char* e = std::getenv("ESPETERO_NEMOCHONK_XGEMV_MAX");
    return e ? std::atoi(e) : 24;
  }();
  bool xdirect_ = !env_on("ESPETERO_NEMOCHONK_NO_XDIRECT");
  int gemv_s_min_ = [] {  // rows from which a GEMV stages X per threadgroup (ESPETERO_NEMOCHONK_GEMV_S_MIN; 0: never)
    const char* e = std::getenv("ESPETERO_NEMOCHONK_GEMV_S_MIN");
    const int v = e ? std::atoi(e) : 2;
    return v > 0 ? v : 1 << 30;
  }();
  int keep_ = 0;  // the pass's kept rows (pass()): the recurrent and conv states are those after row keep_ - 1
  bool gemm_f32_ = env_on("ESPETERO_NEMOCHONK_GEMM_F32");
  size_t scb_bytes_ = 0;

  int C3() const { return c_.gH * 128 + c_.gH * c_.gJ * 128 + c_.gH * c_.gJ * c_.gV; }
  int GP() const { return C3() + c_.gH * c_.gV + c_.gH * c_.gJ + c_.gH; }  // the projection row: q | k | v | gate | beta | decay

  // ---------------------------------------------------------------- loading
  const ds4::TInfo& t(const std::string& n) const { return idx_.ck.at(n); }
  bool has(const std::string& n) const { return idx_.ck.has(n); }
  std::vector<uint8_t> bytes_of(const std::string& n) {
    const ds4::TInfo& ti = t(n);
    std::vector<uint8_t> v(size_t(ti.nbytes));
    idx_.ck.read(ti, v.data());
    return v;
  }
  Buf raw(const std::string& n) {
    const ds4::TInfo& ti = t(n);
    Buf b = rt_.arena->alloc(size_t(ti.nbytes));
    idx_.ck.read(ti, ptr(b));
    return b;
  }
  Buf rawcat(const std::vector<std::string>& ns) {
    size_t n = 0;
    for (const auto& x : ns) n += size_t(t(x).nbytes);
    Buf b = rt_.arena->alloc(n);
    size_t o = 0;
    for (const auto& x : ns) {
      idx_.ck.read(t(x), static_cast<uint8_t*>(ptr(b)) + o);
      o += size_t(t(x).nbytes);
    }
    return b;
  }
  std::vector<float> floats(const std::string& n) {
    const ds4::TInfo& ti = t(n);
    const std::vector<uint8_t> tmp = bytes_of(n);
    std::vector<float> f;
    if (ti.dtype == "BF16") {
      f.resize(tmp.size() / 2);
      for (size_t i = 0; i < f.size(); ++i) f[i] = bf16_to_f32(reinterpret_cast<const uint16_t*>(tmp.data())[i]);
    } else if (ti.dtype == "F32") {
      f.resize(tmp.size() / 4);
      std::memcpy(f.data(), tmp.data(), tmp.size());
    } else {
      fail("nemochonk: " + n + ": " + ti.dtype + " is not a float vector");
    }
    return f;
  }
  Buf vecf(const std::string& n) {
    const std::vector<float> f = floats(n);
    return rt_.arena->copy(f.data(), f.size() * 4);
  }
  Buf vecf(const std::vector<float>& f) { return rt_.arena->copy(f.data(), f.size() * 4); }
  Mat bf16(const std::string& n) {
    const ds4::TInfo& ti = t(n);
    if (ti.dtype != "BF16" || ti.shape.size() != 2) fail("nemochonk: " + n + " is not a bf16 matrix");
    return Mat{kBF16, int(ti.shape[0]), int(ti.shape[1]), raw(n), {}};
  }
  Mat bf16cat(const std::vector<std::string>& ns) {
    int N = 0;
    for (const auto& x : ns) {
      if (t(x).dtype != "BF16" || t(x).shape.size() != 2 || t(x).shape[1] != t(ns[0]).shape[1]) fail("nemochonk: " + x + ": bad bf16 matrix");
      N += int(t(x).shape[0]);
    }
    return Mat{kBF16, N, int(t(ns[0]).shape[1]), rawcat(ns), {}};
  }
  // An MXFP8 copy of a bf16 matrix (per 32 columns the power-of-two scale >= max |w| / 448, e4m3 codes): the
  // drafts' LM head, half the bytes of the bf16 one (drafts are verified: the output does not change).
  Mat mx8_of(const Mat& b) {
    const int N = b.N, K = b.K;
    if (b.fmt != kBF16 || K % 32) fail("nemochonk: mx8_of needs a bf16 matrix of K % 32 == 0");
    Mat m{kMX8, N, K, rt_.arena->alloc(size_t(N) * size_t(K)), rt_.arena->alloc(size_t(N) * size_t(K / 32))};
    const uint16_t* w = static_cast<const uint16_t*>(ptr(b.w));
    uint8_t* wc = static_cast<uint8_t*>(ptr(m.w));
    uint8_t* sc = static_cast<uint8_t*>(ptr(m.s));
    parallel_for(size_t(N), [&](size_t r) {
      for (int blk = 0; blk < K / 32; ++blk) {
        const size_t o = r * size_t(K) + size_t(blk) * 32;
        float amax = 0.0f;
        for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(bf16_to_f32(w[o + size_t(k)])));
        const int e = amax > 0.0f ? std::clamp(127 + int(std::ceil(std::log2(double(amax) / 448.0))), 1, 254) : 127;
        const float scale = std::ldexp(1.0f, e - 127);
        sc[r * size_t(K / 32) + size_t(blk)] = uint8_t(e);
        for (int k = 0; k < 32; ++k) wc[o + size_t(k)] = e4m3_of(std::clamp(bf16_to_f32(w[o + size_t(k)]) / scale, -448.0f, 448.0f));
      }
    });
    return m;
  }
  // MXFP8: `p.weight` (bf16 [N, K]) quantized with `p.qscale_weight` (fp32 powers of two [N, K / 32]) as vLLM's
  // quantize_weight_to_mxfp8 does: w / scale clamped to +-448, rounded to e4m3; the scale's exponent as e8m0.
  // Several matrices stack their rows.
  // Without qscale_weight (Flash) the matrices stay bf16 as stored.
  Mat mx8(const std::vector<std::string>& ps) {
    if (!idx_.ck.has(ps[0] + ".qscale_weight")) {
      std::vector<std::string> ns;
      for (const auto& p : ps) {
        if (idx_.ck.has(p + ".qscale_weight")) fail("nemochonk: " + p + ": stacked with a matrix without qscale_weight");
        ns.push_back(p + ".weight");
      }
      return ns.size() == 1 ? bf16(ns[0]) : bf16cat(ns);
    }
    int N = 0;
    const int K = int(t(ps[0] + ".weight").shape[1]);
    for (const auto& p : ps) {
      const ds4::TInfo& w = t(p + ".weight");
      const ds4::TInfo& s = t(p + ".qscale_weight");
      if (w.dtype != "BF16" || s.dtype != "F32" || w.shape.size() != 2 || int(w.shape[1]) != K || s.shape[0] != w.shape[0] ||
          s.shape[1] * 32 != w.shape[1])
        fail("nemochonk: " + p + ": not an MXFP8 matrix (bf16 weight, fp32 qscale_weight per 1 x 32)");
      N += int(w.shape[0]);
    }
    Mat m{kMX8, N, K, rt_.arena->alloc(size_t(N) * K), rt_.arena->alloc(size_t(N) * (K / 32))};
    uint8_t* wc = static_cast<uint8_t*>(ptr(m.w));
    uint8_t* sc = static_cast<uint8_t*>(ptr(m.s));
    int n0 = 0;
    for (const auto& p : ps) {
      const int n = int(t(p + ".weight").shape[0]);
      const std::vector<uint8_t> wb = bytes_of(p + ".weight"), sb = bytes_of(p + ".qscale_weight");
      const uint16_t* w = reinterpret_cast<const uint16_t*>(wb.data());
      const float* s = reinterpret_cast<const float*>(sb.data());
      parallel_for(size_t(n), [&](size_t r) {
        for (int b = 0; b < K / 32; ++b) {
          const float scale = s[r * size_t(K / 32) + size_t(b)];
          uint32_t u;
          std::memcpy(&u, &scale, 4);
          if ((u & 0x807FFFFFu) != 0 || ((u >> 23) & 0xFF) == 0 || ((u >> 23) & 0xFF) == 255)
            fail("nemochonk: " + p + ": qscale_weight is not a positive power of two");
          sc[(size_t(n0) + r) * size_t(K / 32) + size_t(b)] = uint8_t((u >> 23) & 0xFF);
          for (int k = 0; k < 32; ++k) {
            const size_t i = r * size_t(K) + size_t(b) * 32 + size_t(k);
            const float x = std::clamp(bf16_to_f32(w[i]) / scale, -448.0f, 448.0f);
            wc[(size_t(n0) + r) * size_t(K) + size_t(b) * 32 + size_t(k)] = e4m3_of(x);
          }
        }
      });
      n0 += n;
    }
    return m;
  }
  static std::vector<float> sigmoid_of(const std::vector<float>& v) {
    std::vector<float> r(v.size());
    for (size_t i = 0; i < v.size(); ++i) r[i] = float(1.0 / (1.0 + std::exp(-double(v[i]))));
    return r;
  }
  // a connection's (retention, write) coefficients per stream
  Buf write_coefs(const std::string& p) {
    const std::vector<float> rl = floats(p + "writer.discount.retention_logit"), wl = floats(p + "writer.write_logit");
    if (int(rl.size()) != c_.S || int(wl.size()) != c_.S) fail("nemochonk: " + p + ": logits are not one per stream");
    std::vector<float> c(size_t(2 * c_.S));
    for (int s = 0; s < c_.S; ++s) {
      c[size_t(s)] = float(1.0 - double(c_.max_forget) / (1.0 + std::exp(double(rl[size_t(s)]))));
      c[size_t(c_.S + s)] = float(2.0 / (1.0 + std::exp(-double(wl[size_t(s)]))));
    }
    return vecf(c);
  }

  void load_attention(LayerW& w, const std::string& a) {
    w.wq = mx8({a + "wq"});
    w.wkv = mx8({a + "wk", a + "wv"});
    w.wo_attn = mx8({a + "wo"});
    if (w.wq.N != c_.H * c_.HD || w.wkv.N != 2 * c_.HD || w.wo_attn.K != c_.H * c_.HD) fail("nemochonk: " + a + ": attention shapes");
    const std::string ix = a + "indexer.";
    w.iq = mx8({ix + "wq_b"});
    w.ik = bf16(ix + "wk.weight");
    w.iw = bf16(ix + "weights_proj.weight");
    if (w.iq.N != c_.IH * c_.IHD || w.ik.N != c_.IHD || w.iw.N != c_.IH) fail("nemochonk: " + ix + ": indexer shapes");
    w.iq_nw = vecf(ix + "q_input_norm.weight"), w.iq_nb = vecf(ix + "q_input_norm.bias");
    w.ik_nw = vecf(ix + "k_norm.weight"), w.ik_nb = vecf(ix + "k_norm.bias");
  }
  // A MoE's weights under prefix p: router, latent projections and norm, shared expert, the routed experts' pieces.
  void load_moe(LayerW& w, const std::string& p) {
    w.router = bf16(p + "gate.weight");
    w.down = bf16(p + "routed_expert_down_proj.weight");
    w.up = bf16(p + "routed_expert_up_proj.weight");
    w.bias = vecf(p + "router_biases");
    w.lat_norm = vecf(p + "routed_expert_norm.weight");
    w.w1 = mx8({p + "shared_experts.w1"});
    w.w2 = mx8({p + "shared_experts.w2"});
    if (w.router.N != c_.E || w.down.N != c_.LAT || w.up.K != c_.LAT || w.w1.N != c_.IE * c_.NSH) fail("nemochonk: " + p + ": MoE shapes");
    XLayer xl;
    const uint64_t c1 = uint64_t(c_.IE) * uint64_t(c_.LAT / 2), s1 = uint64_t(c_.IE) * uint64_t(c_.LAT / 32);
    const uint64_t c2 = uint64_t(c_.LAT) * uint64_t(c_.IE / 2), s2 = uint64_t(c_.LAT) * uint64_t(c_.IE / 32);
    xl.m[0] = XMat{c_.IE, c_.LAT, 0, c1};
    xl.m[1] = XMat{c_.LAT, c_.IE, c1 + s1, c1 + s1 + c2};
    xl.bytes = c1 + s1 + c2 + s2;
    const uint64_t want[4] = {c1, s1, c2, s2}, dst[4] = {0, c1, c1 + s1, c1 + s1 + c2};
    for (int e = 0; e < c_.E; ++e) {
      const std::string x = p + "experts." + std::to_string(e) + ".";
      const std::string ns[4] = {x + "w1.weight", x + "w1.weight_scale", x + "w2.weight", x + "w2.weight_scale"};
      std::vector<XPiece> ps;
      for (int i = 0; i < 4; ++i) {
        const ds4::TInfo& ti = t(ns[i]);
        if (ti.dtype != "U8" || ti.nbytes != want[i]) fail("nemochonk: " + ns[i] + ": not the MXFP4 expert layout");
        const int fd = idx_.ck.fds_nc[size_t(ti.file)] >= 0 ? idx_.ck.fds_nc[size_t(ti.file)] : idx_.ck.fds[size_t(ti.file)];
        // adjacent pieces of one file merge into one read
        if (!ps.empty() && ps.back().fd == fd && ps.back().off + ps.back().nbytes == ti.off && ps.back().dst + ps.back().nbytes == dst[i])
          ps.back().nbytes += ti.nbytes;
        else
          ps.push_back(XPiece{fd, ti.off, ti.nbytes, dst[i]});
      }
      xl.pieces.push_back(std::move(ps));
    }
    w.xl = int(xc_.layers.size());
    xc_.layers.push_back(std::move(xl));
  }

  void load() {
    embed_ = raw("tok_embeddings.weight");
    if (t("tok_embeddings.weight").dtype != "BF16") fail("nemochonk: tok_embeddings is not bf16");
    if (has_head()) {
      head_m_ = bf16("output.weight");
      if (mtp_ && !env_on("ESPETERO_NEMOCHONK_DRAFT_BF16")) dhead_ = mx8_of(head_m_);
      norm_ = vecf("norm.weight");
      f_out_ = vecf(sigmoid_of(floats("wide_residual_readout.read_logit")));
    }
    L.resize(size_t(NB_ + (mtp_ ? 1 : 0)));
    for (int b = 0; b < NB_; ++b) {
      const Block& bk = c_.blocks[size_t(b)];
      LayerW& w = L[size_t(b)];
      w.mixer = bk.mixer, w.ffn = bk.ffn;
      const std::string p = sub_prefix(bk.mi);
      w.f_a = vecf(sigmoid_of(floats(p + "attention_connection.reader.read_logit")));
      w.n_a = vecf(p + "attention_norm.weight");
      w.c_a = write_coefs(p + "attention_connection.");
      const std::string a = p + "attention.";
      if (bk.mixer == kGdp) {
        w.proj = bf16cat({a + "wq.weight", a + "wk.weight", a + "wv.weight", a + "wo_gate.weight", a + "w_beta.weight", a + "w_decay.weight"});
        if (w.proj.N != GP() || w.proj.K != c_.D) fail("nemochonk: " + a + ": Gated DeltaProduct projection shapes");
        w.wo = bf16(a + "wo.weight");
        std::vector<float> cw;
        for (const char* n : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
          const std::vector<float> f = floats(a + n + ".weight");  // [C, 4]
          cw.insert(cw.end(), f.begin(), f.end());
        }
        if (int(cw.size()) != C3() * 4) fail("nemochonk: " + a + ": conv weights");
        w.conv_w = vecf(cw);
        std::vector<float> al = floats(a + "decay.A_log");
        for (float& x : al) x = std::exp(x);
        w.a = vecf(al);
        w.dt = vecf(a + "decay.dt_bias");
        w.o_norm = vecf(a + "o_norm.weight");
      } else {
        load_attention(w, a);
      }
      if (bk.ffn != kNone) {
        const std::string f = sub_prefix(bk.fw);
        w.f_f = vecf(sigmoid_of(floats(f + "ffn_connection.reader.read_logit")));
        w.n_f = vecf(f + "ffn_norm.weight");
        w.c_f = write_coefs(f + "ffn_connection.");
        if (bk.ffn == kDense) {
          w.w1 = mx8({f + "ffn.ffn.w1"});
          w.w2 = mx8({f + "ffn.ffn.w2"});
        } else {
          w.f_s = vecf(sigmoid_of(floats(f + "shortcut_moe_reader.read_logit")));
          w.n_s = vecf(f + "shortcut_moe_pre_norm.weight");
          load_moe(w, f);
        }
      }
    }
    if (mtp_) {
      LayerW& w = L[size_t(NB_)];
      w.mixer = kAttn, w.ffn = kMoe;
      const std::string p = "mtp_layers.0.";
      w.n_a = vecf(p + "attention_norm.weight");
      w.n_f = vecf(p + "ffn_norm.weight");
      if (c_.mtp_shortcut) w.n_s = vecf(p + "shortcut_moe_pre_norm.weight");
      else if (idx_.ck.has(p + "shortcut_moe_pre_norm.weight"))
        fail("nemochonk: the MTP block has shortcut_moe_pre_norm but params.json does not set mtp.shortcut_moe");
      load_attention(w, p + "attention.");
      load_moe(w, p);
      w.mtp_linear = mx8({"mtp_linear"});
      w.norm_e = vecf("mtp_norm_e.weight"), w.norm_h = vecf("mtp_norm_h.weight"), w.mtp_norm = vecf("mtp_norm.weight");
    }
    load_vision();
  }

  // ---------------------------------------------------------------- vision (Pixtral's encoder, merger, adapter)
  // patch_conv as a GEMM over 3 x 14 x 14 pixels (588, padded to 608) -> ln_pre -> layers of
  // [x + wo . attn(rope2d(wq h), rope2d(wk h), wv h), h = norm(x); x + w2 . swiglu(w1 h, w3 h), h = norm(x)]
  // (bidirectional within the image) -> pre_mm_projector_norm -> 2 x 2 unfold (channel major) -> merging_layer
  // -> w_in, GELU (tanh), w_out: one embedding per [IMG] token. Weights bf16, fp16 GEMM operands; w2 carries
  // kVisW2Scale and the SwiGLU outputs 1 / kVisW2Scale (the last layers' SwiGLU outputs reach ~6e4).
  static constexpr float kVisW2Scale = 32.0f;
  void scale_bf16(Mat& m, float s) {
    uint16_t* w = static_cast<uint16_t*>(ptr(m.w));
    parallel_for(size_t(m.N), [&](size_t r) {
      for (size_t k = 0; k < size_t(m.K); ++k) {
        const float f = bf16_to_f32(w[r * size_t(m.K) + k]) * s;  // a power of two: exact
        uint32_t u;
        std::memcpy(&u, &f, 4);
        w[r * size_t(m.K) + k] = uint16_t(u >> 16);
      }
    });
  }
  void load_vision() {
    if (!c_.vision || !has("vision_encoder.patch_conv.weight") || env_on("ESPETERO_NEMOCHONK_NO_VISION")) return;
    Vis& v = vis_;
    v.D = c_.v_D, v.H = c_.v_heads, v.HD = c_.v_D / std::max(1, c_.v_heads), v.I = c_.v_I, v.P = c_.v_patch, v.M = c_.v_merge;
    if (v.HD != 128 || v.D != v.H * v.HD) fail("nemochonk: vision heads of " + std::to_string(v.HD) + " (the attention has 128)");
    const int K = c_.v_ch * v.P * v.P;
    v.KP = (K + 31) / 32 * 32;
    {
      const ds4::TInfo& ti = t("vision_encoder.patch_conv.weight");
      if (ti.dtype != "BF16" || ti.nbytes != uint64_t(v.D) * uint64_t(K) * 2) fail("nemochonk: vision_encoder.patch_conv.weight: bad shape");
      const std::vector<uint8_t> w = bytes_of("vision_encoder.patch_conv.weight");
      v.patch = Mat{kBF16, v.D, v.KP, rt_.arena->alloc(size_t(v.D) * size_t(v.KP) * 2), {}};
      uint8_t* d = static_cast<uint8_t*>(ptr(v.patch.w));
      std::memset(d, 0, size_t(v.D) * size_t(v.KP) * 2);
      for (int r = 0; r < v.D; ++r) std::memcpy(d + size_t(r) * size_t(v.KP) * 2, w.data() + size_t(r) * size_t(K) * 2, size_t(K) * 2);
    }
    v.ln_pre = vecf("vision_encoder.ln_pre.weight");
    v.L.resize(size_t(c_.v_layers));
    for (int l = 0; l < c_.v_layers; ++l) {
      const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
      VisLayer& w = v.L[size_t(l)];
      w.n1 = vecf(p + "attention_norm.weight");
      w.n2 = vecf(p + "ffn_norm.weight");
      w.qkv = bf16cat({p + "attention.wq.weight", p + "attention.wk.weight", p + "attention.wv.weight"});
      w.wo = bf16(p + "attention.wo.weight");
      w.w13 = bf16cat({p + "feed_forward.w1.weight", p + "feed_forward.w3.weight"});
      w.w2 = bf16(p + "feed_forward.w2.weight");
      scale_bf16(w.w2, kVisW2Scale);
    }
    if (has("pre_mm_projector_norm.weight")) v.pre_mm = vecf("pre_mm_projector_norm.weight");
    v.merge = bf16("patch_merger.merging_layer.weight");
    v.w_in = bf16("vision_language_adapter.w_in.weight");
    v.w_out = bf16("vision_language_adapter.w_out.weight");
    if (v.merge.K != v.D * v.M * v.M || v.w_in.K != v.merge.N || v.w_out.K != v.w_in.N || v.w_out.N != c_.D)
      fail("nemochonk: the patch merger / adapter shapes do not chain to the model width");
    // per rotary pair: rows theta^(-4k / HD) (k < HD / 4), columns theta^(-(4(k - HD / 4) + 2) / HD)
    std::vector<float> fp(size_t(v.HD / 2));
    for (int k = 0; k < v.HD / 2; ++k) {
      const int m = k < v.HD / 4 ? 2 * k : 2 * (k - v.HD / 4) + 1;
      fp[size_t(k)] = float(std::pow(double(c_.v_theta), -2.0 * m / v.HD));
    }
    v.fp = vecf(fp);
    v.on = true;
  }
  // tower scratch for N patch rows
  void ensure_vis(int N) {
    if (N <= vcap_) return;
    vcap_ = N;
    const Vis& v = vis_;
    auto F = [&](size_t n) { return rt_.buffer(std::max<size_t>(n, 4) * 4); };
    VPX_ = F(size_t(N) * v.KP), VX_ = F(size_t(N) * v.D), VXN_ = F(size_t(N) * v.D);
    VQKV_ = F(size_t(N) * 3 * v.D);
    VQ_ = rt_.buffer(size_t(N) * v.D * 2), VK_ = rt_.buffer(size_t(N) * v.D * 2), VV_ = rt_.buffer(size_t(N) * v.D * 2);
    VO_ = rt_.buffer(size_t(N) * v.D * 2);
    VH_ = F(size_t(N) * std::max(2 * v.I, v.w_in.N));
    VPOS_ = F(size_t(N) * 2), VSEG_ = F(size_t(N) * 2);
  }
  int vis_tokens(const ImageRef& im) const {
    const Vis& v = vis_;
    if (im.grid_t != 1 || im.grid_h <= 0 || im.grid_w <= 0 || im.grid_h % v.M || im.grid_w % v.M || !im.pixels)
      fail("nemochonk: an image grid of " + std::to_string(im.grid_h) + " x " + std::to_string(im.grid_w) + " patches");
    return (im.grid_h / v.M) * (im.grid_w / v.M);
  }
  // One image through the tower: its [IMG] embeddings ([tokens][D] fp32, reading order) into out + ooff.
  void vis_encode(const ImageRef& im, id<MTLBuffer> out, size_t ooff) {
    const Vis& v = vis_;
    if (!v.on) fail("nemochonk: no vision tower loaded");
    const int gh = im.grid_h, gw = im.grid_w, N = gh * gw, D = v.D, K = c_.v_ch * v.P * v.P;
    const int lh = gh / v.M, lw = gw / v.M, L = lh * lw, A = v.w_in.N;
    ensure_vis(N);
    float* px = static_cast<float*>([VPX_ contents]);
    int32_t* pos = static_cast<int32_t*>([VPOS_ contents]);
    int32_t* seg = static_cast<int32_t*>([VSEG_ contents]);
    parallel_for(size_t(N), [&](size_t r) {
      std::memcpy(px + r * size_t(v.KP), im.pixels + r * size_t(K), size_t(K) * 4);
      std::memset(px + r * size_t(v.KP) + K, 0, size_t(v.KP - K) * 4);
    });
    for (int r = 0; r < N; ++r) pos[2 * r] = r / gw, pos[2 * r + 1] = r % gw, seg[2 * r] = 0, seg[2 * r + 1] = N;
    Enc E(rt_);
    const char* vd = std::getenv("ESPETERO_NEMOCHONK_VDUMP");  // development: each layer's output rows
    const std::string vdump = vd ? vd : "";
    gemv(E, v.patch, VPX_, 0, v.KP, VX_, 0, D, N);
    norm(E, VX_, 0, v.ln_pre, N, 1, D, D);
    const NcVitPrepP pp{N, v.H, v.HD, float(1.0 / std::sqrt(double(v.HD)))};
    const struct {
      int N, H;
    } ap{N, v.H};
    for (const VisLayer& w : v.L) {
      copy_rows(E, VX_, 0, D, VXN_, 0, D, D, N);
      norm(E, VXN_, 0, w.n1, N, 1, D, D);
      gemv(E, w.qkv, VXN_, 0, D, VQKV_, 0, 3 * D, N);
      E.pipe("nc_vit_prep");
      E.set(0, VQKV_);
      E.set(1, VPOS_);
      E.set(2, v.fp);
      E.set(3, VQ_);
      E.set(4, VK_);
      E.set(5, VV_);
      E.bytes(6, pp);
      E.threads(size_t(v.HD / 2), size_t(v.H), size_t(N), 64);
      E.pipe("vit_attention2_128");
      E.set(0, VQ_);
      E.set(1, VK_);
      E.set(2, VV_);
      E.set(3, VSEG_);
      E.set(4, VO_);
      E.bytes(5, ap);
      E.groups(size_t(v.H), size_t((N + 63) / 64), 1, 256);
      {
        const uint32_t n = uint32_t(size_t(N) * D);
        E.pipe("ds4_h2f");
        E.set(0, VO_);
        E.set(1, VXN_);
        E.bytes(2, n);
        E.threads(size_t(n), 1, 1, 256);
      }
      gemv(E, w.wo, VXN_, 0, D, VX_, 0, D, N, true);
      copy_rows(E, VX_, 0, D, VXN_, 0, D, D, N);
      norm(E, VXN_, 0, w.n2, N, 1, D, D);
      gemv(E, w.w13, VXN_, 0, D, VH_, 0, 2 * v.I, N);
      {
        const NcSwiP sp{N, v.I, 1.0f / kVisW2Scale};
        E.pipe("nc_vswiglu");
        E.set(0, VH_);
        E.bytes(1, sp);
        E.threads(size_t(v.I), size_t(N), 1, 256);
      }
      gemv(E, w.w2, VH_, 0, 2 * v.I, VX_, 0, D, N, true);
      dump(E, vdump, "v" + std::to_string(&w - v.L.data()), VX_, size_t(N) * D * 4);
    }
    if (v.pre_mm.b) norm(E, VX_, 0, v.pre_mm, N, 1, D, D);
    {
      const int32_t up[6] = {gh, gw, D, v.M, lh, lw};
      E.pipe("ds4_unfold");
      E.set(0, VX_);
      E.set(1, VQKV_);
      E.bytes(2, up);
      E.threads(size_t(D * v.M * v.M), size_t(L), 1, 256);
    }
    gemv(E, v.merge, VQKV_, 0, D * v.M * v.M, VXN_, 0, D, L);
    gemv(E, v.w_in, VXN_, 0, D, VH_, 0, A, L);
    {
      const uint32_t n = uint32_t(size_t(L) * A);
      E.pipe("nc_gelu_tanh");
      E.set(0, VH_);
      E.bytes(1, n);
      E.threads(size_t(n), 1, 1, 256);
    }
    gemv(E, v.w_out, VH_, 0, A, out, ooff, c_.D, L);
    E.end();
    gpu_ms_ += E.gpu_ms;
  }
 public:
  // The images of the root that continues a sequence at position `base` (`len` tokens; ImageRef rows relative to
  // it): their embeddings into IMG_ and, per root row, the embedding that replaces its token's (pass()).
  void set_images(const ImageRef* ims, int n, int base, int len) {
    const Vis& v = vis_;
    if (!v.on) fail("nemochonk: images without a vision tower (ESPETERO_NEMOCHONK_NO_VISION?)");
    size_t rows = 0;
    for (int k = 0; k < n; ++k) rows += size_t(vis_tokens(ims[k]));
    if (rows * size_t(c_.D) * 4 > img_bytes_) {
      img_bytes_ = rows * size_t(c_.D) * 4;
      IMG_ = rt_.buffer(img_bytes_);
    }
    ov_.assign(size_t(std::max(0, len)), -1);
    ov_base_ = base;
    size_t e = 0;
    for (int k = 0; k < n; ++k) {
      const ImageRef& im = ims[k];
      const int lw = im.grid_w / v.M, nt = vis_tokens(im);
      for (int j = 0; j < nt; ++j) {
        const int row = im.row + (j / lw) * (lw + 1) + j % lw;
        if (row < 0 || row >= len) fail("nemochonk: an image run outside its root");
        ov_[size_t(row)] = int(e) + j;
      }
      vis_encode(im, IMG_, e * size_t(c_.D) * 4);
      e += size_t(nt);
    }
  }
  void clear_images() { ov_.clear(); }
  // Development / encode_images: the [IMG] embeddings of each image, back to back ([sum tokens][D]).
  void encode_images(const std::vector<ImageRef>& ims, float* out) {
    size_t rows = 0;
    for (const ImageRef& im : ims) rows += size_t(vis_tokens(im));
    id<MTLBuffer> b = rt_.buffer(std::max<size_t>(rows, 1) * size_t(c_.D) * 4);
    size_t e = 0;
    for (const ImageRef& im : ims) {
      vis_encode(im, b, e * size_t(c_.D) * 4);
      e += size_t(vis_tokens(im));
    }
    std::memcpy(out, [b contents], rows * size_t(c_.D) * 4);
  }
  bool has_vision() const { return vis_.on; }
 private:

  // ---------------------------------------------------------------- the expert cache (glm5_model.h's)
  void make_cache(double gb, int slots) {
    ExpertCache& x = xc_;
    x.E = c_.E;
    for (const XLayer& xl : x.layers) {
      x.slot_bytes = std::max(x.slot_bytes, (xl.bytes + 255) / 256 * 256);
      x.total_bytes += xl.bytes * uint64_t(c_.E);
      x.total_experts += c_.E;
    }
    if (x.layers.empty()) return;
    if (slots <= 0) {
      const double ws = double([rt_.dev recommendedMaxWorkingSetSize]), mine = double([rt_.dev currentAllocatedSize]);
      uint64_t packed = 0;
      for (const XLayer& xl : x.layers) packed += (xl.bytes + 255) / 256 * 256 * uint64_t(c_.E);
      // ESPETERO_NEMOCHONK_RESIDENT=1 / 0 forces the choice
      const char* rs = std::getenv("ESPETERO_NEMOCHONK_RESIDENT");
      const int force = rs ? std::atoi(rs) : -1;
      if (force == 1 || (force < 0 && ((gb <= 0 && double(packed) <= ws - mine - 1.5e9) || (gb > 0 && double(packed) <= gb * 1e9)))) {
        make_resident();
        return;
      }
      std::fprintf(stderr, "nemochonk: the experts (%.1f GB) do not fit in the %.1f GB the working set leaves: LRU pool\n",
                   double(packed) / 1e9, (ws - mine) / 1e9);
      if (gb <= 0) gb = (ws - mine - 6e9) / 1e9;
      slots = int(std::max(1.0, gb * 1e9 / double(x.slot_bytes)));
    }
    x.n = std::max(std::min(slots, x.total_experts), c_.K);
    x.per_buf = int(std::max<uint64_t>(1, (uint64_t(2) << 30) / x.slot_bytes));
    for (int s = 0; s < x.n; s += x.per_buf) x.bufs.push_back(pool_buffer(size_t(std::min(x.per_buf, x.n - s)) * x.slot_bytes));
    x.key.assign(size_t(x.n), -1);
    x.stamp.assign(size_t(x.n), 0);
  }
  bool pool_locked_ = true;
  id<MTLBuffer> pool_buffer(size_t n) {
    const size_t len = align_up(std::max<size_t>(n, 16), size_t(::getpagesize()));
    void* p = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) fail("nemochonk: cannot map the expert pool");
    if (pool_locked_) {
      const size_t piece = size_t(256) << 20;
      std::atomic<bool> ok{true};
      parallel_for((len + piece - 1) / piece, [&](size_t i) {
        if (::mlock(static_cast<uint8_t*>(p) + i * piece, std::min(piece, len - i * piece)) != 0) ok = false;
      });
      if (!ok) {
        pool_locked_ = false;
        ::munlock(p, len);
        std::fprintf(stderr, "nemochonk: could not lock the expert pool in memory (vm.user_wire_limit?): macOS may compress it\n");
      }
    }
    id<MTLBuffer> b = [rt_.dev newBufferWithBytesNoCopy:p length:len options:kShared deallocator:nil];
    if (!b) fail("nemochonk: cannot wrap the expert pool for the GPU");
    Residency::get().add(b);
    return b;
  }
  void make_resident() {
    ExpertCache& x = xc_;
    x.resident = true;
    x.n = x.total_experts;
    x.key.assign(size_t(x.n), -1);
    x.stamp.assign(size_t(x.n), 0);
    x.sbuf.resize(size_t(x.n)), x.soff.resize(size_t(x.n));
    const uint64_t cap = uint64_t(2) << 30;
    uint64_t used = cap;
    std::vector<uint64_t> sizes;
    for (int l = 0; l < int(x.layers.size()); ++l) {
      const uint64_t b = (x.layers[size_t(l)].bytes + 255) / 256 * 256;
      for (int e = 0; e < x.E; ++e) {
        if (used + b > cap) sizes.push_back(0), used = 0;
        const int s = l * x.E + e;
        x.sbuf[size_t(s)] = int(sizes.size()) - 1, x.soff[size_t(s)] = used;
        used += b, sizes.back() = used;
      }
    }
    for (uint64_t b : sizes) x.bufs.push_back(pool_buffer(size_t(b)));
    x.total_bytes = 0;
    for (uint64_t b : sizes) x.total_bytes += b;
    if (!env_on("ESPETERO_NEMOCHONK_LAZY")) {  // every expert read now (ESPETERO_NEMOCHONK_LAZY=1: on first use)
      const auto t0 = Clock::now();
      std::vector<int> all(size_t(x.E));
      std::iota(all.begin(), all.end(), 0);
      for (int l = 0; l < int(x.layers.size()); ++l) ensure(l, all);
      std::fprintf(stderr, "nemochonk: %d experts (%.1f GB) read in %.1f s\n", x.n, x.read_gb, ms_since(t0) / 1e3);
    }
  }
  std::vector<int> ensure(int xl, const std::vector<int>& es) {
    ExpertCache& x = xc_;
    const uint64_t now = ++x.clock;
    std::vector<int> slot(es.size(), -1);
    std::vector<size_t> miss;
    if (x.resident) {
      for (size_t i = 0; i < es.size(); ++i) {
        const int s = xl * x.E + es[i];
        slot[i] = s;
        if (x.key[size_t(s)] < 0) x.key[size_t(s)] = s, miss.push_back(i), ++x.misses;
        else ++x.hits;
      }
    }
    for (size_t i = 0; i < es.size() && !x.resident; ++i) {
      auto it = x.where.find(xl * x.E + es[i]);
      if (it != x.where.end()) {
        slot[i] = it->second;
        x.stamp[size_t(it->second)] = now;
        ++x.hits;
      } else {
        miss.push_back(i);
      }
    }
    if (miss.empty()) return slot;
    if (!x.resident) evict(xl, es, miss, slot, now);
    read_experts(xl, es, miss, slot);
    return slot;
  }
  void evict(int xl, const std::vector<int>& es, const std::vector<size_t>& miss, std::vector<int>& slot, uint64_t now) {
    ExpertCache& x = xc_;
    std::vector<int> order(size_t(x.n));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const bool fa = x.key[size_t(a)] < 0, fb = x.key[size_t(b)] < 0;
      if (fa != fb) return fa;
      return x.stamp[size_t(a)] < x.stamp[size_t(b)];
    });
    size_t vi = 0;
    for (size_t i : miss) {
      while (vi < order.size() && x.stamp[size_t(order[vi])] == now) ++vi;
      if (vi >= order.size()) fail("nemochonk: expert cache too small for one group");
      const int s = order[vi++];
      if (x.key[size_t(s)] >= 0) x.where.erase(x.key[size_t(s)]);
      x.key[size_t(s)] = xl * x.E + es[i];
      x.where[x.key[size_t(s)]] = s;
      x.stamp[size_t(s)] = now;
      slot[i] = s;
      ++x.misses;
    }
  }
  void read_experts(int xl, const std::vector<int>& es, const std::vector<size_t>& miss, const std::vector<int>& slot) {
    ExpertCache& x = xc_;
    const auto t0 = Clock::now();
    std::atomic<bool> ok{true};
    std::atomic<uint64_t> nb_all{0};
    std::vector<std::tuple<int, uint64_t, uint64_t, uint8_t*>> reads;
    for (size_t i : miss)
      for (const XPiece& pc : x.layers[size_t(xl)].pieces[size_t(es[i])])
        for (uint64_t o = 0; o < pc.nbytes; o += (4u << 20))
          reads.push_back({pc.fd, pc.off + o, std::min<uint64_t>(4u << 20, pc.nbytes - o), x.host(slot[i]) + pc.dst + o});
    parallel_for(reads.size(), [&](size_t j) {
      const auto& [fd, off, nb, dst] = reads[j];
      if (!pread_all(fd, dst, size_t(nb), size_t(off))) ok = false;
      nb_all += nb;
    });
    if (!ok) fail("nemochonk: expert read failed");
    x.read_ms += ms_since(t0);
    x.read_gb += double(nb_all.load()) / 1e9;
  }
  Mat xmat(int xl, int slot, int m) const {
    const XMat& a = xc_.layers[size_t(xl)].m[m];
    return Mat{kMX4, a.N, a.K, xc_.at(slot, a.woff), xc_.at(slot, a.soff)};
  }

  void alloc_common() {
    float ninf[64];
    for (float& x : ninf) x = -INFINITY;
    ninf_ = rt_.buffer(sizeof ninf);
    std::memcpy([ninf_ contents], ninf, sizeof ninf);
    zeros_ = rt_.buffer(4096);
    std::memset([zeros_ contents], 0, 4096);
  }
  void alloc_seq(Seq& q) {
    auto zero = [&](size_t n) {
      id<MTLBuffer> b = rt_.buffer(n);
      std::memset([b contents], 0, n);
      return b;
    };
    size_t bytes = 0;
    const int NL = int(L.size());
    q.st.assign(size_t(NL), nil), q.conv.assign(size_t(NL), nil), q.kv.assign(size_t(NL), nil), q.ik.assign(size_t(NL), nil);
    for (int l = 0; l < NL; ++l) {
      if (L[size_t(l)].mixer == kGdp) {
        const size_t s = size_t(c_.gH) * size_t(c_.gV) * 128 * 4, cv = size_t(3) * size_t(C3()) * 4;
        q.st[size_t(l)] = zero(s), q.conv[size_t(l)] = zero(cv);
        bytes += s + cv;
      } else {
        q.kv[size_t(l)] = zero(size_t(max_ctx_) * 512 * 2);
        q.ik[size_t(l)] = zero(size_t(max_ctx_) * size_t(c_.IHD) * 2);
        bytes += size_t(max_ctx_) * (512 + size_t(c_.IHD)) * 2;
      }
    }
    seq_bytes_ = bytes;
    q.len = 0, q.mtp_len = 0;
  }
  void ensure_scratch(int T) {
    if (T <= T_cap_) return;
    T_cap_ = T;
    const int D = c_.D;
    auto F = [&](size_t n) { return rt_.buffer(std::max<size_t>(n, 4) * 4); };
    ids_ = F(T), pos_ = F(T);
    H_ = F(size_t(T) * c_.S * D), X_ = F(size_t(T) * D), SC_ = F(size_t(T) * D), Y_ = F(size_t(T) * D);
    const size_t big = std::max({size_t(GP()), size_t(c_.H) * c_.HD, size_t(c_.I_dense), size_t(c_.IE) * size_t(std::max(1, c_.NSH))});
    P1_ = F(size_t(T) * big);
    P2_ = F(size_t(T) * std::max(size_t(C3()), size_t(c_.H) * 512));
    P3_ = F(size_t(T) * std::max({size_t(c_.gH) * c_.gV, size_t(c_.H) * c_.HD, size_t(c_.IH)}));
    P4_ = F(size_t(T) * D), P5_ = F(size_t(T) * 512), P5W_ = F(size_t(T) * 2 * D), P6_ = F(size_t(T) * std::max(512, c_.IH * c_.IHD));
    G_ = F(size_t(T) * c_.gH), B_ = F(size_t(T) * c_.gH * c_.gJ);
    RL_ = F(size_t(T) * c_.E), RSEL_ = F(size_t(T) * c_.K), RW_ = F(size_t(T) * c_.K), XR_ = F(size_t(T) * c_.K * 2 + 64);
    LAT_ = F(size_t(T) * c_.LAT), ACC_ = F(size_t(T) * c_.LAT);
    HN_ = F(size_t(T) * D), RESID_ = F(size_t(T) * D);
    IPR_ = F(size_t(T) * 2);
    LOG_ = F(size_t(std::max(max_reads_, 1)) * c_.V);
    XC_ = std::min(T, std::getenv("ESPETERO_NEMOCHONK_XCHUNK") ? std::atoi(std::getenv("ESPETERO_NEMOCHONK_XCHUNK")) : 2048);
    XP1_ = F(size_t(XC_) * c_.K * c_.IE), XO_ = F(size_t(XC_) * c_.K * c_.LAT), XQ_ = F(size_t(XC_) * c_.K * 3);
    XTILE_ = F(size_t(XC_ * c_.K / 64 + c_.E + 1) * 4);
    ident_ = F(size_t(T) * c_.K), ones_ = F(size_t(T) * c_.K);
    for (int i = 0; i < T * c_.K; ++i) {
      static_cast<int32_t*>([ident_ contents])[i] = i;
      static_cast<float*>([ones_ contents])[i] = 1.0f;
    }
  }

  // ---------------------------------------------------------------- encoding helpers
  struct GemvP {
    int N, K, M, xs, ys, grp, gstr, accum, idx, nrow_tg;
    float xsc;  // the fp16 GEMMs (NcGemmHP): X times xsc
  };
  // The squared ReLU's outputs (<= clamp^2) times this power of two in the fp16 GEMMs of w2 (kept <= 32768): small
  // ones (Flash's FFN inputs are normed to ~0.07, its hidden ~1e-3 .. 1e-6) are otherwise fp16 subnormals.
  float relu_xsc() const {
    float s = 1.0f;
    while (s * 2.0f * c_.clamp * c_.clamp <= 32768.0f) s *= 2.0f;
    return s;
  }
  float xsc_ = 1.0f;  // gemv()'s X scale on the fp16 GEMM path (set around a w2)
  void gemv(Enc& E, const Mat& m, id<MTLBuffer> X, size_t xoff, int xs, id<MTLBuffer> Y, size_t yoff, int ys, int M,
            bool accum = false, id<MTLBuffer> xrow = nil, size_t xro = 0, id<MTLBuffer> yrow = nil, size_t yro = 0,
            id<MTLBuffer> ysc = nil, size_t yso = 0) {
    if (M <= 0) return;
    // Many rows: the tiled GEMM reads the weights once per 64 rows (the GEMV once per 8), on fp16 matrices with
    // fp32 accumulators (ESPETERO_NEMOCHONK_GEMM_F32=1: fp32 activations, the GEMV's products, 4x slower).
    const bool tiled = M >= gemm_min_ && m.fmt != kF32 && m.K % 32 == 0;
    // A few rows (a verify pass): the GEMV with X staged per threadgroup (each row's result the one-row GEMV's).
    if (!tiled && M >= gemv_s_min_ && !(xrow || yrow || ysc) && (m.fmt == kBF16 || m.fmt == kMX8) && m.K % 16 == 0) {
      const int nr = m.N >= 16384 ? 4 : 2;
      E.pipe(m.fmt == kBF16 ? (nr == 4 ? "nc_gemv_s_bf16_4" : "nc_gemv_s_bf16_2") : (nr == 4 ? "nc_gemv_s_mxfp8_4" : "nc_gemv_s_mxfp8_2"));
      const struct {
        int N, K, M, xs, ys, accum;
      } q{m.N, m.K, M, xs, ys, accum ? 1 : 0};
      E.set(0, m.w);
      E.set(1, m.s.b ? m.s : m.w);
      E.set(2, X, xoff);
      E.set(3, Y, yoff);
      E.bytes(4, q);
      E.groups(size_t((m.N + 8 * nr - 1) / (8 * nr)), size_t((M + 7) / 8), 1, 256);
      return;
    }
    if (tiled && (gemm_f32_ || exact_))
      E.pipe(m.fmt == kMX8 ? "nc_gemm_mxfp8" : m.fmt == kMX4 ? "nc_gemm_f4" : "nc_gemm_bf16");
    else if (tiled)
      E.pipe(m.fmt == kMX8 ? "nc_gemm_mxfp8_h" : m.fmt == kMX4 ? "nc_gemm_f4_h" : "nc_gemm_bf16_h");
    else
      E.pipe(m.fmt == kMX8 ? "ink_gemv_mxfp8" : m.fmt == kMX4 ? "ds4_gemv_f4" : m.fmt == kBF16 ? "ds4_gemv_bf16" : "ds4_gemv_f32");
    GemvP p{m.N, m.K, M, xs, ys, 0, 0, accum ? 1 : 0, xrow || yrow || ysc ? 1 : 0, 8, tiled && !(gemm_f32_ || exact_) ? xsc_ : 1.0f};
    E.set(0, m.w);
    E.set(1, m.s.b ? m.s : m.w);
    E.set(2, X, xoff);
    E.set(3, Y, yoff);
    E.bytes(4, p);
    E.set(5, xrow ? xrow : ident_, xro);
    E.set(6, yrow ? yrow : ident_, yro);
    E.set(7, ysc ? ysc : ones_, yso);
    if (tiled)
      E.groups(size_t((m.N + 63) / 64), size_t((M + 63) / 64), 1, 128);
    else
      E.groups(size_t((m.N + 7) / 8), size_t((M + 7) / 8), 1, 256);
  }
  // A matmul whose result picks discrete choices (the router's top-k experts, the indexer's top-k keys): fp32
  // activations, so a near tie is broken as the reference breaks it.
  bool exact_ = false;
  void gemv_exact(Enc& E, const Mat& m, id<MTLBuffer> X, size_t xoff, int xs, id<MTLBuffer> Y, size_t yoff, int ys, int M) {
    exact_ = true;
    gemv(E, m, X, xoff, xs, Y, yoff, ys, M);
    exact_ = false;
  }
  void norm(Enc& E, id<MTLBuffer> x, size_t off, const Buf& w, int rows, int heads, int n, int stride) {
    struct {
      int rows, heads, n, stride;
      float eps;
    } p{rows, heads, n, stride, c_.eps};
    E.pipe("ds4_rmsnorm");
    E.set(0, x, off);
    E.set(1, w);
    E.bytes(2, p);
    E.groups(size_t((rows * heads + 7) / 8), 1, 1, 256);
  }
  void layernorm(Enc& E, id<MTLBuffer> x, size_t off, const Buf& w, const Buf& b, int rows, int n, int stride) {
    struct {
      int rows, n, stride;
      float eps;
    } p{rows, n, stride, c_.idx_eps};
    E.pipe("glm5_layernorm");
    E.set(0, x, off);
    E.set(1, w);
    E.set(2, b);
    E.bytes(3, p);
    E.groups(size_t((rows + 7) / 8), 1, 1, 256);
  }
  // dst[r][0, n) = src[r][0, n), rows of strides ss / ds (floats)
  void copy_rows(Enc& E, id<MTLBuffer> src, size_t soff, int ss, id<MTLBuffer> dst, size_t doff, int ds, int n, int rows) {
    const int32_t p[3] = {n, ss, ds};
    E.pipe("glm5_copy_rows");
    E.set(0, src, soff);
    E.set(1, dst, doff);
    E.bytes(2, p);
    E.threads(size_t(n), size_t(rows), 1, 256);
  }
  void add_rows(Enc& E, id<MTLBuffer> src, size_t soff, int ss, id<MTLBuffer> dst, size_t doff, int ds, int n, int rows) {
    const int32_t p[3] = {n, ss, ds};
    E.pipe("glm5_add_rows");
    E.set(0, src, soff);
    E.set(1, dst, doff);
    E.bytes(2, p);
    E.threads(size_t(n), size_t(rows), 1, 256);
  }
  struct NcReadP {
    int D, S, xs;
    float eps;
  };
  void read(Enc& E, const Buf& f, const Buf& w, id<MTLBuffer> X, int T) {
    const NcReadP p{c_.D, c_.S, c_.D, c_.eps};
    E.pipe("nc_read");
    E.set(0, H_);
    E.set(1, f);
    E.set(2, w);
    E.set(3, X);
    E.bytes(4, p);
    E.groups(size_t(T), 1, 1, 256);
  }
  void write(Enc& E, const Buf& c, int T) {
    const int32_t p[2] = {c_.D, c_.S};
    E.pipe("nc_write");
    E.set(0, H_);
    E.set(1, Y_);
    E.set(2, c);
    E.bytes(3, p);
    E.threads(size_t(c_.D), size_t(T), 1, 256);
  }
  void relu2(Enc& E, id<MTLBuffer> x, int n) {
    const float p[2] = {float(n), c_.clamp};
    E.pipe("nc_relu2");
    E.set(0, x);
    E.bytes(1, p);
    E.threads(size_t(n), 1, 1, 256);
  }
  void dump(Enc& E, const std::string& dir, const std::string& name, id<MTLBuffer> b, size_t n) {
    if (dir.empty()) return;
    E.flush();
    write_file(dir + "/" + name + ".f32", [b contents], n);
  }
  static void write_file(const std::string& path, const void* p, size_t n) {
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
      std::fwrite(p, 1, n, f);
      std::fclose(f);
    }
  }

  // ---------------------------------------------------------------- blocks (X_ in, Y_ out)
  void gdp(Enc& E, const LayerW& w, int l, int T) {
    const int H = c_.gH, J = c_.gJ, V = c_.gV, C = C3(), XS = GP();
    gemv(E, w.proj, X_, 0, c_.D, P1_, 0, XS, T);  // q | k | v | gate | beta | decay
    {
      struct {
        int rows, xs, C3, groups, nq, nk;
      } p{T, XS, C, C / 128, H, H * J};
      E.pipe("nc_gdp_conv");
      E.set(0, P1_);
      E.set(1, S_->conv[size_t(l)]);
      E.set(2, w.conv_w);
      E.set(3, P2_);
      E.bytes(4, p);
      E.groups(size_t((C / 128 + 7) / 8), size_t(T), 1, 256);
      const int32_t q[3] = {keep_, XS, C};
      E.pipe("nc_conv_save");
      E.set(0, P1_);
      E.set(1, S_->conv[size_t(l)]);
      E.bytes(2, q);
      E.threads(size_t(C), 1, 1, 256);
    }
    const int zoff = C, boff = C + H * V, doff = boff + H * J;
    {
      struct {
        int rows, H, J, xs, doff, boff;
        float lb;
      } p{T, H, J, XS, doff, boff, c_.g_lb};
      E.pipe("nc_gdp_gate");
      E.set(0, P1_);
      E.set(1, w.a);
      E.set(2, w.dt);
      E.set(3, G_);
      E.set(4, B_);
      E.bytes(5, p);
      E.threads(size_t(H * J), size_t(T), 1, 64);
    }
    {
      struct {
        int rows, H, J, V, C3, write_state, state_row;
      } p{T, H, J, V, C, 1, keep_ - 1};
      E.pipe("nc_gdp_recur");
      E.set(0, P2_);
      E.set(1, G_);
      E.set(2, B_);
      E.set(3, S_->st[size_t(l)]);
      E.set(4, P3_);
      E.bytes(5, p);
      E.groups(size_t(V / 8), size_t(H), 1, 256);
    }
    {
      struct {
        int rows, H, V, xs, zoff;
        float eps;
      } p{T, H, V, XS, zoff, c_.eps};
      E.pipe("nc_gdp_out");
      E.set(0, P3_);
      E.set(1, P1_);
      E.set(2, w.o_norm);
      E.bytes(3, p);
      E.groups(size_t((T * H + 7) / 8), 1, 1, 256);
    }
    gemv(E, w.wo, P3_, 0, H * V, Y_, 0, c_.D, T);
  }

  // The sparse MQA: queries padded to [q 256 | 0 256] per head against the [k | v] rows (one score per key from
  // the k half, the output's v half the head's result), DeepSeek-V4.1's latent attention kernel.
  void attention(Enc& E, const LayerW& w, int l, int T, int p0, const std::string& dump_dir) {
    const int D = c_.D, H = c_.H, HD = c_.HD;
    gemv(E, w.wq, X_, 0, D, P1_, 0, H * HD, T);
    copy_rows(E, P1_, 0, HD, P2_, 0, 2 * HD, HD, T * H);
    copy_rows(E, zeros_, 0, 0, P2_, size_t(HD) * 4, 2 * HD, HD, T * H);
    gemv(E, w.wkv, X_, 0, D, P5_, 0, 2 * HD, T);
    {
      struct {
        int rows, n, src_stride, base, mod, src_row0;
      } p{T, 2 * HD, 2 * HD, p0, 0, 0};
      E.pipe("ds4_store_half");
      E.set(0, P5_);
      E.set(1, S_->kv[size_t(l)]);
      E.bytes(2, p);
      E.threads(size_t(2 * HD), size_t(T), 1, 256);
    }
    // indexer keys: LayerNorm(wk x) into the slot's key cache
    gemv_exact(E, w.ik, X_, 0, D, P6_, 0, c_.IHD, T);
    layernorm(E, P6_, 0, w.ik_nw, w.ik_nb, T, c_.IHD, c_.IHD);
    {
      struct {
        int rows, n, src_stride, base, mod, src_row0;
      } p{T, c_.IHD, c_.IHD, p0, 0, 0};
      E.pipe("ds4_store_half");
      E.set(0, P6_);
      E.set(1, S_->ik[size_t(l)]);
      E.bytes(2, p);
      E.threads(size_t(c_.IHD), size_t(T), 1, 256);
    }
    // the selection: every visible token while a row sees at most ITOPK, else the indexer's top-ITOPK
    const bool sparse = p0 + T > c_.ITOPK;
    size_t sel_off = 0;
    if (sparse) {
      const int ncols = p0 + T;
      const size_t need = size_t(T) * size_t(ncols) * 4 + size_t(T) * size_t(c_.ITOPK) * 4;
      if (!SCB_ || scb_bytes_ < need) SCB_ = rt_.buffer(need), scb_bytes_ = need;
      copy_rows(E, X_, 0, D, P4_, 0, D, D, T);
      layernorm(E, P4_, 0, w.iq_nw, w.iq_nb, T, D, D);
      gemv_exact(E, w.iq, P4_, 0, D, P6_, 0, c_.IH * c_.IHD, T);  // indexer queries (the keys are cached already)
      gemv_exact(E, w.iw, X_, 0, D, P3_, 0, c_.IH, T);           // head weights
      {
        const float q[2] = {float(T * c_.IH), 1.0f / std::sqrt(float(c_.IHD)) / std::sqrt(float(c_.IH))};
        E.pipe("ds4_scale");
        E.set(0, P3_);
        E.bytes(1, q);
        E.threads(size_t(T * c_.IH), 1, 1, 256);
      }
      {
        struct {
          int M, nh, hd, ratio, ncols;
        } p{T, c_.IH, c_.IHD, 1, ncols};
        E.pipe("ds4_index_score");
        E.set(0, P6_);
        E.set(1, P3_);
        E.set(2, S_->ik[size_t(l)]);
        E.set(3, SCB_);
        E.set(4, pos_);
        E.bytes(5, p);
        E.groups(size_t((ncols + 63) / 64), size_t(T), 1, 64);
      }
      sel_off = size_t(T) * size_t(ncols) * 4;
      {
        struct {
          int ncols, k, stride, ratio;
        } p{ncols, c_.ITOPK, ncols, 1};
        E.pipe("ds4_topk");
        E.set(0, SCB_);
        E.set(1, SCB_, sel_off);
        E.set(2, pos_);
        E.bytes(3, p);
        E.groups(size_t(T), 1, 1, 1024);
      }
      if (!dump_dir.empty()) {
        E.flush();
        write_file(dump_dir + "/sel" + std::to_string(l) + ".i32", static_cast<const uint8_t*>([SCB_ contents]) + sel_off,
                   size_t(T) * size_t(c_.ITOPK) * 4);
      }
    }
    {
      struct {
        int M, H, win, p0, ratio, topk, blockn;
        float scale;
      } p{T, H, 0, p0, 1, sparse ? c_.ITOPK : 0, 0, 1.0f / std::sqrt(float(HD))};
      E.pipe("ds4_attn");
      E.set(0, P2_);
      E.set(1, P5_);  // window rows (unused: win 0)
      E.set(2, S_->kv[size_t(l)]);
      E.set(3, S_->kv[size_t(l)]);
      E.set(4, sparse ? SCB_ : zeros_, sel_off);
      E.set(5, ninf_);  // no sink
      E.set(6, P2_);
      E.set(7, pos_);
      E.bytes(8, p);
      E.groups(size_t((H + 7) / 8), size_t(T), 1, 256);
    }
    copy_rows(E, P2_, size_t(HD) * 4, 2 * HD, P3_, 0, HD, HD, T * H);  // the v halves
    gemv(E, w.wo_attn, P3_, 0, H * HD, Y_, 0, D, T);
  }

  void mlp(Enc& E, const Mat& w1, const Mat& w2, id<MTLBuffer> X, int T, bool accum = false) {
    gemv(E, w1, X, 0, c_.D, P1_, 0, w1.N, T);
    relu2(E, P1_, T * w1.N);
    xsc_ = relu_xsc();
    gemv(E, w2, P1_, 0, w1.N, Y_, 0, c_.D, T, accum);
    xsc_ = 1.0f;
  }

  // The shortcut latent MoE: router and down projection on the shortcut SC_, the experts in the latent space,
  // their sum normed and projected up, plus the shared expert on X_.
  // ---------------------------------------------------------------- routed experts by address
  // The table of every resident expert's GPU addresses (nc_xgemv / nc_xgemm), written once.
  void xtable() {
    if (XT_) return;
    const int L = int(xc_.layers.size()), NE = c_.E;
    id<MTLBuffer> t = rt_.buffer(size_t(L) * size_t(NE) * 4 * 8);
    uint64_t* a = static_cast<uint64_t*>([t contents]);
    std::vector<int> all(static_cast<size_t>(NE));
    std::iota(all.begin(), all.end(), 0);
    for (int xl = 0; xl < L; ++xl) {
      const std::vector<int> slots = ensure(xl, all);
      for (int e = 0; e < NE; ++e)
        for (int m = 0; m < 2; ++m) {
          const Mat x = xmat(xl, slots[size_t(e)], m);
          const size_t i = (size_t(xl) * NE + size_t(e)) * 4 + size_t(2 * m);
          a[i] = [x.w.b gpuAddress] + x.w.off;
          a[i + 1] = [x.s.b gpuAddress] + x.s.off;
        }
    }
    XT_ = t;
  }
  void xuse(Enc& E) {  // the expert pools are read through addresses: resident for the encoder
    for (id<MTLBuffer> b : xc_.bufs) [E.e useResource:b usage:MTLResourceUsageRead];
  }
  struct XP {
    int N, K, R, xs, ys, topk, which, base;
    float xsc;
  };
  void xsum(Enc& E, size_t aoff, int rows) {
    const int32_t p[2] = {c_.LAT, c_.K};
    E.pipe("nc_xsum");
    E.set(0, XO_);
    E.set(1, ACC_, aoff);
    E.bytes(2, p);
    E.threads(size_t(c_.LAT), size_t(rows), 1, 256);
  }
  // Few tokens: one GEMV row per routed slot, the experts read from RSEL_ on the GPU.
  void xdirect(Enc& E, const LayerW& w, int T) {
    const int K = c_.K, R = T * K, base = w.xl * c_.E * 4, IE = c_.IE, LAT = c_.LAT;
    for (int which = 0; which < 2; ++which) {
      const XP p{which ? LAT : IE, which ? IE : LAT, R, which ? IE : LAT, which ? LAT : IE, K, which, base, relu_xsc()};
      E.pipe("nc_xgemv");
      xuse(E);
      E.set(0, XT_);
      E.set(1, RSEL_);
      E.set(2, RW_);
      E.set(3, which ? XP1_ : LAT_);
      E.set(4, which ? XO_ : XP1_);
      E.bytes(5, p);
      E.groups(size_t((p.N + 31) / 32), size_t(R), 1, 256);
      if (!which) relu2(E, XP1_, R * IE);
    }
    xsum(E, 0, T);
  }
  // Many tokens: the host sorts each chunk's slots by expert, then one grouped GEMM per matrix.
  void xgrouped(Enc& E, const LayerW& w, int T) {
    const int K = c_.K, NE = c_.E, base = w.xl * NE * 4, IE = c_.IE, LAT = c_.LAT;
    E.flush();
    const int32_t* sel = static_cast<const int32_t*>([RSEL_ contents]);
    const float* rw = static_cast<const float*>([RW_ contents]);
    for (int t0 = 0; t0 < T; t0 += XC_) {
      const int tc = std::min(XC_, T - t0), R = tc * K;
      if (t0 > 0) E.flush();  // the previous chunk has read XQ_ / XTILE_
      std::vector<int> cnt(size_t(NE) + 1, 0);
      for (int i = 0; i < R; ++i) {
        const int e = sel[size_t(t0) * K + size_t(i)];
        if (e < 0 || e >= NE) fail("nemochonk: bad routing");
        ++cnt[size_t(e) + 1];
      }
      for (int e = 0; e < NE; ++e) cnt[size_t(e) + 1] += cnt[size_t(e)];
      int32_t* xr = static_cast<int32_t*>([XQ_ contents]);
      int32_t* orig = xr + R;
      float* ws = reinterpret_cast<float*>(orig + R);
      std::vector<int> at(cnt.begin(), cnt.end() - 1);
      for (int i = 0; i < R; ++i) {
        const size_t g = size_t(t0) * K + size_t(i);
        const int q = at[size_t(sel[g])]++;
        xr[q] = t0 + i / K, orig[q] = i, ws[q] = rw[g];
      }
      int32_t* tl = static_cast<int32_t*>([XTILE_ contents]);
      int nt = 0;
      for (int e = 0; e < NE; ++e)
        for (int r0 = cnt[size_t(e)]; r0 < cnt[size_t(e) + 1]; r0 += 64, ++nt) {
          tl[4 * nt] = e, tl[4 * nt + 1] = r0, tl[4 * nt + 2] = std::min(64, cnt[size_t(e) + 1] - r0), tl[4 * nt + 3] = 0;
        }
      for (int which = 0; which < 2; ++which) {
        const XP p{which ? LAT : IE, which ? IE : LAT, R, which ? IE : LAT, which ? LAT : IE, K, which, base, relu_xsc()};
        E.pipe(gemm_f32_ ? (which ? "nc_xgemm2_f32" : "nc_xgemm_f32") : (which ? "nc_xgemm2" : "nc_xgemm"));  // (w1 / w2 profiled apart)
        xuse(E);
        E.set(0, XT_);
        E.set(1, XTILE_);
        E.set(2, XQ_);
        E.set(3, XQ_, size_t(R) * 4);
        E.set(4, XQ_, size_t(R) * 8);
        E.set(5, ident_);
        E.set(6, which ? XP1_ : LAT_);
        E.set(7, which ? XO_ : XP1_);
        E.bytes(8, p);
        E.groups(size_t((p.N + 63) / 64), size_t(nt), 1, 128);
        if (!which) relu2(E, XP1_, R * IE);
      }
      xsum(E, size_t(t0) * LAT * 4, tc);
    }
  }

  void moe(Enc& E, const LayerW& w, int l, int T, const std::string& dump_dir) {
    const int D = c_.D, K = c_.K, LAT = c_.LAT, IE = c_.IE;
    gemv_exact(E, w.router, SC_, 0, D, RL_, 0, c_.E, T);
    {
      struct {
        int M, E, k, logit_space;
        float route_scale;
      } p{T, c_.E, K, c_.logit_bias ? 1 : 0, c_.route_scale};
      E.pipe("nc_route");
      E.set(0, RL_);
      E.set(1, w.bias);
      E.set(2, RSEL_);
      E.set(3, RW_);
      E.bytes(4, p);
      E.groups(size_t(T), 1, 1, 32);
    }
    gemv(E, w.down, SC_, 0, D, LAT_, 0, LAT, T);
    {
      const uint32_t n = uint32_t(T * LAT);
      E.pipe("nc_zero");
      E.set(0, ACC_);
      E.bytes(1, n);
      E.threads(size_t(n), 1, 1, 256);
    }
    mlp(E, w.w1, w.w2, X_, T);  // the shared expert writes Y_
    if (xc_.resident && xdirect_) {  // (no route dumps here)
      xtable();
      if (T <= xgemv_max_) xdirect(E, w, T);
      else xgrouped(E, w, T);
      norm(E, ACC_, 0, w.lat_norm, T, 1, LAT, LAT);
      gemv(E, w.up, ACC_, 0, LAT, Y_, 0, D, T, true);
      return;
    }
    E.flush();
    const int32_t* sel = static_cast<const int32_t*>([RSEL_ contents]);
    const float* rw = static_cast<const float*>([RW_ contents]);
    if (!dump_dir.empty()) write_file(dump_dir + "/route" + std::to_string(l) + ".i32", sel, size_t(T) * K * 4);
    std::vector<std::vector<std::pair<int, float>>> rows(size_t(c_.E));
    for (int i = 0; i < T * K; ++i) {
      if (sel[i] < 0 || sel[i] >= c_.E) fail("nemochonk: bad routing");
      rows[size_t(sel[i])].push_back({i / K, rw[i]});
    }
    int32_t* xr = static_cast<int32_t*>([XR_ contents]);
    float* ws = reinterpret_cast<float*>(xr + T * K);
    std::vector<int> need;
    std::vector<int> first(size_t(c_.E), 0);
    int at = 0;
    for (int e = 0; e < c_.E; ++e) {
      const int n = int(rows[size_t(e)].size());
      if (!n) continue;
      need.push_back(e);
      first[size_t(e)] = at;
      for (int j = 0; j < n; ++j) xr[at + j] = rows[size_t(e)][size_t(j)].first, ws[at + j] = rows[size_t(e)][size_t(j)].second;
      at += n;
    }
    const size_t G = size_t(std::max(1, xc_.n));
    for (size_t g0 = 0; g0 < need.size(); g0 += G) {
      const std::vector<int> grp(need.begin() + long(g0), need.begin() + long(std::min(need.size(), g0 + G)));
      if (g0 > 0) E.flush();
      const std::vector<int> slots = ensure(w.xl, grp);
      for (size_t i = 0; i < grp.size(); ++i) {
        const int e = grp[i], n = int(rows[size_t(e)].size());
        const size_t ro = size_t(first[size_t(e)]) * 4, wo = size_t(T * K + first[size_t(e)]) * 4;
        gemv(E, xmat(w.xl, slots[i], 0), LAT_, 0, LAT, P1_, 0, IE, n, false, XR_, ro);
        relu2(E, P1_, n * IE);
        xsc_ = relu_xsc();
        gemv(E, xmat(w.xl, slots[i], 1), P1_, 0, IE, ACC_, 0, LAT, n, true, nil, 0, XR_, ro, XR_, wo);
        xsc_ = 1.0f;
      }
    }
    norm(E, ACC_, 0, w.lat_norm, T, 1, LAT, LAT);
    gemv(E, w.up, ACC_, 0, LAT, Y_, 0, D, T, true);
  }
};

// ---------------------------------------------------------------- the engine's model (NativeModel)
// Slots are sequences of the DevModel (user slots, then scratch slots for trees without one and for leaves); a
// pass runs its trees' segments one after another (one sequence per GPU pass for now). Trees, leaves, readouts
// and checkpoints as GLM-5's (glm5_model.h).
class NemochonkModel final : public NativeModel {
 public:
  NemochonkModel(const std::string& dir, const LoadOptions& o, const std::string& kernels) {
    const auto t0 = Clock::now();
    max_ctx_ = std::max(256, o.max_ctx > 0 ? o.max_ctx : 32768);
    nuser_ = o.slots > 0 ? o.slots : 4;
    const char* cs = std::getenv("ESPETERO_NEMOCHONK_CACHE_SLOTS");
    m_ = std::make_unique<DevModel>(dir, kernels, 0, max_ctx_, nuser_ + kScratch,
                                    std::max(64, std::min(o.max_rows > 0 ? o.max_rows : 4096, 8192)), o.expert_cache_gb,
                                    cs ? std::atoi(cs) : 0, std::max(1, std::min(o.max_readouts > 0 ? o.max_readouts : 64, 256)),
                                    nuser_);
    const Cfg& c = m_->cfg();
    info_.device = [[m_->rt().dev name] UTF8String];
    info_.format = "nemochonk";
    info_.family = "nemochonk";
    info_.path = dir;
    info_.hidden = c.D;
    info_.intermediate = c.IE;
    info_.layers = m_->blocks();
    info_.full_layers = c.count(kAttn);
    info_.linear_layers = c.count(kGdp);
    info_.heads = c.H;
    info_.kv_heads = 1;
    info_.vocab = c.V;
    info_.eos_token_id = c.eos;
    info_.end_ids = {c.eos};
    info_.slots = nuser_;
    info_.block_tokens = 64;
    info_.kv_blocks = nuser_ * max_ctx_ / 64;
    info_.max_ctx = max_ctx_;
    info_.max_rows = m_->max_rows();
    info_.max_readouts = m_->max_reads();
    info_.weight_bytes = m_->weight_bytes();
    info_.kv_bytes = m_->seq_bytes() * size_t(nuser_);
    info_.slot_state_bytes = m_->seq_bytes();
    info_.leaves = true;
    info_.prompt_lookup = false;
    info_.commit = false;
    info_.hidden_states = false;
    info_.mtp = m_->has_mtp();
    info_.vision = m_->has_vision();
    if (info_.vision) {
      info_.vision_layout = "pixtral";
      info_.vision_patch = c.v_patch;
      info_.vision_merge = c.v_merge;
      info_.vision_patch_dim = c.v_ch * c.v_patch * c.v_patch;
      info_.vision_temporal = 1;
      info_.image_token_id = c.img_tok;
      info_.vision_max_side = c.v_max;
    }
    info_.load_ms = ms_since(t0);
    out_.clear();
  }

  const ModelInfo& info() const override { return info_; }

  // ---- slots
  int slot_alloc() override {
    for (int i = 0; i < nuser_; ++i)
      if (!m_->seq(i).used) {
        m_->seq(i).used = true;
        m_->reset(m_->seq(i));
        return i;
      }
    return -1;
  }
  void slot_free(int s) override {
    Seq& q = user(s);
    q.used = false;
    m_->reset(q);
  }
  void slot_reset(int s) override { m_->reset(user(s)); }
  void slot_fork(int dst, int src) override { m_->fork(user(dst), user(src)); }
  int slot_len(int s) const override { return m_->seq(s).len; }
  int slot_next_pos(int s) const override { return m_->seq(s).len; }
  bool slot_mtp(int s) const override { return s >= 0 && s < nuser_ && m_->has_mtp() && m_->seq(s).mtp_ok; }
  int free_slots() const override {
    int n = 0;
    for (int i = 0; i < nuser_; ++i) n += m_->seq(i).used ? 0 : 1;
    return n;
  }
  int free_kv_tokens() const override {
    int n = 0;
    for (int i = 0; i < nuser_; ++i) n += max_ctx_ - (m_->seq(i).used ? m_->seq(i).len : 0);
    return n;
  }
  int pass_kv_tokens(const std::vector<TreeSpec>&) const override { return 0; }
  int freed_kv_tokens(const std::vector<int>& slots) const override {
    int n = 0;
    for (int s : slots) n += m_->seq(s).used ? m_->seq(s).len : 0;
    return n;
  }
  struct CkptHead {
    char magic[8];
    int32_t version, len, layers, max_ctx;
    uint64_t bytes;
  };
  bool slot_save(int slot, const std::string& path) override {
    const Seq& q = m_->seq(slot);
    const auto parts = m_->state_parts(q, q.len);
    CkptHead h{};
    std::memcpy(h.magic, "ESPNCHKC", 8);
    h.version = 1, h.len = q.len, h.layers = m_->blocks(), h.max_ctx = max_ctx_;
    for (const auto& [b, n] : parts) h.bytes += n;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(&h, sizeof h, 1, f) == 1;
    for (const auto& [b, n] : parts) ok = ok && std::fwrite([b contents], 1, n, f) == n;
    return std::fclose(f) == 0 && ok;
  }
  int slot_load(const std::string& path) override {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return -1;
    struct Closer {
      FILE* f;
      ~Closer() { std::fclose(f); }
    } closer{f};
    CkptHead h{};
    if (std::fread(&h, sizeof h, 1, f) != 1 || std::memcmp(h.magic, "ESPNCHKC", 8) != 0 || h.version != 1 ||
        h.layers != m_->blocks() || h.len < 0 || h.len > max_ctx_)
      return -1;
    const int slot = slot_alloc();
    if (slot < 0) return -2;
    Seq& q = m_->seq(slot);
    const auto parts = m_->state_parts(q, h.len);
    uint64_t total = 0;
    for (const auto& [b, n] : parts) total += n;
    bool ok = total == h.bytes;
    for (const auto& [b, n] : parts) ok = ok && std::fread([b contents], 1, n, f) == n;
    if (!ok) {
      slot_free(slot);
      return -1;
    }
    q.len = h.len;
    return slot;
  }
  std::string state_signature() const override {
    return "nemochonk-1|" + info_.path + "|" + std::to_string(max_ctx_) + "|" + std::to_string(m_->blocks());
  }

  // ---- passes
  void run(const std::vector<TreeSpec>& trees, PassStats* stats) override {
    @autoreleasepool {
      const auto t0 = Clock::now();
      const double g0 = m_->gpu_ms();
      run_trees(trees);
      int rows = 0;
      for (const TreeSpec& t : trees) rows += t.root_len;
      if (stats) {
        stats->wall_ms = ms_since(t0);
        stats->gpu_ms = m_->gpu_ms() - g0;
        stats->rows = rows;
        stats->readouts = int(trees.size());
      }
    }
  }
  void run_chain(const std::vector<TreeSpec>& first, int steps, int32_t* out, PassStats* stats) override {
    @autoreleasepool {
      const auto t0 = Clock::now();
      const size_t n = first.size();
      std::vector<TreeSpec> cur = first;
      std::vector<int32_t> tok(n);
      for (int j = 0; j < steps; ++j) {
        for (size_t t = 0; t < n; ++t) {
          if (j > 0) {
            tok[t] = out[size_t(j - 1) * n + t];
            cur[t].root = &tok[t];
            cur[t].draw_pos0 = first[t].draw_pos0 + j;
          }
          cur[t].out_argmax = nullptr;
        }
        run_trees(cur);
        for (size_t t = 0; t < n; ++t) out[size_t(j) * n + t] = draw_token(cur[t], out_[t].back().logits.data(), cur[t].draw_pos0);
      }
      if (stats) {
        stats->wall_ms = stats->gpu_ms = ms_since(t0);
        stats->rows = int(n) * steps;
        stats->readouts = int(n) * steps;
      }
    }
  }
  const float* logits(int tree, int readout) const override { return out_.at(size_t(tree)).at(size_t(readout)).logits.data(); }
  TopK topk(int tree, int readout) const override {
    TopK r;
    if (size_t(tree) >= out_.size() || size_t(readout) >= out_[size_t(tree)].size()) return r;
    const Readout& o = out_[size_t(tree)][size_t(readout)];
    r.ids = o.tk_ids.data();
    r.x = o.tk_x.data();
    r.n = int(o.tk_ids.size());
    r.max = o.tk_max;
    r.total = o.tk_total;
    r.sampled = o.sampled;
    return r;
  }
  // MTP drafts: one MTP pass over the slot's queued entries and the request's rows (forest.h's protocol: row 0
  // pairs the root's last state with tokens[0], row j the saved leaf row lh_first + j - 1 with tokens[j]),
  // then n_draft - 1 single-row steps on the MTP's own output state. The rows' entries stay (the verify pass
  // keeps those its root matches); the chain's are dropped.
  void draft(const std::vector<DraftRequest>& reqs, PassStats* stats) override {
    @autoreleasepool {
      const auto t0 = Clock::now();
      const double g0 = m_->gpu_ms();
      const int D = m_->cfg().D, V = m_->cfg().V;
      std::vector<float> lg(static_cast<size_t>(V)), hid, hout;
      std::vector<int32_t> x;
      for (const DraftRequest& q : reqs) {
        Seq& S = user(q.slot);
        const int nt = q.n_tokens;
        if (!slot_mtp(q.slot) || nt <= 0 || q.n_draft <= 0) fail("nemochonk: draft on a slot without MTP state");
        if (S.mtp_len + S.nq != S.len - 1) fail("nemochonk: draft: the MTP entries do not end at the slot's last row");
        if (nt > 1 && q.lh_first + nt - 1 > S.n_lh) fail("nemochonk: draft past the saved leaf rows");
        if (S.nq + nt > m_->max_rows()) m_->mtp_flush(S);
        const int nr = S.nq + nt;
        hid.assign(S.mq_h.begin(), S.mq_h.end());
        x.assign(S.mq_x.begin(), S.mq_x.end());
        hid.insert(hid.end(), S.mh.begin(), S.mh.end());
        for (int j = 1; j < nt; ++j) {
          const float* h = S.lh.data() + size_t(q.lh_first + j - 1) * D;
          hid.insert(hid.end(), h, h + D);
        }
        x.insert(x.end(), q.tokens, q.tokens + nt);
        S.nq = 0, S.mq_h.clear(), S.mq_x.clear();
        S.dbase = S.len - 1;
        S.dtok.assign(q.tokens, q.tokens + nt);
        if ((!q.draw || q.top_k <= 0) && q.n_draft <= 16 && S.mtp_len + nr + q.n_draft - 1 <= max_ctx_ && !gpu_chain_off_) {
          const int keep = S.mtp_len + nr;  // greedy: the whole chain on the GPU
          m_->mtp_chain(S, hid.data(), x.data(), nr, q.n_draft, q.out, q.out2);
          S.mtp_len = keep;
          continue;
        }
        hout.resize(size_t(nr) * D);
        m_->mtp(S, hid.data(), x.data(), nr, lg.data(), 1, hout.data(), "", true);
        const int keep = S.mtp_len;
        std::vector<float> h(hout.end() - D, hout.end());
        for (int j = 0; j < q.n_draft; ++j) {
          if (j > 0) {
            if (S.mtp_len >= max_ctx_) {  // no room: repeat the last draft (the verify pass rejects it)
              q.out[j] = q.out[j - 1];
              if (q.out2) q.out2[j] = q.out[j];
              continue;
            }
            m_->mtp(S, h.data(), &q.out[j - 1], 1, lg.data(), 1, h.data(), "", true);
          }
          int32_t second = -1;
          q.out[j] = draft_pick(q, lg.data(), j, &second);
          if (q.out2) q.out2[j] = second;
        }
        S.mtp_len = keep;
      }
      if (stats) {
        stats->wall_ms = ms_since(t0);
        stats->gpu_ms = m_->gpu_ms() - g0;
        stats->rows = int(reqs.size());
      }
    }
  }
  void commit(const std::vector<CommitRequest>&, PassStats*) override { fail("nemochonk: no verify-commit"); }

  // A draft token: the target's draw at position pos0 + j (DraftRequest::draw), else the argmax; `second`: the
  // runner-up logit's id.
  int32_t draft_pick(const DraftRequest& q, const float* L, int j, int32_t* second) {
    const int V = m_->cfg().V;
    int a = 0, b = -1;
    for (int i = 1; i < V; ++i) {
      if (L[i] > L[a]) b = a, a = i;
      else if (b < 0 || L[i] > L[b]) b = i;
    }
    if (second) *second = b;
    if (!q.draw || q.top_k <= 0) return a;
    TreeSpec u;
    u.topk = q.top_k;
    u.temperature = q.temperature;
    u.gpu_draw = true;
    u.seed = q.seed;
    u.top_p = q.top_p;
    u.min_p = q.min_p;
    return draw_token(u, L, q.pos0 + j);
  }
  void encode_images(const std::vector<ImageRef>& images, float* out, PassStats*) override { m_->encode_images(images, out); }
  void set_profile(bool) override {}
  std::string profile_json() override { return "{\"expert_cache\":" + m_->cache_json() + "}"; }
  bool set_option(const std::string&, int) override { return false; }
  std::string bench_json(const std::string&) override { return profile_json(); }
  void set_activation_sink(ActivationSink* sink) override {
    if (sink) fail("calibration taps: not supported for NemoChonk");
  }

 private:
  static constexpr int kScratch = 4;
  static constexpr int kLeafRows = 16;
  const bool gpu_chain_off_ = env_on("ESPETERO_NEMOCHONK_CPU_DRAFTS");  // drafts step by step through the host  // saved leaf rows (model.h's kMaxDraft)
  struct Readout {
    std::vector<float> logits;
    int32_t argmax = -1, sampled = -1;
    float lse = 0;
    std::vector<int32_t> tk_ids;
    std::vector<float> tk_x;
    float tk_max = 0, tk_total = 0;
  };
  std::unique_ptr<DevModel> m_;
  ModelInfo info_;
  int max_ctx_ = 32768, nuser_ = 4;
  std::vector<std::vector<Readout>> out_;

  Seq& user(int s) {
    if (s < 0 || s >= nuser_) fail("nemochonk: bad slot " + std::to_string(s));
    return m_->seq(s);
  }
  Seq& any(int s) { return m_->seq(s); }
  // A root segment of q (n kept rows) and optionally a leaf chain riding in its last pass (ne unkept rows: their
  // K/V past q's end, the recurrent state the root's). Logits: the root's last row (logits, may be null) and the
  // chain's rows (elog [ne][V]); with mtp the kept rows' MTP entries and the chain's states (ehid [ne][D]).
  void segment(Seq& q, const int32_t* toks, int n, float* logits, bool mtp = false, const int32_t* ext = nullptr,
               int ne = 0, float* elog = nullptr, float* ehid = nullptr) {
    const int D = m_->cfg().D, V = m_->cfg().V, P = q.len;
    const bool mt = mtp && m_->has_mtp();
    if (!mt) q.mtp_ok = false;
    if (ne == 0 && !mt) {
      m_->forward(q, toks, n, logits, 1);
      return;
    }
    std::vector<int32_t> tk(toks, toks + n);
    tk.insert(tk.end(), ext, ext + ne);
    const int nlog = ne + (logits ? 1 : 0);
    std::vector<float> lg(size_t(std::max(nlog, 1)) * V), hid(mt ? size_t(n + ne) * D : size_t(ne) * D);
    m_->forward(q, tk.data(), n + ne, nlog > 0 ? lg.data() : nullptr, std::max(nlog, 1), "", hid.data(), n, mt ? n + ne : ne);
    if (logits) std::memcpy(logits, lg.data(), size_t(V) * 4);
    if (ne > 0 && elog) std::memcpy(elog, lg.data() + size_t(nlog - ne) * V, size_t(ne) * V * 4);
    const float* eh = hid.data() + (mt ? size_t(n) * D : 0);
    if (ne > 0 && ehid) std::memcpy(ehid, eh, size_t(ne) * D * 4);
    if (mt) m_->mtp_rows(q, P, toks, n, hid.data());
  }

  // Leaves: each runs inside the leaf that hosts it (the longest leaf it is a prefix of, itself if none); the
  // hosts' rows in leaf order are the saved leaf rows (DraftRequest::lh_first). The first host rides in the root's
  // last pass, the others are passes of their own on the root's slot that keep nothing.
  void run_trees(const std::vector<TreeSpec>& trees) {
    out_.assign(trees.size(), {});
    const int V = m_->cfg().V, D = m_->cfg().D;
    int scratch = nuser_;
    auto take_scratch = [&]() -> Seq& {
      if (scratch >= m_->nseq()) fail("nemochonk: too many trees without a slot in one pass");
      return m_->seq(scratch++);
    };
    for (size_t i = 0; i < trees.size(); ++i) {
      const TreeSpec& t = trees[i];
      if (t.commit_chain > 0) fail("nemochonk: no verify-commit");
      if (t.out_hidden || t.out_last_hidden || t.out_rows_hidden) fail("nemochonk: hidden-state readouts are not supported");
      if (t.root_len <= 0 && t.n_leaves <= 0) fail("nemochonk: empty tree");
      const int nl = std::max(0, t.n_leaves);
      out_[i].resize(size_t(nl) + (t.score_root ? 1 : 0));
      // hosts
      std::vector<int> host(static_cast<size_t>(nl));
      auto llen = [&](int k) { return t.leaf_offsets[k + 1] - t.leaf_offsets[k]; };
      auto ltok = [&](int k) { return t.leaf_tokens + t.leaf_offsets[k]; };
      for (int k = 0; k < nl; ++k) {
        if (llen(k) <= 0) fail("nemochonk: empty leaf");
        int h = k;
        for (int o = 0; o < nl; ++o)
          if (llen(o) > llen(h) && std::equal(ltok(k), ltok(k) + llen(k), ltok(o))) h = o;
        host[size_t(k)] = h;
      }
      std::vector<int> hosts;
      for (int k = 0; k < nl; ++k)
        if (host[size_t(k)] == k) hosts.push_back(k);
      int hrows = 0;
      for (int h : hosts) hrows += llen(h);
      std::vector<float> hlog(size_t(hrows) * V), hhid(size_t(hrows) * D);
      std::vector<int> hoff(static_cast<size_t>(nl), 0);
      for (size_t j = 0, o = 0; j < hosts.size(); o += size_t(llen(hosts[j])), ++j) hoff[size_t(hosts[j])] = int(o);
      const int ride = (t.root_len > 0 && !hosts.empty()) ? hosts[0] : -1;
      const int32_t* rt = ride >= 0 ? ltok(ride) : nullptr;
      const int rn = ride >= 0 ? llen(ride) : 0;
      Seq* base = nullptr;
      if (t.root_len <= 0) {
        if (t.parent < 0) fail("nemochonk: leaves without a root need a parent");
        base = &any(t.parent);
      } else {
        const int save_len = t.save_len > 0 ? std::min(t.save_len, t.root_len) : t.root_len;
        Seq& tgt = t.save >= 0 ? user(t.save) : t.work >= 0 ? user(t.work) : take_scratch();
        if (t.parent >= 0) m_->fork(tgt, any(t.parent));
        else m_->reset(tgt);
        struct ImgScope {  // the root's image embeddings, dropped once its segments ran (or failed)
          DevModel* m;
          ~ImgScope() { m->clear_images(); }
        } img_scope{m_.get()};
        if (t.n_images > 0) m_->set_images(t.images, t.n_images, tgt.len, t.root_len);
        const int first = t.save >= 0 ? save_len : t.root_len;
        float* lg = nullptr;
        if (t.score_root) {
          out_[i].back().logits.resize(size_t(V));
          lg = out_[i].back().logits.data();
        }
        const bool whole = first == t.root_len;
        segment(tgt, t.root, first, whole ? lg : nullptr, t.mtp, whole ? rt : nullptr, whole ? rn : 0, hlog.data(), hhid.data());
        base = &tgt;
        if (!whole) {
          Seq& rest = (t.work >= 0 && &user(t.work) != &tgt) ? user(t.work) : take_scratch();
          m_->fork(rest, tgt);
          segment(rest, t.root + first, t.root_len - first, lg, t.mtp, rt, rn, hlog.data(), hhid.data());
          base = &rest;
        } else if (t.work >= 0 && &user(t.work) != &tgt) {
          m_->fork(user(t.work), tgt);
          base = &user(t.work);
        }
      }
      // the other hosts: passes on the root's slot that keep nothing
      for (int h : hosts) {
        if (h == ride) continue;
        float* L = hlog.data() + size_t(hoff[size_t(h)]) * V;
        float* Hd = hhid.data() + size_t(hoff[size_t(h)]) * D;
        m_->forward(*base, ltok(h), llen(h), L, llen(h), "", Hd, 0, llen(h));
      }
      for (int k = 0; k < nl; ++k) {
        Readout& r = out_[i][size_t(k)];
        const float* L = hlog.data() + size_t(hoff[size_t(host[size_t(k)])] + llen(k) - 1) * V;
        r.logits.assign(L, L + V);
      }
      if (t.mtp && m_->has_mtp() && nl > 0) {
        base->n_lh = std::min(hrows, kLeafRows);
        base->lh.assign(hhid.begin(), hhid.begin() + long(size_t(base->n_lh) * D));
      } else if (t.root_len > 0) {
        base->n_lh = 0;
      }
    }
    for (size_t i = 0; i < trees.size(); ++i)
      for (size_t r = 0; r < out_[i].size(); ++r)
        if (!out_[i][r].logits.empty()) finish_readout(trees[i], out_[i][r], int(r));
  }

  static uint64_t tk_mix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
  }
  static float tk_uniform(uint64_t seed, uint64_t pos, uint64_t id) {
    uint64_t x = tk_mix(seed + 0x9E3779B97F4A7C15ull);
    x = tk_mix(x ^ (pos * 0xD1B54A32D192ED03ull));
    x = tk_mix(x ^ id);
    return float(x >> 40) * 0x1.0p-24f + 0x1.0p-25f;
  }
  int32_t draw_token(const TreeSpec& t, const float* L, int64_t pos) {
    const int V = m_->cfg().V;
    if (!(t.topk > 0 && t.gpu_draw)) {
      int am = 0;
      for (int i = 1; i < V; ++i)
        if (L[i] > L[am]) am = i;
      return am;
    }
    TreeSpec u = t;
    u.draw_pos0 = pos;
    u.out_argmax = nullptr, u.out_lse = nullptr, u.out_cand_logits = nullptr;
    Readout r;
    r.logits.assign(L, L + V);
    finish_readout(u, r);
    return r.sampled >= 0 ? r.sampled : r.argmax;
  }
  void finish_readout(const TreeSpec& t, Readout& o, int ri = 0) {
    const bool leaf = ri < t.n_leaves;
    const int64_t pos = t.draw_pos0 + (leaf ? int64_t(t.leaf_offsets[ri + 1] - t.leaf_offsets[ri]) : 0);
    const int V = m_->cfg().V;
    const float* L = o.logits.data();
    int am = 0;
    float mx = L[0];
    for (int i = 1; i < V; ++i)
      if (L[i] > mx) mx = L[i], am = i;
    o.argmax = am;
    if (t.out_lse) {  // (V exps: only when asked)
      double se = 0;
      for (int i = 0; i < V; ++i) se += std::exp(double(L[i] - mx));
      o.lse = float(double(mx) + std::log(se));
    }
    if (t.out_argmax) t.out_argmax[ri] = am;
    if (t.out_lse) t.out_lse[ri] = o.lse;
    const int K = std::min(32, std::max(t.topk, t.topk_min));
    if (K > 0) {
      const float it = (t.topk > 0 && t.temperature > 0) ? 1.0f / t.temperature : 1.0f;
      std::vector<int32_t> id(static_cast<size_t>(V));
      std::iota(id.begin(), id.end(), 0);
      std::partial_sort(id.begin(), id.begin() + K, id.end(), [&](int a, int b) {
        const float xa = L[a] * it, xb = L[b] * it;
        return xa > xb || (xa == xb && a < b);
      });
      o.tk_ids.assign(id.begin(), id.begin() + K);
      o.tk_x.resize(size_t(K));
      for (int i = 0; i < K; ++i) o.tk_x[size_t(i)] = L[o.tk_ids[size_t(i)]] * it;
      const float M = o.tk_x[0];
      float tot = 0.0f;
      for (int i = 0; i < V; ++i) tot += std::exp(L[i] * it - M);
      o.tk_max = M, o.tk_total = tot;
      o.sampled = -1;
      if (t.topk > 0 && t.gpu_draw) {
        const int head = std::min(K, std::max(1, t.topk));
        float pr[32];
        for (int q = 0; q < head; ++q) pr[q] = std::exp(o.tk_x[size_t(q)] - M) / tot;
        int keep = head;
        if (t.min_p > 0.0f) {
          const float fl = t.min_p * pr[0];
          keep = 0;
          while (keep < head && pr[keep] >= fl) ++keep;
        }
        if (t.top_p < 1.0f) {
          float sum = 0.0f;
          for (int q = 0; q < keep; ++q) sum += pr[q];
          const float target = t.top_p * sum;
          float acc = 0.0f;
          int cut = keep;
          for (int q = 0; q < keep; ++q) {
            acc += pr[q];
            if (acc >= target) {
              cut = q + 1;
              break;
            }
          }
          keep = cut;
        }
        float best = -INFINITY;
        int sampled = o.tk_ids[0];
        for (int q = 0; q < std::max(keep, 1); ++q) {
          if (!(pr[q] > 0.0f)) continue;
          const float g = -std::log(-std::log(tk_uniform(t.seed, uint64_t(pos), uint64_t(int64_t(o.tk_ids[size_t(q)])))));
          const float sc = std::log(pr[q]) + g;
          if (sc > best) best = sc, sampled = o.tk_ids[size_t(q)];
        }
        o.sampled = sampled;
      }
    }
    if (leaf && t.out_cand_logits && t.cand_offsets && t.cand_ids)
      for (int j = t.cand_offsets[ri]; j < t.cand_offsets[ri + 1]; ++j) t.out_cand_logits[j] = L[t.cand_ids[j]];
  }
};

}  // namespace espetero::native::nemochonk
