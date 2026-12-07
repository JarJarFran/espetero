// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Per-expert GPTQ on a synthetic stack of experts (CPU only, seconds): the error of each expert under its
// true input covariance, e = sum_e tr(dW_e H_e dW_e^T) / sum_e tr(W_e H_e W_e^T), for +imat and +gptq with
// (a) each expert's own sample E[x x^T] (calibration "X:", down_proj) from n_e routed rows, n_e from 4096
// down to 0, and (b) the router input's E[x x^T] scaled per expert (gate/up). Inputs: shared correlated
// channels (a random near-identity mixing), per-expert channel scales. Exits 1 when +gptq is not better.
//   clang++ -std=c++20 -O2 -I src tests/expert_gptq_test.cpp src/quant/encode.cpp -framework Accelerate \
//     -framework CoreFoundation -framework IOKit -o build/expert_gptq_test
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include "quant/encode.h"

using namespace espetero::quant;

namespace {

const int C = 512, E = 8, O = 128;
const int kRows[E] = {4096, 2048, 1024, 512, 256, 128, 64, 0};

std::vector<float> dequant(const EqOut& o, const Fmt& f) {
  const std::vector<int> perm = lane_perm(C);
  std::vector<int> pos(C);
  for (int i = 0; i < C; ++i) pos[size_t(perm[size_t(i)])] = i;
  const int nsup = (C + 255) / 256, nmax = 1 << (f.bits - 1), L = 1 << f.bits;
  std::vector<float> Y(size_t(E) * O * C);
  for (int r = 0; r < E * O; ++r)
    for (int c = 0; c < C; ++c) {
      const int i = pos[size_t(c)];
      __fp16 dh;
      std::memcpy(&dh, &o.d[size_t(r) * nsup + i / 256], 2);
      const float s = float(__fp16(float(dh) * float(o.sc[size_t(r) * (C / 16) + i / 16])));
      const int q = o.q[size_t(r) * C + c];
      float v;
      if (f.kind == Fmt::EQC) {
        __fp16 cb;
        std::memcpy(&cb, &o.cb[size_t(r / O) * L + q], 2);  // one codebook per expert
        v = float(cb);
      } else {
        v = float(q - nmax);
      }
      Y[size_t(r) * C + c] = s * v;
    }
  return Y;
}

// per expert: tr(dW H_e dW^T), tr(W H_e W^T)
void werr(const std::vector<float>& W, const std::vector<float>& Y, const std::vector<float>& Htrue, double* num, double* den) {
  std::vector<float> D(size_t(O) * C), DH(D.size()), WH(D.size());
  for (int e = 0; e < E; ++e) {
    const float* w = W.data() + size_t(e) * O * C;
    const float* y = Y.data() + size_t(e) * O * C;
    const float* h = Htrue.data() + size_t(e) * C * C;
    for (size_t k = 0; k < D.size(); ++k) D[k] = y[k] - w[k];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, O, C, C, 1.0f, D.data(), C, h, C, 0.0f, DH.data(), C);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, O, C, C, 1.0f, w, C, h, C, 0.0f, WH.data(), C);
    double a = 0, b = 0;
    for (size_t k = 0; k < D.size(); ++k) a += double(DH[k]) * D[k], b += double(WH[k]) * w[k];
    num[e] = a, den[e] = b;
  }
}

}  // namespace

int run() {
  std::mt19937 g(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::student_t_distribution<float> td(4.0f);
  std::vector<float> sc(C), A(size_t(C) * C);
  for (int j = 0; j < C; ++j) sc[size_t(j)] = std::exp(std::uniform_real_distribution<float>(-3.0f, 0.0f)(g));
  sc[37] = 20.0f;
  for (int i = 0; i < C; ++i)
    for (int j = 0; j < C; ++j) A[size_t(i) * C + j] = (i == j ? 1.0f : 0.0f) + 0.4f * nd(g) / std::sqrt(float(C));
  // expert e's inputs x = z A, z_j ~ N(0, (sc_j t_ej)^2): true H_e = A^T D_e A
  std::vector<float> t(size_t(E) * C), Htrue(size_t(E) * C * C), Hexp(size_t(E) * C * C, 0.0f), dg(size_t(E) * C, 0.0f),
      Hs(size_t(C) * C, 0.0f), cnt(E);
  std::vector<float> AD(size_t(C) * C);
  double ntot = 0;
  for (int e = 0; e < E; ++e) {
    for (int j = 0; j < C; ++j) t[size_t(e) * C + j] = std::exp(std::uniform_real_distribution<float>(-1.0f, 1.0f)(g));
    for (int i = 0; i < C; ++i)
      for (int j = 0; j < C; ++j) {
        const float s = sc[size_t(i)] * t[size_t(e) * C + i];
        AD[size_t(i) * C + j] = A[size_t(i) * C + j] * s * s;  // D A
      }
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, C, C, C, 1.0f, A.data(), C, AD.data(), C, 0.0f,
                Htrue.data() + size_t(e) * C * C, C);
    const int n = kRows[e];
    cnt[size_t(e)] = float(n);
    if (n == 0) continue;
    std::vector<float> Z(size_t(n) * C), X(size_t(n) * C);
    for (int r = 0; r < n; ++r)
      for (int j = 0; j < C; ++j) Z[size_t(r) * C + j] = nd(g) * sc[size_t(j)] * t[size_t(e) * C + j];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, C, C, 1.0f, Z.data(), C, A.data(), C, 0.0f, X.data(), C);
    float* h = Hexp.data() + size_t(e) * C * C;
    cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, C, n, 1.0f / float(n), X.data(), C, 0.0f, h, C);
    for (int i = 0; i < C; ++i)
      for (int j = 0; j < i; ++j) h[size_t(i) * C + j] = h[size_t(j) * C + i];
    for (int j = 0; j < C; ++j) dg[size_t(e) * C + j] = h[size_t(j) * C + j];
    for (size_t k = 0; k < Hs.size(); ++k) Hs[k] += float(n) * h[k];
    ntot += n;
  }
  for (float& v : Hs) v = float(v / ntot);  // the router input: every routed row
  std::vector<float> W(size_t(E) * O * C);
  for (float& w : W) w = 0.02f * td(g);

  Stats imat;
  imat.diag = dg.data(), imat.diag_rows = E, imat.C = C;
  Stats own = imat;
  own.Hexp = Hexp.data(), own.nexp = E, own.cnt = cnt.data(), own.cnt_rows = E;
  Stats shared = imat;
  shared.Hshared = Hs.data();

  int bad = 0;
  for (const char* fb : {"eql:4:16:cb", "eql:5:16", "eql:3:16:cb"}) {
    double ni[E], di[E];
    {
      const Fmt f = parse_fmt(std::string(fb) + "+imat");
      werr(W, dequant(encode_eq(W.data(), int64_t(E) * O, C, E, f, &imat), f), Htrue, ni, di);
    }
    for (const auto& [name, st] : {std::pair<const char*, const Stats*>{"own", &own}, {"shared", &shared}}) {
      const Fmt f = parse_fmt(std::string(fb) + "+gptq");
      double ng[E], dn[E];
      werr(W, dequant(encode_eq(W.data(), int64_t(E) * O, C, E, f, st), f), Htrue, ng, dn);
      double a = 0, b = 0, c = 0;
      std::printf("%-12s %-6s", fb, name);
      for (int e = 0; e < E; ++e) {
        a += ni[e], b += ng[e], c += di[e];
        std::printf(" n%d %.3f", kRows[e], ng[e] / ni[e]);
      }
      std::printf(" | all: imat %.4e gptq %.4e ratio %.3f\n", a / c, b / c, b / a);
      if (!(b < a)) ++bad;
    }
  }
  std::printf("%s\n", bad ? "EXPERT GPTQ: NOT BETTER" : "EXPERT GPTQ OK (lower error than +imat in every format and path)");
  return bad ? 1 : 0;
}

int main() {
  try {
    return run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
}
