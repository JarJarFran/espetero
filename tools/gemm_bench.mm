// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Tiled GEMM kernels of NemoChonk (kernels/91_nemochonk.metal) timed alone on random data, one shape per run:
//   clang++ -std=c++17 -O2 -fobjc-arc tools/gemm_bench.mm -framework Metal -framework Foundation -o build/gemm_bench
//   build/gemm_bench [kernels_dir] M N K   (prints ms and TFLOPS per kernel, best of 5)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dirent.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

struct P {
  int N, K, M, xs, ys, grp, gstr, accum, idx, nrow_tg;
};

int main(int argc, char** argv) {
  @autoreleasepool {
    const std::string dir = argc > 1 ? argv[1] : "kernels";
    const int M = argc > 2 ? std::atoi(argv[2]) : 2048, N = argc > 3 ? std::atoi(argv[3]) : 4096,
              K = argc > 4 ? std::atoi(argv[4]) : 768;
    std::vector<std::string> files;
    if (DIR* d = ::opendir(dir.c_str())) {
      while (dirent* e = ::readdir(d)) {
        const std::string n = e->d_name;
        if (n.size() > 6 && n.compare(n.size() - 6, 6, ".metal") == 0) files.push_back(dir + "/" + n);
      }
      ::closedir(d);
    }
    std::sort(files.begin(), files.end());
    std::string src;
    for (const auto& f : files) {
      std::ifstream in(f, std::ios::binary);
      std::stringstream ss;
      ss << in.rdbuf();
      src += ss.str() + "\n";
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_2;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
    if (!lib) {
      std::fprintf(stderr, "%s\n", [[err localizedDescription] UTF8String]);
      return 1;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    std::mt19937 rng(1);
    auto rnd = [&](size_t n) {
      id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
      uint8_t* p = static_cast<uint8_t*>([b contents]);
      for (size_t i = 0; i < n; ++i) p[i] = uint8_t(rng());
      return b;
    };
    // weights: bf16 values near 0.01 (exponent bits fixed), fp8 / fp4 random codes, e8m0 scales near 2^-8
    id<MTLBuffer> wb = rnd(size_t(N) * K * 2), w8 = rnd(size_t(N) * K), w4 = rnd(size_t(N) * K / 2), sc = rnd(size_t(N) * K / 32);
    {
      uint16_t* p = static_cast<uint16_t*>([wb contents]);
      for (size_t i = 0; i < size_t(N) * K; ++i) p[i] = uint16_t(0x3C00 | (p[i] & 0x807F));
      uint8_t* s = static_cast<uint8_t*>([sc contents]);
      for (size_t i = 0; i < size_t(N) * K / 32; ++i) s[i] = uint8_t(120 + (s[i] & 3));
    }
    id<MTLBuffer> X = [dev newBufferWithLength:size_t(M) * K * 4 options:MTLResourceStorageModeShared];
    {
      float* x = static_cast<float*>([X contents]);
      std::normal_distribution<float> nd;
      for (size_t i = 0; i < size_t(M) * K; ++i) x[i] = nd(rng);
    }
    id<MTLBuffer> Y = [dev newBufferWithLength:size_t(M) * N * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> idn = [dev newBufferWithLength:size_t(M) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> one = [dev newBufferWithLength:size_t(M) * 4 options:MTLResourceStorageModeShared];
    for (int i = 0; i < M; ++i) static_cast<int*>([idn contents])[i] = i, static_cast<float*>([one contents])[i] = 1;
    const double flop = 2.0 * M * N * K;
    std::printf("M %d N %d K %d (%.1f GFLOP)\n", M, N, K, flop / 1e9);
    for (int a = 5; a < argc; ++a) (void)a;
    const char* names[] = {"nc_gemm_bf16", "nc_gemm_mxfp8", "nc_gemm_f4", "nc_gemm_bf16_h", "nc_gemm_mxfp8_h", "nc_gemm_f4_h"};
    for (const char* name : names) {
      id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
      if (!f) continue;
      id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:f error:&err];
      const bool b16 = std::string(name).find("bf16") != std::string::npos, f8 = std::string(name).find("mxfp8") != std::string::npos;
      P p{N, K, M, K, N, 0, 0, 0, 0, 8};
      double best = 1e30;
      for (int rep = 0; rep < 6; ++rep) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:ps];
        [e setBuffer:(b16 ? wb : f8 ? w8 : w4) offset:0 atIndex:0];
        [e setBuffer:sc offset:0 atIndex:1];
        [e setBuffer:X offset:0 atIndex:2];
        [e setBuffer:Y offset:0 atIndex:3];
        [e setBytes:&p length:sizeof p atIndex:4];
        [e setBuffer:idn offset:0 atIndex:5];
        [e setBuffer:idn offset:0 atIndex:6];
        [e setBuffer:one offset:0 atIndex:7];
        const int tile = std::string(name).find("_h") != std::string::npos ? 64 : 64;
        [e dispatchThreadgroups:MTLSizeMake((N + tile - 1) / tile, (M + tile - 1) / tile, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
        if (rep > 0) best = std::min(best, ms);
      }
      double sum = 0;
      for (int i = 0; i < std::min(N, 64); ++i) sum += static_cast<float*>([Y contents])[i];
      std::printf("  %-18s %8.2f ms  %6.2f TFLOPS  (check %.4g)\n", name, best, flop / best / 1e9, sum);
    }
  }
  return 0;
}
