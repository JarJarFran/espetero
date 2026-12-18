// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// Pixtral image preprocessing (vision::preprocess_pixtral) on an image file, for tools/nemochonk_vision_ref.py:
//
//   build/pixtral_check IMAGE OUT_DIR [patch merge max_side]     (defaults 14 2 1540)
//
// Writes OUT_DIR/pixels.f32 ([grid_h * grid_w][3 * patch * patch]) and grid.i32 (grid_h, grid_w) and prints the
// run's token count. With REF_DIR set, compares against REF_DIR/pixels.f32 (the reference's mistral_common
// pixels) and exits 1 when the grids differ or a pixel differs by more than 1e-4.
#include <sys/stat.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../src/vision/vision.h"

using namespace espetero;

static std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s IMAGE OUT_DIR [patch merge max_side]\n", argv[0]);
    return 2;
  }
  const int patch = argc > 3 ? std::atoi(argv[3]) : 14, merge = argc > 4 ? std::atoi(argv[4]) : 2,
            side = argc > 5 ? std::atoi(argv[5]) : 1540;
  const std::string bytes = slurp(argv[1]);
  vision::RGBImage img;
  std::string err;
  if (!vision::decode_image(bytes, img, err)) {
    std::fprintf(stderr, "decode: %s\n", err.c_str());
    return 1;
  }
  const vision::Prepared p = vision::preprocess_pixtral(img, patch, merge, side);
  const std::string out = argv[2];
  ::mkdir(out.c_str(), 0755);
  {
    std::ofstream f(out + "/pixels.f32", std::ios::binary);
    f.write(reinterpret_cast<const char*>(p.pixels.data()), std::streamsize(p.pixels.size() * 4));
    const int32_t g[2] = {p.grid_h, p.grid_w};
    std::ofstream h(out + "/grid.i32", std::ios::binary);
    h.write(reinterpret_cast<const char*>(g), 8);
  }
  const int rows = p.grid_h / merge, cols = p.grid_w / merge;
  std::printf("%d x %d image: %d x %d patches, run of %d tokens (%d images tokens)\n", img.width, img.height, p.grid_h,
              p.grid_w, vision::pixtral_run(rows, cols), rows * cols);
  if (const char* ref = std::getenv("REF_DIR")) {
    const std::string g = slurp(std::string(ref) + "/grid.i32"), px = slurp(std::string(ref) + "/pixels.f32");
    int32_t rg[2] = {0, 0};
    if (g.size() >= 8) std::memcpy(rg, g.data(), 8);
    if (rg[0] != p.grid_h || rg[1] != p.grid_w || px.size() != p.pixels.size() * 4) {
      std::printf("FAIL: reference grid %d x %d\n", rg[0], rg[1]);
      return 1;
    }
    const float* r = reinterpret_cast<const float*>(px.data());
    double worst = 0, sum = 0;
    size_t at = 0;
    for (size_t i = 0; i < p.pixels.size(); ++i) {
      const double d = std::fabs(double(r[i]) - double(p.pixels[i]));
      sum += d;
      if (d > worst) worst = d, at = i;
    }
    std::printf("vs reference: max |diff| %.3g (at %zu), mean %.3g\n", worst, at, sum / double(p.pixels.size()));
    if (worst > 1e-4) return 1;
  }
  return 0;
}
