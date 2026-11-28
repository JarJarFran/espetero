// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// LingSante's image positions and processor settings (no model, no reference data):
//   * vision::mrope_positions with Spec::centred against cases worked out by hand from the reference's
//     get_rope_index (modeling_bailing_moe_v3_vl.py, revision 1f398c93, read as a specification): an
//     image's rows take t = s + 2 a, h = t + i - (gh - 1) // 2, w = t + j - (gw - 1) // 2 (gh, gw in merged
//     tokens, s the text position the image starts at), and the text after it continues at max(t) + 1;
//   * spec_from_config on a bailing_moe_v3_vl config: centred, its processor's min_pixels / max_pixels
//     under the budget.
#include <array>
#include <cstdio>
#include <vector>

#include "../src/util/json.h"
#include "../src/vision/vision.h"

using namespace espetero;
using namespace espetero::vision;

namespace {
int g_fail = 0, g_checks = 0;
void check(bool ok, const char* what) {
  ++g_checks;
  if (!ok) {
    ++g_fail;
    std::printf("  FAIL: %s\n", what);
  }
}
}  // namespace

int main() {
  constexpr int32_t I = 157157;  // <|image_pad|>
  Spec sp;
  sp.image_token_id = I;
  sp.merge = 2;
  sp.centred = true;
  // 3 text ids, an image of 8 x 12 patches (4 x 6 merged tokens), 2 text ids.
  {
    std::vector<int32_t> ids{1, 2, 3};
    ids.insert(ids.end(), 24, I);
    ids.push_back(4);
    ids.push_back(5);
    int next = -1;
    const auto p = mrope_positions(ids, {{1, 8, 12}}, sp, 0, &next);
    bool ok = p.size() == ids.size();
    for (int k = 0; ok && k < 3; ++k) ok = p[size_t(k)] == std::array<int32_t, 3>{k, k, k};
    // s = 3; (gh - 1) // 2 = 1, (gw - 1) // 2 = 2
    for (int i = 0; ok && i < 4; ++i)
      for (int j = 0; ok && j < 6; ++j) ok = p[size_t(3 + i * 6 + j)] == std::array<int32_t, 3>{3, 3 + i - 1, 3 + j - 2};
    ok = ok && p[27] == std::array<int32_t, 3>{4, 4, 4} && p[28] == std::array<int32_t, 3>{5, 5, 5} && next == 6;
    check(ok, "one image: centred rows, text continues at max(t) + 1");
  }
  // An image first (s = 0: negative h / w), a second after one text id; odd and even merged sides.
  {
    std::vector<int32_t> ids;
    ids.insert(ids.end(), 9, I);  // 6 x 6 patches: 3 x 3 tokens, offsets 1, 1
    ids.push_back(7);
    ids.insert(ids.end(), 2, I);  // 2 x 4 patches: 1 x 2 tokens, offsets 0, 0
    int next = -1;
    const auto p = mrope_positions(ids, {{1, 6, 6}, {1, 2, 4}}, sp, 0, &next);
    bool ok = p.size() == ids.size() && p[0] == std::array<int32_t, 3>{0, -1, -1} && p[8] == std::array<int32_t, 3>{0, 1, 1};
    ok = ok && p[9] == std::array<int32_t, 3>{1, 1, 1};
    ok = ok && p[10] == std::array<int32_t, 3>{2, 2, 2} && p[11] == std::array<int32_t, 3>{2, 2, 3} && next == 3;
    check(ok, "image first (negative h / w), then a second image");
  }
  // A run that does not match its grid is refused, as for Qwen.
  {
    bool threw = false;
    try {
      mrope_positions(std::vector<int32_t>{I, I, I}, {{1, 4, 4}}, sp, 0, nullptr);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "short image run refused");
  }
  // Processor settings from a bailing_moe_v3_vl config.
  {
    const json::Value cfg = json::parse(
        R"({"model_type": "bailing_moe_v3_vl", "image_token_id": 157157, "vision_start_token_id": 157158,
            "vision_end_token_id": 157159, "vision_config": {"model_type": "qwen3_moe_vit", "patch_size": 16,
            "temporal_patch_size": 2, "spatial_merge_size": 2}})");
    const json::Value pre = json::parse(
        R"({"min_pixels": 4096, "max_pixels": 4194304, "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711]})");
    const Spec s = spec_from_config(cfg, &pre, 1003520);
    check(s.centred && s.min_pixels == 4096 && s.max_pixels == 1003520 && s.patch == 16 && s.merge == 2 &&
              s.image_token_id == 157157 && s.mean[0] == 0.48145466f,
          "spec_from_config: centred, min_pixels 4096, the budget caps max_pixels");
    const Spec q = spec_from_config(cfg, &pre, 1000);
    check(q.min_pixels == 1000 && q.max_pixels == 1000, "spec_from_config: a budget under min_pixels caps both");
    const json::Value qcfg = json::parse(R"({"model_type": "qwen3_vl", "vision_config": {"patch_size": 16}})");
    check(!spec_from_config(qcfg, &pre, 1003520).centred && spec_from_config(qcfg, &pre, 1003520).min_pixels == 65536,
          "spec_from_config: Qwen unchanged");
  }
  std::printf("ling_vision_test: %d checks, %d failures\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
