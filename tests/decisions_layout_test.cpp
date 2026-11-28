// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero

// The "shared_options" decision layout (an Espetero-only extension; the
// default layout is checked against the reference stack by decisions_test):
// on a block-choice request (one block of labelled documents as context, one
// enum field per claim, every field with the same choices and the same start
// of description) the shared stem must hold the options and the common
// description, each leaf only its field's own text, and every field's tokens
// must be the canonical encoding of its full prompt. A request without
// "layout", or with "default", must plan exactly as before. Tokenizer and
// chat template only (no weights, no GPU).
//
//   build/decisions_layout_test <model dir>
#include <cstdio>
#include <string>

#include "../src/engine/decisions.h"
#include "../src/engine/engine.h"
#include "../src/tmpl/tmpl.h"
#include "../src/tok/tokenizer.h"

using namespace espetero;

static int bad = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++bad;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

static bool contains(const std::string& s, const std::string& x) { return s.find(x) != std::string::npos; }

static json::Value bcj_body(const std::vector<Label>& labels, size_t docs, size_t fields, const char* layout) {
  json::Value body = json::Value::object();
  std::string ctx = "Labeled documents:";
  for (size_t k = 0; k < docs; ++k)
    ctx += "\n\n[" + labels[k].text + "] Product " + std::to_string(k) + ": a 12 inch stainless steel skillet, model SK-" +
           std::to_string(1000 + 7 * k) + ", by Acme.";
  body.set("context", ctx);
  json::Value schema = json::Value::object();
  for (size_t i = 0; i < fields; ++i) {
    json::Value f = json::Value::object();
    f.set("type", "enum");
    f.set("description", std::string("Which labeled product listing describes the same product as the following listing? "
                                     "Answer with the document's label, or none if no document does.\nListing: ") +
                             (i % 2 ? "Acme skillet SK-" : "stainless pan, 12 in, ") + std::to_string(1000 + 7 * i));
    json::Value ch = json::Value::array();
    for (size_t k = 0; k < docs; ++k) ch.push_back(labels[k].text);
    ch.push_back("none");
    f.set("choices", ch);
    schema.set("q" + std::to_string(i), f);
  }
  body.set("schema", schema);
  if (layout) body.set("layout", layout);
  return body;
}

static std::vector<int32_t> cat(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  std::vector<int32_t> out = a;
  out.insert(out.end(), b.begin(), b.end());
  return out;
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  auto tok = Tokenizer::from_hf_dir(argv[1]);
  auto tpl = tmpl::Template::parse(tok->chat_template());
  std::vector<Label> labels = make_labels(*tok);
  DecisionPromptBuilder b(*tok, *tpl, labels, "");

  // The default layout: absent and "default" plan the same tokens.
  {
    DecisionPlan p0 = b.plan(parse_decision_request(bcj_body(labels, 32, 32, nullptr)), 0);
    DecisionPlan p1 = b.plan(parse_decision_request(bcj_body(labels, 32, 32, "default")), 0);
    check(p0.prefix == p1.prefix && p0.suffixes == p1.suffixes && p0.stem == p1.stem && p0.leaves == p1.leaves,
          "default: layout absent and \"default\" plan the same tokens");
    check(contains(tok->decode(p0.leaves[0]), "\"options\""), "default: the options are in every leaf");
  }

  // shared_options on a block-choice request.
  for (size_t docs : {8, 32, 48}) {
    const std::string tag = "shared_options, " + std::to_string(docs) + " documents: ";
    DecisionRequest rd = parse_decision_request(bcj_body(labels, docs, 32, nullptr));
    DecisionRequest rs = parse_decision_request(bcj_body(labels, docs, 32, "shared_options"));
    check(rs.layout == DecisionLayout::kSharedOptions && rd.layout == DecisionLayout::kDefault, tag + "parsed layout");
    DecisionPlan pd = b.plan(rd, 0), ps = b.plan(rs, 0);
    check(ps.prefix == pd.prefix, tag + "the prefix does not depend on the layout");
    const std::string stem = tok->decode(ps.stem);
    check(contains(stem, "{\"options\":{"), tag + "the stem opens the options");
    check(contains(stem, "\"none\"") && contains(stem, "\"" + labels[docs - 1].text + "\""),
          tag + "the stem holds the last label and none");
    check(contains(stem, "Answer with the document's label, or none if no document does.\\nListing:"),
          tag + "the stem holds the common description");
    size_t leaf_d = 0, leaf_s = 0;
    for (size_t i = 0; i < ps.leaves.size(); ++i) {
      const std::string leaf = tok->decode(ps.leaves[i]);
      check(!contains(leaf, "\"options\""), tag + "leaf " + std::to_string(i) + " holds no options");
      check(contains(leaf, "\"name\":\"q" + std::to_string(i) + "\"}"), tag + "leaf " + std::to_string(i) + " names its field");
      check(cat(ps.stem, ps.leaves[i]) == ps.suffixes[i], tag + "stem + leaf " + std::to_string(i) + " is its suffix");
      // The field's prompt as planned is the tokenizer's own encoding of its text.
      const std::vector<int32_t> whole = cat(ps.prefix, ps.suffixes[i]);
      check(tok->encode(tok->decode(whole)) == whole, tag + "field " + std::to_string(i) + " round-trips");
      leaf_s += ps.leaves[i].size();
      leaf_d += pd.leaves[i].size();
    }
    std::printf("%s32 fields: stem %zu tokens, leaves %zu (default: stem %zu, leaves %zu)\n", tag.c_str(), ps.stem.size(),
                leaf_s, pd.stem.size(), leaf_d);
    check(leaf_s < leaf_d, tag + "the leaves are shorter than the default's");
  }

  // One field: no stem, the leaf is the whole suffix, in either layout.
  {
    DecisionPlan p = b.plan(parse_decision_request(bcj_body(labels, 8, 1, "shared_options")), 0);
    check(p.stem.empty() && p.leaves.size() == 1 && p.leaves[0] == p.suffixes[0], "one field: no stem");
  }

  // Refusals.
  for (const char* v : {"bogus", "Shared_options", ""}) {
    bool refused = false;
    try {
      parse_decision_request(bcj_body(labels, 8, 2, v));
    } catch (const RequestError& e) {
      refused = e.status == 422;
    }
    check(refused, std::string("layout \"") + v + "\" is refused with 422");
  }
  {
    json::Value body = bcj_body(labels, 8, 2, nullptr);
    body.set("layout", 3);
    bool refused = false;
    try {
      parse_decision_request(body);
    } catch (const RequestError& e) {
      refused = e.status == 422;
    }
    check(refused, "a non-string layout is refused with 422");
  }

  std::printf("decisions layout: %d failures\n", bad);
  return bad ? 1 : 0;
}
