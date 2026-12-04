#include <tieredq/tieredq.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace {
thread_local std::string error;
template<class F> int protect(F f) {
  try { f(); return 0; } catch (const std::exception& e) { error = e.what(); return -1; }
  catch (...) { error = "unknown TieredQ error"; return -1; }
}
}
extern "C" {
const char* tq_error() { return error.c_str(); }
int tq_train(const float* rows, size_t count, uint32_t dim, uint32_t bits, uint64_t seed,
             void** out) {
  return protect([&] {
    tq::TieredQConfig config;
    config.dimensions = dim;
    config.code_bits = bits;
    config.num_centroids = std::min<size_t>(256, count / 2);
    config.target_mode = tq::TieredQIndexMode::full;
    config.metric = tq::TieredQMetric::inner_product;
    *out = new tq::TieredQ(tq::TieredQ::train(config, rows, count, seed));
  });
}
int tq_load(const uint8_t* data, size_t size, void** out) {
  return protect([&] { *out = new tq::TieredQ(tq::TieredQ::deserialize({data, data + size})); });
}
void tq_free(void* p) { delete static_cast<tq::TieredQ*>(p); }
int tq_save(void* p, void** out) {
  return protect([&] { *out = new std::vector<uint8_t>(static_cast<tq::TieredQ*>(p)->serialize()); });
}
size_t tq_blob_len(void* p) { return static_cast<std::vector<uint8_t>*>(p)->size(); }
const uint8_t* tq_blob_data(void* p) { return static_cast<std::vector<uint8_t>*>(p)->data(); }
void tq_blob_free(void* p) { delete static_cast<std::vector<uint8_t>*>(p); }
size_t tq_width(void* p) { return static_cast<tq::TieredQ*>(p)->bytes_per_vector(); }
int tq_encode(void* p, const float* rows, size_t count, uint8_t* out) {
  return protect([&] { static_cast<tq::TieredQ*>(p)->encode(rows, count, out); });
}
int tq_decode(void* p, const uint8_t* codes, size_t count, float* out) {
  return protect([&] { static_cast<tq::TieredQ*>(p)->decode(codes, count, out); });
}
int tq_score(void* p, const float* queries, size_t nq, size_t dim, const uint8_t* codes,
             size_t count, float* out) {
  return protect([&] {
    auto& codec = *static_cast<tq::TieredQ*>(p);
    for (size_t i = 0; i < nq; ++i)
      codec.score(codes, count, codec.query(queries + i * dim), out + i * count);
  });
}
}
