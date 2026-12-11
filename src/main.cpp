#include <Arduino.h>
#include <esp_heap_caps.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if CONFIG_IDF_TARGET_ESP32S3
#include "dsps_dotprod.h"
#endif

// Embedded model weights and tokenizer binaries
extern const uint8_t model_bin_start[] asm("_binary_data_stories260K_bin_start");
extern const uint8_t model_bin_end[]   asm("_binary_data_stories260K_bin_end");
extern const uint8_t tok_bin_start[]   asm("_binary_data_tok512_bin_start");
extern const uint8_t tok_bin_end[]     asm("_binary_data_tok512_bin_end");

// Weight access helpers and PSRAM cache setup
static bool weightsAligned = false;
static bool weightsInPsram = false;
static uint8_t* psramWeightsBuf = nullptr;

static inline float readWeight(const float* ptr) {
  if (weightsAligned) return *ptr;
  float v;
  memcpy(&v, ptr, sizeof(float));
  return v;
}

static void* allocAlignedZeroed(size_t count, size_t elem_size) {
  size_t bytes = count * elem_size;
  if (bytes == 0) bytes = 16;
  void* p = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!p) p = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_8BIT);
  if (p) memset(p, 0, bytes);
  return p;
}

static void* allocCacheBuffer(size_t count, size_t elem_size) {
  size_t bytes = count * elem_size;
  // Keep KV cache in internal DRAM if enough headroom is left, otherwise fall back to PSRAM
  size_t internal_largest = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (internal_largest > bytes + 49152) {
    void* p = heap_caps_calloc(count, elem_size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (p) return p;
  }
  if (psramFound()) {
    void* p = heap_caps_calloc(count, elem_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (p) return p;
  }
  return calloc(count, elem_size);
}

// Half precision conversion helpers for the KV cache
static inline uint16_t f32ToF16(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp   = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = (x >> 13) & 0x03FFu;
  if (exp <= 0)  return (uint16_t)sign;
  if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
  return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static inline float f16ToF32(uint16_t h) {
  uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t exp  = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t out  = (exp == 0) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
  float f;
  memcpy(&f, &out, 4);
  return f;
}

// Transformer and tokenizer state structs adapted from llama2.c
static const int MAX_SEQ_LEN = 256;
static const int MAX_LAYERS  = 16;

typedef struct {
  int32_t dim;
  int32_t hidden_dim;
  int32_t n_layers;
  int32_t n_heads;
  int32_t n_kv_heads;
  int32_t vocab_size;
  int32_t seq_len;
} Config;

typedef struct {
  const float* token_embedding_table;
  const float* rms_att_weight;
  const float* rms_ffn_weight;
  const float* wq;
  const float* wk;
  const float* wv;
  const float* wo;
  const float* w1;
  const float* w2;
  const float* w3;
  const float* rms_final_weight;
  const float* wcls;
} TransformerWeights;

typedef struct {
  float* x;
  float* xb;
  float* xb2;
  float* hb;
  float* hb2;
  float* q;
  float* k;
  float* v;
  float* att;
  float* logits;
  uint16_t* key_cache[MAX_LAYERS];
  uint16_t* value_cache[MAX_LAYERS];
} RunState;

typedef struct {
  Config config;
  TransformerWeights weights;
  RunState state;
  int active_seq_len;
} Transformer;

typedef struct {
  char** vocab;
  float* vocab_scores;
  int vocab_size;
  int max_token_length;
  unsigned char byte_pieces[512];
} Tokenizer;

typedef struct {
  float prob;
  int index;
} ProbIndex;

static Transformer transformer;
static Tokenizer tokenizer;
static ProbIndex* probindex = nullptr;
static unsigned long long rng_state = 123456789ULL;

// Memory allocation and model initialization
bool mallocRunState(RunState* s, Config* p, int seq_cap) {
  if (p->n_layers > MAX_LAYERS) return false;
  int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;

  s->x      = (float*)allocAlignedZeroed(p->dim, sizeof(float));
  s->xb     = (float*)allocAlignedZeroed(p->dim, sizeof(float));
  s->xb2    = (float*)allocAlignedZeroed(p->dim, sizeof(float));
  s->hb     = (float*)allocAlignedZeroed(p->hidden_dim, sizeof(float));
  s->hb2    = (float*)allocAlignedZeroed(p->hidden_dim, sizeof(float));
  s->q      = (float*)allocAlignedZeroed(p->dim, sizeof(float));
  s->k      = (float*)allocAlignedZeroed(kv_dim, sizeof(float));
  s->v      = (float*)allocAlignedZeroed(kv_dim, sizeof(float));
  s->att    = (float*)allocAlignedZeroed((size_t)p->n_heads * seq_cap, sizeof(float));
  s->logits = (float*)allocAlignedZeroed(p->vocab_size, sizeof(float));

  for (int l = 0; l < p->n_layers; l++) {
    s->key_cache[l]   = (uint16_t*)allocCacheBuffer((size_t)seq_cap * kv_dim, sizeof(uint16_t));
    s->value_cache[l] = (uint16_t*)allocCacheBuffer((size_t)seq_cap * kv_dim, sizeof(uint16_t));
    if (!s->key_cache[l] || !s->value_cache[l]) {
      Serial.printf("KV alloc failed at layer %d (free8bit=%u, max8bit=%u)\n",
                    l,
                    (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT),
                    (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
      return false;
    }
  }

  return s->x && s->xb && s->xb2 && s->hb && s->hb2 &&
         s->q && s->k && s->v && s->att && s->logits;
}

void mapWeights(TransformerWeights* w, Config* p, const float* ptr, int shared_weights) {
  int head_size = p->dim / p->n_heads;
  uint64_t n_layers = p->n_layers;

  w->token_embedding_table = ptr;
  ptr += (size_t)p->vocab_size * p->dim;
  w->rms_att_weight = ptr;
  ptr += n_layers * p->dim;
  w->wq = ptr;
  ptr += n_layers * p->dim * (p->n_heads * head_size);
  w->wk = ptr;
  ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
  w->wv = ptr;
  ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
  w->wo = ptr;
  ptr += n_layers * (p->n_heads * head_size) * p->dim;
  w->rms_ffn_weight = ptr;
  ptr += n_layers * p->dim;
  w->w1 = ptr;
  ptr += n_layers * p->dim * p->hidden_dim;
  w->w2 = ptr;
  ptr += n_layers * p->hidden_dim * p->dim;
  w->w3 = ptr;
  ptr += n_layers * p->dim * p->hidden_dim;
  w->rms_final_weight = ptr;
  ptr += p->dim;
  ptr += (size_t)p->seq_len * head_size / 2; // Skip legacy freq_cis_real
  ptr += (size_t)p->seq_len * head_size / 2; // Skip legacy freq_cis_imag
  w->wcls = shared_weights ? w->token_embedding_table : ptr;
}

bool buildTransformer(Transformer* t) {
  memcpy(&t->config, model_bin_start, sizeof(Config));
  int shared_weights = t->config.vocab_size > 0 ? 1 : 0;
  t->config.vocab_size = abs(t->config.vocab_size);
  t->active_seq_len = (t->config.seq_len < MAX_SEQ_LEN) ? t->config.seq_len : MAX_SEQ_LEN;

  const uint8_t* w_bytes = model_bin_start + sizeof(Config);
  size_t weight_bytes = (size_t)(model_bin_end - w_bytes);

  // Copy weights into 16 byte aligned PSRAM for ESP DSP SIMD when PSRAM is present
  if (psramFound() && heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) >= weight_bytes + 64) {
    psramWeightsBuf = (uint8_t*)heap_caps_aligned_alloc(16, weight_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (psramWeightsBuf) {
      memcpy(psramWeightsBuf, w_bytes, weight_bytes);
      w_bytes = psramWeightsBuf;
      weightsInPsram = true;
    }
  }

  weightsAligned = (((uintptr_t)w_bytes) & 3) == 0;
  mapWeights(&t->weights, &t->config, (const float*)w_bytes, shared_weights);

  return mallocRunState(&t->state, &t->config, t->active_seq_len);
}

bool buildTokenizer(Tokenizer* t, int vocab_size) {
  t->vocab_size = vocab_size;
  t->vocab = (char**)malloc(vocab_size * sizeof(char*));
  t->vocab_scores = (float*)malloc(vocab_size * sizeof(float));
  if (!t->vocab || !t->vocab_scores) return false;

  for (int i = 0; i < 256; i++) {
    t->byte_pieces[i * 2] = (unsigned char)i;
    t->byte_pieces[i * 2 + 1] = '\0';
  }

  const uint8_t* p = tok_bin_start;
  memcpy(&t->max_token_length, p, sizeof(int32_t));
  p += sizeof(int32_t);

  for (int i = 0; i < vocab_size; i++) {
    memcpy(t->vocab_scores + i, p, sizeof(float));
    p += sizeof(float);
    int32_t len = 0;
    memcpy(&len, p, sizeof(int32_t));
    p += sizeof(int32_t);
    t->vocab[i] = (char*)malloc(len + 1);
    if (!t->vocab[i]) return false;
    memcpy(t->vocab[i], p, len);
    t->vocab[i][len] = '\0';
    p += len;
  }
  return true;
}

// Forward pass math
void rmsnorm(float* o, float* x, const float* weight, int size) {
  float ss = 0.0f;
  for (int j = 0; j < size; j++) ss += x[j] * x[j];
  ss /= size;
  ss += 1e-5f;
  ss = 1.0f / sqrtf(ss);
  for (int j = 0; j < size; j++) o[j] = readWeight(weight + j) * (ss * x[j]);
}

void softmax(float* x, int size) {
  float max_val = x[0];
  for (int i = 1; i < size; i++) {
    if (x[i] > max_val) max_val = x[i];
  }
  float sum = 0.0f;
  for (int i = 0; i < size; i++) {
    x[i] = expf(x[i] - max_val);
    sum += x[i];
  }
  for (int i = 0; i < size; i++) x[i] /= sum;
}

// Dual core and SIMD matrix multiplication
typedef struct {
  float* xout;
  const float* x;
  const float* w;
  int n;
  int start_row;
  int end_row;
} MatmulJob;

static TaskHandle_t mainTaskHandle = nullptr;
static TaskHandle_t workerTaskHandle = nullptr;
static MatmulJob workerJob;

static void matmulRange(float* __restrict__ xout,
                        const float* __restrict__ x,
                        const float* __restrict__ w,
                        int n,
                        int start_row,
                        int end_row) {
#if CONFIG_IDF_TARGET_ESP32S3
  if (weightsAligned && (((uintptr_t)w & 15) == 0) && (((uintptr_t)x & 15) == 0) && ((n & 3) == 0)) {
    for (int i = start_row; i < end_row; i++) {
      dsps_dotprod_f32_aes3(w + (size_t)i * n, x, &xout[i], n);
    }
    return;
  }
#endif
  if (weightsAligned) {
    for (int i = start_row; i < end_row; i++) {
      float val = 0.0f;
      const float* row = w + (size_t)i * n;
      for (int j = 0; j < n; j++) {
        val += row[j] * x[j];
      }
      xout[i] = val;
    }
  } else {
    for (int i = start_row; i < end_row; i++) {
      float val = 0.0f;
      const float* row = w + (size_t)i * n;
      for (int j = 0; j < n; j++) {
        val += readWeight(row + j) * x[j];
      }
      xout[i] = val;
    }
  }
}

static void matmulWorkerTask(void* arg) {
  (void)arg;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    matmulRange(workerJob.xout, workerJob.x, workerJob.w,
                workerJob.n, workerJob.start_row, workerJob.end_row);
    xTaskNotifyGive(mainTaskHandle);
  }
}

static void initMatmulWorker() {
#if portNUM_PROCESSORS > 1
  if (!workerTaskHandle) {
    mainTaskHandle = xTaskGetCurrentTaskHandle();
    xTaskCreatePinnedToCore(matmulWorkerTask, "mm_worker", 2048, nullptr, 5, &workerTaskHandle, 0);
  }
#endif
}

void matmul(float* __restrict__ xout, const float* __restrict__ x, const float* __restrict__ w, int n, int d) {
  if (workerTaskHandle && d >= 32) {
    int mid = d >> 1;
    workerJob.xout = xout;
    workerJob.x = x;
    workerJob.w = w;
    workerJob.n = n;
    workerJob.start_row = 0;
    workerJob.end_row = mid;
    xTaskNotifyGive(workerTaskHandle);
    matmulRange(xout, x, w, n, mid, d);
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    return;
  }
  matmulRange(xout, x, w, n, 0, d);
}

float* forward(Transformer* tr, int token, int pos) {
  Config* p = &tr->config;
  TransformerWeights* w = &tr->weights;
  RunState* s = &tr->state;
  int dim = p->dim;
  int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
  int kv_mul = p->n_heads / p->n_kv_heads;
  int hidden_dim = p->hidden_dim;
  int head_size = dim / p->n_heads;

  const float* content_row = w->token_embedding_table + (size_t)token * dim;
  for (int i = 0; i < dim; i++) s->x[i] = readWeight(content_row + i);

  for (int l = 0; l < p->n_layers; l++) {
    rmsnorm(s->xb, s->x, w->rms_att_weight + (size_t)l * dim, dim);

    matmul(s->q, s->xb, w->wq + (size_t)l * dim * dim, dim, dim);
    matmul(s->k, s->xb, w->wk + (size_t)l * dim * kv_dim, dim, kv_dim);
    matmul(s->v, s->xb, w->wv + (size_t)l * dim * kv_dim, dim, kv_dim);

    for (int i = 0; i < dim; i += 2) {
      int head_dim = i % head_size;
      float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
      float val = pos * freq;
      float fcr = cosf(val);
      float fci = sinf(val);
      int rotn = i < kv_dim ? 2 : 1;
      for (int v = 0; v < rotn; v++) {
        float* vec = (v == 0) ? s->q : s->k;
        float v0 = vec[i];
        float v1 = vec[i + 1];
        vec[i]     = v0 * fcr - v1 * fci;
        vec[i + 1] = v0 * fci + v1 * fcr;
      }
    }

    // Store K and V in the FP16 cache for the current position
    uint16_t* kc = s->key_cache[l] + pos * kv_dim;
    uint16_t* vc = s->value_cache[l] + pos * kv_dim;
    for (int i = 0; i < kv_dim; i++) {
      kc[i] = f32ToF16(s->k[i]);
      vc[i] = f32ToF16(s->v[i]);
    }

    for (int h = 0; h < p->n_heads; h++) {
      float* q = s->q + h * head_size;
      float* att = s->att + h * tr->active_seq_len;
      for (int t = 0; t <= pos; t++) {
        uint16_t* k = s->key_cache[l] + t * kv_dim + (h / kv_mul) * head_size;
        float score = 0.0f;
        for (int i = 0; i < head_size; i++) score += q[i] * f16ToF32(k[i]);
        att[t] = score / sqrtf((float)head_size);
      }
      softmax(att, pos + 1);

      float* xb = s->xb + h * head_size;
      memset(xb, 0, head_size * sizeof(float));
      for (int t = 0; t <= pos; t++) {
        uint16_t* v = s->value_cache[l] + t * kv_dim + (h / kv_mul) * head_size;
        float a = att[t];
        for (int i = 0; i < head_size; i++) xb[i] += a * f16ToF32(v[i]);
      }
    }

    matmul(s->xb2, s->xb, w->wo + (size_t)l * dim * dim, dim, dim);
    for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];

    rmsnorm(s->xb, s->x, w->rms_ffn_weight + (size_t)l * dim, dim);
    matmul(s->hb,  s->xb, w->w1 + (size_t)l * dim * hidden_dim, dim, hidden_dim);
    matmul(s->hb2, s->xb, w->w3 + (size_t)l * dim * hidden_dim, dim, hidden_dim);

    for (int i = 0; i < hidden_dim; i++) {
      float val = s->hb[i];
      val *= (1.0f / (1.0f + expf(-val)));
      s->hb[i] = val * s->hb2[i];
    }

    matmul(s->xb, s->hb, w->w2 + (size_t)l * dim * hidden_dim, hidden_dim, dim);
    for (int i = 0; i < dim; i++) s->x[i] += s->xb[i];
  }

  rmsnorm(s->x, s->x, w->rms_final_weight, dim);
  matmul(s->logits, s->x, w->wcls, dim, p->vocab_size);
  return s->logits;
}

// BPE tokenizer encode and decode
int strLookup(const char* str, Tokenizer* t) {
  for (int i = 0; i < t->vocab_size; i++) {
    if (strcmp(str, t->vocab[i]) == 0) return i;
  }
  return -1;
}

void encode(Tokenizer* t, const char* text, int8_t bos, int* tokens, int* n_tokens) {
  char* str_buffer = (char*)malloc(t->max_token_length * 2 + 3);
  *n_tokens = 0;
  if (bos) tokens[(*n_tokens)++] = 1;

  if (text[0] != '\0') {
    int dummy_prefix = strLookup(" ", t);
    if (dummy_prefix != -1) tokens[(*n_tokens)++] = dummy_prefix;
  }

  for (const char* c = text; *c != '\0'; c++) {
    str_buffer[0] = *c;
    str_buffer[1] = '\0';
    int id = strLookup(str_buffer, t);
    if (id != -1) tokens[(*n_tokens)++] = id;
    else tokens[(*n_tokens)++] = (unsigned char)str_buffer[0] + 3;
  }

  while (true) {
    float best_score = -1e10f;
    int best_id = -1;
    int best_idx = -1;
    for (int i = 0; i < (*n_tokens - 1); i++) {
      sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
      int id = strLookup(str_buffer, t);
      if (id != -1 && t->vocab_scores[id] > best_score) {
        best_score = t->vocab_scores[id];
        best_id = id;
        best_idx = i;
      }
    }
    if (best_idx == -1) break;
    tokens[best_idx] = best_id;
    for (int i = best_idx + 1; i < (*n_tokens - 1); i++) tokens[i] = tokens[i + 1];
    (*n_tokens)--;
  }
  free(str_buffer);
}

const char* decode(Tokenizer* t, int prev_token, int token) {
  char* piece = t->vocab[token];
  if (prev_token == 1 && piece[0] == ' ') piece++;
  unsigned char byte_val;
  if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
    piece = (char*)t->byte_pieces + byte_val * 2;
  }
  return piece;
}

// Top p and greedy token sampling
float randomF32() {
  rng_state ^= rng_state >> 12;
  rng_state ^= rng_state << 25;
  rng_state ^= rng_state >> 27;
  uint32_t r = (uint32_t)((rng_state * 0x2545F4914F6CDD1DULL) >> 32);
  return (r >> 8) / 16777216.0f;
}

int sampleTopP(float* probs, int n, float topp) {
  int n0 = 0;
  float cutoff = (1.0f - topp) / (n - 1);
  for (int i = 0; i < n; i++) {
    if (probs[i] >= cutoff) {
      probindex[n0].index = i;
      probindex[n0].prob = probs[i];
      n0++;
    }
  }
  for (int i = 0; i < n0 - 1; i++) {
    for (int j = i + 1; j < n0; j++) {
      if (probindex[j].prob > probindex[i].prob) {
        ProbIndex tmp = probindex[i];
        probindex[i] = probindex[j];
        probindex[j] = tmp;
      }
    }
  }
  float cumulative = 0.0f;
  int last_idx = n0 - 1;
  for (int i = 0; i < n0; i++) {
    cumulative += probindex[i].prob;
    if (cumulative > topp) { last_idx = i; break; }
  }
  float r = randomF32() * cumulative;
  float cdf = 0.0f;
  for (int i = 0; i <= last_idx; i++) {
    cdf += probindex[i].prob;
    if (r < cdf) return probindex[i].index;
  }
  return probindex[last_idx].index;
}

int sampleToken(float* logits, int vocab_size, float temp, float topp) {
  if (temp <= 0.0f) {
    int best = 0;
    for (int i = 1; i < vocab_size; i++) {
      if (logits[i] > logits[best]) best = i;
    }
    return best;
  }
  for (int q = 0; q < vocab_size; q++) logits[q] /= temp;
  softmax(logits, vocab_size);
  return sampleTopP(logits, vocab_size, topp);
}

// Autoregressive generation loop
void generateStory(const char* prompt, int steps, float temp, float topp) {
  int* prompt_tokens = (int*)malloc((strlen(prompt) + 8) * sizeof(int));
  int num_prompt_tokens = 0;
  encode(&tokenizer, prompt, 1, prompt_tokens, &num_prompt_tokens);

  if (steps > transformer.active_seq_len) steps = transformer.active_seq_len;

  int token = prompt_tokens[0];
  int next = 0;
  int pos = 0;
  unsigned long start_ms = millis();

  while (pos < steps) {
    float* logits = forward(&transformer, token, pos);
    if (pos < num_prompt_tokens - 1) {
      next = prompt_tokens[pos + 1];
    } else {
      next = sampleToken(logits, transformer.config.vocab_size, temp, topp);
    }
    pos++;
    if (next == 1) break;

    const char* piece = decode(&tokenizer, token, next);
    Serial.print(piece);
    token = next;
    delay(1); // Yield to feed the watchdog
  }

  unsigned long elapsed = millis() - start_ms;
  float tok_s = (elapsed > 0) ? (pos * 1000.0f / elapsed) : 0.0f;
  Serial.printf("\n\n[%d tokens | %.2f tok/s | free8bit: %u B]\n",
                pos, tok_s, (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT));
  free(prompt_tokens);
}

// Arduino entry points
void setup() {
  Serial.begin(115200);
  unsigned long serial_wait_start = millis();
  while (!Serial && (millis() - serial_wait_start) < 2500) {
    delay(10);
  }
  delay(300);
  Serial.println("\n=== ESP32 Tiny-LLM (stories260K, FP16 KV) ===");
  Serial.printf("Chip: %s | CPU: %u MHz | PSRAM: %s (%u bytes free)\n",
                ESP.getChipModel(),
                (unsigned)ESP.getCpuFreqMHz(),
                psramFound() ? "yes" : "no",
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
  Serial.printf("Free 8-bit DRAM before init: %u bytes (maxAlloc: %u)\n",
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT),
                (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));

  if (!buildTransformer(&transformer)) {
    Serial.println("ERROR: Failed to allocate RunState!");
    while (true) delay(1000);
  }
  if (!buildTokenizer(&tokenizer, transformer.config.vocab_size)) {
    Serial.println("ERROR: Failed to build Tokenizer!");
    while (true) delay(1000);
  }
  probindex = (ProbIndex*)malloc(transformer.config.vocab_size * sizeof(ProbIndex));
  rng_state = (unsigned long long)esp_random() | 1ULL;
  initMatmulWorker();

  Serial.printf("Model ready! Weights: %s | Aligned: %s | DualCore: %s | Free DRAM: %u B | Free PSRAM: %u B\n\n",
                weightsInPsram ? "PSRAM" : "Flash",
                weightsAligned ? "yes" : "no",
                workerTaskHandle ? "yes" : "no",
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

  generateStory("Who are you ?", 256, 0.8f, 0.9f);
  Serial.println("\nType a story prompt and press Enter:");
}

void loop() {
  if (Serial.available()) {
    String prompt = Serial.readStringUntil('\n');
    prompt.trim();
    if (prompt.length() > 0) {
      Serial.printf("\nPrompt: %s\n", prompt.c_str());
      generateStory(prompt.c_str(), 256, 0.8f, 0.9f);
      Serial.println("\nType another prompt and press Enter:");
    }
  }
  delay(20);
}