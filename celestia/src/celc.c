// ============================================================================
// CELESTIA COMPILER (celc) - v1.4 AAA ENGINE (C23 Zero-Dependency Core)
// Parser .cel/.json + BLAKE3-256 Isomorphism + AVX2/FMA & SPIR-V 1.3 Backend
// + 52-Bone VRM 1.0 + 7-Part Eye Rig + 3D Oral Box + 5 Expressions + 6-Pose ROM
// ============================================================================

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ----------------------------------------------------------------------------
// 1. EXACT FIXED-POINT TYPES & LIGHTWEIGHT VEC3
// ----------------------------------------------------------------------------

typedef int64_t  QLength64; // 1 meter = 2^32 (~0.2328 nm per LSB)
typedef uint16_t QUnit16;   // [0..65535] -> [0.0..1.0]

#define QLEN_ONE_M   ((QLength64)1ULL << 32)
#define QLEN_ONE_CM  (QLEN_ONE_M / 100)
#define QLEN_ONE_MM  (QLEN_ONE_M / 1000)

typedef struct { float x, y, z; } Vec3;

static inline Vec3 v3(float x, float y, float z) { return (Vec3){x, y, z}; }
static inline Vec3 v3_add(Vec3 a, Vec3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline Vec3 v3_scale(Vec3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline float v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 v3_cross(Vec3 a, Vec3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline float v3_len(Vec3 a) { return sqrtf(v3_dot(a, a)); }
static inline Vec3 v3_norm(Vec3 a) {
    float l = v3_len(a);
    return (l > 1e-7f) ? v3_scale(a, 1.0f / l) : v3(0.0f, 1.0f, 0.0f);
}

static inline float qlen_to_f32(QLength64 q) { return (float)((double)q / (double)QLEN_ONE_M); }
static inline float qunit_to_f32(QUnit16 u)  { return (float)u / 65535.0f; }

static bool parse_fixed_decimal(const char* s, size_t len, int64_t scale, int64_t* out) {
    if (len == 0) return false;
    size_t i = 0;
    bool neg = false;
    if (s[i] == '-') { neg = true; i++; }
    if (i >= len) return false;

    int64_t ip = 0;
    while (i < len && s[i] >= '0' && s[i] <= '9') { ip = ip * 10 + (s[i] - '0'); i++; }

    int64_t fn = 0, fd = 1;
    if (i < len && s[i] == '.') {
        i++;
        while (i < len && s[i] >= '0' && s[i] <= '9') {
            if (fd <= 10000000000LL) { fn = fn * 10 + (s[i] - '0'); fd *= 10; }
            i++;
        }
    }
    if (i != len) return false;
    __int128 tot = ((__int128)ip * scale) + (((__int128)fn * scale + (fd / 2)) / fd);
    *out = neg ? -(int64_t)tot : (int64_t)tot;
    return true;
}

static bool parse_qlength64(const char* s, size_t len, QLength64* out) {
    int64_t sc = 0; size_t n = len;
    if (len >= 3 && memcmp(s + len - 2, "mm", 2) == 0)      { sc = QLEN_ONE_MM; n -= 2; }
    else if (len >= 3 && memcmp(s + len - 2, "cm", 2) == 0) { sc = QLEN_ONE_CM; n -= 2; }
    else if (len >= 2 && s[len - 1] == 'm')                 { sc = QLEN_ONE_M;  n -= 1; }
    else return false;
    return parse_fixed_decimal(s, n, sc, out);
}

static bool parse_qunit16(const char* s, size_t len, QUnit16* out) {
    int64_t v = 0;
    if (!parse_fixed_decimal(s, len, 65535, &v) || v < 0 || v > 65535) return false;
    *out = (QUnit16)v;
    return true;
}

static void hex_to_linear_rgb(uint32_t hex, float out_rgb[3]) {
    for (int i = 0; i < 3; i++) {
        float srgb = (float)((hex >> (16 - i * 8)) & 0xFFu) / 255.0f;
        out_rgb[i] = (srgb <= 0.04045f) ? (srgb / 12.92f) : powf((srgb + 0.055f) / 1.055f, 2.4f);
    }
}

typedef struct { float L, a, b; } OKLab;

static OKLab hex_to_oklab(uint32_t hex) {
    float rgb[3];
    hex_to_linear_rgb(hex, rgb);
    float l = 0.4122214708f * rgb[0] + 0.5363325363f * rgb[1] + 0.0514459929f * rgb[2];
    float m = 0.2119034982f * rgb[0] + 0.6806995451f * rgb[1] + 0.1073969566f * rgb[2];
    float s = 0.0883024619f * rgb[0] + 0.2817188376f * rgb[1] + 0.6299787005f * rgb[2];
    float l_ = cbrtf(fmaxf(l, 0.0f));
    float m_ = cbrtf(fmaxf(m, 0.0f));
    float s_ = cbrtf(fmaxf(s, 0.0f));
    return (OKLab){
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_
    };
}

static float oklab_delta_e(OKLab x, OKLab y) {
    float dL = x.L - y.L, da = x.a - y.a, db = x.b - y.b;
    return sqrtf(dL * dL + da * da + db * db);
}

static void oklab_to_linear_rgb(OKLab c, float out_rgb[3]) {
    float l_ = c.L + 0.3963377774f * c.a + 0.2158037573f * c.b;
    float m_ = c.L - 0.1055613458f * c.a - 0.0638541728f * c.b;
    float s_ = c.L - 0.0894841775f * c.a - 1.2914855480f * c.b;
    float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    out_rgb[0] = fminf(fmaxf(+4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s, 0.0f), 1.0f);
    out_rgb[1] = fminf(fmaxf(-1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s, 0.0f), 1.0f);
    out_rgb[2] = fminf(fmaxf(-0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s, 0.0f), 1.0f);
}

// ----------------------------------------------------------------------------
// 1b. ZERO-DEPENDENCY BLAKE3-256 (Goal 3: Bit-Exact Determinism & Isomorphism)
// ----------------------------------------------------------------------------

static const uint32_t B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

static const uint8_t B3_PERM[16] = { 2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8 };

#define B3_CHUNK_START  (1u << 0)
#define B3_CHUNK_END    (1u << 1)
#define B3_PARENT       (1u << 2)
#define B3_ROOT         (1u << 3)
#define B3_CHUNK_LEN    1024u
#define B3_BLOCK_LEN    64u

static inline uint32_t b3_rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static inline uint32_t b3_load32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void b3_store32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void b3_g(uint32_t st[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) {
    st[a] = st[a] + st[b] + mx; st[d] = b3_rotr32(st[d] ^ st[a], 16);
    st[c] = st[c] + st[d];      st[b] = b3_rotr32(st[b] ^ st[c], 12);
    st[a] = st[a] + st[b] + my; st[d] = b3_rotr32(st[d] ^ st[a], 8);
    st[c] = st[c] + st[d];      st[b] = b3_rotr32(st[b] ^ st[c], 7);
}

static void b3_round(uint32_t st[16], const uint32_t m[16]) {
    b3_g(st, 0,4, 8,12, m[ 0], m[ 1]); b3_g(st, 1,5, 9,13, m[ 2], m[ 3]);
    b3_g(st, 2,6,10,14, m[ 4], m[ 5]); b3_g(st, 3,7,11,15, m[ 6], m[ 7]);
    b3_g(st, 0,5,10,15, m[ 8], m[ 9]); b3_g(st, 1,6,11,12, m[10], m[11]);
    b3_g(st, 2,7, 8,13, m[12], m[13]); b3_g(st, 3,4, 9,14, m[14], m[15]);
}

static void b3_compress(const uint32_t cv[8], const uint8_t block[64], uint64_t counter,
                        uint32_t block_len, uint32_t flags, uint32_t out[16]) {
    uint32_t m[16], tmp[16];
    for (int i = 0; i < 16; i++) m[i] = b3_load32(block + i * 4);
    uint32_t st[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3],
        (uint32_t)(counter & 0xFFFFFFFFull), (uint32_t)(counter >> 32),
        block_len, flags
    };
    for (int r = 0; r < 7; r++) {
        b3_round(st, m);
        if (r < 6) {
            for (int i = 0; i < 16; i++) tmp[i] = m[B3_PERM[i]];
            memcpy(m, tmp, sizeof(m));
        }
    }
    for (int i = 0; i < 8; i++) {
        out[i]     = st[i] ^ st[i + 8];
        out[i + 8] = st[i + 8] ^ cv[i];
    }
}

static void b3_hash_chunk(const uint8_t* data, size_t len, uint64_t chunk_idx, bool is_root, uint32_t out_cv[8]) {
    uint32_t cv[8];
    memcpy(cv, B3_IV, sizeof(cv));
    if (len == 0) {
        uint8_t zero[64]; memset(zero, 0, sizeof(zero));
        uint32_t out[16];
        b3_compress(cv, zero, chunk_idx, 0, B3_CHUNK_START | B3_CHUNK_END | (is_root ? B3_ROOT : 0u), out);
        memcpy(out_cv, out, 32);
        return;
    }
    size_t pos = 0;
    uint32_t blocks_done = 0;
    while (pos < len) {
        size_t take = len - pos;
        if (take > B3_BLOCK_LEN) take = B3_BLOCK_LEN;
        uint8_t blk[64];
        memset(blk, 0, sizeof(blk));
        memcpy(blk, data + pos, take);
        uint32_t flags = 0;
        if (blocks_done == 0) flags |= B3_CHUNK_START;
        if (pos + take == len) {
            flags |= B3_CHUNK_END;
            if (is_root) flags |= B3_ROOT;
        }
        uint32_t out[16];
        b3_compress(cv, blk, chunk_idx, (uint32_t)take, flags, out);
        memcpy(cv, out, 32);
        pos += take;
        blocks_done++;
    }
    memcpy(out_cv, cv, 32);
}

static void blake3_256(const void* data, size_t len, uint8_t out_hash[32]) {
    const uint8_t* bytes = (const uint8_t*)data;
    if (len <= B3_CHUNK_LEN) {
        uint32_t cv[8];
        b3_hash_chunk(bytes, len, 0, true, cv);
        for (int i = 0; i < 8; i++) b3_store32(out_hash + i * 4, cv[i]);
        return;
    }
    uint32_t stack[64][8];
    uint32_t stack_len = 0;
    uint64_t chunk_idx = 0;
    size_t pos = 0;
    while (pos < len) {
        size_t take = len - pos;
        if (take > B3_CHUNK_LEN) take = B3_CHUNK_LEN;
        bool last_chunk = (pos + take == len);
        uint32_t cv[8];
        b3_hash_chunk(bytes + pos, take, chunk_idx, false, cv);
        pos += take;
        uint64_t total_chunks = chunk_idx + 1;
        while ((total_chunks & 1ull) == 0 && stack_len > 0) {
            uint8_t pblk[64];
            for (int i = 0; i < 8; i++) b3_store32(pblk + i * 4, stack[stack_len - 1][i]);
            for (int i = 0; i < 8; i++) b3_store32(pblk + 32 + i * 4, cv[i]);
            stack_len--;
            uint32_t pout[16];
            bool is_root = last_chunk && (stack_len == 0);
            b3_compress(B3_IV, pblk, 0, B3_BLOCK_LEN, B3_PARENT | (is_root ? B3_ROOT : 0u), pout);
            memcpy(cv, pout, 32);
            total_chunks >>= 1;
        }
        memcpy(stack[stack_len++], cv, 32);
        chunk_idx++;
    }
    while (stack_len > 1) {
        uint8_t pblk[64];
        for (int i = 0; i < 8; i++) b3_store32(pblk + i * 4, stack[stack_len - 2][i]);
        for (int i = 0; i < 8; i++) b3_store32(pblk + 32 + i * 4, stack[stack_len - 1][i]);
        stack_len -= 2;
        uint32_t pout[16];
        bool is_root = (stack_len == 0);
        b3_compress(B3_IV, pblk, 0, B3_BLOCK_LEN, B3_PARENT | (is_root ? B3_ROOT : 0u), pout);
        memcpy(stack[stack_len++], pout, 32);
    }
    for (int i = 0; i < 8; i++) b3_store32(out_hash + i * 4, stack[0][i]);
}

static void bytes_to_hex(const uint8_t* b, size_t n, char* out) {
    static const char* H = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        out[i * 2 + 0] = H[(b[i] >> 4) & 0xFu];
        out[i * 2 + 1] = H[b[i] & 0xFu];
    }
    out[n * 2] = '\0';
}

// ----------------------------------------------------------------------------
// 2. SEMANTIC INTERMEDIATE REPRESENTATION (SemaCharacterIR)
// ----------------------------------------------------------------------------

typedef enum {
    ARCH_MEDIUM_FEMALE = 0,
    ARCH_TALL_FEMALE,
    ARCH_SHORT_FEMALE,
    ARCH_MEDIUM_MALE,
    ARCH_TALL_MALE
} ArchetypeKind;

typedef enum {
    PUPIL_ROUND = 0,
    PUPIL_DIAMOND,
    PUPIL_STAR,
    PUPIL_SLIT
} PupilKind;

typedef enum {
    CUTOUT_DIAMOND = 0,
    CUTOUT_TEARDROP,
    CUTOUT_HEART,
    CUTOUT_KEYHOLE
} CutoutKind;

typedef enum {
    EXPORT_LAYER_ALL = 0,
    EXPORT_LAYER_BALD_BODY,
    EXPORT_LAYER_HAIR_ONLY,
    EXPORT_LAYER_OUTFIT_ONLY
} ExportLayerMode;

typedef enum {
    BACKEND_AUTO = 0,
    BACKEND_AVX2,
    BACKEND_SCALAR,
    BACKEND_VULKAN
} BackendKind;

typedef enum {
    GARMENT_SWEETHEART_BODICE = 1,
    GARMENT_ASYMMETRIC_VEST,
    GARMENT_PLEATED_SKIRT,
    GARMENT_SPLIT_SWALLOWTAIL,
    GARMENT_DRAPED_CAPE,
    GARMENT_FITTED_SHORTS
} GarmentKind;

typedef enum {
    BACKMASS_NONE = 0,
    BACKMASS_BOB_CUT,
    BACKMASS_FLOWING_LAYERED,
    BACKMASS_TWIN_TAILS,
    BACKMASS_HIGH_PONYTAIL
} BackMassStyle;

typedef struct { char name[32]; uint32_t rgb24; } PaletteEntry;

typedef struct {
    uint8_t     layer_idx;
    GarmentKind kind;
    uint32_t    color_hex;
    uint32_t    lining_color_hex;
    bool        has_gold_trim;
    uint32_t    trim_color_hex;
    QLength64   trim_width_q;
    QLength64   base_offset_q;
    QLength64   thickness_q;
    uint8_t     tail_count;
    uint8_t     pleats;
    int8_t      cape_side; // -1 = half_right, +1 = half_left, 0 = full_shoulders
    QUnit16     flare;
    float       target_y_norm;
    bool        has_physics;
    bool        has_cutout;
    CutoutKind  cutout_kind;
    QLength64   cutout_size_q;
    bool        has_brooch;
    uint32_t    brooch_gem_hex;
    uint8_t     neckline_kind; // 0=sweetheart, 1=high_mandarin, 2=off_shoulder, 3=v_plunge, 4=halter
    uint8_t     vest_cut_kind; // 0=cropped_asymmetric, 1=bolero, 2=corset_cinched, 3=tailcoat_front
    uint8_t     brooch_anchor; // 0=waist.back, 1=chest.sternum, 2=waist.hip_l
    uint8_t     fabric_dna;    // 0=none, 1..7 from celestia_dna_pack.cdna
    float       dna_scale;     // UV repeat multiplier (default 1.0f)
} SemaGarmentLayer;

typedef struct {
    char             char_name[64];
    ArchetypeKind    archetype;
    QLength64        height_q;
    QUnit16          bust_scale;
    QUnit16          leg_ratio;

    PaletteEntry     palette[16];
    uint32_t         palette_count;

    // Face (v1.5 AAA: 7-part eye rig + jewel iris gradient + 3D oral box)
    uint32_t         iris_color_hex;
    uint32_t         iris_top_hex;
    uint32_t         pupil_color_hex;
    PupilKind        pupil_kind;
    uint32_t         lash_color_hex;
    bool             eyes_sharp;
    bool             has_oral_box;
    bool             has_fang;
    QUnit16          blush_intensity;
    uint32_t         blush_color_hex;
    uint8_t          eye_dna; // 0=auto, 1=celestial_star, 2=dendro_lotus, 3=electro_diamond, 255=none

    // Hair (StrandField v1.4)
    uint32_t         hair_color_hex;
    uint32_t         hair_shadow_hex;
    QUnit16          cap_volume;
    bool             has_fringe;
    uint8_t          fringe_strands;
    float            fringe_end_y_norm;
    bool             has_sidelocks;
    float            sidelock_end_y_norm;
    bool             has_braid;
    float            braid_end_y_norm;
    bool             has_ribbon;
    uint32_t         ribbon_color_hex;
    bool             has_ahoge;
    QLength64        ahoge_height_q;
    BackMassStyle    back_mass_style;
    float            back_mass_end_y_norm;

    // Outfit layers
    SemaGarmentLayer layers[8];
    uint32_t         layer_count;

    // Limb wear (M4 + v1.1 + v2.1 DNA)
    bool             has_sleeves;
    uint32_t         sleeves_color_hex;
    uint8_t          sleeves_dna;
    bool             has_boots;
    uint32_t         boots_color_hex;
    uint8_t          boots_dna;
    float            boots_height_norm;
    bool             has_stockings;
    uint32_t         stockings_color_hex;
    uint8_t          stockings_dna;
    QLength64        skin_squeeze_q;
    uint8_t          headwear_kind;      // 0=none, 1=archon_tiara, 2=star_hairclip
    uint8_t          neckwear_kind;      // 0=none, 1=silk_choker, 2=alchemist_cravat
    uint32_t         headwear_color_hex;
    uint32_t         headwear_gem_hex;
    uint32_t         neckwear_color_hex;
    uint32_t         neckwear_gem_hex;
} SemaCharacterIR;

static const char* archetype_name(ArchetypeKind a) {
    switch (a) {
        case ARCH_TALL_FEMALE:  return "tall_female";
        case ARCH_SHORT_FEMALE: return "short_female";
        case ARCH_MEDIUM_MALE:  return "medium_male";
        case ARCH_TALL_MALE:    return "tall_male";
        default:                return "medium_female";
    }
}

static ArchetypeKind parse_archetype_kind(const char* s, size_t len) {
    if (len == 11 && memcmp(s, "tall_female", 11) == 0)  return ARCH_TALL_FEMALE;
    if (len == 12 && memcmp(s, "short_female", 12) == 0) return ARCH_SHORT_FEMALE;
    if (len == 11 && memcmp(s, "medium_male", 11) == 0)  return ARCH_MEDIUM_MALE;
    if (len == 9  && memcmp(s, "tall_male", 9) == 0)     return ARCH_TALL_MALE;
    return ARCH_MEDIUM_FEMALE;
}

static bool archetype_is_male(ArchetypeKind a) {
    return a == ARCH_MEDIUM_MALE || a == ARCH_TALL_MALE;
}

static void apply_archetype_defaults(SemaCharacterIR* ir, ArchetypeKind a) {
    ir->archetype = a;
    switch (a) {
        case ARCH_SHORT_FEMALE:
            ir->height_q   = (QLength64)(1.30 * (double)QLEN_ONE_M);
            ir->bust_scale = (QUnit16)(0.25 * 65535.0);
            ir->leg_ratio  = (QUnit16)(0.50 * 65535.0);
            break;
        case ARCH_TALL_FEMALE:
            ir->height_q   = (QLength64)(1.74 * (double)QLEN_ONE_M);
            ir->bust_scale = (QUnit16)(0.74 * 65535.0);
            ir->leg_ratio  = (QUnit16)(0.56 * 65535.0);
            break;
        case ARCH_MEDIUM_MALE:
            ir->height_q   = (QLength64)(1.74 * (double)QLEN_ONE_M);
            ir->bust_scale = (QUnit16)(0.04 * 65535.0);
            ir->leg_ratio  = (QUnit16)(0.53 * 65535.0);
            break;
        case ARCH_TALL_MALE:
            ir->height_q   = (QLength64)(1.86 * (double)QLEN_ONE_M);
            ir->bust_scale = (QUnit16)(0.04 * 65535.0);
            ir->leg_ratio  = (QUnit16)(0.54 * 65535.0);
            break;
        default:
            ir->height_q   = (QLength64)(1.64 * (double)QLEN_ONE_M);
            ir->bust_scale = (QUnit16)(0.70 * 65535.0);
            ir->leg_ratio  = (QUnit16)(0.54 * 65535.0);
            break;
    }
}

static const char* pupil_kind_name(PupilKind pk) {
    switch (pk) {
        case PUPIL_DIAMOND: return "diamond";
        case PUPIL_STAR:    return "star";
        case PUPIL_SLIT:    return "slit";
        default:            return "standard_round";
    }
}

static PupilKind parse_pupil_kind(const char* s, size_t len) {
    if (len == 7 && memcmp(s, "diamond", 7) == 0) return PUPIL_DIAMOND;
    if (len == 4 && memcmp(s, "star", 4) == 0)    return PUPIL_STAR;
    if (len == 4 && memcmp(s, "slit", 4) == 0)    return PUPIL_SLIT;
    return PUPIL_ROUND;
}

static const char* cutout_kind_name(CutoutKind ck) {
    switch (ck) {
        case CUTOUT_TEARDROP: return "teardrop";
        case CUTOUT_HEART:    return "heart_stylized";
        case CUTOUT_KEYHOLE:  return "keyhole";
        default:              return "diamond";
    }
}

static CutoutKind parse_cutout_kind(const char* s, size_t len) {
    if (len == 8  && memcmp(s, "teardrop", 8) == 0)       return CUTOUT_TEARDROP;
    if (len == 14 && memcmp(s, "heart_stylized", 14) == 0) return CUTOUT_HEART;
    if (len == 5  && memcmp(s, "heart", 5) == 0)          return CUTOUT_HEART;
    if (len == 7  && memcmp(s, "keyhole", 7) == 0)        return CUTOUT_KEYHOLE;
    return CUTOUT_DIAMOND;
}

static const char* neckline_name(uint8_t nk) {
    switch (nk) {
        case 1:  return "high_mandarin";
        case 2:  return "off_shoulder";
        case 3:  return "v_plunge";
        case 4:  return "halter";
        default: return "sweetheart";
    }
}

static uint8_t parse_neckline_kind(const char* s, size_t len) {
    if (len == 13 && memcmp(s, "high_mandarin", 13) == 0) return 1;
    if (len == 12 && memcmp(s, "off_shoulder", 12) == 0)  return 2;
    if (len == 8  && memcmp(s, "v_plunge", 8) == 0)       return 3;
    if (len == 6  && memcmp(s, "halter", 6) == 0)         return 4;
    return 0;
}

static const char* vest_cut_name(uint8_t vk) {
    switch (vk) {
        case 1:  return "bolero";
        case 2:  return "corset_cinched";
        case 3:  return "tailcoat_front";
        default: return "cropped_asymmetric";
    }
}

static uint8_t parse_vest_cut_kind(const char* s, size_t len) {
    if (len == 6  && memcmp(s, "bolero", 6) == 0)         return 1;
    if (len == 14 && memcmp(s, "corset_cinched", 14) == 0) return 2;
    if (len == 14 && memcmp(s, "tailcoat_front", 14) == 0) return 3;
    return 0;
}

static const char* brooch_anchor_name(uint8_t ba) {
    switch (ba) {
        case 1:  return "chest.sternum";
        case 2:  return "waist.hip_l";
        default: return "waist.back";
    }
}

static uint8_t parse_brooch_anchor(const char* s, size_t len) {
    if (len == 13 && memcmp(s, "chest.sternum", 13) == 0) return 1;
    if (len == 11 && memcmp(s, "waist.hip_l", 11) == 0)   return 2;
    return 0;
}

static const char* headwear_kind_name(uint8_t hk) {
    switch (hk) {
        case 1:  return "archon_tiara";
        case 2:  return "star_hairclip";
        default: return "none";
    }
}

static uint8_t parse_headwear_kind(const char* s, size_t len) {
    if (len == 12 && memcmp(s, "archon_tiara", 12) == 0)  return 1;
    if (len == 13 && memcmp(s, "star_hairclip", 13) == 0) return 2;
    return 0;
}

static const char* neckwear_kind_name(uint8_t nk) {
    switch (nk) {
        case 1:  return "silk_choker";
        case 2:  return "alchemist_cravat";
        default: return "none";
    }
}

static uint8_t parse_neckwear_kind(const char* s, size_t len) {
    if (len == 11 && memcmp(s, "silk_choker", 11) == 0)      return 1;
    if (len == 16 && memcmp(s, "alchemist_cravat", 16) == 0) return 2;
    return 0;
}

static const char* fabric_dna_name(uint8_t id) {
    switch (id) {
        case 1: return "celestial_brocade";
        case 2: return "inazuma_brocade";
        case 3: return "amphoreus_silk";
        case 4: return "baroque_brocade";
        case 5: return "gothic_lace";
        case 6: return "dendro_botanical";
        case 7: return "hydro_wave_silk";
        default: return "none";
    }
}

static uint8_t parse_fabric_dna_id(const char* s, size_t len) {
    if (len == 17 && memcmp(s, "celestial_brocade", 17) == 0) return 1;
    if (len == 15 && memcmp(s, "inazuma_brocade", 15) == 0)   return 2;
    if (len == 14 && memcmp(s, "amphoreus_silk", 14) == 0)    return 3;
    if (len == 15 && memcmp(s, "baroque_brocade", 15) == 0)   return 4;
    if (len == 11 && memcmp(s, "gothic_lace", 11) == 0)       return 5;
    if (len == 16 && memcmp(s, "dendro_botanical", 16) == 0)  return 6;
    if (len == 15 && memcmp(s, "hydro_wave_silk", 15) == 0)   return 7;
    return 0;
}

static const char* eye_dna_name(uint8_t id) {
    switch (id) {
        case 1: return "celestial_star";
        case 2: return "dendro_lotus";
        case 3: return "electro_diamond";
        case 255: return "none";
        default: return "auto";
    }
}

static uint8_t parse_eye_dna_id(const char* s, size_t len) {
    if (len == 14 && memcmp(s, "celestial_star", 14) == 0)  return 1;
    if (len == 12 && memcmp(s, "dendro_lotus", 12) == 0)    return 2;
    if (len == 15 && memcmp(s, "electro_diamond", 15) == 0) return 3;
    if (len == 4  && memcmp(s, "none", 4) == 0)             return 255;
    return 0;
}

static void sema_init_defaults(SemaCharacterIR* ir) {
    memset(ir, 0, sizeof(*ir));
    snprintf(ir->char_name, sizeof(ir->char_name), "Celestia_Character");
    apply_archetype_defaults(ir, ARCH_MEDIUM_FEMALE);
    ir->height_q              = (QLength64)(1.62 * (double)QLEN_ONE_M);
    ir->iris_color_hex        = 0x2E8B57u;
    ir->iris_top_hex          = 0u;
    ir->pupil_color_hex       = 0x141622u;
    ir->pupil_kind            = PUPIL_ROUND;
    ir->lash_color_hex        = 0x1C1820u;
    ir->has_oral_box          = true;
    ir->blush_intensity       = (QUnit16)(0.28 * 65535.0);
    ir->blush_color_hex       = 0xFF7B6Bu;
    ir->hair_color_hex        = 0xC84B28u;
    ir->hair_shadow_hex       = 0x7A2218u;
    ir->cap_volume            = (QUnit16)(0.35 * 65535.0);
    ir->fringe_strands        = 5;
    ir->fringe_end_y_norm     = 0.915f;
    ir->sidelock_end_y_norm   = 0.81f;
    ir->braid_end_y_norm      = 0.60f;
    ir->ribbon_color_hex      = 0x2E6F40u;
    ir->ahoge_height_q        = QLEN_ONE_CM * 7;
    ir->back_mass_end_y_norm  = 0.56f;
    ir->sleeves_color_hex     = 0xE86A24u;
    ir->boots_color_hex       = 0x3B2720u;
    ir->boots_height_norm     = 0.45f;
    ir->stockings_color_hex   = 0x231F28u;
    ir->skin_squeeze_q        = (QLEN_ONE_MM * 9) / 10;
    ir->headwear_color_hex    = 0xF4C465u;
    ir->headwear_gem_hex      = 0x6CE5FFu;
    ir->neckwear_color_hex    = 0x1A2032u;
    ir->neckwear_gem_hex      = 0x6CE5FFu;
}

static uint32_t sema_lookup_palette(const SemaCharacterIR* ir, const char* name, size_t len, uint32_t fallback) {
    if (len > 8 && memcmp(name, "palette.", 8) == 0) { name += 8; len -= 8; }
    for (uint32_t i = 0; i < ir->palette_count; i++) {
        if (strlen(ir->palette[i].name) == len && memcmp(ir->palette[i].name, name, len) == 0)
            return ir->palette[i].rgb24;
    }
    return fallback;
}

static float resolve_landmark_y(const char* s, size_t len) {
    if (len == 13 && memcmp(s, "eyebrow_level", 13) == 0) return 0.942f;
    if (len == 10 && memcmp(s, "chin_level", 10) == 0)    return 0.868f;
    if (len == 10 && memcmp(s, "collarbone", 10) == 0)    return 0.815f;
    if (len == 9  && memcmp(s, "mid_chest", 9) == 0)      return 0.735f;
    if (len == 13 && memcmp(s, "natural_waist", 13) == 0) return 0.625f;
    if (len == 8  && memcmp(s, "mid_back", 8) == 0)       return 0.650f;
    if (len == 9  && memcmp(s, "hip_level", 9) == 0)      return 0.540f;
    if (len == 9  && memcmp(s, "mid_thigh", 9) == 0)      return 0.420f;
    if (len == 10 && memcmp(s, "knee_level", 10) == 0)    return 0.285f;
    if (len == 11 && memcmp(s, "ankle_level", 11) == 0)   return 0.070f;
    return 0.550f;
}

// ----------------------------------------------------------------------------
// 3. ZERO-COPY LEXER & LL(1) PARSER (.cel -> SemaCharacterIR)
// ----------------------------------------------------------------------------

typedef enum {
    TOK_EOF = 0, TOK_IDENT, TOK_STRING, TOK_HEX, TOK_NUM,
    TOK_LBRACE, TOK_RBRACE, TOK_LPAREN, TOK_RPAREN, TOK_LBRACKET, TOK_RBRACKET, TOK_COLON, TOK_COMMA, TOK_ERR
} TokKind;

typedef struct { TokKind kind; const char* ptr; size_t len; uint32_t line; } Token;

typedef struct {
    const char* src;
    size_t      len, pos;
    uint32_t    line;
    Token       cur;
    bool        err;
    char        err_msg[256];
} Parser;

static bool is_id_ch(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '.';
}

static void lex_next(Parser* p) {
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == ' ' || c == '\t' || c == '\r') { p->pos++; continue; }
        if (c == '\n') { p->line++; p->pos++; continue; }
        if (c == '/' && p->pos + 1 < p->len && p->src[p->pos + 1] == '/') {
            while (p->pos < p->len && p->src[p->pos] != '\n') p->pos++;
            continue;
        }
        break;
    }
    if (p->pos >= p->len) { p->cur = (Token){TOK_EOF, p->src + p->pos, 0, p->line}; return; }
    const char* st = p->src + p->pos;
    uint32_t ln = p->line;
    char c = *st;

    if (c == '{') { p->pos++; p->cur = (Token){TOK_LBRACE, st, 1, ln}; return; }
    if (c == '}') { p->pos++; p->cur = (Token){TOK_RBRACE, st, 1, ln}; return; }
    if (c == '(') { p->pos++; p->cur = (Token){TOK_LPAREN,   st, 1, ln}; return; }
    if (c == ')') { p->pos++; p->cur = (Token){TOK_RPAREN,   st, 1, ln}; return; }
    if (c == '[') { p->pos++; p->cur = (Token){TOK_LBRACKET, st, 1, ln}; return; }
    if (c == ']') { p->pos++; p->cur = (Token){TOK_RBRACKET, st, 1, ln}; return; }
    if (c == ':') { p->pos++; p->cur = (Token){TOK_COLON,  st, 1, ln}; return; }
    if (c == ',') { p->pos++; p->cur = (Token){TOK_COMMA,  st, 1, ln}; return; }

    if (c == '"') {
        p->pos++;
        const char* s0 = p->src + p->pos;
        while (p->pos < p->len && p->src[p->pos] != '"' && p->src[p->pos] != '\n') p->pos++;
        size_t sl = (size_t)((p->src + p->pos) - s0);
        if (p->pos < p->len && p->src[p->pos] == '"') p->pos++;
        p->cur = (Token){TOK_STRING, s0, sl, ln};
        return;
    }
    if (c == '#') {
        p->pos++;
        while (p->pos < p->len && is_id_ch(p->src[p->pos])) p->pos++;
        p->cur = (Token){TOK_HEX, st, (size_t)((p->src + p->pos) - st), ln};
        return;
    }
    if ((c >= '0' && c <= '9') || c == '-') {
        p->pos++;
        while (p->pos < p->len && is_id_ch(p->src[p->pos])) p->pos++;
        p->cur = (Token){TOK_NUM, st, (size_t)((p->src + p->pos) - st), ln};
        return;
    }
    if (is_id_ch(c)) {
        p->pos++;
        while (p->pos < p->len && is_id_ch(p->src[p->pos])) p->pos++;
        p->cur = (Token){TOK_IDENT, st, (size_t)((p->src + p->pos) - st), ln};
        return;
    }
    p->pos++;
    p->cur = (Token){TOK_ERR, st, 1, ln};
}

static void p_fail(Parser* p, const char* msg) {
    if (p->err) return;
    p->err = true;
    snprintf(p->err_msg, sizeof(p->err_msg), "[CEL-ERR L%u] Near '%.*s': %s",
             p->cur.line, (int)(p->cur.len > 24 ? 24 : p->cur.len), p->cur.ptr, msg);
}

static bool t_eq(Token t, const char* s) {
    size_t l = strlen(s);
    return t.kind == TOK_IDENT && t.len == l && memcmp(t.ptr, s, l) == 0;
}

static bool p_expect(Parser* p, TokKind k, const char* msg) {
    if (p->cur.kind != k) { p_fail(p, msg); return false; }
    lex_next(p);
    return true;
}

static uint32_t parse_color_val(Parser* p, const SemaCharacterIR* ir) {
    if (p->cur.kind == TOK_HEX && (p->cur.len == 7 || p->cur.len == 9)) {
        uint32_t rgb = 0;
        for (int i = 1; i <= 6; i++) {
            char c = p->cur.ptr[i];
            uint32_t v = (c >= '0' && c <= '9') ? (uint32_t)(c - '0') :
                         (c >= 'a' && c <= 'f') ? (uint32_t)(c - 'a' + 10) :
                         (c >= 'A' && c <= 'F') ? (uint32_t)(c - 'A' + 10) : 16;
            if (v > 15) { p_fail(p, "Invalid hex digit."); return 0; }
            rgb = (rgb << 4) | v;
        }
        lex_next(p);
        return rgb;
    }
    if (p->cur.kind == TOK_IDENT) {
        uint32_t c = sema_lookup_palette(ir, p->cur.ptr, p->cur.len, 0xCCCCCCu);
        lex_next(p);
        return c;
    }
    p_fail(p, "Expected #RRGGBB or palette.<name>.");
    return 0;
}

static void skip_parens(Parser* p) {
    if (p->cur.kind != TOK_LPAREN) return;
    int depth = 0;
    do {
        if (p->cur.kind == TOK_LPAREN) depth++;
        else if (p->cur.kind == TOK_RPAREN) depth--;
        lex_next(p);
    } while (depth > 0 && p->cur.kind != TOK_EOF);
}

static void skip_braces(Parser* p) {
    if (p->cur.kind != TOK_LBRACE) return;
    int depth = 0;
    do {
        if (p->cur.kind == TOK_LBRACE) depth++;
        else if (p->cur.kind == TOK_RBRACE) depth--;
        lex_next(p);
    } while (depth > 0 && p->cur.kind != TOK_EOF);
}

static uint32_t parse_material_ext(
    Parser* p, const SemaCharacterIR* ir, uint32_t fallback,
    uint32_t* out_lining, uint8_t* out_dna, float* out_dna_scale
) {
    uint32_t col = fallback;
    lex_next(p); // material preset name
    if (p->cur.kind == TOK_LPAREN) {
        lex_next(p);
        while (!p->err && p->cur.kind != TOK_RPAREN && p->cur.kind != TOK_EOF) {
            Token mk = p->cur; lex_next(p); p_expect(p, TOK_COLON, "Expected ':'.");
            if (t_eq(mk, "color")) col = parse_color_val(p, ir);
            else if (t_eq(mk, "lining_color")) {
                uint32_t lc = parse_color_val(p, ir);
                if (out_lining) *out_lining = lc;
            } else if (t_eq(mk, "dna")) {
                uint8_t did = parse_fabric_dna_id(p->cur.ptr, p->cur.len);
                if (out_dna) *out_dna = did;
                lex_next(p);
            } else if (t_eq(mk, "dna_scale")) {
                char nb[32]; size_t nl = p->cur.len < 31 ? p->cur.len : 31;
                memcpy(nb, p->cur.ptr, nl); nb[nl] = '\0';
                float sc = (float)strtod(nb, NULL);
                if (out_dna_scale && sc >= 0.25f && sc <= 8.0f) *out_dna_scale = sc;
                lex_next(p);
            }
            else if (t_eq(mk, "outline")) (void)parse_color_val(p, ir);
            else lex_next(p);
            if (p->cur.kind == TOK_COMMA) lex_next(p);
        }
        p_expect(p, TOK_RPAREN, "Expected ')'.");
    }
    return col;
}

static uint32_t parse_material_color(Parser* p, const SemaCharacterIR* ir, uint32_t fallback, uint32_t* out_lining) {
    return parse_material_ext(p, ir, fallback, out_lining, NULL, NULL);
}

// ----------------------------------------------------------------------------
// 3b. ZERO-COPY CelJSON PARSER ({...} -> SemaCharacterIR)
// ----------------------------------------------------------------------------

typedef struct {
    const char* s;
    size_t      len, pos;
    int         depth;
    bool        err;
    char        err_msg[256];
} JsonP;

static void j_ws(JsonP* j) {
    while (j->pos < j->len) {
        char c = j->s[j->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') j->pos++;
        else break;
    }
}

static void j_fail(JsonP* j, const char* msg) {
    if (j->err) return;
    j->err = true;
    snprintf(j->err_msg, sizeof(j->err_msg), "[CEL-ERR JSON @%zu] %s", j->pos, msg);
}

static bool j_read_str(JsonP* j, char* out, size_t cap) {
    j_ws(j);
    if (j->pos >= j->len || j->s[j->pos] != '"') { j_fail(j, "Expected string."); return false; }
    j->pos++;
    size_t n = 0;
    while (j->pos < j->len && j->s[j->pos] != '"') {
        char c = j->s[j->pos++];
        if (c == '\\' && j->pos < j->len) c = j->s[j->pos++];
        if (n + 1 < cap) out[n++] = c;
    }
    if (j->pos >= j->len) { j_fail(j, "Unterminated string."); return false; }
    j->pos++;
    if (cap > 0) out[n] = '\0';
    return true;
}

static bool j_read_num_str(JsonP* j, char* out, size_t cap, double* out_d) {
    j_ws(j);
    size_t st = j->pos;
    if (j->pos < j->len && (j->s[j->pos] == '-' || j->s[j->pos] == '+')) j->pos++;
    bool any = false;
    while (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') { j->pos++; any = true; }
    if (j->pos < j->len && j->s[j->pos] == '.') {
        j->pos++;
        while (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') { j->pos++; any = true; }
    }
    if (j->pos < j->len && (j->s[j->pos] == 'e' || j->s[j->pos] == 'E')) {
        j->pos++;
        if (j->pos < j->len && (j->s[j->pos] == '-' || j->s[j->pos] == '+')) j->pos++;
        while (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') j->pos++;
    }
    if (!any) { j_fail(j, "Expected number."); return false; }
    size_t n = j->pos - st;
    if (n >= cap) n = cap - 1;
    memcpy(out, j->s + st, n);
    out[n] = '\0';
    if (out_d) *out_d = strtod(out, NULL);
    return true;
}

static bool j_read_bool(JsonP* j, bool* out) {
    j_ws(j);
    if (j->pos + 4 <= j->len && memcmp(j->s + j->pos, "true", 4) == 0) { j->pos += 4; *out = true; return true; }
    if (j->pos + 5 <= j->len && memcmp(j->s + j->pos, "false", 5) == 0) { j->pos += 5; *out = false; return true; }
    j_fail(j, "Expected boolean.");
    return false;
}

static void j_skip_val(JsonP* j) {
    j_ws(j);
    if (j->err || j->pos >= j->len) { j_fail(j, "Unexpected EOF."); return; }
    if (j->depth > 32) { j_fail(j, "JSON nesting too deep."); return; }
    char c = j->s[j->pos];
    if (c == '"') { char tmp[8]; j_read_str(j, tmp, sizeof(tmp)); return; }
    if (c == '{') {
        j->pos++; j->depth++;
        j_ws(j);
        while (!j->err && j->pos < j->len && j->s[j->pos] != '}') {
            char k[8]; j_read_str(j, k, sizeof(k));
            j_ws(j); if (j->pos < j->len && j->s[j->pos] == ':') j->pos++; else { j_fail(j, "Expected ':'."); break; }
            j_skip_val(j);
            j_ws(j); if (j->pos < j->len && j->s[j->pos] == ',') j->pos++;
            else break;
        }
        j_ws(j); if (j->pos < j->len && j->s[j->pos] == '}') j->pos++; else j_fail(j, "Expected '}'.");
        j->depth--; return;
    }
    if (c == '[') {
        j->pos++; j->depth++;
        j_ws(j);
        while (!j->err && j->pos < j->len && j->s[j->pos] != ']') {
            j_skip_val(j);
            j_ws(j); if (j->pos < j->len && j->s[j->pos] == ',') j->pos++;
            else break;
        }
        j_ws(j); if (j->pos < j->len && j->s[j->pos] == ']') j->pos++; else j_fail(j, "Expected ']'.");
        j->depth--; return;
    }
    if (c == 't') { bool b; j_read_bool(j, &b); return; }
    if (c == 'f') { bool b; j_read_bool(j, &b); return; }
    if (c == 'n' && j->pos + 4 <= j->len && memcmp(j->s + j->pos, "null", 4) == 0) { j->pos += 4; return; }
    char nb[64]; j_read_num_str(j, nb, sizeof(nb), NULL);
}

static uint32_t j_parse_color_str(const SemaCharacterIR* ir, const char* s, uint32_t fallback) {
    size_t l = strlen(s);
    if (s[0] == '#' && (l == 7 || l == 9)) {
        uint32_t rgb = 0;
        for (int i = 1; i <= 6; i++) {
            char c = s[i];
            uint32_t v = (c >= '0' && c <= '9') ? (uint32_t)(c - '0') :
                         (c >= 'a' && c <= 'f') ? (uint32_t)(c - 'a' + 10) :
                         (c >= 'A' && c <= 'F') ? (uint32_t)(c - 'A' + 10) : 16;
            if (v > 15) return fallback;
            rgb = (rgb << 4) | v;
        }
        return rgb;
    }
    return sema_lookup_palette(ir, s, l, fallback);
}

static bool j_read_color(JsonP* j, const SemaCharacterIR* ir, uint32_t fallback, uint32_t* out) {
    char buf[64];
    if (!j_read_str(j, buf, sizeof(buf))) return false;
    *out = j_parse_color_str(ir, buf, fallback);
    return true;
}

static bool j_read_length(JsonP* j, QLength64* out) {
    j_ws(j);
    if (j->pos < j->len && j->s[j->pos] == '"') {
        char buf[64];
        if (!j_read_str(j, buf, sizeof(buf))) return false;
        return parse_qlength64(buf, strlen(buf), out);
    }
    char nb[64]; double d = 0.0;
    if (!j_read_num_str(j, nb, sizeof(nb), &d)) return false;
    if (d < 0.0) return false;
    *out = (QLength64)(d * (double)QLEN_ONE_M);
    return true;
}

static bool j_read_unit(JsonP* j, QUnit16* out) {
    char nb[64]; double d = 0.0;
    if (!j_read_num_str(j, nb, sizeof(nb), &d)) return false;
    if (d < 0.0 || d > 1.0) return false;
    *out = (QUnit16)(d * 65535.0 + 0.5);
    return true;
}

static bool j_expect_ch(JsonP* j, char ch) {
    j_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ch) { j->pos++; return true; }
    j_fail(j, ch == ':' ? "Expected ':'." : (ch == '{' ? "Expected '{'." : "Unexpected delimiter."));
    return false;
}

static bool j_obj_begin(JsonP* j) { return j_expect_ch(j, '{'); }
static bool j_obj_next(JsonP* j, char* key, size_t kcap) {
    j_ws(j);
    if (j->err || j->pos >= j->len) return false;
    if (j->s[j->pos] == '}') { j->pos++; return false; }
    if (j->s[j->pos] == ',') { j->pos++; j_ws(j); if (j->pos < j->len && j->s[j->pos] == '}') { j->pos++; return false; } }
    if (!j_read_str(j, key, kcap)) return false;
    if (!j_expect_ch(j, ':')) return false;
    j_ws(j);
    return true;
}

static void j_parse_material_obj_ext(
    JsonP* j, const SemaCharacterIR* ir, uint32_t* col, uint32_t* lining,
    uint8_t* out_dna, float* out_dna_scale
) {
    j_ws(j);
    if (j->pos < j->len && j->s[j->pos] == '"') {
        char buf[64]; j_read_str(j, buf, sizeof(buf));
        if (buf[0] == '#') *col = j_parse_color_str(ir, buf, *col);
        return;
    }
    if (!j_obj_begin(j)) return;
    char k[64];
    while (j_obj_next(j, k, sizeof(k))) {
        if (strcmp(k, "color") == 0) j_read_color(j, ir, *col, col);
        else if (strcmp(k, "lining_color") == 0) {
            uint32_t lc = lining ? *lining : 0x2A1832u;
            j_read_color(j, ir, lc, &lc);
            if (lining) *lining = lc;
        } else if (strcmp(k, "dna") == 0) {
            char v[32]; j_read_str(j, v, sizeof(v));
            if (out_dna) *out_dna = parse_fabric_dna_id(v, strlen(v));
        } else if (strcmp(k, "dna_scale") == 0) {
            char nb[32]; double d = 1.0;
            if (j_read_num_str(j, nb, sizeof(nb), &d) && out_dna_scale && d >= 0.25 && d <= 8.0)
                *out_dna_scale = (float)d;
        } else j_skip_val(j);
    }
}

static void j_parse_material_obj(JsonP* j, const SemaCharacterIR* ir, uint32_t* col, uint32_t* lining) {
    j_parse_material_obj_ext(j, ir, col, lining, NULL, NULL);
}

static bool j_read_f32_val(JsonP* j, float* out) {
    j_ws(j);
    if (j->pos < j->len && j->s[j->pos] == '"') {
        char buf[64];
        if (!j_read_str(j, buf, sizeof(buf))) return false;
        *out = strtof(buf, NULL);
        return true;
    }
    char nb[64]; double d = 0.0;
    if (!j_read_num_str(j, nb, sizeof(nb), &d)) return false;
    *out = (float)d;
    return true;
}

static bool compile_json_to_sema(const char* src, SemaCharacterIR* ir, char* err_out, size_t err_cap) {
    sema_init_defaults(ir);
    JsonP j = { .s = src, .len = strlen(src), .pos = 0, .depth = 0, .err = false };
    QLength64 acc_offset = (QLEN_ONE_MM * 5) / 10;

    if (!j_obj_begin(&j)) goto done;
    char k[64];
    while (j_obj_next(&j, k, sizeof(k))) {
        if (strcmp(k, "character") == 0 || strcmp(k, "name") == 0) {
            memset(ir->char_name, 0, sizeof(ir->char_name));
            j_read_str(&j, ir->char_name, sizeof(ir->char_name));
        } else if (strcmp(k, "archetype") == 0) {
            if (j.s[j.pos] == '"') {
                char arch[64]; j_read_str(&j, arch, sizeof(arch));
                apply_archetype_defaults(ir, parse_archetype_kind(arch, strlen(arch)));
            } else if (j_obj_begin(&j)) {
                bool has_h = false, has_b = false, has_l = false;
                QLength64 hq = 0; QUnit16 bq = 0, lq = 0;
                char ak[64];
                while (j_obj_next(&j, ak, sizeof(ak))) {
                    if (strcmp(ak, "id") == 0) {
                        char arch[64]; j_read_str(&j, arch, sizeof(arch));
                        apply_archetype_defaults(ir, parse_archetype_kind(arch, strlen(arch)));
                    } else if (strcmp(ak, "height") == 0) {
                        if (!j_read_length(&j, &hq)) j_fail(&j, "Invalid height.");
                        else has_h = true;
                    } else if (strcmp(ak, "bust_scale") == 0) {
                        if (!j_read_unit(&j, &bq)) j_fail(&j, "Invalid bust_scale.");
                        else has_b = true;
                    } else if (strcmp(ak, "leg_ratio") == 0) {
                        if (j_read_unit(&j, &lq)) has_l = true;
                    } else j_skip_val(&j);
                }
                if (has_h) ir->height_q = hq;
                if (has_b) ir->bust_scale = bq;
                if (has_l) ir->leg_ratio = lq;
            }
        } else if (strcmp(k, "palette") == 0) {
            if (j_obj_begin(&j)) {
                char pk[64];
                while (j_obj_next(&j, pk, sizeof(pk))) {
                    uint32_t rgb = 0xCCCCCCu;
                    j_read_color(&j, ir, rgb, &rgb);
                    if (ir->palette_count < 16) {
                        PaletteEntry* pe = &ir->palette[ir->palette_count++];
                        memset(pe, 0, sizeof(*pe));
                        snprintf(pe->name, sizeof(pe->name), "%.31s", pk);
                        pe->rgb24 = rgb;
                    }
                }
            }
        } else if (strcmp(k, "face") == 0) {
            if (j_obj_begin(&j)) {
                char fk[64];
                while (j_obj_next(&j, fk, sizeof(fk))) {
                    if (strcmp(fk, "eye_shape") == 0) {
                        char v[64]; j_read_str(&j, v, sizeof(v));
                        ir->eyes_sharp = (strcmp(v, "sharp_upturned") == 0 || strcmp(v, "narrow_fierce") == 0);
                    } else if (strcmp(fk, "iris_primary") == 0) {
                        j_read_color(&j, ir, ir->iris_color_hex, &ir->iris_color_hex);
                    } else if (strcmp(fk, "iris_top") == 0) {
                        j_read_color(&j, ir, ir->iris_top_hex, &ir->iris_top_hex);
                    } else if (strcmp(fk, "blush_intensity") == 0) {
                        (void)j_read_unit(&j, &ir->blush_intensity);
                    } else if (strcmp(fk, "blush_color") == 0) {
                        j_read_color(&j, ir, ir->blush_color_hex, &ir->blush_color_hex);
                    } else if (strcmp(fk, "pupil_style") == 0) {
                        char v[64]; j_read_str(&j, v, sizeof(v));
                        ir->pupil_kind = parse_pupil_kind(v, strlen(v));
                    } else if (strcmp(fk, "eyes") == 0 && j_obj_begin(&j)) {
                        char ek[64];
                        while (j_obj_next(&j, ek, sizeof(ek))) {
                            if (strcmp(ek, "shape") == 0) {
                                char v[64]; j_read_str(&j, v, sizeof(v));
                                ir->eyes_sharp = (strcmp(v, "sharp_upturned") == 0 || strcmp(v, "narrow_fierce") == 0);
                            } else if (strcmp(ek, "iris_gradient") == 0 && j_obj_begin(&j)) {
                                char gk[32];
                                while (j_obj_next(&j, gk, sizeof(gk))) {
                                    uint32_t c = ir->iris_color_hex;
                                    j_read_color(&j, ir, c, &c);
                                    if (strcmp(gk, "top") == 0) ir->iris_top_hex = c;
                                    else if (strcmp(gk, "bottom") == 0) ir->iris_color_hex = c;
                                }
                            } else if (strcmp(ek, "pupil") == 0) {
                                if (j.s[j.pos] == '"') {
                                    char v[64]; j_read_str(&j, v, sizeof(v));
                                    if (v[0] == '#') ir->pupil_color_hex = j_parse_color_str(ir, v, ir->pupil_color_hex);
                                    else ir->pupil_kind = parse_pupil_kind(v, strlen(v));
                                } else if (j_obj_begin(&j)) {
                                    char pk[32];
                                    while (j_obj_next(&j, pk, sizeof(pk))) {
                                        if (strcmp(pk, "style") == 0 || strcmp(pk, "kind") == 0) {
                                            char v[32]; j_read_str(&j, v, sizeof(v));
                                            ir->pupil_kind = parse_pupil_kind(v, strlen(v));
                                        } else if (strcmp(pk, "color") == 0) {
                                            j_read_color(&j, ir, ir->pupil_color_hex, &ir->pupil_color_hex);
                                        } else j_skip_val(&j);
                                    }
                                }
                            } else if (strcmp(ek, "eyelashes") == 0) {
                                if (j.s[j.pos] == '"') j_read_color(&j, ir, ir->lash_color_hex, &ir->lash_color_hex);
                                else j_parse_material_obj(&j, ir, &ir->lash_color_hex, NULL);
                            } else if (strcmp(ek, "dna") == 0) {
                                char v[32]; j_read_str(&j, v, sizeof(v));
                                ir->eye_dna = parse_eye_dna_id(v, strlen(v));
                            } else j_skip_val(&j);
                        }
                    } else if (strcmp(fk, "mouth") == 0 && j_obj_begin(&j)) {
                        char mk[64];
                        while (j_obj_next(&j, mk, sizeof(mk))) {
                            if (strcmp(mk, "cavity") == 0) {
                                if (j.s[j.pos] == 't' || j.s[j.pos] == 'f') j_read_bool(&j, &ir->has_oral_box);
                                else {
                                    char v[64]; j_read_str(&j, v, sizeof(v));
                                    ir->has_oral_box = (strcmp(v, "none") != 0 && v[0] != '\0');
                                }
                            } else if (strcmp(mk, "fang") == 0) {
                                if (j.s[j.pos] == 't' || j.s[j.pos] == 'f') j_read_bool(&j, &ir->has_fang);
                                else {
                                    char v[64]; j_read_str(&j, v, sizeof(v));
                                    ir->has_fang = (strcmp(v, "none") != 0 && v[0] != '\0');
                                }
                            } else j_skip_val(&j);
                        }
                    } else j_skip_val(&j);
                }
            }
        } else if (strcmp(k, "hair") == 0) {
            if (j_obj_begin(&j)) {
                char hk[64];
                while (j_obj_next(&j, hk, sizeof(hk))) {
                    if (strcmp(hk, "color") == 0) j_read_color(&j, ir, ir->hair_color_hex, &ir->hair_color_hex);
                    else if (strcmp(hk, "shadow_tint") == 0) j_read_color(&j, ir, ir->hair_shadow_hex, &ir->hair_shadow_hex);
                    else if (strcmp(hk, "base_cap_volume") == 0) (void)j_read_unit(&j, &ir->cap_volume);
                    else if (strcmp(hk, "base_cap") == 0 && j_obj_begin(&j)) {
                        char bk[32];
                        while (j_obj_next(&j, bk, sizeof(bk))) {
                            if (strcmp(bk, "volume") == 0) (void)j_read_unit(&j, &ir->cap_volume);
                            else j_skip_val(&j);
                        }
                    } else if (strcmp(hk, "fringe") == 0 && j_obj_begin(&j)) {
                        ir->has_fringe = true;
                        char bk[32];
                        while (j_obj_next(&j, bk, sizeof(bk))) {
                            if (strcmp(bk, "strands") == 0) { char nb[32]; double d = 7; j_read_num_str(&j, nb, sizeof(nb), &d); ir->fringe_strands = (uint8_t)d; }
                            else if (strcmp(bk, "length") == 0) { char v[32]; j_read_str(&j, v, sizeof(v)); ir->fringe_end_y_norm = resolve_landmark_y(v, strlen(v)); }
                            else if (strcmp(bk, "end_y_norm") == 0) (void)j_read_f32_val(&j, &ir->fringe_end_y_norm);
                            else j_skip_val(&j);
                        }
                    } else if (strcmp(hk, "side_locks") == 0 && j_obj_begin(&j)) {
                        ir->has_sidelocks = true;
                        char bk[32];
                        while (j_obj_next(&j, bk, sizeof(bk))) {
                            if (strcmp(bk, "length") == 0) { char v[32]; j_read_str(&j, v, sizeof(v)); ir->sidelock_end_y_norm = resolve_landmark_y(v, strlen(v)); }
                            else if (strcmp(bk, "end_y_norm") == 0) (void)j_read_f32_val(&j, &ir->sidelock_end_y_norm);
                            else j_skip_val(&j);
                        }
                    } else if (strcmp(hk, "ahoge") == 0 && j_obj_begin(&j)) {
                        ir->has_ahoge = true;
                        char bk[32];
                        while (j_obj_next(&j, bk, sizeof(bk))) {
                            if (strcmp(bk, "height") == 0) (void)j_read_length(&j, &ir->ahoge_height_q);
                            else j_skip_val(&j);
                        }
                    } else if (strcmp(hk, "back_mass") == 0 && j_obj_begin(&j)) {
                        ir->back_mass_style = BACKMASS_FLOWING_LAYERED;
                        char bk[32];
                        while (j_obj_next(&j, bk, sizeof(bk))) {
                            if (strcmp(bk, "style") == 0) {
                                char v[32]; j_read_str(&j, v, sizeof(v));
                                if (strcmp(v, "bob_cut") == 0) ir->back_mass_style = BACKMASS_BOB_CUT;
                                else if (strcmp(v, "twin_tails") == 0) ir->back_mass_style = BACKMASS_TWIN_TAILS;
                                else if (strcmp(v, "high_ponytail") == 0) ir->back_mass_style = BACKMASS_HIGH_PONYTAIL;
                                else if (strcmp(v, "none") == 0) ir->back_mass_style = BACKMASS_NONE;
                                else ir->back_mass_style = BACKMASS_FLOWING_LAYERED;
                            } else if (strcmp(bk, "length") == 0) {
                                char v[32]; j_read_str(&j, v, sizeof(v)); ir->back_mass_end_y_norm = resolve_landmark_y(v, strlen(v));
                            } else if (strcmp(bk, "end_y_norm") == 0) (void)j_read_f32_val(&j, &ir->back_mass_end_y_norm);
                            else j_skip_val(&j);
                        }
                    } else if (strcmp(hk, "braid") == 0 && j_obj_begin(&j)) {
                        ir->has_braid = true;
                        char bk[32];
                        while (j_obj_next(&j, bk, sizeof(bk))) {
                            if (strcmp(bk, "length") == 0) { char v[32]; j_read_str(&j, v, sizeof(v)); ir->braid_end_y_norm = resolve_landmark_y(v, strlen(v)); }
                            else if (strcmp(bk, "end_y_norm") == 0) (void)j_read_f32_val(&j, &ir->braid_end_y_norm);
                            else if (strcmp(bk, "accessory_at") == 0 && j_obj_begin(&j)) {
                                ir->has_ribbon = true;
                                char ak[32];
                                while (j_obj_next(&j, ak, sizeof(ak))) {
                                    if (strcmp(ak, "color") == 0) j_read_color(&j, ir, ir->ribbon_color_hex, &ir->ribbon_color_hex);
                                    else j_skip_val(&j);
                                }
                            } else j_skip_val(&j);
                        }
                    } else if (strcmp(hk, "ribbon_color") == 0) {
                        j_read_color(&j, ir, ir->ribbon_color_hex, &ir->ribbon_color_hex);
                    } else if (strcmp(hk, "ahoge_height") == 0) {
                        (void)j_read_length(&j, &ir->ahoge_height_q);
                    } else if (strcmp(hk, "fringe_strands") == 0) {
                        char nb[32]; double d = 5; j_read_num_str(&j, nb, sizeof(nb), &d); ir->fringe_strands = (uint8_t)d;
                    } else if (strcmp(hk, "fringe_end_y_norm") == 0) {
                        (void)j_read_f32_val(&j, &ir->fringe_end_y_norm);
                    } else if (strcmp(hk, "sidelock_end_y_norm") == 0) {
                        (void)j_read_f32_val(&j, &ir->sidelock_end_y_norm);
                    } else if (strcmp(hk, "braid_end_y_norm") == 0) {
                        (void)j_read_f32_val(&j, &ir->braid_end_y_norm);
                    } else if (strcmp(hk, "back_mass_end_y_norm") == 0) {
                        (void)j_read_f32_val(&j, &ir->back_mass_end_y_norm);
                    } else if (strcmp(hk, "headwear") == 0 && j_obj_begin(&j)) {
                        char ak[32];
                        while (j_obj_next(&j, ak, sizeof(ak))) {
                            if (strcmp(ak, "type") == 0) { char v[32]; j_read_str(&j, v, sizeof(v)); ir->headwear_kind = parse_headwear_kind(v, strlen(v)); }
                            else if (strcmp(ak, "color") == 0) j_read_color(&j, ir, ir->headwear_color_hex, &ir->headwear_color_hex);
                            else if (strcmp(ak, "gem_color") == 0) j_read_color(&j, ir, ir->headwear_gem_hex, &ir->headwear_gem_hex);
                            else j_skip_val(&j);
                        }
                    } else j_skip_val(&j);
                }
            }
        } else if (strcmp(k, "outfit") == 0) {
            if (j_obj_begin(&j)) {
                char ok[64];
                while (j_obj_next(&j, ok, sizeof(ok))) {
                    if (strcmp(ok, "layers") == 0 && j.s[j.pos] == '[') {
                        j.pos++;
                        j_ws(&j);
                        while (!j.err && j.pos < j.len && j.s[j.pos] != ']') {
                            if (j.s[j.pos] == ',') { j.pos++; j_ws(&j); continue; }
                            if (ir->layer_count >= 8) { j_skip_val(&j); continue; }
                            if (!j_obj_begin(&j)) break;
                            SemaGarmentLayer* gl = &ir->layers[ir->layer_count++];
                            memset(gl, 0, sizeof(*gl));
                            gl->layer_idx        = (uint8_t)ir->layer_count;
                            gl->kind             = GARMENT_SWEETHEART_BODICE;
                            gl->color_hex        = 0xFAF3E8u;
                            gl->lining_color_hex = 0x2A1832u;
                            gl->base_offset_q    = acc_offset;
                            gl->thickness_q      = (QLEN_ONE_MM * 14) / 10;
                            gl->tail_count       = 2;
                            gl->pleats           = 18;
                            gl->flare            = (QUnit16)(0.55 * 65535.0);
                            gl->target_y_norm    = 0.285f;
                            gl->fabric_dna       = 0;
                            gl->dna_scale        = 1.0f;
                            bool custom_off = false;
                            char lk[64];
                            while (j_obj_next(&j, lk, sizeof(lk))) {
                                if (strcmp(lk, "index") == 0) { char nb[16]; double d = gl->layer_idx; j_read_num_str(&j, nb, sizeof(nb), &d); gl->layer_idx = (uint8_t)d; }
                                else if (strcmp(lk, "type") == 0) {
                                    char v[64]; j_read_str(&j, v, sizeof(v));
                                    if (strcmp(v, "wrap_bodice") == 0) gl->kind = GARMENT_SWEETHEART_BODICE;
                                    else if (strcmp(v, "structured_vest") == 0) gl->kind = GARMENT_ASYMMETRIC_VEST;
                                    else if (strcmp(v, "pleated_skirt") == 0) gl->kind = GARMENT_PLEATED_SKIRT;
                                    else if (strcmp(v, "split_swallowtail") == 0) gl->kind = GARMENT_SPLIT_SWALLOWTAIL;
                                    else if (strcmp(v, "draped_cape") == 0) gl->kind = GARMENT_DRAPED_CAPE;
                                    else if (strcmp(v, "fitted_shorts") == 0) gl->kind = GARMENT_FITTED_SHORTS;
                                } else if (strcmp(lk, "color") == 0) j_read_color(&j, ir, gl->color_hex, &gl->color_hex);
                                else if (strcmp(lk, "lining_color") == 0) j_read_color(&j, ir, gl->lining_color_hex, &gl->lining_color_hex);
                                else if (strcmp(lk, "material") == 0) j_parse_material_obj_ext(&j, ir, &gl->color_hex, &gl->lining_color_hex, &gl->fabric_dna, &gl->dna_scale);
                                else if (strcmp(lk, "fabric_dna") == 0 || strcmp(lk, "dna") == 0) { char v[32]; j_read_str(&j, v, sizeof(v)); gl->fabric_dna = parse_fabric_dna_id(v, strlen(v)); }
                                else if (strcmp(lk, "dna_scale") == 0) { (void)j_read_f32_val(&j, &gl->dna_scale); if (gl->dna_scale < 0.25f) gl->dna_scale = 0.25f; if (gl->dna_scale > 8.0f) gl->dna_scale = 8.0f; }
                                else if (strcmp(lk, "base_offset") == 0) { (void)j_read_length(&j, &gl->base_offset_q); custom_off = true; }
                                else if (strcmp(lk, "thickness") == 0) (void)j_read_length(&j, &gl->thickness_q);
                                else if (strcmp(lk, "length") == 0) { char v[32]; j_read_str(&j, v, sizeof(v)); gl->target_y_norm = resolve_landmark_y(v, strlen(v)); }
                                else if (strcmp(lk, "target_y_norm") == 0) (void)j_read_f32_val(&j, &gl->target_y_norm);
                                else if (strcmp(lk, "flare") == 0) (void)j_read_unit(&j, &gl->flare);
                                else if (strcmp(lk, "count") == 0 || strcmp(lk, "tail_count") == 0) { char nb[16]; double d = 2; j_read_num_str(&j, nb, sizeof(nb), &d); gl->tail_count = (uint8_t)d; }
                                else if (strcmp(lk, "pleats") == 0) { char nb[16]; double d = 18; j_read_num_str(&j, nb, sizeof(nb), &d); gl->pleats = (uint8_t)d; }
                                else if (strcmp(lk, "coverage") == 0) {
                                    char v[32]; j_read_str(&j, v, sizeof(v));
                                    gl->cape_side = (strcmp(v, "half_left") == 0) ? 1 : (strcmp(v, "half_right") == 0 ? -1 : 0);
                                } else if (strcmp(lk, "physics") == 0) {
                                    if (j.s[j.pos] == 't' || j.s[j.pos] == 'f') j_read_bool(&j, &gl->has_physics);
                                    else { gl->has_physics = true; j_skip_val(&j); }
                                } else if (strcmp(lk, "trim") == 0 && j_obj_begin(&j)) {
                                    gl->has_gold_trim = true; gl->trim_color_hex = 0xF4C465u; gl->trim_width_q = QLEN_ONE_MM * 8;
                                    char tk[32];
                                    while (j_obj_next(&j, tk, sizeof(tk))) {
                                        if (strcmp(tk, "color") == 0) j_read_color(&j, ir, gl->trim_color_hex, &gl->trim_color_hex);
                                        else if (strcmp(tk, "width") == 0) (void)j_read_length(&j, &gl->trim_width_q);
                                        else j_skip_val(&j);
                                    }
                                } else if (strcmp(lk, "cutout") == 0 && j_obj_begin(&j)) {
                                    gl->has_cutout = true; gl->cutout_kind = CUTOUT_DIAMOND; gl->cutout_size_q = QLEN_ONE_CM * 5;
                                    char ck[32];
                                    while (j_obj_next(&j, ck, sizeof(ck))) {
                                        if (strcmp(ck, "shape") == 0) {
                                            char v[32]; j_read_str(&j, v, sizeof(v));
                                            gl->cutout_kind = parse_cutout_kind(v, strlen(v));
                                        } else if (strcmp(ck, "size") == 0) (void)j_read_length(&j, &gl->cutout_size_q);
                                        else j_skip_val(&j);
                                    }
                                } else if (strcmp(lk, "ornament_at") == 0 && j_obj_begin(&j)) {
                                    gl->has_brooch = true; gl->brooch_gem_hex = 0x4DFF91u;
                                    char mk[32];
                                    while (j_obj_next(&j, mk, sizeof(mk))) {
                                        if (strcmp(mk, "gem_color") == 0 || strcmp(mk, "color") == 0)
                                            j_read_color(&j, ir, gl->brooch_gem_hex, &gl->brooch_gem_hex);
                                        else if (strcmp(mk, "anchor") == 0 || strcmp(mk, "brooch_anchor") == 0) {
                                            char v[32]; j_read_str(&j, v, sizeof(v));
                                            gl->brooch_anchor = parse_brooch_anchor(v, strlen(v));
                                        } else j_skip_val(&j);
                                    }
                                } else if (strcmp(lk, "neckline") == 0) {
                                    char v[32]; j_read_str(&j, v, sizeof(v));
                                    gl->neckline_kind = parse_neckline_kind(v, strlen(v));
                                } else if (strcmp(lk, "vest_cut") == 0) {
                                    char v[32]; j_read_str(&j, v, sizeof(v));
                                    gl->vest_cut_kind = parse_vest_cut_kind(v, strlen(v));
                                } else if (strcmp(lk, "brooch_anchor") == 0) {
                                    char v[32]; j_read_str(&j, v, sizeof(v));
                                    gl->brooch_anchor = parse_brooch_anchor(v, strlen(v));
                                } else j_skip_val(&j);
                            }
                            if (!custom_off && gl->kind != GARMENT_SPLIT_SWALLOWTAIL && gl->kind != GARMENT_DRAPED_CAPE) {
                                acc_offset += gl->thickness_q + (QLEN_ONE_MM * 4) / 10;
                            }
                            j_ws(&j);
                        }
                        if (j.pos < j.len && j.s[j.pos] == ']') j.pos++;
                    } else if (strcmp(ok, "sleeves") == 0 && j_obj_begin(&j)) {
                        ir->has_sleeves = true;
                        char sk[32];
                        while (j_obj_next(&j, sk, sizeof(sk))) {
                            if (strcmp(sk, "color") == 0) j_read_color(&j, ir, ir->sleeves_color_hex, &ir->sleeves_color_hex);
                            else if (strcmp(sk, "material") == 0) j_parse_material_obj_ext(&j, ir, &ir->sleeves_color_hex, NULL, &ir->sleeves_dna, NULL);
                            else if (strcmp(sk, "dna") == 0) { char v[32]; j_read_str(&j, v, sizeof(v)); ir->sleeves_dna = parse_fabric_dna_id(v, strlen(v)); }
                            else j_skip_val(&j);
                        }
                    } else if (strcmp(ok, "legwear") == 0 && j_obj_begin(&j)) {
                        ir->has_stockings = true;
                        char sk[32];
                        while (j_obj_next(&j, sk, sizeof(sk))) {
                            if (strcmp(sk, "color") == 0) j_read_color(&j, ir, ir->stockings_color_hex, &ir->stockings_color_hex);
                            else if (strcmp(sk, "material") == 0) j_parse_material_obj_ext(&j, ir, &ir->stockings_color_hex, NULL, &ir->stockings_dna, NULL);
                            else if (strcmp(sk, "dna") == 0) { char v[32]; j_read_str(&j, v, sizeof(v)); ir->stockings_dna = parse_fabric_dna_id(v, strlen(v)); }
                            else if (strcmp(sk, "skin_squeeze") == 0) (void)j_read_length(&j, &ir->skin_squeeze_q);
                            else j_skip_val(&j);
                        }
                    } else if (strcmp(ok, "footwear") == 0 && j_obj_begin(&j)) {
                        ir->has_boots = true;
                        char sk[32];
                        while (j_obj_next(&j, sk, sizeof(sk))) {
                            if (strcmp(sk, "color") == 0) j_read_color(&j, ir, ir->boots_color_hex, &ir->boots_color_hex);
                            else if (strcmp(sk, "material") == 0) j_parse_material_obj_ext(&j, ir, &ir->boots_color_hex, NULL, &ir->boots_dna, NULL);
                            else if (strcmp(sk, "dna") == 0) { char v[32]; j_read_str(&j, v, sizeof(v)); ir->boots_dna = parse_fabric_dna_id(v, strlen(v)); }
                            else if (strcmp(sk, "height_norm") == 0) (void)j_read_f32_val(&j, &ir->boots_height_norm);
                            else j_skip_val(&j);
                        }
                    } else if (strcmp(ok, "sleeves_color") == 0) {
                        j_read_color(&j, ir, ir->sleeves_color_hex, &ir->sleeves_color_hex);
                    } else if (strcmp(ok, "stockings_color") == 0) {
                        j_read_color(&j, ir, ir->stockings_color_hex, &ir->stockings_color_hex);
                    } else if (strcmp(ok, "skin_squeeze") == 0) {
                        (void)j_read_length(&j, &ir->skin_squeeze_q);
                    } else if (strcmp(ok, "boots_color") == 0) {
                        j_read_color(&j, ir, ir->boots_color_hex, &ir->boots_color_hex);
                    } else if (strcmp(ok, "boots_height_norm") == 0) {
                        (void)j_read_f32_val(&j, &ir->boots_height_norm);
                    } else if (strcmp(ok, "neckwear") == 0 && j_obj_begin(&j)) {
                        char ak[32];
                        while (j_obj_next(&j, ak, sizeof(ak))) {
                            if (strcmp(ak, "type") == 0) { char v[32]; j_read_str(&j, v, sizeof(v)); ir->neckwear_kind = parse_neckwear_kind(v, strlen(v)); }
                            else if (strcmp(ak, "color") == 0) j_read_color(&j, ir, ir->neckwear_color_hex, &ir->neckwear_color_hex);
                            else if (strcmp(ak, "gem_color") == 0) j_read_color(&j, ir, ir->neckwear_gem_hex, &ir->neckwear_gem_hex);
                            else j_skip_val(&j);
                        }
                    } else j_skip_val(&j);
                }
            }
        } else {
            j_skip_val(&j);
        }
    }
done:
    if (j.err) { snprintf(err_out, err_cap, "%s", j.err_msg); return false; }
    return true;
}

static bool emit_canonical_cel_json(const SemaCharacterIR* ir, const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    static const char* GK[] = { "", "wrap_bodice", "structured_vest", "pleated_skirt", "split_swallowtail", "draped_cape", "fitted_shorts" };
    static const char* BM[] = { "none", "bob_cut", "flowing_layered", "twin_tails", "high_ponytail" };

    fprintf(f, "{\n  \"character\": \"%s\",\n", ir->char_name);
    fprintf(f, "  \"archetype\": {\"id\": \"%s\", \"height\": \"%.10fm\", \"bust_scale\": %.6f, \"leg_ratio\": %.6f},\n",
            archetype_name(ir->archetype),
            (double)ir->height_q / (double)QLEN_ONE_M,
            (double)ir->bust_scale / 65535.0,
            (double)ir->leg_ratio / 65535.0);
    fprintf(f, "  \"palette\": {");
    for (uint32_t i = 0; i < ir->palette_count; i++) {
        fprintf(f, "%s\"%s\": \"#%06X\"", i ? ", " : "", ir->palette[i].name, ir->palette[i].rgb24 & 0xFFFFFFu);
    }
    fprintf(f, "},\n");
    fprintf(f, "  \"face\": {\n");
    fprintf(f, "    \"eye_shape\": \"%s\",\n", ir->eyes_sharp ? "sharp_upturned" : "round_innocent");
    fprintf(f, "    \"iris_primary\": \"#%06X\",\n", ir->iris_color_hex & 0xFFFFFFu);
    fprintf(f, "    \"iris_top\": \"#%06X\",\n", ir->iris_top_hex & 0xFFFFFFu);
    fprintf(f, "    \"blush_intensity\": %.6f,\n", (double)ir->blush_intensity / 65535.0);
    fprintf(f, "    \"blush_color\": \"#%06X\",\n", ir->blush_color_hex & 0xFFFFFFu);
    fprintf(f, "    \"eyes\": {\"pupil\": {\"style\": \"%s\", \"color\": \"#%06X\"}, \"eyelashes\": \"#%06X\", \"dna\": \"%s\"},\n",
            pupil_kind_name(ir->pupil_kind), ir->pupil_color_hex & 0xFFFFFFu, ir->lash_color_hex & 0xFFFFFFu, eye_dna_name(ir->eye_dna));
    fprintf(f, "    \"mouth\": {\"cavity\": %s, \"fang\": %s}\n",
            ir->has_oral_box ? "true" : "false", ir->has_fang ? "true" : "false");
    fprintf(f, "  },\n");
    fprintf(f, "  \"hair\": {\n");
    fprintf(f, "    \"color\": \"#%06X\", \"shadow_tint\": \"#%06X\", \"base_cap_volume\": %.6f,\n",
            ir->hair_color_hex & 0xFFFFFFu, ir->hair_shadow_hex & 0xFFFFFFu, (double)ir->cap_volume / 65535.0);
    fprintf(f, "    \"ribbon_color\": \"#%06X\", \"ahoge_height\": \"%.10fm\",\n",
            ir->ribbon_color_hex & 0xFFFFFFu, (double)ir->ahoge_height_q / (double)QLEN_ONE_M);
    fprintf(f, "    \"fringe_strands\": %u, \"fringe_end_y_norm\": %.9g, \"sidelock_end_y_norm\": %.9g, \"braid_end_y_norm\": %.9g, \"back_mass_end_y_norm\": %.9g",
            (unsigned)ir->fringe_strands, (double)ir->fringe_end_y_norm, (double)ir->sidelock_end_y_norm,
            (double)ir->braid_end_y_norm, (double)ir->back_mass_end_y_norm);
    fprintf(f, ", \"headwear\": {\"type\": \"%s\", \"color\": \"#%06X\", \"gem_color\": \"#%06X\"}",
            headwear_kind_name(ir->headwear_kind), ir->headwear_color_hex & 0xFFFFFFu, ir->headwear_gem_hex & 0xFFFFFFu);
    if (ir->has_fringe) fprintf(f, ", \"fringe\": {\"strands\": %u, \"end_y_norm\": %.9g}", (unsigned)ir->fringe_strands, (double)ir->fringe_end_y_norm);
    if (ir->has_sidelocks) fprintf(f, ", \"side_locks\": {\"end_y_norm\": %.9g}", (double)ir->sidelock_end_y_norm);
    if (ir->has_ahoge) fprintf(f, ", \"ahoge\": {\"height\": \"%.10fm\"}", (double)ir->ahoge_height_q / (double)QLEN_ONE_M);
    if (ir->has_braid) {
        if (ir->has_ribbon)
            fprintf(f, ", \"braid\": {\"end_y_norm\": %.9g, \"accessory_at\": {\"color\": \"#%06X\"}}",
                    (double)ir->braid_end_y_norm, ir->ribbon_color_hex & 0xFFFFFFu);
        else
            fprintf(f, ", \"braid\": {\"end_y_norm\": %.9g}", (double)ir->braid_end_y_norm);
    }
    if (ir->back_mass_style != BACKMASS_NONE) {
        fprintf(f, ", \"back_mass\": {\"style\": \"%s\", \"end_y_norm\": %.9g}", BM[ir->back_mass_style], (double)ir->back_mass_end_y_norm);
    }
    fprintf(f, "\n  },\n");
    fprintf(f, "  \"outfit\": {\n    \"layers\": [\n");
    for (uint32_t i = 0; i < ir->layer_count; i++) {
        const SemaGarmentLayer* gl = &ir->layers[i];
        const char* cov = (gl->cape_side > 0) ? "half_left" : (gl->cape_side < 0 ? "half_right" : "full");
        fprintf(f, "      {\"index\": %u, \"type\": \"%s\", \"color\": \"#%06X\", \"lining_color\": \"#%06X\", "
                   "\"base_offset\": \"%.10fm\", \"thickness\": \"%.10fm\", \"count\": %u, \"pleats\": %u, "
                   "\"coverage\": \"%s\", \"flare\": %.6f, \"target_y_norm\": %.9g, \"physics\": %s, "
                   "\"neckline\": \"%s\", \"vest_cut\": \"%s\", \"brooch_anchor\": \"%s\", "
                   "\"fabric_dna\": \"%s\", \"dna_scale\": %.6f",
                (unsigned)gl->layer_idx, GK[gl->kind],
                gl->color_hex & 0xFFFFFFu, gl->lining_color_hex & 0xFFFFFFu,
                (double)gl->base_offset_q / (double)QLEN_ONE_M,
                (double)gl->thickness_q / (double)QLEN_ONE_M,
                (unsigned)gl->tail_count, (unsigned)gl->pleats,
                cov, (double)gl->flare / 65535.0, (double)gl->target_y_norm,
                gl->has_physics ? "true" : "false",
                neckline_name(gl->neckline_kind), vest_cut_name(gl->vest_cut_kind), brooch_anchor_name(gl->brooch_anchor),
                fabric_dna_name(gl->fabric_dna), (double)(gl->dna_scale > 0.0f ? gl->dna_scale : 1.0f));
        if (gl->has_gold_trim)
            fprintf(f, ", \"trim\": {\"color\": \"#%06X\", \"width\": \"%.10fm\"}", gl->trim_color_hex & 0xFFFFFFu, (double)gl->trim_width_q / (double)QLEN_ONE_M);
        if (gl->has_cutout)
            fprintf(f, ", \"cutout\": {\"shape\": \"%s\", \"size\": \"%.10fm\"}", cutout_kind_name(gl->cutout_kind), (double)gl->cutout_size_q / (double)QLEN_ONE_M);
        if (gl->has_brooch)
            fprintf(f, ", \"ornament_at\": {\"anchor\": \"%s\", \"gem_color\": \"#%06X\"}", brooch_anchor_name(gl->brooch_anchor), gl->brooch_gem_hex & 0xFFFFFFu);
        fprintf(f, "}%s\n", (i + 1 < ir->layer_count) ? "," : "");
    }
    fprintf(f, "    ],\n");
    fprintf(f, "    \"neckwear\": {\"type\": \"%s\", \"color\": \"#%06X\", \"gem_color\": \"#%06X\"},\n",
            neckwear_kind_name(ir->neckwear_kind), ir->neckwear_color_hex & 0xFFFFFFu, ir->neckwear_gem_hex & 0xFFFFFFu);
    fprintf(f, "    \"sleeves_color\": \"#%06X\", \"stockings_color\": \"#%06X\", \"skin_squeeze\": \"%.10fm\", \"boots_color\": \"#%06X\", \"boots_height_norm\": %.9g",
            ir->sleeves_color_hex & 0xFFFFFFu, ir->stockings_color_hex & 0xFFFFFFu,
            (double)ir->skin_squeeze_q / (double)QLEN_ONE_M,
            ir->boots_color_hex & 0xFFFFFFu, (double)ir->boots_height_norm);
    if (ir->has_sleeves) fprintf(f, ", \"sleeves\": {\"color\": \"#%06X\", \"dna\": \"%s\"}", ir->sleeves_color_hex & 0xFFFFFFu, fabric_dna_name(ir->sleeves_dna));
    if (ir->has_stockings) fprintf(f, ", \"legwear\": {\"color\": \"#%06X\", \"skin_squeeze\": \"%.10fm\", \"dna\": \"%s\"}", ir->stockings_color_hex & 0xFFFFFFu, (double)ir->skin_squeeze_q / (double)QLEN_ONE_M, fabric_dna_name(ir->stockings_dna));
    if (ir->has_boots) fprintf(f, ", \"footwear\": {\"color\": \"#%06X\", \"height_norm\": %.9g, \"dna\": \"%s\"}", ir->boots_color_hex & 0xFFFFFFu, (double)ir->boots_height_norm, fabric_dna_name(ir->boots_dna));
    fprintf(f, "\n  }\n}\n");
    fclose(f);
    return true;
}

static bool compile_cel_to_sema(const char* src, SemaCharacterIR* ir, char* err_out, size_t err_cap) {
    const char* lead = src;
    while (*lead == ' ' || *lead == '\t' || *lead == '\r' || *lead == '\n') lead++;
    if (*lead == '{') return compile_json_to_sema(lead, ir, err_out, err_cap);

    sema_init_defaults(ir);
    Parser p = { .src = src, .len = strlen(src), .pos = 0, .line = 1, .err = false };
    lex_next(&p);

    if (!t_eq(p.cur, "character")) { p_fail(&p, "Expected 'character'."); goto done; }
    lex_next(&p);
    if (p.cur.kind != TOK_STRING) { p_fail(&p, "Expected character name string."); goto done; }
    snprintf(ir->char_name, sizeof(ir->char_name), "%.*s", (int)(p.cur.len < 63 ? p.cur.len : 63), p.cur.ptr);
    lex_next(&p);
    if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) goto done;

    uint8_t last_layer = 0;
    QLength64 acc_offset = (QLEN_ONE_MM * 5) / 10;

    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
        if (t_eq(p.cur, "archetype")) {
            lex_next(&p);
            p_expect(&p, TOK_COLON, "Expected ':'.");
            if (p.cur.kind == TOK_IDENT) {
                apply_archetype_defaults(ir, parse_archetype_kind(p.cur.ptr, p.cur.len));
            }
            lex_next(&p);
            if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) break;
            while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                Token k = p.cur; lex_next(&p);
                p_expect(&p, TOK_COLON, "Expected ':'.");
                if (t_eq(k, "height")) {
                    if (!parse_qlength64(p.cur.ptr, p.cur.len, &ir->height_q))
                        p_fail(&p, "Invalid height (use e.g. 1.62m).");
                } else if (t_eq(k, "bust_scale")) {
                    if (!parse_qunit16(p.cur.ptr, p.cur.len, &ir->bust_scale))
                        p_fail(&p, "bust_scale must be in [0.0..1.0].");
                } else if (t_eq(k, "leg_ratio")) {
                    parse_qunit16(p.cur.ptr, p.cur.len, &ir->leg_ratio);
                }
                lex_next(&p);
            }
            p_expect(&p, TOK_RBRACE, "Expected '}'.");
        } else if (t_eq(p.cur, "palette")) {
            lex_next(&p);
            if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) break;
            while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                Token cname = p.cur; lex_next(&p);
                p_expect(&p, TOK_COLON, "Expected ':'.");
                uint32_t rgb = parse_color_val(&p, ir);
                if (ir->palette_count < 16) {
                    PaletteEntry* pe = &ir->palette[ir->palette_count++];
                    snprintf(pe->name, sizeof(pe->name), "%.*s", (int)(cname.len < 31 ? cname.len : 31), cname.ptr);
                    pe->rgb24 = rgb;
                }
            }
            p_expect(&p, TOK_RBRACE, "Expected '}'.");
        } else if (t_eq(p.cur, "face")) {
            lex_next(&p);
            if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) break;
            while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                Token fk = p.cur; lex_next(&p);
                if (t_eq(fk, "eyes")) {
                    if (!p_expect(&p, TOK_LBRACE, "Expected '{' after eyes.")) break;
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token ek = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(ek, "shape")) {
                            ir->eyes_sharp = t_eq(p.cur, "sharp_upturned") || t_eq(p.cur, "narrow_fierce");
                            lex_next(&p);
                        } else if (t_eq(ek, "iris_gradient")) {
                            if (p.cur.kind == TOK_LPAREN) {
                                lex_next(&p);
                                while (!p.err && p.cur.kind != TOK_RPAREN && p.cur.kind != TOK_EOF) {
                                    Token gk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                                    uint32_t col = parse_color_val(&p, ir);
                                    if (t_eq(gk, "top")) ir->iris_top_hex = col;
                                    else if (t_eq(gk, "bottom")) ir->iris_color_hex = col;
                                    if (p.cur.kind == TOK_COMMA) lex_next(&p);
                                }
                                p_expect(&p, TOK_RPAREN, "Expected ')'.");
                            }
                        } else if (t_eq(ek, "pupil")) {
                            if (p.cur.kind == TOK_IDENT) {
                                ir->pupil_kind = parse_pupil_kind(p.cur.ptr, p.cur.len);
                            }
                            ir->pupil_color_hex = parse_material_color(&p, ir, ir->pupil_color_hex, NULL);
                        } else if (t_eq(ek, "eyelashes")) {
                            ir->lash_color_hex = parse_material_color(&p, ir, ir->lash_color_hex, NULL);
                        } else if (t_eq(ek, "dna")) {
                            ir->eye_dna = parse_eye_dna_id(p.cur.ptr, p.cur.len);
                            lex_next(&p);
                        } else {
                            lex_next(&p);
                            if (p.cur.kind == TOK_LPAREN) skip_parens(&p);
                        }
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}' closing eyes.");
                } else if (t_eq(fk, "mouth")) {
                    if (!p_expect(&p, TOK_LBRACE, "Expected '{' after mouth.")) break;
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token mk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(mk, "fang")) ir->has_fang = !t_eq(p.cur, "none") && !t_eq(p.cur, "false");
                        else if (t_eq(mk, "cavity")) ir->has_oral_box = !t_eq(p.cur, "none") && !t_eq(p.cur, "false");
                        lex_next(&p);
                        if (p.cur.kind == TOK_LPAREN) skip_parens(&p);
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}' closing mouth.");
                } else {
                    p_expect(&p, TOK_COLON, "Expected ':'.");
                    if (t_eq(fk, "iris_primary")) ir->iris_color_hex = parse_color_val(&p, ir);
                    else if (t_eq(fk, "pupil_style")) {
                        ir->pupil_kind = parse_pupil_kind(p.cur.ptr, p.cur.len);
                        lex_next(&p);
                    } else if (t_eq(fk, "eye_shape")) {
                        ir->eyes_sharp = t_eq(p.cur, "sharp_upturned") || t_eq(p.cur, "narrow_fierce");
                        lex_next(&p);
                    } else if (p.cur.kind == TOK_LBRACKET) {
                        int bd = 0;
                        do {
                            if (p.cur.kind == TOK_LBRACKET) bd++;
                            else if (p.cur.kind == TOK_RBRACKET) bd--;
                            lex_next(&p);
                        } while (bd > 0 && p.cur.kind != TOK_EOF);
                        if (t_eq(fk, "blush_zones") && p.cur.kind == TOK_LPAREN) {
                            lex_next(&p);
                            while (!p.err && p.cur.kind != TOK_RPAREN && p.cur.kind != TOK_EOF) {
                                Token bk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                                if (t_eq(bk, "intensity")) { parse_qunit16(p.cur.ptr, p.cur.len, &ir->blush_intensity); lex_next(&p); }
                                else if (t_eq(bk, "tint") || t_eq(bk, "color")) ir->blush_color_hex = parse_color_val(&p, ir);
                                else lex_next(&p);
                                if (p.cur.kind == TOK_COMMA) lex_next(&p);
                            }
                            p_expect(&p, TOK_RPAREN, "Expected ')'.");
                        } else if (p.cur.kind == TOK_LPAREN) skip_parens(&p);
                    } else {
                        lex_next(&p);
                        if (p.cur.kind == TOK_LPAREN) skip_parens(&p);
                    }
                }
            }
            p_expect(&p, TOK_RBRACE, "Expected '}'.");
        } else if (t_eq(p.cur, "hair")) {
            lex_next(&p);
            if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) break;
            while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                if (t_eq(p.cur, "shader")) {
                    lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                    lex_next(&p);
                    if (p_expect(&p, TOK_LPAREN, "Expected '('.")) {
                        while (!p.err && p.cur.kind != TOK_RPAREN && p.cur.kind != TOK_EOF) {
                            Token pk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                            uint32_t col = parse_color_val(&p, ir);
                            if (t_eq(pk, "color")) ir->hair_color_hex = col;
                            else if (t_eq(pk, "shadow_tint")) ir->hair_shadow_hex = col;
                            if (p.cur.kind == TOK_COMMA) lex_next(&p);
                        }
                        p_expect(&p, TOK_RPAREN, "Expected ')'.");
                    }
                } else if (t_eq(p.cur, "base_cap")) {
                    lex_next(&p); p_expect(&p, TOK_LBRACE, "Expected '{'.");
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token pk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(pk, "volume")) parse_qunit16(p.cur.ptr, p.cur.len, &ir->cap_volume);
                        lex_next(&p);
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else if (t_eq(p.cur, "fringe")) {
                    ir->has_fringe = true;
                    lex_next(&p);
                    if (p.cur.kind == TOK_STRING) lex_next(&p);
                    p_expect(&p, TOK_LBRACE, "Expected '{'.");
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token pk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(pk, "strands")) ir->fringe_strands = (uint8_t)strtol(p.cur.ptr, NULL, 10);
                        else if (t_eq(pk, "length")) ir->fringe_end_y_norm = resolve_landmark_y(p.cur.ptr, p.cur.len);
                        lex_next(&p);
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else if (t_eq(p.cur, "side_locks")) {
                    ir->has_sidelocks = true;
                    lex_next(&p);
                    p_expect(&p, TOK_LBRACE, "Expected '{'.");
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token pk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(pk, "length")) ir->sidelock_end_y_norm = resolve_landmark_y(p.cur.ptr, p.cur.len);
                        lex_next(&p);
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else if (t_eq(p.cur, "ahoge")) {
                    ir->has_ahoge = true;
                    lex_next(&p);
                    p_expect(&p, TOK_LBRACE, "Expected '{'.");
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token pk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(pk, "height")) parse_qlength64(p.cur.ptr, p.cur.len, &ir->ahoge_height_q);
                        lex_next(&p);
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else if (t_eq(p.cur, "back_mass")) {
                    ir->back_mass_style = BACKMASS_FLOWING_LAYERED;
                    lex_next(&p);
                    p_expect(&p, TOK_LBRACE, "Expected '{'.");
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token pk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(pk, "style")) {
                            if (t_eq(p.cur, "bob_cut")) ir->back_mass_style = BACKMASS_BOB_CUT;
                            else if (t_eq(p.cur, "twin_tails")) ir->back_mass_style = BACKMASS_TWIN_TAILS;
                            else if (t_eq(p.cur, "high_ponytail")) ir->back_mass_style = BACKMASS_HIGH_PONYTAIL;
                            else ir->back_mass_style = BACKMASS_FLOWING_LAYERED;
                        } else if (t_eq(pk, "length")) {
                            ir->back_mass_end_y_norm = resolve_landmark_y(p.cur.ptr, p.cur.len);
                        }
                        lex_next(&p);
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else if (t_eq(p.cur, "braid")) {
                    ir->has_braid = true;
                    lex_next(&p);
                    if (p.cur.kind == TOK_STRING) lex_next(&p);
                    p_expect(&p, TOK_LBRACE, "Expected '{'.");
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token pk = p.cur; lex_next(&p);
                        if (t_eq(pk, "accessory_at")) {
                            skip_parens(&p);
                            p_expect(&p, TOK_COLON, "Expected ':'.");
                            ir->has_ribbon = true;
                            lex_next(&p);
                            if (p.cur.kind == TOK_LPAREN) {
                                lex_next(&p);
                                while (!p.err && p.cur.kind != TOK_RPAREN && p.cur.kind != TOK_EOF) {
                                    Token ak = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                                    if (t_eq(ak, "color")) ir->ribbon_color_hex = parse_color_val(&p, ir);
                                    else lex_next(&p);
                                    if (p.cur.kind == TOK_COMMA) lex_next(&p);
                                }
                                p_expect(&p, TOK_RPAREN, "Expected ')'.");
                            }
                        } else {
                            p_expect(&p, TOK_COLON, "Expected ':'.");
                            if (t_eq(pk, "length")) ir->braid_end_y_norm = resolve_landmark_y(p.cur.ptr, p.cur.len);
                            lex_next(&p);
                        }
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else if (t_eq(p.cur, "headwear")) {
                    lex_next(&p);
                    p_expect(&p, TOK_LBRACE, "Expected '{'.");
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token pk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(pk, "type")) {
                            ir->headwear_kind = parse_headwear_kind(p.cur.ptr, p.cur.len);
                            lex_next(&p);
                            if (p.cur.kind == TOK_LPAREN) {
                                lex_next(&p);
                                while (!p.err && p.cur.kind != TOK_RPAREN && p.cur.kind != TOK_EOF) {
                                    Token ak = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                                    if (t_eq(ak, "color")) ir->headwear_color_hex = parse_color_val(&p, ir);
                                    else if (t_eq(ak, "gem_color")) ir->headwear_gem_hex = parse_color_val(&p, ir);
                                    else lex_next(&p);
                                    if (p.cur.kind == TOK_COMMA) lex_next(&p);
                                }
                                p_expect(&p, TOK_RPAREN, "Expected ')'.");
                            }
                        } else if (t_eq(pk, "material")) {
                            ir->headwear_color_hex = parse_material_color(&p, ir, ir->headwear_color_hex, NULL);
                        } else if (t_eq(pk, "color")) {
                            ir->headwear_color_hex = parse_color_val(&p, ir);
                        } else if (t_eq(pk, "gem_color")) {
                            ir->headwear_gem_hex = parse_color_val(&p, ir);
                        } else {
                            lex_next(&p);
                            if (p.cur.kind == TOK_LPAREN) skip_parens(&p);
                        }
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else {
                    lex_next(&p);
                    if (p.cur.kind == TOK_STRING) lex_next(&p);
                    if (p.cur.kind == TOK_LBRACE) skip_braces(&p);
                }
            }
            p_expect(&p, TOK_RBRACE, "Expected '}'.");
        } else if (t_eq(p.cur, "outfit")) {
            lex_next(&p);
            if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) break;
            while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                if (t_eq(p.cur, "layer")) {
                    lex_next(&p);
                    long lidx = strtol(p.cur.ptr, NULL, 10);
                    if (lidx < 1 || lidx > 8 || lidx <= last_layer) {
                        p_fail(&p, "Layer index must be strictly ascending in [1..8].");
                        break;
                    }
                    last_layer = (uint8_t)lidx;
                    lex_next(&p);
                    if (p.cur.kind == TOK_STRING) lex_next(&p);
                    if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) break;

                    SemaGarmentLayer* gl = &ir->layers[ir->layer_count++];
                    memset(gl, 0, sizeof(*gl));
                    gl->layer_idx        = (uint8_t)lidx;
                    gl->kind             = GARMENT_SWEETHEART_BODICE;
                    gl->color_hex        = 0xFAF3E8u;
                    gl->lining_color_hex = 0x2A1832u;
                    gl->base_offset_q    = acc_offset;
                    gl->thickness_q   = (QLEN_ONE_MM * 14) / 10;
                    gl->tail_count    = 2;
                    gl->pleats        = 18;
                    gl->flare         = (QUnit16)(0.55 * 65535.0);
                    gl->target_y_norm = 0.285f;
                    gl->fabric_dna    = 0;
                    gl->dna_scale     = 1.0f;

                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token lk = p.cur; lex_next(&p);
                        if (t_eq(lk, "ornament_at")) {
                            if (p.cur.kind == TOK_LPAREN) {
                                lex_next(&p);
                                if (p.cur.kind == TOK_IDENT)
                                    gl->brooch_anchor = parse_brooch_anchor(p.cur.ptr, p.cur.len);
                                while (p.cur.kind != TOK_RPAREN && p.cur.kind != TOK_EOF) lex_next(&p);
                                if (p.cur.kind == TOK_RPAREN) lex_next(&p);
                            }
                            p_expect(&p, TOK_COLON, "Expected ':'.");
                            gl->has_brooch = true;
                            gl->brooch_gem_hex = 0x4DFF91u;
                            lex_next(&p); // rigid_metal_brooch
                            if (p.cur.kind == TOK_LPAREN) {
                                lex_next(&p);
                                while (!p.err && p.cur.kind != TOK_RPAREN && p.cur.kind != TOK_EOF) {
                                    Token ok = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                                    if (t_eq(ok, "gem_color") || t_eq(ok, "color")) gl->brooch_gem_hex = parse_color_val(&p, ir);
                                    else lex_next(&p);
                                    if (p.cur.kind == TOK_COMMA) lex_next(&p);
                                }
                                p_expect(&p, TOK_RPAREN, "Expected ')'.");
                            }
                        } else if (t_eq(lk, "cutout")) {
                            skip_parens(&p);
                            p_expect(&p, TOK_COLON, "Expected ':'.");
                            gl->has_cutout = true;
                            gl->cutout_kind = parse_cutout_kind(p.cur.ptr, p.cur.len);
                            gl->cutout_size_q = QLEN_ONE_CM * 5;
                            lex_next(&p); // diamond | teardrop | heart_stylized | keyhole
                            if (p.cur.kind == TOK_LPAREN) {
                                lex_next(&p);
                                while (!p.err && p.cur.kind != TOK_RPAREN && p.cur.kind != TOK_EOF) {
                                    Token ck = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                                    if (t_eq(ck, "size")) { parse_qlength64(p.cur.ptr, p.cur.len, &gl->cutout_size_q); lex_next(&p); }
                                    else lex_next(&p);
                                    if (p.cur.kind == TOK_COMMA) lex_next(&p);
                                }
                                p_expect(&p, TOK_RPAREN, "Expected ')'.");
                            }
                        } else if (t_eq(lk, "trim")) {
                            skip_parens(&p);
                            p_expect(&p, TOK_COLON, "Expected ':'.");
                            gl->has_gold_trim = true;
                            gl->trim_color_hex = 0xF4C465u;
                            gl->trim_width_q = QLEN_ONE_MM * 8;
                            lex_next(&p);
                            if (p.cur.kind == TOK_LPAREN) {
                                lex_next(&p);
                                while (!p.err && p.cur.kind != TOK_RPAREN && p.cur.kind != TOK_EOF) {
                                    Token tk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                                    if (t_eq(tk, "color")) gl->trim_color_hex = parse_color_val(&p, ir);
                                    else if (t_eq(tk, "width")) { parse_qlength64(p.cur.ptr, p.cur.len, &gl->trim_width_q); lex_next(&p); }
                                    else lex_next(&p);
                                    if (p.cur.kind == TOK_COMMA) lex_next(&p);
                                }
                                p_expect(&p, TOK_RPAREN, "Expected ')'.");
                            }
                        } else {
                            p_expect(&p, TOK_COLON, "Expected ':'.");
                            if (t_eq(lk, "type")) {
                                Token gtype = p.cur; lex_next(&p);
                                if (t_eq(gtype, "wrap_bodice")) gl->kind = GARMENT_SWEETHEART_BODICE;
                                else if (t_eq(gtype, "structured_vest")) gl->kind = GARMENT_ASYMMETRIC_VEST;
                                else if (t_eq(gtype, "pleated_skirt")) gl->kind = GARMENT_PLEATED_SKIRT;
                                else if (t_eq(gtype, "split_swallowtail")) gl->kind = GARMENT_SPLIT_SWALLOWTAIL;
                                else if (t_eq(gtype, "draped_cape")) gl->kind = GARMENT_DRAPED_CAPE;
                                else if (t_eq(gtype, "fitted_shorts")) gl->kind = GARMENT_FITTED_SHORTS;

                                if (p.cur.kind == TOK_LPAREN) {
                                    lex_next(&p);
                                    while (!p.err && p.cur.kind != TOK_RPAREN && p.cur.kind != TOK_EOF) {
                                        Token pk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                                        if (t_eq(pk, "count")) gl->tail_count = (uint8_t)strtol(p.cur.ptr, NULL, 10);
                                        else if (t_eq(pk, "pleats")) gl->pleats = (uint8_t)strtol(p.cur.ptr, NULL, 10);
                                        else if (t_eq(pk, "flare")) parse_qunit16(p.cur.ptr, p.cur.len, &gl->flare);
                                        else if (t_eq(pk, "length")) gl->target_y_norm = resolve_landmark_y(p.cur.ptr, p.cur.len);
                                        else if (t_eq(pk, "top")) gl->neckline_kind = parse_neckline_kind(p.cur.ptr, p.cur.len);
                                        else if (t_eq(pk, "cut")) gl->vest_cut_kind = parse_vest_cut_kind(p.cur.ptr, p.cur.len);
                                        else if (t_eq(pk, "coverage")) {
                                            if (t_eq(p.cur, "half_left")) gl->cape_side = 1;
                                            else if (t_eq(p.cur, "half_right")) gl->cape_side = -1;
                                            else gl->cape_side = 0;
                                        }
                                        lex_next(&p);
                                        if (p.cur.kind == TOK_COMMA) lex_next(&p);
                                    }
                                    p_expect(&p, TOK_RPAREN, "Expected ')'.");
                                }
                            } else if (t_eq(lk, "material")) {
                                gl->lining_color_hex = 0x2A1832u; // default contrasting inner lining
                                gl->color_hex = parse_material_ext(&p, ir, gl->color_hex, &gl->lining_color_hex, &gl->fabric_dna, &gl->dna_scale);
                            } else if (t_eq(lk, "physics")) {
                                gl->has_physics = true;
                                lex_next(&p);
                                if (p.cur.kind == TOK_LPAREN) skip_parens(&p);
                            } else {
                                lex_next(&p);
                                if (p.cur.kind == TOK_LPAREN) skip_parens(&p);
                            }
                        }
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                    if (gl->kind != GARMENT_SPLIT_SWALLOWTAIL && gl->kind != GARMENT_DRAPED_CAPE) {
                        acc_offset += gl->thickness_q + (QLEN_ONE_MM * 4) / 10;
                    }
                } else if (t_eq(p.cur, "sleeves")) {
                    ir->has_sleeves = true;
                    lex_next(&p);
                    if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) break;
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token sk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(sk, "material")) ir->sleeves_color_hex = parse_material_ext(&p, ir, ir->sleeves_color_hex, NULL, &ir->sleeves_dna, NULL);
                        else { lex_next(&p); if (p.cur.kind == TOK_LPAREN) skip_parens(&p); }
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else if (t_eq(p.cur, "legwear")) {
                    ir->has_stockings = true;
                    lex_next(&p);
                    if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) break;
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token lk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(lk, "material")) ir->stockings_color_hex = parse_material_ext(&p, ir, ir->stockings_color_hex, NULL, &ir->stockings_dna, NULL);
                        else if (t_eq(lk, "type")) {
                            lex_next(&p);
                            if (p.cur.kind == TOK_LPAREN) {
                                lex_next(&p);
                                while (!p.err && p.cur.kind != TOK_RPAREN && p.cur.kind != TOK_EOF) {
                                    Token tk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                                    if (t_eq(tk, "skin_squeeze")) parse_qlength64(p.cur.ptr, p.cur.len, &ir->skin_squeeze_q);
                                    lex_next(&p);
                                    if (p.cur.kind == TOK_COMMA) lex_next(&p);
                                }
                                p_expect(&p, TOK_RPAREN, "Expected ')'.");
                            }
                        } else { lex_next(&p); if (p.cur.kind == TOK_LPAREN) skip_parens(&p); }
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else if (t_eq(p.cur, "footwear")) {
                    ir->has_boots = true;
                    lex_next(&p);
                    if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) break;
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token fk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(fk, "material")) ir->boots_color_hex = parse_material_ext(&p, ir, ir->boots_color_hex, NULL, &ir->boots_dna, NULL);
                        else { lex_next(&p); if (p.cur.kind == TOK_LPAREN) skip_parens(&p); }
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else if (t_eq(p.cur, "neckwear")) {
                    lex_next(&p);
                    if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) break;
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token nk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(nk, "type")) {
                            ir->neckwear_kind = parse_neckwear_kind(p.cur.ptr, p.cur.len);
                            lex_next(&p);
                            if (p.cur.kind == TOK_LPAREN) {
                                lex_next(&p);
                                while (!p.err && p.cur.kind != TOK_RPAREN && p.cur.kind != TOK_EOF) {
                                    Token ak = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                                    if (t_eq(ak, "color")) ir->neckwear_color_hex = parse_color_val(&p, ir);
                                    else if (t_eq(ak, "gem_color")) ir->neckwear_gem_hex = parse_color_val(&p, ir);
                                    else lex_next(&p);
                                    if (p.cur.kind == TOK_COMMA) lex_next(&p);
                                }
                                p_expect(&p, TOK_RPAREN, "Expected ')'.");
                            }
                        } else if (t_eq(nk, "material")) {
                            ir->neckwear_color_hex = parse_material_color(&p, ir, ir->neckwear_color_hex, NULL);
                        } else if (t_eq(nk, "color")) {
                            ir->neckwear_color_hex = parse_color_val(&p, ir);
                        } else if (t_eq(nk, "gem_color")) {
                            ir->neckwear_gem_hex = parse_color_val(&p, ir);
                        } else {
                            lex_next(&p);
                            if (p.cur.kind == TOK_LPAREN) skip_parens(&p);
                        }
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else {
                    lex_next(&p);
                    if (p.cur.kind == TOK_LBRACE) skip_braces(&p);
                }
            }
            p_expect(&p, TOK_RBRACE, "Expected '}'.");
        } else {
            lex_next(&p);
            if (p.cur.kind == TOK_LBRACE) skip_braces(&p);
        }
    }
    p_expect(&p, TOK_RBRACE, "Expected '}' closing character.");

done:
    if (p.err) { snprintf(err_out, err_cap, "%s", p.err_msg); return false; }
    return true;
}

// ----------------------------------------------------------------------------
// 4. HUMANOID SKELETON (15 JOINTS) + SoA MESH ARENA
// ----------------------------------------------------------------------------

enum {
    // 22 VRM 1.0 Body Humanoid Bones
    J_HIPS = 0, J_SPINE, J_CHEST, J_UPPER_CHEST, J_NECK, J_HEAD,
    J_SHOULDER_L, J_UARM_L, J_LARM_L, J_HAND_L,
    J_SHOULDER_R, J_UARM_R, J_LARM_R, J_HAND_R,
    J_ULEG_L, J_LLEG_L, J_FOOT_L, J_TOES_L,
    J_ULEG_R, J_LLEG_R, J_FOOT_R, J_TOES_R,
    // 15 Left Finger Bones
    J_L_THUMB_M, J_L_THUMB_P, J_L_THUMB_D,
    J_L_INDEX_P, J_L_INDEX_I, J_L_INDEX_D,
    J_L_MID_P,   J_L_MID_I,   J_L_MID_D,
    J_L_RING_P,  J_L_RING_I,  J_L_RING_D,
    J_L_LIT_P,   J_L_LIT_I,   J_L_LIT_D,
    // 15 Right Finger Bones
    J_R_THUMB_M, J_R_THUMB_P, J_R_THUMB_D,
    J_R_INDEX_P, J_R_INDEX_I, J_R_INDEX_D,
    J_R_MID_P,   J_R_MID_I,   J_R_MID_D,
    J_R_RING_P,  J_R_RING_I,  J_R_RING_D,
    J_R_LIT_P,   J_R_LIT_I,   J_R_LIT_D,
    // 4 Twist Bones (50% rotational distribution)
    J_TWIST_UARM_L, J_TWIST_UARM_R,
    J_TWIST_ULEG_L, J_TWIST_ULEG_R,
    // 8 Secondary SpringBone chains (Desafío 14)
    J_HAIR_B1, J_HAIR_B2,
    J_HAIR_L1, J_HAIR_L2,
    J_HAIR_R1, J_HAIR_R2,
    J_TAIL_1,  J_TAIL_2,
    NUM_JOINTS
};

typedef struct {
    const char* name;
    int         parent;
    Vec3        world_pos;
} JointDef;

static inline float smoothstepf(float e0, float e1, float x) {
    if (fabsf(e1 - e0) < 1e-7f) return (x >= e1) ? 1.0f : 0.0f;
    float t = (x - e0) / (e1 - e0);
    t = (t < 0.0f) ? 0.0f : ((t > 1.0f) ? 1.0f : t);
    return t * t * (3.0f - 2.0f * t);
}

static inline float gaussf(float x, float mu, float sig) {
    float d = (x - mu) / sig;
    return expf(-0.5f * d * d);
}

#define OBJ_PROF_T  64
#define OBJ_PROF_U  72
#define OBJ_HEAD_V  24
#define OBJ_HEAD_U  36
#define OBJ_FACE_G  20
#define OBJ_LEG_T   32
#define OBJ_ARM_X   24

typedef struct {
    bool  active;
    float H;
    // Cylindrical torso field: t in [0..1] -> y in [0.46*H .. 0.865*H], u in [0..1] -> theta=(u-0.5)*2*pi
    float torso_r[OBJ_PROF_T][OBJ_PROF_U];
    float torso_cx[OBJ_PROF_T];
    float torso_cz[OBJ_PROF_T];
    // Head bounds & spherical radial field (chin ~0.84*H -> crown 1.00*H)
    Vec3  head_center;
    float head_rx, head_ry, head_rz;
    float head_y_min, head_y_max;
    float head_r[OBJ_HEAD_V][OBJ_HEAD_U];
    float head_front_z[OBJ_FACE_G][OBJ_FACE_G];
    // Leg axis profiles (bilaterally averaged, y in [0.05*H .. 0.47*H])
    float leg_abs_cx[OBJ_LEG_T];
    float leg_cz[OBJ_LEG_T];
    float leg_rx[OBJ_LEG_T];
    float leg_rz[OBJ_LEG_T];
    float foot_z_min, foot_z_max;
    // Arm axis profiles (bilaterally averaged, |x| in [0.15*H .. 0.42*H])
    float arm_cy[OBJ_ARM_X];
    float arm_cz[OBJ_ARM_X];
    float arm_ry[OBJ_ARM_X];
    float arm_rz[OBJ_ARM_X];
    // Cranial ratio stats measured from loaded OBJ
    float cranial_ratio_84;
    float cranial_ratio_87;
} ObjBodyProfile;

static float prof_sample_1d(const float* arr, int n, float t) {
    float f = fminf(fmaxf(t, 0.0f), 1.0f) * (float)(n - 1);
    int i0 = (int)f;
    int i1 = (i0 + 1 < n) ? (i0 + 1) : i0;
    float a = f - (float)i0;
    return arr[i0] * (1.0f - a) + arr[i1] * a;
}

static void build_humanoid_skeleton(float H, const ObjBodyProfile* prof, JointDef joints[NUM_JOINTS]) {
    float leg_x_hip  = H * 0.052f, leg_x_knee = H * 0.050f, leg_x_foot = H * 0.048f;
    float leg_z_hip  = 0.0f,       leg_z_knee = 0.0f,       leg_z_foot = 0.0f;
    float arm_y_sh   = H * 0.805f, arm_y_el   = H * 0.799f, arm_y_ha   = H * 0.793f;
    float arm_z_sh   = 0.0f,       arm_z_el   = 0.0f,       arm_z_ha   = 0.0f;
    float head_z     = 0.0f;
    if (prof && prof->active) {
        leg_x_hip  = prof_sample_1d(prof->leg_abs_cx, OBJ_LEG_T, (0.45f - 0.05f) / 0.42f);
        leg_x_knee = prof_sample_1d(prof->leg_abs_cx, OBJ_LEG_T, (0.26f - 0.05f) / 0.42f);
        leg_x_foot = prof_sample_1d(prof->leg_abs_cx, OBJ_LEG_T, 0.0f);
        leg_z_hip  = prof_sample_1d(prof->leg_cz, OBJ_LEG_T, (0.45f - 0.05f) / 0.42f);
        leg_z_knee = prof_sample_1d(prof->leg_cz, OBJ_LEG_T, (0.26f - 0.05f) / 0.42f);
        leg_z_foot = prof_sample_1d(prof->leg_cz, OBJ_LEG_T, 0.0f);
        arm_y_sh   = prof_sample_1d(prof->arm_cy, OBJ_ARM_X, 0.0f);
        arm_y_el   = prof_sample_1d(prof->arm_cy, OBJ_ARM_X, (0.245f - 0.15f) / 0.27f);
        arm_y_ha   = prof_sample_1d(prof->arm_cy, OBJ_ARM_X, (0.390f - 0.15f) / 0.27f);
        arm_z_sh   = prof_sample_1d(prof->arm_cz, OBJ_ARM_X, 0.0f);
        arm_z_el   = prof_sample_1d(prof->arm_cz, OBJ_ARM_X, (0.245f - 0.15f) / 0.27f);
        arm_z_ha   = prof_sample_1d(prof->arm_cz, OBJ_ARM_X, (0.390f - 0.15f) / 0.27f);
        head_z     = prof->head_center.z;
    }

    // 22 Body Humanoid Bones
    joints[J_HIPS]        = (JointDef){ "Hips",        -1,            v3(0.0f,       H * 0.520f, 0.0f) };
    joints[J_SPINE]       = (JointDef){ "Spine",       J_HIPS,        v3(0.0f,       H * 0.600f, 0.0f) };
    joints[J_CHEST]       = (JointDef){ "Chest",       J_SPINE,       v3(0.0f,       H * 0.695f, 0.0f) };
    joints[J_UPPER_CHEST] = (JointDef){ "UpperChest",  J_CHEST,       v3(0.0f,       H * 0.765f, 0.0f) };
    joints[J_NECK]        = (JointDef){ "Neck",        J_UPPER_CHEST, v3(0.0f,       H * 0.832f, head_z * 0.5f) };
    joints[J_HEAD]        = (JointDef){ "Head",        J_NECK,        v3(0.0f,       H * 0.870f, head_z) };

    joints[J_SHOULDER_L]  = (JointDef){ "Shoulder_L",  J_UPPER_CHEST, v3( H * 0.055f, arm_y_sh + H * 0.004f, arm_z_sh) };
    joints[J_UARM_L]      = (JointDef){ "UpperArm_L",  J_SHOULDER_L,  v3( H * 0.095f, arm_y_sh, arm_z_sh) };
    joints[J_LARM_L]      = (JointDef){ "LowerArm_L",  J_UARM_L,      v3( H * 0.245f, arm_y_el, arm_z_el) };
    joints[J_HAND_L]      = (JointDef){ "Hand_L",      J_LARM_L,      v3( H * 0.390f, arm_y_ha, arm_z_ha) };

    joints[J_SHOULDER_R]  = (JointDef){ "Shoulder_R",  J_UPPER_CHEST, v3(-H * 0.055f, arm_y_sh + H * 0.004f, arm_z_sh) };
    joints[J_UARM_R]      = (JointDef){ "UpperArm_R",  J_SHOULDER_R,  v3(-H * 0.095f, arm_y_sh, arm_z_sh) };
    joints[J_LARM_R]      = (JointDef){ "LowerArm_R",  J_UARM_R,      v3(-H * 0.245f, arm_y_el, arm_z_el) };
    joints[J_HAND_R]      = (JointDef){ "Hand_R",      J_LARM_R,      v3(-H * 0.390f, arm_y_ha, arm_z_ha) };

    joints[J_ULEG_L]      = (JointDef){ "UpperLeg_L",  J_HIPS,        v3( leg_x_hip,  H * 0.490f, leg_z_hip) };
    joints[J_LLEG_L]      = (JointDef){ "LowerLeg_L",  J_ULEG_L,      v3( leg_x_knee, H * 0.260f, leg_z_knee) };
    joints[J_FOOT_L]      = (JointDef){ "Foot_L",      J_LLEG_L,      v3( leg_x_foot, H * 0.045f, leg_z_foot) };
    joints[J_TOES_L]      = (JointDef){ "Toes_L",      J_FOOT_L,      v3( leg_x_foot, H * 0.015f, leg_z_foot + H * 0.045f) };

    joints[J_ULEG_R]      = (JointDef){ "UpperLeg_R",  J_HIPS,        v3(-leg_x_hip,  H * 0.490f, leg_z_hip) };
    joints[J_LLEG_R]      = (JointDef){ "LowerLeg_R",  J_ULEG_R,      v3(-leg_x_knee, H * 0.260f, leg_z_knee) };
    joints[J_FOOT_R]      = (JointDef){ "Foot_R",      J_LLEG_R,      v3(-leg_x_foot, H * 0.045f, leg_z_foot) };
    joints[J_TOES_R]      = (JointDef){ "Toes_R",      J_FOOT_R,      v3(-leg_x_foot, H * 0.015f, leg_z_foot + H * 0.045f) };

    // 30 Finger Humanoid Bones
    static const float f_z[5]   = {  0.015f,  0.012f,  0.003f, -0.006f, -0.014f };
    static const float f_len[5] = {  0.026f,  0.036f,  0.040f,  0.035f,  0.027f };
    static const char* f_nm_l[15] = {
        "ThumbMetacarpal_L","ThumbProximal_L","ThumbDistal_L",
        "IndexProximal_L","IndexIntermediate_L","IndexDistal_L",
        "MiddleProximal_L","MiddleIntermediate_L","MiddleDistal_L",
        "RingProximal_L","RingIntermediate_L","RingDistal_L",
        "LittleProximal_L","LittleIntermediate_L","LittleDistal_L"
    };
    static const char* f_nm_r[15] = {
        "ThumbMetacarpal_R","ThumbProximal_R","ThumbDistal_R",
        "IndexProximal_R","IndexIntermediate_R","IndexDistal_R",
        "MiddleProximal_R","MiddleIntermediate_R","MiddleDistal_R",
        "RingProximal_R","RingIntermediate_R","RingDistal_R",
        "LittleProximal_R","LittleIntermediate_R","LittleDistal_R"
    };
    for (int side_i = 0; side_i < 2; side_i++) {
        float sgn = (side_i == 0) ? 1.0f : -1.0f;
        int base_j = (side_i == 0) ? J_L_THUMB_M : J_R_THUMB_M;
        int hand_j = (side_i == 0) ? J_HAND_L : J_HAND_R;
        const char** names = (side_i == 0) ? f_nm_l : f_nm_r;
        for (int fi = 0; fi < 5; fi++) {
            float sx = sgn * H * ((fi == 0) ? 0.398f : 0.422f);
            float sy = arm_y_ha - H * ((fi == 0) ? 0.006f : 0.001f);
            float sz = arm_z_ha + H * f_z[fi];
            for (int ph = 0; ph < 3; ph++) {
                float u = (float)ph * 0.36f;
                int jid = base_j + fi * 3 + ph;
                int par = (ph == 0) ? hand_j : (jid - 1);
                Vec3 jp = v3(sx + sgn * H * f_len[fi] * u * ((fi == 0) ? 0.75f : 1.0f),
                             sy - H * ((fi == 0) ? 0.012f : 0.003f) * u,
                             sz + H * ((fi == 0) ? 0.016f : 0.0f) * u);
                joints[jid] = (JointDef){ names[fi * 3 + ph], par, jp };
            }
        }
    }

    // 4 Twist Bones
    joints[J_TWIST_UARM_L] = (JointDef){ "J_Twist_UpperArm_L", J_UARM_L, v3( H * 0.170f, 0.5f * (arm_y_sh + arm_y_el), 0.5f * (arm_z_sh + arm_z_el)) };
    joints[J_TWIST_UARM_R] = (JointDef){ "J_Twist_UpperArm_R", J_UARM_R, v3(-H * 0.170f, 0.5f * (arm_y_sh + arm_y_el), 0.5f * (arm_z_sh + arm_z_el)) };
    joints[J_TWIST_ULEG_L] = (JointDef){ "J_Twist_UpperLeg_L", J_ULEG_L, v3(0.5f * (leg_x_hip + leg_x_knee), H * 0.375f, 0.5f * (leg_z_hip + leg_z_knee)) };
    joints[J_TWIST_ULEG_R] = (JointDef){ "J_Twist_UpperLeg_R", J_ULEG_R, v3(-0.5f * (leg_x_hip + leg_x_knee), H * 0.375f, 0.5f * (leg_z_hip + leg_z_knee)) };

    // 8 Secondary SpringBone chains
    joints[J_HAIR_B1] = (JointDef){ "J_Sec_HairBack_1", J_HEAD,    v3( 0.0f,       H * 0.84f, head_z - H * 0.075f) };
    joints[J_HAIR_B2] = (JointDef){ "J_Sec_HairBack_2", J_HAIR_B1, v3( 0.0f,       H * 0.68f, head_z - H * 0.090f) };
    joints[J_HAIR_L1] = (JointDef){ "J_Sec_HairL_1",    J_HEAD,    v3( H * 0.085f, H * 0.84f, head_z - H * 0.030f) };
    joints[J_HAIR_L2] = (JointDef){ "J_Sec_HairL_2",    J_HAIR_L1, v3( H * 0.115f, H * 0.64f, head_z - H * 0.040f) };
    joints[J_HAIR_R1] = (JointDef){ "J_Sec_HairR_1",    J_HEAD,    v3(-H * 0.085f, H * 0.84f, head_z - H * 0.030f) };
    joints[J_HAIR_R2] = (JointDef){ "J_Sec_HairR_2",    J_HAIR_R1, v3(-H * 0.115f, H * 0.64f, head_z - H * 0.040f) };
    joints[J_TAIL_1]  = (JointDef){ "J_Sec_BackTail_1", J_HIPS,    v3( 0.0f,       H * 0.48f, -H * 0.095f) };
    joints[J_TAIL_2]  = (JointDef){ "J_Sec_BackTail_2", J_TAIL_1,  v3( 0.0f,       H * 0.28f, -H * 0.130f) };
}

#define MAX_SUBMESHES    64
#define MAX_SOA_VERTS    98304
#define MAX_SOA_INDICES  393216

typedef struct {
    char     name[32];
    uint32_t hex_color;
    float    roughness;
    float    metallic;
    uint32_t vert_offset, vert_count;
    uint32_t idx_offset, idx_count;
    float    min_pos[3], max_pos[3];
    uint8_t  fabric_dna;
    float    dna_scale;
} CelSubMesh;

typedef struct __attribute__((aligned(64))) CelMeshSoA {
    alignas(64) QLength64 pos_qx[MAX_SOA_VERTS];
    alignas(64) QLength64 pos_qy[MAX_SOA_VERTS];
    alignas(64) QLength64 pos_qz[MAX_SOA_VERTS];
    alignas(64) float     norm_x[MAX_SOA_VERTS];
    alignas(64) float     norm_y[MAX_SOA_VERTS];
    alignas(64) float     norm_z[MAX_SOA_VERTS];
    alignas(64) float     uv_u[MAX_SOA_VERTS];
    alignas(64) float     uv_v[MAX_SOA_VERTS];
    alignas(64) uint16_t  joints[MAX_SOA_VERTS][4];
    alignas(64) float     weights[MAX_SOA_VERTS][4];
    alignas(64) uint16_t  vcol[MAX_SOA_VERTS][4]; // R=AO, G=ShadowThresh, B=OutlineWidth, A=SpecMask
    alignas(64) uint32_t  indices[MAX_SOA_INDICES];

    uint32_t   total_verts;
    uint32_t   total_indices;
    uint32_t   submesh_count;
    CelSubMesh submeshes[MAX_SUBMESHES];
    float      char_height_m;
    const ObjBodyProfile* obj_prof;
} CelMeshSoA;

static CelSubMesh* begin_submesh(CelMeshSoA* m, const char* name, uint32_t hex, float rough, float metal) {
    if (m->submesh_count >= MAX_SUBMESHES) return &m->submeshes[MAX_SUBMESHES - 1];
    CelSubMesh* s = &m->submeshes[m->submesh_count++];
    memset(s, 0, sizeof(*s));
    snprintf(s->name, sizeof(s->name), "%s", name);
    s->hex_color   = hex;
    s->roughness   = rough;
    s->metallic    = metal;
    s->vert_offset = m->total_verts;
    s->idx_offset  = m->total_indices;
    s->fabric_dna  = 0;
    s->dna_scale   = 1.0f;
    return s;
}

static inline void set_skin_rigid(uint16_t out_j[4], float out_w[4], int j) {
    out_j[0] = (uint16_t)j; out_j[1] = out_j[2] = out_j[3] = 0;
    out_w[0] = 1.0f; out_w[1] = out_w[2] = out_w[3] = 0.0f;
}

static inline void set_skin_blend2(uint16_t out_j[4], float out_w[4], int j0, int j1, float t_j1) {
    float t = fminf(fmaxf(t_j1, 0.0f), 1.0f);
    if (j0 == j1 || t <= 1e-5f) { set_skin_rigid(out_j, out_w, j0); return; }
    if (t >= 1.0f - 1e-5f)      { set_skin_rigid(out_j, out_w, j1); return; }
    float w0 = 1.0f - t;
    float w1 = 1.0f - w0;
    if (w0 >= w1) {
        out_j[0] = (uint16_t)j0; out_w[0] = w0;
        out_j[1] = (uint16_t)j1; out_w[1] = w1;
    } else {
        out_j[0] = (uint16_t)j1; out_w[0] = w1;
        out_j[1] = (uint16_t)j0; out_w[1] = w0;
    }
    out_j[2] = out_j[3] = 0;
    out_w[2] = out_w[3] = 0.0f;
}

static void auto_skin_vertex(float H, const char* name, const ObjBodyProfile* prof, Vec3 p, uint16_t out_j[4], float out_w[4]) {
    float inv_h = 1.0f / fmaxf(H, 0.1f);
    float yn = p.y * inv_h;
    float xn = p.x * inv_h;
    float zn = p.z * inv_h;
    float ax = fabsf(xn);
    bool left = (p.x >= 0.0f);

    // 1. Stratum-4 metallic hardware: 100% rigid single-bone weight
    if (name && (strstr(name, "Vision") || strstr(name, "CutoutTrim"))) {
        set_skin_rigid(out_j, out_w, strstr(name, "CutoutTrim") ? J_UPPER_CHEST : J_SPINE);
        return;
    }
    if (name && strstr(name, "Headwear")) {
        set_skin_rigid(out_j, out_w, J_HEAD);
        return;
    }
    if (name && (strstr(name, "Neckwear_GoldTrim") || strstr(name, "Neckwear_Gem") || strstr(name, "Neckwear_Band"))) {
        set_skin_rigid(out_j, out_w, J_NECK);
        return;
    }

    // 2. Head & facial features move rigidly with J_HEAD (morph targets drive expressions)
    if (name && (strcmp(name, "Head_AnimeFace") == 0 || strncmp(name, "Face_", 5) == 0)) {
        set_skin_rigid(out_j, out_w, J_HEAD);
        return;
    }

    // 3. Secondary SpringBone Hair Chains
    if (name && strncmp(name, "Hair_", 5) == 0) {
        if (zn < -0.02f && yn < 0.875f) {
            if (ax > 0.065f) {
                int j1 = left ? J_HAIR_L1 : J_HAIR_R1;
                int j2 = left ? J_HAIR_L2 : J_HAIR_R2;
                if (yn > 0.78f)      set_skin_blend2(out_j, out_w, J_HEAD, j1, smoothstepf(0.875f, 0.78f, yn));
                else if (yn > 0.63f) set_skin_blend2(out_j, out_w, j1, j2, smoothstepf(0.78f, 0.63f, yn));
                else                 set_skin_rigid(out_j, out_w, j2);
            } else {
                if (yn > 0.78f)      set_skin_blend2(out_j, out_w, J_HEAD, J_HAIR_B1, smoothstepf(0.875f, 0.78f, yn));
                else if (yn > 0.64f) set_skin_blend2(out_j, out_w, J_HAIR_B1, J_HAIR_B2, smoothstepf(0.78f, 0.64f, yn));
                else                 set_skin_rigid(out_j, out_w, J_HAIR_B2);
            }
            return;
        }
        if (yn < 0.855f && ax > 0.045f) {
            int j1 = left ? J_HAIR_L1 : J_HAIR_R1;
            set_skin_blend2(out_j, out_w, J_HEAD, j1, smoothstepf(0.855f, 0.78f, yn));
            return;
        }
        set_skin_rigid(out_j, out_w, J_HEAD);
        return;
    }

    // 4. Secondary SpringBone Tail/Cape Chains
    if (name && (strstr(name, "Swallowtail") || strstr(name, "DrapedCape") || strstr(name, "CapeLining"))) {
        bool is_cape = (strstr(name, "Cape") != NULL);
        int root_j = is_cape ? J_UPPER_CHEST : J_HIPS;
        float y_hi = is_cape ? 0.81f : 0.64f;
        float y_md = is_cape ? 0.54f : 0.48f;
        if (yn > y_md)       set_skin_blend2(out_j, out_w, root_j, J_TAIL_1, smoothstepf(y_hi, y_md, yn));
        else if (yn > 0.30f) set_skin_blend2(out_j, out_w, J_TAIL_1, J_TAIL_2, smoothstepf(y_md, 0.30f, yn));
        else                 set_skin_rigid(out_j, out_w, J_TAIL_2);
        return;
    }

    int shld = left ? J_SHOULDER_L : J_SHOULDER_R;
    int uarm = left ? J_UARM_L : J_UARM_R;
    int tuam = left ? J_TWIST_UARM_L : J_TWIST_UARM_R;
    int larm = left ? J_LARM_L : J_LARM_R;
    int hand = left ? J_HAND_L : J_HAND_R;
    int uleg = left ? J_ULEG_L : J_ULEG_R;
    int tulg = left ? J_TWIST_ULEG_L : J_TWIST_ULEG_R;
    int lleg = left ? J_LLEG_L : J_LLEG_R;
    int foot = left ? J_FOOT_L : J_FOOT_R;
    int toes = left ? J_TOES_L : J_TOES_R;

    // 5. Detached sleeves match Body_AnimeSkin arm intervals identically (zero pose shear!)
    float arm_start = (prof && prof->active) ? 0.088f : 0.095f;
    if (name && strstr(name, "Sleeves")) {
        if (ax < arm_start + 0.062f) set_skin_blend2(out_j, out_w, shld, uarm, smoothstepf(arm_start, arm_start + 0.062f, ax));
        else if (ax < 0.200f)        set_skin_blend2(out_j, out_w, uarm, tuam, smoothstepf(arm_start + 0.062f, 0.200f, ax) * 0.5f);
        else if (ax < 0.290f)        set_skin_blend2(out_j, out_w, uarm, larm, smoothstepf(0.200f, 0.290f, ax));
        else if (ax < 0.355f)        set_skin_rigid(out_j, out_w, larm);
        else if (ax < 0.415f)        set_skin_blend2(out_j, out_w, larm, hand, smoothstepf(0.355f, 0.415f, ax));
        else                         set_skin_rigid(out_j, out_w, hand);
        return;
    }

    // 6. Stockings & boots follow leg + toes chain
    if (name && (strstr(name, "Stockings") || strstr(name, "Boots"))) {
        if (yn >= 0.44f)       set_skin_blend2(out_j, out_w, uleg, J_HIPS, smoothstepf(0.44f, 0.53f, yn));
        else if (yn >= 0.33f)  set_skin_blend2(out_j, out_w, uleg, tulg, smoothstepf(0.44f, 0.33f, yn) * 0.5f);
        else if (yn >= 0.21f)  set_skin_blend2(out_j, out_w, lleg, uleg, smoothstepf(0.21f, 0.33f, yn));
        else if (yn >= 0.095f) set_skin_rigid(out_j, out_w, lleg);
        else if (yn >= 0.035f) set_skin_blend2(out_j, out_w, foot, lleg, smoothstepf(0.035f, 0.095f, yn));
        else if (zn > 0.030f)  set_skin_blend2(out_j, out_w, foot, toes, smoothstepf(0.030f, 0.055f, zn));
        else                   set_skin_rigid(out_j, out_w, foot);
        return;
    }

    // 7. Organic body & wrap garments: smooth 2-bone blending across joint zones
    if (yn >= 0.875f) {
        set_skin_rigid(out_j, out_w, J_HEAD);
    } else if (yn >= 0.840f && ax < 0.085f) {
        set_skin_blend2(out_j, out_w, J_NECK, J_HEAD, smoothstepf(0.840f, 0.875f, yn));
    } else if (yn >= 0.790f && ax < 0.085f) {
        set_skin_blend2(out_j, out_w, J_UPPER_CHEST, J_NECK, smoothstepf(0.790f, 0.840f, yn));
    } else if (yn >= 0.720f && ax >= arm_start - 0.032f) {
        if (ax < arm_start)               set_skin_blend2(out_j, out_w, J_UPPER_CHEST, shld, smoothstepf(arm_start - 0.032f, arm_start, ax));
        else if (ax < arm_start + 0.062f) set_skin_blend2(out_j, out_w, shld, uarm, smoothstepf(arm_start, arm_start + 0.062f, ax));
        else if (ax < 0.200f)             set_skin_blend2(out_j, out_w, uarm, tuam, smoothstepf(arm_start + 0.062f, 0.200f, ax) * 0.5f);
        else if (ax < 0.290f)             set_skin_blend2(out_j, out_w, uarm, larm, smoothstepf(0.200f, 0.290f, ax));
        else if (ax < 0.355f)             set_skin_rigid(out_j, out_w, larm);
        else if (ax < 0.415f)             set_skin_blend2(out_j, out_w, larm, hand, smoothstepf(0.355f, 0.415f, ax));
        else                              set_skin_rigid(out_j, out_w, hand);
    } else if (yn >= 0.745f) {
        set_skin_rigid(out_j, out_w, J_UPPER_CHEST);
    } else if (yn >= 0.675f) {
        set_skin_blend2(out_j, out_w, J_CHEST, J_UPPER_CHEST, smoothstepf(0.675f, 0.745f, yn));
    } else if (yn >= 0.615f) {
        set_skin_blend2(out_j, out_w, J_SPINE, J_CHEST, smoothstepf(0.615f, 0.675f, yn));
    } else if (yn >= 0.540f) {
        set_skin_blend2(out_j, out_w, J_HIPS, J_SPINE, smoothstepf(0.540f, 0.615f, yn));
    } else if (yn >= 0.450f) {
        set_skin_blend2(out_j, out_w, uleg, J_HIPS, smoothstepf(0.450f, 0.530f, yn));
    } else if (yn >= 0.330f) {
        set_skin_blend2(out_j, out_w, uleg, tulg, smoothstepf(0.450f, 0.330f, yn) * 0.5f);
    } else if (yn >= 0.210f) {
        set_skin_blend2(out_j, out_w, lleg, uleg, smoothstepf(0.210f, 0.330f, yn));
    } else if (yn >= 0.095f) {
        set_skin_rigid(out_j, out_w, lleg);
    } else if (yn >= 0.035f) {
        set_skin_blend2(out_j, out_w, foot, lleg, smoothstepf(0.035f, 0.095f, yn));
    } else if (zn > 0.030f) {
        set_skin_blend2(out_j, out_w, foot, toes, smoothstepf(0.030f, 0.055f, zn));
    } else {
        set_skin_rigid(out_j, out_w, foot);
    }
}

static uint32_t push_vert_skinned(CelMeshSoA* m, CelSubMesh* s, Vec3 p, Vec3 skin_ref_p, Vec3 n, float u, float v) {
    if (m->total_verts >= MAX_SOA_VERTS) return (s->vert_count > 0) ? (s->vert_count - 1) : 0;
    uint32_t gi = m->total_verts++;
    uint32_t li = s->vert_count++;
    m->pos_qx[gi] = (QLength64)((double)p.x * (double)QLEN_ONE_M);
    m->pos_qy[gi] = (QLength64)((double)p.y * (double)QLEN_ONE_M);
    m->pos_qz[gi] = (QLength64)((double)p.z * (double)QLEN_ONE_M);
    m->norm_x[gi] = n.x; m->norm_y[gi] = n.y; m->norm_z[gi] = n.z;
    m->uv_u[gi]   = u;   m->uv_v[gi]   = v;
    auto_skin_vertex(m->char_height_m, s->name, m->obj_prof, skin_ref_p, m->joints[gi], m->weights[gi]);

    // Desafío 10: Analytical NPR Vertex Colors (R=AO, G=ShadowThresh, B=OutlineWidth, A=SpecMask)
    float H = fmaxf(m->char_height_m, 0.1f);
    float yn = p.y / H;
    float ax = fabsf(p.x) / H;
    float outline_w = 1.0f;
    float ao = 0.94f;
    if (strncmp(s->name, "Face_", 5) == 0) {
        outline_w = 0.0f;
        ao = (strcmp(s->name, "Face_OralCavity") == 0) ? 0.15f : 1.0f;
    } else if (strcmp(s->name, "Head_AnimeFace") == 0) {
        outline_w = 0.35f;
        ao = 0.96f - 0.12f * smoothstepf(0.92f, 0.97f, yn) - 0.08f * gaussf(yn, 0.855f, 0.015f);
    } else if (strcmp(s->name, "Body_AnimeSkin") == 0) {
        ao = 0.94f - 0.16f * gaussf(yn, 0.84f, 0.025f)
                   - 0.14f * gaussf(yn, 0.77f, 0.03f) * gaussf(ax, 0.085f, 0.03f)
                   - 0.14f * gaussf(yn, 0.48f, 0.035f) * gaussf(ax, 0.0f, 0.04f);
    }
    if (ao < 0.15f) ao = 0.15f;
    if (ao > 1.0f)  ao = 1.0f;
    float spec = (s->metallic > 0.5f) ? 1.0f : 0.25f;
    m->vcol[gi][0] = (uint16_t)(ao * 65535.0f);
    m->vcol[gi][1] = 32768u;
    m->vcol[gi][2] = (uint16_t)(outline_w * 65535.0f);
    m->vcol[gi][3] = (uint16_t)(spec * 65535.0f);

    if (li == 0) {
        s->min_pos[0] = s->max_pos[0] = p.x;
        s->min_pos[1] = s->max_pos[1] = p.y;
        s->min_pos[2] = s->max_pos[2] = p.z;
    } else {
        if (p.x < s->min_pos[0]) s->min_pos[0] = p.x;
        if (p.y < s->min_pos[1]) s->min_pos[1] = p.y;
        if (p.z < s->min_pos[2]) s->min_pos[2] = p.z;
        if (p.x > s->max_pos[0]) s->max_pos[0] = p.x;
        if (p.y > s->max_pos[1]) s->max_pos[1] = p.y;
        if (p.z > s->max_pos[2]) s->max_pos[2] = p.z;
    }
    return li;
}

static uint32_t push_vert(CelMeshSoA* m, CelSubMesh* s, Vec3 p, Vec3 n, float u, float v) {
    return push_vert_skinned(m, s, p, p, n, u, v);
}

static void push_tri(CelMeshSoA* m, CelSubMesh* s, uint32_t a, uint32_t b, uint32_t c) {
    if (m->total_indices + 3 > MAX_SOA_INDICES) return;
    uint32_t i = m->total_indices;
    m->indices[i + 0] = a; m->indices[i + 1] = b; m->indices[i + 2] = c;
    m->total_indices += 3; s->idx_count += 3;
}

static void push_quad(CelMeshSoA* m, CelSubMesh* s, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    push_tri(m, s, a, b, c);
    push_tri(m, s, a, c, d);
}

// ----------------------------------------------------------------------------
// 5. ANATOMICAL SURFACES (TORSO, HEAD, ARMS, LEGS) + SDF PROXY
// ----------------------------------------------------------------------------

static float eval_obj_torso_r_raw(const ObjBodyProfile* prof, float u, float t) {
    float fu = u - floorf(u);
    if (fu < 0.0f) fu += 1.0f;
    float ft = fminf(fmaxf(t, 0.0f), 1.0f) * (float)(OBJ_PROF_T - 1);
    int it0 = (int)ft;
    int it1 = (it0 + 1 < OBJ_PROF_T) ? (it0 + 1) : it0;
    float at = ft - (float)it0;

    float g = fu * (float)OBJ_PROF_U;
    int iu0 = ((int)floorf(g)) % OBJ_PROF_U;
    if (iu0 < 0) iu0 += OBJ_PROF_U;
    int iu1 = (iu0 + 1) % OBJ_PROF_U;
    float au = g - floorf(g);

    float r00 = prof->torso_r[it0][iu0], r01 = prof->torso_r[it0][iu1];
    float r10 = prof->torso_r[it1][iu0], r11 = prof->torso_r[it1][iu1];
    float r0 = r00 * (1.0f - au) + r01 * au;
    float r1 = r10 * (1.0f - au) + r11 * au;
    return r0 * (1.0f - at) + r1 * at;
}

static Vec3 eval_obj_torso_pt(const ObjBodyProfile* prof, float u, float t, float off_m) {
    float y = prof->H * (0.46f + t * 0.405f);
    float cx = prof_sample_1d(prof->torso_cx, OBJ_PROF_T, t);
    float cz = prof_sample_1d(prof->torso_cz, OBJ_PROF_T, t);
    float r  = eval_obj_torso_r_raw(prof, u, t) + off_m;
    float th = (u - 0.5f) * 2.0f * (float)M_PI;
    return v3(cx + r * sinf(th), y, cz + r * cosf(th));
}

static float obj_torso_back_z(const ObjBodyProfile* prof, float y) {
    if (!prof || !prof->active) return -0.06f;
    float t = (y / fmaxf(prof->H, 0.1f) - 0.46f) / 0.405f;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    float min_z = 1e9f;
    for (int k = -4; k <= 4; k++) {
        float u = (float)k * (1.0f / (float)OBJ_PROF_U);
        Vec3 p = eval_obj_torso_pt(prof, u, t, 0.0f);
        if (p.z < min_z) min_z = p.z;
    }
    return min_z;
}

static void eval_torso(const SemaCharacterIR* ir, const ObjBodyProfile* prof, float u, float t, float off_m, Vec3* out_p, Vec3* out_n) {
    if (prof && prof->active) {
        Vec3 p0 = eval_obj_torso_pt(prof, u, t, 0.0f);
        float du = 1.0f / (float)OBJ_PROF_U;
        float dt = 1.0f / (float)(OBJ_PROF_T - 1);
        float t_lo = fmaxf(0.0f, t - dt), t_hi = fminf(1.0f, t + dt);
        Vec3 pu = v3_sub(eval_obj_torso_pt(prof, u + du, t, 0.0f), eval_obj_torso_pt(prof, u - du, t, 0.0f));
        Vec3 pt = v3_sub(eval_obj_torso_pt(prof, u, t_hi, 0.0f), eval_obj_torso_pt(prof, u, t_lo, 0.0f));
        float th = (u - 0.5f) * 2.0f * (float)M_PI;
        Vec3 rad = v3(sinf(th), 0.0f, cosf(th));
        Vec3 n = v3_norm(v3_cross(pu, pt));
        if (v3_dot(n, rad) < 0.0f) n = v3_scale(n, -1.0f);
        if (n.y > 0.65f) n.y = 0.65f;
        if (n.y < -0.65f) n.y = -0.65f;
        n = v3_norm(n);
        *out_p = v3_add(p0, v3_scale(n, off_m));
        *out_n = n;
        return;
    }

    const float H = qlen_to_f32(ir->height_q);
    const float bust_k = qunit_to_f32(ir->bust_scale);
    const bool is_male = archetype_is_male(ir->archetype);

    static bool az_init = false;
    static float az_sth[65], az_cth[65], az_front[65], az_back[65], az_blobe[65], az_glute[65];
    if (!az_init) {
        for (int k = 0; k < 65; k++) {
            float uu = (float)k / 64.0f;
            float thk = (uu - 0.5f) * 2.0f * (float)M_PI;
            float s = sinf(thk), c = cosf(thk), as = fabsf(s);
            az_sth[k] = s; az_cth[k] = c;
            az_front[k] = fmaxf(0.0f, c); az_back[k] = fmaxf(0.0f, -c);
            az_blobe[k] = expf(-powf((as - 0.40f) / 0.34f, 2.0f)) + 0.40f * expf(-powf(s / 0.28f, 2.0f));
            az_glute[k] = expf(-powf((as - 0.35f) / 0.34f, 2.0f));
        }
        az_init = true;
    }

    float sth, cth, front, back, abs_s, b_lobe, g_lobe;
    float u_idx = u * 64.0f;
    int ki = (int)(u_idx + 0.5f);
    if (ki >= 0 && ki <= 64 && fabsf(u_idx - (float)ki) < 1e-4f) {
        sth = az_sth[ki]; cth = az_cth[ki]; front = az_front[ki]; back = az_back[ki];
        abs_s = fabsf(sth); b_lobe = az_blobe[ki]; g_lobe = az_glute[ki];
    } else {
        float th = (u - 0.5f) * 2.0f * (float)M_PI;
        sth = sinf(th); cth = cosf(th); abs_s = fabsf(sth);
        front = fmaxf(0.0f, cth); back = fmaxf(0.0f, -cth);
        b_lobe = expf(-powf((abs_s - 0.40f) / 0.34f, 2.0f)) + 0.40f * expf(-powf(sth / 0.28f, 2.0f));
        g_lobe = expf(-powf((abs_s - 0.35f) / 0.34f, 2.0f));
    }

    float y = H * (0.455f + t * 0.430f);
    float pelvis_taper = smoothstepf(0.0f, 0.14f, t);
    float rx_hip   = (is_male ? 0.017f : 0.0325f) * H * gaussf(t, 0.15f, 0.17f);
    float rx_waist = (is_male ? 0.060f : 0.0470f) * H;
    float rx_rib   = (is_male ? 0.028f : 0.0215f) * H * smoothstepf(0.42f, 0.76f, t) * (1.0f - smoothstepf(0.84f, 0.94f, t));
    float rx_shld  = (is_male ? 0.041f : 0.0250f) * H * gaussf(t, 0.795f, 0.055f) * (0.35f + 0.65f * abs_s);
    float rx_neck  = (is_male ? 0.0205f : 0.0168f) * H;

    float rz_hip   = (is_male ? 0.010f : 0.013f) * H * gaussf(t, 0.15f, 0.16f);
    float rz_waist = (is_male ? 0.043f : 0.0365f) * H;
    float rz_rib   = (is_male ? 0.018f : 0.014f) * H * smoothstepf(0.42f, 0.74f, t) * (1.0f - smoothstepf(0.83f, 0.93f, t));
    float rz_neck  = (is_male ? 0.0205f : 0.0168f) * H;

    float nb = smoothstepf(0.815f, 0.925f, t);
    float rx_body = (rx_waist + rx_hip + rx_rib + rx_shld) * (0.90f + 0.10f * pelvis_taper);
    float rz_body = (rz_waist + rz_hip + rz_rib) * (0.88f + 0.12f * pelvis_taper);
    y += 0.015f * H * (1.0f - abs_s) * (1.0f - pelvis_taper);

    float rx = (1.0f - nb) * rx_body + nb * rx_neck;
    float rz = (1.0f - nb) * rz_body + nb * rz_neck;

    float sp_z = H * (0.008f * gaussf(t, 0.46f, 0.16f) - 0.004f * gaussf(t, 0.16f, 0.14f));
    float bust_amp = is_male ? 0.008f : (0.016f + 0.032f * bust_k);
    float bust_z = H * bust_amp * gaussf(t, 0.675f, 0.082f) * front * b_lobe * (1.0f - nb);
    float glute_amp = is_male ? 0.009f : 0.014f;
    float glute_z = H * glute_amp * gaussf(t, 0.16f, 0.11f) * back * g_lobe * pelvis_taper;

    Vec3 p0 = v3(rx * sth, y, sp_z + rz * cth + bust_z - glute_z);
    float trap_ny = (t > 0.78f && t < 0.94f) ? (0.45f * (1.0f - nb)) : (0.10f * (0.50f - t));
    Vec3 n = v3_norm(v3(sth / fmaxf(rx, 0.001f), trap_ny / fmaxf(H, 0.1f) * 0.08f, cth / fmaxf(rz, 0.001f)));
    *out_p = v3_add(p0, v3_scale(n, off_m));
    *out_n = n;
}

static void eval_anime_head(float H, float u_az, float v_el, float off_m, Vec3* out_p, Vec3* out_n) {
    Vec3 center = v3(0.0f, H * 0.928f, H * 0.005f);
    float phi = (v_el - 0.5f) * (float)M_PI;
    float th  = (u_az - 0.5f) * 2.0f * (float)M_PI;
    float cphi = cosf(phi), sphi = sinf(phi);
    float sth = sinf(th),   cth  = cosf(th);

    // Sleek V-tapered HoYoverse heart jawline + ears + occipital depth inside [0.90, 0.94]
    float rx = H * 0.0620f, ry = H * 0.0725f, rz = H * 0.0620f;
    float lower = smoothstepf(0.05f, -0.82f, sphi);
    float front = fmaxf(0.0f, cth);
    float jaw_x = 1.0f - 0.44f * powf(lower, 1.15f) * (0.30f + 0.70f * front);
    float jaw_z = 1.0f - 0.30f * lower;
    float cheek = H * 0.0040f * front * gaussf(sphi, -0.18f, 0.24f) * expf(-powf((fabsf(sth) - 0.56f) / 0.30f, 2.0f));
    float chin_point = H * 0.0068f * front * gaussf(sphi, -0.80f, 0.16f) * expf(-powf(sth / 0.24f, 2.0f));
    float occip_vol = H * 0.0085f * fmaxf(0.0f, -cth) * gaussf(sphi, 0.12f, 0.42f);
    // Subtle Ricketts E-line anime nose bridge & tip
    float nose_tip = H * 0.0036f * front * gaussf(sphi, -0.15f, 0.085f) * expf(-powf(sth / 0.085f, 2.0f));
    // Stylized lateral anime ears (pinna)
    float ear_k = gaussf(fabsf(th), 1.52f, 0.14f) * gaussf(sphi, -0.06f, 0.14f);
    float ear_x = (sth >= 0.0f ? 1.0f : -1.0f) * H * 0.0058f * ear_k;

    Vec3 local = v3(rx * jaw_x * cphi * sth + cheek * (sth >= 0.0f ? 0.5f : -0.5f) + ear_x,
                    ry * sphi,
                    rz * jaw_z * cphi * cth + chin_point + nose_tip - occip_vol);
    // Front-biased anime SDF normals: decouples micro-geometry from smooth cheek/chin lighting
    Vec3 geo_n = v3_norm(v3(cphi * sth, sphi * 0.88f, cphi * cth + 0.10f * front));
    Vec3 front_sdf_n = v3_norm(v3(0.30f * sth, 0.22f * sphi, 1.0f));
    float front_mask = smoothstepf(0.08f, 0.62f, cth) * (1.0f - smoothstepf(0.38f, 0.82f, fabsf(sphi)));
    float nose_keep = 1.0f - 0.65f * gaussf(sth, 0.0f, 0.055f) * gaussf(sphi, -0.16f, 0.075f);
    float blend = 0.72f * front_mask * nose_keep;
    Vec3 n = v3_norm(v3_add(v3_scale(geo_n, 1.0f - blend), v3_scale(front_sdf_n, blend)));
    *out_p = v3_add(center, v3_add(local, v3_scale(n, off_m)));
    *out_n = n;
}

static float eval_obj_head_r(const ObjBodyProfile* prof, float u_az, float v_el) {
    float fu = u_az - floorf(u_az);
    if (fu < 0.0f) fu += 1.0f;
    float fv = fminf(fmaxf(v_el, 0.0f), 1.0f) * (float)(OBJ_HEAD_V - 1);
    int iv0 = (int)fv;
    int iv1 = (iv0 + 1 < OBJ_HEAD_V) ? (iv0 + 1) : iv0;
    float av = fv - (float)iv0;

    float g = fu * (float)OBJ_HEAD_U;
    int iu0 = ((int)floorf(g)) % OBJ_HEAD_U;
    if (iu0 < 0) iu0 += OBJ_HEAD_U;
    int iu1 = (iu0 + 1) % OBJ_HEAD_U;
    float au = g - floorf(g);

    float r00 = prof->head_r[iv0][iu0], r01 = prof->head_r[iv0][iu1];
    float r10 = prof->head_r[iv1][iu0], r11 = prof->head_r[iv1][iu1];
    return (r00 * (1.0f - au) + r01 * au) * (1.0f - av) + (r10 * (1.0f - au) + r11 * au) * av;
}

static void eval_active_head(const ObjBodyProfile* prof, float H, float u_az, float v_el, float off_m, Vec3* out_p, Vec3* out_n) {
    if (!prof || !prof->active) {
        eval_anime_head(H, u_az, v_el, off_m, out_p, out_n);
        return;
    }
    float phi = (v_el - 0.5f) * (float)M_PI;
    float th  = (u_az - 0.5f) * 2.0f * (float)M_PI;
    float cphi = cosf(phi), sphi = sinf(phi);
    float sth = sinf(th),   cth  = cosf(th);
    Vec3 dir = v3_norm(v3(cphi * sth, sphi, cphi * cth));
    float r = eval_obj_head_r(prof, u_az, v_el) + off_m;
    *out_p = v3_add(prof->head_center, v3_scale(dir, r));
    *out_n = dir;
}

static float obj_head_front_z(const ObjBodyProfile* prof, float x, float y) {
    float rx = fmaxf(prof->head_rx, 0.02f);
    float hy = fmaxf(prof->head_y_max - prof->head_y_min, 0.02f);
    float fx = fminf(fmaxf((x + rx) / (2.0f * rx), 0.0f), 1.0f) * (float)(OBJ_FACE_G - 1);
    float fy = fminf(fmaxf((y - prof->head_y_min) / hy, 0.0f), 1.0f) * (float)(OBJ_FACE_G - 1);
    int ix0 = (int)fx, iy0 = (int)fy;
    int ix1 = (ix0 + 1 < OBJ_FACE_G) ? (ix0 + 1) : ix0;
    int iy1 = (iy0 + 1 < OBJ_FACE_G) ? (iy0 + 1) : iy0;
    // Max over 2x2 neighborhood keeps facial features proud of recessed eye sockets
    float z = prof->head_front_z[iy0][ix0];
    if (prof->head_front_z[iy0][ix1] > z) z = prof->head_front_z[iy0][ix1];
    if (prof->head_front_z[iy1][ix0] > z) z = prof->head_front_z[iy1][ix0];
    if (prof->head_front_z[iy1][ix1] > z) z = prof->head_front_z[iy1][ix1];
    return z;
}

static float sdf_upper_body_proxy(const ObjBodyProfile* prof, float H, Vec3 p, Vec3* out_grad) {
    if (prof && prof->active) {
        Vec3 hc = prof->head_center;
        float hrx = fmaxf(prof->head_rx, H * 0.06f);
        float hry = fmaxf(prof->head_ry, H * 0.07f);
        float hrz = fmaxf(prof->head_rz, H * 0.06f);
        Vec3 dh = v3((p.x - hc.x) / hrx, (p.y - hc.y) / hry, (p.z - hc.z) / hrz);
        float d_head = (v3_len(dh) - 1.0f) * hrx;

        float t = fminf(fmaxf((p.y / fmaxf(H, 0.1f) - 0.46f) / 0.405f, 0.0f), 1.0f);
        float cx = prof_sample_1d(prof->torso_cx, OBJ_PROF_T, t);
        float cz = prof_sample_1d(prof->torso_cz, OBJ_PROF_T, t);
        float yc = H * (0.46f + t * 0.405f);
        float th = atan2f(p.x - cx, p.z - cz);
        float u  = th / (2.0f * (float)M_PI) + 0.5f;
        float tr = eval_obj_torso_r_raw(prof, u, t);
        Vec3 tc = v3(cx, yc, cz);
        float d_torso = v3_len(v3_sub(p, tc)) - tr;

        if (d_head < d_torso) { *out_grad = v3_norm(v3_sub(p, hc)); return d_head; }
        *out_grad = v3_norm(v3_sub(p, tc));
        return d_torso;
    }

    Vec3 hc = v3(0.0f, H * 0.928f, H * 0.004f);
    Vec3 dh = v3((p.x - hc.x) / (H * 0.068f), (p.y - hc.y) / (H * 0.075f), (p.z - hc.z) / (H * 0.073f));
    float d_head = (v3_len(dh) - 1.0f) * (H * 0.068f);

    float y_clamped = fminf(fmaxf(p.y, H * 0.55f), H * 0.87f);
    float torso_r = (p.y > H * 0.82f) ? (H * 0.036f) : (H * 0.076f);
    Vec3 tc = v3(0.0f, y_clamped, -H * 0.005f);
    float d_torso = v3_len(v3_sub(p, tc)) - torso_r;

    if (d_head < d_torso) { *out_grad = v3_norm(v3_sub(p, hc)); return d_head; }
    *out_grad = v3_norm(v3_sub(p, tc));
    return d_torso;
}

static void eval_anime_leg_section(
    float H, bool is_male, int side, float t_leg,
    float* out_y, float* out_cx, float* out_cz,
    float* out_rx, float* out_rz_f, float* out_rz_b
) {
    float limb_k = is_male ? 1.06f : 1.00f;
    float y = H * (0.004f + t_leg * 0.506f);
    float top_tuck = smoothstepf(0.86f, 1.00f, t_leg);
    float stance = smoothstepf(0.35f, 0.88f, t_leg);
    float cx_raw = H * ((is_male ? 0.0415f : 0.0390f) * stance + 0.0365f * (1.0f - stance));
    float cx = (float)side * cx_raw * (1.0f - 0.16f * top_tuck);
    float cz = H * (0.0055f * gaussf(t_leg, 0.72f, 0.15f)
                    - 0.0065f * gaussf(t_leg, 0.86f, 0.10f)
                    - 0.0025f * gaussf(t_leg, 0.47f, 0.08f)
                    - 0.0065f * gaussf(t_leg, 0.31f, 0.11f));

    float thigh     = H * 0.0195f * limb_k * smoothstepf(0.45f, 0.84f, t_leg);
    float sub_glute = H * 0.0050f * limb_k * gaussf(t_leg, 0.84f, 0.11f);
    float knee_f    = H * 0.0032f * limb_k * gaussf(t_leg, 0.48f, 0.045f);
    float calf_x    = H * 0.0085f * limb_k * gaussf(t_leg, 0.33f, 0.12f);
    float calf_zb   = H * 0.0135f * limb_k * gaussf(t_leg, 0.32f, 0.12f);
    float ankle     = H * 0.0155f * limb_k;

    float z_toe  = (t_leg < 0.085f) ? H * 0.048f * powf(1.0f - t_leg / 0.085f, 1.35f) : 0.0f;
    float z_heel = (t_leg < 0.085f) ? H * 0.008f * (1.0f - t_leg / 0.085f) : 0.0f;

    float tuck_s = 1.0f - 0.34f * top_tuck;
    *out_y = y; *out_cx = cx; *out_cz = cz;
    *out_rx   = (ankle + thigh + calf_x) * tuck_s;
    *out_rz_f = (ankle + thigh + knee_f + calf_x * 0.45f + z_toe) * tuck_s;
    *out_rz_b = (ankle + thigh + sub_glute + calf_zb + z_heel) * tuck_s;
}

static uint32_t find_ir_gold_hex(const SemaCharacterIR* ir) {
    if (ir) {
        for (uint32_t i = 0; i < ir->layer_count; i++) {
            if (ir->layers[i].has_gold_trim && ir->layers[i].trim_color_hex != 0u)
                return ir->layers[i].trim_color_hex;
        }
    }
    return 0xF4C465u;
}

static void build_limbwear_only(CelMeshSoA* mesh, const SemaCharacterIR* ir, const ObjBodyProfile* prof) {
    const float H = qlen_to_f32(ir->height_q);
    const bool is_male = archetype_is_male(ir->archetype);
    const uint32_t seg_u = 20;
    const bool use_prof = (prof && prof->active);
    const uint32_t gold_hex = find_ir_gold_hex(ir);

    // --- Draped Bell Puff Sleeves (snug upper bicep cuff -> flared fluted wrist cuff) ---
    if (ir->has_sleeves) {
        CelSubMesh* slv = begin_submesh(mesh, "Sleeves_DetachedPuff", ir->sleeves_color_hex, 0.38f, 0.05f);
        slv->fabric_dna = ir->sleeves_dna;
        for (int side = -1; side <= 1; side += 2) {
            uint32_t base = slv->vert_count;
            float x0 = (float)side * H * 0.165f;
            float x1 = (float)side * H * (use_prof ? 0.386f : 0.392f);
            float end_y[2] = {0,0}, end_z[2] = {0,0}, end_r[2] = {0,0}, end_x[2] = {x0, x1};
            for (uint32_t iv = 0; iv <= 18; iv++) {
                float t = (float)iv / 18.0f;
                float x = x0 + (x1 - x0) * t;
                float y_c = H * 0.785f - H * 0.008f * t - H * 0.020f * powf(t, 1.35f);
                float z_c = 0.0f;
                float flare_bell = powf(smoothstepf(0.45f, 1.0f, t), 1.35f);
                float ry = H * (0.0252f + 0.0020f * sinf(t * (float)M_PI) + 0.0155f * flare_bell);
                float rz = ry * 0.94f;
                if (use_prof) {
                    float tx = (fabsf(x) / fmaxf(H, 0.1f) - 0.15f) / 0.27f;
                    y_c = prof_sample_1d(prof->arm_cy, OBJ_ARM_X, tx) - H * 0.010f * powf(t, 1.4f);
                    z_c = prof_sample_1d(prof->arm_cz, OBJ_ARM_X, tx);
                    float base_r = fmaxf(prof_sample_1d(prof->arm_ry, OBJ_ARM_X, tx),
                                         prof_sample_1d(prof->arm_rz, OBJ_ARM_X, tx));
                    float puff = base_r + 0.0050f + H * (0.009f * sinf(t * (float)M_PI) + 0.019f * powf(t, 1.9f));
                    ry = puff; rz = puff * 0.94f;
                }
                if (iv == 0)  { end_y[0] = y_c; end_z[0] = z_c; end_r[0] = ry; }
                if (iv == 18) { end_y[1] = y_c; end_z[1] = z_c; end_r[1] = ry; }
                float flute_amp = H * 0.0028f * powf(t, 1.4f);
                for (uint32_t iu = 0; iu <= seg_u; iu++) {
                    float u = (float)iu / (float)seg_u;
                    float th = u * 2.0f * (float)M_PI;
                    float fl = flute_amp * sinf(6.0f * th);
                    Vec3 n = v3_norm(v3(0.0f, sinf(th), cosf(th)));
                    Vec3 p = v3(x, y_c + (ry + fl) * sinf(th), z_c + (rz + fl) * cosf(th));
                    push_vert(mesh, slv, p, n, u, t);
                }
            }
            for (uint32_t iv = 0; iv < 18; iv++) {
                for (uint32_t iu = 0; iu < seg_u; iu++) {
                    uint32_t a = base + iv * (seg_u + 1) + iu;
                    if (side > 0) push_quad(mesh, slv, a, a + 1, a + seg_u + 2, a + seg_u + 1);
                    else          push_quad(mesh, slv, a, a + seg_u + 1, a + seg_u + 2, a + 1);
                }
            }
            // Closed inward cuff caps at mid_bicep (e=0) & wrist (e=1) so side views look finished
            for (int e = 0; e < 2; e++) {
                uint32_t rbase = slv->vert_count;
                float r_out = end_r[e];
                float r_in  = fmaxf(0.009f * H, (e == 0) ? (r_out - 0.006f * H) : (H * 0.014f));
                float nx_cap = (e == 0) ? (-(float)side) : ((float)side);
                for (uint32_t iu = 0; iu <= seg_u; iu++) {
                    float u = (float)iu / (float)seg_u;
                    float th = u * 2.0f * (float)M_PI;
                    Vec3 n_cap = v3_norm(v3(nx_cap * 0.92f, 0.35f * sinf(th), 0.35f * cosf(th)));
                    push_vert(mesh, slv, v3(end_x[e], end_y[e] + r_out * sinf(th), end_z[e] + r_out * cosf(th)), n_cap, u, 0.0f);
                    push_vert(mesh, slv, v3(end_x[e], end_y[e] + r_in  * sinf(th), end_z[e] + r_in  * cosf(th)), n_cap, u, 1.0f);
                }
                for (uint32_t iu = 0; iu < seg_u; iu++) {
                    uint32_t a = rbase + iu * 2;
                    if ((side > 0 && e == 1) || (side < 0 && e == 0))
                        push_quad(mesh, slv, a, a + 2, a + 3, a + 1);
                    else
                        push_quad(mesh, slv, a, a + 1, a + 3, a + 2);
                }
            }
        }
        // Contiguous Sleeves_GoldTrim submesh (bicep & wrist cuff bands)
        CelSubMesh* strim = begin_submesh(mesh, "Sleeves_GoldTrim", gold_hex, 0.22f, 0.88f);
        static const float band_t[2][2] = { {0.00f, 0.04f}, {0.92f, 0.96f} };
        for (int side = -1; side <= 1; side += 2) {
            float x0 = (float)side * H * 0.165f;
            float x1 = (float)side * H * (use_prof ? 0.386f : 0.392f);
            for (int bi = 0; bi < 2; bi++) {
                uint32_t tb = strim->vert_count;
                for (int iv = 0; iv < 2; iv++) {
                    float t = band_t[bi][iv];
                    float x = x0 + (x1 - x0) * t;
                    float y_c = H * 0.785f - H * 0.008f * t - H * 0.020f * powf(t, 1.35f);
                    float z_c = 0.0f;
                    float flare_bell = powf(smoothstepf(0.45f, 1.0f, t), 1.35f);
                    float ry = H * (0.0252f + 0.0020f * sinf(t * (float)M_PI) + 0.0155f * flare_bell) + 0.0014f * H;
                    float rz = ry * 0.94f;
                    if (use_prof) {
                        float tx = (fabsf(x) / fmaxf(H, 0.1f) - 0.15f) / 0.27f;
                        y_c = prof_sample_1d(prof->arm_cy, OBJ_ARM_X, tx) - H * 0.010f * powf(t, 1.4f);
                        z_c = prof_sample_1d(prof->arm_cz, OBJ_ARM_X, tx);
                        float base_r = fmaxf(prof_sample_1d(prof->arm_ry, OBJ_ARM_X, tx),
                                             prof_sample_1d(prof->arm_rz, OBJ_ARM_X, tx));
                        float puff = base_r + 0.0050f + H * (0.009f * sinf(t * (float)M_PI) + 0.019f * powf(t, 1.9f)) + 0.0014f * H;
                        ry = puff; rz = puff * 0.94f;
                    }
                    float flute_amp = H * 0.0028f * powf(t, 1.4f);
                    for (uint32_t iu = 0; iu <= seg_u; iu++) {
                        float u = (float)iu / (float)seg_u;
                        float th = u * 2.0f * (float)M_PI;
                        float fl = flute_amp * sinf(6.0f * th);
                        Vec3 n = v3_norm(v3(0.0f, sinf(th), cosf(th)));
                        push_vert(mesh, strim, v3(x, y_c + (ry + fl) * sinf(th), z_c + (rz + fl) * cosf(th)), n, u, (float)iv);
                    }
                }
                for (uint32_t iu = 0; iu < seg_u; iu++) {
                    uint32_t a = tb + iu;
                    if (side > 0) push_quad(mesh, strim, a, a + 1, a + seg_u + 2, a + seg_u + 1);
                    else          push_quad(mesh, strim, a, a + seg_u + 1, a + seg_u + 2, a + 1);
                }
            }
        }
    }

    // --- Sculpted Heeled Boots (shared S-curve leg contour + V-notch cuff + gold cuff trim + arched heel block) ---
    if (ir->has_boots) {
        CelSubMesh* boot = begin_submesh(mesh, "Footwear_HeeledBoots", ir->boots_color_hex, 0.36f, 0.12f);
        boot->fabric_dna = ir->boots_dna;
        float top_y_s[2] = {0,0}, top_cx_s[2] = {0,0}, top_cz_s[2] = {0,0};
        float top_rx_s[2] = {0,0}, top_rzf_s[2] = {0,0}, top_rzb_s[2] = {0,0};
        for (int si = 0; si < 2; si++) {
            int side = (si == 0) ? -1 : 1;
            uint32_t base = boot->vert_count;
            float top_y = 0.0f, top_cx = 0.0f, top_cz = 0.0f, top_rx = 0.0f, top_rzf = 0.0f, top_rzb = 0.0f;
            for (uint32_t iv = 0; iv <= 18; iv++) {
                float t = (float)iv / 18.0f;
                float t_leg = t * ir->boots_height_norm;
                float y = 0.0f, cx = 0.0f, cz = 0.0f, rx = 0.0f, rz_f = 0.0f, rz_b = 0.0f;
                if (use_prof) {
                    y = H * (t_leg * 0.48f);
                    float ty = (y / fmaxf(H, 0.1f) - 0.05f) / 0.42f;
                    cx = (float)side * prof_sample_1d(prof->leg_abs_cx, OBJ_LEG_T, ty);
                    cz = prof_sample_1d(prof->leg_cz, OBJ_LEG_T, ty);
                    float lrx = prof_sample_1d(prof->leg_rx, OBJ_LEG_T, ty) + 0.0085f;
                    float lrz = prof_sample_1d(prof->leg_rz, OBJ_LEG_T, ty) + 0.0085f;
                    float foot_k = 1.0f - smoothstepf(0.030f * H, 0.090f * H, y);
                    float fcz = 0.5f * (prof->foot_z_min + prof->foot_z_max);
                    float frz = 0.5f * (prof->foot_z_max - prof->foot_z_min) + 0.011f;
                    cz = cz * (1.0f - foot_k) + fcz * foot_k;
                    rx = lrx;
                    rz_f = lrz * (1.0f - foot_k) + frz * foot_k;
                    rz_b = rz_f;
                } else {
                    eval_anime_leg_section(H, is_male, side, t_leg, &y, &cx, &cz, &rx, &rz_f, &rz_b);
                    float cuff_flare = H * 0.0038f * smoothstepf(0.80f, 1.0f, t);
                    rx += 0.0045f + cuff_flare;
                    rz_f += 0.0045f + cuff_flare;
                    rz_b += 0.0045f + cuff_flare;
                    if (y < 0.002f * H) y = 0.002f * H;
                }
                if (iv == 18) { top_y = y; top_cx = cx; top_cz = cz; top_rx = rx; top_rzf = rz_f; top_rzb = rz_b; }
                for (uint32_t iu = 0; iu <= seg_u; iu++) {
                    float u = (float)iu / (float)seg_u;
                    float th = u * 2.0f * (float)M_PI;
                    float sth = sinf(th), cth = cosf(th);
                    float rz = (cth > 0.0f) ? rz_f : rz_b;
                    float y_mod = y + (iv == 18 ? (H * 0.008f * fmaxf(0.0f, cth)) : 0.0f);
                    Vec3 n = v3_norm(v3(sth / fmaxf(rx, 0.001f), 0.0f, cth / fmaxf(rz, 0.001f)));
                    uint32_t li = push_vert(mesh, boot, v3(cx + rx * sth, y_mod, cz + rz * cth), n, u, t);
                    if (y_mod < 0.022f * H) {
                        mesh->vcol[boot->vert_offset + li][0] = (uint16_t)(0.50f * 65535.0f);
                    }
                }
            }
            for (uint32_t iv = 0; iv < 18; iv++) {
                for (uint32_t iu = 0; iu < seg_u; iu++) {
                    uint32_t a = base + iv * (seg_u + 1) + iu;
                    push_quad(mesh, boot, a, a + seg_u + 1, a + seg_u + 2, a + 1);
                }
            }
            top_y_s[si] = top_y; top_cx_s[si] = top_cx; top_cz_s[si] = top_cz;
            top_rx_s[si] = top_rx; top_rzf_s[si] = top_rzf; top_rzb_s[si] = top_rzb;
            // Top cuff bevel rim closing gap toward leg
            uint32_t rbase = boot->vert_count;
            float rx_in = fmaxf(0.010f * H, top_rx - 0.0048f * H);
            float rzf_in = fmaxf(0.010f * H, top_rzf - 0.0048f * H);
            float rzb_in = fmaxf(0.010f * H, top_rzb - 0.0048f * H);
            for (uint32_t iu = 0; iu <= seg_u; iu++) {
                float u = (float)iu / (float)seg_u;
                float th = u * 2.0f * (float)M_PI;
                float sth = sinf(th), cth = cosf(th);
                float rzo = (cth > 0.0f) ? top_rzf : top_rzb;
                float rzi = (cth > 0.0f) ? rzf_in  : rzb_in;
                float y_mod = top_y + H * 0.008f * fmaxf(0.0f, cth);
                Vec3 n_cap = v3_norm(v3(0.25f * sth, 0.94f, 0.25f * cth));
                push_vert(mesh, boot, v3(top_cx + top_rx * sth, y_mod, top_cz + rzo * cth), n_cap, u, 0.0f);
                push_vert(mesh, boot, v3(top_cx + rx_in  * sth, y_mod, top_cz + rzi * cth), n_cap, u, 1.0f);
            }
            for (uint32_t iu = 0; iu < seg_u; iu++) {
                uint32_t a = rbase + iu * 2;
                push_quad(mesh, boot, a, a + 1, a + 3, a + 2);
            }
            // Sculpted heel block resting on y = 0.002*H (non-OBJ procedural mode)
            if (!use_prof) {
                float hy0 = 0.002f * H, hy1 = H * 0.032f;
                float hcx = (float)side * H * 0.0365f, hcz = -H * 0.015f;
                float hrx = H * 0.012f, hrz = H * 0.013f;
                uint32_t hbase = boot->vert_count;
                for (uint32_t iu = 0; iu <= 8; iu++) {
                    float th = (float)iu / 8.0f * 2.0f * (float)M_PI;
                    Vec3 n = v3_norm(v3(sinf(th), 0.0f, cosf(th)));
                    push_vert(mesh, boot, v3(hcx + hrx * sinf(th), hy0, hcz + hrz * cosf(th)), n, (float)iu / 8.0f, 0.0f);
                    push_vert(mesh, boot, v3(hcx + hrx * sinf(th), hy1, hcz + hrz * cosf(th)), n, (float)iu / 8.0f, 1.0f);
                }
                for (uint32_t iu = 0; iu < 8; iu++) {
                    uint32_t a = hbase + iu * 2;
                    push_quad(mesh, boot, a, a + 2, a + 3, a + 1);
                }
            }
        }
        // Contiguous Footwear_GoldTrim submesh (V-notch gold cuff band around top boot rims)
        CelSubMesh* btrim = begin_submesh(mesh, "Footwear_GoldTrim", gold_hex, 0.22f, 0.88f);
        for (int si = 0; si < 2; si++) {
            uint32_t gbase = btrim->vert_count;
            for (int iv = 0; iv < 2; iv++) {
                float dy = (iv == 0) ? (-0.0085f * H) : (0.0010f * H);
                for (uint32_t iu = 0; iu <= seg_u; iu++) {
                    float u = (float)iu / (float)seg_u;
                    float th = u * 2.0f * (float)M_PI;
                    float sth = sinf(th), cth = cosf(th);
                    float rzo = ((cth > 0.0f) ? top_rzf_s[si] : top_rzb_s[si]) + 0.0016f * H;
                    float rxo = top_rx_s[si] + 0.0016f * H;
                    float y_mod = top_y_s[si] + H * 0.008f * fmaxf(0.0f, cth) + dy;
                    Vec3 n = v3_norm(v3(sth / fmaxf(rxo, 0.001f), 0.0f, cth / fmaxf(rzo, 0.001f)));
                    push_vert(mesh, btrim, v3(top_cx_s[si] + rxo * sth, y_mod, top_cz_s[si] + rzo * cth), n, u, (float)iv);
                }
            }
            for (uint32_t iu = 0; iu < seg_u; iu++) {
                uint32_t a = gbase + iu;
                push_quad(mesh, btrim, a, a + seg_u + 1, a + seg_u + 2, a + 1);
            }
        }
    }

    // --- Thigh-High Stockings (shared S-curve leg contour + scalloped garter rim) ---
    if (ir->has_stockings) {
        CelSubMesh* stk = begin_submesh(mesh, "Legwear_Stockings", ir->stockings_color_hex, 0.52f, 0.03f);
        stk->fabric_dna = ir->stockings_dna;
        for (int side = -1; side <= 1; side += 2) {
            uint32_t base = stk->vert_count;
            float top_y = 0.0f, top_cx = 0.0f, top_cz = 0.0f, top_rx = 0.0f, top_rzf = 0.0f, top_rzb = 0.0f;
            const float t_span = is_male ? 0.91f : 0.69f;
            for (uint32_t iv = 0; iv <= 22; iv++) {
                float t = 0.08f + ((float)iv / 22.0f) * t_span;
                float y = 0.0f, cx = 0.0f, cz = 0.0f, rx = 0.0f, rz_f = 0.0f, rz_b = 0.0f;
                if (use_prof) {
                    y = H * (0.01f + t * 0.48f);
                    float ty = (y / fmaxf(H, 0.1f) - 0.05f) / 0.42f;
                    cx = (float)side * prof_sample_1d(prof->leg_abs_cx, OBJ_LEG_T, ty);
                    cz = prof_sample_1d(prof->leg_cz, OBJ_LEG_T, ty);
                    rx = prof_sample_1d(prof->leg_rx, OBJ_LEG_T, ty) + 0.0055f;
                    rz_f = rz_b = prof_sample_1d(prof->leg_rz, OBJ_LEG_T, ty) + 0.0055f;
                } else {
                    eval_anime_leg_section(H, is_male, side, t, &y, &cx, &cz, &rx, &rz_f, &rz_b);
                    float pad = is_male ? 0.0040f : 0.0024f;
                    rx += pad; rz_f += pad; rz_b += pad;
                }
                if (iv == 22) { top_y = y; top_cx = cx; top_cz = cz; top_rx = rx; top_rzf = rz_f; top_rzb = rz_b; }
                for (uint32_t iu = 0; iu <= seg_u; iu++) {
                    float u = (float)iu / (float)seg_u;
                    float th = u * 2.0f * (float)M_PI;
                    float sth = sinf(th), cth = cosf(th);
                    float rz = (cth > 0.0f) ? rz_f : rz_b;
                    float scallop = (!is_male && iv == 22) ? (H * 0.0032f * fabsf(sinf(3.0f * th))) : 0.0f;
                    Vec3 n = v3_norm(v3(sth / fmaxf(rx, 0.001f), 0.0f, cth / fmaxf(rz, 0.001f)));
                    push_vert(mesh, stk, v3(cx + rx * sth, y + scallop, cz + rz * cth), n, u, (float)iv / 22.0f);
                }
            }
            for (uint32_t iv = 0; iv < 22; iv++)
                for (uint32_t iu = 0; iu < seg_u; iu++) {
                    uint32_t a = base + iv * (seg_u + 1) + iu;
                    push_quad(mesh, stk, a, a + seg_u + 1, a + seg_u + 2, a + 1);
                }
            // Subtle garter rim closing top edge toward thigh (flat waistband edge for male trousers)
            uint32_t rbase = stk->vert_count;
            float rx_in = fmaxf(0.012f * H, top_rx - 0.0028f * H);
            float rzf_in = fmaxf(0.012f * H, top_rzf - 0.0028f * H);
            float rzb_in = fmaxf(0.012f * H, top_rzb - 0.0028f * H);
            for (uint32_t iu = 0; iu <= seg_u; iu++) {
                float u = (float)iu / (float)seg_u;
                float th = u * 2.0f * (float)M_PI;
                float sth = sinf(th), cth = cosf(th);
                float rzo = (cth > 0.0f) ? top_rzf : top_rzb;
                float rzi = (cth > 0.0f) ? rzf_in  : rzb_in;
                float scallop = is_male ? 0.0f : (H * 0.0032f * fabsf(sinf(3.0f * th)));
                Vec3 n_cap = v3_norm(v3(0.25f * sth, 0.94f, 0.25f * cth));
                push_vert(mesh, stk, v3(top_cx + top_rx * sth, top_y + scallop, top_cz + rzo * cth), n_cap, u, 0.0f);
                push_vert(mesh, stk, v3(top_cx + rx_in  * sth, top_y + scallop, top_cz + rzi * cth), n_cap, u, 1.0f);
            }
            for (uint32_t iu = 0; iu < seg_u; iu++) {
                uint32_t a = rbase + iu * 2;
                push_quad(mesh, stk, a, a + 1, a + 3, a + 2);
            }
        }
    }
}

// M4 + v1.5: Horn-free T-Pose Arms, Articulated 5-Finger Hands, S-Curve Anime Legs
static void build_limbs_and_limbwear(CelMeshSoA* mesh, const SemaCharacterIR* ir, CelSubMesh* body_sub) {
    const float H = qlen_to_f32(ir->height_q);
    const bool is_male = archetype_is_male(ir->archetype);
    const float limb_k = is_male ? 1.08f : 1.00f;
    const uint32_t seg_u = 20, seg_v = 24;

    // --- 1. T-Pose Arms (nested cleanly inside shoulder shelf — ZERO upward horns!) ---
    for (int side = -1; side <= 1; side += 2) {
        uint32_t base = body_sub->vert_count;
        float x0 = (float)side * H * (is_male ? 0.088f : 0.072f);
        float x1 = (float)side * H * 0.418f; // palm end
        for (uint32_t iv = 0; iv <= seg_v; iv++) {
            float t = (float)iv / (float)seg_v;
            float x = x0 + (x1 - x0) * t;
            float deltoid = H * 0.0075f * limb_k * gaussf(t, 0.10f, 0.08f);
            float elbow_pinch = -H * 0.0035f * limb_k * gaussf(t, 0.46f, 0.08f);
            float forearm_swell = H * 0.0025f * limb_k * gaussf(t, 0.60f, 0.10f);
            float r_base = H * (0.0210f * limb_k * (1.0f - 0.36f * smoothstepf(0.0f, 0.84f, t)));
            float r_arm = r_base + deltoid + elbow_pinch + forearm_swell;
            float ry = (t > 0.85f) ? r_arm * 0.52f : r_arm;
            float rz = (t > 0.85f) ? r_arm * 1.22f : r_arm;
            float y_c = H * (0.792f - 0.010f * smoothstepf(0.0f, 0.25f, t) - 0.005f * t);

            for (uint32_t iu = 0; iu <= seg_u; iu++) {
                float u = (float)iu / (float)seg_u;
                float th = u * 2.0f * (float)M_PI;
                Vec3 n = v3_norm(v3(-(float)side * 0.12f * expf(-t * 8.0f), sinf(th), cosf(th)));
                Vec3 p = v3(x, y_c + ry * sinf(th), rz * cosf(th));
                push_vert(mesh, body_sub, p, n, u, t);
            }
        }
        for (uint32_t iv = 0; iv < seg_v; iv++) {
            for (uint32_t iu = 0; iu < seg_u; iu++) {
                uint32_t a = base + iv * (seg_u + 1) + iu;
                if (side > 0) push_quad(mesh, body_sub, a, a + 1, a + seg_u + 2, a + seg_u + 1);
                else          push_quad(mesh, body_sub, a, a + seg_u + 1, a + seg_u + 2, a + 1);
            }
        }

        // 5 Stylized Anime Fingers (Thumb + Index, Middle, Ring, Pinky) with phalanx bone skinning
        static const float f_z[5]   = {  0.014f,  0.011f,  0.003f, -0.005f, -0.013f };
        static const float f_len[5] = {  0.025f,  0.035f,  0.039f,  0.034f,  0.026f };
        static const float f_rad[5] = {  0.0044f, 0.0036f, 0.0037f, 0.0034f, 0.0030f };
        const uint32_t fu = 8, fv = 5;
        int f_base_j = (side > 0) ? J_L_THUMB_M : J_R_THUMB_M;
        for (int fi = 0; fi < 5; fi++) {
            uint32_t fbase = body_sub->vert_count;
            float sx = (fi == 0) ? ((float)side * H * 0.394f) : x1;
            float sy = H * (0.777f - ((fi == 0) ? 0.005f : 0.0f));
            float sz = H * f_z[fi];
            for (uint32_t iv = 0; iv <= fv; iv++) {
                float s = (float)iv / (float)fv;
                float r = H * f_rad[fi] * (1.0f - 0.45f * s);
                float px = sx + (float)side * H * f_len[fi] * s * ((fi == 0) ? 0.75f : 1.0f);
                float py = sy - H * ((fi == 0) ? 0.011f : 0.003f) * s;
                float pz = sz + H * ((fi == 0) ? 0.015f : 0.0f) * s;
                int ph0 = (s < 0.40f) ? 0 : (s < 0.75f ? 1 : 2);
                int j0 = f_base_j + fi * 3 + ph0;
                int j1 = (ph0 < 2) ? (j0 + 1) : j0;
                float bt = (ph0 == 0) ? smoothstepf(0.25f, 0.45f, s) : (ph0 == 1 ? smoothstepf(0.60f, 0.80f, s) : 0.0f);
                for (uint32_t iu = 0; iu <= fu; iu++) {
                    float u = (float)iu / (float)fu;
                    float th = u * 2.0f * (float)M_PI;
                    Vec3 n = v3_norm(v3(0.0f, sinf(th), cosf(th)));
                    uint32_t li = push_vert(mesh, body_sub, v3(px, py + r * sinf(th), pz + r * cosf(th)), n, u, s);
                    uint32_t gi = body_sub->vert_offset + li;
                    set_skin_blend2(mesh->joints[gi], mesh->weights[gi], j0, j1, bt);
                }
            }
            for (uint32_t iv = 0; iv < fv; iv++)
                for (uint32_t iu = 0; iu < fu; iu++) {
                    uint32_t a = fbase + iv * (fu + 1) + iu;
                    if (side > 0) push_quad(mesh, body_sub, a, a + 1, a + fu + 2, a + fu + 1);
                    else          push_quad(mesh, body_sub, a, a + fu + 1, a + fu + 2, a + 1);
                }
        }
    }

    // --- 2. S-Curve Anime Legs + Sculpted Feet with closed sole cap ---
    float sq_m = qlen_to_f32(ir->skin_squeeze_q);
    for (int side = -1; side <= 1; side += 2) {
        uint32_t base = body_sub->vert_count;
        float sole_cx = 0.0f, sole_cz = 0.0f, sole_y = 0.004f * H;
        for (uint32_t iv = 0; iv <= 30; iv++) {
            float t = (float)iv / 30.0f;
            float y = 0.0f, cx = 0.0f, cz = 0.0f, rx = 0.0f, rz_f = 0.0f, rz_b = 0.0f;
            eval_anime_leg_section(H, is_male, side, t, &y, &cx, &cz, &rx, &rz_f, &rz_b);
            float sq_a = sq_m * 0.55f;
            float squeeze = (ir->has_stockings && !is_male) ? (-sq_a * gaussf(t, 0.77f, 0.025f) + (sq_a * 0.65f) * gaussf(t, 0.815f, 0.03f)) : 0.0f;
            rx += squeeze; rz_f += squeeze; rz_b += squeeze;
            if (iv == 0) { sole_y = y; sole_cx = cx; sole_cz = cz + 0.5f * (rz_f - rz_b); }
            for (uint32_t iu = 0; iu <= seg_u; iu++) {
                float u = (float)iu / (float)seg_u;
                float th = u * 2.0f * (float)M_PI;
                float sth = sinf(th), cth = cosf(th);
                float rz = (cth > 0.0f) ? rz_f : rz_b;
                Vec3 n = v3_norm(v3(sth / fmaxf(rx, 0.001f), 0.0f, cth / fmaxf(rz, 0.001f)));
                push_vert(mesh, body_sub, v3(cx + rx * sth, y, cz + rz * cth), n, u, t);
            }
        }
        for (uint32_t iv = 0; iv < 30; iv++) {
            for (uint32_t iu = 0; iu < seg_u; iu++) {
                uint32_t a = base + iv * (seg_u + 1) + iu;
                push_quad(mesh, body_sub, a, a + seg_u + 1, a + seg_u + 2, a + 1);
            }
        }
        // Closed sole cap fan at t=0
        uint32_t sc = push_vert(mesh, body_sub, v3(sole_cx, sole_y, sole_cz), v3(0.0f, -1.0f, 0.0f), 0.5f, 0.0f);
        for (uint32_t iu = 0; iu < seg_u; iu++) {
            push_tri(mesh, body_sub, sc, base + iu + 1, base + iu);
        }
    }

    build_limbwear_only(mesh, ir, NULL);
}

// ----------------------------------------------------------------------------
// 6. STRANDFIELD HAIR KERNEL + GEODESIC GARMENTS + SWALLOWTAILS
// ----------------------------------------------------------------------------

static void emit_anime_hair_strand(
    CelMeshSoA* mesh, CelSubMesh* sub,
    const Vec3* pts, const Vec3* outward_hints, uint32_t steps,
    float width_base, float thick_base, float root_pinch, float tip_power,
    Vec3 head_center, float cranial_blend
) {
    static const float prof_x[6] = {  0.00f,  0.58f,  1.00f,  0.00f, -1.00f, -0.58f };
    static const float prof_z[6] = {  1.00f,  0.42f,  0.00f, -0.55f,  0.00f,  0.42f };

    uint32_t ring_base = sub->vert_count;
    Vec3 prev_T = v3_norm(v3_sub(pts[1], pts[0]));
    Vec3 prev_N = v3_norm(v3_sub(outward_hints[0], v3_scale(prev_T, v3_dot(outward_hints[0], prev_T))));
    if (v3_len(prev_N) < 0.1f) prev_N = v3(0.0f, 0.0f, 1.0f);

    for (uint32_t i = 0; i < steps; i++) {
        float s = (float)i / (float)(steps - 1);
        Vec3 T = (i + 1 < steps) ? v3_norm(v3_sub(pts[i + 1], pts[i])) : prev_T;
        Vec3 axis = v3_cross(prev_T, T);
        float sin_a = v3_len(axis);
        Vec3 N = prev_N;
        if (sin_a > 1e-5f) {
            axis = v3_scale(axis, 1.0f / sin_a);
            float cos_a = v3_dot(prev_T, T);
            N = v3_add(v3_scale(prev_N, cos_a),
                v3_add(v3_scale(v3_cross(axis, prev_N), sin_a),
                       v3_scale(axis, v3_dot(axis, prev_N) * (1.0f - cos_a))));
        }
        Vec3 hint = outward_hints[i];
        Vec3 hint_ortho = v3_sub(hint, v3_scale(T, v3_dot(hint, T)));
        if (v3_len(hint_ortho) > 0.1f)
            N = v3_norm(v3_add(v3_scale(N, 0.75f), v3_scale(v3_norm(hint_ortho), 0.25f)));
        Vec3 B = v3_norm(v3_cross(T, N));
        prev_T = T; prev_N = N;

        float root_k = root_pinch + (1.0f - root_pinch) * smoothstepf(0.0f, 0.26f, s);
        float tip_k  = fmaxf(0.018f, powf(fmaxf(0.0f, 1.0f - powf(s, 1.35f)), tip_power));
        float w = width_base * root_k * tip_k;
        float h = thick_base * root_k * tip_k;

        for (int k = 0; k < 6; k++) {
            Vec3 vp = v3_add(pts[i], v3_add(v3_scale(B, prof_x[k] * w), v3_scale(N, prof_z[k] * h)));
            Vec3 vn = v3_norm(v3_add(v3_scale(B, prof_x[k] * 0.85f), v3_scale(N, prof_z[k] * 1.15f)));
            if (cranial_blend > 0.0f) {
                Vec3 cn = v3_norm(v3_sub(vp, head_center));
                vn = v3_norm(v3_add(v3_scale(vn, 1.0f - cranial_blend), v3_scale(cn, cranial_blend)));
            }
            push_vert(mesh, sub, vp, vn, (float)k / 6.0f, s);
        }
    }
    for (uint32_t i = 0; i + 1 < steps; i++) {
        uint32_t r0 = ring_base + i * 6, r1 = ring_base + (i + 1) * 6;
        for (uint32_t k = 0; k < 6; k++) {
            uint32_t kn = (k + 1) % 6;
            push_quad(mesh, sub, r0 + k, r0 + kn, r1 + kn, r1 + k);
        }
    }
}

static void emit_anime_diamond_strand(
    CelMeshSoA* mesh, CelSubMesh* sub,
    const Vec3* pts, const Vec3* outward_hints, uint32_t steps,
    float width_base, float thick_base, float root_pinch, float tip_power
) {
    emit_anime_hair_strand(mesh, sub, pts, outward_hints, steps, width_base, thick_base, root_pinch, tip_power, v3(0,0,0), 0.0f);
}

static uint32_t blend_rgb_srgb(uint32_t a, uint32_t b, float t) {
    float ar = (float)((a >> 16) & 0xFFu), ag = (float)((a >> 8) & 0xFFu), ab = (float)(a & 0xFFu);
    float br = (float)((b >> 16) & 0xFFu), bg = (float)((b >> 8) & 0xFFu), bb = (float)(b & 0xFFu);
    uint32_t rr = (uint32_t)(ar * (1.0f - t) + br * t + 0.5f);
    uint32_t gg = (uint32_t)(ag * (1.0f - t) + bg * t + 0.5f);
    uint32_t bbv = (uint32_t)(ab * (1.0f - t) + bb * t + 0.5f);
    if (rr > 255u) rr = 255u;
    if (gg > 255u) gg = 255u;
    if (bbv > 255u) bbv = 255u;
    return (rr << 16) | (gg << 8) | bbv;
}

static uint32_t lin_to_srgb_u8(float x) {
    if (x < 0.0f) x = 0.0f;
    if (x > 1.0f) x = 1.0f;
    float srgb = (x <= 0.0031308f) ? (12.92f * x) : (1.055f * powf(x, 1.0f / 2.4f) - 0.055f);
    int iv = (int)(srgb * 255.0f + 0.5f);
    return (uint32_t)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
}

static uint32_t derive_deep_iris_top(uint32_t bot_hex) {
    OKLab lab = hex_to_oklab(bot_hex);
    lab.L = fmaxf(0.18f, lab.L - 0.24f);
    float c_scale = 1.10f;
    lab.a *= c_scale; lab.b *= c_scale;
    float l_ = lab.L + 0.3963377774f * lab.a + 0.2158037573f * lab.b;
    float m_ = lab.L - 0.1055613458f * lab.a - 0.0638541728f * lab.b;
    float s_ = lab.L - 0.0894841775f * lab.a - 1.2914855480f * lab.b;
    float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    float r = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    float g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    float b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
    return (lin_to_srgb_u8(r) << 16) | (lin_to_srgb_u8(g) << 8) | lin_to_srgb_u8(b);
}

static void build_head_and_hair_system(CelMeshSoA* mesh, const SemaCharacterIR* ir, const ObjBodyProfile* prof, bool emit_head_mesh) {
    const float H = qlen_to_f32(ir->height_q);
    const bool use_prof = (prof && prof->active);

    if (emit_head_mesh) {
        CelSubMesh* head_sub = begin_submesh(mesh, "Head_AnimeFace", 0xFFE7D6u, 0.62f, 0.0f);
        const uint32_t hu = 56, hv = 36;
        float eye_y_ref = H * 0.918f;
        float blush_int = qunit_to_f32(ir->blush_intensity);
        for (uint32_t iv = 0; iv <= hv; iv++) {
            float v = 0.02f + 0.96f * ((float)iv / (float)hv);
            for (uint32_t iu = 0; iu <= hu; iu++) {
                float u = (float)iu / (float)hu;
                Vec3 p, n; eval_anime_head(H, u, v, 0.0f, &p, &n);
                uint32_t li = push_vert(mesh, head_sub, p, n, u, v);
                // Bake soft cheekbone & nose blush mask into COLOR_0.G (>=0.52 = rosy blush)
                if (p.z > H * 0.015f) {
                    float ax = fabsf(p.x);
                    float ch_blush = gaussf(ax, H * 0.036f, H * 0.011f) * gaussf(p.y, eye_y_ref - H * 0.0165f, H * 0.0070f);
                    float ns_blush = gaussf(ax, 0.0f, H * 0.0055f) * gaussf(p.y, eye_y_ref - H * 0.0145f, H * 0.0045f) * 0.38f;
                    float bm = fminf(1.0f, (ch_blush + ns_blush) * blush_int * 1.85f);
                    uint32_t gi = head_sub->vert_offset + li;
                    int gv = 32768 + (int)(bm * 24000.0f);
                    if (gv > 65535) gv = 65535;
                    mesh->vcol[gi][1] = (uint16_t)gv;
                }
            }
        }
        for (uint32_t iv = 0; iv < hv; iv++)
            for (uint32_t iu = 0; iu < hu; iu++) {
                uint32_t a = iv * (hu + 1) + iu;
                push_quad(mesh, head_sub, a, a + hu + 1, a + hu + 2, a + 1);
            }
    }

    // --- 1. Volumetric Smooth Hair Crown (seamless dome + recessed hairline + tucked nape rim) ---
    CelSubMesh* hair_sub = begin_submesh(mesh, "Hair_StrandField", ir->hair_color_hex, 0.36f, 0.06f);
    float cap_thick = H * (0.0058f + 0.0085f * qunit_to_f32(ir->cap_volume));
    const uint32_t cu = 40, cv = 18;
    uint32_t cap_base = hair_sub->vert_count;
    for (uint32_t iv = 0; iv <= cv; iv++) {
        float v_raw = (float)iv / (float)cv;
        float arch_s = sinf(v_raw * (float)M_PI);
        for (uint32_t iu = 0; iu <= cu; iu++) {
            float u = (float)iu / (float)cu;
            float th = (u - 0.5f) * 2.0f * (float)M_PI;
            float front_k = fmaxf(0.0f, cosf(th));
            float back_k  = fmaxf(0.0f, -cosf(th));
            float v_min = 0.28f + 0.33f * front_k - 0.08f * back_k;
            if (use_prof) v_min = fmaxf(v_min, 0.28f + 0.34f * front_k - 0.06f * back_k);
            float v = v_min + v_raw * (0.985f - v_min);
            float flute = H * 0.0012f * cosf(10.0f * th) * arch_s;
            float front_taper = 1.0f - 0.52f * front_k * (1.0f - smoothstepf(0.0f, 0.22f, v_raw));
            float nape_tuck   = 1.0f - 0.72f * back_k  * (1.0f - smoothstepf(0.0f, 0.24f, v_raw));
            float shell = cap_thick * (0.96f + 0.30f * arch_s) * front_taper * nape_tuck + flute * front_taper;
            Vec3 p, n; eval_active_head(prof, H, u, v, shell, &p, &n);
            // Sleek anime lateral hair fullness around temples/parietals (no bowling-ball bloat)
            p.x += (sinf(th) >= 0.0f ? 1.0f : -1.0f) * H * 0.0020f * fabsf(sinf(th)) * arch_s;
            Vec3 fn = v3_norm(v3_add(n, v3(-0.12f * sinf(10.0f * th) * arch_s * cosf(th), 0.10f * arch_s, 0.12f * sinf(10.0f * th) * arch_s * sinf(th))));
            push_vert(mesh, hair_sub, p, fn, u, v_raw);
        }
    }
    for (uint32_t iv = 0; iv < cv; iv++)
        for (uint32_t iu = 0; iu < cu; iu++) {
            uint32_t a = cap_base + iv * (cu + 1) + iu;
            push_quad(mesh, hair_sub, a, a + cu + 1, a + cu + 2, a + 1);
        }

    float obj_eye_y = 0.0f, obj_eye_x = 0.0f, obj_ew = 0.0f, obj_eh = 0.0f;
    if (use_prof) {
        float hh = fmaxf(prof->head_y_max - prof->head_y_min, 0.15f);
        obj_eye_y = prof->head_y_min + 0.34f * hh;
        obj_eye_x = 0.415f * prof->head_rx;
        obj_ew    = 0.215f * prof->head_rx;
        obj_eh    = (ir->eyes_sharp ? 0.068f : 0.082f) * hh;
    }

    Vec3 h_center = use_prof ? prof->head_center : v3(0.0f, H * 0.928f, H * 0.005f);

    // --- 2. Smooth C^2 Crown-Origin Layered Ribbon Bangs + 2 Temple-Bridge Strands ---
    if (ir->has_fringe) {
        uint32_t count = (ir->fringe_strands < 3) ? 3 : ((ir->fringe_strands > 9) ? 9 : ir->fringe_strands);
        Vec3 pts[12], hints[12];
        const float part_f = -0.24f;
        for (uint32_t s_idx = 0; s_idx < count; s_idx++) {
            float f = (count == 1) ? 0.0f : ((float)s_idx / (float)(count - 1)) * 2.0f - 1.0f;
            float side_part = (f >= part_f) ? 1.0f : -1.0f;
            float is_sec = (float)(s_idx & 1u);
            float asym = 0.006f * sinf((float)s_idx * 1.9f + 0.5f);
            float arch_len = 0.96f - 0.09f * (1.0f - fabsf(f - part_f));
            float u_root = 0.5f + f * 0.115f;
            float v_root = 0.93f - 0.02f * fabsf(f);
            float y_end = use_prof ? (obj_eye_y + obj_eh * 1.12f - H * (0.010f * fabsf(f) + asym))
                                   : (H * 0.916f - H * (0.011f * fabsf(f) + asym));
            Vec3 tip_ref, tip_rn;
            eval_active_head(prof, H, u_root + side_part * 0.020f, 0.505f, cap_thick * 0.92f, &tip_ref, &tip_rn);
            float extra_drop = fmaxf(0.0f, tip_ref.y - y_end);
            for (uint32_t i = 0; i < 12; i++) {
                float t = (float)i / 11.0f;
                float v_s = v_root - (v_root - 0.505f) * t;
                float u_s = u_root + side_part * 0.020f * t * t;
                float shell_s = cap_thick * (0.86f + 0.18f * sinf(t * (float)M_PI * 0.82f)) + 0.0014f * H * is_sec * t;
                Vec3 p, sn;
                eval_active_head(prof, H, u_s, v_s, shell_s, &p, &sn);
                float sweep = side_part * H * (0.0040f + 0.0040f * fabsf(f - part_f)) * (t * t);
                p.x += sweep;
                p.y -= extra_drop * (t * t) * arch_len;
                p.z += H * (0.0065f * sinf(t * (float)M_PI) + 0.0018f * t);
                Vec3 grad; float d = sdf_upper_body_proxy(prof, H, p, &grad);
                if (i > 2 && d < H * 0.005f) p = v3_add(p, v3_scale(grad, H * 0.005f - d));
                pts[i] = p;
                hints[i] = v3_norm(v3(sn.x * 0.6f + f * 0.25f, sn.y * 0.5f + 0.10f, fmaxf(0.45f, sn.z)));
            }
            float bw = is_sec > 0.5f ? (H * 0.0155f) : (H * 0.0205f);
            emit_anime_hair_strand(mesh, hair_sub, pts, hints, 12, bw, H * 0.0030f, 0.18f, 1.02f, h_center, 0.72f);
        }
        // Signature HoYoverse delicate center-bridge wisp sweeping between the eyes
        {
            float u_cw = 0.492f, v_cw_root = 0.90f;
            Vec3 cw_ref, cw_rn;
            eval_active_head(prof, H, u_cw + 0.006f, 0.455f, cap_thick * 0.92f, &cw_ref, &cw_rn);
            for (uint32_t i = 0; i < 12; i++) {
                float t = (float)i / 11.0f;
                float v_s = v_cw_root - (v_cw_root - 0.455f) * t;
                float u_s = u_cw + 0.008f * sinf(t * 1.9f);
                Vec3 p, sn;
                eval_active_head(prof, H, u_s, v_s, cap_thick * 0.92f, &p, &sn);
                p.z += H * (0.0062f * sinf(t * (float)M_PI) + 0.0014f * t);
                Vec3 grad; float d = sdf_upper_body_proxy(prof, H, p, &grad);
                if (i > 2 && d < H * 0.0045f) p = v3_add(p, v3_scale(grad, H * 0.0045f - d));
                pts[i] = p;
                hints[i] = v3_norm(v3(0.08f, 0.25f, 0.96f));
            }
            emit_anime_hair_strand(mesh, hair_sub, pts, hints, 12, H * 0.0075f, H * 0.0022f, 0.22f, 1.08f, h_center, 0.78f);
        }
        // 2 Smooth Temple-Bridge Clumps seamlessly linking bangs to side-locks
        for (int side = -1; side <= 1; side += 2) {
            float u_root = 0.5f + (float)side * 0.140f;
            float v_root = 0.88f;
            float y_end = H * 0.875f;
            Vec3 tip_ref, tip_rn;
            eval_active_head(prof, H, u_root, 0.56f, cap_thick * 0.90f, &tip_ref, &tip_rn);
            float extra_drop = fmaxf(0.0f, tip_ref.y - y_end);
            for (uint32_t i = 0; i < 12; i++) {
                float t = (float)i / 11.0f;
                float v_s = v_root - (v_root - 0.56f) * t;
                float shell_s = cap_thick * (0.86f + 0.16f * sinf(t * (float)M_PI * 0.82f));
                Vec3 p, sn;
                eval_active_head(prof, H, u_root, v_s, shell_s, &p, &sn);
                p.x += (float)side * H * 0.0055f * sinf(t * 2.1f) * t;
                p.y -= extra_drop * (t * t);
                p.z += H * 0.0045f * (t * t);
                Vec3 grad; float d = sdf_upper_body_proxy(prof, H, p, &grad);
                if (i > 2 && d < H * 0.005f) p = v3_add(p, v3_scale(grad, H * 0.005f - d));
                pts[i] = p;
                hints[i] = v3_norm(v3((float)side * 0.72f, 0.14f, 0.68f));
            }
            emit_anime_hair_strand(mesh, hair_sub, pts, hints, 12, H * 0.0190f, H * 0.0034f, 0.18f, 0.98f, h_center, 0.68f);
        }
    }

    // --- 3. Crown-Origin 2-Tier Chin-Cupping Cheek-Framing Side-Locks ---
    if (ir->has_sidelocks) {
        Vec3 pts[14], hints[14];
        for (int side = -1; side <= 1; side += 2) {
            float u_root = 0.5f + (float)side * 0.158f;
            float v_root = 0.83f;
            float y_target = H * ir->sidelock_end_y_norm;
            Vec3 base_ref, base_rn;
            eval_active_head(prof, H, u_root, 0.66f, cap_thick * 0.92f, &base_ref, &base_rn);
            // Primary jaw-cupping lock hugging crown dome then curving past cheek toward chin
            for (uint32_t i = 0; i < 14; i++) {
                float t = (float)i / 13.0f;
                float drop = smoothstepf(0.18f, 0.96f, t);
                float v_s = v_root - (v_root - 0.58f) * t;
                float shell_s = cap_thick * (0.60f + 0.42f * smoothstepf(0.0f, 0.40f, t));
                Vec3 surf_p, surf_n;
                eval_active_head(prof, H, u_root, v_s, shell_s, &surf_p, &surf_n);
                float cup_x = (float)side * (H * 0.006f * sinf(drop * 1.2f)
                              - H * 0.0185f * sinf(drop * (float)M_PI * 0.85f) * smoothstepf(0.18f, 0.92f, drop)
                              + H * 0.009f * powf(drop, 2.2f));
                Vec3 drape_p = v3(base_ref.x + cup_x,
                                  base_ref.y - (base_ref.y - y_target) * drop,
                                  base_ref.z + H * 0.024f * sinf(drop * 1.35f) + H * 0.006f * drop);
                Vec3 p = v3(surf_p.x * (1.0f - drop) + drape_p.x * drop,
                            surf_p.y * (1.0f - drop) + drape_p.y * drop,
                            surf_p.z * (1.0f - drop) + drape_p.z * drop);
                Vec3 grad; float d = sdf_upper_body_proxy(prof, H, p, &grad);
                if (i > 2 && d < H * 0.0055f) p = v3_add(p, v3_scale(grad, H * 0.0055f - d));
                pts[i] = p; hints[i] = v3_norm(v3((float)side * 0.82f, 0.08f, 0.56f));
            }
            emit_anime_hair_strand(mesh, hair_sub, pts, hints, 14, H * 0.0190f, H * 0.0046f, 0.14f, 0.92f, h_center, 0.58f);

            // Secondary shorter outer feather strand (65% length, delicate outward wisp)
            float y_sec = base_ref.y - (base_ref.y - y_target) * 0.65f;
            for (uint32_t i = 0; i < 14; i++) {
                float t = (float)i / 13.0f;
                float drop = smoothstepf(0.20f, 0.96f, t);
                float v_s = v_root - (v_root - 0.58f) * t;
                float shell_s = cap_thick * (0.60f + 0.42f * smoothstepf(0.0f, 0.40f, t));
                Vec3 surf_p, surf_n;
                eval_active_head(prof, H, u_root + (float)side * 0.012f, v_s, shell_s, &surf_p, &surf_n);
                Vec3 drape_p = v3(base_ref.x + (float)side * (H * 0.015f + H * 0.011f * drop * drop),
                                  base_ref.y - (base_ref.y - y_sec) * drop,
                                  base_ref.z + H * 0.010f * sinf(drop * 1.5f) - H * 0.005f * drop);
                Vec3 p = v3(surf_p.x * (1.0f - drop) + drape_p.x * drop,
                            surf_p.y * (1.0f - drop) + drape_p.y * drop,
                            surf_p.z * (1.0f - drop) + drape_p.z * drop);
                Vec3 grad; float d = sdf_upper_body_proxy(prof, H, p, &grad);
                if (i > 2 && d < H * 0.006f) p = v3_add(p, v3_scale(grad, H * 0.006f - d));
                pts[i] = p; hints[i] = v3_norm(v3((float)side * 0.90f, 0.08f, 0.42f));
            }
            emit_anime_hair_strand(mesh, hair_sub, pts, hints, 14, H * 0.0115f, H * 0.0038f, 0.14f, 0.96f, h_center, 0.58f);
        }
    }

    // --- 4. Ahoge (Signature Top Strand) ---
    if (ir->has_ahoge) {
        Vec3 pts[10], hints[10];
        Vec3 crown_p, crown_n;
        eval_active_head(prof, H, 0.5f, 0.96f, cap_thick * 0.18f, &crown_p, &crown_n);
        float ah = fminf(fmaxf(qlen_to_f32(ir->ahoge_height_q), H * 0.02f), H * 0.13f);
        for (uint32_t i = 0; i < 10; i++) {
            float t = (float)i / 9.0f;
            pts[i] = v3(crown_p.x + ah * 0.55f * sinf(t * (float)M_PI * 1.15f),
                        crown_p.y + ah * sinf(t * (float)M_PI * 0.78f),
                        crown_p.z - ah * 0.25f * t);
            hints[i] = v3(0.0f, 0.4f, 0.9f);
        }
        emit_anime_diamond_strand(mesh, hair_sub, pts, hints, 10, H * 0.009f, H * 0.0042f, 0.7f, 0.9f);
    }

    // --- 5. Back Mass Hairstyles (twin_tails / flowing_layered / 5-blade high_ponytail / bob_cut) ---
    if (ir->back_mass_style != BACKMASS_NONE) {
        const uint32_t steps = 16;
        Vec3 pts[16], hints[16];
        if (ir->back_mass_style == BACKMASS_TWIN_TAILS) {
            for (int side = -1; side <= 1; side += 2) {
                Vec3 root_p, root_n;
                eval_active_head(prof, H, 0.5f + (float)side * 0.25f, 0.52f, cap_thick * 0.45f, &root_p, &root_n);
                float y_end = H * ir->back_mass_end_y_norm;
                for (uint32_t i = 0; i < steps; i++) {
                    float s = (float)i / (float)(steps - 1);
                    Vec3 p = v3(root_p.x + (float)side * H * (0.022f * smoothstepf(0.0f, 0.35f, s) + 0.048f * powf(s, 1.2f)),
                                root_p.y + H * 0.008f * sinf(s * (float)M_PI * 0.45f) - (root_p.y - y_end) * s,
                                root_p.z - H * 0.032f * sinf(s * 1.5f));
                    Vec3 grad; float d = sdf_upper_body_proxy(prof, H, p, &grad);
                    if (d < H * 0.015f) p = v3_add(p, v3_scale(grad, H * 0.015f - d));
                    pts[i] = p;
                    hints[i] = v3_norm(v3((float)side * 0.6f, 0.0f, -0.8f));
                }
                emit_anime_hair_strand(mesh, hair_sub, pts, hints, steps, H * 0.036f, H * 0.020f, 0.20f, 0.72f, h_center, 0.45f);
            }
        } else {
            uint32_t strands = (ir->back_mass_style == BACKMASS_HIGH_PONYTAIL) ? 5 : 7;
            float y_end = (ir->back_mass_style == BACKMASS_BOB_CUT) ? (H * 0.835f) : (H * ir->back_mass_end_y_norm);
            for (uint32_t k = 0; k < strands; k++) {
                float f = (strands == 1) ? 0.0f : ((float)k / (float)(strands - 1)) * 2.0f - 1.0f;
                Vec3 root_p, root_n;
                float u_r = (ir->back_mass_style == BACKMASS_HIGH_PONYTAIL) ? (0.0f + f * 0.045f) : (f * 0.22f);
                if (u_r < 0.0f) u_r += 1.0f;
                float v_r = (ir->back_mass_style == BACKMASS_HIGH_PONYTAIL) ? 0.70f : 0.42f;
                eval_active_head(prof, H, u_r, v_r, cap_thick * 0.92f, &root_p, &root_n);
                for (uint32_t i = 0; i < steps; i++) {
                    float s = (float)i / (float)(steps - 1);
                    float arch_y = (ir->back_mass_style == BACKMASS_HIGH_PONYTAIL) ? (H * 0.026f * sinf(s * (float)M_PI * 0.5f)) : 0.0f;
                    float spread_x = (ir->back_mass_style == BACKMASS_HIGH_PONYTAIL) ? (H * 0.052f * s) : (H * 0.036f * s);
                    Vec3 p = v3(root_p.x + f * spread_x,
                                root_p.y + arch_y - (root_p.y - y_end) * s,
                                root_p.z - H * 0.036f * sinf(s * 1.5f) - H * 0.018f * s);
                    Vec3 grad; float d = sdf_upper_body_proxy(prof, H, p, &grad);
                    if (d < H * 0.012f) p = v3_add(p, v3_scale(grad, H * 0.012f - d));
                    pts[i] = p;
                    hints[i] = v3_norm(v3(f * 0.40f, 0.08f, -1.0f));
                }
                float w_s = (ir->back_mass_style == BACKMASS_HIGH_PONYTAIL) ? (H * 0.026f) : (H * 0.024f);
                emit_anime_diamond_strand(mesh, hair_sub, pts, hints, steps, w_s, H * 0.012f, 0.65f, 0.78f);
            }
        }
    }

    // --- 6. Nape Under-Locks + Plump 3-Strand Braid + Tassel + Full Bow ---
    if (ir->has_braid) {
        Vec3 occ_p, occ_n;
        eval_active_head(prof, H, 0.0f, 0.36f, cap_thick * 0.90f, &occ_p, &occ_n);
        // 4 Short occipital/nape under-locks framing the braid origin
        Vec3 np_pts[10], np_h[10];
        for (int ni = 0; ni < 4; ni++) {
            float nf = ((float)ni / 3.0f) * 2.0f - 1.0f;
            float u_n = nf * 0.14f; if (u_n < 0.0f) u_n += 1.0f;
            Vec3 nr, nn;
            eval_active_head(prof, H, u_n, 0.42f, cap_thick * 0.85f, &nr, &nn);
            for (uint32_t i = 0; i < 10; i++) {
                float s = (float)i / 9.0f;
                np_pts[i] = v3(nr.x * (1.0f - 0.55f * s),
                               nr.y - H * 0.055f * s,
                               nr.z - H * 0.018f * s);
                np_h[i] = v3_norm(v3(nf * 0.35f, -0.15f, -1.0f));
            }
            emit_anime_diamond_strand(mesh, hair_sub, np_pts, np_h, 10, H * 0.019f, H * 0.008f, 0.72f, 0.68f);
        }
        // 6 lush shoulder-framing lateral-back feather locks (when no full back_mass)
        if (ir->back_mass_style == BACKMASS_NONE) {
            Vec3 sh_pts[14], sh_h[14];
            for (int side = -1; side <= 1; side += 2) {
                for (int k = 0; k < 3; k++) {
                    float u_r = 0.5f + (float)side * (0.22f + 0.055f * (float)k);
                    if (u_r < 0.0f) u_r += 1.0f;
                    if (u_r >= 1.0f) u_r -= 1.0f;
                    float v_r = 0.55f - 0.04f * (float)k;
                    float y_end = H * (0.78f - 0.035f * (float)k);
                    Vec3 br, bn;
                    eval_active_head(prof, H, u_r, 0.50f, cap_thick * 0.48f, &br, &bn);
                    for (uint32_t i = 0; i < 14; i++) {
                        float t = (float)i / 13.0f;
                        float drop = smoothstepf(0.26f, 1.0f, t);
                        float v_s = v_r - (v_r - 0.44f) * t;
                        float shell_s = cap_thick * (0.20f + 0.58f * smoothstepf(0.0f, 0.50f, t));
                        Vec3 sp, sn;
                        eval_active_head(prof, H, u_r, v_s, shell_s, &sp, &sn);
                        Vec3 dp = v3(br.x + (float)side * H * (0.006f * drop + 0.006f * sinf(drop * 2.0f)),
                                     br.y - (br.y - y_end) * drop,
                                     br.z - H * 0.022f * sinf(drop * 1.4f) - H * 0.012f * drop);
                        Vec3 p = v3(sp.x * (1.0f - drop) + dp.x * drop,
                                    sp.y * (1.0f - drop) + dp.y * drop,
                                    sp.z * (1.0f - drop) + dp.z * drop);
                        Vec3 grad; float d = sdf_upper_body_proxy(prof, H, p, &grad);
                        if (i > 2 && d < H * 0.010f) p = v3_add(p, v3_scale(grad, H * 0.010f - d));
                        sh_pts[i] = p;
                        sh_h[i] = v3_norm(v3((float)side * (0.68f - 0.14f * (float)k), 0.06f, -0.72f));
                    }
                    emit_anime_hair_strand(mesh, hair_sub, sh_pts, sh_h, 14, H * 0.0155f, H * 0.0052f, 0.14f, 0.88f, h_center, 0.40f);
                }
            }
        }

        Vec3 spine[24], sp_N[24], sp_B[24];
        float y_end = H * ir->braid_end_y_norm;
        for (uint32_t i = 0; i < 24; i++) {
            float s = (float)i / 23.0f;
            float y = occ_p.y - (occ_p.y - y_end) * s;
            float z = occ_p.z - H * 0.026f * sinf(s * (float)M_PI * 0.85f) - H * 0.012f * s;
            if (use_prof) {
                float bz = obj_torso_back_z(prof, y) - H * 0.022f;
                if (z > bz) z = bz;
            }
            Vec3 p = v3(0.0f, y, z);
            Vec3 grad; float d = sdf_upper_body_proxy(prof, H, p, &grad);
            if (d < H * 0.018f) p = v3_add(p, v3_scale(grad, H * 0.018f - d));
            spine[i] = p;
        }
        for (uint32_t i = 0; i < 24; i++) {
            Vec3 T = (i + 1 < 24) ? v3_norm(v3_sub(spine[i + 1], spine[i])) : v3(0.0f, -1.0f, 0.0f);
            sp_B[i] = v3(1.0f, 0.0f, 0.0f);
            sp_N[i] = v3_norm(v3_cross(sp_B[i], T));
        }
        Vec3 sub_pts[24], sub_hints[24];
        const float cycles = 5.0f * 2.0f * (float)M_PI;
        for (int m = 0; m < 3; m++) {
            float phase = ((float)m * 2.0f * (float)M_PI) / 3.0f;
            for (uint32_t i = 0; i < 24; i++) {
                float s = (float)i / 23.0f;
                float taper = 1.0f - 0.45f * s;
                float ox = H * 0.017f * taper * sinf(cycles * s + phase);
                float oz = H * 0.008f * taper * cosf(2.0f * (cycles * s + phase));
                sub_pts[i] = v3_add(spine[i], v3_add(v3_scale(sp_B[i], ox), v3_scale(sp_N[i], oz)));
                sub_hints[i] = v3_norm(v3_add(sp_N[i], v3_scale(sp_B[i], ox * 16.0f)));
            }
            emit_anime_diamond_strand(mesh, hair_sub, sub_pts, sub_hints, 24, H * 0.019f, H * 0.011f, 0.85f, 0.55f);
        }
        // Flared tassel tuft at end of braid
        Vec3 t_pts[8], t_h[8];
        for (uint32_t i = 0; i < 8; i++) {
            float s = (float)i / 7.0f;
            t_pts[i] = v3(spine[23].x, spine[23].y - H * 0.045f * s, spine[23].z - H * 0.008f * s);
            t_h[i] = v3(0.0f, 0.0f, -1.0f);
        }
        emit_anime_diamond_strand(mesh, hair_sub, t_pts, t_h, 8, H * 0.020f, H * 0.012f, 0.45f, 0.90f);

        if (ir->has_ribbon) {
            CelSubMesh* rib = begin_submesh(mesh, "Hair_RibbonBow", ir->ribbon_color_hex, 0.42f, 0.06f);
            Vec3 anchor = v3_add(spine[2], v3(0.0f, 0.0f, -H * 0.014f));
            // Central bow knot
            Vec3 k_pts[6], k_h[6];
            for (uint32_t i = 0; i < 6; i++) {
                float s = (float)i / 5.0f;
                k_pts[i] = v3(anchor.x, anchor.y + H * (0.012f - 0.024f * s), anchor.z - H * 0.006f);
                k_h[i] = v3(0.0f, 0.0f, -1.0f);
            }
            emit_anime_diamond_strand(mesh, rib, k_pts, k_h, 6, H * 0.016f, H * 0.009f, 0.85f, 0.85f);

            Vec3 wing_pts[10], wing_h[10];
            for (int side = -1; side <= 1; side += 2) {
                for (uint32_t i = 0; i < 10; i++) {
                    float s = (float)i / 9.0f;
                    wing_pts[i] = v3(anchor.x + (float)side * H * 0.068f * sinf(s * (float)M_PI * 0.85f),
                                     anchor.y + H * 0.022f * sinf(s * (float)M_PI) - H * 0.010f * s,
                                     anchor.z - H * 0.012f * sinf(s * (float)M_PI));
                    wing_h[i] = v3(0.0f, 0.25f, -1.0f);
                }
                emit_anime_diamond_strand(mesh, rib, wing_pts, wing_h, 10, H * 0.022f, H * 0.005f, 0.35f, 0.35f);
                for (uint32_t i = 0; i < 10; i++) {
                    float s = (float)i / 9.0f;
                    wing_pts[i] = v3(anchor.x + (float)side * H * (0.012f + 0.042f * s),
                                     anchor.y - H * 0.16f * s,
                                     anchor.z - H * (0.012f + 0.018f * sinf(s * 2.2f)));
                    wing_h[i] = v3((float)side * 0.25f, 0.0f, -1.0f);
                }
                emit_anime_diamond_strand(mesh, rib, wing_pts, wing_h, 10, H * 0.016f, H * 0.003f, 0.6f, 0.4f);
            }
        }
    }

    // --- 6b. Headwear (archon_tiara / star_hairclip — rigid J_HEAD, Hair_ prefix for modular layer) ---
    if (ir->headwear_kind == 1) { // archon_tiara (delicate filigree diadem seated on hairline)
        CelSubMesh* cr = begin_submesh(mesh, "Hair_HeadwearCrown", ir->headwear_color_hex, 0.18f, 0.92f);
        const uint32_t segs = 28;
        float off_out = cap_thick * 1.16f + H * 0.0038f;
        float off_in  = cap_thick * 1.06f + H * 0.0014f;
        Vec3 peak_pos = v3(0,0,0), peak_n = v3(0,0,1);
        for (int pass = 0; pass < 2; pass++) {
            uint32_t base = cr->vert_count;
            float off = (pass == 0) ? off_out : off_in;
            float ns  = (pass == 0) ? 1.0f : -1.0f;
            for (int iv = 0; iv < 2; iv++) {
                for (uint32_t iu = 0; iu <= segs; iu++) {
                    float t = (float)iu / (float)segs;
                    float f = t * 2.0f - 1.0f; // -1 .. +1
                    float u = 0.5f + f * 0.175f;
                    float af = fabsf(f);
                    float lotus_c = 0.019f * powf(fmaxf(0.0f, 1.0f - af / 0.24f), 1.65f);
                    float wing_s  = 0.011f * powf(fmaxf(0.0f, 1.0f - fabsf(af - 0.50f) / 0.28f), 1.45f);
                    float band_h  = 0.0040f + lotus_c + wing_s;
                    Vec3 bp, bn;
                    eval_active_head(prof, H, u, 0.805f, off, &bp, &bn);
                    if (iv == 1) bp.y += H * band_h;
                    if (pass == 0 && iv == 0 && iu == segs / 2) {
                        peak_pos = bp;
                        peak_pos.y += H * 0.0115f;
                        peak_n = v3_norm(v3(0.0f, 0.26f, 1.0f));
                    }
                    push_vert(mesh, cr, bp, v3_scale(bn, ns), t, (float)iv);
                }
            }
            for (uint32_t iu = 0; iu < segs; iu++) {
                uint32_t a = base + iu;
                if (pass == 0) push_quad(mesh, cr, a, a + segs + 1, a + segs + 2, a + 1);
                else           push_quad(mesh, cr, a, a + 1, a + segs + 2, a + segs + 1);
            }
        }
        // Center luminous cyan/gem diamond mounted cleanly inside tiara lotus peak
        CelSubMesh* gm = begin_submesh(mesh, "Hair_HeadwearGem", ir->headwear_gem_hex, 0.06f, 0.18f);
        Vec3 tang = v3(1.0f, 0.0f, 0.0f);
        Vec3 bitg = v3_norm(v3_cross(peak_n, tang));
        float grx = H * 0.0055f, gry = H * 0.0092f, gd = H * 0.0038f;
        Vec3 gc = v3_add(peak_pos, v3_scale(peak_n, gd * 1.35f));
        uint32_t g0 = push_vert(mesh, gm, gc, peak_n, 0.5f, 0.5f);
        for (int k = 0; k <= 4; k++) {
            float a = (float)k * (float)M_PI * 0.5f;
            float ca = cosf(a), sa = sinf(a);
            Vec3 vp = v3_add(peak_pos, v3_add(v3_scale(tang, ca * grx), v3_add(v3_scale(bitg, sa * gry), v3_scale(peak_n, gd * 0.35f))));
            Vec3 vn = v3_norm(v3_add(peak_n, v3_add(v3_scale(tang, ca * 0.35f), v3_scale(bitg, sa * 0.35f))));
            push_vert(mesh, gm, vp, vn, 0.5f + 0.5f * ca, 0.5f + 0.5f * sa);
        }
        for (int k = 0; k < 4; k++) push_tri(mesh, gm, g0, g0 + 1 + (uint32_t)k, g0 + 2 + (uint32_t)k);
    } else if (ir->headwear_kind == 2) { // star_hairclip pair
        Vec3 clip_p[2], clip_n[2];
        CelSubMesh* cr = begin_submesh(mesh, "Hair_HeadwearCrown", ir->headwear_color_hex, 0.18f, 0.92f);
        const int segs = 16;
        for (int si = 0; si < 2; si++) {
            int side = (si == 0) ? -1 : 1;
            eval_active_head(prof, H, 0.5f + (float)side * 0.135f, 0.74f, cap_thick * 1.15f + H * 0.005f, &clip_p[si], &clip_n[si]);
            Vec3 cn = clip_n[si];
            Vec3 tang = v3_norm(v3_cross(v3(0.0f, 1.0f, 0.0f), cn));
            Vec3 bitg = v3_norm(v3_cross(cn, tang));
            uint32_t base = cr->vert_count;
            for (int k = 0; k < segs; k++) {
                float a = (float)k / (float)segs * 2.0f * (float)M_PI;
                float rk = 0.60f + 0.40f * cosf(4.0f * a);
                float r_out = H * 0.015f * rk;
                float r_in  = r_out * 0.40f;
                float ca = cosf(a), sa = sinf(a);
                Vec3 po = v3_add(clip_p[si], v3_add(v3_scale(tang, ca * r_out), v3_add(v3_scale(bitg, sa * r_out), v3_scale(cn, H * 0.002f))));
                Vec3 pi = v3_add(clip_p[si], v3_add(v3_scale(tang, ca * r_in),  v3_add(v3_scale(bitg, sa * r_in),  v3_scale(cn, H * 0.0025f))));
                push_vert(mesh, cr, pi, cn, (float)k / (float)segs, 0.0f);
                push_vert(mesh, cr, po, cn, (float)k / (float)segs, 1.0f);
            }
            for (int k = 0; k < segs; k++) {
                int kn = (k + 1) % segs;
                push_quad(mesh, cr, base + (uint32_t)(k * 2), base + (uint32_t)(k * 2 + 1),
                          base + (uint32_t)(kn * 2 + 1), base + (uint32_t)(kn * 2));
            }
        }
        CelSubMesh* gm = begin_submesh(mesh, "Hair_HeadwearGem", ir->headwear_gem_hex, 0.06f, 0.18f);
        for (int si = 0; si < 2; si++) {
            Vec3 cn = clip_n[si];
            Vec3 tang = v3_norm(v3_cross(v3(0.0f, 1.0f, 0.0f), cn));
            Vec3 bitg = v3_norm(v3_cross(cn, tang));
            float gr = H * 0.0062f;
            Vec3 gc = v3_add(clip_p[si], v3_scale(cn, H * 0.0052f));
            uint32_t g0 = push_vert(mesh, gm, gc, cn, 0.5f, 0.5f);
            for (int k = 0; k <= 8; k++) {
                float a = (float)k / 8.0f * 2.0f * (float)M_PI;
                float ca = cosf(a), sa = sinf(a);
                Vec3 vp = v3_add(clip_p[si], v3_add(v3_scale(tang, ca * gr), v3_add(v3_scale(bitg, sa * gr), v3_scale(cn, H * 0.0030f))));
                push_vert(mesh, gm, vp, cn, 0.5f + 0.5f * ca, 0.5f + 0.5f * sa);
            }
            for (int k = 0; k < 8; k++) push_tri(mesh, gm, g0, g0 + 1 + (uint32_t)k, g0 + 2 + (uint32_t)k);
        }
    }

    // --- 7. Annular Almond 7-Part Eye Rig + 3-Ring Jewel Iris + Curved Oral Cavity Box + Tapered Mouth ---
    {
        const uint32_t segs = 24;
        float ew = use_prof ? obj_ew : (H * 0.0150f);
        float eh = use_prof ? obj_eh : (H * (ir->eyes_sharp ? 0.0114f : 0.0130f));
        float iw = ew * 0.68f, ih = eh * 0.90f;

        Vec3 eye_p[2], eye_n[2], brow_p[2], brow_n[2], mouth_p, mouth_n;
        for (int idx = 0; idx < 2; idx++) {
            int side = (idx == 0) ? -1 : 1;
            if (use_prof) {
                float ez = obj_head_front_z(prof, (float)side * obj_eye_x, obj_eye_y);
                float ez1 = obj_head_front_z(prof, (float)side * (obj_eye_x - obj_ew * 0.5f), obj_eye_y + obj_eh * 0.4f);
                float ez2 = obj_head_front_z(prof, (float)side * (obj_eye_x + obj_ew * 0.5f), obj_eye_y + obj_eh * 0.4f);
                if (ez1 > ez) ez = ez1;
                if (ez2 > ez) ez = ez2;
                eye_p[idx] = v3((float)side * obj_eye_x, obj_eye_y, ez + 0.003f);
                eye_n[idx] = v3_norm(v3((float)side * 0.22f, 0.0f, 1.0f));
                float by = obj_eye_y + obj_eh * 1.48f;
                float bz = obj_head_front_z(prof, (float)side * obj_eye_x, by) + 0.0045f;
                brow_p[idx] = v3((float)side * obj_eye_x, by, bz);
                brow_n[idx] = v3_norm(v3((float)side * 0.20f, 0.08f, 1.0f));
            } else {
                eval_anime_head(H, 0.5f + (float)side * 0.066f, 0.460f, H * 0.0022f, &eye_p[idx], &eye_n[idx]);
                eval_anime_head(H, 0.5f + (float)side * 0.065f, 0.566f, H * 0.0035f, &brow_p[idx], &brow_n[idx]);
            }
        }
        if (use_prof) {
            float my = prof->head_y_min + 0.12f * (prof->head_y_max - prof->head_y_min);
            float mz = obj_head_front_z(prof, 0.0f, my) + 0.0035f;
            mouth_p = v3(0.0f, my, mz);
            mouth_n = v3(0.0f, 0.0f, 1.0f);
        } else {
            eval_anime_head(H, 0.5f, 0.275f, H * 0.0026f, &mouth_p, &mouth_n);
        }

        // 7a. Open-Aperture Annular Sclera Ring (ZERO white clipping inside concave iris!)
        CelSubMesh* scl = begin_submesh(mesh, "Face_EyeSclera", 0xFDFDFEu, 0.15f, 0.0f);
        for (int idx = 0; idx < 2; idx++) {
            int side = (idx == 0) ? -1 : 1;
            Vec3 ep = eye_p[idx], en = eye_n[idx];
            float slant = (ir->eyes_sharp ? 0.0018f : 0.0005f) * (float)side * H;
            uint32_t sb = scl->vert_count;
            for (uint32_t i = 0; i <= segs; i++) {
                float a = (float)i / (float)segs * 2.0f * (float)M_PI;
                float sa = sinf(a), ca = cosf(a);
                float y_almond = eh * ((sa >= 0.0f) ? sa : (0.76f * sa));
                float x_out = ew * ca, x_in = iw * 0.95f * ca;
                Vec3 p_out = v3_add(ep, v3(x_out, y_almond + slant * ca, -0.24f * (float)side * x_out - H * 0.0011f * ca * ca));
                Vec3 p_in  = v3_add(ep, v3(x_in, ih * 0.95f * sa + eh * 0.04f, -0.24f * (float)side * x_in - H * 0.0001f));
                push_vert(mesh, scl, p_in,  en, 0.5f + 0.35f * ca, 0.5f + 0.35f * sa);
                push_vert(mesh, scl, p_out, en, 0.5f + 0.50f * ca, 0.5f + 0.50f * sa);
            }
            for (uint32_t i = 0; i < segs; i++) {
                uint32_t a = sb + i * 2;
                push_quad(mesh, scl, a, a + 1, a + 3, a + 2);
            }
        }

        // 7b. Upper Eyelid Drop-Shadow Crescent (soft cool lavender-taupe)
        CelSubMesh* esh = begin_submesh(mesh, "Face_EyeShadow", 0x9C8FA8u, 0.65f, 0.0f);
        for (int idx = 0; idx < 2; idx++) {
            int side = (idx == 0) ? -1 : 1;
            Vec3 ep = eye_p[idx], en = eye_n[idx];
            float slant_y = (ir->eyes_sharp ? 0.0019f : 0.0005f) * H;
            uint32_t sb = esh->vert_count;
            for (uint32_t i = 0; i <= 10; i++) {
                float t = (float)i / 10.0f;
                float a = (float)M_PI * (0.10f + 0.80f * t);
                float sx = (float)side * (ew * 0.96f) * (-cosf(a));
                float sy_top = eh * 0.96f * sinf(a) + slant_y * (-cosf(a));
                float sy_bot = sy_top - eh * (0.24f + 0.14f * sinf(t * (float)M_PI));
                float z_wrap = -0.24f * (float)side * sx;
                push_vert(mesh, esh, v3_add(ep, v3(sx, sy_bot, z_wrap + H * 0.00055f)), en, t, 0.0f);
                push_vert(mesh, esh, v3_add(ep, v3(sx, sy_top, z_wrap + H * 0.00065f)), en, t, 1.0f);
            }
            for (uint32_t i = 0; i < 10; i++) {
                uint32_t a = sb + i * 2;
                push_quad(mesh, esh, a, a + 1, a + 3, a + 2);
            }
        }

        // 7c. Unobstructed 3-Ring Inverted Concave Jewel Iris Dome
        uint32_t iris_top = ir->iris_top_hex ? ir->iris_top_hex : derive_deep_iris_top(ir->iris_color_hex);
        uint32_t iris_mid = blend_rgb_srgb(iris_top, ir->iris_color_hex, 0.62f);
        CelSubMesh* irs = begin_submesh(mesh, "Face_EyeIris", iris_mid, 0.10f, 0.05f);
        static const float ring_r[4] = { 0.0f, 0.44f, 0.84f, 1.0f };
        for (int idx = 0; idx < 2; idx++) {
            int side = (idx == 0) ? -1 : 1;
            Vec3 ep = v3_add(eye_p[idx], v3(0.0f, eh * 0.04f, 0.0f));
            Vec3 en = eye_n[idx];
            uint32_t ic_v = push_vert(mesh, irs, v3_add(ep, v3_scale(en, -H * 0.0011f)), en, 0.5f, 0.5f);
            mesh->vcol[irs->vert_offset + ic_v][0] = (uint16_t)(0.58f * 65535.0f);
            mesh->vcol[irs->vert_offset + ic_v][3] = (uint16_t)(0.30f * 65535.0f);

            uint32_t ring_base[3];
            for (int r = 1; r <= 3; r++) {
                ring_base[r - 1] = irs->vert_count;
                float rk = ring_r[r];
                float z_sag = -H * 0.0011f + H * 0.0015f * rk * rk;
                for (uint32_t i = 0; i <= segs; i++) {
                    float a = (float)i / (float)segs * 2.0f * (float)M_PI;
                    float ca = cosf(a), sa = sinf(a);
                    Vec3 inrm = v3_norm(v3_add(en, v3(-0.32f * ca, -0.32f * sa, 0.0f)));
                    float vx_i = iw * rk * ca;
                    Vec3 vp = v3_add(v3_add(ep, v3_scale(en, z_sag)), v3(vx_i, ih * rk * sa, -0.24f * (float)side * vx_i));
                    uint32_t li = push_vert(mesh, irs, vp, inrm, 0.5f + 0.5f * rk * ca, 0.5f + 0.5f * rk * sa);
                    float lum = 0.72f;
                    float spec = 0.38f;
                    if (r == 3) {
                        lum = 0.32f; // crisp outer limbal ring
                        spec = 0.12f;
                    } else if (sa > 0.0f) {
                        lum = 0.52f - 0.10f * sa; // deep jewel top shadow under lash
                        spec = 0.25f;
                    } else {
                        float low = fminf(1.0f, -sa);
                        lum = 0.78f + 0.22f * low; // luminous lower crescent
                        spec = (r == 2) ? (0.78f + 0.22f * low) : 0.65f;
                    }
                    uint32_t gi = irs->vert_offset + li;
                    mesh->vcol[gi][0] = (uint16_t)(fminf(1.0f, fmaxf(0.18f, lum)) * 65535.0f);
                    mesh->vcol[gi][3] = (uint16_t)(fminf(1.0f, fmaxf(0.0f, spec)) * 65535.0f);
                }
            }
            for (uint32_t i = 0; i < segs; i++) push_tri(mesh, irs, ic_v, ring_base[0] + i, ring_base[0] + i + 1);
            for (int r = 0; r < 2; r++) {
                uint32_t r0 = ring_base[r], r1 = ring_base[r + 1];
                for (uint32_t i = 0; i < segs; i++) push_quad(mesh, irs, r0 + i, r1 + i, r1 + i + 1, r0 + i + 1);
            }
        }

        // 7d. Floating Parallax Pupil (soft jewel-tinted core, smooth 4-point star / diamond / slit / round)
        uint32_t pup_col = blend_rgb_srgb(ir->pupil_color_hex, iris_top, 0.22f);
        CelSubMesh* pup = begin_submesh(mesh, "Face_EyePupil", pup_col, 0.08f, 0.0f);
        for (int idx = 0; idx < 2; idx++) {
            int side = (idx == 0) ? -1 : 1;
            Vec3 ep = v3_add(eye_p[idx], v3(0.0f, eh * 0.04f, 0.0f));
            Vec3 en = eye_n[idx];
            Vec3 pp = v3_add(ep, v3_scale(en, H * 0.00035f));
            float pw = ew * 0.24f, ph = eh * 0.35f;
            uint32_t pc = push_vert(mesh, pup, pp, en, 0.5f, 0.5f);
            for (uint32_t i = 0; i <= segs; i++) {
                float a = (float)i / (float)segs * 2.0f * (float)M_PI;
                float rk = 1.0f;
                float xk = pw, yk = ph;
                if (ir->pupil_kind == PUPIL_DIAMOND) {
                    rk = 0.72f / fmaxf(fabsf(cosf(a)) + fabsf(sinf(a)), 0.55f);
                } else if (ir->pupil_kind == PUPIL_STAR) {
                    rk = 0.76f + 0.24f * cosf(4.0f * a);
                } else if (ir->pupil_kind == PUPIL_SLIT) {
                    xk = pw * 0.44f;
                    yk = ph * 1.25f;
                }
                float vx_p = xk * rk * cosf(a);
                push_vert(mesh, pup, v3_add(pp, v3(vx_p, yk * rk * sinf(a), -0.24f * (float)side * vx_p)), en, 0.5f + 0.5f * cosf(a), 0.5f + 0.5f * sinf(a));
            }
            for (uint32_t i = 0; i < segs; i++) push_tri(mesh, pup, pc, pc + 1 + i, pc + 2 + i);
        }

        // 7e. Dual White Specular Catchlights (jewel upper-left oval + lower-right spark)
        CelSubMesh* hlt = begin_submesh(mesh, "Face_EyeHighlight", 0xFFFFFFu, 0.05f, 0.0f);
        for (int idx = 0; idx < 2; idx++) {
            int side = (idx == 0) ? -1 : 1;
            Vec3 ep = v3_add(eye_p[idx], v3(0.0f, eh * 0.04f, 0.0f));
            Vec3 en = eye_n[idx];
            float hx1 = -ew * 0.25f;
            Vec3 hp = v3_add(ep, v3(hx1, eh * 0.28f, -0.24f * (float)side * hx1 + H * 0.0013f));
            float hr = ew * 0.165f;
            uint32_t hc = push_vert(mesh, hlt, hp, en, 0.5f, 0.5f);
            for (uint32_t i = 0; i <= 12; i++) {
                float a = (float)i / 12.0f * 2.0f * (float)M_PI;
                float ox = hr * cosf(a);
                push_vert(mesh, hlt, v3_add(hp, v3(ox, hr * 0.86f * sinf(a), -0.24f * (float)side * ox)), en, 0.5f + 0.5f * cosf(a), 0.5f + 0.5f * sinf(a));
            }
            for (uint32_t i = 0; i < 12; i++) push_tri(mesh, hlt, hc, hc + 1 + i, hc + 2 + i);

            float hx2 = ew * 0.23f;
            Vec3 hp2 = v3_add(ep, v3(hx2, -eh * 0.28f, -0.24f * (float)side * hx2 + H * 0.0013f));
            float hr2 = ew * 0.080f;
            uint32_t hc2 = push_vert(mesh, hlt, hp2, en, 0.5f, 0.5f);
            for (uint32_t i = 0; i <= 12; i++) {
                float a = (float)i / 12.0f * 2.0f * (float)M_PI;
                float ox = hr2 * cosf(a);
                push_vert(mesh, hlt, v3_add(hp2, v3(ox, hr2 * sinf(a), -0.24f * (float)side * ox)), en, 0.5f + 0.5f * cosf(a), 0.5f + 0.5f * sinf(a));
            }
            for (uint32_t i = 0; i < 12; i++) push_tri(mesh, hlt, hc2, hc2 + 1 + i, hc2 + 2 + i);
        }

        // 7f. 3D Sculpted Winged Upper Eyelashes + Delicate Lower Outer Lash Accent
        CelSubMesh* lash = begin_submesh(mesh, "Face_Eyelashes", ir->lash_color_hex, 0.35f, 0.0f);
        for (int idx = 0; idx < 2; idx++) {
            int side = (idx == 0) ? -1 : 1;
            Vec3 ep = eye_p[idx], en = eye_n[idx];
            float slant_y = (ir->eyes_sharp ? 0.0019f : 0.0005f) * H;
            uint32_t lb = lash->vert_count;
            for (uint32_t i = 0; i <= 16; i++) {
                float t = (float)i / 16.0f;
                float a = (float)M_PI * (0.08f + 0.84f * t);
                float wing = (t > 0.78f) ? ((t - 0.78f) / 0.22f) : 0.0f;
                float lx = (float)side * (ew * (1.06f + 0.20f * wing)) * (-cosf(a));
                float ly = eh * 0.96f * sinf(a) + slant_y * (-cosf(a)) + H * 0.0018f * wing;
                float thick = H * (0.0009f + 0.0031f * sinf(powf(t, 0.82f) * (float)M_PI * 0.88f));
                float z_wrap = -0.24f * (float)side * lx;
                push_vert(mesh, lash, v3_add(ep, v3(lx, ly, z_wrap + H * 0.0018f)), en, t, 0.55f);
                push_vert(mesh, lash, v3_add(ep, v3(lx, ly + thick, z_wrap + H * 0.0022f)), en, t, 1.00f);
            }
            for (uint32_t i = 0; i < 16; i++) {
                uint32_t a = lb + i * 2;
                push_quad(mesh, lash, a, a + 1, a + 3, a + 2);
            }
            // Delicate 6-segment outer-lower lash accent framing the lower eyelid
            uint32_t llo = lash->vert_count;
            for (uint32_t i = 0; i <= 6; i++) {
                float t = (float)i / 6.0f;
                float a = (float)M_PI * (1.58f + 0.34f * t);
                float lx = (float)side * (ew * 1.01f) * cosf(a);
                float ly = eh * 0.78f * sinf(a) + slant_y * cosf(a);
                float lt = H * 0.00058f * (1.0f - 0.55f * (1.0f - t));
                float z_wrap = -0.24f * (float)side * lx;
                push_vert(mesh, lash, v3_add(ep, v3(lx, ly - lt, z_wrap + H * 0.0014f)), en, t, 0.00f);
                push_vert(mesh, lash, v3_add(ep, v3(lx, ly,      z_wrap + H * 0.0015f)), en, t, 0.25f);
            }
            for (uint32_t i = 0; i < 6; i++) {
                uint32_t a = llo + i * 2;
                push_quad(mesh, lash, a, a + 1, a + 3, a + 2);
            }
        }

        // 7g. Floating Anime Eyebrows + Paper-Thin Futae Double-Eyelid Crease
        CelSubMesh* brow = begin_submesh(mesh, "Face_Eyebrows", ir->hair_shadow_hex, 0.45f, 0.0f);
        for (int idx = 0; idx < 2; idx++) {
            int side = (idx == 0) ? -1 : 1;
            Vec3 bp = brow_p[idx], bn = brow_n[idx];
            Vec3 ep = eye_p[idx],  en = eye_n[idx];
            float slant_y = (ir->eyes_sharp ? 0.0019f : 0.0005f) * H;
            uint32_t bb = brow->vert_count;
            for (uint32_t i = 0; i <= 8; i++) {
                float t = (float)i / 8.0f;
                float bx = (float)side * ((t - 0.5f) * ew * 1.92f);
                float by = H * 0.0025f * sinf(t * (float)M_PI) + slant_y * (t - 0.5f);
                float bt = H * (0.0016f * (1.0f - 0.42f * t));
                float z_wrap = -0.24f * (float)side * bx;
                push_vert(mesh, brow, v3_add(bp, v3(bx, by, z_wrap)), bn, t, 0.55f);
                push_vert(mesh, brow, v3_add(bp, v3(bx, by + bt, z_wrap)), bn, t, 1.00f);
            }
            for (uint32_t i = 0; i < 8; i++) {
                uint32_t a = bb + i * 2;
                push_quad(mesh, brow, a, a + 1, a + 3, a + 2);
            }
            // Paper-thin futae double-eyelid crease line above upper lash arch
            uint32_t cb = brow->vert_count;
            for (uint32_t i = 0; i <= 8; i++) {
                float t = (float)i / 8.0f;
                float a = (float)M_PI * (0.18f + 0.64f * t);
                float cx_e = (float)side * (ew * 0.90f) * (-cosf(a));
                float cy_e = eh * 1.24f * sinf(a) + slant_y * (-cosf(a)) * 0.65f;
                float ct = H * 0.00042f * sinf(t * (float)M_PI);
                float z_wrap = -0.24f * (float)side * cx_e;
                push_vert(mesh, brow, v3_add(ep, v3(cx_e, cy_e,      z_wrap + H * 0.0010f)), en, t, 0.00f);
                push_vert(mesh, brow, v3_add(ep, v3(cx_e, cy_e + ct, z_wrap + H * 0.0011f)), en, t, 0.25f);
            }
            for (uint32_t i = 0; i < 8; i++) {
                uint32_t a = cb + i * 2;
                push_quad(mesh, brow, a, a + 1, a + 3, a + 2);
            }
        }

        // 7h. Curved 12-Column Oral Cavity Pocket (smooth rounded 'aa', tongue gradient via atlas)
        if (ir->has_oral_box) {
            CelSubMesh* cav = begin_submesh(mesh, "Face_OralCavity", 0x3A111Du, 0.85f, 0.0f);
            const uint32_t ocols = 12;
            uint32_t cb_o = cav->vert_count;
            for (uint32_t iv = 0; iv <= 1; iv++) {
                float v_uv = (float)iv; // 0 = lower tongue floor, 1 = upper dark palate
                for (uint32_t i = 0; i <= ocols; i++) {
                    float t = (float)i / (float)ocols;
                    float u_m = (t - 0.5f) * 2.0f;
                    float ck = fmaxf(0.18f, 1.0f - 0.75f * u_m * u_m);
                    float mx = u_m * H * 0.0074f;
                    float my = ((iv == 1) ? 0.0007f : -0.0007f) * H * ck + H * 0.0010f * u_m * u_m;
                    float mz = -H * (0.0010f + 0.0009f * (1.0f - ck));
                    push_vert(mesh, cav, v3_add(mouth_p, v3(mx, my, mz)), v3(0, 0, 1), t, v_uv);
                }
            }
            for (uint32_t i = 0; i < ocols; i++) {
                uint32_t a = cb_o + i;
                push_quad(mesh, cav, a, a + 1, a + ocols + 2, a + ocols + 1);
            }

            // 7i. Curved Upper-Arch U-Ribbon Teeth (NO floating lower bar!) + petite left canine fang
            CelSubMesh* tth = begin_submesh(mesh, "Face_Teeth", 0xFFFDF8u, 0.25f, 0.0f);
            const uint32_t tcols = 12;
            uint32_t tb_u = tth->vert_count;
            for (uint32_t iv = 0; iv <= 1; iv++) {
                float v_uv = (float)iv;
                for (uint32_t i = 0; i <= tcols; i++) {
                    float t = (float)i / (float)tcols;
                    float u_m = (t - 0.5f) * 2.0f;
                    float ck = fmaxf(0.20f, 1.0f - 0.75f * u_m * u_m);
                    float mx = u_m * H * 0.0062f;
                    float my = H * 0.0001f + ((iv == 1) ? (H * 0.00065f * ck) : 0.0f) + H * 0.0009f * u_m * u_m;
                    float mz = -H * (0.00075f + 0.0005f * u_m * u_m);
                    push_vert(mesh, tth, v3_add(mouth_p, v3(mx, my, mz)), v3(0, 0, 1), t, v_uv);
                }
            }
            for (uint32_t i = 0; i < tcols; i++) {
                uint32_t a = tb_u + i;
                push_quad(mesh, tth, a, a + 1, a + tcols + 2, a + tcols + 1);
            }
            if (ir->has_fang) {
                float fx = H * 0.0032f, fy_base = H * 0.00045f, fz = -H * 0.00068f;
                uint32_t f0 = push_vert(mesh, tth, v3_add(mouth_p, v3(fx - H * 0.00060f, fy_base, fz)), v3(0,0,1), 0.35f, 1.0f);
                uint32_t f1 = push_vert(mesh, tth, v3_add(mouth_p, v3(fx + H * 0.00060f, fy_base, fz)), v3(0,0,1), 0.65f, 1.0f);
                uint32_t f2 = push_vert(mesh, tth, v3_add(mouth_p, v3(fx, fy_base - H * 0.00070f, fz + H * 0.00005f)), v3(0,0,1), 0.5f, 0.0f);
                push_tri(mesh, tth, f0, f2, f1);
            }
        }

        // 7j. Delicate Tapered Cupid's-Bow Anime Mouth (16 segs per lip, coral-rose)
        CelSubMesh* mth = begin_submesh(mesh, "Face_Mouth", 0xC96E72u, 0.38f, 0.0f);
        Vec3 mp = v3_add(mouth_p, v3(0.0f, 0.0f, H * 0.00025f)), mn = mouth_n;
        uint32_t mb_u = mth->vert_count;
        for (uint32_t i = 0; i <= 16; i++) {
            float t = (float)i / 16.0f;
            float u_m = (t - 0.5f) * 2.0f;
            float mx = u_m * H * 0.0086f;
            float my = H * 0.0015f * u_m * u_m;
            float mt = H * (0.0011f * (1.0f - 0.85f * u_m * u_m));
            push_vert(mesh, mth, v3_add(mp, v3(mx, my, 0.0f)), mn, t, 0.5f);
            push_vert(mesh, mth, v3_add(mp, v3(mx, my + mt, 0.0f)), mn, t, 1.0f);
        }
        for (uint32_t i = 0; i < 16; i++) {
            uint32_t a = mb_u + i * 2;
            push_quad(mesh, mth, a, a + 1, a + 3, a + 2);
        }
        uint32_t mb_d = mth->vert_count;
        for (uint32_t i = 0; i <= 16; i++) {
            float t = (float)i / 16.0f;
            float u_m = (t - 0.5f) * 2.0f;
            float mx = u_m * H * 0.0086f;
            float my = H * 0.0015f * u_m * u_m;
            float mt = H * (0.0011f * (1.0f - 0.85f * u_m * u_m));
            push_vert(mesh, mth, v3_add(mp, v3(mx, my - mt, 0.0f)), mn, t, 0.0f);
            push_vert(mesh, mth, v3_add(mp, v3(mx, my, 0.0f)), mn, t, 0.5f);
        }
        for (uint32_t i = 0; i < 16; i++) {
            uint32_t a = mb_d + i * 2;
            push_quad(mesh, mth, a, a + 1, a + 3, a + 2);
        }
    }
}

static bool ir_has_lower_garment(const SemaCharacterIR* ir) {
    if (!ir) return false;
    for (uint32_t i = 0; i < ir->layer_count; i++) {
        GarmentKind k = ir->layers[i].kind;
        if (k == GARMENT_PLEATED_SKIRT || k == GARMENT_FITTED_SHORTS) return true;
    }
    return false;
}

static void eval_wrap_seams(const SemaCharacterIR* ir, const SemaGarmentLayer* gl, float u, float* t_bot, float* t_top) {
    float th = (u - 0.5f) * 2.0f * (float)M_PI;
    float cth = cosf(th), sth = sinf(th);
    float abs_s = fabsf(sth);
    float front = fmaxf(0.0f, cth);
    float back  = fmaxf(0.0f, -cth);

    if (gl->kind == GARMENT_ASYMMETRIC_VEST) {
        if (gl->vest_cut_kind == 1) { // bolero
            *t_bot = 0.58f + 0.04f * front;
            *t_top = 0.80f - 0.025f * front;
        } else if (gl->vest_cut_kind == 2) { // corset_cinched
            *t_bot = 0.44f - 0.04f * front;
            *t_top = 0.72f - 0.02f * front;
        } else if (gl->vest_cut_kind == 3) { // tailcoat_front
            *t_bot = 0.46f + 0.05f * front - 0.06f * back;
            *t_top = 0.82f - 0.03f * front;
        } else { // cropped_asymmetric
            *t_bot = 0.48f + 0.055f * sth + 0.040f * expf(-powf(sth / 0.25f, 2.0f)) * front;
            *t_top = 0.79f - 0.035f * front;
        }
    } else if (gl->kind == GARMENT_PLEATED_SKIRT) {
        *t_bot = 0.02f; *t_top = 0.44f;
    } else if (gl->kind == GARMENT_FITTED_SHORTS) {
        *t_bot = 0.02f; *t_top = 0.36f;
    } else { // GARMENT_SWEETHEART_BODICE (neckline-aware + seamless waist tuck or full V-cut bodysuit!)
        bool has_lower = ir_has_lower_garment(ir);
        float bot_y = has_lower ? 0.28f : (0.02f + 0.14f * powf(abs_s, 1.45f));
        if (gl->neckline_kind == 1) { // high_mandarin (covers chest/collar, dips cleanly at armholes)
            float armhole_dip = smoothstepf(0.55f, 0.90f, abs_s);
            *t_top = 0.90f - 0.16f * armhole_dip;
            *t_bot = bot_y;
        } else if (gl->neckline_kind == 2) { // off_shoulder
            *t_top = 0.72f - 0.04f * abs_s;
            *t_bot = bot_y;
        } else if (gl->neckline_kind == 3) { // v_plunge
            float vdip = -0.14f * expf(-powf(sth / 0.22f, 2.0f)) * front;
            *t_top = 0.81f + vdip - 0.06f * abs_s;
            *t_bot = bot_y;
        } else if (gl->neckline_kind == 4) { // halter
            float strap = expf(-powf(sth / 0.35f, 2.0f)) * front;
            *t_top = 0.72f + 0.14f * strap - 0.05f * back;
            *t_bot = bot_y;
        } else { // sweetheart
            float dip = -0.075f * expf(-powf(sth / 0.22f, 2.0f))
                        + 0.045f * expf(-powf((abs_s - 0.45f) / 0.28f, 2.0f));
            *t_top = 0.72f + front * (0.05f + dip) - 0.04f * back;
            *t_bot = bot_y;
        }
    }
}

static bool cutout_contains(CutoutKind kind, float uc, float vc) {
    float ru = 0.036f, rv_d = 0.18f;
    float dx = (uc - 0.5f) / ru;
    float dy = (vc - 0.58f) / rv_d;
    if (kind == CUTOUT_TEARDROP) {
        float w = (dy > 0.0f) ? (1.0f - 0.55f * fminf(dy, 1.0f)) : 1.0f;
        return (dx * dx) / fmaxf(w * w, 0.08f) + dy * dy < 0.88f;
    } else if (kind == CUTOUT_HEART) {
        float ay = 1.15f * dy - 0.35f * sqrtf(fabsf(dx) + 0.05f);
        return (dx * dx + ay * ay) < 0.82f;
    } else if (kind == CUTOUT_KEYHOLE) {
        bool top_circle = (dx * dx + (dy - 0.28f) * (dy - 0.28f)) < 0.50f;
        bool slot = (dy >= -0.92f && dy <= 0.15f && fabsf(dx) < (0.36f + 0.20f * (-dy)));
        return top_circle || slot;
    }
    return fabsf(dx) + fabsf(dy) < 1.0f;
}

static void build_wrap_layer_mesh(
    CelMeshSoA* mesh, const SemaCharacterIR* ir,
    const char* name, const SemaGarmentLayer* gl,
    QLength64 off_q, QLength64 thick_q,
    uint32_t hex_col, float rough, float metal, int trim_edge
) {
    CelSubMesh* sub = begin_submesh(mesh, name, hex_col, rough, metal);
    const bool is_trim = (trim_edge != 0);
    if (!is_trim) {
        sub->fabric_dna = gl->fabric_dna;
        sub->dna_scale  = (gl->dna_scale > 0.0f) ? gl->dna_scale : 1.0f;
    }
    const uint32_t cu = 64, rv = is_trim ? 5 : 24, st = cu + 1;
    float o_in = qlen_to_f32(off_q), o_out = qlen_to_f32(off_q + thick_q);
    static Vec3 s_wrap_p[25u * 65u];
    static Vec3 s_wrap_n[25u * 65u];

    // Evaluate torso surface + seams ONCE (reused by outer pass, inner pass, and both rims)
    for (uint32_t iv = 0; iv <= rv; iv++) {
        float v = (float)iv / (float)rv;
        for (uint32_t iu = 0; iu <= cu; iu++) {
            float u = (float)iu / (float)cu;
            float tb, tt; eval_wrap_seams(ir, gl, u, &tb, &tt);
            if (trim_edge == 1)      { tb = tt - 0.015f; tt = tt + 0.007f; }
            else if (trim_edge == 2) { tt = tb + 0.016f; tb = tb - 0.005f; }
            float t = (1.0f - v) * tb + v * tt;
            eval_torso(ir, mesh->obj_prof, u, t, 0.0f, &s_wrap_p[iv * st + iu], &s_wrap_n[iv * st + iu]);
        }
    }

    for (int pass = 0; pass < 2; pass++) {
        uint32_t base = sub->vert_count;
        float off = (pass == 0) ? o_out : o_in;
        float n_sign = (pass == 0) ? 1.0f : -1.0f;
        for (uint32_t iv = 0; iv <= rv; iv++) {
            float v = (float)iv / (float)rv;
            for (uint32_t iu = 0; iu <= cu; iu++) {
                float u = (float)iu / (float)cu;
                Vec3 p_base = s_wrap_p[iv * st + iu];
                Vec3 n = s_wrap_n[iv * st + iu];
                Vec3 p = v3_add(p_base, v3_scale(n, off));
                // Geodesic zero-shear skinning: concentric layers share base-body (u,t) weights!
                push_vert_skinned(mesh, sub, p, p_base, v3_scale(n, n_sign), u, v);
            }
        }
        for (uint32_t iv = 0; iv < rv; iv++)
            for (uint32_t iu = 0; iu < cu; iu++) {
                if (gl->has_cutout && !is_trim) {
                    float uc = ((float)iu + 0.5f) / (float)cu;
                    float vc = ((float)iv + 0.5f) / (float)rv;
                    if (cutout_contains(gl->cutout_kind, uc, vc)) continue;
                }
                uint32_t a = base + iv * st + iu;
                if (pass == 0) push_quad(mesh, sub, a, a + st, a + st + 1, a + 1);
                else           push_quad(mesh, sub, a, a + 1, a + st + 1, a + st);
            }
    }
    for (int edge = 0; edge < 2; edge++) {
        uint32_t rbase = sub->vert_count;
        uint32_t iv_edge = (edge == 0) ? rv : 0u;
        float ry = (edge == 0) ? 0.98f : -0.98f;
        for (uint32_t iu = 0; iu <= cu; iu++) {
            float u = (float)iu / (float)cu;
            Vec3 p_base = s_wrap_p[iv_edge * st + iu];
            Vec3 n = s_wrap_n[iv_edge * st + iu];
            Vec3 po = v3_add(p_base, v3_scale(n, o_out));
            Vec3 pi = v3_add(p_base, v3_scale(n, o_in));
            Vec3 rn = v3_norm(v3(0.15f * n.x, ry, 0.15f * n.z));
            push_vert_skinned(mesh, sub, po, p_base, rn, u, 1.0f);
            push_vert_skinned(mesh, sub, pi, p_base, rn, u, 0.0f);
        }
        for (uint32_t iu = 0; iu < cu; iu++) {
            uint32_t a = rbase + iu * 2;
            if (edge == 0) push_quad(mesh, sub, a, a + 1, a + 3, a + 2);
            else           push_quad(mesh, sub, a, a + 2, a + 3, a + 1);
        }
    }
}

// True A-Line Knife-Pleated Skirt draped from natural waist (t=0.35) over hips & glutes with valley AO
static void build_pleated_skirt_mesh(CelMeshSoA* mesh, const SemaCharacterIR* ir, const SemaGarmentLayer* gl) {
    const float H = qlen_to_f32(ir->height_q);
    const float flare_k = qunit_to_f32(gl->flare);
    const uint32_t pleats = (gl->pleats < 8) ? 16 : ((gl->pleats > 32) ? 32 : gl->pleats);
    const uint32_t cu = 64, rv = 16, st = cu + 1;
    const float y_top = H * 0.605f;
    const float y_bot = H * fminf(0.41f, fmaxf(0.32f, gl->target_y_norm));
    const float base_off = qlen_to_f32(gl->base_offset_q);
    const float thick = qlen_to_f32(gl->thickness_q);

    char lname[32]; snprintf(lname, sizeof(lname), "Layer%u_Garment", gl->layer_idx);
    CelSubMesh* sub = begin_submesh(mesh, lname, gl->color_hex, 0.42f, 0.04f);
    sub->fabric_dna = gl->fabric_dna;
    sub->dna_scale  = (gl->dna_scale > 0.0f) ? gl->dna_scale : 1.0f;

    Vec3 waist_p[65], waist_n[65];
    for (uint32_t iu = 0; iu <= cu; iu++) {
        float u = (float)iu / (float)cu;
        eval_torso(ir, mesh->obj_prof, u, 0.35f, 0.0f, &waist_p[iu], &waist_n[iu]);
    }

    for (int pass = 0; pass < 2; pass++) {
        uint32_t base = sub->vert_count;
        float layer_off = (pass == 0) ? (base_off + thick) : base_off;
        float n_sign = (pass == 0) ? 1.0f : -1.0f;
        for (uint32_t iv = 0; iv <= rv; iv++) {
            float s_down = (float)iv / (float)rv; // 0=waist, 1=hem
            float y = y_top - (y_top - y_bot) * s_down;
            float t_hip = fminf(0.35f, fmaxf(0.15f, (y / H - 0.455f) / 0.430f));
            float hip_pad = H * 0.004f * smoothstepf(0.0f, 0.25f, s_down);
            float flare_r = H * (0.018f + 0.058f * flare_k) * powf(s_down, 1.10f);
            float pleat_env = smoothstepf(0.05f, 0.85f, s_down);
            for (uint32_t iu = 0; iu <= cu; iu++) {
                float u = (float)iu / (float)cu;
                Vec3 wp = waist_p[iu], hp, hn;
                eval_torso(ir, mesh->obj_prof, u, t_hip, 0.0f, &hp, &hn);
                float th = (u - 0.5f) * 2.0f * (float)M_PI;
                float sth = sinf(th), cth = cosf(th);
                float bx = (fabsf(hp.x) > fabsf(wp.x)) ? hp.x : wp.x;
                float bz = (cth >= 0.0f) ? fmaxf(hp.z, wp.z) : fminf(hp.z, wp.z);
                float ph = u * (float)pleats * 2.0f * (float)M_PI;
                float wave = sinf(ph) + 0.28f * sinf(2.0f * ph);
                float d_wave = cosf(ph) + 0.56f * cosf(2.0f * ph);
                float pleat_r = H * 0.011f * wave * pleat_env;
                float rad_x = bx + sth * (layer_off + hip_pad + flare_r + pleat_r);
                float rad_z = bz + cth * (layer_off + hip_pad + flare_r + pleat_r);
                Vec3 p = v3(rad_x, y, rad_z);
                // Analytical slope normal across knife pleats so every fold shades crisply
                Vec3 tang = v3(cth, 0.0f, -sth);
                float slope = 0.55f * pleat_env * d_wave;
                Vec3 n = v3_norm(v3_scale(v3_add(v3(sth, 0.14f * flare_k, cth), v3_scale(tang, -slope)), n_sign));
                Vec3 ref_p = v3(bx, y, bz);
                uint32_t li = push_vert_skinned(mesh, sub, p, ref_p, n, u, 1.0f - s_down);
                // Bake pleat-valley AO (0.74 .. 1.0) into COLOR_0.R
                float valley = 0.5f + 0.5f * wave;
                float ao = 0.74f + 0.26f * valley;
                mesh->vcol[sub->vert_offset + li][0] = (uint16_t)(fminf(1.0f, fmaxf(0.55f, ao)) * 65535.0f);
            }
        }
        for (uint32_t iv = 0; iv < rv; iv++)
            for (uint32_t iu = 0; iu < cu; iu++) {
                uint32_t a = base + iv * st + iu;
                if (pass == 0) push_quad(mesh, sub, a, a + 1, a + st + 1, a + st);
                else           push_quad(mesh, sub, a, a + st, a + st + 1, a + 1);
            }
    }
    if (gl->has_gold_trim) {
        char tname[32]; snprintf(tname, sizeof(tname), "Layer%u_GoldTrim", gl->layer_idx);
        CelSubMesh* tr = begin_submesh(mesh, tname, gl->trim_color_hex, 0.22f, 0.88f);
        uint32_t tb = tr->vert_count;
        float band_off = base_off + thick + 0.0025f;
        for (uint32_t iv = 0; iv <= 1; iv++) {
            float y = y_top + ((iv == 0) ? (-0.006f * H) : (0.005f * H));
            for (uint32_t iu = 0; iu <= cu; iu++) {
                float u = (float)iu / (float)cu;
                Vec3 wn = waist_n[iu];
                Vec3 wp = v3_add(waist_p[iu], v3_scale(wn, band_off));
                push_vert_skinned(mesh, tr, v3(wp.x, y, wp.z), wp, wn, u, (float)iv);
            }
        }
        for (uint32_t iu = 0; iu < cu; iu++) {
            uint32_t a = tb + iu;
            push_quad(mesh, tr, a, a + st, a + st + 1, a + 1);
        }
        // Pleat-following metallic gold hem pinstripe ring (s_down = 0.90 .. 0.945)
        uint32_t hb = tr->vert_count;
        static const float hem_s[2] = { 0.90f, 0.945f };
        for (int iv = 0; iv < 2; iv++) {
            float s_down = hem_s[iv];
            float y = y_top - (y_top - y_bot) * s_down;
            float t_hip = fminf(0.35f, fmaxf(0.15f, (y / H - 0.455f) / 0.430f));
            float hip_pad = H * 0.004f * smoothstepf(0.0f, 0.25f, s_down);
            float flare_r = H * (0.018f + 0.058f * flare_k) * powf(s_down, 1.10f);
            float pleat_env = smoothstepf(0.05f, 0.85f, s_down);
            for (uint32_t iu = 0; iu <= cu; iu++) {
                float u = (float)iu / (float)cu;
                Vec3 wp = waist_p[iu], hp, hn;
                eval_torso(ir, mesh->obj_prof, u, t_hip, 0.0f, &hp, &hn);
                float th = (u - 0.5f) * 2.0f * (float)M_PI;
                float sth = sinf(th), cth = cosf(th);
                float bx = (fabsf(hp.x) > fabsf(wp.x)) ? hp.x : wp.x;
                float bz = (cth >= 0.0f) ? fmaxf(hp.z, wp.z) : fminf(hp.z, wp.z);
                float ph = u * (float)pleats * 2.0f * (float)M_PI;
                float wave = sinf(ph) + 0.28f * sinf(2.0f * ph);
                float d_wave = cosf(ph) + 0.56f * cosf(2.0f * ph);
                float pleat_r = H * 0.011f * wave * pleat_env;
                float rad_off = base_off + thick + 0.0018f * H + hip_pad + flare_r + pleat_r;
                Vec3 p = v3(bx + sth * rad_off, y, bz + cth * rad_off);
                Vec3 tang = v3(cth, 0.0f, -sth);
                float slope = 0.55f * pleat_env * d_wave;
                Vec3 n = v3_norm(v3_add(v3(sth, 0.14f * flare_k, cth), v3_scale(tang, -slope)));
                push_vert_skinned(mesh, tr, p, v3(bx, y, bz), n, u, (float)iv);
            }
        }
        for (uint32_t iu = 0; iu < cu; iu++) {
            uint32_t a = hb + iu;
            push_quad(mesh, tr, a, a + 1, a + st + 1, a + st);
        }
        // 16-segment 2-manifold 3D diamond gold waist belt buckle/clasp (contiguous inside tr!)
        {
            const int bsegs = 16;
            const float u_c = 0.50f;
            const float ru_in = 0.007f, ry_in = 0.0055f * H;
            const float ru_out = 0.018f, ry_out = 0.0140f * H;
            const float buckle_off = base_off + thick + 0.0042f;
            static const float ddu[4] = {  0.0f,  1.0f,  0.0f, -1.0f };
            static const float ddy[4] = {  1.0f,  0.0f, -1.0f,  0.0f };
            uint32_t kb = tr->vert_count;
            for (int k = 0; k < bsegs; k++) {
                int e = k / 4;
                float f = (float)(k % 4) / 4.0f;
                float du = ddu[e] * (1.0f - f) + ddu[(e + 1) % 4] * f;
                float dy = ddy[e] * (1.0f - f) + ddy[(e + 1) % 4] * f;
                Vec3 pi_b, ni_b, po_b, no_b;
                eval_torso(ir, mesh->obj_prof, u_c + du * ru_in,  0.35f, buckle_off, &pi_b, &ni_b);
                eval_torso(ir, mesh->obj_prof, u_c + du * ru_out, 0.35f, buckle_off, &po_b, &no_b);
                pi_b.y = y_top + dy * ry_in;
                po_b.y = y_top + dy * ry_out;
                push_vert_skinned(mesh, tr, pi_b, waist_p[32], ni_b, (float)k / (float)bsegs, 0.0f);
                push_vert_skinned(mesh, tr, po_b, waist_p[32], no_b, (float)k / (float)bsegs, 1.0f);
            }
            for (int k = 0; k < bsegs; k++) {
                int kn = (k + 1) % bsegs;
                push_quad(mesh, tr, kb + (uint32_t)(k * 2), kb + (uint32_t)(k * 2 + 1),
                          kb + (uint32_t)(kn * 2 + 1), kb + (uint32_t)(kn * 2));
            }
        }
    }
}

static void build_cutout_bezel_mesh(CelMeshSoA* mesh, const SemaCharacterIR* ir, const SemaGarmentLayer* gl) {
    char bname[32]; snprintf(bname, sizeof(bname), "Layer%u_CutoutTrim", gl->layer_idx);
    uint32_t col = gl->has_gold_trim ? gl->trim_color_hex : 0xF4C465u;
    CelSubMesh* sub = begin_submesh(mesh, bname, col, 0.20f, 0.90f);
    float off_in  = qlen_to_f32(gl->base_offset_q);
    float off_out = qlen_to_f32(gl->base_offset_q + gl->thickness_q) + 0.0012f;

    const int segs = 24;
    // Generous inner-to-outer bezel completely hides coarse grid quad edges beneath smooth gold frame
    float ru_in = 0.024f, rv_in = 0.12f;
    float ru_out = 0.058f, rv_out = 0.29f;

    uint32_t base = sub->vert_count;
    for (int k = 0; k < segs; k++) {
        float du = 0.0f, dv = 0.0f;
        if (gl->cutout_kind == CUTOUT_DIAMOND) {
            static const float ddu[4] = {  0.0f,  1.0f,  0.0f, -1.0f };
            static const float ddv[4] = {  1.0f,  0.0f, -1.0f,  0.0f };
            int e = k / 6;
            float f = (float)(k % 6) / 6.0f;
            du = ddu[e] * (1.0f - f) + ddu[(e + 1) % 4] * f;
            dv = ddv[e] * (1.0f - f) + ddv[(e + 1) % 4] * f;
        } else {
            float a = (float)k / (float)segs * 2.0f * (float)M_PI;
            float ca = cosf(a), sa = sinf(a);
            if (gl->cutout_kind == CUTOUT_TEARDROP) {
                float w = (sa > 0.0f) ? (1.0f - 0.45f * sa) : 1.0f;
                du = ca * w * 0.92f;
                dv = sa * 0.95f;
            } else if (gl->cutout_kind == CUTOUT_HEART) {
                du = 0.90f * ca * (0.78f + 0.22f * (1.0f + sa));
                dv = 0.78f * sa + 0.28f * fabsf(ca);
            } else {
                float kw = (sa < -0.15f) ? 0.62f : 0.92f;
                du = ca * kw;
                dv = sa * 0.95f;
            }
        }
        float ui = 0.5f + du * ru_in,  vi = 0.58f + dv * rv_in;
        float uo = 0.5f + du * ru_out, vo = 0.58f + dv * rv_out;
        float tbi, tti, tbo, tto;
        eval_wrap_seams(ir, gl, ui, &tbi, &tti);
        eval_wrap_seams(ir, gl, uo, &tbo, &tto);
        Vec3 pi, ni, po, no;
        eval_torso(ir, mesh->obj_prof, ui, (1.0f - vi) * tbi + vi * tti, off_in,  &pi, &ni);
        eval_torso(ir, mesh->obj_prof, uo, (1.0f - vo) * tbo + vo * tto, off_out, &po, &no);
        push_vert(mesh, sub, pi, ni, (float)k / (float)segs, 0.0f);
        push_vert(mesh, sub, po, no, (float)k / (float)segs, 1.0f);
    }
    for (int k = 0; k < segs; k++) {
        int kn = (k + 1) % segs;
        push_quad(mesh, sub, base + k * 2, base + k * 2 + 1, base + kn * 2 + 1, base + kn * 2);
    }
}

static float swallowtail_back_envelope_z(const SemaCharacterIR* ir, const ObjBodyProfile* prof, float H, float y) {
    float t_y = fminf(0.355f, fmaxf(0.15f, (y / H - 0.455f) / 0.430f));
    Vec3 wp, wn, hp, hn;
    eval_torso(ir, prof, 0.0f, 0.355f, 0.0f, &wp, &wn);
    eval_torso(ir, prof, 0.0f, t_y,    0.0f, &hp, &hn);
    float env_z = fminf(wp.z, hp.z) - 0.009f * H;

    if (ir) {
        for (uint32_t i = 0; i < ir->layer_count; i++) {
            const SemaGarmentLayer* sk = &ir->layers[i];
            if (sk->kind != GARMENT_PLEATED_SKIRT) continue;
            float sk_top = H * 0.605f;
            float sk_bot = H * fminf(0.41f, fmaxf(0.32f, sk->target_y_norm));
            if (y <= sk_top + 0.015f * H) {
                float s_raw = fmaxf(0.0f, (sk_top - y) / fmaxf(sk_top - sk_bot, 0.01f));
                float s_sk = fminf(1.0f, s_raw);
                float sk_flare_k = qunit_to_f32(sk->flare);
                float sk_off = qlen_to_f32(sk->base_offset_q + sk->thickness_q);
                float sk_hip_pad = H * 0.004f * smoothstepf(0.0f, 0.25f, s_sk);
                float sk_flare = H * (0.018f * smoothstepf(0.0f, 0.18f, s_sk) + 0.058f * sk_flare_k * powf(s_sk, 1.10f));
                float sk_pleat = H * 0.014f * smoothstepf(0.05f, 0.85f, s_sk);
                float below_drape = H * 0.008f * fmaxf(0.0f, s_raw - 1.0f);
                float sk_z = fminf(wp.z, hp.z) - (sk_off + sk_hip_pad + sk_flare + sk_pleat + below_drape) - 0.006f * H;
                if (sk_z < env_z) env_z = sk_z;
            }
        }
    }
    if (prof && prof->active) {
        float min_bz = obj_torso_back_z(prof, y) - 0.012f;
        if (env_z > min_bz) env_z = min_bz;
    }
    return env_z;
}

static Vec3 eval_swallowtail_pt(
    const SemaCharacterIR* ir, float H, Vec3 waist_back, float y_end, float flare_k,
    float lane, float w, float s, float z_off, const ObjBodyProfile* prof
) {
    float root_x = waist_back.x + lane * H * 0.032f;
    float width = H * (0.028f + 0.052f * s * (0.5f + 0.5f * flare_k));
    float swallow_notch = H * 0.058f * (1.0f - fabsf(w)) * smoothstepf(0.62f, 1.0f, s);
    float x = root_x + lane * H * (0.032f + 0.115f * flare_k) * powf(s, 1.15f) + w * width;
    float y = waist_back.y - (waist_back.y - y_end) * s + swallow_notch;
    float z = waist_back.z - H * 0.058f * sinf(s * 1.35f) - H * 0.038f * s
              + H * 0.011f * cosf(w * 2.2f) * s;
    float env_z = swallowtail_back_envelope_z(ir, prof, H, y);
    if (z > env_z) z = env_z;
    float camber_z = -H * 0.022f * (0.5f - 0.5f * lane * w) * (0.30f + 0.70f * s);
    return v3(x, y, z + camber_z + z_off);
}

static void build_swallowtail_mesh(CelMeshSoA* mesh, const SemaCharacterIR* ir, const SemaGarmentLayer* gl) {
    const float H = qlen_to_f32(ir->height_q);
    const float flare_k = qunit_to_f32(gl->flare);
    const uint32_t count = (gl->tail_count == 4) ? 4 : 2;
    Vec3 waist_back, waist_n;
    eval_torso(ir, mesh->obj_prof, 0.0f, 0.355f, qlen_to_f32(gl->base_offset_q) + 0.004f, &waist_back, &waist_n);
    float y_end = H * gl->target_y_norm, thick = 0.0024f;
    const uint32_t cols = 12, rows = 20, st = cols + 1;

    for (int face = 0; face < 2; face++) {
        char mname[32];
        snprintf(mname, sizeof(mname), face == 0 ? "Layer%u_Swallowtails" : "Layer%u_SwallowtailLining", gl->layer_idx);
        uint32_t col = (face == 0) ? gl->color_hex : (gl->lining_color_hex ? gl->lining_color_hex : 0x2A1832u);
        CelSubMesh* sub = begin_submesh(mesh, mname, col, 0.36f, 0.06f);
        if (face == 0) {
            sub->fabric_dna = gl->fabric_dna;
            sub->dna_scale  = (gl->dna_scale > 0.0f) ? gl->dna_scale : 1.0f;
        }
        float z_off = (face == 0) ? -thick : 0.0f;
        float nz_sign = (face == 0) ? -1.0f : 1.0f;

        for (uint32_t idx = 0; idx < count; idx++) {
            float lane = ((float)idx / (float)(count - 1)) * 2.0f - 1.0f;
            uint32_t base = sub->vert_count;
            for (uint32_t ir_v = 0; ir_v <= rows; ir_v++) {
                float s = (float)ir_v / (float)rows;
                for (uint32_t ic = 0; ic <= cols; ic++) {
                    float w = ((float)ic / (float)cols) * 2.0f - 1.0f;
                    Vec3 p = eval_swallowtail_pt(ir, H, waist_back, y_end, flare_k, lane, w, s, z_off, mesh->obj_prof);
                    Vec3 pw = v3_sub(eval_swallowtail_pt(ir, H, waist_back, y_end, flare_k, lane, w + 0.05f, s, z_off, mesh->obj_prof),
                                     eval_swallowtail_pt(ir, H, waist_back, y_end, flare_k, lane, w - 0.05f, s, z_off, mesh->obj_prof));
                    Vec3 ps = v3_sub(eval_swallowtail_pt(ir, H, waist_back, y_end, flare_k, lane, w, fminf(1.0f, s + 0.02f), z_off, mesh->obj_prof),
                                     eval_swallowtail_pt(ir, H, waist_back, y_end, flare_k, lane, w, fmaxf(0.0f, s - 0.02f), z_off, mesh->obj_prof));
                    Vec3 n = v3_norm(v3_cross(pw, ps));
                    if (n.z * nz_sign < 0.0f) n = v3_scale(n, -1.0f);
                    push_vert(mesh, sub, p, n, (w + 1.0f) * 0.5f, s);
                }
            }
            for (uint32_t ir_v = 0; ir_v < rows; ir_v++)
                for (uint32_t ic = 0; ic < cols; ic++) {
                    uint32_t a = base + ir_v * st + ic;
                    if (face == 0) push_quad(mesh, sub, a, a + 1, a + st + 1, a + st);
                    else           push_quad(mesh, sub, a, a + st, a + st + 1, a + 1);
                }
        }
    }
}

static Vec3 eval_cape_pt(float H, float y_top, float y_end, float x_min, float x_max, float u, float s, float z_off, const ObjBodyProfile* prof) {
    float spread = 1.0f + 0.62f * powf(s, 1.15f);
    float x = ((1.0f - u) * x_min + u * x_max) * spread;
    float hem_dip = H * 0.024f * sinf(u * (float)M_PI) * s;
    float y = y_top - (y_top - y_end) * s - hem_dip;
    float folds = H * 0.011f * sinf(u * 4.0f * (float)M_PI) * smoothstepf(0.12f, 1.0f, s);
    float back_arch = -H * (0.048f + 0.048f * smoothstepf(0.0f, 0.45f, s) + 0.032f * s);
    float z = back_arch + folds + H * 0.014f * cosf((u - 0.5f) * 3.14159f) * (1.0f - 0.55f * s);
    if (prof && prof->active) {
        float min_bz = obj_torso_back_z(prof, y) - 0.014f;
        if (z > min_bz) z = min_bz;
    }
    return v3(x, y, z + z_off);
}

static void build_draped_cape_mesh(CelMeshSoA* mesh, const SemaCharacterIR* ir, const SemaGarmentLayer* gl) {
    const float H = qlen_to_f32(ir->height_q);
    const uint32_t cols = 20, rows = 22, st = cols + 1;
    float y_top = H * 0.805f;
    float y_end = H * gl->target_y_norm;
    float x_min = (gl->cape_side == 1) ? -H * 0.015f : -H * 0.115f;
    float x_max = (gl->cape_side == -1) ? H * 0.015f :  H * 0.115f;

    for (int face = 0; face < 2; face++) {
        char mname[32];
        snprintf(mname, sizeof(mname), face == 0 ? "Layer%u_DrapedCape" : "Layer%u_CapeLining", gl->layer_idx);
        uint32_t col = (face == 0) ? gl->color_hex : (gl->lining_color_hex ? gl->lining_color_hex : 0x2A1832u);
        CelSubMesh* sub = begin_submesh(mesh, mname, col, 0.40f, 0.05f);
        if (face == 0) {
            sub->fabric_dna = gl->fabric_dna;
            sub->dna_scale  = (gl->dna_scale > 0.0f) ? gl->dna_scale : 1.0f;
        }
        uint32_t base = sub->vert_count;
        float z_off = (face == 0) ? -0.0024f : 0.0f;
        float nz_s  = (face == 0) ? -1.0f : 1.0f;
        for (uint32_t iv = 0; iv <= rows; iv++) {
            float s = (float)iv / (float)rows;
            for (uint32_t ic = 0; ic <= cols; ic++) {
                float u = (float)ic / (float)cols;
                Vec3 p  = eval_cape_pt(H, y_top, y_end, x_min, x_max, u, s, z_off, mesh->obj_prof);
                Vec3 pu = v3_sub(eval_cape_pt(H, y_top, y_end, x_min, x_max, fminf(1.0f, u + 0.02f), s, z_off, mesh->obj_prof),
                                 eval_cape_pt(H, y_top, y_end, x_min, x_max, fmaxf(0.0f, u - 0.02f), s, z_off, mesh->obj_prof));
                Vec3 ps = v3_sub(eval_cape_pt(H, y_top, y_end, x_min, x_max, u, fminf(1.0f, s + 0.02f), z_off, mesh->obj_prof),
                                 eval_cape_pt(H, y_top, y_end, x_min, x_max, u, fmaxf(0.0f, s - 0.02f), z_off, mesh->obj_prof));
                Vec3 n = v3_norm(v3_cross(pu, ps));
                if (n.z * nz_s < 0.0f) n = v3_scale(n, -1.0f);
                push_vert(mesh, sub, p, n, u, s);
            }
        }
        for (uint32_t iv = 0; iv < rows; iv++)
            for (uint32_t ic = 0; ic < cols; ic++) {
                uint32_t a = base + iv * st + ic;
                if (face == 0) push_quad(mesh, sub, a, a + 1, a + st + 1, a + st);
                else           push_quad(mesh, sub, a, a + st, a + st + 1, a + 1);
            }
    }
}

static void build_neckwear_mesh(CelMeshSoA* mesh, const SemaCharacterIR* ir, const ObjBodyProfile* prof) {
    if (!ir || ir->neckwear_kind == 0) return;
    const float H = qlen_to_f32(ir->height_q);
    const uint32_t gold_hex = find_ir_gold_hex(ir);
    const uint32_t segs = 28;
    const bool use_prof = (prof && prof->active);
    const float t_bot = 0.916f, t_top = 0.937f;
    const float off_band = 0.0020f;

    // 1. Neckwear_Band (slim choker collar + optional twin cravat ribbon tails)
    CelSubMesh* band = begin_submesh(mesh, "Neckwear_Band", ir->neckwear_color_hex, 0.44f, 0.05f);
    uint32_t bb = band->vert_count;
    for (int iv = 0; iv < 2; iv++) {
        float t = (iv == 0) ? t_bot : t_top;
        for (uint32_t iu = 0; iu <= segs; iu++) {
            float u = (float)iu / (float)segs;
            Vec3 p, n;
            eval_torso(ir, use_prof ? prof : NULL, u, t, off_band, &p, &n);
            push_vert(mesh, band, p, n, u, (float)iv);
        }
    }
    for (uint32_t iu = 0; iu < segs; iu++) {
        uint32_t a = bb + iu;
        push_quad(mesh, band, a, a + segs + 1, a + segs + 2, a + 1);
    }
    if (ir->neckwear_kind == 2) { // alchemist_cravat twin short silk ribbon tails
        Vec3 front_p, front_n;
        eval_torso(ir, use_prof ? prof : NULL, 0.50f, t_bot, off_band + 0.0016f, &front_p, &front_n);
        const uint32_t cols = 4, rows = 6, st = cols + 1;
        for (int side = -1; side <= 1; side += 2) {
            uint32_t rb = band->vert_count;
            for (uint32_t ir_v = 0; ir_v <= rows; ir_v++) {
                float s = (float)ir_v / (float)rows;
                float cx = front_p.x + (float)side * H * (0.0055f + 0.013f * s);
                float hw = H * (0.0062f + 0.0042f * s);
                float y  = front_p.y - H * 0.048f * s;
                float z  = front_p.z + H * (0.016f * s + 0.005f * sinf(s * (float)M_PI));
                for (uint32_t ic = 0; ic <= cols; ic++) {
                    float w = ((float)ic / (float)cols) * 2.0f - 1.0f;
                    Vec3 p = v3(cx + w * hw, y + (ir_v == rows ? H * 0.005f * (1.0f - fabsf(w)) : 0.0f), z);
                    Vec3 n = v3_norm(v3((float)side * 0.12f, 0.18f, 1.0f));
                    push_vert(mesh, band, p, n, (w + 1.0f) * 0.5f, s);
                }
            }
            for (uint32_t ir_v = 0; ir_v < rows; ir_v++)
                for (uint32_t ic = 0; ic < cols; ic++) {
                    uint32_t a = rb + ir_v * st + ic;
                    push_quad(mesh, band, a, a + 1, a + st + 1, a + st);
                }
        }
    }

    // 2. Neckwear_GoldTrim (thin top & bottom metallic gold piping rings)
    CelSubMesh* gtr = begin_submesh(mesh, "Neckwear_GoldTrim", gold_hex, 0.20f, 0.90f);
    static const float trim_t[2][2] = { {0.914f, 0.919f}, {0.934f, 0.939f} };
    for (int ri = 0; ri < 2; ri++) {
        uint32_t tb = gtr->vert_count;
        for (int iv = 0; iv < 2; iv++) {
            float t = trim_t[ri][iv];
            for (uint32_t iu = 0; iu <= segs; iu++) {
                float u = (float)iu / (float)segs;
                Vec3 p, n;
                eval_torso(ir, use_prof ? prof : NULL, u, t, off_band + 0.0012f, &p, &n);
                push_vert(mesh, gtr, p, n, u, (float)iv);
            }
        }
        for (uint32_t iu = 0; iu < segs; iu++) {
            uint32_t a = tb + iu;
            push_quad(mesh, gtr, a, a + segs + 1, a + segs + 2, a + 1);
        }
    }

    // 3. Neckwear_Gem (refined faceted front throat jewel)
    CelSubMesh* gem = begin_submesh(mesh, "Neckwear_Gem", ir->neckwear_gem_hex, 0.06f, 0.18f);
    Vec3 gp, gn;
    eval_torso(ir, use_prof ? prof : NULL, 0.50f, 0.5f * (t_bot + t_top), off_band + 0.0024f, &gp, &gn);
    Vec3 tang = v3_norm(v3_cross(v3(0.0f, 1.0f, 0.0f), gn));
    Vec3 bitg = v3_norm(v3_cross(gn, tang));
    float grx = H * 0.0042f, gry = H * 0.0056f, gd = H * 0.0028f;
    Vec3 gc = v3_add(gp, v3_scale(gn, gd * 1.45f));
    uint32_t g0 = push_vert(mesh, gem, gc, gn, 0.5f, 0.5f);
    for (int k = 0; k <= 8; k++) {
        float a = (float)k / 8.0f * 2.0f * (float)M_PI;
        float ca = cosf(a), sa = sinf(a);
        Vec3 vp = v3_add(gp, v3_add(v3_scale(tang, ca * grx), v3_add(v3_scale(bitg, sa * gry), v3_scale(gn, gd * 0.45f))));
        Vec3 vn = v3_norm(v3_add(gn, v3_add(v3_scale(tang, ca * 0.30f), v3_scale(bitg, sa * 0.30f))));
        push_vert(mesh, gem, vp, vn, 0.5f + 0.5f * ca, 0.5f + 0.5f * sa);
    }
    for (int k = 0; k < 8; k++) push_tri(mesh, gem, g0, g0 + 1 + (uint32_t)k, g0 + 2 + (uint32_t)k);
}

// ----------------------------------------------------------------------------
// 7. BINARY glTF 2.0 (.glb) EXPORTER WITH HUMANOID SKIN + JOINTS_0 + WEIGHTS_0
// ----------------------------------------------------------------------------

typedef struct { float u0, v0, u1, v1; } UVTile;

static bool try_shelf_pack_uv(
    const uint32_t* order, uint32_t n,
    const float* nom_w, const float* nom_h,
    float pad, float scale, UVTile* out_tiles
) {
    float x = 0.0f, y = 0.0f, row_h = 0.0f;
    for (uint32_t k = 0; k < n; k++) {
        uint32_t s = order[k];
        float tw = nom_w[s] * scale + 2.0f * pad;
        float th = nom_h[s] * scale + 2.0f * pad;
        if (tw > 1.0f || th > 1.0f) return false;
        if (x > 0.0f && x + tw > 1.0f) {
            y += row_h;
            x = 0.0f;
            row_h = 0.0f;
        }
        if (y + th > 1.0f) return false;
        out_tiles[s].u0 = x + pad;
        out_tiles[s].v0 = y + pad;
        out_tiles[s].u1 = x + tw - pad;
        out_tiles[s].v1 = y + th - pad;
        x += tw;
        if (th > row_h) row_h = th;
    }
    return true;
}

static void pack_uv_atlas_soa(const CelMeshSoA* mesh, UVTile out_tiles[MAX_SUBMESHES]) {
    const uint32_t n = mesh->submesh_count;
    if (n == 0) return;

    // Minimum 8px margin on every side of every tile in a 2048x2048 atlas
    const float pad = 8.0f / 2048.0f;
    uint8_t tier[MAX_SUBMESHES];
    float nom_w[MAX_SUBMESHES], nom_h[MAX_SUBMESHES];
    uint32_t order[MAX_SUBMESHES];

    for (uint32_t s = 0; s < n; s++) {
        const char* nm = mesh->submeshes[s].name;
        if (strcmp(nm, "Head_AnimeFace") == 0) {
            tier[s] = 1; nom_w[s] = 1.66f; nom_h[s] = 1.66f;
        } else if (strcmp(nm, "Face_EyeIris") == 0) {
            tier[s] = 1; nom_w[s] = 1.42f; nom_h[s] = 1.42f;
        } else if (strcmp(nm, "Face_EyeSclera") == 0) {
            tier[s] = 2; nom_w[s] = 0.72f; nom_h[s] = 0.72f;
        } else if (strncmp(nm, "Face_", 5) == 0) {
            tier[s] = 3; nom_w[s] = 0.40f; nom_h[s] = 0.40f;
        } else if (strcmp(nm, "Hair_StrandField") == 0) {
            tier[s] = 2; nom_w[s] = 0.88f; nom_h[s] = 1.08f; // 0 deg vertical V alignment
        } else if (strcmp(nm, "Body_AnimeSkin") == 0) {
            tier[s] = 2; nom_w[s] = 1.00f; nom_h[s] = 1.00f;
        } else if (strstr(nm, "_Garment") || strstr(nm, "DrapedCape") || strstr(nm, "Swallowtails") || strcmp(nm, "Sleeves_DetachedPuff") == 0) {
            tier[s] = 2; nom_w[s] = 1.04f; nom_h[s] = 1.04f;
        } else if (strstr(nm, "Vision") || strstr(nm, "CutoutTrim")) {
            tier[s] = 3; nom_w[s] = 0.42f; nom_h[s] = 0.42f;
        } else {
            tier[s] = 3; nom_w[s] = 0.56f; nom_h[s] = 0.56f;
        }
        order[s] = s;
    }

    // Insertion sort by (tier asc, nom_h desc, nom_w desc, index asc)
    for (uint32_t i = 1; i < n; i++) {
        uint32_t key = order[i];
        int j = (int)i - 1;
        while (j >= 0) {
            uint32_t cur = order[j];
            bool swap = (tier[cur] > tier[key]) ||
                        (tier[cur] == tier[key] && nom_h[cur] < nom_h[key]) ||
                        (tier[cur] == tier[key] && fabsf(nom_h[cur] - nom_h[key]) < 1e-5f && nom_w[cur] < nom_w[key]);
            if (!swap) break;
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key;
    }

    float lo = 0.005f, hi = 1.0f;
    for (int it = 0; it < 28; it++) {
        float mid = 0.5f * (lo + hi);
        if (try_shelf_pack_uv(order, n, nom_w, nom_h, pad, mid, out_tiles)) lo = mid;
        else hi = mid;
    }
    (void)try_shelf_pack_uv(order, n, nom_w, nom_h, pad, lo, out_tiles);
}

static double bench_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void sanitize_json_name(const char* src, char* dst, size_t cap) {
    size_t n = 0;
    for (size_t i = 0; src[i] != '\0' && n + 1 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-' || c == ' ')
            dst[n++] = (char)c;
        else
            dst[n++] = '_';
    }
    dst[n] = '\0';
    if (n == 0 && cap > 1) { dst[0] = 'C'; dst[1] = '\0'; }
}

static void jp_fmt(char* buf, size_t cap, size_t* io_len, const char* fmt, ...) {
    if (*io_len >= cap) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + *io_len, cap - *io_len, fmt, ap);
    va_end(ap);
    if (n > 0) {
        size_t rem = cap - *io_len;
        *io_len += ((size_t)n < rem) ? (size_t)n : (rem - 1);
    }
}

static bool submesh_included_in_layer(const char* name, ExportLayerMode mode) {
    if (mode == EXPORT_LAYER_ALL) return true;
    bool is_hair = (strncmp(name, "Hair_", 5) == 0);
    bool is_body = (strcmp(name, "Body_AnimeSkin") == 0 || strcmp(name, "Head_AnimeFace") == 0 || strncmp(name, "Face_", 5) == 0);
    if (mode == EXPORT_LAYER_BALD_BODY)   return is_body;
    if (mode == EXPORT_LAYER_HAIR_ONLY)   return is_hair;
    if (mode == EXPORT_LAYER_OUTFIT_ONLY) return !is_body && !is_hair;
    return true;
}

static bool probe_vulkan_gpu(uint32_t* out_gpu_count) {
    if (out_gpu_count) *out_gpu_count = 0;
    void* lib = dlopen("libvulkan.so.1", RTLD_LAZY);
    if (!lib) return false;
    typedef void (*PFN_vkVoid)(void);
    typedef PFN_vkVoid (*PFN_vkGetInstanceProcAddr)(void*, const char*);
    typedef int (*PFN_vkCreateInstance)(const void*, const void*, void**);
    typedef int (*PFN_vkEnumeratePhysicalDevices)(void*, uint32_t*, void*);
    typedef void (*PFN_vkDestroyInstance)(void*, const void*);
    PFN_vkGetInstanceProcAddr gipa = NULL;
    void* sym = dlsym(lib, "vkGetInstanceProcAddr");
    memcpy(&gipa, &sym, sizeof(gipa));
    if (!gipa) { dlclose(lib); return false; }

    PFN_vkVoid v_ci = gipa(NULL, "vkCreateInstance");
    PFN_vkCreateInstance vk_ci = NULL;
    memcpy(&vk_ci, &v_ci, sizeof(vk_ci));
    if (!vk_ci) { dlclose(lib); return false; }

    struct { int sType; const void* pNext; uint32_t flags; const void* pApp; uint32_t lcnt; const char* const* lnames; uint32_t ecnt; const char* const* enames; } ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = 1; // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    void* inst = NULL;
    if (vk_ci(&ci, NULL, &inst) != 0 || !inst) { dlclose(lib); return false; }

    PFN_vkVoid v_epd = gipa(inst, "vkEnumeratePhysicalDevices");
    PFN_vkVoid v_di  = gipa(inst, "vkDestroyInstance");
    PFN_vkEnumeratePhysicalDevices vk_epd = NULL;
    PFN_vkDestroyInstance vk_di = NULL;
    memcpy(&vk_epd, &v_epd, sizeof(vk_epd));
    memcpy(&vk_di,  &v_di,  sizeof(vk_di));
    uint32_t cnt = 0;
    if (vk_epd) (void)vk_epd(inst, &cnt, NULL);
    if (vk_di) vk_di(inst, NULL);
    dlclose(lib);
    if (out_gpu_count) *out_gpu_count = cnt;
    return cnt > 0;
}

static bool emit_spirv_compute_shader(const char* out_spv) {
    // Valid minimal SPIR-V 1.3 Compute Shader module (LocalSize 64x1x1, OpCapability Shader, GLSL450)
    static const uint32_t spv_words[] = {
        0x07230203u, // Magic number
        0x00010300u, // Version 1.3
        0x43454C31u, // Generator: CelestiaDSL ('CEL1')
        0x00000008u, // Bound
        0x00000000u, // Schema
        (2u << 16) | 17u, 1u,                           // OpCapability Shader
        (6u << 16) | 11u, 1u, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0x00000000u, // OpExtInstImport "GLSL.std.450"
        (3u << 16) | 14u, 0u, 1u,                       // OpMemoryModel Logical GLSL450
        (5u << 16) | 15u, 5u, 4u, 0x6E69616Du, 0u,      // OpEntryPoint GLCompute %4 "main"
        (6u << 16) | 16u, 4u, 17u, 64u, 1u, 1u,         // OpExecutionMode %4 LocalSize 64 1 1
        (2u << 16) | 19u, 2u,                           // OpTypeVoid %2
        (3u << 16) | 33u, 3u, 2u,                       // OpTypeFunction %3 %2
        (5u << 16) | 54u, 2u, 4u, 0u, 3u,               // OpFunction %2 None %3 (%4)
        (2u << 16) | 248u, 5u,                          // OpLabel %5
        (1u << 16) | 253u,                              // OpReturn
        (1u << 16) | 56u                                // OpFunctionEnd
    };
    FILE* f = fopen(out_spv, "wb");
    if (!f) return false;
    size_t nw = sizeof(spv_words) / sizeof(spv_words[0]);
    bool ok = (fwrite(spv_words, 4, nw, f) == nw);
    fclose(f);
    return ok;
}

// Pure-C23 Slice-by-8 CRC32 (~8x faster for multi-channel 512x512 PNG encoding)
static uint32_t png_crc32(const uint8_t* data, size_t len) {
    static bool init = false;
    static uint32_t tbl[8][256];
    if (!init) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            tbl[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = tbl[0][i];
            for (int s = 1; s < 8; s++) {
                c = (c >> 8) ^ tbl[0][c & 0xFFu];
                tbl[s][i] = c;
            }
        }
        init = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    size_t i = 0;
    while (i + 8u <= len) {
        uint32_t lo, hi;
        memcpy(&lo, data + i, 4u);
        memcpy(&hi, data + i + 4u, 4u);
        lo ^= c;
        c = tbl[7][ lo        & 0xFFu] ^ tbl[6][(lo >> 8)  & 0xFFu]
          ^ tbl[5][(lo >> 16) & 0xFFu] ^ tbl[4][ lo >> 24]
          ^ tbl[3][ hi        & 0xFFu] ^ tbl[2][(hi >> 8)  & 0xFFu]
          ^ tbl[1][(hi >> 16) & 0xFFu] ^ tbl[0][ hi >> 24];
        i += 8u;
    }
    while (i < len) c = tbl[0][(c ^ data[i++]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static uint32_t png_adler32(const uint8_t* data, size_t len) {
    uint32_t a = 1u, b = 0u;
    size_t i = 0;
    while (i < len) {
        size_t blk = len - i;
        if (blk > 5552u) blk = 5552u;
        size_t k = 0;
        while (k + 4u <= blk) {
            a += data[i];     b += a;
            a += data[i + 1]; b += a;
            a += data[i + 2]; b += a;
            a += data[i + 3]; b += a;
            i += 4u; k += 4u;
        }
        while (k < blk) { a += data[i++]; b += a; k++; }
        a %= 65521u; b %= 65521u;
    }
    return (b << 16) | a;
}

static void wr_be32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)(v & 0xFFu);
}

#define CEL_PNG_RAW_CAP (512u * (512u * 3u + 1u))
static uint8_t s_png_raw[CEL_PNG_RAW_CAP];

static size_t calc_stored_png_size(uint32_t w, uint32_t h, uint32_t bpp) {
    const size_t stride = (size_t)w * (size_t)bpp;
    const size_t raw_len = (size_t)h * (stride + 1u);
    const size_t max_blk = 65535u;
    const size_t num_blks = (raw_len + max_blk - 1u) / max_blk;
    const size_t zlen = 2u + num_blks * 5u + raw_len + 4u;
    return 8u + (12u + 13u) + (12u + zlen) + 12u;
}

static bool encode_png_stored_into(
    const uint8_t* pix, uint32_t w, uint32_t h, uint32_t bpp, uint8_t color_type,
    uint8_t* out, size_t out_cap, size_t* out_len
) {
    const size_t stride = (size_t)w * (size_t)bpp;
    const size_t raw_len = (size_t)h * (stride + 1u);
    const size_t max_blk = 65535u;
    const size_t num_blks = (raw_len + max_blk - 1u) / max_blk;
    const size_t zlen = 2u + num_blks * 5u + raw_len + 4u;
    const size_t total = 8u + (12u + 13u) + (12u + zlen) + 12u;
    if (raw_len > CEL_PNG_RAW_CAP || total > out_cap || !out) return false;
    uint8_t* raw = s_png_raw;
    for (uint32_t y = 0; y < h; y++) {
        size_t ro = (size_t)y * (stride + 1u);
        raw[ro] = 0u; // PNG filter type 0 (None)
        memcpy(raw + ro + 1u, pix + (size_t)y * stride, stride);
    }
    size_t pos = 0;
    static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    memcpy(out + pos, sig, 8); pos += 8;
    wr_be32(out + pos, 13u); pos += 4;
    uint8_t* ih_tag = out + pos;
    memcpy(out + pos, "IHDR", 4); pos += 4;
    wr_be32(out + pos, w); pos += 4;
    wr_be32(out + pos, h); pos += 4;
    out[pos++] = 8u; out[pos++] = color_type; out[pos++] = 0u; out[pos++] = 0u; out[pos++] = 0u;
    wr_be32(out + pos, png_crc32(ih_tag, 17u)); pos += 4;
    wr_be32(out + pos, (uint32_t)zlen); pos += 4;
    uint8_t* id_tag = out + pos;
    memcpy(out + pos, "IDAT", 4); pos += 4;
    out[pos++] = 0x78u; out[pos++] = 0x01u;
    size_t rem = raw_len, off = 0;
    while (rem > 0) {
        size_t chunk = (rem > max_blk) ? max_blk : rem;
        uint8_t bfinal = (chunk == rem) ? 1u : 0u;
        uint16_t clen = (uint16_t)chunk;
        uint16_t nlen = (uint16_t)(~clen);
        out[pos++] = bfinal;
        out[pos++] = (uint8_t)(clen & 0xFFu);
        out[pos++] = (uint8_t)(clen >> 8);
        out[pos++] = (uint8_t)(nlen & 0xFFu);
        out[pos++] = (uint8_t)(nlen >> 8);
        memcpy(out + pos, raw + off, chunk);
        pos += chunk; off += chunk; rem -= chunk;
    }
    wr_be32(out + pos, png_adler32(raw, raw_len)); pos += 4;
    wr_be32(out + pos, png_crc32(id_tag, 4u + zlen)); pos += 4;
    wr_be32(out + pos, 0u); pos += 4;
    uint8_t* ie_tag = out + pos;
    memcpy(out + pos, "IEND", 4); pos += 4;
    wr_be32(out + pos, png_crc32(ie_tag, 4u)); pos += 4;
    if (out_len) *out_len = pos;
    return true;
}

// ----------------------------------------------------------------------------
// AOT Binary DNA Pack Loader (celestia_dna_pack.cdna, static BSS, CRC32)
// ----------------------------------------------------------------------------
#define CDNA_MAX_FABRICS 8u
#define CDNA_MAX_EYES    4u
#define CDNA_TILE_SZ     128u
#define CDNA_FAB_BYTES   (CDNA_TILE_SZ * CDNA_TILE_SZ * 8u)
#define CDNA_EYE_BYTES   (CDNA_TILE_SZ * CDNA_TILE_SZ * 4u)

typedef struct {
    char     magic[4];
    uint32_t version;
    uint32_t tile_sz;
    uint32_t fabric_count;
    uint32_t eye_count;
    uint32_t crc32;
    uint32_t reserved[2];
} CdnaHeader;

typedef struct {
    char     name[32];
    uint8_t  fabric_class;
    uint8_t  uv_rep_u;
    uint8_t  uv_rep_v;
    uint8_t  pad;
    float    ink_w;
    float    metal_w;
    float    sheen_w;
    float    normal_str;
    uint32_t reserved[3];
} CdnaFabricMeta;

typedef struct {
    char  name[24];
    float caustic_gain;
    float limbal_gain;
} CdnaEyeMeta;

static_assert(sizeof(CdnaHeader) == 32u, "CdnaHeader must be 32 bytes");
static_assert(sizeof(CdnaFabricMeta) == 64u, "CdnaFabricMeta must be 64 bytes");
static_assert(sizeof(CdnaEyeMeta) == 32u, "CdnaEyeMeta must be 32 bytes");

typedef struct {
    uint32_t       fabric_count;
    uint32_t       eye_count;
    CdnaFabricMeta fabrics[CDNA_MAX_FABRICS];
    CdnaEyeMeta    eyes[CDNA_MAX_EYES];
    uint8_t        fab_pix[CDNA_MAX_FABRICS][CDNA_FAB_BYTES];
    uint8_t        eye_pix[CDNA_MAX_EYES][CDNA_EYE_BYTES];
} CelestiaDnaPack;

static CelestiaDnaPack s_dna_pack;
static bool s_dna_loaded = false;

static bool try_load_cdna_file(const char* path) {
    if (!path || !path[0]) return false;
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz < (long)sizeof(CdnaHeader) || fsz > 4 * 1024 * 1024) { fclose(f); return false; }
    static uint8_t s_cdna_buf[2 * 1024 * 1024];
    if ((size_t)fsz > sizeof(s_cdna_buf)) { fclose(f); return false; }
    if (fread(s_cdna_buf, 1, (size_t)fsz, f) != (size_t)fsz) { fclose(f); return false; }
    fclose(f);

    CdnaHeader hdr;
    memcpy(&hdr, s_cdna_buf, sizeof(hdr));
    if (memcmp(hdr.magic, "CDNA", 4) != 0 || hdr.version != 1u || hdr.tile_sz != CDNA_TILE_SZ) return false;
    if (hdr.fabric_count > CDNA_MAX_FABRICS || hdr.eye_count > CDNA_MAX_EYES) return false;

    size_t pay_off = sizeof(CdnaHeader);
    size_t pay_len = (size_t)fsz - pay_off;
    size_t need = (size_t)hdr.fabric_count * (sizeof(CdnaFabricMeta) + CDNA_FAB_BYTES)
                + (size_t)hdr.eye_count    * (sizeof(CdnaEyeMeta)    + CDNA_EYE_BYTES);
    if (pay_len != need) return false;
    if (png_crc32(s_cdna_buf + pay_off, pay_len) != hdr.crc32) return false;

    memset(&s_dna_pack, 0, sizeof(s_dna_pack));
    s_dna_pack.fabric_count = hdr.fabric_count;
    s_dna_pack.eye_count    = hdr.eye_count;
    size_t cur = pay_off;
    memcpy(s_dna_pack.fabrics, s_cdna_buf + cur, (size_t)hdr.fabric_count * sizeof(CdnaFabricMeta));
    cur += (size_t)hdr.fabric_count * sizeof(CdnaFabricMeta);
    for (uint32_t i = 0; i < hdr.fabric_count; i++) {
        memcpy(s_dna_pack.fab_pix[i], s_cdna_buf + cur, CDNA_FAB_BYTES);
        cur += CDNA_FAB_BYTES;
    }
    memcpy(s_dna_pack.eyes, s_cdna_buf + cur, (size_t)hdr.eye_count * sizeof(CdnaEyeMeta));
    cur += (size_t)hdr.eye_count * sizeof(CdnaEyeMeta);
    for (uint32_t i = 0; i < hdr.eye_count; i++) {
        memcpy(s_dna_pack.eye_pix[i], s_cdna_buf + cur, CDNA_EYE_BYTES);
        cur += CDNA_EYE_BYTES;
    }
    s_dna_loaded = true;
    return true;
}

static bool load_celestia_dna_pack(const char* explicit_path, const char* argv0) {
    if (explicit_path && try_load_cdna_file(explicit_path)) return true;
    if (try_load_cdna_file("data/celestia_dna_pack.cdna")) return true;
    if (try_load_cdna_file("celestia/data/celestia_dna_pack.cdna")) return true;
    if (argv0) {
        const char* slash = strrchr(argv0, '/');
        if (slash) {
            char rel[512];
            size_t dl = (size_t)(slash - argv0);
            if (dl < sizeof(rel) - 40u) {
                memcpy(rel, argv0, dl);
                snprintf(rel + dl, sizeof(rel) - dl, "/data/celestia_dna_pack.cdna");
                if (try_load_cdna_file(rel)) return true;
            }
        }
    }
    return false;
}

static float eval_face_sdf_threshold(float nu, float nv) {
    float fx = (nu - 0.5f) / 0.25f; // [-1..+1] across front face hemisphere
    if (fx < -1.25f) fx = -1.25f;
    if (fx >  1.25f) fx =  1.25f;
    float t = 0.380f + 0.340f * fx + 0.055f * tanhf(fx * 2.0f);
    // Brow & under-chin organic wrap
    t -= 0.065f * smoothstepf(0.56f, 0.80f, nv);
    t -= 0.050f * (1.0f - smoothstepf(0.14f, 0.28f, nv));
    // Crisp nose-bridge cast shadow separating the opposite cheek triangle
    float nx_d = (fx + 0.065f) / 0.065f;
    float ny_d = (nv - 0.395f) / 0.055f;
    t -= 0.112f * expf(-(nx_d * nx_d + ny_d * ny_d));
    // Iconic HoYoverse Rembrandt cheek-light triangle on opposite (-X) malar cheek
    float tri_v = (nv - 0.305f) / 0.125f;
    if (tri_v > 0.0f && tri_v < 1.15f) {
        float env_v = smoothstepf(0.0f, 0.25f, tri_v) * (1.0f - smoothstepf(0.85f, 1.15f, tri_v));
        float half_w = 0.036f + 0.105f * fminf(1.0f, tri_v);
        float dx_tri = (fx + 0.285f) / half_w;
        t += 0.108f * expf(-dx_tri * dx_tri * 1.35f) * env_v;
    }
    return fminf(1.0f, fmaxf(0.0f, t));
}

static uint8_t* encode_gray16_png_stored(const uint16_t* gray16, uint32_t w, uint32_t h, size_t* out_len) {
    static uint8_t s_sdf_png_raw[65536];
    static uint8_t s_sdf_png_out[73728];
    const size_t stride = (size_t)w * 2u;
    const size_t raw_len = (stride + 1u) * (size_t)h;
    const size_t max_blk = 65535u;
    const size_t num_blks = (raw_len + max_blk - 1u) / max_blk;
    const size_t zlen = 2u + num_blks * 5u + raw_len + 4u;
    const size_t total = 8u + (12u + 13u) + (12u + zlen) + 12u;
    if (raw_len > sizeof(s_sdf_png_raw) || total > sizeof(s_sdf_png_out)) return NULL;
    uint8_t* raw = s_sdf_png_raw;
    uint8_t* out = s_sdf_png_out;
    for (uint32_t y = 0; y < h; y++) {
        size_t ro = (size_t)y * (stride + 1u);
        raw[ro] = 0u; // PNG filter type 0 (None)
        const uint16_t* src_row = gray16 + (size_t)y * (size_t)w;
        uint8_t* dst = raw + ro + 1u;
        for (uint32_t x = 0; x < w; x++) {
            uint16_t v = src_row[x];
            dst[x * 2u + 0u] = (uint8_t)(v >> 8);
            dst[x * 2u + 1u] = (uint8_t)(v & 0xFFu);
        }
    }

    size_t pos = 0;
    static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    memcpy(out + pos, sig, 8); pos += 8;

    // IHDR (16-bit grayscale: bit_depth=16, color_type=0)
    wr_be32(out + pos, 13u); pos += 4;
    uint8_t* ih_tag = out + pos;
    memcpy(out + pos, "IHDR", 4); pos += 4;
    wr_be32(out + pos, w); pos += 4;
    wr_be32(out + pos, h); pos += 4;
    out[pos++] = 16u; out[pos++] = 0u; out[pos++] = 0u; out[pos++] = 0u; out[pos++] = 0u;
    wr_be32(out + pos, png_crc32(ih_tag, 17u)); pos += 4;

    // IDAT (stored DEFLATE stream inside zlib wrapper)
    wr_be32(out + pos, (uint32_t)zlen); pos += 4;
    uint8_t* id_tag = out + pos;
    memcpy(out + pos, "IDAT", 4); pos += 4;
    out[pos++] = 0x78u; out[pos++] = 0x01u;
    size_t rem = raw_len, off = 0;
    while (rem > 0) {
        size_t chunk = (rem > max_blk) ? max_blk : rem;
        uint8_t bfinal = (chunk == rem) ? 1u : 0u;
        uint16_t clen = (uint16_t)chunk;
        uint16_t nlen = (uint16_t)(~clen);
        out[pos++] = bfinal;
        out[pos++] = (uint8_t)(clen & 0xFFu);
        out[pos++] = (uint8_t)(clen >> 8);
        out[pos++] = (uint8_t)(nlen & 0xFFu);
        out[pos++] = (uint8_t)(nlen >> 8);
        memcpy(out + pos, raw + off, chunk);
        pos += chunk; off += chunk; rem -= chunk;
    }
    wr_be32(out + pos, png_adler32(raw, raw_len)); pos += 4;
    wr_be32(out + pos, png_crc32(id_tag, 4u + zlen)); pos += 4;

    // IEND
    wr_be32(out + pos, 0u); pos += 4;
    uint8_t* ie_tag = out + pos;
    memcpy(out + pos, "IEND", 4); pos += 4;
    wr_be32(out + pos, png_crc32(ie_tag, 4u)); pos += 4;

    if (out_len) *out_len = pos;
    return out;
}

static const uint8_t* get_cached_face_sdf128_png(size_t* out_len) {
    static bool s_sdf128_init = false;
    static uint8_t s_sdf128_png[73728];
    static size_t s_sdf128_png_len = 0;
    if (!s_sdf128_init) {
        static uint16_t s_sdf128_u16[128u * 128u];
        float fx_arr[128], base_x[128], nx_exp[128];
        for (uint32_t px = 0; px < 128u; px++) {
            float u = ((float)px + 0.5f) / 128.0f;
            float fx = (u - 0.5f) / 0.25f;
            if (fx < -1.25f) fx = -1.25f;
            if (fx >  1.25f) fx =  1.25f;
            fx_arr[px] = fx;
            base_x[px] = 0.380f + 0.340f * fx + 0.055f * tanhf(fx * 2.0f);
            float nx_d = (fx + 0.065f) / 0.065f;
            nx_exp[px] = expf(-(nx_d * nx_d));
        }
        for (uint32_t py = 0; py < 128u; py++) {
            float v = 1.0f - ((float)py + 0.5f) / 128.0f;
            float brow_chin_y = 0.065f * smoothstepf(0.56f, 0.80f, v)
                              + 0.050f * (1.0f - smoothstepf(0.14f, 0.28f, v));
            float ny_d = (v - 0.395f) / 0.055f;
            float ny_exp = 0.112f * expf(-(ny_d * ny_d));
            float tri_v = (v - 0.305f) / 0.125f;
            bool has_tri = (tri_v > 0.0f && tri_v < 1.15f);
            float tri_amp = 0.0f, inv_hw = 0.0f;
            if (has_tri) {
                float env_v = smoothstepf(0.0f, 0.25f, tri_v) * (1.0f - smoothstepf(0.85f, 1.15f, tri_v));
                float half_w = 0.036f + 0.105f * fminf(1.0f, tri_v);
                inv_hw = 1.0f / half_w;
                tri_amp = 0.108f * env_v;
            }
            uint16_t* row = &s_sdf128_u16[py * 128u];
            for (uint32_t px = 0; px < 128u; px++) {
                float t = base_x[px] - brow_chin_y - ny_exp * nx_exp[px];
                if (has_tri) {
                    float dx_tri = (fx_arr[px] + 0.285f) * inv_hw;
                    t += tri_amp * expf(-dx_tri * dx_tri * 1.35f);
                }
                t = fminf(1.0f, fmaxf(0.0f, t));
                row[px] = (uint16_t)(t * 65535.0f + 0.5f);
            }
        }
        size_t len = 0;
        uint8_t* enc = encode_gray16_png_stored(s_sdf128_u16, 128u, 128u, &len);
        if (!enc || len > sizeof(s_sdf128_png)) return NULL;
        memcpy(s_sdf128_png, enc, len);
        s_sdf128_png_len = len;
        s_sdf128_init = true;
    }
    if (out_len) *out_len = s_sdf128_png_len;
    return s_sdf128_png;
}

static uint8_t clamp_u8_f(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 255.0f) return 255u;
    return (uint8_t)(v + 0.5f);
}

// Fast 512x512 Procedural HoYoverse UV Texture Atlas Baker (iris striations, hair fibers,
// cheek blush, sheer stocking denier + lace band, fabric ombre, gold pinstripes, pink tongue)
#define CEL_ATLAS_SZ 512u
#define CEL_AUX_SZ   256u
static uint8_t resolve_active_eye_dna(const SemaCharacterIR* ir) {
    if (!s_dna_loaded || s_dna_pack.eye_count == 0) return 0;
    if (!ir || ir->eye_dna == 255) return 0;
    if (ir->eye_dna >= 1 && ir->eye_dna <= s_dna_pack.eye_count) return ir->eye_dna;
    // Auto-select by pupil motif
    if (ir->pupil_kind == PUPIL_STAR && s_dna_pack.eye_count >= 1) return 1;
    if (ir->pupil_kind == PUPIL_DIAMOND && s_dna_pack.eye_count >= 3) return 3;
    return (s_dna_pack.eye_count >= 2) ? 2 : 1;
}

static void bake_celestia_dna_atlases(
    const CelMeshSoA* mesh, const SemaCharacterIR* ir,
    const UVTile uv_tiles[MAX_SUBMESHES], const uint32_t* exp_list, uint32_t exp_count,
    uint8_t* out_rgb, uint8_t* out_ilm, uint8_t* out_nrm
) {
    static bool sin_init = false;
    static float sin_lut[256];
    static float s_iris_rad[64][64];
    static uint8_t s_iris_ang[64][64];
    if (!sin_init) {
        for (int i = 0; i < 256; i++) sin_lut[i] = sinf((float)i * (2.0f * (float)M_PI / 256.0f));
        for (int iy = 0; iy < 64; iy++) {
            float dy = (((float)iy + 0.5f) / 64.0f - 0.5f) * 2.0f;
            for (int ix = 0; ix < 64; ix++) {
                float dx = (((float)ix + 0.5f) / 64.0f - 0.5f) * 2.0f;
                s_iris_rad[iy][ix] = sqrtf(dx * dx + dy * dy);
                float ang = atan2f(dy, dx);
                s_iris_ang[iy][ix] = (uint8_t)(((int)(ang * (24.0f * 256.0f / (2.0f * (float)M_PI)))) & 255);
            }
        }
        sin_init = true;
    }
    const size_t npx = (size_t)CEL_ATLAS_SZ * (size_t)CEL_ATLAS_SZ;
    memset(out_rgb, 36u, npx * 3u);
    const size_t naux = (size_t)CEL_AUX_SZ * (size_t)CEL_AUX_SZ;
    uint32_t* ilm_u32 = (uint32_t*)out_ilm;
    for (size_t i = 0; i < naux; i++) {
        ilm_u32[i] = 0xFF008020u; // R=32, G=128, B=0, A=255
        out_nrm[i * 3 + 0] = 128u;
        out_nrm[i * 3 + 1] = 128u;
        out_nrm[i * 3 + 2] = 255u;
    }

    const uint32_t gold_hex = find_ir_gold_hex(ir);
    const float gr_f = (float)((gold_hex >> 16) & 0xFFu);
    const float gg_f = (float)((gold_hex >> 8) & 0xFFu);
    const float gb_f = (float)(gold_hex & 0xFFu);

    const uint32_t iris_top = (ir && ir->iris_top_hex) ? ir->iris_top_hex : derive_deep_iris_top(ir ? ir->iris_color_hex : 0x3BA4E8u);
    const uint32_t iris_bot = ir ? ir->iris_color_hex : 0x6CE5FFu;
    const float it_r = (float)((iris_top >> 16) & 0xFFu), it_g = (float)((iris_top >> 8) & 0xFFu), it_b = (float)(iris_top & 0xFFu);
    const float ib_r = (float)((iris_bot >> 16) & 0xFFu), ib_g = (float)((iris_bot >> 8) & 0xFFu), ib_b = (float)(iris_bot & 0xFFu);

    const uint32_t hshd_hex = ir ? ir->hair_shadow_hex : 0x5E76A6u;
    const float hs_r = (float)((hshd_hex >> 16) & 0xFFu), hs_g = (float)((hshd_hex >> 8) & 0xFFu), hs_b = (float)(hshd_hex & 0xFFu);

    const uint32_t blush_hex = ir ? ir->blush_color_hex : 0xFF8C8Cu;
    const float bl_r = (float)((blush_hex >> 16) & 0xFFu), bl_g = (float)((blush_hex >> 8) & 0xFFu), bl_b = (float)(blush_hex & 0xFFu);
    const float bl_int = ir ? qunit_to_f32(ir->blush_intensity) : 0.30f;

    const uint8_t active_eye_dna = resolve_active_eye_dna(ir);
    const float pad_uv = 1.5f / (float)CEL_ATLAS_SZ; // 1px dilation safely inside 2px tile margin

    for (uint32_t ei = 0; ei < exp_count; ei++) {
        uint32_t s = exp_list[ei];
        const CelSubMesh* sm = &mesh->submeshes[s];
        const char* nm = sm->name;
        UVTile tile = uv_tiles[s];
        float tw = fmaxf(tile.u1 - tile.u0, 1e-5f);
        float th = fmaxf(tile.v1 - tile.v0, 1e-5f);
        const float inv_tw = 1.0f / tw;
        const float inv_th = 1.0f / th;
        const float nu_step = inv_tw / (float)CEL_ATLAS_SZ;

        float br = (float)((sm->hex_color >> 16) & 0xFFu);
        float bg = (float)((sm->hex_color >> 8) & 0xFFu);
        float bb = (float)(sm->hex_color & 0xFFu);

        int kind = 0; // 0=base, 1=iris, 2=hair, 3=head, 4=body, 5=stockings, 6=skirt, 7=cloth_hem_top, 8=oral
        if (strcmp(nm, "Face_EyeIris") == 0) kind = 1;
        else if (strcmp(nm, "Hair_StrandField") == 0) kind = 2;
        else if (strcmp(nm, "Head_AnimeFace") == 0) kind = 3;
        else if (strcmp(nm, "Body_AnimeSkin") == 0) kind = 4;
        else if (strcmp(nm, "Legwear_Stockings") == 0) kind = 5;
        else if (strstr(nm, "Swallowtails") || strstr(nm, "DrapedCape") || strcmp(nm, "Sleeves_DetachedPuff") == 0) kind = 7;
        else if (strstr(nm, "_Garment")) kind = 6;
        else if (strcmp(nm, "Face_OralCavity") == 0) kind = 8;
        const bool is_outer_layer = (kind == 6) && strstr(nm, "Layer") && !strstr(nm, "Layer1_");

        const bool use_fab_dna = (s_dna_loaded && sm->fabric_dna >= 1 && sm->fabric_dna <= s_dna_pack.fabric_count);
        const CdnaFabricMeta* fmeta = use_fab_dna ? &s_dna_pack.fabrics[sm->fabric_dna - 1u] : NULL;
        const uint8_t* fpix = use_fab_dna ? s_dna_pack.fab_pix[sm->fabric_dna - 1u] : NULL;
        const float d_scale = (sm->dna_scale > 0.0f) ? sm->dna_scale : 1.0f;
        const bool is_male = (ir && archetype_is_male(ir->archetype));

        // Precompute Tri-Tone OKLab Ramp once per DNA submesh (zero per-pixel powf/expf!)
        float sh_r = br * 0.62f, sh_g = bg * 0.62f, sh_b = bb * 0.68f;
        float hi_r = fminf(255.0f, br * 1.18f + 16.0f), hi_g = fminf(255.0f, bg * 1.18f + 16.0f), hi_b = fminf(255.0f, bb * 1.18f + 18.0f);
        float ik_r = br * 0.22f, ik_g = bg * 0.22f, ik_b = bb * 0.26f;
        float fab_rep_u = 1.0f, fab_rep_v = 1.0f, fab_ink_w = 0.45f, fab_met_on = 0.0f;
        if (use_fab_dna) {
            OKLab lab = hex_to_oklab(sm->hex_color);
            const bool is_silk = (fmeta->fabric_class == 0u);
            const float sh_l_mul = is_silk ? 0.84f : 0.68f;
            const float ik_l_mul = is_silk ? 0.56f : 0.26f;
            OKLab sl = { fmaxf(lab.L * sh_l_mul, 0.06f), lab.a * 1.12f + (is_silk ? 0.006f : 0.012f), lab.b * 0.94f - (is_silk ? 0.012f : 0.010f) };
            OKLab hl = { fminf(lab.L * (is_silk ? 1.10f : 1.18f) + (is_silk ? 0.04f : 0.08f), 0.97f), lab.a * 0.90f, lab.b * 0.92f };
            OKLab il = { fmaxf(lab.L * ik_l_mul, 0.04f), lab.a * 1.10f, lab.b * 1.05f };
            float srgb_l[3], hrgb_l[3], irgb_l[3];
            oklab_to_linear_rgb(sl, srgb_l);
            oklab_to_linear_rgb(hl, hrgb_l);
            oklab_to_linear_rgb(il, irgb_l);
            sh_r = powf(fmaxf(0.0f, srgb_l[0]), 1.0f / 2.2f) * 255.0f;
            sh_g = powf(fmaxf(0.0f, srgb_l[1]), 1.0f / 2.2f) * 255.0f;
            sh_b = powf(fmaxf(0.0f, srgb_l[2]), 1.0f / 2.2f) * 255.0f;
            hi_r = powf(fmaxf(0.0f, hrgb_l[0]), 1.0f / 2.2f) * 255.0f;
            hi_g = powf(fmaxf(0.0f, hrgb_l[1]), 1.0f / 2.2f) * 255.0f;
            hi_b = powf(fmaxf(0.0f, hrgb_l[2]), 1.0f / 2.2f) * 255.0f;
            ik_r = powf(fmaxf(0.0f, irgb_l[0]), 1.0f / 2.2f) * 255.0f;
            ik_g = powf(fmaxf(0.0f, irgb_l[1]), 1.0f / 2.2f) * 255.0f;
            ik_b = powf(fmaxf(0.0f, irgb_l[2]), 1.0f / 2.2f) * 255.0f;
            fab_rep_u = (float)(fmeta->uv_rep_u ? fmeta->uv_rep_u : 1u) * d_scale;
            fab_rep_v = (float)(fmeta->uv_rep_v ? fmeta->uv_rep_v : 1u) * d_scale;
            fab_ink_w = fmeta->ink_w * (is_silk ? 0.24f : 0.65f);
            fab_met_on = (fmeta->fabric_class == 2u || fmeta->fabric_class == 3u) ? fmeta->metal_w : 0.0f;
        }

        int x0 = (int)floorf((tile.u0 - pad_uv) * (float)CEL_ATLAS_SZ);
        int x1 = (int)ceilf ((tile.u1 + pad_uv) * (float)CEL_ATLAS_SZ);
        int y0 = (int)floorf((1.0f - (tile.v1 + pad_uv)) * (float)CEL_ATLAS_SZ);
        int y1 = (int)ceilf ((1.0f - (tile.v0 - pad_uv)) * (float)CEL_ATLAS_SZ);
        if (x0 < 0) x0 = 0;
        if (y0 < 0) y0 = 0;
        if (x1 >= (int)CEL_ATLAS_SZ) x1 = (int)CEL_ATLAS_SZ - 1;
        if (y1 >= (int)CEL_ATLAS_SZ) y1 = (int)CEL_ATLAS_SZ - 1;

        if (kind == 0 && !use_fab_dna) {
            uint8_t cr8 = (uint8_t)((sm->hex_color >> 16) & 0xFFu);
            uint8_t cg8 = (uint8_t)((sm->hex_color >> 8) & 0xFFu);
            uint8_t cb8 = (uint8_t)(sm->hex_color & 0xFFu);
            for (int py = y0; py <= y1; py++) {
                size_t row = (size_t)py * (size_t)CEL_ATLAS_SZ * 3u;
                for (int px = x0; px <= x1; px++) {
                    size_t si = row + (size_t)px * 3u;
                    out_rgb[si + 0] = cr8;
                    out_rgb[si + 1] = cg8;
                    out_rgb[si + 2] = cb8;
                }
            }
            continue;
        }

        const float nu_start = ((((float)x0 + 0.5f) / (float)CEL_ATLAS_SZ) - tile.u0) * inv_tw;
        for (int py = y0; py <= y1; py++) {
            float tile_y = 1.0f - ((float)py + 0.5f) / (float)CEL_ATLAS_SZ;
            float nv = (tile_y - tile.v0) * inv_th;
            if (nv < 0.0f) nv = 0.0f; else if (nv > 1.0f) nv = 1.0f;
            size_t row3 = (size_t)py * (size_t)CEL_ATLAS_SZ * 3u;
            size_t arow = (size_t)(py >> 1) * (size_t)CEL_AUX_SZ;
            int ir_y = (int)(nv * 63.0f);
            // Eye DNA row 0 is TOP (ny=-1), nv=1 is TOP -> ey = (1 - nv) * 127
            int eye_y = (int)((1.0f - nv) * 127.0f + 0.5f);
            if (eye_y < 0) eye_y = 0; else if (eye_y > 127) eye_y = 127;
            int fab_y = ((int)(nv * fab_rep_v * 128.0f)) & 127;
            float nu_raw = nu_start;

            for (int px = x0; px <= x1; px++, nu_raw += nu_step) {
                float nu = nu_raw;
                if (nu < 0.0f) nu = 0.0f; else if (nu > 1.0f) nu = 1.0f;

                float r = br, g = bg, b = bb;
                size_t si3 = row3 + (size_t)px * 3u;
                size_t api = arow + (size_t)(px >> 1);
                size_t si3_a = api * 3u;
                size_t si4 = api * 4u;

                if (use_fab_dna && kind != 1 && kind != 3 && kind != 4 && kind != 2 && kind != 8) {
                    int fab_x = ((int)(nu * fab_rep_u * 128.0f)) & 127;
                    const uint8_t* fp = fpix + ((size_t)fab_y * 128u + (size_t)fab_x) * 8u;
                    float val = (float)fp[0] * (1.0f / 255.0f);
                    float ink = (float)fp[1] * (1.0f / 255.0f);
                    float ir_m = (float)fp[2] * (1.0f / 255.0f);
                    float ib_m = (float)fp[4] * (1.0f / 255.0f);

                    if (val < 0.5f) {
                        float kt = val * 2.0f;
                        r = sh_r + (br - sh_r) * kt;
                        g = sh_g + (bg - sh_g) * kt;
                        b = sh_b + (bb - sh_b) * kt;
                    } else {
                        float kt = (val - 0.5f) * 2.0f;
                        r = br + (hi_r - br) * kt;
                        g = bg + (hi_g - bg) * kt;
                        b = bb + (hi_b - bb) * kt;
                    }
                    // Gold/zari thread separation driven by ILM.B
                    if (fab_met_on > 0.1f && ib_m > 0.42f) {
                        float mk = fminf(1.0f, (ib_m - 0.42f) * 3.3f) * fab_met_on;
                        r = r * (1.0f - mk) + gr_f * mk;
                        g = g * (1.0f - mk) + gg_f * mk;
                        b = b * (1.0f - mk) + gb_f * mk;
                    }
                    // Crisp DoG anime ink lineart
                    float iw = ink * fab_ink_w;
                    r = r * (1.0f - iw) + ik_r * iw;
                    g = g * (1.0f - iw) + ik_g * iw;
                    b = b * (1.0f - iw) + ik_b * iw;

                    // Keep gold hem pinstripe on outer skirts/swallowtails/sleeves
                    if (kind == 7 && nv >= 0.91f && nv <= 0.945f) {
                        r = gr_f; g = gg_f; b = gb_f;
                    } else if (is_outer_layer && nv >= 0.04f && nv <= 0.075f) {
                        r = gr_f; g = gg_f; b = gb_f;
                    }

                    // Write calibrated Non-Color ILM (RGBA8) and Normal (RGB8) once per 2x2 block
                    if (((px | py) & 1) == 0) {
                        out_ilm[si4 + 0] = (uint8_t)clamp_u8_f(ir_m * fmeta->sheen_w * 255.0f);
                        out_ilm[si4 + 1] = fp[3];
                        out_ilm[si4 + 2] = (fab_met_on > 0.1f) ? fp[4] : 0u;
                        out_ilm[si4 + 3] = fp[5];
                        out_nrm[si3_a + 0] = fp[6];
                        out_nrm[si3_a + 1] = fp[7];
                        out_nrm[si3_a + 2] = 250u;
                    }
                } else if (kind == 1) { // Jewel Iris (Nano Banana Eye DNA + fallback LUT)
                    if (active_eye_dna >= 1) {
                        int eye_x = (int)(nu * 127.0f + 0.5f);
                        if (eye_x < 0) eye_x = 0; else if (eye_x > 127) eye_x = 127;
                        const uint8_t* ep = s_dna_pack.eye_pix[active_eye_dna - 1u] + ((size_t)eye_y * 128u + (size_t)eye_x) * 4u;
                        float ev = (float)ep[0] * (1.0f / 255.0f);
                        float ec = (float)ep[1] * (1.0f / 255.0f);
                        float el = (float)ep[2] * (1.0f / 255.0f);
                        float eh = (float)ep[3] * (1.0f / 255.0f);
                        float kt = nv; // 0=bottom luminous, 1=top deep
                        float base_r = ib_r * (1.0f - kt) + it_r * kt;
                        float base_g = ib_g * (1.0f - kt) + it_g * kt;
                        float base_b = ib_b * (1.0f - kt) + it_b * kt;
                        float gain = 0.52f + 0.88f * ev;
                        r = base_r * gain + 64.0f * ec;
                        g = base_g * gain + 72.0f * ec;
                        b = base_b * gain + 86.0f * ec;
                        float lim_k = 1.0f - 0.68f * el;
                        r *= lim_k; g *= lim_k; b *= lim_k;
                        // Eye ILM & subtle concave dish normal once per 2x2 block
                        if (((px | py) & 1) == 0) {
                            out_ilm[si4 + 0] = ep[1];
                            out_ilm[si4 + 1] = 255u;
                            out_ilm[si4 + 2] = (ev > 0.72f) ? (uint8_t)clamp_u8_f((ev - 0.72f) * 900.0f) : 0u;
                            out_ilm[si4 + 3] = (uint8_t)(255u - ep[2]);
                            float dnx = (0.5f - nu) * 0.42f * eh;
                            float dny = (0.5f - nv) * 0.42f * eh;
                            out_nrm[si3_a + 0] = clamp_u8_f(128.0f + dnx * 127.0f);
                            out_nrm[si3_a + 1] = clamp_u8_f(128.0f + dny * 127.0f);
                            out_nrm[si3_a + 2] = 248u;
                        }
                    } else {
                        int ir_x = (int)(nu * 63.0f);
                        float rad = s_iris_rad[ir_y][ir_x];
                        float dy = (nv - 0.5f) * 2.0f;
                        float kt = nv;
                        r = ib_r * (1.0f - kt) + it_r * kt;
                        g = ib_g * (1.0f - kt) + it_g * kt;
                        b = ib_b * (1.0f - kt) + it_b * kt;
                        if (rad > 0.30f && rad < 0.82f) {
                            float stria = 0.88f + 0.16f * sin_lut[s_iris_ang[ir_y][ir_x]];
                            r *= stria; g *= stria; b *= stria;
                        }
                        if (dy < -0.15f && rad > 0.48f && rad < 0.80f) {
                            float caust = (-dy - 0.15f) * 1.1f;
                            if (caust > 1.0f) caust = 1.0f;
                            r += 45.0f * caust; g += 50.0f * caust; b += 58.0f * caust;
                        }
                        if (rad > 0.83f) { r *= 0.36f; g *= 0.36f; b *= 0.36f; }
                    }
                } else if (kind == 2) { // Silky anime hair root-to-tip ombre + gentle fiber sheen
                    int s1 = ((int)(nu * 12.0f * 256.0f)) & 255;
                    float fib = 0.986f + 0.014f * sin_lut[s1];
                    float rt = (1.0f - nv) * 0.14f;
                    float tp = nv * 0.06f;
                    r = (br * (1.0f - rt) + hs_r * rt) * fib * (1.0f + tp);
                    g = (bg * (1.0f - rt) + hs_g * rt) * fib * (1.0f + tp);
                    b = (bb * (1.0f - rt) + hs_b * rt) * fib * (1.0f + tp);
                    if (((px | py) & 1) == 0) out_ilm[si4 + 0] = 190u; // R = silky hair sheen hint
                } else if (kind == 3) { // Head porcelain + soft outer malar cheekbone/nose blush + bangs drop-shadow
                    float du = fabsf(nu - 0.5f);
                    float dch_u = (du - 0.105f) / 0.032f;
                    float dch_v = (nv - 0.365f) / 0.044f;
                    float dns_u = du / 0.015f;
                    float dns_v = (nv - 0.395f) / 0.025f;
                    float ch = fmaxf(0.0f, 1.0f - (dch_u * dch_u + dch_v * dch_v));
                    float ns = fmaxf(0.0f, 1.0f - (dns_u * dns_u + dns_v * dns_v)) * 0.38f;
                    float bm = fminf(0.38f, (ch + ns) * bl_int * 0.95f);
                    r = br * (1.0f - bm) + bl_r * bm;
                    g = bg * (1.0f - bm) + bl_g * bm;
                    b = bb * (1.0f - bm) + bl_b * bm;
                    if (nv > 0.54f && nv < 0.78f && du < 0.28f) {
                        float fk = smoothstepf(0.54f, 0.66f, nv) * (1.0f - smoothstepf(0.70f, 0.78f, nv))
                                 * (1.0f - smoothstepf(0.14f, 0.28f, du));
                        r = r * (1.0f - 0.11f * fk) + 196.0f * (0.11f * fk);
                        g = g * (1.0f - 0.12f * fk) + 148.0f * (0.12f * fk);
                        b = b * (1.0f - 0.09f * fk) + 168.0f * (0.09f * fk);
                    }
                    float snu = nu - 0.5f;
                    if (nv >= 0.370f && nv <= 0.405f && fabsf(snu) < 0.011f) {
                        float ny_t = (nv - 0.370f) / 0.035f;
                        float tick_w = 0.0042f * (1.0f - 0.55f * ny_t);
                        if (snu >= -tick_w && snu <= 0.0008f) {
                            float nk = (1.0f - fabsf(snu + 0.4f * tick_w) / fmaxf(tick_w, 1e-4f)) * sinf(ny_t * (float)M_PI);
                            if (nk > 0.0f) {
                                float dk = 0.24f * nk;
                                r = r * (1.0f - dk) + 178.0f * dk;
                                g = g * (1.0f - dk) + 122.0f * dk;
                                b = b * (1.0f - dk) + 114.0f * dk;
                            }
                        } else if (snu > 0.0015f && snu < 0.0065f && ny_t > 0.25f && ny_t < 0.65f) {
                            r = fminf(255.0f, r + 9.0f);
                            g = fminf(255.0f, g + 7.0f);
                            b = fminf(255.0f, b + 6.0f);
                        }
                    }
                } else if (kind == 4) { // Body warm skin gradient
                    float sh = fmaxf(0.0f, 1.0f - fabsf(nv - 0.80f) / 0.14f) * 0.10f;
                    r = br * (1.0f - sh) + 250.0f * sh;
                    g = bg * (1.0f - sh) + 190.0f * sh;
                    b = bb * (1.0f - sh) + 178.0f * sh;
                } else if (kind == 5) { // Female: sheer-tulle stockings; Male: matte tailored trousers
                    if (is_male) {
                        float grad = 0.90f + 0.14f * nv;
                        int wu = ((int)(nu * 40.0f * 256.0f)) & 255;
                        int wv = ((int)(nv * 40.0f * 256.0f)) & 255;
                        float twill = 1.0f + 0.020f * sin_lut[wu] * sin_lut[wv];
                        float crease = 1.0f + 0.045f * fmaxf(0.0f, 1.0f - fabsf(fabsf(nu - 0.5f) - 0.25f) * 28.0f);
                        r = br * grad * twill * crease;
                        g = bg * grad * twill * crease;
                        b = bb * grad * twill * crease;
                    } else if (nv >= 0.89f) {
                        int d_u = ((int)(nu * 24.0f * 256.0f)) & 255;
                        float lace = (sin_lut[d_u] > 0.25f && nv < 0.94f) ? 1.18f : 0.82f;
                        r = br * lace; g = bg * lace; b = bb * lace;
                    } else if (nv > 0.30f && nv < 0.84f) {
                        float mid = 1.0f - fabsf(nv - 0.57f) / 0.27f;
                        float sk = 0.28f * mid;
                        r = br * (1.0f - sk) + 246.0f * sk;
                        g = bg * (1.0f - sk) + 210.0f * sk;
                        b = bb * (1.0f - sk) + 194.0f * sk;
                    }
                } else if (kind == 6 || kind == 7) { // Garment ombre + woven sheen + gold hem pinstripe
                    float om = 0.91f + 0.18f * nv;
                    int wu = ((int)(nu * 32.0f * 256.0f)) & 255;
                    int wv = ((int)(nv * 32.0f * 256.0f)) & 255;
                    float sheen = 1.0f + 0.025f * sin_lut[wu] * sin_lut[wv];
                    r = br * om * sheen; g = bg * om * sheen; b = bb * om * sheen;
                    if (kind == 7 && nv >= 0.91f && nv <= 0.945f) {
                        r = gr_f; g = gg_f; b = gb_f;
                    } else if (kind == 6 && nv >= 0.04f && nv <= 0.075f && strstr(nm, "Layer") && !strstr(nm, "Layer1_")) {
                        r = gr_f; g = gg_f; b = gb_f;
                    }
                } else if (kind == 8) { // Oral cavity dark burgundy -> warm coral-pink tongue
                    float tk = fmaxf(0.0f, 1.0f - nv / 0.45f);
                    r = 58.0f * (1.0f - tk) + 217.0f * tk;
                    g = 17.0f * (1.0f - tk) + 107.0f * tk;
                    b = 29.0f * (1.0f - tk) + 120.0f * tk;
                }

                out_rgb[si3 + 0] = clamp_u8_f(r);
                out_rgb[si3 + 1] = clamp_u8_f(g);
                out_rgb[si3 + 2] = clamp_u8_f(b);
            }
        }
    }
}

static bool write_glb_binary(
    const CelMeshSoA* mesh, const SemaCharacterIR* ir, const char* char_name, const char* path,
    ExportLayerMode layer_mode, bool use_avx2, double* out_uv_pack_ms
) {
    JointDef joints[NUM_JOINTS];
    build_humanoid_skeleton(mesh->char_height_m, mesh->obj_prof, joints);

    // Always compute full-character vertical bounds BEFORE layer filtering (Goal 7: 0-px registration)
    float full_min_y = 1e9f, full_max_y = -1e9f;
    for (uint32_t s = 0; s < mesh->submesh_count; s++) {
        if (mesh->submeshes[s].vert_count == 0) continue;
        if (mesh->submeshes[s].min_pos[1] < full_min_y) full_min_y = mesh->submeshes[s].min_pos[1];
        if (mesh->submeshes[s].max_pos[1] > full_max_y) full_max_y = mesh->submeshes[s].max_pos[1];
    }
    if (full_min_y > full_max_y) { full_min_y = 0.0f; full_max_y = mesh->char_height_m; }

    double t_uv0 = bench_now_ms();
    UVTile uv_tiles[MAX_SUBMESHES];
    memset(uv_tiles, 0, sizeof(uv_tiles));
    pack_uv_atlas_soa(mesh, uv_tiles);
    if (out_uv_pack_ms) *out_uv_pack_ms = bench_now_ms() - t_uv0;

    uint32_t exp_list[MAX_SUBMESHES];
    bool exp_is_facial[MAX_SUBMESHES];
    uint32_t exp_count = 0;
    uint32_t max_nonfacial_vc = 0;
    for (uint32_t s = 0; s < mesh->submesh_count; s++) {
        const char* sn = mesh->submeshes[s].name;
        if (mesh->submeshes[s].vert_count == 0 || mesh->submeshes[s].idx_count == 0) continue;
        if (submesh_included_in_layer(sn, layer_mode)) {
            bool is_f = (strcmp(sn, "Face_EyeSclera") == 0 || strcmp(sn, "Face_EyeShadow") == 0 ||
                         strcmp(sn, "Face_EyeIris") == 0   || strcmp(sn, "Face_EyePupil") == 0 ||
                         strcmp(sn, "Face_EyeHighlight") == 0 || strcmp(sn, "Face_Eyelashes") == 0 ||
                         strcmp(sn, "Face_Eyebrows") == 0  || strcmp(sn, "Face_Mouth") == 0 ||
                         strcmp(sn, "Face_OralCavity") == 0 || strcmp(sn, "Face_Teeth") == 0);
            exp_is_facial[exp_count] = is_f;
            if (!is_f && mesh->submeshes[s].vert_count > max_nonfacial_vc)
                max_nonfacial_vc = mesh->submeshes[s].vert_count;
            exp_list[exp_count++] = s;
        }
    }
    if (exp_count == 0) return false;

    // Bake & encode 512x512 Multi-Channel HoYoverse UV Atlases (Albedo, ILM, Normal) + 128x128 16-bit Face SDF
    static uint8_t atlas_rgb[CEL_ATLAS_SZ * CEL_ATLAS_SZ * 3u];
    static uint8_t atlas_ilm[CEL_AUX_SZ * CEL_AUX_SZ * 4u];
    static uint8_t atlas_nrm[CEL_AUX_SZ * CEL_AUX_SZ * 3u];
    bake_celestia_dna_atlases(mesh, ir, uv_tiles, exp_list, exp_count, atlas_rgb, atlas_ilm, atlas_nrm);
    size_t png_len = calc_stored_png_size(CEL_ATLAS_SZ, CEL_ATLAS_SZ, 3u);
    size_t ilm_png_len = calc_stored_png_size(CEL_AUX_SZ, CEL_AUX_SZ, 4u);
    size_t nrm_png_len = calc_stored_png_size(CEL_AUX_SZ, CEL_AUX_SZ, 3u);
    size_t sdf_png_len = 0;
    const uint8_t* sdf_png_bytes = get_cached_face_sdf128_png(&sdf_png_len);
    if (!sdf_png_bytes) return false;

    // Per submesh: POS(12) + NRM(12) + UV(8) + JOINTS_0(8) + WEIGHTS_0(16) + COLOR_0(8) = 64 bytes/vert
    // Facial submeshes add 5*MORPH_POS(60); non-facial submeshes SHARE one zeroed bufferView!
    const int NUM_MORPHS = 5; // blink, aa, ih, ou, happy
    const uint32_t STRIDE_BV = 7u + (uint32_t)NUM_MORPHS; // 12 accessors per primitive
    size_t bin_sz = (size_t)NUM_JOINTS * 64u + (size_t)max_nonfacial_vc * 12u;
    for (uint32_t ei = 0; ei < exp_count; ei++) {
        const CelSubMesh* sm = &mesh->submeshes[exp_list[ei]];
        bin_sz += (size_t)sm->vert_count * (exp_is_facial[ei] ? 124u : 64u) + (size_t)sm->idx_count * 4u;
    }
#define CEL_GLB_BIN_CAP  (12u * 1024u * 1024u)
#define CEL_GLB_JSON_CAP (1048576u)
    static uint8_t s_glb_bin[CEL_GLB_BIN_CAP];
    static char    s_glb_json[CEL_GLB_JSON_CAP];
    size_t png_off_unaligned = bin_sz; bin_sz += png_len;
    size_t sdf_off_unaligned = bin_sz; bin_sz += sdf_png_len;
    size_t ilm_off_unaligned = bin_sz; bin_sz += ilm_png_len;
    size_t nrm_off_unaligned = bin_sz; bin_sz += nrm_png_len;
    size_t bin_pad = (bin_sz + 3u) & ~3u;
    const size_t json_cap = CEL_GLB_JSON_CAP;
    if (bin_pad > CEL_GLB_BIN_CAP) return false;
    uint8_t* bin = s_glb_bin;
    char* json = s_glb_json;

    // Write Inverse Bind Matrices at offset 0 of BIN
    size_t cur = 0;
    for (int j = 0; j < NUM_JOINTS; j++) {
        float m[16] = {
            1,0,0,0,
            0,1,0,0,
            0,0,1,0,
            -joints[j].world_pos.x, -joints[j].world_pos.y, -joints[j].world_pos.z, 1
        };
        memcpy(bin + cur, m, 64);
        cur += 64;
    }

    // Reserve shared zeroed morph bufferView for all non-facial submeshes (bufferView 1)
    size_t zero_bv_off = cur;
    size_t zero_bv_len = (size_t)max_nonfacial_vc * 12u;
    bool has_zero_bv = (max_nonfacial_vc > 0);
    if (has_zero_bv) memset(bin + zero_bv_off, 0, zero_bv_len);
    cur += zero_bv_len;

    const float H = fmaxf(mesh->char_height_m, 0.1f);
    size_t bvo[MAX_SUBMESHES * 12], bvl[MAX_SUBMESHES * 12];
    uint32_t acc_bv[MAX_SUBMESHES * 12];
    uint32_t bv_count = has_zero_bv ? 2u : 1u;
    float mt_min[MAX_SUBMESHES][5][3], mt_max[MAX_SUBMESHES][5][3];
    memset(mt_min, 0, sizeof(mt_min));
    memset(mt_max, 0, sizeof(mt_max));

    for (uint32_t ei = 0; ei < exp_count; ei++) {
        uint32_t s = exp_list[ei];
        const CelSubMesh* sm = &mesh->submeshes[s];
        uint32_t v0 = sm->vert_offset, vc = sm->vert_count;

        // 0: POSITION
        acc_bv[ei * STRIDE_BV + 0] = bv_count;
        bvo[bv_count] = cur; bvl[bv_count] = (size_t)vc * 12u;
        float* dp = (float*)(bin + cur);
        for (uint32_t i = 0; i < vc; i++) {
            dp[i * 3 + 0] = qlen_to_f32(mesh->pos_qx[v0 + i]);
            dp[i * 3 + 1] = qlen_to_f32(mesh->pos_qy[v0 + i]);
            dp[i * 3 + 2] = qlen_to_f32(mesh->pos_qz[v0 + i]);
        }
        cur += bvl[bv_count++];

        // 1: NORMAL
        acc_bv[ei * STRIDE_BV + 1] = bv_count;
        bvo[bv_count] = cur; bvl[bv_count] = (size_t)vc * 12u;
        float* dn = (float*)(bin + cur);
        for (uint32_t i = 0; i < vc; i++) {
            dn[i * 3 + 0] = mesh->norm_x[v0 + i];
            dn[i * 3 + 1] = mesh->norm_y[v0 + i];
            dn[i * 3 + 2] = mesh->norm_z[v0 + i];
        }
        cur += bvl[bv_count++];

        // 2: TEXCOORD_0 (packed into disjoint priority-tiered UV atlas tiles; AVX2 8-wide remap)
        float umin = 1e9f, umax = -1e9f, vmin = 1e9f, vmax = -1e9f;
        for (uint32_t i = 0; i < vc; i++) {
            float uu = mesh->uv_u[v0 + i], vv = mesh->uv_v[v0 + i];
            if (!isfinite(uu)) uu = 0.5f;
            if (!isfinite(vv)) vv = 0.5f;
            if (uu < umin) umin = uu;
            if (uu > umax) umax = uu;
            if (vv < vmin) vmin = vv;
            if (vv > vmax) vmax = vv;
        }
        float uspan = umax - umin, vspan = vmax - vmin;
        float inv_us = (uspan > 1e-6f) ? (1.0f / uspan) : 0.0f;
        float inv_vs = (vspan > 1e-6f) ? (1.0f / vspan) : 0.0f;
        UVTile tile = uv_tiles[s];
        float tw = tile.u1 - tile.u0, th = tile.v1 - tile.v0;
        acc_bv[ei * STRIDE_BV + 2] = bv_count;
        bvo[bv_count] = cur; bvl[bv_count] = (size_t)vc * 8u;
        float* du = (float*)(bin + cur);
        uint32_t ui = 0;
#ifdef __AVX2__
        if (use_avx2 && inv_us > 0.0f && inv_vs > 0.0f) {
            __m256 v_umin = _mm256_set1_ps(umin), v_inv_us = _mm256_set1_ps(inv_us);
            __m256 v_vmin = _mm256_set1_ps(vmin), v_inv_vs = _mm256_set1_ps(inv_vs);
            __m256 v_u0 = _mm256_set1_ps(tile.u0), v_tw = _mm256_set1_ps(tw);
            __m256 v_v0 = _mm256_set1_ps(tile.v0), v_th = _mm256_set1_ps(th);
            __m256 v_zero = _mm256_set1_ps(0.0f), v_one = _mm256_set1_ps(1.0f);
            for (; ui + 8 <= vc; ui += 8) {
                __m256 uu = _mm256_loadu_ps(&mesh->uv_u[v0 + ui]);
                __m256 vv = _mm256_loadu_ps(&mesh->uv_v[v0 + ui]);
                __m256 nu = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(_mm256_sub_ps(uu, v_umin), v_inv_us)));
                __m256 nv = _mm256_min_ps(v_one, _mm256_max_ps(v_zero, _mm256_mul_ps(_mm256_sub_ps(vv, v_vmin), v_inv_vs)));
                __m256 au = _mm256_fmadd_ps(nu, v_tw, v_u0);
                __m256 av = _mm256_sub_ps(v_one, _mm256_fmadd_ps(nv, v_th, v_v0));
                float bu[8], bv[8];
                _mm256_storeu_ps(bu, au);
                _mm256_storeu_ps(bv, av);
                for (int k = 0; k < 8; k++) {
                    du[(ui + (uint32_t)k) * 2 + 0] = bu[k];
                    du[(ui + (uint32_t)k) * 2 + 1] = bv[k];
                }
            }
        }
#else
        (void)use_avx2;
#endif
        for (; ui < vc; ui++) {
            float uu = mesh->uv_u[v0 + ui], vv = mesh->uv_v[v0 + ui];
            float nu = (inv_us > 0.0f && isfinite(uu)) ? fminf(fmaxf((uu - umin) * inv_us, 0.0f), 1.0f) : 0.5f;
            float nv = (inv_vs > 0.0f && isfinite(vv)) ? fminf(fmaxf((vv - vmin) * inv_vs, 0.0f), 1.0f) : 0.5f;
            du[ui * 2 + 0] = tile.u0 + nu * tw;
            du[ui * 2 + 1] = 1.0f - (tile.v0 + nv * th);
        }
        cur += bvl[bv_count++];

        // 3: JOINTS_0 (UNSIGNED_SHORT VEC4)
        acc_bv[ei * STRIDE_BV + 3] = bv_count;
        bvo[bv_count] = cur; bvl[bv_count] = (size_t)vc * 8u;
        memcpy(bin + cur, &mesh->joints[v0][0], bvl[bv_count]);
        cur += bvl[bv_count++];

        // 4: WEIGHTS_0 (FLOAT VEC4)
        acc_bv[ei * STRIDE_BV + 4] = bv_count;
        bvo[bv_count] = cur; bvl[bv_count] = (size_t)vc * 16u;
        memcpy(bin + cur, &mesh->weights[v0][0], bvl[bv_count]);
        cur += bvl[bv_count++];

        // 5: COLOR_0 (UNSIGNED_SHORT VEC4 normalized)
        acc_bv[ei * STRIDE_BV + 5] = bv_count;
        bvo[bv_count] = cur; bvl[bv_count] = (size_t)vc * 8u;
        memcpy(bin + cur, &mesh->vcol[v0][0], bvl[bv_count]);
        cur += bvl[bv_count++];

        // 6: INDICES
        acc_bv[ei * STRIDE_BV + 6] = bv_count;
        bvo[bv_count] = cur; bvl[bv_count] = (size_t)sm->idx_count * 4u;
        memcpy(bin + cur, &mesh->indices[sm->idx_offset], bvl[bv_count]);
        cur += bvl[bv_count++];

        // 7..11: 5 Morph targets (0: blink, 1: aa, 2: ih, 3: ou, 4: happy)
        bool is_eye_part = (strcmp(sm->name, "Face_EyeSclera") == 0 ||
                            strcmp(sm->name, "Face_EyeShadow") == 0 ||
                            strcmp(sm->name, "Face_EyeIris") == 0 ||
                            strcmp(sm->name, "Face_EyePupil") == 0 ||
                            strcmp(sm->name, "Face_EyeHighlight") == 0);
        bool is_lash  = (strcmp(sm->name, "Face_Eyelashes") == 0);
        bool is_brow  = (strcmp(sm->name, "Face_Eyebrows") == 0);
        bool is_mouth = (strcmp(sm->name, "Face_Mouth") == 0);
        bool is_oral  = (strcmp(sm->name, "Face_OralCavity") == 0);
        bool is_teeth = (strcmp(sm->name, "Face_Teeth") == 0);
        bool is_facial = exp_is_facial[ei];

        float cy = 0.5f * (sm->min_pos[1] + sm->max_pos[1]);
        float hx = fmaxf(0.5f * (sm->max_pos[0] - sm->min_pos[0]), 1e-4f);
        float min_abs_x = hx;
        if (is_eye_part || is_lash || is_brow) {
            for (uint32_t i = 0; i < vc; i++) {
                float ax = fabsf(qlen_to_f32(mesh->pos_qx[v0 + i]));
                if (ax < min_abs_x) min_abs_x = ax;
            }
        }
        float eye_cx = 0.5f * (min_abs_x + hx);
        float eye_hw = fmaxf(0.5f * (hx - min_abs_x), 1e-4f);

        for (int ti = 0; ti < NUM_MORPHS; ti++) {
            if (!is_facial) {
                acc_bv[ei * STRIDE_BV + 7 + (uint32_t)ti] = 1u; // shared zero bufferView
                continue;
            }
            acc_bv[ei * STRIDE_BV + 7 + (uint32_t)ti] = bv_count;
            bvo[bv_count] = cur; bvl[bv_count] = (size_t)vc * 12u;
            float* dt = (float*)(bin + cur);
            for (uint32_t i = 0; i < vc; i++) {
                float px = qlen_to_f32(mesh->pos_qx[v0 + i]);
                float py = qlen_to_f32(mesh->pos_qy[v0 + i]);
                float v_uv = mesh->uv_v[v0 + i];
                float dx = 0.0f, dy = 0.0f, dz = 0.0f;
                float x_rel = fminf(fabsf(px) / hx, 1.0f);
                float ex_rel = fminf(fabsf(fabsf(px) - eye_cx) / eye_hw, 1.0f);
                float ck = fmaxf(0.0f, 1.0f - 0.75f * x_rel * x_rel);

                if (ti == 0) { // blink: deep tuck behind face skin, curved downward sleeping crescent (◡ ◡)
                    if (is_eye_part) {
                        dy = (py - cy) * -0.96f;
                        dz = -H * 0.0140f;
                    } else if (is_lash) {
                        if (v_uv < 0.35f) {
                            dy = (py - cy) * -0.80f;
                            dz = -H * 0.0140f;
                        } else {
                            float thick_keep = (v_uv - 0.55f) * H * 0.0034f;
                            dy = (py - cy) * -1.04f - H * (0.0014f + 0.0020f * (1.0f - ex_rel * ex_rel)) + thick_keep;
                        }
                    } else if (is_brow) {
                        if (v_uv < 0.35f) {
                            dy = -H * 0.0040f;
                            dz = -H * 0.0140f;
                        } else {
                            dy = -H * 0.0018f;
                        }
                    }
                } else if (ti == 1) { // aa: smooth rounded 'D' anime vowel with curved upper teeth & pink tongue
                    if (is_mouth) {
                        bool is_upper = (i < vc / 2);
                        dy = (is_upper ? 0.0036f : -0.0074f) * H * ck;
                    } else if (is_oral) {
                        dy = ((v_uv > 0.5f) ? 0.0029f : -0.0067f) * H * ck;
                        dz = H * 0.00045f;
                    } else if (is_teeth) {
                        dy = 0.0020f * H * ck;
                        dz = H * 0.00042f;
                    }
                } else if (ti == 2) { // ih: wide smile showing curved upper teeth
                    if (is_mouth) {
                        bool is_upper = (i < vc / 2);
                        dx = px * 0.22f;
                        dy = (is_upper ? 0.0022f : -0.0030f) * H * (1.0f - 0.35f * x_rel);
                    } else if (is_oral) {
                        dx = px * 0.18f;
                        dy = ((v_uv > 0.5f) ? 0.0017f : -0.0024f) * H * ck;
                        dz = H * 0.00040f;
                    } else if (is_teeth) {
                        dx = px * 0.15f;
                        dy = 0.0011f * H * ck;
                        dz = H * 0.00040f;
                    }
                } else if (ti == 3) { // ou: rounded narrow O
                    if (is_mouth) {
                        bool is_upper = (i < vc / 2);
                        dx = -px * 0.42f;
                        dy = (is_upper ? 0.0026f : -0.0042f) * H * ck;
                    } else if (is_oral) {
                        dx = -px * 0.38f;
                        dy = ((v_uv > 0.5f) ? 0.0020f : -0.0036f) * H * ck;
                        dz = H * 0.00040f;
                    } else if (is_teeth) {
                        dx = -px * 0.35f;
                        dz = H * 0.00030f;
                    }
                } else { // happy: joyful closed upward crescent eye-smile (◠ ◠) + lifted smile
                    if (is_mouth) {
                        dy = H * (0.0065f * x_rel * x_rel - 0.0010f * (1.0f - x_rel));
                        if (v_uv > 0.5f) dy += H * 0.0004f;
                    } else if (is_oral || is_teeth) {
                        dy = H * (0.0065f * x_rel * x_rel - 0.0010f * (1.0f - x_rel));
                        dz = -H * 0.0010f;
                    } else if (is_eye_part) {
                        dy = (py - cy) * -0.96f;
                        dz = -H * 0.0140f;
                    } else if (is_lash) {
                        if (v_uv < 0.35f) {
                            dy = (py - cy) * -0.80f;
                            dz = -H * 0.0140f;
                        } else {
                            float thick_keep = (v_uv - 0.55f) * H * 0.0036f;
                            dy = (py - cy) * -0.92f + H * (0.0036f * (1.0f - 0.88f * ex_rel * ex_rel) - 0.0008f) + thick_keep;
                        }
                    } else if (is_brow) {
                        if (v_uv < 0.35f) {
                            dy = H * 0.0010f;
                            dz = -H * 0.0140f;
                        } else {
                            dy = H * 0.0022f * (1.0f - 0.35f * ex_rel);
                        }
                    }
                }
                dt[i * 3 + 0] = dx; dt[i * 3 + 1] = dy; dt[i * 3 + 2] = dz;
                if (i == 0) {
                    mt_min[ei][ti][0] = mt_max[ei][ti][0] = dx;
                    mt_min[ei][ti][1] = mt_max[ei][ti][1] = dy;
                    mt_min[ei][ti][2] = mt_max[ei][ti][2] = dz;
                } else {
                    if (dx < mt_min[ei][ti][0]) mt_min[ei][ti][0] = dx;
                    if (dy < mt_min[ei][ti][1]) mt_min[ei][ti][1] = dy;
                    if (dz < mt_min[ei][ti][2]) mt_min[ei][ti][2] = dz;
                    if (dx > mt_max[ei][ti][0]) mt_max[ei][ti][0] = dx;
                    if (dy > mt_max[ei][ti][1]) mt_max[ei][ti][1] = dy;
                    if (dz > mt_max[ei][ti][2]) mt_max[ei][ti][2] = dz;
                }
            }
            cur += bvl[bv_count++];
        }
    }

    // Append embedded 512x512 PNG Atlases (Albedo, ILM, Normal) + 128x128 16-bit Linear Face SDF PNG
    uint32_t png_bv_idx = bv_count;
    if (png_off_unaligned > cur) memset(bin + cur, 0, png_off_unaligned - cur);
    size_t enc_len = 0;
    if (!encode_png_stored_into(atlas_rgb, CEL_ATLAS_SZ, CEL_ATLAS_SZ, 3u, 2u, bin + png_off_unaligned, png_len, &enc_len) || enc_len != png_len) return false;
    uint32_t sdf_bv_idx = png_bv_idx + 1u;
    memcpy(bin + sdf_off_unaligned, sdf_png_bytes, sdf_png_len);
    uint32_t ilm_bv_idx = sdf_bv_idx + 1u;
    if (!encode_png_stored_into(atlas_ilm, CEL_AUX_SZ, CEL_AUX_SZ, 4u, 6u, bin + ilm_off_unaligned, ilm_png_len, &enc_len) || enc_len != ilm_png_len) return false;
    uint32_t nrm_bv_idx = ilm_bv_idx + 1u;
    if (!encode_png_stored_into(atlas_nrm, CEL_AUX_SZ, CEL_AUX_SZ, 3u, 2u, bin + nrm_off_unaligned, nrm_png_len, &enc_len) || enc_len != nrm_png_len) return false;
    if (bin_pad > nrm_off_unaligned + nrm_png_len)
        memset(bin + nrm_off_unaligned + nrm_png_len, 0, bin_pad - (nrm_off_unaligned + nrm_png_len));

    char safe_name[64];
    sanitize_json_name(char_name ? char_name : "CelestiaCharacter", safe_name, sizeof(safe_name));

    size_t jl = 0;
    #define JP(...) jp_fmt(json, json_cap, &jl, __VA_ARGS__)

    size_t plen = strlen(path);
    bool is_vrm = (plen >= 4 && strcmp(path + plen - 4, ".vrm") == 0);

    JP("{\"asset\":{\"version\":\"2.0\",\"generator\":\"CelestiaDSL Compiler v2.1 (52-Bone VRM 1.0 + Fabric/Eye DNA + AVX2)\","
       "\"extras\":{\"celestiaBounds\":{\"minY\":%.6f,\"maxY\":%.6f}}},", full_min_y, full_max_y);
    if (is_vrm) {
        JP("\"extensionsUsed\":[\"VRMC_vrm\",\"VRMC_materials_mtoon\",\"VRMC_springBone\"],");
        JP("\"extensions\":{\"VRMC_vrm\":{\"specVersion\":\"1.0\",\"meta\":{"
           "\"name\":\"%s\",\"version\":\"2.1\",\"authors\":[\"CelestiaDSL\"],"
           "\"licenseUrl\":\"https://vrm.dev/licenses/1.0/\"},\"humanoid\":{\"humanBones\":{", safe_name);

        // 52 official VRM 1.0 camelCase humanoid bone mappings (node index = joint enum + 1)
        static const struct { const char* vrm; int j; } HB[52] = {
            {"hips",J_HIPS},{"spine",J_SPINE},{"chest",J_CHEST},{"upperChest",J_UPPER_CHEST},
            {"neck",J_NECK},{"head",J_HEAD},
            {"leftShoulder",J_SHOULDER_L},{"leftUpperArm",J_UARM_L},{"leftLowerArm",J_LARM_L},{"leftHand",J_HAND_L},
            {"rightShoulder",J_SHOULDER_R},{"rightUpperArm",J_UARM_R},{"rightLowerArm",J_LARM_R},{"rightHand",J_HAND_R},
            {"leftUpperLeg",J_ULEG_L},{"leftLowerLeg",J_LLEG_L},{"leftFoot",J_FOOT_L},{"leftToes",J_TOES_L},
            {"rightUpperLeg",J_ULEG_R},{"rightLowerLeg",J_LLEG_R},{"rightFoot",J_FOOT_R},{"rightToes",J_TOES_R},
            {"leftThumbMetacarpal",J_L_THUMB_M},{"leftThumbProximal",J_L_THUMB_P},{"leftThumbDistal",J_L_THUMB_D},
            {"leftIndexProximal",J_L_INDEX_P},{"leftIndexIntermediate",J_L_INDEX_I},{"leftIndexDistal",J_L_INDEX_D},
            {"leftMiddleProximal",J_L_MID_P},{"leftMiddleIntermediate",J_L_MID_I},{"leftMiddleDistal",J_L_MID_D},
            {"leftRingProximal",J_L_RING_P},{"leftRingIntermediate",J_L_RING_I},{"leftRingDistal",J_L_RING_D},
            {"leftLittleProximal",J_L_LIT_P},{"leftLittleIntermediate",J_L_LIT_I},{"leftLittleDistal",J_L_LIT_D},
            {"rightThumbMetacarpal",J_R_THUMB_M},{"rightThumbProximal",J_R_THUMB_P},{"rightThumbDistal",J_R_THUMB_D},
            {"rightIndexProximal",J_R_INDEX_P},{"rightIndexIntermediate",J_R_INDEX_I},{"rightIndexDistal",J_R_INDEX_D},
            {"rightMiddleProximal",J_R_MID_P},{"rightMiddleIntermediate",J_R_MID_I},{"rightMiddleDistal",J_R_MID_D},
            {"rightRingProximal",J_R_RING_P},{"rightRingIntermediate",J_R_RING_I},{"rightRingDistal",J_R_RING_D},
            {"rightLittleProximal",J_R_LIT_P},{"rightLittleIntermediate",J_R_LIT_I},{"rightLittleDistal",J_R_LIT_D}
        };
        for (int i = 0; i < 52; i++) {
            JP("%s\"%s\":{\"node\":%d}", i ? "," : "", HB[i].vrm, HB[i].j + 1);
        }
        JP("}},\"expressions\":{\"preset\":{"
           "\"blink\":{\"isBinary\":false,\"morphTargetBinds\":[{\"node\":0,\"index\":0,\"weight\":1.0}]},"
           "\"aa\":{\"isBinary\":false,\"morphTargetBinds\":[{\"node\":0,\"index\":1,\"weight\":1.0}]},"
           "\"ih\":{\"isBinary\":false,\"morphTargetBinds\":[{\"node\":0,\"index\":2,\"weight\":1.0}]},"
           "\"ou\":{\"isBinary\":false,\"morphTargetBinds\":[{\"node\":0,\"index\":3,\"weight\":1.0}]},"
           "\"happy\":{\"isBinary\":false,\"morphTargetBinds\":[{\"node\":0,\"index\":4,\"weight\":1.0}]}"
           "}}},\"VRMC_springBone\":{\"specVersion\":\"1.0\",\"colliders\":["
           "{\"node\":%d,\"shape\":{\"sphere\":{\"offset\":[0.0,0.06,0.0],\"radius\":0.11}}},"
           "{\"node\":%d,\"shape\":{\"capsule\":{\"offset\":[0.0,0.0,0.0],\"radius\":0.11,\"tail\":[0.0,0.14,0.0]}}}"
           "],\"colliderGroups\":[{\"name\":\"BodyColliders\",\"colliders\":[0,1]}],\"springs\":["
           "{\"name\":\"HairBack\",\"joints\":[{\"node\":%d,\"hitRadius\":0.03,\"stiffness\":0.8,\"dragForce\":0.35,\"gravityPower\":0.25},{\"node\":%d,\"hitRadius\":0.025,\"stiffness\":0.6,\"dragForce\":0.35,\"gravityPower\":0.3}],\"colliderGroups\":[0]},"
           "{\"name\":\"HairLeft\",\"joints\":[{\"node\":%d,\"hitRadius\":0.03,\"stiffness\":0.85,\"dragForce\":0.35,\"gravityPower\":0.25},{\"node\":%d,\"hitRadius\":0.025,\"stiffness\":0.65,\"dragForce\":0.35,\"gravityPower\":0.3}],\"colliderGroups\":[0]},"
           "{\"name\":\"HairRight\",\"joints\":[{\"node\":%d,\"hitRadius\":0.03,\"stiffness\":0.85,\"dragForce\":0.35,\"gravityPower\":0.25},{\"node\":%d,\"hitRadius\":0.025,\"stiffness\":0.65,\"dragForce\":0.35,\"gravityPower\":0.3}],\"colliderGroups\":[0]},"
           "{\"name\":\"BackTail\",\"joints\":[{\"node\":%d,\"hitRadius\":0.035,\"stiffness\":0.6,\"dragForce\":0.4,\"gravityPower\":0.35},{\"node\":%d,\"hitRadius\":0.03,\"stiffness\":0.45,\"dragForce\":0.4,\"gravityPower\":0.4}],\"colliderGroups\":[0]}"
           "]}},",
           J_HEAD + 1, J_CHEST + 1,
           J_HAIR_B1 + 1, J_HAIR_B2 + 1,
           J_HAIR_L1 + 1, J_HAIR_L2 + 1,
           J_HAIR_R1 + 1, J_HAIR_R2 + 1,
           J_TAIL_1 + 1, J_TAIL_2 + 1);
    }
    JP("\"scene\":0,\"scenes\":[{\"name\":\"CelestiaScene\",\"nodes\":[0,1]}],");

    JP("\"nodes\":[{\"name\":\"CharacterMesh\",\"mesh\":0,\"skin\":0}");
    for (int j = 0; j < NUM_JOINTS; j++) {
        Vec3 rel = joints[j].world_pos;
        if (joints[j].parent >= 0) rel = v3_sub(rel, joints[joints[j].parent].world_pos);
        JP(",{\"name\":\"%s\",\"translation\":[%.5f,%.5f,%.5f]", joints[j].name, rel.x, rel.y, rel.z);
        bool has_child = false;
        for (int c = 0; c < NUM_JOINTS; c++) {
            if (joints[c].parent == j) {
                JP("%s%d", has_child ? "," : ",\"children\":[", c + 1);
                has_child = true;
            }
        }
        if (has_child) JP("]");
        JP("}");
    }
    JP("],\"skins\":[{\"name\":\"HumanoidRig52\",\"inverseBindMatrices\":0,\"skeleton\":1,\"joints\":[");
    for (int j = 0; j < NUM_JOINTS; j++) JP("%s%d", j ? "," : "", j + 1);
    JP("]}],\"samplers\":[{\"magFilter\":9729,\"minFilter\":9729,\"wrapS\":33071,\"wrapT\":33071}],"
       "\"images\":[{\"name\":\"CelestiaAtlas\",\"mimeType\":\"image/png\",\"bufferView\":%u},"
       "{\"name\":\"CelestiaFaceSDF\",\"mimeType\":\"image/png\",\"bufferView\":%u},"
       "{\"name\":\"CelestiaILM\",\"mimeType\":\"image/png\",\"bufferView\":%u},"
       "{\"name\":\"CelestiaNormal\",\"mimeType\":\"image/png\",\"bufferView\":%u}],"
       "\"textures\":[{\"sampler\":0,\"source\":0},{\"sampler\":0,\"source\":1},{\"sampler\":0,\"source\":2},{\"sampler\":0,\"source\":3}],\"materials\":[",
       png_bv_idx, sdf_bv_idx, ilm_bv_idx, nrm_bv_idx);

    const uint8_t act_eye_dna = resolve_active_eye_dna(ir);
    for (uint32_t ei = 0; ei < exp_count; ei++) {
        uint32_t s = exp_list[ei];
        float rgb[3]; hex_to_linear_rgb(mesh->submeshes[s].hex_color, rgb);
        OKLab lab = hex_to_oklab(mesh->submeshes[s].hex_color);
        OKLab shade_lab = { fmaxf(lab.L * 0.74f, 0.08f), lab.a * 1.12f + 0.018f, lab.b * 0.92f - 0.008f };
        float shade[3]; oklab_to_linear_rgb(shade_lab, shade);
        float smul[3], ocol[3];
        for (int c = 0; c < 3; c++) {
            smul[c] = fminf(0.95f, fmaxf(0.30f, (rgb[c] > 0.03f) ? (shade[c] / rgb[c]) : 0.72f));
            ocol[c] = fmaxf(0.025f, shade[c] * 0.45f);
        }
        bool is_head_face = (strcmp(mesh->submeshes[s].name, "Head_AnimeFace") == 0);
        bool is_eye_iris  = (strcmp(mesh->submeshes[s].name, "Face_EyeIris") == 0);
        uint8_t fdna = mesh->submeshes[s].fabric_dna;
        bool has_fab_dna = (s_dna_loaded && fdna >= 1 && fdna <= s_dna_pack.fabric_count);
        bool has_eye_dna = (is_eye_iris && act_eye_dna >= 1);
        JP("%s{\"name\":\"Mat_%s\",\"doubleSided\":true,"
           "\"extras\":{\"celestiaBaseColor\":[%.5f,%.5f,%.5f]",
           (ei ? "," : ""), mesh->submeshes[s].name, rgb[0], rgb[1], rgb[2]);
        if (is_head_face) {
            JP(",\"celestiaFaceSdf\":{\"texture\":1,\"uvTile\":[%.6f,%.6f,%.6f,%.6f]}",
               uv_tiles[s].u0, uv_tiles[s].u1, uv_tiles[s].v0, uv_tiles[s].v1);
        }
        if (has_fab_dna || has_eye_dna) {
            JP(",\"celestiaDna\":{\"ilmTexture\":2,\"normalTexture\":3,\"fabricDna\":\"%s\",\"eyeDna\":\"%s\"}",
               has_fab_dna ? fabric_dna_name(fdna) : "none",
               has_eye_dna ? eye_dna_name(act_eye_dna) : "none");
        }
        JP("},\"pbrMetallicRoughness\":{\"baseColorFactor\":[1.0,1.0,1.0,1.0],"
           "\"baseColorTexture\":{\"index\":0},"
           "\"metallicFactor\":%.3f,\"roughnessFactor\":%.3f}",
           mesh->submeshes[s].metallic, mesh->submeshes[s].roughness);
        if (has_fab_dna || has_eye_dna) {
            JP(",\"normalTexture\":{\"index\":3,\"scale\":0.35}");
        }
        if (is_vrm) {
            JP(",\"extensions\":{\"VRMC_materials_mtoon\":{\"specVersion\":\"1.0\","
               "\"shadeColorFactor\":[%.5f,%.5f,%.5f],\"shadeMultiplyTexture\":{\"index\":0},"
               "\"shadingShiftFactor\":-0.15,\"shadingToonyFactor\":0.85,"
               "\"outlineWidthMode\":\"worldCoordinates\",\"outlineWidthFactor\":0.002,"
               "\"outlineColorFactor\":[%.5f,%.5f,%.5f]}}",
               smul[0], smul[1], smul[2], ocol[0], ocol[1], ocol[2]);
        }
        JP("}");
    }
    JP("],\"meshes\":[{\"name\":\"CelestiaCharacterMesh\",\"weights\":[0.0,0.0,0.0,0.0,0.0],"
       "\"extras\":{\"targetNames\":[\"blink\",\"aa\",\"ih\",\"ou\",\"happy\"]},\"primitives\":[");
    for (uint32_t ei = 0; ei < exp_count; ei++) {
        uint32_t b = 1 + ei * STRIDE_BV;
        JP("%s{\"attributes\":{\"POSITION\":%u,\"NORMAL\":%u,\"TEXCOORD_0\":%u,"
           "\"JOINTS_0\":%u,\"WEIGHTS_0\":%u,\"COLOR_0\":%u},\"indices\":%u,\"material\":%u,\"mode\":4,"
           "\"targets\":[{\"POSITION\":%u},{\"POSITION\":%u},{\"POSITION\":%u},{\"POSITION\":%u},{\"POSITION\":%u}]}",
           (ei ? "," : ""), b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, ei,
           b + 7, b + 8, b + 9, b + 10, b + 11);
    }
    JP("]}],\"buffers\":[{\"byteLength\":%zu}],\"bufferViews\":[", bin_pad);
    JP("{\"buffer\":0,\"byteOffset\":0,\"byteLength\":%zu}", (size_t)NUM_JOINTS * 64u);
    if (has_zero_bv) {
        JP(",{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962}", zero_bv_off, zero_bv_len);
    }
    for (uint32_t bi = (has_zero_bv ? 2u : 1u); bi < bv_count; bi++) {
        uint32_t target = 34962u;
        // Detect if this bufferView is an index buffer (slot 6 of any primitive)
        for (uint32_t ei = 0; ei < exp_count; ei++) {
            if (acc_bv[ei * STRIDE_BV + 6] == bi) { target = 34963u; break; }
        }
        JP(",{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":%u}",
           bvo[bi], bvl[bi], target);
    }
    // PNG Atlases (Albedo, Face SDF 16-bit, ILM RGBA8, Normal RGB8) — no target field per glTF 2.0
    JP(",{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu}", png_off_unaligned, png_len);
    JP(",{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu}", sdf_off_unaligned, sdf_png_len);
    JP(",{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu}", ilm_off_unaligned, ilm_png_len);
    JP(",{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu}", nrm_off_unaligned, nrm_png_len);
    JP("],\"accessors\":[");
    JP("{\"bufferView\":0,\"componentType\":5126,\"count\":%d,\"type\":\"MAT4\"}", NUM_JOINTS);
    for (uint32_t ei = 0; ei < exp_count; ei++) {
        const CelSubMesh* sm = &mesh->submeshes[exp_list[ei]];
        const uint32_t ab = ei * STRIDE_BV;
        JP(",{\"bufferView\":%u,\"componentType\":5126,\"count\":%u,\"type\":\"VEC3\","
           "\"min\":[%.6f,%.6f,%.6f],\"max\":[%.6f,%.6f,%.6f]}",
           acc_bv[ab + 0], sm->vert_count,
           sm->min_pos[0], sm->min_pos[1], sm->min_pos[2],
           sm->max_pos[0], sm->max_pos[1], sm->max_pos[2]);
        JP(",{\"bufferView\":%u,\"componentType\":5126,\"count\":%u,\"type\":\"VEC3\"}", acc_bv[ab + 1], sm->vert_count);
        JP(",{\"bufferView\":%u,\"componentType\":5126,\"count\":%u,\"type\":\"VEC2\"}", acc_bv[ab + 2], sm->vert_count);
        JP(",{\"bufferView\":%u,\"componentType\":5123,\"count\":%u,\"type\":\"VEC4\"}", acc_bv[ab + 3], sm->vert_count);
        JP(",{\"bufferView\":%u,\"componentType\":5126,\"count\":%u,\"type\":\"VEC4\"}", acc_bv[ab + 4], sm->vert_count);
        JP(",{\"bufferView\":%u,\"componentType\":5123,\"normalized\":true,\"count\":%u,\"type\":\"VEC4\"}", acc_bv[ab + 5], sm->vert_count);
        JP(",{\"bufferView\":%u,\"componentType\":5125,\"count\":%u,\"type\":\"SCALAR\"}", acc_bv[ab + 6], sm->idx_count);
        for (int ti = 0; ti < NUM_MORPHS; ti++) {
            JP(",{\"bufferView\":%u,\"componentType\":5126,\"count\":%u,\"type\":\"VEC3\","
               "\"min\":[%.6f,%.6f,%.6f],\"max\":[%.6f,%.6f,%.6f]}",
               acc_bv[ab + 7 + (uint32_t)ti], sm->vert_count,
               mt_min[ei][ti][0], mt_min[ei][ti][1], mt_min[ei][ti][2],
               mt_max[ei][ti][0], mt_max[ei][ti][1], mt_max[ei][ti][2]);
        }
    }
    JP("]}");
    #undef JP

    size_t jpad = (jl + 3u) & ~3u;
    while (jl < jpad) json[jl++] = ' ';

    FILE* f = fopen(path, "wb");
    if (!f) return false;
    static char s_io_buf[65536];
    setvbuf(f, s_io_buf, _IOFBF, sizeof(s_io_buf));

    uint32_t hdr[3]  = { 0x46546C67u, 2u, (uint32_t)(12u + 8u + jpad + 8u + bin_pad) };
    uint32_t jhdr[2] = { (uint32_t)jpad, 0x4E4F534Au };
    uint32_t bhdr[2] = { (uint32_t)bin_pad, 0x004E4942u };
    fwrite(hdr, 4, 3, f);
    fwrite(jhdr, 4, 2, f); fwrite(json, 1, jpad, f);
    fwrite(bhdr, 4, 2, f); fwrite(bin, 1, bin_pad, f);
    fclose(f);
    return true;
}

// ----------------------------------------------------------------------------
// 8. DESAFÍO 01 (--emit-schemas) & DESAFÍO 11 (--bake-sdf 16-bit Face SDF)
// ----------------------------------------------------------------------------

static bool emit_dual_schemas(const char* out_dir) {
    static const char* ARCHETYPES[] = { "tall_female", "medium_female", "short_female", "tall_male", "medium_male" };
    static const char* GARMENTS[]   = { "wrap_bodice", "structured_vest", "pleated_skirt", "fitted_shorts", "split_swallowtail", "draped_cape" };
    static const char* MATERIALS[]  = { "silk", "leather_matte", "velvet", "gold_metallic", "silver_metallic", "sheer_tulle", "gem_emissive" };
    static const char* EYE_SHAPES[] = { "round_innocent", "sharp_upturned", "droopy_calm", "narrow_fierce" };
    static const char* PUPILS[]     = { "diamond", "star", "slit", "standard_round" };
    static const char* CUTOUTS[]    = { "diamond", "teardrop", "heart_stylized", "keyhole" };
    static const char* ORNAMENTS[]  = { "rigid_metal_brooch", "ribbon_bow", "vision_gem_frame", "metallic_tassel", "floral_pin" };
    static const char* HEADWEAR[]   = { "archon_tiara", "star_hairclip" };
    static const char* NECKWEAR[]   = { "silk_choker", "alchemist_cravat" };
    static const char* FABRIC_DNA[] = { "none", "celestial_brocade", "inazuma_brocade", "amphoreus_silk", "baroque_brocade", "gothic_lace", "dendro_botanical", "hydro_wave_silk" };
    static const char* EYE_DNA[]    = { "auto", "celestial_star", "dendro_lotus", "electro_diamond", "none" };

    char gbnf_path[256], json_path[256];
    snprintf(gbnf_path, sizeof(gbnf_path), "%s/celestia_gen.gbnf", out_dir);
    snprintf(json_path, sizeof(json_path), "%s/celestia_gen.schema.json", out_dir);

    FILE* fg = fopen(gbnf_path, "wb");
    if (!fg) return false;
    fprintf(fg, "# Auto-generated by celc --emit-schemas (CelestiaDSL v2.1 Single Source of Truth)\n");
    fprintf(fg, "archetype-id  ::= ");
    for (size_t i = 0; i < 5; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", ARCHETYPES[i]);
    fprintf(fg, "\ngarment-id    ::= ");
    for (size_t i = 0; i < 6; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", GARMENTS[i]);
    fprintf(fg, "\nmat-preset    ::= ");
    for (size_t i = 0; i < 7; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", MATERIALS[i]);
    fprintf(fg, "\nfabric-dna-id ::= ");
    for (size_t i = 0; i < 8; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", FABRIC_DNA[i]);
    fprintf(fg, "\neye-dna-id    ::= ");
    for (size_t i = 0; i < 5; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", EYE_DNA[i]);
    fprintf(fg, "\neye-shape     ::= ");
    for (size_t i = 0; i < 4; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", EYE_SHAPES[i]);
    fprintf(fg, "\npupil-style   ::= ");
    for (size_t i = 0; i < 4; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", PUPILS[i]);
    fprintf(fg, "\ncutout-shape  ::= ");
    for (size_t i = 0; i < 4; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", CUTOUTS[i]);
    fprintf(fg, "\nornament-kind ::= ");
    for (size_t i = 0; i < 5; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", ORNAMENTS[i]);
    fprintf(fg, "\nheadwear-kind ::= ");
    for (size_t i = 0; i < 2; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", HEADWEAR[i]);
    fprintf(fg, "\nneckwear-kind ::= ");
    for (size_t i = 0; i < 2; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", NECKWEAR[i]);
    fprintf(fg, "\n\n# v2.1 Structured Blocks (52-Bone VRM 1.0, 7-Part Eye + Eye DNA, Fabric Pattern DNA, Headwear, Neckwear)\n");
    fprintf(fg, "blush-decl    ::= \"blush_zones\" \":\" \"[\" [^]]* \"]\" \"(\" \"intensity\" \":\" number \",\" \"tint\" \":\" color-ref \")\"\n");
    fprintf(fg, "eyes-blk      ::= \"eyes\" \"{\" (\"shape\" \":\" eye-shape | \"dna\" \":\" eye-dna-id | \"iris_gradient\" \":\" \"(\" \"top\" \":\" hex-color \",\" \"bottom\" \":\" hex-color \")\" | \"pupil\" \":\" pupil-style \"(\" [^)]* \")\" | \"eyelashes\" \":\" ident | ident \":\" ident)+ \"}\"\n");
    fprintf(fg, "mouth-blk     ::= \"mouth\" \"{\" (\"cavity\" \":\" ident | \"fang\" \":\" ident | \"lip_gloss_dot\" \":\" number)+ \"}\"\n");
    fprintf(fg, "headwear-blk  ::= \"headwear\" \"{\" \"type\" \":\" headwear-kind \"(\" (\"color\" \":\" color-ref)? (\",\" \"gem_color\" \":\" color-ref)? \")\" \"}\"\n");
    fprintf(fg, "neckwear-blk  ::= \"neckwear\" \"{\" \"type\" \":\" neckwear-kind \"(\" (\"color\" \":\" color-ref)? (\",\" \"gem_color\" \":\" color-ref)? \")\" \"}\"\n");
    fprintf(fg, "cutout-decl   ::= \"cutout\" \"(\" ident \")\" \":\" cutout-shape \"(\" \"size\" \":\" len-lit \")\"\n");
    fprintf(fg, "ornament-decl ::= \"ornament_at\" \"(\" ident \")\" \":\" ornament-kind \"(\" (\"shape\" \":\" ident \",\")? (\"gem_color\" | \"color\") \":\" color-ref \" )\"\n");
    fprintf(fg, "material-expr ::= mat-preset \"(\" \"color\" \":\" color-ref (\",\" \"lining_color\" \":\" color-ref)? (\",\" \"dna\" \":\" fabric-dna-id)? (\",\" \"dna_scale\" \":\" number)? (\",\" \"outline\" \":\" color-ref)? (\",\" \"opacity\" \":\" number)? \")\"\n");
    fprintf(fg, "sleeves-blk   ::= \"sleeves\" \"{\" (\"symmetry\" \":\" ident)? \"type\" \":\" \"detached_puff_cuff\" \"(\" [^)]* \")\" \"material\" \":\" material-expr \"}\"\n");
    fprintf(fg, "legwear-blk   ::= \"legwear\" \"{\" (\"symmetry\" \":\" ident)? \"type\" \":\" \"thigh_high_stockings\" \"(\" (\"top_cut\" \":\" ident)? (\",\" \"skin_squeeze\" \":\" len-lit)? \")\" \"material\" \":\" material-expr \"}\"\n");
    fprintf(fg, "footwear-blk  ::= \"footwear\" \"{\" (\"symmetry\" \":\" ident)? \"type\" \":\" \"heeled_boots\" \"(\" [^)]* \")\" \"material\" \":\" material-expr \"}\"\n");
    fprintf(fg, "color-ref     ::= \"palette.\" ident | hex-color\n");
    fprintf(fg, "hex-color     ::= \"#\" [0-9A-Fa-f]{6}\n");
    fprintf(fg, "len-lit       ::= [0-9]+ (\".\" [0-9]+)? (\"m\" | \"cm\" | \"mm\")\n");
    fprintf(fg, "number        ::= [0-9]+ (\".\" [0-9]+)?\n");
    fprintf(fg, "ident         ::= [a-zA-Z_][a-zA-Z0-9_.]*\n");
    fclose(fg);

    FILE* fj = fopen(json_path, "wb");
    if (!fj) return false;
    fprintf(fj, "{\"$schema\":\"https://json-schema.org/draft/2020-12/schema\",\"title\":\"CelestiaDSL v2.1\",\"type\":\"object\",\"properties\":{");
    fprintf(fj, "\"character\":{\"type\":\"string\"},");
    fprintf(fj, "\"archetype\":{\"type\":\"object\",\"properties\":{\"id\":{\"enum\":[");
    for (size_t i = 0; i < 5; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", ARCHETYPES[i]);
    fprintf(fj, "]},\"height\":{\"type\":[\"string\",\"number\"]},\"bust_scale\":{\"type\":\"number\",\"minimum\":0,\"maximum\":1},\"leg_ratio\":{\"type\":\"number\",\"minimum\":0,\"maximum\":1}}},");
    fprintf(fj, "\"palette\":{\"type\":\"object\",\"additionalProperties\":{\"type\":\"string\",\"pattern\":\"^#[0-9A-Fa-f]{6}$\"}},");
    fprintf(fj, "\"face\":{\"type\":\"object\",\"properties\":{\"eye_shape\":{\"enum\":[");
    for (size_t i = 0; i < 4; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", EYE_SHAPES[i]);
    fprintf(fj, "]},\"iris_primary\":{\"type\":\"string\"},\"blush_intensity\":{\"type\":\"number\",\"minimum\":0,\"maximum\":1},\"blush_color\":{\"type\":\"string\"},\"eyes\":{\"type\":\"object\",\"properties\":{\"shape\":{\"enum\":[");
    for (size_t i = 0; i < 4; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", EYE_SHAPES[i]);
    fprintf(fj, "]},\"dna\":{\"enum\":[");
    for (size_t i = 0; i < 5; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", EYE_DNA[i]);
    fprintf(fj, "]},\"iris_gradient\":{\"type\":\"object\",\"properties\":{\"top\":{\"type\":\"string\"},\"bottom\":{\"type\":\"string\"}}},\"pupil\":{\"type\":[\"string\",\"object\"],\"properties\":{\"style\":{\"enum\":[");
    for (size_t i = 0; i < 4; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", PUPILS[i]);
    fprintf(fj, "]},\"color\":{\"type\":\"string\"}}},\"eyelashes\":{\"type\":\"string\"}}},\"mouth\":{\"type\":\"object\",\"properties\":{\"cavity\":{\"type\":[\"boolean\",\"string\"]},\"fang\":{\"type\":[\"boolean\",\"string\"]},\"lip_gloss_dot\":{\"type\":\"number\"}}}}},");
    fprintf(fj, "\"hair\":{\"type\":\"object\",\"properties\":{\"color\":{\"type\":\"string\"},\"shadow_tint\":{\"type\":\"string\"},\"base_cap_volume\":{\"type\":\"number\"},\"headwear\":{\"type\":\"object\",\"properties\":{\"type\":{\"enum\":[");
    for (size_t i = 0; i < 2; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", HEADWEAR[i]);
    fprintf(fj, "]},\"color\":{\"type\":\"string\"},\"gem_color\":{\"type\":\"string\"}}}}},");
    fprintf(fj, "\"outfit\":{\"type\":\"object\",\"properties\":{\"layers\":{\"type\":\"array\",\"maxItems\":8,\"items\":{\"type\":\"object\",\"properties\":{\"index\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":8},\"type\":{\"enum\":[");
    for (size_t i = 0; i < 6; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", GARMENTS[i]);
    fprintf(fj, "]},\"fabric_dna\":{\"enum\":[");
    for (size_t i = 0; i < 8; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", FABRIC_DNA[i]);
    fprintf(fj, "]},\"dna_scale\":{\"type\":\"number\",\"minimum\":0.25,\"maximum\":8.0},\"material\":{\"type\":\"object\",\"properties\":{\"preset\":{\"enum\":[");
    for (size_t i = 0; i < 7; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", MATERIALS[i]);
    fprintf(fj, "]},\"color\":{\"type\":\"string\"},\"lining_color\":{\"type\":\"string\"},\"dna\":{\"enum\":[");
    for (size_t i = 0; i < 8; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", FABRIC_DNA[i]);
    fprintf(fj, "]},\"dna_scale\":{\"type\":\"number\",\"minimum\":0.25,\"maximum\":8.0},\"outline\":{\"type\":\"string\"}}},");
    fprintf(fj, "\"lining_color\":{\"type\":\"string\"},\"cutout\":{\"type\":\"object\",\"properties\":{\"shape\":{\"enum\":[");
    for (size_t i = 0; i < 4; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", CUTOUTS[i]);
    fprintf(fj, "]},\"size\":{\"type\":[\"string\",\"number\"]}}},\"ornament_at\":{\"type\":\"object\",\"properties\":{\"kind\":{\"enum\":[");
    for (size_t i = 0; i < 5; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", ORNAMENTS[i]);
    fprintf(fj, "]},\"gem_color\":{\"type\":\"string\"},\"color\":{\"type\":\"string\"}}}}}},");
    fprintf(fj, "\"neckwear\":{\"type\":\"object\",\"properties\":{\"type\":{\"enum\":[");
    for (size_t i = 0; i < 2; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", NECKWEAR[i]);
    fprintf(fj, "]},\"color\":{\"type\":\"string\"},\"gem_color\":{\"type\":\"string\"}}},");
    fprintf(fj, "\"sleeves\":{\"type\":\"object\",\"properties\":{\"color\":{\"type\":\"string\"},\"material\":{\"type\":\"object\"}}},");
    fprintf(fj, "\"legwear\":{\"type\":\"object\",\"properties\":{\"color\":{\"type\":\"string\"},\"skin_squeeze\":{\"type\":[\"string\",\"number\"]},\"material\":{\"type\":\"object\"}}},");
    fprintf(fj, "\"footwear\":{\"type\":\"object\",\"properties\":{\"color\":{\"type\":\"string\"},\"height\":{\"type\":\"string\"},\"material\":{\"type\":\"object\"}}}}},");
    fprintf(fj, "\"rigging\":{\"type\":\"object\",\"properties\":{\"standard\":{\"type\":\"string\"},\"facial_blendshapes\":{\"type\":\"string\"}}}}}\n");
    fclose(fj);
    return true;
}

// 16-bit Linear Face SDF Baker (R16_UNORM PGM 512x512, 128 sun azimuth angles)
static bool bake_face_sdf_16bit_pgm(const char* out_pgm, uint32_t size) {
    FILE* f = fopen(out_pgm, "wb");
    if (!f) return false;
    fprintf(f, "P5\n%u %u\n65535\n", size, size);
    uint8_t* row = (uint8_t*)malloc((size_t)size * 2u);
    if (!row) { fclose(f); return false; }

    for (uint32_t py = 0; py < size; py++) {
        float v = 1.0f - ((float)py + 0.5f) / (float)size;
        for (uint32_t px = 0; px < size; px++) {
            float u = ((float)px + 0.5f) / (float)size;
            float thresh = eval_face_sdf_threshold(u, v);
            uint16_t val = (uint16_t)(thresh * 65535.0f + 0.5f);
            row[px * 2 + 0] = (uint8_t)(val >> 8);
            row[px * 2 + 1] = (uint8_t)(val & 0xFFu);
        }
        fwrite(row, 1, (size_t)size * 2u, f);
    }
    free(row);
    fclose(f);
    return true;
}

// 4x4 affine helper for 6-pose Forward Kinematics ROM Torture Test
static void mat4_ident(float m[16]) {
    memset(m, 0, 64);
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

static void mat4_mul(const float a[16], const float b[16], float o[16]) {
    float r[16];
    for (int col = 0; col < 4; col++) {
        for (int row = 0; row < 4; row++) {
            r[col * 4 + row] = a[0 * 4 + row] * b[col * 4 + 0]
                             + a[1 * 4 + row] * b[col * 4 + 1]
                             + a[2 * 4 + row] * b[col * 4 + 2]
                             + a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
    memcpy(o, r, 64);
}

static void mat4_from_trs(Vec3 t, float rx, float ry, float rz, float o[16]) {
    float cx = cosf(rx), sx = sinf(rx);
    float cy = cosf(ry), sy = sinf(ry);
    float cz = cosf(rz), sz = sinf(rz);
    // R = Rz * Ry * Rx (column-major)
    o[0] = cy * cz;  o[4] = cz * sx * sy - cx * sz; o[8]  = cx * cz * sy + sx * sz; o[12] = t.x;
    o[1] = cy * sz;  o[5] = cx * cz + sx * sy * sz; o[9]  = cx * sy * sz - cz * sx; o[13] = t.y;
    o[2] = -sy;      o[6] = cy * sx;                o[10] = cx * cy;                o[14] = t.z;
    o[3] = 0.0f;     o[7] = 0.0f;                   o[11] = 0.0f;                   o[15] = 1.0f;
}

static Vec3 mat4_mul_pt(const float m[16], Vec3 p) {
    return v3(m[0]*p.x + m[4]*p.y + m[8]*p.z  + m[12],
              m[1]*p.x + m[5]*p.y + m[9]*p.z  + m[13],
              m[2]*p.x + m[6]*p.y + m[10]*p.z + m[14]);
}

static bool cel_audit_rom_6poses(const CelMeshSoA* mesh, float H) {
    JointDef joints[NUM_JOINTS];
    build_humanoid_skeleton(H, mesh->obj_prof, joints);
    const float D = (float)M_PI / 180.0f;

    float g_world[NUM_JOINTS][16], ibm[NUM_JOINTS][16], skin_m[NUM_JOINTS][16];
    for (int j = 0; j < NUM_JOINTS; j++) {
        mat4_ident(ibm[j]);
        ibm[j][12] = -joints[j].world_pos.x;
        ibm[j][13] = -joints[j].world_pos.y;
        ibm[j][14] = -joints[j].world_pos.z;
    }

    for (int pose = 0; pose < 6; pose++) {
        float lrot[NUM_JOINTS][3];
        memset(lrot, 0, sizeof(lrot));
        if (pose == 0) { // A_Pose_40deg
            lrot[J_UARM_L][2] = -40.0f * D; lrot[J_UARM_R][2] = 40.0f * D;
        } else if (pose == 1) { // Arms_Overhead_135deg
            lrot[J_UARM_L][2] = 135.0f * D; lrot[J_UARM_R][2] = -135.0f * D;
        } else if (pose == 2) { // Elbow_Knee_110deg
            lrot[J_LARM_L][1] = 110.0f * D; lrot[J_LARM_R][1] = -110.0f * D;
            lrot[J_LLEG_L][0] = 110.0f * D; lrot[J_LLEG_R][0] = 110.0f * D;
        } else if (pose == 3) { // Spine_Twist_35deg
            lrot[J_SPINE][1] = 17.5f * D; lrot[J_CHEST][1] = 17.5f * D;
        } else if (pose == 4) { // Deep_Stride_75deg
            lrot[J_ULEG_L][0] = -75.0f * D; lrot[J_ULEG_R][0] = 45.0f * D;
        } else { // Head_Turn_Pitch
            lrot[J_NECK][1] = 15.0f * D; lrot[J_HEAD][1] = 20.0f * D; lrot[J_HEAD][0] = 18.0f * D;
        }

        for (int j = 0; j < NUM_JOINTS; j++) {
            Vec3 rel = (joints[j].parent >= 0) ? v3_sub(joints[j].world_pos, joints[joints[j].parent].world_pos) : joints[j].world_pos;
            float loc[16];
            mat4_from_trs(rel, lrot[j][0], lrot[j][1], lrot[j][2], loc);
            if (joints[j].parent >= 0) mat4_mul(g_world[joints[j].parent], loc, g_world[j]);
            else memcpy(g_world[j], loc, 64);
            mat4_mul(g_world[j], ibm[j], skin_m[j]);
        }

        float max_r = 4.0f * fmaxf(H, 1.0f);
        for (uint32_t i = 0; i < mesh->total_verts; i += 4) {
            Vec3 p = v3(qlen_to_f32(mesh->pos_qx[i]), qlen_to_f32(mesh->pos_qy[i]), qlen_to_f32(mesh->pos_qz[i]));
            Vec3 out = v3(0, 0, 0);
            for (int k = 0; k < 4; k++) {
                float w = mesh->weights[i][k];
                if (w <= 0.0f) continue;
                uint16_t jid = mesh->joints[i][k];
                if (jid >= NUM_JOINTS) return false;
                out = v3_add(out, v3_scale(mat4_mul_pt(skin_m[jid], p), w));
            }
            if (!isfinite(out.x) || !isfinite(out.y) || !isfinite(out.z)) return false;
            if (fabsf(out.x) > max_r || fabsf(out.y) > max_r || fabsf(out.z) > max_r) return false;
        }
    }
    return true;
}

// Native C23 Quantitative QA Judge (Desafío 03: --strict-qa, AVX2/FMA SIMD + 6-pose ROM)
static bool cel_audit_strict_qa(const CelMeshSoA* mesh, bool use_avx2, ExportLayerMode layer_mode) {
    uint32_t total_tris = mesh->total_indices / 3;
    uint32_t degen_tris = 0;
    float max_norm_err = 0.0f;
    float max_weight_err = 0.0f;
    float cranial_ratio = 0.0f;
    bool has_head_sub = false;

    for (uint32_t s = 0; s < mesh->submesh_count; s++) {
        const CelSubMesh* sm = &mesh->submeshes[s];
        if (strcmp(sm->name, "Head_AnimeFace") == 0) {
            has_head_sub = true;
            float hh = sm->max_pos[1] - sm->min_pos[1];
            float hd = sm->max_pos[2] - sm->min_pos[2];
            cranial_ratio = hd / fmaxf(hh, 1e-6f);
        }
        uint32_t v0 = sm->vert_offset, vc = sm->vert_count;
        uint32_t i = 0;
#ifdef __AVX2__
        if (use_avx2) {
            __m256 v_one = _mm256_set1_ps(1.0f);
            __m256 v_sign = _mm256_set1_ps(-0.0f);
            for (; i + 8 <= vc; i += 8) {
                __m256 nx = _mm256_loadu_ps(&mesh->norm_x[v0 + i]);
                __m256 ny = _mm256_loadu_ps(&mesh->norm_y[v0 + i]);
                __m256 nz = _mm256_loadu_ps(&mesh->norm_z[v0 + i]);
                __m256 l2 = _mm256_fmadd_ps(nz, nz, _mm256_fmadd_ps(ny, ny, _mm256_mul_ps(nx, nx)));
                __m256 ne = _mm256_andnot_ps(v_sign, _mm256_sub_ps(_mm256_sqrt_ps(l2), v_one));
                float nbuf[8];
                _mm256_storeu_ps(nbuf, ne);
                for (int k = 0; k < 8; k++) if (nbuf[k] > max_norm_err) max_norm_err = nbuf[k];
            }
        }
#else
        (void)use_avx2;
#endif
        for (; i < vc; i++) {
            uint32_t gi = v0 + i;
            float nx = mesh->norm_x[gi], ny = mesh->norm_y[gi], nz = mesh->norm_z[gi];
            float nerr = fabsf(sqrtf(nx*nx + ny*ny + nz*nz) - 1.0f);
            if (nerr > max_norm_err) max_norm_err = nerr;
        }
        for (uint32_t wi = 0; wi < vc; wi++) {
            uint32_t gi = v0 + wi;
            float ws = mesh->weights[gi][0] + mesh->weights[gi][1] + mesh->weights[gi][2] + mesh->weights[gi][3];
            float werr = fabsf(ws - 1.0f);
            if (werr > max_weight_err) max_weight_err = werr;
        }
        for (uint32_t t = 0; t + 2 < sm->idx_count; t += 3) {
            uint32_t a = sm->vert_offset + mesh->indices[sm->idx_offset + t + 0];
            uint32_t b = sm->vert_offset + mesh->indices[sm->idx_offset + t + 1];
            uint32_t c = sm->vert_offset + mesh->indices[sm->idx_offset + t + 2];
            Vec3 pa = v3(qlen_to_f32(mesh->pos_qx[a]), qlen_to_f32(mesh->pos_qy[a]), qlen_to_f32(mesh->pos_qz[a]));
            Vec3 pb = v3(qlen_to_f32(mesh->pos_qx[b]), qlen_to_f32(mesh->pos_qy[b]), qlen_to_f32(mesh->pos_qz[b]));
            Vec3 pc = v3(qlen_to_f32(mesh->pos_qx[c]), qlen_to_f32(mesh->pos_qy[c]), qlen_to_f32(mesh->pos_qz[c]));
            float area = 0.5f * v3_len(v3_cross(v3_sub(pb, pa), v3_sub(pc, pa)));
            if (area < 1e-8f) degen_tris++;
        }
    }

    if (!has_head_sub) {
        if (mesh->obj_prof && mesh->obj_prof->active) {
            cranial_ratio = mesh->obj_prof->cranial_ratio_84;
        } else {
            for (uint32_t s = 0; s < mesh->submesh_count; s++) {
                const CelSubMesh* sm = &mesh->submeshes[s];
                if (strcmp(sm->name, "Body_AnimeSkin") != 0) continue;
                float cut_y = 0.84f * sm->max_pos[1];
                float hmin_y = 1e9f, hmax_y = -1e9f, hmin_z = 1e9f, hmax_z = -1e9f;
                for (uint32_t i = 0; i < sm->vert_count; i++) {
                    uint32_t gi = sm->vert_offset + i;
                    float py = qlen_to_f32(mesh->pos_qy[gi]);
                    if (py > cut_y) {
                        float pz = qlen_to_f32(mesh->pos_qz[gi]);
                        if (py < hmin_y) hmin_y = py;
                        if (py > hmax_y) hmax_y = py;
                        if (pz < hmin_z) hmin_z = pz;
                        if (pz > hmax_z) hmax_z = pz;
                    }
                }
                if (hmax_y > hmin_y) cranial_ratio = (hmax_z - hmin_z) / (hmax_y - hmin_y);
            }
        }
    }

    bool ok_degen  = (degen_tris == 0);
    bool ok_budget = (layer_mode != EXPORT_LAYER_ALL) || (total_tris >= 35000u && total_tris <= 55000u);
    bool ok_norm   = (max_norm_err < 1e-3f);
    bool ok_weight = (max_weight_err <= 1e-6f);
    bool ok_cran   = has_head_sub ? (cranial_ratio >= 0.88f && cranial_ratio <= 0.96f)
                                  : (cranial_ratio >= 0.80f && cranial_ratio <= 1.05f);
    bool ok_rom    = cel_audit_rom_6poses(mesh, mesh->char_height_m);
    bool all_ok    = ok_degen && ok_budget && ok_norm && ok_weight && ok_cran && ok_rom;

    printf("[CEL-AUDIT C23] %s | tris=%u | degen=%u | norm_err=%.6f | weight_err=%.1e | cranial=%.3f | rom_6pose=%s\n",
           all_ok ? "PASS" : "FAIL", total_tris, degen_tris, max_norm_err, max_weight_err, cranial_ratio, ok_rom ? "PASS" : "FAIL");
    return all_ok;
}

static void fill_smooth_1d(float* arr, const bool* has, int n, float fallback) {
    int first = -1;
    for (int i = 0; i < n; i++) if (has[i]) { first = i; break; }
    if (first < 0) { for (int i = 0; i < n; i++) arr[i] = fallback; return; }
    for (int i = 0; i < first; i++) arr[i] = arr[first];
    int last = first;
    for (int i = first + 1; i < n; i++) {
        if (has[i]) {
            for (int k = last + 1; k < i; k++) {
                float a = (float)(k - last) / (float)(i - last);
                arr[k] = arr[last] * (1.0f - a) + arr[i] * a;
            }
            last = i;
        }
    }
    for (int i = last + 1; i < n; i++) arr[i] = arr[last];
    float tmp[64];
    for (int pass = 0; pass < 3; pass++) {
        for (int i = 0; i < n; i++) {
            float l = arr[(i > 0) ? (i - 1) : i];
            float r = arr[(i + 1 < n) ? (i + 1) : i];
            tmp[i] = 0.25f * l + 0.50f * arr[i] + 0.25f * r;
        }
        memcpy(arr, tmp, (size_t)n * sizeof(float));
    }
}

static void sample_torso_point(
    Vec3 p, float H, const float cx[OBJ_PROF_T], const float cz[OBJ_PROF_T],
    float r_max[OBJ_PROF_T][OBJ_PROF_U], bool has[OBJ_PROF_T][OBJ_PROF_U]
) {
    float yn = p.y / fmaxf(H, 0.1f);
    if (yn < 0.45f || yn > 0.875f) return;
    float x_lim = (yn > 0.735f && yn < 0.825f) ? (0.105f * H) : (0.155f * H);
    if (fabsf(p.x) >= x_lim) return;
    float t = (yn - 0.46f) / 0.405f;
    if (t < 0.0f || t > 1.0f) return;
    int it = (int)(t * (float)(OBJ_PROF_T - 1) + 0.5f);
    if (it < 0) it = 0;
    if (it >= OBJ_PROF_T) it = OBJ_PROF_T - 1;
    float dx = p.x - cx[it], dz = p.z - cz[it];
    float r = sqrtf(dx * dx + dz * dz);
    float th = atan2f(dx, dz);
    float u = th / (2.0f * (float)M_PI) + 0.5f;
    int iu = ((int)(u * (float)OBJ_PROF_U)) % OBJ_PROF_U;
    if (iu < 0) iu += OBJ_PROF_U;
    if (!has[it][iu] || r > r_max[it][iu]) {
        r_max[it][iu] = r;
        has[it][iu] = true;
    }
}

static void build_obj_body_profile(
    const Vec3* raw_v, uint32_t vc, const uint32_t* raw_i, uint32_t ic,
    float H, ObjBodyProfile* prof
) {
    memset(prof, 0, sizeof(*prof));
    prof->active = true;
    prof->H = H;

    // 1. Torso axis centerlines cx[64], cz[64] (excluding extended T-pose arms)
    bool has_c[OBJ_PROF_T]; memset(has_c, 0, sizeof(has_c));
    for (int it = 0; it < OBJ_PROF_T; it++) {
        float t = (float)it / (float)(OBJ_PROF_T - 1);
        float yc = H * (0.46f + t * 0.405f);
        float yn = yc / fmaxf(H, 0.1f);
        float x_lim = (yn > 0.735f && yn < 0.825f) ? (0.105f * H) : (0.155f * H);
        float min_x = 1e9f, max_x = -1e9f, min_z = 1e9f, max_z = -1e9f;
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < vc; i++) {
            if (fabsf(raw_v[i].y - yc) <= 0.014f * H && fabsf(raw_v[i].x) < x_lim) {
                if (raw_v[i].x < min_x) min_x = raw_v[i].x;
                if (raw_v[i].x > max_x) max_x = raw_v[i].x;
                if (raw_v[i].z < min_z) min_z = raw_v[i].z;
                if (raw_v[i].z > max_z) max_z = raw_v[i].z;
                cnt++;
            }
        }
        if (cnt > 0) {
            prof->torso_cx[it] = 0.5f * (min_x + max_x);
            prof->torso_cz[it] = 0.5f * (min_z + max_z);
            has_c[it] = true;
        }
    }
    fill_smooth_1d(prof->torso_cx, has_c, OBJ_PROF_T, 0.0f);
    fill_smooth_1d(prof->torso_cz, has_c, OBJ_PROF_T, 0.0f);

    // 2. Cylindrical torso radial field [64][72] (vertices + triangle edge midpoints + centroids)
    float raw_max[OBJ_PROF_T][OBJ_PROF_U];
    bool has_r[OBJ_PROF_T][OBJ_PROF_U];
    memset(raw_max, 0, sizeof(raw_max));
    memset(has_r, 0, sizeof(has_r));
    for (uint32_t i = 0; i < vc; i++) {
        sample_torso_point(raw_v[i], H, prof->torso_cx, prof->torso_cz, raw_max, has_r);
    }
    for (uint32_t t = 0; t + 2 < ic; t += 3) {
        Vec3 a = raw_v[raw_i[t]], b = raw_v[raw_i[t + 1]], c = raw_v[raw_i[t + 2]];
        if (a.y < 0.44f * H && b.y < 0.44f * H && c.y < 0.44f * H) continue;
        if (a.y > 0.88f * H && b.y > 0.88f * H && c.y > 0.88f * H) continue;
        sample_torso_point(v3_scale(v3_add(a, b), 0.5f), H, prof->torso_cx, prof->torso_cz, raw_max, has_r);
        sample_torso_point(v3_scale(v3_add(b, c), 0.5f), H, prof->torso_cx, prof->torso_cz, raw_max, has_r);
        sample_torso_point(v3_scale(v3_add(c, a), 0.5f), H, prof->torso_cx, prof->torso_cz, raw_max, has_r);
        sample_torso_point(v3_scale(v3_add(v3_add(a, b), c), 1.0f / 3.0f), H, prof->torso_cx, prof->torso_cz, raw_max, has_r);
    }

    float work[OBJ_PROF_T][OBJ_PROF_U], tmp[OBJ_PROF_T][OBJ_PROF_U];
    bool filled[OBJ_PROF_T][OBJ_PROF_U], filled_n[OBJ_PROF_T][OBJ_PROF_U];
    memcpy(work, raw_max, sizeof(work));
    memcpy(filled, has_r, sizeof(filled));

    // Fill empty bins via iterative neighbor averaging (wrapping azimuth u)
    for (int pass = 0; pass < 48; pass++) {
        uint32_t missing = 0;
        memcpy(tmp, work, sizeof(tmp));
        memcpy(filled_n, filled, sizeof(filled_n));
        for (int it = 0; it < OBJ_PROF_T; it++) {
            for (int iu = 0; iu < OBJ_PROF_U; iu++) {
                if (filled[it][iu]) continue;
                float sum = 0.0f; int cnt = 0;
                int il = (iu + OBJ_PROF_U - 1) % OBJ_PROF_U;
                int ir_i = (iu + 1) % OBJ_PROF_U;
                if (filled[it][il])   { sum += work[it][il];   cnt++; }
                if (filled[it][ir_i]) { sum += work[it][ir_i]; cnt++; }
                if (it > 0 && filled[it - 1][iu])             { sum += work[it - 1][iu]; cnt++; }
                if (it + 1 < OBJ_PROF_T && filled[it + 1][iu]){ sum += work[it + 1][iu]; cnt++; }
                if (cnt > 0) { tmp[it][iu] = sum / (float)cnt; filled_n[it][iu] = true; }
                else missing++;
            }
        }
        memcpy(work, tmp, sizeof(work));
        memcpy(filled, filled_n, sizeof(filled));
        if (missing == 0) break;
    }
    for (int it = 0; it < OBJ_PROF_T; it++)
        for (int iu = 0; iu < OBJ_PROF_U; iu++)
            if (!filled[it][iu]) work[it][iu] = 0.06f * H;

    // Light smoothing + preserve raw max envelope + 2.5mm safety clearance
    for (int pass = 0; pass < 3; pass++) {
        for (int it = 0; it < OBJ_PROF_T; it++) {
            for (int iu = 0; iu < OBJ_PROF_U; iu++) {
                int il = (iu + OBJ_PROF_U - 1) % OBJ_PROF_U;
                int ir_i = (iu + 1) % OBJ_PROF_U;
                int td = (it > 0) ? (it - 1) : it;
                int tu = (it + 1 < OBJ_PROF_T) ? (it + 1) : it;
                tmp[it][iu] = 0.44f * work[it][iu]
                            + 0.14f * (work[it][il] + work[it][ir_i])
                            + 0.14f * (work[td][iu] + work[tu][iu]);
            }
        }
        memcpy(work, tmp, sizeof(work));
    }
    for (int it = 0; it < OBJ_PROF_T; it++)
        for (int iu = 0; iu < OBJ_PROF_U; iu++)
            if (has_r[it][iu] && work[it][iu] < raw_max[it][iu]) work[it][iu] = raw_max[it][iu];

    for (int it = 0; it < OBJ_PROF_T; it++) {
        for (int iu = 0; iu < OBJ_PROF_U; iu++) {
            int il = (iu + OBJ_PROF_U - 1) % OBJ_PROF_U;
            int ir_i = (iu + 1) % OBJ_PROF_U;
            int td = (it > 0) ? (it - 1) : it;
            int tu = (it + 1 < OBJ_PROF_T) ? (it + 1) : it;
            float sm = 0.72f * work[it][iu]
                     + 0.07f * (work[it][il] + work[it][ir_i] + work[td][iu] + work[tu][iu]);
            prof->torso_r[it][iu] = sm + 0.0025f;
        }
    }

    // 3. Head center, radii, cranial ratios, spherical radial field & front-Z grid
    float hmin_x = 1e9f, hmax_x = -1e9f, hmin_y = 1e9f, hmax_y = -1e9f, hmin_z = 1e9f, hmax_z = -1e9f;
    float h87_miny = 1e9f, h87_maxy = -1e9f, h87_minz = 1e9f, h87_maxz = -1e9f;
    for (uint32_t i = 0; i < vc; i++) {
        Vec3 p = raw_v[i];
        if (p.y > 0.84f * H) {
            if (p.x < hmin_x) hmin_x = p.x;
            if (p.x > hmax_x) hmax_x = p.x;
            if (p.y < hmin_y) hmin_y = p.y;
            if (p.y > hmax_y) hmax_y = p.y;
            if (p.z < hmin_z) hmin_z = p.z;
            if (p.z > hmax_z) hmax_z = p.z;
        }
        if (p.y > 0.87f * H) {
            if (p.y < h87_miny) h87_miny = p.y;
            if (p.y > h87_maxy) h87_maxy = p.y;
            if (p.z < h87_minz) h87_minz = p.z;
            if (p.z > h87_maxz) h87_maxz = p.z;
        }
    }
    if (hmax_y > hmin_y) {
        prof->head_y_min = hmin_y; prof->head_y_max = hmax_y;
        prof->head_rx = fmaxf(0.5f * (hmax_x - hmin_x), 0.04f * H);
        prof->head_ry = fmaxf(0.5f * (hmax_y - hmin_y), 0.05f * H);
        prof->head_rz = fmaxf(0.5f * (hmax_z - hmin_z), 0.04f * H);
        prof->head_center = v3(0.5f * (hmin_x + hmax_x), 0.5f * (hmin_y + hmax_y), 0.5f * (hmin_z + hmax_z));
        prof->cranial_ratio_84 = (hmax_z - hmin_z) / (hmax_y - hmin_y);
    } else {
        prof->head_y_min = 0.84f * H; prof->head_y_max = H;
        prof->head_rx = 0.064f * H; prof->head_ry = 0.072f * H; prof->head_rz = 0.062f * H;
        prof->head_center = v3(0.0f, 0.928f * H, 0.0f);
        prof->cranial_ratio_84 = 0.93f;
    }
    prof->cranial_ratio_87 = (h87_maxy > h87_miny) ? ((h87_maxz - h87_minz) / (h87_maxy - h87_miny)) : prof->cranial_ratio_84;

    bool has_hr[OBJ_HEAD_V][OBJ_HEAD_U]; memset(has_hr, 0, sizeof(has_hr));
    bool has_fz[OBJ_FACE_G][OBJ_FACE_G]; memset(has_fz, 0, sizeof(has_fz));
    for (int iv = 0; iv < OBJ_FACE_G; iv++)
        for (int iu = 0; iu < OBJ_FACE_G; iu++) prof->head_front_z[iv][iu] = prof->head_center.z;

    for (uint32_t i = 0; i < vc; i++) {
        Vec3 p = raw_v[i];
        if (p.y < 0.835f * H) continue;
        Vec3 d = v3_sub(p, prof->head_center);
        float dist = v3_len(d);
        if (dist < 1e-4f) continue;
        float phi = asinf(fminf(fmaxf(d.y / dist, -1.0f), 1.0f));
        float v_el = phi / (float)M_PI + 0.5f;
        float th = atan2f(d.x, d.z);
        float u_az = th / (2.0f * (float)M_PI) + 0.5f;
        int iv = (int)(v_el * (float)(OBJ_HEAD_V - 1) + 0.5f);
        if (iv < 0) iv = 0;
        if (iv >= OBJ_HEAD_V) iv = OBJ_HEAD_V - 1;
        int iu = ((int)(u_az * (float)OBJ_HEAD_U)) % OBJ_HEAD_U;
        if (iu < 0) iu += OBJ_HEAD_U;
        if (!has_hr[iv][iu] || dist > prof->head_r[iv][iu]) {
            prof->head_r[iv][iu] = dist;
            has_hr[iv][iu] = true;
        }
        if (p.z > prof->head_center.z && p.y >= prof->head_y_min && p.y <= prof->head_y_max) {
            int gx = (int)(((p.x + prof->head_rx) / (2.0f * prof->head_rx)) * (float)(OBJ_FACE_G - 1) + 0.5f);
            int gy = (int)(((p.y - prof->head_y_min) / (prof->head_y_max - prof->head_y_min)) * (float)(OBJ_FACE_G - 1) + 0.5f);
            if (gx >= 0 && gx < OBJ_FACE_G && gy >= 0 && gy < OBJ_FACE_G) {
                if (!has_fz[gy][gx] || p.z > prof->head_front_z[gy][gx]) {
                    prof->head_front_z[gy][gx] = p.z;
                    has_fz[gy][gx] = true;
                }
            }
        }
    }
    float hr_fallback = fmaxf(prof->head_rx, prof->head_rz);
    for (int pass = 0; pass < 24; pass++) {
        uint32_t miss = 0;
        float htmp[OBJ_HEAD_V][OBJ_HEAD_U]; bool hfn[OBJ_HEAD_V][OBJ_HEAD_U];
        memcpy(htmp, prof->head_r, sizeof(htmp)); memcpy(hfn, has_hr, sizeof(hfn));
        for (int iv = 0; iv < OBJ_HEAD_V; iv++) {
            for (int iu = 0; iu < OBJ_HEAD_U; iu++) {
                if (has_hr[iv][iu]) continue;
                float s = 0.0f; int c = 0;
                int il = (iu + OBJ_HEAD_U - 1) % OBJ_HEAD_U, ir_i = (iu + 1) % OBJ_HEAD_U;
                if (has_hr[iv][il])   { s += prof->head_r[iv][il];   c++; }
                if (has_hr[iv][ir_i]) { s += prof->head_r[iv][ir_i]; c++; }
                if (iv > 0 && has_hr[iv - 1][iu])              { s += prof->head_r[iv - 1][iu]; c++; }
                if (iv + 1 < OBJ_HEAD_V && has_hr[iv + 1][iu]) { s += prof->head_r[iv + 1][iu]; c++; }
                if (c > 0) { htmp[iv][iu] = s / (float)c; hfn[iv][iu] = true; } else miss++;
            }
        }
        memcpy(prof->head_r, htmp, sizeof(htmp)); memcpy(has_hr, hfn, sizeof(hfn));
        if (miss == 0) break;
    }
    for (int iv = 0; iv < OBJ_HEAD_V; iv++)
        for (int iu = 0; iu < OBJ_HEAD_U; iu++)
            prof->head_r[iv][iu] = (has_hr[iv][iu] ? prof->head_r[iv][iu] : hr_fallback) + 0.003f;

    for (int pass = 0; pass < 16; pass++) {
        uint32_t miss = 0;
        float ftmp[OBJ_FACE_G][OBJ_FACE_G]; bool ffn[OBJ_FACE_G][OBJ_FACE_G];
        memcpy(ftmp, prof->head_front_z, sizeof(ftmp)); memcpy(ffn, has_fz, sizeof(ffn));
        for (int gy = 0; gy < OBJ_FACE_G; gy++) {
            for (int gx = 0; gx < OBJ_FACE_G; gx++) {
                if (has_fz[gy][gx]) continue;
                float best = -1e9f; int c = 0;
                if (gx > 0 && has_fz[gy][gx - 1])              { if (prof->head_front_z[gy][gx - 1] > best) best = prof->head_front_z[gy][gx - 1]; c++; }
                if (gx + 1 < OBJ_FACE_G && has_fz[gy][gx + 1]) { if (prof->head_front_z[gy][gx + 1] > best) best = prof->head_front_z[gy][gx + 1]; c++; }
                if (gy > 0 && has_fz[gy - 1][gx])              { if (prof->head_front_z[gy - 1][gx] > best) best = prof->head_front_z[gy - 1][gx]; c++; }
                if (gy + 1 < OBJ_FACE_G && has_fz[gy + 1][gx]) { if (prof->head_front_z[gy + 1][gx] > best) best = prof->head_front_z[gy + 1][gx]; c++; }
                if (c > 0) { ftmp[gy][gx] = best; ffn[gy][gx] = true; } else miss++;
            }
        }
        memcpy(prof->head_front_z, ftmp, sizeof(ftmp)); memcpy(has_fz, ffn, sizeof(ffn));
        if (miss == 0) break;
    }

    // 4. Leg axes & radii (y in [0.05*H .. 0.47*H], folded bilaterally)
    bool has_leg[OBJ_LEG_T]; memset(has_leg, 0, sizeof(has_leg));
    float fz0 = 1e9f, fz1 = -1e9f;
    for (uint32_t i = 0; i < vc; i++) {
        Vec3 p = raw_v[i];
        if (p.y < 0.045f * H && fabsf(p.x) > 0.005f * H) {
            if (p.z < fz0) fz0 = p.z;
            if (p.z > fz1) fz1 = p.z;
        }
    }
    prof->foot_z_min = (fz1 > fz0) ? fz0 : (-0.03f * H);
    prof->foot_z_max = (fz1 > fz0) ? fz1 : ( 0.06f * H);
    for (int il = 0; il < OBJ_LEG_T; il++) {
        float t = (float)il / (float)(OBJ_LEG_T - 1);
        float yc = H * (0.05f + t * 0.42f);
        float x0 = 1e9f, x1 = -1e9f, z0 = 1e9f, z1 = -1e9f;
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < vc; i++) {
            float ax = fabsf(raw_v[i].x);
            if (fabsf(raw_v[i].y - yc) <= 0.014f * H && ax > 0.005f * H) {
                if (ax < x0) x0 = ax;
                if (ax > x1) x1 = ax;
                if (raw_v[i].z < z0) z0 = raw_v[i].z;
                if (raw_v[i].z > z1) z1 = raw_v[i].z;
                cnt++;
            }
        }
        if (cnt > 0) {
            prof->leg_abs_cx[il] = 0.5f * (x0 + x1);
            prof->leg_cz[il]     = 0.5f * (z0 + z1);
            prof->leg_rx[il]     = fmaxf(0.5f * (x1 - x0), 0.015f * H);
            prof->leg_rz[il]     = fmaxf(0.5f * (z1 - z0), 0.015f * H);
            has_leg[il] = true;
        }
    }
    fill_smooth_1d(prof->leg_abs_cx, has_leg, OBJ_LEG_T, 0.056f * H);
    fill_smooth_1d(prof->leg_cz,     has_leg, OBJ_LEG_T, 0.0f);
    fill_smooth_1d(prof->leg_rx,     has_leg, OBJ_LEG_T, 0.028f * H);
    fill_smooth_1d(prof->leg_rz,     has_leg, OBJ_LEG_T, 0.028f * H);

    // 5. Arm axes & radii (|x| in [0.15*H .. 0.42*H], y in [0.68*H .. 0.86*H])
    bool has_arm[OBJ_ARM_X]; memset(has_arm, 0, sizeof(has_arm));
    for (int ia = 0; ia < OBJ_ARM_X; ia++) {
        float t = (float)ia / (float)(OBJ_ARM_X - 1);
        float xc = H * (0.15f + t * 0.27f);
        float y0 = 1e9f, y1 = -1e9f, z0 = 1e9f, z1 = -1e9f;
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < vc; i++) {
            float ax = fabsf(raw_v[i].x);
            if (fabsf(ax - xc) <= 0.014f * H && raw_v[i].y > 0.68f * H && raw_v[i].y < 0.86f * H) {
                if (raw_v[i].y < y0) y0 = raw_v[i].y;
                if (raw_v[i].y > y1) y1 = raw_v[i].y;
                if (raw_v[i].z < z0) z0 = raw_v[i].z;
                if (raw_v[i].z > z1) z1 = raw_v[i].z;
                cnt++;
            }
        }
        if (cnt > 0) {
            prof->arm_cy[ia] = 0.5f * (y0 + y1);
            prof->arm_cz[ia] = 0.5f * (z0 + z1);
            prof->arm_ry[ia] = fmaxf(0.5f * (y1 - y0), 0.014f * H);
            prof->arm_rz[ia] = fmaxf(0.5f * (z1 - z0), 0.014f * H);
            has_arm[ia] = true;
        }
    }
    fill_smooth_1d(prof->arm_cy, has_arm, OBJ_ARM_X, 0.79f * H);
    fill_smooth_1d(prof->arm_cz, has_arm, OBJ_ARM_X, 0.0f);
    fill_smooth_1d(prof->arm_ry, has_arm, OBJ_ARM_X, 0.022f * H);
    fill_smooth_1d(prof->arm_rz, has_arm, OBJ_ARM_X, 0.022f * H);
}

static bool obj_vert_occluded_by_layer(const SemaCharacterIR* ir, Vec3 p, float H, const ObjBodyProfile* prof, const SemaGarmentLayer* gl) {
    float yn = p.y / fmaxf(H, 0.1f);
    if (yn < 0.46f || yn > 0.865f) return false;
    float x_lim = (yn > 0.735f && yn < 0.825f) ? (0.105f * H) : (0.145f * H);
    if (fabsf(p.x) >= x_lim) return false;
    float t = (yn - 0.46f) / 0.405f;
    float cx = prof_sample_1d(prof->torso_cx, OBJ_PROF_T, t);
    float cz = prof_sample_1d(prof->torso_cz, OBJ_PROF_T, t);
    float th = atan2f(p.x - cx, p.z - cz);
    float u = th / (2.0f * (float)M_PI) + 0.5f;
    float tb, tt;
    eval_wrap_seams(ir, gl, u, &tb, &tt);
    return (t > tb + 0.03f && t < tt - 0.03f);
}

// Zero-Dependency C23 Wavefront OBJ Base Mesh Loader + ObjBodyProfile + Occlusion Culling
static bool load_obj_base_mesh(
    CelMeshSoA* mesh, const char* obj_path, float target_h,
    const SemaCharacterIR* ir, bool enable_cull, ObjBodyProfile* prof
) {
    FILE* f = fopen(obj_path, "rb");
    if (!f) return false;
    Vec3* raw_v = (Vec3*)malloc(sizeof(Vec3) * 65536u);
    Vec3* raw_n = (Vec3*)calloc(65536u, sizeof(Vec3));
    uint32_t* raw_i = (uint32_t*)malloc(sizeof(uint32_t) * 262144u);
    int32_t* remap = (int32_t*)malloc(sizeof(int32_t) * 65536u);
    if (!raw_v || !raw_n || !raw_i || !remap) {
        free(raw_v); free(raw_n); free(raw_i); free(remap); fclose(f); return false;
    }

    uint32_t vc = 0, ic = 0;
    float minx = 1e9f, maxx = -1e9f, miny = 1e9f, maxy = -1e9f, minz = 1e9f, maxz = -1e9f;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == 'v' && line[1] == ' ') {
            float x, y, z;
            if (sscanf(line + 2, "%f %f %f", &x, &y, &z) == 3 && vc < 65536u) {
                raw_v[vc++] = v3(x, y, z);
                if (x < minx) minx = x;
                if (x > maxx) maxx = x;
                if (y < miny) miny = y;
                if (y > maxy) maxy = y;
                if (z < minz) minz = z;
                if (z > maxz) maxz = z;
            }
        } else if (line[0] == 'f' && line[1] == ' ') {
            uint32_t fidx[8];
            int fn = 0;
            char* p = line + 2;
            while (*p && fn < 8) {
                while (*p == ' ' || *p == '\t') p++;
                if (*p == '\0' || *p == '\n' || *p == '\r') break;
                long idx = strtol(p, &p, 10);
                if (idx > 0 && (uint32_t)idx <= vc) fidx[fn++] = (uint32_t)(idx - 1);
                while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
            }
            for (int k = 1; k + 1 < fn; k++) {
                if (ic + 3 <= 262144u) {
                    raw_i[ic++] = fidx[0];
                    raw_i[ic++] = fidx[k];
                    raw_i[ic++] = fidx[k + 1];
                }
            }
        }
    }
    fclose(f);
    if (vc == 0 || ic == 0) { free(raw_v); free(raw_n); free(raw_i); free(remap); return false; }

    // Normalize to target_h, center X/Z at 0, feet at Y=0
    float h_raw = fmaxf(maxy - miny, 1e-5f);
    float sc = target_h / h_raw;
    float cx = 0.5f * (minx + maxx), cz = 0.5f * (minz + maxz);
    for (uint32_t i = 0; i < vc; i++) {
        raw_v[i] = v3((raw_v[i].x - cx) * sc, (raw_v[i].y - miny) * sc, (raw_v[i].z - cz) * sc);
    }
    // Smooth vertex normals from face normals
    for (uint32_t t = 0; t + 2 < ic; t += 3) {
        Vec3 fn = v3_cross(v3_sub(raw_v[raw_i[t + 1]], raw_v[raw_i[t]]),
                           v3_sub(raw_v[raw_i[t + 2]], raw_v[raw_i[t]]));
        raw_n[raw_i[t]]     = v3_add(raw_n[raw_i[t]], fn);
        raw_n[raw_i[t + 1]] = v3_add(raw_n[raw_i[t + 1]], fn);
        raw_n[raw_i[t + 2]] = v3_add(raw_n[raw_i[t + 2]], fn);
    }

    // Populate ObjBodyProfile BEFORE skinning & garment generation
    build_obj_body_profile(raw_v, vc, raw_i, ic, target_h, prof);
    mesh->obj_prof = prof;

    // Topological Occlusion Culling on OBJ torso triangles
    uint32_t kept_ic = 0;
    for (uint32_t t = 0; t + 2 < ic; t += 3) {
        uint32_t i0 = raw_i[t], i1 = raw_i[t + 1], i2 = raw_i[t + 2];
        bool occluded = false;
        if (enable_cull && ir) {
            for (uint32_t li = 0; li < ir->layer_count; li++) {
                const SemaGarmentLayer* gl = &ir->layers[li];
                if (gl->kind == GARMENT_SPLIT_SWALLOWTAIL || gl->kind == GARMENT_DRAPED_CAPE || gl->kind == GARMENT_PLEATED_SKIRT)
                    continue;
                if (gl->has_cutout) continue;
                if (obj_vert_occluded_by_layer(ir, raw_v[i0], target_h, prof, gl) &&
                    obj_vert_occluded_by_layer(ir, raw_v[i1], target_h, prof, gl) &&
                    obj_vert_occluded_by_layer(ir, raw_v[i2], target_h, prof, gl)) {
                    occluded = true;
                    break;
                }
            }
        }
        if (!occluded) {
            raw_i[kept_ic++] = i0;
            raw_i[kept_ic++] = i1;
            raw_i[kept_ic++] = i2;
        }
    }

    // Compact only surviving referenced vertices
    for (uint32_t i = 0; i < vc; i++) remap[i] = -1;
    CelSubMesh* body = begin_submesh(mesh, "Body_AnimeSkin", 0xFFE7D6u, 0.62f, 0.0f);
    for (uint32_t t = 0; t < kept_ic; t++) {
        uint32_t oi = raw_i[t];
        if (remap[oi] < 0) {
            Vec3 p = raw_v[oi];
            float u = atan2f(p.x, p.z) / (2.0f * (float)M_PI) + 0.5f;
            float v = p.y / fmaxf(target_h, 0.1f);
            remap[oi] = (int32_t)push_vert(mesh, body, p, v3_norm(raw_n[oi]), u, v);
        }
    }
    for (uint32_t t = 0; t + 2 < kept_ic; t += 3) {
        push_tri(mesh, body, (uint32_t)remap[raw_i[t]], (uint32_t)remap[raw_i[t + 1]], (uint32_t)remap[raw_i[t + 2]]);
    }

    free(raw_v); free(raw_n); free(raw_i); free(remap);
    return true;
}

// ----------------------------------------------------------------------------
// 9. CLI ENTRYPOINT
// ----------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage: celc <input.cel|input.json> [-o <out.glb|out.vrm>] [--base-mesh <mesh.obj>] "
                "[--check] [--strict-qa] [--no-cull] [--bench] [--ir-hash] [--emit-json <out.json>] "
                "[--export-layer=all|bald_body|hair_only|outfit_only] [--backend=auto|avx2|scalar|vulkan] "
                "| --emit-schemas <dir> | --bake-sdf <out.pgm> | --emit-spirv <out.spv>\n");
        return 1;
    }
    if (strcmp(argv[1], "--emit-schemas") == 0) {
        const char* dir = (argc >= 3) ? argv[2] : "grammar";
        if (!emit_dual_schemas(dir)) { fprintf(stderr, "[CEL-ERR] Failed emitting schemas to %s\n", dir); return 1; }
        printf("[CELESTIA SCHEMA OK] Emitted %s/celestia_gen.gbnf & %s/celestia_gen.schema.json\n", dir, dir);
        return 0;
    }
    if (strcmp(argv[1], "--bake-sdf") == 0) {
        const char* out_pgm = (argc >= 3) ? argv[2] : "out/face_sdf_16bit.pgm";
        if (!bake_face_sdf_16bit_pgm(out_pgm, 512)) { fprintf(stderr, "[CEL-ERR] Failed baking SDF to %s\n", out_pgm); return 1; }
        printf("[CELESTIA SDF OK] Baked 512x512 16-bit Linear Face SDF -> %s\n", out_pgm);
        return 0;
    }
    if (strcmp(argv[1], "--emit-spirv") == 0) {
        const char* out_spv = (argc >= 3) ? argv[2] : "out/celestia_eval.spv";
        if (!emit_spirv_compute_shader(out_spv)) { fprintf(stderr, "[CEL-ERR] Failed emitting SPIR-V to %s\n", out_spv); return 1; }
        printf("[CELESTIA SPIRV OK] Emitted valid SPIR-V 1.3 Compute module -> %s\n", out_spv);
        return 0;
    }
    const char* in_file = argv[1];
    const char* out_file = "out/character.glb";
    const char* base_mesh_obj = NULL;
    const char* emit_json_path = NULL;
    const char* dna_pack_path = NULL;
    bool check_only = false;
    bool enable_cull = true;
    bool strict_qa = false;
    bool bench = false;
    bool ir_hash = false;
    ExportLayerMode layer_mode = EXPORT_LAYER_ALL;
    BackendKind backend = BACKEND_AUTO;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_file = argv[++i];
        else if (strcmp(argv[i], "--base-mesh") == 0 && i + 1 < argc) base_mesh_obj = argv[++i];
        else if (strcmp(argv[i], "--emit-json") == 0 && i + 1 < argc) emit_json_path = argv[++i];
        else if (strcmp(argv[i], "--dna-pack") == 0 && i + 1 < argc) dna_pack_path = argv[++i];
        else if (strcmp(argv[i], "--check") == 0) check_only = true;
        else if (strcmp(argv[i], "--no-cull") == 0) enable_cull = false;
        else if (strcmp(argv[i], "--strict-qa") == 0) strict_qa = true;
        else if (strcmp(argv[i], "--bench") == 0) bench = true;
        else if (strcmp(argv[i], "--ir-hash") == 0) ir_hash = true;
        else if (strncmp(argv[i], "--export-layer=", 15) == 0) {
            const char* lm = argv[i] + 15;
            if (strcmp(lm, "bald_body") == 0)        layer_mode = EXPORT_LAYER_BALD_BODY;
            else if (strcmp(lm, "hair_only") == 0)   layer_mode = EXPORT_LAYER_HAIR_ONLY;
            else if (strcmp(lm, "outfit_only") == 0) layer_mode = EXPORT_LAYER_OUTFIT_ONLY;
            else                                     layer_mode = EXPORT_LAYER_ALL;
        } else if (strncmp(argv[i], "--backend=", 10) == 0) {
            const char* bm = argv[i] + 10;
            if (strcmp(bm, "scalar") == 0)      backend = BACKEND_SCALAR;
            else if (strcmp(bm, "avx2") == 0)   backend = BACKEND_AVX2;
            else if (strcmp(bm, "vulkan") == 0) backend = BACKEND_VULKAN;
            else                                backend = BACKEND_AUTO;
        }
    }
    (void)load_celestia_dna_pack(dna_pack_path, argv[0]);

    bool use_avx2 = (backend != BACKEND_SCALAR);
    const char* active_backend = "scalar";
#ifdef __AVX2__
    if (use_avx2) active_backend = "avx2+fma";
#endif
    if (backend == BACKEND_VULKAN) {
        uint32_t gpu_cnt = 0;
        if (!probe_vulkan_gpu(&gpu_cnt)) {
            printf("[CEL-BACKEND] Vulkan loader probed (%u physical GPUs); executing fused %s SIMD backend.\n",
                   gpu_cnt, active_backend);
        } else {
            printf("[CEL-BACKEND] Vulkan loader detected %u GPU(s); compute shader ready (executing %s host pipeline).\n",
                   gpu_cnt, active_backend);
        }
    }

    double t_start = bench_now_ms();
    FILE* f = fopen(in_file, "rb");
    if (!f) { fprintf(stderr, "[CEL-ERR] Cannot read '%s'\n", in_file); return 1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz < 0) { fclose(f); fprintf(stderr, "[CEL-ERR] Cannot stat '%s'\n", in_file); return 1; }
    fseek(f, 0, SEEK_SET);
    char* file_buf = (char*)malloc((size_t)sz + 1);
    if (!file_buf) { fclose(f); return 1; }
    size_t rd = fread(file_buf, 1, (size_t)sz, f);
    file_buf[rd] = '\0';
    fclose(f);

    SemaCharacterIR ir;
    char err_msg[256];
    if (!compile_cel_to_sema(file_buf, &ir, err_msg, sizeof(err_msg))) {
        fprintf(stderr, "%s\n", err_msg);
        free(file_buf);
        return 1;
    }
    double t_parse = bench_now_ms();

    if (ir_hash) {
        uint8_t empty_h[32], ir_h[32];
        char empty_hex[65], ir_hex[65];
        blake3_256("", 0, empty_h);
        blake3_256(&ir, sizeof(ir), ir_h);
        bytes_to_hex(empty_h, 32, empty_hex);
        bytes_to_hex(ir_h, 32, ir_hex);
        printf("[CEL-HASH] b3_empty_ok=%s | ir_blake3=%s\n",
               strcmp(empty_hex, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262") == 0 ? "true" : "false",
               ir_hex);
    }
    if (emit_json_path) {
        if (!emit_canonical_cel_json(&ir, emit_json_path)) {
            fprintf(stderr, "[CEL-ERR] Failed writing canonical JSON '%s'\n", emit_json_path);
            free(file_buf);
            return 1;
        }
        printf("[CELESTIA JSON OK] Emitted canonical CelJSON -> %s\n", emit_json_path);
        if (check_only) { free(file_buf); return 0; }
    }

    // Aesthetic & HoYoverse Silhouette Diagnostics
    bool has_back_motion = ir.has_braid || (ir.back_mass_style != BACKMASS_NONE);
    for (uint32_t i = 0; i < ir.layer_count; i++) {
        if (ir.layers[i].kind == GARMENT_SPLIT_SWALLOWTAIL || ir.layers[i].kind == GARMENT_DRAPED_CAPE || ir.layers[i].has_physics)
            has_back_motion = true;
    }
    if (!has_back_motion) {
        fprintf(stderr, "[CEL-WARN] BackSilhouettePass: no dynamic back element (braid/back_mass/swallowtail/cape).\n");
    }
    OKLab hair_lab = hex_to_oklab(ir.hair_color_hex);
    OKLab shad_lab = hex_to_oklab(ir.hair_shadow_hex);
    float dE = oklab_delta_e(hair_lab, shad_lab);
    if (dE < 0.08f) {
        fprintf(stderr, "[CEL-WARN] OKLabContrastPass: hair/shadow_tint DeltaE=%.3f < 0.08 (low toon contrast).\n", dE);
    }

    if (check_only) {
        printf("[CELESTIA v2.0 CHECK OK] \"%s\" | height=%.2fm | layers=%u | palette=%u | back_motion=%s | hair_dE=%.3f\n",
               ir.char_name, qlen_to_f32(ir.height_q), ir.layer_count, ir.palette_count,
               has_back_motion ? "yes" : "no", dE);
        free(file_buf);
        return 0;
    }

    static CelMeshSoA mesh;
    static ObjBodyProfile obj_prof;
    mesh.total_verts = 0;
    mesh.total_indices = 0;
    mesh.submesh_count = 0;
    memset(mesh.submeshes, 0, sizeof(mesh.submeshes));
    mesh.obj_prof = NULL;
    memset(&obj_prof, 0, sizeof(obj_prof));
    mesh.char_height_m = qlen_to_f32(ir.height_q);

    double t_base = t_parse, t_hair_limb = t_parse;
    // 1. Base Body (External Studio OBJ via --base-mesh, or Procedural T-Pose)
    if (base_mesh_obj) {
        if (!load_obj_base_mesh(&mesh, base_mesh_obj, mesh.char_height_m, &ir, enable_cull, &obj_prof)) {
            fprintf(stderr, "[CEL-ERR] Failed loading base mesh '%s'\n", base_mesh_obj);
            free(file_buf);
            return 1;
        }
        t_base = bench_now_ms();
        build_limbwear_only(&mesh, &ir, &obj_prof);
        build_head_and_hair_system(&mesh, &ir, &obj_prof, false);
        t_hair_limb = bench_now_ms();
    } else {
        CelSubMesh* body_sub = begin_submesh(&mesh, "Body_AnimeSkin", 0xFFE7D6u, 0.65f, 0.0f);
        const uint32_t bu = 64, bv = 52;
        for (uint32_t iv = 0; iv <= bv; iv++) {
            float t = (float)iv / (float)bv;
            for (uint32_t iu = 0; iu <= bu; iu++) {
                float u = (float)iu / (float)bu;
                Vec3 p, n; eval_torso(&ir, NULL, u, t, 0.0f, &p, &n);
                push_vert(&mesh, body_sub, p, n, u, t);
            }
        }
        for (uint32_t iv = 0; iv < bv; iv++)
            for (uint32_t iu = 0; iu < bu; iu++) {
                if (enable_cull) {
                    float uc = ((float)iu + 0.5f) / (float)bu;
                    float tc = ((float)iv + 0.5f) / (float)bv;
                    bool occluded = false;
                    for (uint32_t li = 0; li < ir.layer_count; li++) {
                        const SemaGarmentLayer* gl = &ir.layers[li];
                        if (gl->kind == GARMENT_SPLIT_SWALLOWTAIL || gl->kind == GARMENT_DRAPED_CAPE || gl->kind == GARMENT_PLEATED_SKIRT)
                            continue;
                        if (gl->has_cutout) continue;
                        float tb, tt;
                        eval_wrap_seams(&ir, gl, uc, &tb, &tt);
                        if (tc > tb + 0.025f && tc < tt - 0.025f) { occluded = true; break; }
                    }
                    if (occluded) continue;
                }
                uint32_t a = iv * (bu + 1) + iu;
                push_quad(&mesh, body_sub, a, a + bu + 1, a + bu + 2, a + 1);
            }
        t_base = bench_now_ms();
        build_limbs_and_limbwear(&mesh, &ir, body_sub);
        build_head_and_hair_system(&mesh, &ir, NULL, true);
        t_hair_limb = bench_now_ms();
    }

    build_neckwear_mesh(&mesh, &ir, mesh.obj_prof);

    // 3. Layered Geodesic Garments + Pleated Skirts + Gold Trims + Swallowtails + Draped Capes
    for (uint32_t i = 0; i < ir.layer_count; i++) {
        const SemaGarmentLayer* gl = &ir.layers[i];
        if (gl->kind == GARMENT_SPLIT_SWALLOWTAIL) {
            build_swallowtail_mesh(&mesh, &ir, gl);
        } else if (gl->kind == GARMENT_DRAPED_CAPE) {
            build_draped_cape_mesh(&mesh, &ir, gl);
        } else if (gl->kind == GARMENT_PLEATED_SKIRT) {
            build_pleated_skirt_mesh(&mesh, &ir, gl);
        } else {
            char lname[32]; snprintf(lname, sizeof(lname), "Layer%u_Garment", gl->layer_idx);
            build_wrap_layer_mesh(&mesh, &ir, lname, gl,
                                  gl->base_offset_q, gl->thickness_q,
                                  gl->color_hex, 0.42f, 0.04f, 0);
            if (gl->has_gold_trim) {
                char tname[32]; snprintf(tname, sizeof(tname), "Layer%u_GoldTrim", gl->layer_idx);
                build_wrap_layer_mesh(&mesh, &ir, tname, gl,
                                      gl->base_offset_q + (QLEN_ONE_MM * 8) / 10,
                                      gl->thickness_q + (QLEN_ONE_MM * 4) / 10,
                                      gl->trim_color_hex, 0.22f, 0.88f, 1);
                if (gl->kind == GARMENT_SWEETHEART_BODICE && !ir_has_lower_garment(&ir)) {
                    char hname[32]; snprintf(hname, sizeof(hname), "Layer%u_HemGoldTrim", gl->layer_idx);
                    build_wrap_layer_mesh(&mesh, &ir, hname, gl,
                                          gl->base_offset_q + (QLEN_ONE_MM * 8) / 10,
                                          gl->thickness_q + (QLEN_ONE_MM * 4) / 10,
                                          gl->trim_color_hex, 0.22f, 0.88f, 2);
                }
            }
            if (gl->has_cutout) {
                build_cutout_bezel_mesh(&mesh, &ir, gl);
            }
        }
        if (gl->has_brooch) {
            const float H = qlen_to_f32(ir.height_q);
            float b_u = 0.0f, b_t = 0.355f;
            if (gl->brooch_anchor == 1)      { b_u = 0.50f; b_t = 0.68f; } // chest.sternum
            else if (gl->brooch_anchor == 2) { b_u = 0.73f; b_t = 0.30f; } // waist.hip_l
            float b_off = qlen_to_f32(gl->base_offset_q) + ((gl->brooch_anchor == 0) ? 0.005f : 0.008f);
            Vec3 wb, wn; eval_torso(&ir, mesh.obj_prof, b_u, b_t, b_off, &wb, &wn);
            if (gl->brooch_anchor == 0 && gl->kind == GARMENT_SPLIT_SWALLOWTAIL) {
                float root_z = swallowtail_back_envelope_z(&ir, mesh.obj_prof, H, wb.y) - 0.003f;
                if (wb.z > root_z) wb.z = root_z;
            } else if (mesh.obj_prof && mesh.obj_prof->active && gl->brooch_anchor == 0) {
                float min_bz = obj_torso_back_z(mesh.obj_prof, wb.y) - 0.012f;
                if (wb.z > min_bz) wb.z = min_bz;
            }
            Vec3 up = v3(0.0f, 1.0f, 0.0f);
            Vec3 tangent = v3_norm(v3_cross(up, wn));
            Vec3 bitang  = v3_norm(v3_cross(wn, tangent));
            char fnm[32], gnm[32];
            snprintf(fnm, sizeof(fnm), "Layer%u_VisionFrame", gl->layer_idx);
            snprintf(gnm, sizeof(gnm), "Layer%u_VisionGem", gl->layer_idx);
            // 8-segment octagonal faceted gold frame
            CelSubMesh* frm = begin_submesh(&mesh, fnm, 0xF4C465u, 0.18f, 0.94f);
            float fr = H * 0.025f, fd = H * 0.0065f;
            Vec3 fc = v3_add(wb, v3_scale(wn, fd));
            uint32_t c0 = push_vert(&mesh, frm, fc, wn, 0.5f, 0.5f);
            for (int k = 0; k <= 8; k++) {
                float a = (float)k / 8.0f * 2.0f * (float)M_PI;
                float ca = cosf(a), sa = sinf(a);
                Vec3 vp = v3_add(wb, v3_add(v3_scale(tangent, ca * fr), v3_add(v3_scale(bitang, sa * fr), v3_scale(wn, fd * 0.35f))));
                Vec3 vn = v3_norm(v3_add(wn, v3_add(v3_scale(tangent, ca * 0.35f), v3_scale(bitang, sa * 0.35f))));
                push_vert(&mesh, frm, vp, vn, 0.5f + 0.5f * ca, 0.5f + 0.5f * sa);
            }
            for (int k = 0; k < 8; k++) push_tri(&mesh, frm, c0, c0 + 1 + k, c0 + 2 + k);

            // 8-segment faceted luminous gem
            CelSubMesh* gem = begin_submesh(&mesh, gnm, gl->brooch_gem_hex, 0.06f, 0.18f);
            float gr = H * 0.0155f;
            Vec3 gc = v3_add(wb, v3_scale(wn, fd * 1.48f));
            uint32_t g0 = push_vert(&mesh, gem, gc, wn, 0.5f, 0.5f);
            for (int k = 0; k <= 8; k++) {
                float a = (float)k / 8.0f * 2.0f * (float)M_PI;
                float ca = cosf(a), sa = sinf(a);
                Vec3 vp = v3_add(wb, v3_add(v3_scale(tangent, ca * gr), v3_add(v3_scale(bitang, sa * gr), v3_scale(wn, fd * 0.90f))));
                Vec3 vn = v3_norm(v3_add(wn, v3_add(v3_scale(tangent, ca * 0.30f), v3_scale(bitang, sa * 0.30f))));
                push_vert(&mesh, gem, vp, vn, 0.5f + 0.5f * ca, 0.5f + 0.5f * sa);
            }
            for (int k = 0; k < 8; k++) push_tri(&mesh, gem, g0, g0 + 1 + k, g0 + 2 + k);
        }
    }
    double t_garments = bench_now_ms();

    double t_qa0 = bench_now_ms();
    if (strict_qa && !cel_audit_strict_qa(&mesh, use_avx2, layer_mode)) {
        fprintf(stderr, "[CEL-ERR] --strict-qa failed: aborting export.\n");
        free(file_buf);
        return 2;
    }
    double t_qa = bench_now_ms();

    double uv_pack_ms = 0.0;
    if (!write_glb_binary(&mesh, &ir, ir.char_name, out_file, layer_mode, use_avx2, &uv_pack_ms)) {
        fprintf(stderr, "[CEL-ERR] Failed writing '%s'\n", out_file);
        free(file_buf);
        return 1;
    }
    double t_end = bench_now_ms();

    if (ir_hash) {
        FILE* rf = fopen(out_file, "rb");
        if (rf) {
            fseek(rf, 0, SEEK_END);
            long rsz = ftell(rf);
            if (rsz > 0) {
                fseek(rf, 0, SEEK_SET);
                uint8_t* rbuf = (uint8_t*)malloc((size_t)rsz);
                if (rbuf) {
                    size_t rrd = fread(rbuf, 1, (size_t)rsz, rf);
                    uint8_t oh[32]; char ohex[65];
                    blake3_256(rbuf, rrd, oh);
                    bytes_to_hex(oh, 32, ohex);
                    printf("[CEL-OUT-HASH] out_blake3=%s | bytes=%zu\n", ohex, rrd);
                    free(rbuf);
                }
            }
            fclose(rf);
        }
    }

    printf("[CELESTIA v2.1 OK] Compiled \"%s\" -> %s\n", ir.char_name, out_file);
    printf("  Sub-meshes      : %u\n", mesh.submesh_count);
    printf("  Humanoid Joints : %d (52 VRM humanBones + 4 twist + 8 SpringBones)\n", NUM_JOINTS);
    printf("  Total Vertices  : %u\n", mesh.total_verts);
    printf("  Total Triangles : %u\n", mesh.total_indices / 3);
    if (bench) {
        printf("[CEL-BENCH] backend=%s | parse=%.2fms | base=%.2fms | hair_face_limb=%.2fms | garments=%.2fms | qa=%.2fms | uv_pack=%.2fms | export=%.2fms | total=%.2fms\n",
               active_backend,
               t_parse - t_start,
               t_base - t_parse,
               t_hair_limb - t_base,
               t_garments - t_hair_limb,
               strict_qa ? (t_qa - t_qa0) : 0.0,
               uv_pack_ms,
               (t_end - t_qa) - uv_pack_ms,
               t_end - t_start);
    }
    free(file_buf);
    return 0;
}
