// ============================================================================
// CELESTIA COMPILER (celc) - M1..M4 UNIFIED (C23 Zero-Dependency Core)
// Parser .cel + QLength64/QUnit16 + Full T-Pose Anime Body + StrandField Hair
// + Geodesic Garments/Sleeves/Boots + Humanoid Skinning + Binary glTF 2.0 (.glb)
// ============================================================================

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
            if (fd <= 100000000LL) { fn = fn * 10 + (s[i] - '0'); fd *= 10; }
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
// 2. SEMANTIC INTERMEDIATE REPRESENTATION (SemaCharacterIR)
// ----------------------------------------------------------------------------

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
    QLength64   cutout_size_q;
    bool        has_brooch;
    uint32_t    brooch_gem_hex;
} SemaGarmentLayer;

typedef struct {
    char             char_name[64];
    QLength64        height_q;
    QUnit16          bust_scale;
    QUnit16          leg_ratio;

    PaletteEntry     palette[16];
    uint32_t         palette_count;

    // Face (v1.2 AAA)
    uint32_t         iris_color_hex;
    uint32_t         pupil_color_hex;
    uint32_t         lash_color_hex;
    bool             eyes_sharp;
    bool             has_fang;

    // Hair (StrandField v1.1)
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

    // Limb wear (M4 + v1.1)
    bool             has_sleeves;
    uint32_t         sleeves_color_hex;
    bool             has_boots;
    uint32_t         boots_color_hex;
    float            boots_height_norm;
    bool             has_stockings;
    uint32_t         stockings_color_hex;
} SemaCharacterIR;

static void sema_init_defaults(SemaCharacterIR* ir) {
    memset(ir, 0, sizeof(*ir));
    snprintf(ir->char_name, sizeof(ir->char_name), "Celestia_Character");
    ir->height_q              = (QLength64)(1.62 * (double)QLEN_ONE_M);
    ir->bust_scale            = (QUnit16)(0.70 * 65535.0);
    ir->leg_ratio             = (QUnit16)(0.54 * 65535.0);
    ir->iris_color_hex        = 0x2E8B57u;
    ir->pupil_color_hex       = 0x141622u;
    ir->lash_color_hex        = 0x1C1820u;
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

static uint32_t parse_material_color(Parser* p, const SemaCharacterIR* ir, uint32_t fallback, uint32_t* out_lining) {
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
            }
            else if (t_eq(mk, "outline")) (void)parse_color_val(p, ir);
            else lex_next(p);
            if (p->cur.kind == TOK_COMMA) lex_next(p);
        }
        p_expect(p, TOK_RPAREN, "Expected ')'.");
    }
    return col;
}

static bool compile_cel_to_sema(const char* src, SemaCharacterIR* ir, char* err_out, size_t err_cap) {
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
                                    if (t_eq(gk, "bottom") || t_eq(gk, "top")) ir->iris_color_hex = col;
                                    if (p.cur.kind == TOK_COMMA) lex_next(&p);
                                }
                                p_expect(&p, TOK_RPAREN, "Expected ')'.");
                            }
                        } else if (t_eq(ek, "pupil")) {
                            ir->pupil_color_hex = parse_material_color(&p, ir, ir->pupil_color_hex, NULL);
                        } else if (t_eq(ek, "eyelashes")) {
                            ir->lash_color_hex = parse_material_color(&p, ir, ir->lash_color_hex, NULL);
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
                        if (t_eq(mk, "fang")) ir->has_fang = true;
                        lex_next(&p);
                        if (p.cur.kind == TOK_LPAREN) skip_parens(&p);
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}' closing mouth.");
                } else {
                    p_expect(&p, TOK_COLON, "Expected ':'.");
                    if (t_eq(fk, "iris_primary")) ir->iris_color_hex = parse_color_val(&p, ir);
                    else if (t_eq(fk, "eye_shape")) {
                        ir->eyes_sharp = t_eq(p.cur, "sharp_upturned") || t_eq(p.cur, "narrow_fierce");
                        lex_next(&p);
                    } else if (p.cur.kind == TOK_LBRACKET) {
                        int bd = 0;
                        do {
                            if (p.cur.kind == TOK_LBRACKET) bd++;
                            else if (p.cur.kind == TOK_RBRACKET) bd--;
                            lex_next(&p);
                        } while (bd > 0 && p.cur.kind != TOK_EOF);
                        if (p.cur.kind == TOK_LPAREN) skip_parens(&p);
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
                    gl->layer_idx     = (uint8_t)lidx;
                    gl->kind          = GARMENT_SWEETHEART_BODICE;
                    gl->color_hex     = 0xFAF3E8u;
                    gl->base_offset_q = acc_offset;
                    gl->thickness_q   = (QLEN_ONE_MM * 14) / 10;
                    gl->tail_count    = 2;
                    gl->pleats        = 18;
                    gl->flare         = (QUnit16)(0.55 * 65535.0);
                    gl->target_y_norm = 0.285f;

                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token lk = p.cur; lex_next(&p);
                        if (t_eq(lk, "ornament_at")) {
                            skip_parens(&p);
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
                            gl->cutout_size_q = QLEN_ONE_CM * 5;
                            lex_next(&p); // diamond | teardrop | keyhole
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
                                gl->color_hex = parse_material_color(&p, ir, gl->color_hex, &gl->lining_color_hex);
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
                        if (t_eq(sk, "material")) ir->sleeves_color_hex = parse_material_color(&p, ir, ir->sleeves_color_hex, NULL);
                        else { lex_next(&p); if (p.cur.kind == TOK_LPAREN) skip_parens(&p); }
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else if (t_eq(p.cur, "legwear")) {
                    ir->has_stockings = true;
                    lex_next(&p);
                    if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) break;
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token lk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(lk, "material")) ir->stockings_color_hex = parse_material_color(&p, ir, ir->stockings_color_hex, NULL);
                        else { lex_next(&p); if (p.cur.kind == TOK_LPAREN) skip_parens(&p); }
                    }
                    p_expect(&p, TOK_RBRACE, "Expected '}'.");
                } else if (t_eq(p.cur, "footwear")) {
                    ir->has_boots = true;
                    lex_next(&p);
                    if (!p_expect(&p, TOK_LBRACE, "Expected '{'.")) break;
                    while (!p.err && p.cur.kind != TOK_RBRACE && p.cur.kind != TOK_EOF) {
                        Token fk = p.cur; lex_next(&p); p_expect(&p, TOK_COLON, "Expected ':'.");
                        if (t_eq(fk, "material")) ir->boots_color_hex = parse_material_color(&p, ir, ir->boots_color_hex, NULL);
                        else { lex_next(&p); if (p.cur.kind == TOK_LPAREN) skip_parens(&p); }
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
    J_HIPS = 0, J_SPINE, J_CHEST, J_NECK, J_HEAD,
    J_UARM_L, J_LARM_L, J_HAND_L,
    J_UARM_R, J_LARM_R, J_HAND_R,
    J_ULEG_L, J_LLEG_L, J_FOOT_L,
    J_ULEG_R, J_LLEG_R, J_FOOT_R,
    // Secondary SpringBone chains (Desafío 14)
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

static void build_humanoid_skeleton(float H, JointDef joints[NUM_JOINTS]) {
    joints[J_HIPS]   = (JointDef){ "Hips",         -1,       v3(0.0f,       H * 0.52f, 0.0f) };
    joints[J_SPINE]  = (JointDef){ "Spine",        J_HIPS,   v3(0.0f,       H * 0.62f, 0.0f) };
    joints[J_CHEST]  = (JointDef){ "Chest",        J_SPINE,  v3(0.0f,       H * 0.74f, 0.0f) };
    joints[J_NECK]   = (JointDef){ "Neck",         J_CHEST,  v3(0.0f,       H * 0.83f, 0.0f) };
    joints[J_HEAD]   = (JointDef){ "Head",         J_NECK,   v3(0.0f,       H * 0.87f, 0.0f) };

    joints[J_UARM_L] = (JointDef){ "UpperArm_L",   J_CHEST,  v3( H * 0.095f, H * 0.80f, 0.0f) };
    joints[J_LARM_L] = (JointDef){ "LowerArm_L",   J_UARM_L, v3( H * 0.245f, H * 0.80f, 0.0f) };
    joints[J_HAND_L] = (JointDef){ "Hand_L",       J_LARM_L, v3( H * 0.390f, H * 0.794f, 0.0f) };
    joints[J_UARM_R] = (JointDef){ "UpperArm_R",   J_CHEST,  v3(-H * 0.095f, H * 0.80f, 0.0f) };
    joints[J_LARM_R] = (JointDef){ "LowerArm_R",   J_UARM_R, v3(-H * 0.245f, H * 0.80f, 0.0f) };
    joints[J_HAND_R] = (JointDef){ "Hand_R",       J_LARM_R, v3(-H * 0.390f, H * 0.794f, 0.0f) };

    joints[J_ULEG_L] = (JointDef){ "UpperLeg_L",   J_HIPS,   v3( H * 0.056f, H * 0.49f, 0.0f) };
    joints[J_LLEG_L] = (JointDef){ "LowerLeg_L",   J_ULEG_L, v3( H * 0.056f, H * 0.26f, 0.0f) };
    joints[J_FOOT_L] = (JointDef){ "Foot_L",       J_LLEG_L, v3( H * 0.056f, H * 0.045f, 0.0f) };

    joints[J_ULEG_R] = (JointDef){ "UpperLeg_R",   J_HIPS,   v3(-H * 0.056f, H * 0.49f, 0.0f) };
    joints[J_LLEG_R] = (JointDef){ "LowerLeg_R",   J_ULEG_R, v3(-H * 0.056f, H * 0.26f, 0.0f) };
    joints[J_FOOT_R] = (JointDef){ "Foot_R",       J_LLEG_R, v3(-H * 0.056f, H * 0.045f, 0.0f) };

    // Secondary SpringBone chains
    joints[J_HAIR_B1] = (JointDef){ "J_Sec_HairBack_1", J_HEAD,    v3( 0.0f,       H * 0.84f, -H * 0.075f) };
    joints[J_HAIR_B2] = (JointDef){ "J_Sec_HairBack_2", J_HAIR_B1, v3( 0.0f,       H * 0.68f, -H * 0.090f) };
    joints[J_HAIR_L1] = (JointDef){ "J_Sec_HairL_1",    J_HEAD,    v3( H * 0.085f, H * 0.84f, -H * 0.030f) };
    joints[J_HAIR_L2] = (JointDef){ "J_Sec_HairL_2",    J_HAIR_L1, v3( H * 0.115f, H * 0.64f, -H * 0.040f) };
    joints[J_HAIR_R1] = (JointDef){ "J_Sec_HairR_1",    J_HEAD,    v3(-H * 0.085f, H * 0.84f, -H * 0.030f) };
    joints[J_HAIR_R2] = (JointDef){ "J_Sec_HairR_2",    J_HAIR_R1, v3(-H * 0.115f, H * 0.64f, -H * 0.040f) };
    joints[J_TAIL_1]  = (JointDef){ "J_Sec_BackTail_1", J_HIPS,    v3( 0.0f,       H * 0.48f, -H * 0.095f) };
    joints[J_TAIL_2]  = (JointDef){ "J_Sec_BackTail_2", J_TAIL_1,  v3( 0.0f,       H * 0.28f, -H * 0.130f) };
}

#define MAX_SUBMESHES    32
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
    return s;
}

static void auto_skin_vertex(float H, Vec3 p, uint16_t out_j[4], float out_w[4]) {
    out_j[0] = out_j[1] = out_j[2] = out_j[3] = 0;
    out_w[0] = 1.0f; out_w[1] = out_w[2] = out_w[3] = 0.0f;

    float yn = p.y / fmaxf(H, 0.1f);
    float ax = fabsf(p.x) / fmaxf(H, 0.1f);

    if (yn >= 0.855f) {
        out_j[0] = J_HEAD;
    } else if (yn >= 0.82f && ax < 0.07f) {
        out_j[0] = J_NECK;
    } else if (yn >= 0.72f && ax >= 0.095f) {
        bool left = (p.x >= 0.0f);
        if (ax >= 0.385f)      out_j[0] = left ? J_HAND_L : J_HAND_R;
        else if (ax >= 0.245f) out_j[0] = left ? J_LARM_L : J_LARM_R;
        else                   out_j[0] = left ? J_UARM_L : J_UARM_R;
    } else if (yn >= 0.68f) {
        out_j[0] = J_CHEST;
    } else if (yn >= 0.56f) {
        out_j[0] = J_SPINE;
    } else if (yn >= 0.48f) {
        out_j[0] = J_HIPS;
    } else {
        bool left = (p.x >= 0.0f);
        if (yn >= 0.26f)      out_j[0] = left ? J_ULEG_L : J_ULEG_R;
        else if (yn >= 0.06f) out_j[0] = left ? J_LLEG_L : J_LLEG_R;
        else                  out_j[0] = left ? J_FOOT_L : J_FOOT_R;
    }
}

static uint32_t push_vert(CelMeshSoA* m, CelSubMesh* s, Vec3 p, Vec3 n, float u, float v) {
    if (m->total_verts >= MAX_SOA_VERTS) return (s->vert_count > 0) ? (s->vert_count - 1) : 0;
    uint32_t gi = m->total_verts++;
    uint32_t li = s->vert_count++;
    m->pos_qx[gi] = (QLength64)((double)p.x * (double)QLEN_ONE_M);
    m->pos_qy[gi] = (QLength64)((double)p.y * (double)QLEN_ONE_M);
    m->pos_qz[gi] = (QLength64)((double)p.z * (double)QLEN_ONE_M);
    m->norm_x[gi] = n.x; m->norm_y[gi] = n.y; m->norm_z[gi] = n.z;
    m->uv_u[gi]   = u;   m->uv_v[gi]   = v;
    auto_skin_vertex(m->char_height_m, p, m->joints[gi], m->weights[gi]);

    // Desafío 10: NPR Vertex Colors (R=AO, G=ShadowThresh, B=OutlineWidth, A=SpecMask)
    float outline_w = 1.0f;
    if (strncmp(s->name, "Face_Eye", 8) == 0)       outline_w = 0.0f;
    else if (strcmp(s->name, "Head_AnimeFace") == 0) outline_w = 0.35f;
    float ao = 0.92f;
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

static inline float smoothstepf(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    t = (t < 0.0f) ? 0.0f : ((t > 1.0f) ? 1.0f : t);
    return t * t * (3.0f - 2.0f * t);
}

static inline float gaussf(float x, float mu, float sig) {
    float d = (x - mu) / sig;
    return expf(-0.5f * d * d);
}

// ----------------------------------------------------------------------------
// 5. ANATOMICAL SURFACES (TORSO, HEAD, ARMS, LEGS) + SDF PROXY
// ----------------------------------------------------------------------------

static void eval_torso(const SemaCharacterIR* ir, float u, float t, float off_m, Vec3* out_p, Vec3* out_n) {
    const float H = qlen_to_f32(ir->height_q);
    const float bust_k = qunit_to_f32(ir->bust_scale);
    const float y = H * (0.46f + t * 0.405f);
    const float th = (u - 0.5f) * 2.0f * (float)M_PI;
    const float sth = sinf(th), cth = cosf(th);

    float rx_hip   = 0.034f * H * gaussf(t, 0.16f, 0.16f);
    float rx_waist = 0.056f * H;
    float rx_rib   = 0.022f * H * smoothstepf(0.45f, 0.78f, t) * (1.0f - smoothstepf(0.84f, 0.96f, t));
    float rx_neck  = 0.024f * H;

    float rz_hip   = 0.024f * H * gaussf(t, 0.15f, 0.16f);
    float rz_waist = 0.042f * H;
    float rz_rib   = 0.016f * H * smoothstepf(0.45f, 0.76f, t) * (1.0f - smoothstepf(0.83f, 0.96f, t));
    float rz_neck  = 0.024f * H;

    float nb = smoothstepf(0.86f, 0.97f, t);
    float rx = (1.0f - nb) * (rx_waist + rx_hip + rx_rib) + nb * rx_neck;
    float rz = (1.0f - nb) * (rz_waist + rz_hip + rz_rib) + nb * rz_neck;

    float sp_z = H * (0.011f * gaussf(t, 0.45f, 0.16f) - 0.010f * gaussf(t, 0.14f, 0.14f));
    float front = fmaxf(0.0f, cth);
    float b_lobe = expf(-powf((fabsf(sth) - 0.42f) / 0.34f, 2.0f)) + 0.45f * expf(-powf(sth / 0.28f, 2.0f));
    float bust_z = H * (0.018f + 0.036f * bust_k) * gaussf(t, 0.69f, 0.085f) * front * b_lobe;

    float back = fmaxf(0.0f, -cth);
    float glute_z = H * 0.021f * gaussf(t, 0.15f, 0.11f) * back * expf(-powf((fabsf(sth) - 0.36f) / 0.36f, 2.0f));

    Vec3 n = v3_norm(v3(sth / fmaxf(rx, 0.001f), 0.11f * (0.55f - t), cth / fmaxf(rz, 0.001f)));
    Vec3 p = v3(rx * sth, y, sp_z + rz * cth + bust_z - glute_z);
    *out_p = v3_add(p, v3_scale(n, off_m));
    *out_n = n;
}

static void eval_anime_head(float H, float u_az, float v_el, float off_m, Vec3* out_p, Vec3* out_n) {
    Vec3 center = v3(0.0f, H * 0.928f, H * 0.006f);
    float phi = (v_el - 0.5f) * (float)M_PI;
    float th  = (u_az - 0.5f) * 2.0f * (float)M_PI;
    float cphi = cosf(phi), sphi = sinf(phi);
    float sth = sinf(th),   cth  = cosf(th);

    float rx = H * 0.064f, ry = H * 0.072f, rz = H * 0.062f;
    float lower = smoothstepf(0.0f, -0.85f, sphi);
    float front = fmaxf(0.0f, cth);
    float jaw_taper = 1.0f - 0.34f * lower * (0.4f + 0.6f * front);
    float chin_point = H * 0.008f * front * gaussf(sphi, -0.78f, 0.18f) * expf(-powf(sth / 0.25f, 2.0f));
    float occip_vol = H * 0.010f * fmaxf(0.0f, -cth) * gaussf(sphi, 0.12f, 0.42f);

    Vec3 local = v3(rx * jaw_taper * cphi * sth, ry * sphi,
                    rz * jaw_taper * cphi * cth + chin_point - occip_vol);
    Vec3 n = v3_norm(v3(cphi * sth, sphi * 0.92f, cphi * cth));
    *out_p = v3_add(center, v3_add(local, v3_scale(n, off_m)));
    *out_n = n;
}

static float sdf_upper_body_proxy(float H, Vec3 p, Vec3* out_grad) {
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

// M4: Full T-Pose Arms, Hands, Legs, Detached Puff Sleeves, and Heeled Boots
static void build_limbs_and_limbwear(CelMeshSoA* mesh, const SemaCharacterIR* ir, CelSubMesh* body_sub) {
    const float H = qlen_to_f32(ir->height_q);
    const uint32_t seg_u = 20, seg_v = 24;

    // --- 1. T-Pose Arms (C1 Deltoid Flare) + Articulated 5-Finger Anime Hands ---
    for (int side = -1; side <= 1; side += 2) {
        uint32_t base = body_sub->vert_count;
        float x0 = (float)side * H * 0.068f;
        float x1 = (float)side * H * 0.422f; // palm end
        for (uint32_t iv = 0; iv <= seg_v; iv++) {
            float t = (float)iv / (float)seg_v;
            float x = x0 + (x1 - x0) * t;
            // C1 smooth deltoid/shoulder-cap flare into torso ribcage
            float deltoid = H * 0.015f * expf(-powf(t / 0.14f, 2.0f));
            float r_arm = H * (0.030f * (1.0f - 0.38f * t)) + deltoid;
            float ry = (t > 0.85f) ? r_arm * 0.52f : r_arm;
            float rz = (t > 0.85f) ? r_arm * 1.18f : r_arm;
            float y_c = H * 0.80f - H * 0.008f * t;

            for (uint32_t iu = 0; iu <= seg_u; iu++) {
                float u = (float)iu / (float)seg_u;
                float th = u * 2.0f * (float)M_PI;
                Vec3 n = v3_norm(v3(-(float)side * 0.15f * expf(-t * 10.0f), sinf(th), cosf(th)));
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

        // 5 Stylized Anime Fingers (Thumb + Index, Middle, Ring, Pinky)
        static const float f_z[5]   = {  0.015f,  0.012f,  0.003f, -0.006f, -0.014f };
        static const float f_len[5] = {  0.026f,  0.036f,  0.040f,  0.035f,  0.027f };
        static const float f_rad[5] = {  0.0046f, 0.0038f, 0.0039f, 0.0036f, 0.0032f };
        const uint32_t fu = 8, fv = 5;
        for (int fi = 0; fi < 5; fi++) {
            uint32_t fbase = body_sub->vert_count;
            float sx = (fi == 0) ? ((float)side * H * 0.398f) : x1;
            float sy = H * (0.792f - ((fi == 0) ? 0.005f : 0.0f));
            float sz = H * f_z[fi];
            for (uint32_t iv = 0; iv <= fv; iv++) {
                float s = (float)iv / (float)fv;
                float r = H * f_rad[fi] * (1.0f - 0.45f * s);
                float px = sx + (float)side * H * f_len[fi] * s * ((fi == 0) ? 0.75f : 1.0f);
                float py = sy - H * ((fi == 0) ? 0.012f : 0.003f) * s;
                float pz = sz + H * ((fi == 0) ? 0.016f : 0.0f) * s;
                for (uint32_t iu = 0; iu <= fu; iu++) {
                    float u = (float)iu / (float)fu;
                    float th = u * 2.0f * (float)M_PI;
                    Vec3 n = v3_norm(v3(0.0f, sinf(th), cosf(th)));
                    push_vert(mesh, body_sub, v3(px, py + r * sinf(th), pz + r * cosf(th)), n, u, s);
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

    // --- 2. Anime Legs + Feet (Left & Right, contiguous in Body_AnimeSkin) ---
    for (int side = -1; side <= 1; side += 2) {
        uint32_t base = body_sub->vert_count;
        float x_hip = (float)side * H * 0.046f;
        for (uint32_t iv = 0; iv <= 30; iv++) {
            float t = (float)iv / 30.0f;
            float y = H * (0.01f + t * 0.48f);
            float r_thigh = H * 0.028f * smoothstepf(0.42f, 1.0f, t);
            float r_calf  = H * 0.012f * gaussf(t, 0.34f, 0.15f);
            float r_ankle = H * 0.017f;
            float squeeze = ir->has_stockings ? (-0.0009f * gaussf(t, 0.78f, 0.025f) + 0.0006f * gaussf(t, 0.825f, 0.03f)) : 0.0f;
            float r = r_ankle + r_thigh + r_calf + squeeze;
            float z_foot = (t < 0.08f) ? H * 0.042f * (1.0f - t / 0.08f) : 0.0f;

            for (uint32_t iu = 0; iu <= seg_u; iu++) {
                float u = (float)iu / (float)seg_u;
                float th = u * 2.0f * (float)M_PI;
                Vec3 n = v3_norm(v3(sinf(th), 0.0f, cosf(th)));
                float z_scale = (t < 0.08f && cosf(th) > 0.0f) ? (r + z_foot) : r;
                Vec3 p = v3(x_hip + r * sinf(th), y, z_scale * cosf(th));
                push_vert(mesh, body_sub, p, n, u, t);
            }
        }
        for (uint32_t iv = 0; iv < 30; iv++) {
            for (uint32_t iu = 0; iu < seg_u; iu++) {
                uint32_t a = base + iv * (seg_u + 1) + iu;
                push_quad(mesh, body_sub, a, a + seg_u + 1, a + seg_u + 2, a + 1);
            }
        }
    }

    // --- 3. Detached Puff Sleeves (mid_bicep -> wrist with wrist flare) ---
    if (ir->has_sleeves) {
        CelSubMesh* slv = begin_submesh(mesh, "Sleeves_DetachedPuff", ir->sleeves_color_hex, 0.38f, 0.05f);
        for (int side = -1; side <= 1; side += 2) {
            uint32_t base = slv->vert_count;
            float x0 = (float)side * H * 0.175f;
            float x1 = (float)side * H * 0.395f;
            for (uint32_t iv = 0; iv <= 18; iv++) {
                float t = (float)iv / 18.0f;
                float x = x0 + (x1 - x0) * t;
                float puff = H * (0.024f + 0.012f * sinf(t * (float)M_PI) + 0.020f * powf(t, 2.5f));
                float y_c = H * 0.798f - H * 0.005f * t;
                for (uint32_t iu = 0; iu <= seg_u; iu++) {
                    float u = (float)iu / (float)seg_u;
                    float th = u * 2.0f * (float)M_PI;
                    Vec3 n = v3_norm(v3(0.0f, sinf(th), cosf(th)));
                    Vec3 p = v3(x, y_c + puff * sinf(th), puff * cosf(th));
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
        }
    }

    // --- 4. Heeled Boots (mid_calf) ---
    if (ir->has_boots) {
        CelSubMesh* boot = begin_submesh(mesh, "Footwear_HeeledBoots", ir->boots_color_hex, 0.45f, 0.08f);
        for (int side = -1; side <= 1; side += 2) {
            uint32_t base = boot->vert_count;
            float x_hip = (float)side * H * 0.046f;
            for (uint32_t iv = 0; iv <= 18; iv++) {
                float t = (float)iv / 18.0f;
                float t_leg = t * ir->boots_height_norm;
                float y = H * (0.005f + t_leg * 0.48f);
                float r = H * (0.021f + 0.013f * gaussf(t_leg, 0.34f, 0.15f) + 0.003f * t);
                float z_toe = (t < 0.18f) ? H * 0.048f * (1.0f - t / 0.18f) : 0.0f;
                for (uint32_t iu = 0; iu <= seg_u; iu++) {
                    float u = (float)iu / (float)seg_u;
                    float th = u * 2.0f * (float)M_PI;
                    Vec3 n = v3_norm(v3(sinf(th), 0.0f, cosf(th)));
                    float zs = (cosf(th) > 0.0f) ? (r + z_toe) : r;
                    Vec3 p = v3(x_hip + r * sinf(th), y, zs * cosf(th));
                    push_vert(mesh, boot, p, n, u, t);
                }
            }
            for (uint32_t iv = 0; iv < 18; iv++) {
                for (uint32_t iu = 0; iu < seg_u; iu++) {
                    uint32_t a = base + iv * (seg_u + 1) + iu;
                    push_quad(mesh, boot, a, a + seg_u + 1, a + seg_u + 2, a + 1);
                }
            }
        }
    }

    // --- 5. Thigh-High Stockings (v1.1) ---
    if (ir->has_stockings) {
        CelSubMesh* stk = begin_submesh(mesh, "Legwear_Stockings", ir->stockings_color_hex, 0.55f, 0.02f);
        for (int side = -1; side <= 1; side += 2) {
            uint32_t base = stk->vert_count;
            float x_hip = (float)side * H * 0.046f;
            for (uint32_t iv = 0; iv <= 22; iv++) {
                float t = 0.06f + ((float)iv / 22.0f) * 0.72f;
                float y = H * (0.01f + t * 0.48f);
                float r = H * (0.0185f + 0.0285f * smoothstepf(0.42f, 1.0f, t) + 0.0125f * gaussf(t, 0.34f, 0.15f));
                for (uint32_t iu = 0; iu <= seg_u; iu++) {
                    float u = (float)iu / (float)seg_u;
                    float th = u * 2.0f * (float)M_PI;
                    Vec3 n = v3_norm(v3(sinf(th), 0.0f, cosf(th)));
                    push_vert(mesh, stk, v3(x_hip + r * sinf(th), y, r * cosf(th)), n, u, (float)iv / 22.0f);
                }
            }
            for (uint32_t iv = 0; iv < 22; iv++)
                for (uint32_t iu = 0; iu < seg_u; iu++) {
                    uint32_t a = base + iv * (seg_u + 1) + iu;
                    push_quad(mesh, stk, a, a + seg_u + 1, a + seg_u + 2, a + 1);
                }
        }
    }
}

// ----------------------------------------------------------------------------
// 6. STRANDFIELD HAIR KERNEL + GEODESIC GARMENTS + SWALLOWTAILS
// ----------------------------------------------------------------------------

static void emit_anime_diamond_strand(
    CelMeshSoA* mesh, CelSubMesh* sub,
    const Vec3* pts, const Vec3* outward_hints, uint32_t steps,
    float width_base, float thick_base, float root_pinch, float tip_power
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

        float root_k = root_pinch + (1.0f - root_pinch) * smoothstepf(0.0f, 0.18f, s);
        float tip_k  = fmaxf(0.06f, powf(fmaxf(0.0f, 1.0f - powf(s, 1.35f)), tip_power));
        float w = width_base * root_k * tip_k;
        float h = thick_base * root_k * tip_k;

        for (int k = 0; k < 6; k++) {
            Vec3 vp = v3_add(pts[i], v3_add(v3_scale(B, prof_x[k] * w), v3_scale(N, prof_z[k] * h)));
            Vec3 vn = v3_norm(v3_add(v3_scale(B, prof_x[k] * 0.85f), v3_scale(N, prof_z[k] * 1.15f)));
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

static void build_head_and_hair_system(CelMeshSoA* mesh, const SemaCharacterIR* ir) {
    const float H = qlen_to_f32(ir->height_q);

    CelSubMesh* head_sub = begin_submesh(mesh, "Head_AnimeFace", 0xFFE7D6u, 0.62f, 0.0f);
    const uint32_t hu = 48, hv = 32;
    for (uint32_t iv = 0; iv <= hv; iv++) {
        float v = 0.02f + 0.96f * ((float)iv / (float)hv);
        for (uint32_t iu = 0; iu <= hu; iu++) {
            float u = (float)iu / (float)hu;
            Vec3 p, n; eval_anime_head(H, u, v, 0.0f, &p, &n);
            push_vert(mesh, head_sub, p, n, u, v);
        }
    }
    for (uint32_t iv = 0; iv < hv; iv++)
        for (uint32_t iu = 0; iu < hu; iu++) {
            uint32_t a = iv * (hu + 1) + iu;
            push_quad(mesh, head_sub, a, a + hu + 1, a + hu + 2, a + 1);
        }

    CelSubMesh* hair_sub = begin_submesh(mesh, "Hair_StrandField", ir->hair_color_hex, 0.42f, 0.05f);
    float cap_thick = H * (0.008f + 0.016f * qunit_to_f32(ir->cap_volume));
    const uint32_t cu = 44, cv = 22;
    uint32_t cap_base = hair_sub->vert_count;
    for (uint32_t iv = 0; iv <= cv; iv++) {
        float v_raw = (float)iv / (float)cv;
        for (uint32_t iu = 0; iu <= cu; iu++) {
            float u = (float)iu / (float)cu;
            float th = (u - 0.5f) * 2.0f * (float)M_PI;
            float v_min = 0.38f + 0.24f * fmaxf(0.0f, cosf(th)) - 0.16f * fmaxf(0.0f, -cosf(th));
            float v = v_min + v_raw * (0.98f - v_min);
            float shell = cap_thick * sinf(v_raw * (float)M_PI * 0.85f + 0.15f);
            Vec3 p, n; eval_anime_head(H, u, v, shell, &p, &n);
            push_vert(mesh, hair_sub, p, n, u, v_raw);
        }
    }
    for (uint32_t iv = 0; iv < cv; iv++)
        for (uint32_t iu = 0; iu < cu; iu++) {
            uint32_t a = cap_base + iv * (cu + 1) + iu;
            push_quad(mesh, hair_sub, a, a + cu + 1, a + cu + 2, a + 1);
        }

    if (ir->has_fringe) {
        uint32_t count = (ir->fringe_strands < 3) ? 3 : ((ir->fringe_strands > 11) ? 11 : ir->fringe_strands);
        Vec3 pts[14], hints[14];
        for (uint32_t s_idx = 0; s_idx < count; s_idx++) {
            float f = (count == 1) ? 0.0f : ((float)s_idx / (float)(count - 1)) * 2.0f - 1.0f;
            float arch_len = 1.0f - 0.18f * (1.0f - fabsf(f));
            Vec3 root_p, root_n;
            eval_anime_head(H, 0.5f + f * 0.095f, 0.78f, cap_thick * 0.85f, &root_p, &root_n);
            float y_end = H * ir->fringe_end_y_norm - H * 0.014f * fabsf(f);
            for (uint32_t i = 0; i < 14; i++) {
                float t = (float)i / 13.0f;
                Vec3 p = v3(root_p.x * (1.0f + 0.12f * t) - f * H * 0.005f * t * t,
                            root_p.y - (root_p.y - y_end) * t * arch_len,
                            root_p.z + H * 0.014f * sinf(t * 1.3f) + H * 0.016f * sinf(t * (float)M_PI));
                Vec3 grad; float d = sdf_upper_body_proxy(H, p, &grad);
                if (d < H * 0.004f) p = v3_add(p, v3_scale(grad, H * 0.004f - d));
                pts[i] = p; hints[i] = v3_norm(v3(f * 0.35f, 0.15f, 1.0f));
            }
            emit_anime_diamond_strand(mesh, hair_sub, pts, hints, 14, H * 0.013f, H * 0.0055f, 0.55f, 0.85f);
        }
    }

    if (ir->has_sidelocks) {
        Vec3 pts[18], hints[18];
        for (int side = -1; side <= 1; side += 2) {
            Vec3 root_p, root_n;
            eval_anime_head(H, 0.5f + (float)side * 0.155f, 0.66f, cap_thick * 0.8f, &root_p, &root_n);
            float y_target = H * ir->sidelock_end_y_norm;
            for (uint32_t i = 0; i < 18; i++) {
                float t = (float)i / 17.0f;
                float s_wave = H * 0.008f * sinf(t * 2.0f * (float)M_PI);
                Vec3 p = v3(root_p.x + (float)side * (H * 0.010f * sinf(t * 1.8f) + s_wave * 0.4f),
                            root_p.y - (root_p.y - y_target) * t, root_p.z + H * 0.018f * t);
                Vec3 grad; float d = sdf_upper_body_proxy(H, p, &grad);
                if (d < H * 0.005f) p = v3_add(p, v3_scale(grad, H * 0.005f - d));
                pts[i] = p; hints[i] = v3_norm(v3((float)side * 0.85f, 0.0f, 0.52f));
            }
            emit_anime_diamond_strand(mesh, hair_sub, pts, hints, 18, H * 0.016f, H * 0.007f, 0.65f, 0.78f);
        }
    }

    // 7. Ahoge (Signature Top Strand)
    if (ir->has_ahoge) {
        Vec3 pts[12], hints[12];
        Vec3 crown_p, crown_n;
        eval_anime_head(H, 0.5f, 0.96f, cap_thick * 0.9f, &crown_p, &crown_n);
        float ah = fminf(fmaxf(qlen_to_f32(ir->ahoge_height_q), H * 0.02f), H * 0.14f);
        for (uint32_t i = 0; i < 12; i++) {
            float t = (float)i / 11.0f;
            pts[i] = v3(crown_p.x + ah * 0.55f * sinf(t * (float)M_PI * 1.1f),
                        crown_p.y + ah * sinf(t * (float)M_PI * 0.78f),
                        crown_p.z - ah * 0.25f * t);
            hints[i] = v3(0.0f, 0.4f, 0.9f);
        }
        emit_anime_diamond_strand(mesh, hair_sub, pts, hints, 12, H * 0.008f, H * 0.004f, 0.7f, 0.9f);
    }

    // 8. Back Mass Hairstyles (twin_tails / flowing_layered / high_ponytail / bob_cut)
    if (ir->back_mass_style != BACKMASS_NONE) {
        const uint32_t steps = 20;
        Vec3 pts[20], hints[20];
        if (ir->back_mass_style == BACKMASS_TWIN_TAILS) {
            for (int side = -1; side <= 1; side += 2) {
                Vec3 root_p, root_n;
                eval_anime_head(H, 0.5f + (float)side * 0.28f, 0.62f, cap_thick * 0.95f, &root_p, &root_n);
                float y_end = H * ir->back_mass_end_y_norm;
                for (uint32_t i = 0; i < steps; i++) {
                    float s = (float)i / (float)(steps - 1);
                    Vec3 p = v3(root_p.x + (float)side * H * (0.045f * sinf(s * 2.2f) + 0.055f * s),
                                root_p.y + H * 0.025f * sinf(s * (float)M_PI * 0.4f) - (root_p.y - y_end) * s,
                                root_p.z - H * 0.032f * sinf(s * 1.5f));
                    Vec3 grad; float d = sdf_upper_body_proxy(H, p, &grad);
                    if (d < H * 0.015f) p = v3_add(p, v3_scale(grad, H * 0.015f - d));
                    pts[i] = p;
                    hints[i] = v3_norm(v3((float)side * 0.6f, 0.0f, -0.8f));
                }
                emit_anime_diamond_strand(mesh, hair_sub, pts, hints, steps, H * 0.034f, H * 0.020f, 0.45f, 0.72f);
            }
        } else {
            uint32_t strands = (ir->back_mass_style == BACKMASS_HIGH_PONYTAIL) ? 3 : 7;
            float y_end = (ir->back_mass_style == BACKMASS_BOB_CUT) ? (H * 0.83f) : (H * ir->back_mass_end_y_norm);
            for (uint32_t k = 0; k < strands; k++) {
                float f = (strands == 1) ? 0.0f : ((float)k / (float)(strands - 1)) * 2.0f - 1.0f;
                Vec3 root_p, root_n;
                float u_r = (ir->back_mass_style == BACKMASS_HIGH_PONYTAIL) ? (0.0f + f * 0.03f) : (f * 0.22f);
                if (u_r < 0.0f) u_r += 1.0f;
                float v_r = (ir->back_mass_style == BACKMASS_HIGH_PONYTAIL) ? 0.68f : 0.42f;
                eval_anime_head(H, u_r, v_r, cap_thick * 0.9f, &root_p, &root_n);
                for (uint32_t i = 0; i < steps; i++) {
                    float s = (float)i / (float)(steps - 1);
                    Vec3 p = v3(root_p.x + f * H * 0.035f * s,
                                root_p.y - (root_p.y - y_end) * s,
                                root_p.z - H * 0.030f * sinf(s * 1.6f) - H * 0.015f * s);
                    Vec3 grad; float d = sdf_upper_body_proxy(H, p, &grad);
                    if (d < H * 0.012f) p = v3_add(p, v3_scale(grad, H * 0.012f - d));
                    pts[i] = p;
                    hints[i] = v3_norm(v3(f * 0.35f, 0.0f, -1.0f));
                }
                emit_anime_diamond_strand(mesh, hair_sub, pts, hints, steps, H * 0.022f, H * 0.011f, 0.65f, 0.78f);
            }
        }
    }


    if (ir->has_braid) {
        Vec3 spine[36], sp_N[36], sp_B[36];
        Vec3 occ_p, occ_n;
        eval_anime_head(H, 0.0f, 0.36f, cap_thick * 0.9f, &occ_p, &occ_n);
        float y_end = H * ir->braid_end_y_norm;
        for (uint32_t i = 0; i < 36; i++) {
            float s = (float)i / 35.0f;
            Vec3 p = v3(0.0f, occ_p.y - (occ_p.y - y_end) * s,
                        occ_p.z - H * 0.026f * sinf(s * (float)M_PI * 0.85f) - H * 0.012f * s);
            Vec3 grad; float d = sdf_upper_body_proxy(H, p, &grad);
            if (d < H * 0.018f) p = v3_add(p, v3_scale(grad, H * 0.018f - d));
            spine[i] = p;
        }
        for (uint32_t i = 0; i < 36; i++) {
            Vec3 T = (i + 1 < 36) ? v3_norm(v3_sub(spine[i + 1], spine[i])) : v3(0.0f, -1.0f, 0.0f);
            sp_B[i] = v3(1.0f, 0.0f, 0.0f);
            sp_N[i] = v3_norm(v3_cross(sp_B[i], T));
        }
        Vec3 sub_pts[36], sub_hints[36];
        const float cycles = 5.5f * 2.0f * (float)M_PI;
        for (int m = 0; m < 3; m++) {
            float phase = ((float)m * 2.0f * (float)M_PI) / 3.0f;
            for (uint32_t i = 0; i < 36; i++) {
                float s = (float)i / 35.0f;
                float taper = 1.0f - 0.55f * s;
                float ox = H * 0.016f * taper * sinf(cycles * s + phase);
                float oz = H * 0.007f * taper * cosf(2.0f * (cycles * s + phase));
                sub_pts[i] = v3_add(spine[i], v3_add(v3_scale(sp_B[i], ox), v3_scale(sp_N[i], oz)));
                sub_hints[i] = v3_norm(v3_add(sp_N[i], v3_scale(sp_B[i], ox * 18.0f)));
            }
            emit_anime_diamond_strand(mesh, hair_sub, sub_pts, sub_hints, 36, H * 0.014f, H * 0.009f, 0.85f, 0.55f);
        }
        if (ir->has_ribbon) {
            CelSubMesh* rib = begin_submesh(mesh, "Hair_RibbonBow", ir->ribbon_color_hex, 0.45f, 0.05f);
            Vec3 anchor = v3_add(spine[3], v3(0.0f, 0.0f, -H * 0.012f));
            Vec3 wing_pts[10], wing_h[10];
            for (int side = -1; side <= 1; side += 2) {
                for (uint32_t i = 0; i < 10; i++) {
                    float s = (float)i / 9.0f;
                    wing_pts[i] = v3(anchor.x + (float)side * H * 0.055f * sinf(s * (float)M_PI * 0.85f),
                                     anchor.y + H * 0.016f * sinf(s * (float)M_PI) - H * 0.012f * s,
                                     anchor.z - H * 0.008f * sinf(s * (float)M_PI));
                    wing_h[i] = v3(0.0f, 0.2f, -1.0f);
                }
                emit_anime_diamond_strand(mesh, rib, wing_pts, wing_h, 10, H * 0.018f, H * 0.004f, 0.35f, 0.35f);
                for (uint32_t i = 0; i < 10; i++) {
                    float s = (float)i / 9.0f;
                    wing_pts[i] = v3(anchor.x + (float)side * H * (0.010f + 0.032f * s),
                                     anchor.y - H * 0.14f * s,
                                     anchor.z - H * (0.010f + 0.016f * sinf(s * 2.2f)));
                    wing_h[i] = v3((float)side * 0.25f, 0.0f, -1.0f);
                }
                emit_anime_diamond_strand(mesh, rib, wing_pts, wing_h, 10, H * 0.014f, H * 0.0025f, 0.6f, 0.4f);
            }
        }
    }

    // 6. Desafío 06: Full 3D Anime Face (contiguous sub-meshes: Sclera, Iris, Pupil, Highlight, Lashes, Brows, Mouth)
    {
        const uint32_t segs = 14;
        float ew = H * 0.0138f, eh = H * (ir->eyes_sharp ? 0.0108f : 0.0132f);

        // 6a. Sclera
        CelSubMesh* scl = begin_submesh(mesh, "Face_EyeSclera", 0xFFFFFFu, 0.15f, 0.0f);
        for (int side = -1; side <= 1; side += 2) {
            Vec3 ep, en; eval_anime_head(H, 0.5f + (float)side * 0.055f, 0.47f, H * 0.0022f, &ep, &en);
            float slant = ir->eyes_sharp ? ((float)side * 0.0020f * H) : 0.0f;
            uint32_t sc = push_vert(mesh, scl, ep, en, 0.5f, 0.5f);
            for (uint32_t i = 0; i <= segs; i++) {
                float a = (float)i / (float)segs * 2.0f * (float)M_PI;
                Vec3 p = v3_add(ep, v3(ew * cosf(a), eh * sinf(a) + slant * cosf(a), -H * 0.0012f * cosf(a) * cosf(a)));
                push_vert(mesh, scl, p, en, 0.5f + 0.5f * cosf(a), 0.5f + 0.5f * sinf(a));
            }
            for (uint32_t i = 0; i < segs; i++) push_tri(mesh, scl, sc, sc + 1 + i, sc + 2 + i);
        }

        // 6b. Concave Iris
        CelSubMesh* irs = begin_submesh(mesh, "Face_EyeIris", ir->iris_color_hex, 0.10f, 0.05f);
        for (int side = -1; side <= 1; side += 2) {
            Vec3 ep, en; eval_anime_head(H, 0.5f + (float)side * 0.055f, 0.47f, H * 0.0022f, &ep, &en);
            Vec3 ip_c = v3_add(ep, v3_scale(en, H * 0.0006f));
            Vec3 ip_r = v3_add(ep, v3_scale(en, H * 0.0012f));
            float iw = ew * 0.62f, ih = eh * 0.78f;
            uint32_t ic = push_vert(mesh, irs, ip_c, en, 0.5f, 0.5f);
            for (uint32_t i = 0; i <= segs; i++) {
                float a = (float)i / (float)segs * 2.0f * (float)M_PI;
                push_vert(mesh, irs, v3_add(ip_r, v3(iw * cosf(a), ih * sinf(a), 0.0f)), en, 0.5f, 0.5f);
            }
            for (uint32_t i = 0; i < segs; i++) push_tri(mesh, irs, ic, ic + 1 + i, ic + 2 + i);
        }

        // 6c. Dark Pupil
        CelSubMesh* pup = begin_submesh(mesh, "Face_EyePupil", ir->pupil_color_hex, 0.08f, 0.0f);
        for (int side = -1; side <= 1; side += 2) {
            Vec3 ep, en; eval_anime_head(H, 0.5f + (float)side * 0.055f, 0.47f, H * 0.0022f, &ep, &en);
            Vec3 pp = v3_add(ep, v3_scale(en, H * 0.0016f));
            float pw = ew * 0.28f, ph = eh * 0.36f;
            uint32_t pc = push_vert(mesh, pup, pp, en, 0.5f, 0.5f);
            for (uint32_t i = 0; i <= 10; i++) {
                float a = (float)i / 10.0f * 2.0f * (float)M_PI;
                push_vert(mesh, pup, v3_add(pp, v3(pw * cosf(a), ph * sinf(a), 0.0f)), en, 0.5f, 0.5f);
            }
            for (uint32_t i = 0; i < 10; i++) push_tri(mesh, pup, pc, pc + 1 + i, pc + 2 + i);
        }

        // 6d. Dual White Specular Catchlights (primary upper-left + secondary lower-right)
        CelSubMesh* hlt = begin_submesh(mesh, "Face_EyeHighlight", 0xFFFFFFu, 0.05f, 0.0f);
        for (int side = -1; side <= 1; side += 2) {
            Vec3 ep, en; eval_anime_head(H, 0.5f + (float)side * 0.055f, 0.47f, H * 0.0022f, &ep, &en);
            Vec3 hp = v3_add(ep, v3(-ew * 0.22f, eh * 0.28f, H * 0.0022f));
            float hr = ew * 0.16f;
            uint32_t hc = push_vert(mesh, hlt, hp, en, 0.5f, 0.5f);
            for (uint32_t i = 0; i <= 8; i++) {
                float a = (float)i / 8.0f * 2.0f * (float)M_PI;
                push_vert(mesh, hlt, v3_add(hp, v3(hr * cosf(a), hr * sinf(a), 0.0f)), en, 0.5f, 0.5f);
            }
            for (uint32_t i = 0; i < 8; i++) push_tri(mesh, hlt, hc, hc + 1 + i, hc + 2 + i);

            // Secondary catchlight (lower-right sparkle)
            Vec3 hp2 = v3_add(ep, v3(ew * 0.20f, -eh * 0.26f, H * 0.0022f));
            float hr2 = ew * 0.08f;
            uint32_t hc2 = push_vert(mesh, hlt, hp2, en, 0.5f, 0.5f);
            for (uint32_t i = 0; i <= 8; i++) {
                float a = (float)i / 8.0f * 2.0f * (float)M_PI;
                push_vert(mesh, hlt, v3_add(hp2, v3(hr2 * cosf(a), hr2 * sinf(a), 0.0f)), en, 0.5f, 0.5f);
            }
            for (uint32_t i = 0; i < 8; i++) push_tri(mesh, hlt, hc2, hc2 + 1 + i, hc2 + 2 + i);
        }

        // 6e. 3D Thick Upper Eyelashes
        CelSubMesh* lash = begin_submesh(mesh, "Face_Eyelashes", ir->lash_color_hex, 0.35f, 0.0f);
        for (int side = -1; side <= 1; side += 2) {
            Vec3 ep, en; eval_anime_head(H, 0.5f + (float)side * 0.055f, 0.47f, H * 0.0022f, &ep, &en);
            float slant = ir->eyes_sharp ? ((float)side * 0.0020f * H) : 0.0f;
            uint32_t lb = lash->vert_count;
            for (uint32_t i = 0; i <= 8; i++) {
                float t = (float)i / 8.0f;
                float a = (float)M_PI * (0.12f + 0.76f * t);
                float lx = (float)side * (ew * 1.12f) * (-cosf(a));
                float ly = eh * 0.96f * sinf(a) + slant * (-cosf(a));
                float thick = H * (0.0022f + 0.0020f * t);
                push_vert(mesh, lash, v3_add(ep, v3(lx, ly, H * 0.0022f)), en, t, 0.0f);
                push_vert(mesh, lash, v3_add(ep, v3(lx, ly + thick, H * 0.0026f)), en, t, 1.0f);
            }
            for (uint32_t i = 0; i < 8; i++) {
                uint32_t a = lb + i * 2;
                push_quad(mesh, lash, a, a + 1, a + 3, a + 2);
            }
        }

        // 6f. Floating Anime Eyebrows
        CelSubMesh* brow = begin_submesh(mesh, "Face_Eyebrows", ir->hair_shadow_hex, 0.45f, 0.0f);
        for (int side = -1; side <= 1; side += 2) {
            Vec3 bp, bn; eval_anime_head(H, 0.5f + (float)side * 0.056f, 0.56f, H * 0.0036f, &bp, &bn);
            float slant = ir->eyes_sharp ? ((float)side * 0.0020f * H) : 0.0f;
            uint32_t bb = brow->vert_count;
            for (uint32_t i = 0; i <= 6; i++) {
                float t = (float)i / 6.0f;
                float bx = (float)side * ((t - 0.5f) * ew * 2.0f);
                float by = H * 0.0028f * sinf(t * (float)M_PI) + slant * (t - 0.5f);
                float bt = H * (0.0018f * (1.0f - 0.35f * t));
                push_vert(mesh, brow, v3_add(bp, v3(bx, by, 0.0f)), bn, t, 0.0f);
                push_vert(mesh, brow, v3_add(bp, v3(bx, by + bt, 0.0f)), bn, t, 1.0f);
            }
            for (uint32_t i = 0; i < 6; i++) {
                uint32_t a = bb + i * 2;
                push_quad(mesh, brow, a, a + 1, a + 3, a + 2);
            }
        }

        // 6g. Stylized Anime Mouth
        CelSubMesh* mth = begin_submesh(mesh, "Face_Mouth", 0xD97878u, 0.40f, 0.0f);
        Vec3 mp, mn; eval_anime_head(H, 0.5f, 0.28f, H * 0.0024f, &mp, &mn);
        uint32_t mb = mth->vert_count;
        for (uint32_t i = 0; i <= 8; i++) {
            float t = (float)i / 8.0f;
            float u_m = (t - 0.5f) * 2.0f;
            float mx = u_m * H * 0.0110f;
            float my = H * 0.0018f * u_m * u_m;
            float mt = H * (0.0016f * (1.0f - 0.4f * fabsf(u_m)));
            push_vert(mesh, mth, v3_add(mp, v3(mx, my - mt, 0.0f)), mn, t, 0.0f);
            push_vert(mesh, mth, v3_add(mp, v3(mx, my + mt, 0.0f)), mn, t, 1.0f);
        }
        for (uint32_t i = 0; i < 8; i++) {
            uint32_t a = mb + i * 2;
            push_quad(mesh, mth, a, a + 1, a + 3, a + 2);
        }
    }

}

static void eval_wrap_seams(GarmentKind kind, float u, float* t_bot, float* t_top) {
    float th = (u - 0.5f) * 2.0f * (float)M_PI;
    float cth = cosf(th), sth = sinf(th);
    float front = fmaxf(0.0f, cth);

    if (kind == GARMENT_ASYMMETRIC_VEST) {
        *t_bot = 0.50f + 0.065f * sth + 0.045f * expf(-powf(sth / 0.25f, 2.0f)) * front;
        *t_top = 0.81f - 0.035f * front;
    } else if (kind == GARMENT_PLEATED_SKIRT) {
        *t_bot = 0.02f; *t_top = 0.44f;
    } else if (kind == GARMENT_FITTED_SHORTS) {
        *t_bot = 0.04f; *t_top = 0.42f;
    } else {
        float dip = -0.075f * expf(-powf(sth / 0.22f, 2.0f))
                    + 0.045f * expf(-powf((fabsf(sth) - 0.45f) / 0.28f, 2.0f));
        *t_top = 0.72f + front * (0.05f + dip) - 0.04f * fmaxf(0.0f, -cth);
        *t_bot = 0.43f - 0.055f * powf(front, 3.0f);
    }
}

static void build_wrap_layer_mesh(
    CelMeshSoA* mesh, const SemaCharacterIR* ir,
    const char* name, const SemaGarmentLayer* gl,
    QLength64 off_q, QLength64 thick_q,
    uint32_t hex_col, float rough, float metal, bool is_top_trim
) {
    CelSubMesh* sub = begin_submesh(mesh, name, hex_col, rough, metal);
    const uint32_t cu = 68, rv = is_top_trim ? 5 : 26, st = cu + 1;
    float o_in = qlen_to_f32(off_q), o_out = qlen_to_f32(off_q + thick_q);

    for (int pass = 0; pass < 2; pass++) {
        uint32_t base = sub->vert_count;
        float off = (pass == 0) ? o_out : o_in;
        float n_sign = (pass == 0) ? 1.0f : -1.0f;
        for (uint32_t iv = 0; iv <= rv; iv++) {
            float v = (float)iv / (float)rv;
            for (uint32_t iu = 0; iu <= cu; iu++) {
                float u = (float)iu / (float)cu;
                float tb, tt; eval_wrap_seams(gl->kind, u, &tb, &tt);
                if (is_top_trim) { tb = tt - 0.015f; tt = tt + 0.007f; }
                float t = (1.0f - v) * tb + v * tt;
                Vec3 p, n; eval_torso(ir, u, t, off, &p, &n);
                if (gl->kind == GARMENT_PLEATED_SKIRT && !is_top_trim) {
                    float pleat = 0.012f * sinf(u * (float)gl->pleats * 2.0f * (float)M_PI) * (1.0f - v);
                    float flare = 0.085f * qunit_to_f32(gl->flare) * powf(1.0f - v, 1.3f);
                    p = v3_add(p, v3_scale(v3(n.x, 0.0f, n.z), pleat + flare));
                }
                push_vert(mesh, sub, p, v3_scale(n, n_sign), u, v);
            }
        }
        for (uint32_t iv = 0; iv < rv; iv++)
            for (uint32_t iu = 0; iu < cu; iu++) {
                if (gl->has_cutout && !is_top_trim) {
                    float uc = ((float)iu + 0.5f) / (float)cu;
                    float vc = ((float)iv + 0.5f) / (float)rv;
                    float ru = 0.045f, rv_d = 0.24f;
                    if (fabsf(uc - 0.5f) / ru + fabsf(vc - 0.58f) / rv_d < 1.0f) continue;
                }
                uint32_t a = base + iv * st + iu;
                if (pass == 0) push_quad(mesh, sub, a, a + st, a + st + 1, a + 1);
                else           push_quad(mesh, sub, a, a + 1, a + st + 1, a + st);
            }
    }
    for (int edge = 0; edge < 2; edge++) {
        uint32_t rbase = sub->vert_count;
        for (uint32_t iu = 0; iu <= cu; iu++) {
            float u = (float)iu / (float)cu;
            float tb, tt; eval_wrap_seams(gl->kind, u, &tb, &tt);
            if (is_top_trim) { tb = tt - 0.015f; tt = tt + 0.007f; }
            float t = (edge == 0) ? tt : tb;
            Vec3 po, pi, n;
            eval_torso(ir, u, t, o_out, &po, &n);
            eval_torso(ir, u, t, o_in,  &pi, &n);
            Vec3 rn = v3_norm(v3(0.15f * n.x, (edge == 0) ? 0.98f : -0.98f, 0.15f * n.z));
            push_vert(mesh, sub, po, rn, u, 1.0f);
            push_vert(mesh, sub, pi, rn, u, 0.0f);
        }
        for (uint32_t iu = 0; iu < cu; iu++) {
            uint32_t a = rbase + iu * 2;
            if (edge == 0) push_quad(mesh, sub, a, a + 1, a + 3, a + 2);
            else           push_quad(mesh, sub, a, a + 2, a + 3, a + 1);
        }
    }
}

static void build_cutout_bezel_mesh(CelMeshSoA* mesh, const SemaCharacterIR* ir, const SemaGarmentLayer* gl) {
    char bname[32]; snprintf(bname, sizeof(bname), "Layer%u_CutoutTrim", gl->layer_idx);
    uint32_t col = gl->has_gold_trim ? gl->trim_color_hex : 0xF4C465u;
    CelSubMesh* sub = begin_submesh(mesh, bname, col, 0.22f, 0.88f);
    float off = qlen_to_f32(gl->base_offset_q + gl->thickness_q) + 0.0008f;

    // 4-corner mitered diamond ring in (u, v) around sternum (0.5, 0.58)
    static const float du[4] = {  0.0f,  1.0f,  0.0f, -1.0f };
    static const float dv[4] = {  1.0f,  0.0f, -1.0f,  0.0f };
    float ru_in = 0.042f, rv_in = 0.22f;
    float ru_out = 0.052f, rv_out = 0.27f;

    uint32_t base = sub->vert_count;
    for (int k = 0; k < 4; k++) {
        float ui = 0.5f + du[k] * ru_in,  vi = 0.58f + dv[k] * rv_in;
        float uo = 0.5f + du[k] * ru_out, vo = 0.58f + dv[k] * rv_out;
        float tbi, tti, tbo, tto;
        eval_wrap_seams(gl->kind, ui, &tbi, &tti);
        eval_wrap_seams(gl->kind, uo, &tbo, &tto);
        Vec3 pi, ni, po, no;
        eval_torso(ir, ui, (1.0f - vi) * tbi + vi * tti, off, &pi, &ni);
        eval_torso(ir, uo, (1.0f - vo) * tbo + vo * tto, off, &po, &no);
        push_vert(mesh, sub, pi, ni, (float)k / 4.0f, 0.0f);
        push_vert(mesh, sub, po, no, (float)k / 4.0f, 1.0f);
    }
    for (int k = 0; k < 4; k++) {
        int kn = (k + 1) % 4;
        push_quad(mesh, sub, base + k * 2, base + k * 2 + 1, base + kn * 2 + 1, base + kn * 2);
    }
}

static void build_swallowtail_mesh(CelMeshSoA* mesh, const SemaCharacterIR* ir, const SemaGarmentLayer* gl) {
    char mname[32]; snprintf(mname, sizeof(mname), "Layer%u_Swallowtails", gl->layer_idx);
    CelSubMesh* sub = begin_submesh(mesh, mname, gl->color_hex, 0.38f, 0.05f);
    const float H = qlen_to_f32(ir->height_q);
    const float flare_k = qunit_to_f32(gl->flare);
    const uint32_t count = (gl->tail_count == 4) ? 4 : 2;
    Vec3 waist_back, waist_n;
    eval_torso(ir, 0.0f, 0.44f, qlen_to_f32(gl->base_offset_q) + 0.004f, &waist_back, &waist_n);
    float y_end = H * gl->target_y_norm, thick = 0.0022f;
    const uint32_t cols = 12, rows = 24, st = cols + 1;

    for (uint32_t idx = 0; idx < count; idx++) {
        float lane = ((float)idx / (float)(count - 1)) * 2.0f - 1.0f;
        float root_x = lane * H * 0.032f;
        for (int face = 0; face < 2; face++) {
            uint32_t base = sub->vert_count;
            float z_off = (face == 0) ? -thick : 0.0f;
            float nz_sign = (face == 0) ? -1.0f : 1.0f;
            for (uint32_t ir_v = 0; ir_v <= rows; ir_v++) {
                float s = (float)ir_v / (float)rows;
                float width = H * (0.026f + 0.048f * s * (0.5f + 0.5f * flare_k));
                for (uint32_t ic = 0; ic <= cols; ic++) {
                    float w = ((float)ic / (float)cols) * 2.0f - 1.0f;
                    float swallow_notch = H * 0.055f * (1.0f - fabsf(w)) * smoothstepf(0.65f, 1.0f, s);
                    float x = root_x + lane * H * (0.035f + 0.11f * flare_k) * powf(s, 1.15f) + w * width;
                    float y = waist_back.y - (waist_back.y - y_end) * s + swallow_notch;
                    float z = waist_back.z - H * 0.055f * sinf(s * 1.4f) - H * 0.035f * s
                              + H * 0.008f * cosf(w * 1.5f) * s + z_off;
                    Vec3 n = v3_norm(v3(lane * 0.18f * nz_sign, -0.15f * nz_sign, nz_sign));
                    push_vert(mesh, sub, v3(x, y, z), n, (w + 1.0f) * 0.5f, s);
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

static void build_draped_cape_mesh(CelMeshSoA* mesh, const SemaCharacterIR* ir, const SemaGarmentLayer* gl) {
    const float H = qlen_to_f32(ir->height_q);
    const uint32_t cols = 24, rows = 26, st = cols + 1;
    float y_top = H * 0.812f;
    float y_end = H * gl->target_y_norm;
    float x_min = (gl->cape_side == 1) ? -H * 0.015f : -H * 0.115f;
    float x_max = (gl->cape_side == -1) ? H * 0.015f :  H * 0.115f;

    for (int face = 0; face < 2; face++) {
        char mname[32];
        snprintf(mname, sizeof(mname), face == 0 ? "Layer%u_DrapedCape" : "Layer%u_CapeLining", gl->layer_idx);
        uint32_t col = (face == 0) ? gl->color_hex : (gl->lining_color_hex ? gl->lining_color_hex : 0x2A1832u);
        CelSubMesh* sub = begin_submesh(mesh, mname, col, 0.44f, 0.04f);
        uint32_t base = sub->vert_count;
        float z_off = (face == 0) ? -0.0022f : 0.0f;
        float nz_s  = (face == 0) ? -1.0f : 1.0f;
        for (uint32_t iv = 0; iv <= rows; iv++) {
            float s = (float)iv / (float)rows;
            float spread = 1.0f + 0.62f * powf(s, 1.15f);
            for (uint32_t ic = 0; ic <= cols; ic++) {
                float u = (float)ic / (float)cols;
                float x = ((1.0f - u) * x_min + u * x_max) * spread;
                // Gentle scalloped hem + organic drape over back/glute curve
                float hem_dip = H * 0.022f * sinf(u * (float)M_PI) * s;
                float y = y_top - (y_top - y_end) * s - hem_dip;
                float folds = H * 0.009f * sinf(u * 4.0f * (float)M_PI) * smoothstepf(0.15f, 1.0f, s);
                float back_arch = -H * (0.048f + 0.048f * smoothstepf(0.0f, 0.45f, s) + 0.032f * s);
                float z = back_arch + folds + z_off;
                Vec3 n = v3_norm(v3(0.20f * (u - 0.5f) * nz_s, -0.08f * nz_s, nz_s));
                push_vert(mesh, sub, v3(x, y, z), n, u, s);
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

// ----------------------------------------------------------------------------
// 7. BINARY glTF 2.0 (.glb) EXPORTER WITH HUMANOID SKIN + JOINTS_0 + WEIGHTS_0
// ----------------------------------------------------------------------------

static bool write_glb_binary(const CelMeshSoA* mesh, const char* path) {
    JointDef joints[NUM_JOINTS];
    build_humanoid_skeleton(mesh->char_height_m, joints);

    // Per submesh: POS(12) + NRM(12) + UV(8) + JOINTS_0(8) + WEIGHTS_0(16) + COLOR_0(8) = 64 bytes/vert + INDICES(4)
    size_t bin_sz = (size_t)NUM_JOINTS * 64u;
    for (uint32_t s = 0; s < mesh->submesh_count; s++) {
        bin_sz += (size_t)mesh->submeshes[s].vert_count * 64u + (size_t)mesh->submeshes[s].idx_count * 4u;
    }
    size_t bin_pad = (bin_sz + 3u) & ~3u;
    uint8_t* bin = (uint8_t*)calloc(1, bin_pad);
    char* json = (char*)malloc(262144);
    if (!bin || !json) { free(bin); free(json); return false; }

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

    size_t bvo[MAX_SUBMESHES * 7], bvl[MAX_SUBMESHES * 7];
    for (uint32_t s = 0; s < mesh->submesh_count; s++) {
        const CelSubMesh* sm = &mesh->submeshes[s];
        uint32_t v0 = sm->vert_offset, vc = sm->vert_count;

        // 0: POSITION
        bvo[s * 7 + 0] = cur; bvl[s * 7 + 0] = (size_t)vc * 12u;
        float* dp = (float*)(bin + cur);
        for (uint32_t i = 0; i < vc; i++) {
            dp[i * 3 + 0] = qlen_to_f32(mesh->pos_qx[v0 + i]);
            dp[i * 3 + 1] = qlen_to_f32(mesh->pos_qy[v0 + i]);
            dp[i * 3 + 2] = qlen_to_f32(mesh->pos_qz[v0 + i]);
        }
        cur += bvl[s * 7 + 0];

        // 1: NORMAL
        bvo[s * 7 + 1] = cur; bvl[s * 7 + 1] = (size_t)vc * 12u;
        float* dn = (float*)(bin + cur);
        for (uint32_t i = 0; i < vc; i++) {
            dn[i * 3 + 0] = mesh->norm_x[v0 + i];
            dn[i * 3 + 1] = mesh->norm_y[v0 + i];
            dn[i * 3 + 2] = mesh->norm_z[v0 + i];
        }
        cur += bvl[s * 7 + 1];

        // 2: TEXCOORD_0
        bvo[s * 7 + 2] = cur; bvl[s * 7 + 2] = (size_t)vc * 8u;
        float* du = (float*)(bin + cur);
        for (uint32_t i = 0; i < vc; i++) {
            du[i * 2 + 0] = mesh->uv_u[v0 + i];
            du[i * 2 + 1] = 1.0f - mesh->uv_v[v0 + i];
        }
        cur += bvl[s * 7 + 2];

        // 3: JOINTS_0 (UNSIGNED_SHORT VEC4)
        bvo[s * 7 + 3] = cur; bvl[s * 7 + 3] = (size_t)vc * 8u;
        memcpy(bin + cur, &mesh->joints[v0][0], bvl[s * 7 + 3]);
        cur += bvl[s * 7 + 3];

        // 4: WEIGHTS_0 (FLOAT VEC4)
        bvo[s * 7 + 4] = cur; bvl[s * 7 + 4] = (size_t)vc * 16u;
        memcpy(bin + cur, &mesh->weights[v0][0], bvl[s * 7 + 4]);
        cur += bvl[s * 7 + 4];

        // 5: COLOR_0 (UNSIGNED_SHORT VEC4 normalized: R=AO, G=Thresh, B=Outline, A=Spec)
        bvo[s * 7 + 5] = cur; bvl[s * 7 + 5] = (size_t)vc * 8u;
        memcpy(bin + cur, &mesh->vcol[v0][0], bvl[s * 7 + 5]);
        cur += bvl[s * 7 + 5];

        // 6: INDICES
        bvo[s * 7 + 6] = cur; bvl[s * 7 + 6] = (size_t)sm->idx_count * 4u;
        memcpy(bin + cur, &mesh->indices[sm->idx_offset], bvl[s * 7 + 6]);
        cur += bvl[s * 7 + 6];
    }

    size_t jl = 0;
    #define JP(...) jl += (size_t)snprintf(json + jl, 262144 - jl, __VA_ARGS__)

    size_t plen = strlen(path);
    bool is_vrm = (plen >= 4 && strcmp(path + plen - 4, ".vrm") == 0);

    JP("{\"asset\":{\"version\":\"2.0\",\"generator\":\"CelestiaDSL Compiler v1.1 (M1-M4 Rigged)\"},");
    if (is_vrm) {
        JP("\"extensionsUsed\":[\"VRMC_vrm\",\"VRMC_materials_mtoon\",\"VRMC_springBone\"],");
        JP("\"extensions\":{\"VRMC_vrm\":{\"specVersion\":\"1.0\",\"meta\":{"
           "\"name\":\"CelestiaCharacter\",\"version\":\"1.1\",\"authors\":[\"CelestiaDSL\"],"
           "\"licenseUrl\":\"https://vrm.dev/licenses/1.0/\"},\"humanoid\":{\"humanBones\":{"
           "\"hips\":{\"node\":1},\"spine\":{\"node\":2},\"chest\":{\"node\":3},"
           "\"neck\":{\"node\":4},\"head\":{\"node\":5},"
           "\"leftUpperArm\":{\"node\":6},\"leftLowerArm\":{\"node\":7},\"leftHand\":{\"node\":8},"
           "\"rightUpperArm\":{\"node\":9},\"rightLowerArm\":{\"node\":10},\"rightHand\":{\"node\":11},"
           "\"leftUpperLeg\":{\"node\":12},\"leftLowerLeg\":{\"node\":13},\"leftFoot\":{\"node\":14},"
           "\"rightUpperLeg\":{\"node\":15},\"rightLowerLeg\":{\"node\":16},\"rightFoot\":{\"node\":17}"
           "}},\"expressions\":{\"preset\":{"
           "\"happy\":{\"isBinary\":false,\"morphTargetBinds\":[]},"
           "\"blink\":{\"isBinary\":false,\"morphTargetBinds\":[]},"
           "\"aa\":{\"isBinary\":false,\"morphTargetBinds\":[]},"
           "\"ih\":{\"isBinary\":false,\"morphTargetBinds\":[]},"
           "\"ou\":{\"isBinary\":false,\"morphTargetBinds\":[]}"
           "}}},\"VRMC_springBone\":{\"specVersion\":\"1.0\",\"colliders\":["
           "{\"node\":5,\"shape\":{\"sphere\":{\"offset\":[0.0,0.06,0.0],\"radius\":0.11}}},"
           "{\"node\":3,\"shape\":{\"capsule\":{\"offset\":[0.0,0.0,0.0],\"radius\":0.11,\"tail\":[0.0,0.14,0.0]}}}"
           "],\"colliderGroups\":[{\"name\":\"BodyColliders\",\"colliders\":[0,1]}],\"springs\":["
           "{\"name\":\"HairBack\",\"joints\":[{\"node\":18,\"hitRadius\":0.03,\"stiffness\":0.8,\"dragForce\":0.35,\"gravityPower\":0.25},{\"node\":19,\"hitRadius\":0.025,\"stiffness\":0.6,\"dragForce\":0.35,\"gravityPower\":0.3}],\"colliderGroups\":[0]},"
           "{\"name\":\"HairLeft\",\"joints\":[{\"node\":20,\"hitRadius\":0.03,\"stiffness\":0.85,\"dragForce\":0.35,\"gravityPower\":0.25},{\"node\":21,\"hitRadius\":0.025,\"stiffness\":0.65,\"dragForce\":0.35,\"gravityPower\":0.3}],\"colliderGroups\":[0]},"
           "{\"name\":\"HairRight\",\"joints\":[{\"node\":22,\"hitRadius\":0.03,\"stiffness\":0.85,\"dragForce\":0.35,\"gravityPower\":0.25},{\"node\":23,\"hitRadius\":0.025,\"stiffness\":0.65,\"dragForce\":0.35,\"gravityPower\":0.3}],\"colliderGroups\":[0]},"
           "{\"name\":\"BackTail\",\"joints\":[{\"node\":24,\"hitRadius\":0.035,\"stiffness\":0.6,\"dragForce\":0.4,\"gravityPower\":0.35},{\"node\":25,\"hitRadius\":0.03,\"stiffness\":0.45,\"dragForce\":0.4,\"gravityPower\":0.4}],\"colliderGroups\":[0]}"
           "]}},");
    }
    JP("\"scene\":0,\"scenes\":[{\"name\":\"CelestiaScene\",\"nodes\":[0,1]}],");

    // Nodes: 0 = CharacterMesh (skinned), 1..15 = Humanoid Joints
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
    JP("],\"skins\":[{\"name\":\"HumanoidRig\",\"inverseBindMatrices\":0,\"skeleton\":1,\"joints\":[");
    for (int j = 0; j < NUM_JOINTS; j++) JP("%s%d", j ? "," : "", j + 1);
    JP("]}],\"materials\":[");

    for (uint32_t s = 0; s < mesh->submesh_count; s++) {
        float rgb[3]; hex_to_linear_rgb(mesh->submeshes[s].hex_color, rgb);
        // OKLab perceptual warm-shifted anime shade color (prevents muddy gray shadows)
        OKLab lab = hex_to_oklab(mesh->submeshes[s].hex_color);
        OKLab shade_lab = { fmaxf(lab.L * 0.74f, 0.08f), lab.a * 1.12f + 0.018f, lab.b * 0.92f - 0.008f };
        float shade[3]; oklab_to_linear_rgb(shade_lab, shade);
        JP("%s{\"name\":\"Mat_%s\",\"doubleSided\":true,"
           "\"pbrMetallicRoughness\":{\"baseColorFactor\":[%.5f,%.5f,%.5f,1.0],"
           "\"metallicFactor\":%.3f,\"roughnessFactor\":%.3f}",
           (s ? "," : ""), mesh->submeshes[s].name, rgb[0], rgb[1], rgb[2],
           mesh->submeshes[s].metallic, mesh->submeshes[s].roughness);
        if (is_vrm) {
            JP(",\"extensions\":{\"VRMC_materials_mtoon\":{\"specVersion\":\"1.0\","
               "\"shadeColorFactor\":[%.5f,%.5f,%.5f],\"shadingShiftFactor\":-0.15,"
               "\"shadingToonyFactor\":0.85,\"outlineWidthMode\":\"worldCoordinates\","
               "\"outlineWidthFactor\":0.002,\"outlineColorFactor\":[%.5f,%.5f,%.5f]}}",
               shade[0], shade[1], shade[2], shade[0] * 0.45f, shade[1] * 0.40f, shade[2] * 0.45f);
        }
        JP("}");
    }
    JP("],\"meshes\":[{\"name\":\"CelestiaCharacterMesh\",\"primitives\":[");
    for (uint32_t s = 0; s < mesh->submesh_count; s++) {
        uint32_t b = 1 + s * 7;
        JP("%s{\"attributes\":{\"POSITION\":%u,\"NORMAL\":%u,\"TEXCOORD_0\":%u,"
           "\"JOINTS_0\":%u,\"WEIGHTS_0\":%u,\"COLOR_0\":%u},\"indices\":%u,\"material\":%u,\"mode\":4}",
           (s ? "," : ""), b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, s);
    }
    JP("]}],\"buffers\":[{\"byteLength\":%zu}],\"bufferViews\":[", bin_pad);
    // BufferView 0 = IBM
    JP("{\"buffer\":0,\"byteOffset\":0,\"byteLength\":%zu}", (size_t)NUM_JOINTS * 64u);
    for (uint32_t s = 0; s < mesh->submesh_count; s++) {
        for (uint32_t k = 0; k < 7; k++) {
            uint32_t idx = s * 7 + k;
            JP(",{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":%u}",
               bvo[idx], bvl[idx], (k == 6) ? 34963u : 34962u);
        }
    }
    JP("],\"accessors\":[");
    // Accessor 0 = IBM (MAT4 FLOAT)
    JP("{\"bufferView\":0,\"componentType\":5126,\"count\":%d,\"type\":\"MAT4\"}", NUM_JOINTS);
    for (uint32_t s = 0; s < mesh->submesh_count; s++) {
        const CelSubMesh* sm = &mesh->submeshes[s];
        uint32_t b = 1 + s * 7;
        JP(",{\"bufferView\":%u,\"componentType\":5126,\"count\":%u,\"type\":\"VEC3\","
           "\"min\":[%.6f,%.6f,%.6f],\"max\":[%.6f,%.6f,%.6f]}",
           b, sm->vert_count,
           sm->min_pos[0], sm->min_pos[1], sm->min_pos[2],
           sm->max_pos[0], sm->max_pos[1], sm->max_pos[2]);
        JP(",{\"bufferView\":%u,\"componentType\":5126,\"count\":%u,\"type\":\"VEC3\"}", b + 1, sm->vert_count);
        JP(",{\"bufferView\":%u,\"componentType\":5126,\"count\":%u,\"type\":\"VEC2\"}", b + 2, sm->vert_count);
        JP(",{\"bufferView\":%u,\"componentType\":5123,\"count\":%u,\"type\":\"VEC4\"}", b + 3, sm->vert_count);
        JP(",{\"bufferView\":%u,\"componentType\":5126,\"count\":%u,\"type\":\"VEC4\"}", b + 4, sm->vert_count);
        JP(",{\"bufferView\":%u,\"componentType\":5123,\"normalized\":true,\"count\":%u,\"type\":\"VEC4\"}", b + 5, sm->vert_count);
        JP(",{\"bufferView\":%u,\"componentType\":5125,\"count\":%u,\"type\":\"SCALAR\"}", b + 6, sm->idx_count);
    }
    JP("]}");
    #undef JP

    size_t jpad = (jl + 3u) & ~3u;
    while (jl < jpad) json[jl++] = ' ';

    FILE* f = fopen(path, "wb");
    if (!f) { free(bin); free(json); return false; }

    uint32_t hdr[3]  = { 0x46546C67u, 2u, (uint32_t)(12u + 8u + jpad + 8u + bin_pad) };
    uint32_t jhdr[2] = { (uint32_t)jpad, 0x4E4F534Au };
    uint32_t bhdr[2] = { (uint32_t)bin_pad, 0x004E4942u };
    fwrite(hdr, 4, 3, f);
    fwrite(jhdr, 4, 2, f); fwrite(json, 1, jpad, f);
    fwrite(bhdr, 4, 2, f); fwrite(bin, 1, bin_pad, f);
    fclose(f);
    free(bin); free(json);
    return true;
}

// ----------------------------------------------------------------------------
// 8. DESAFÍO 01 (--emit-schemas) & DESAFÍO 11 (--bake-sdf 16-bit Face SDF)
// ----------------------------------------------------------------------------

static bool emit_dual_schemas(const char* out_dir) {
    static const char* ARCHETYPES[] = { "tall_female", "medium_female", "short_female", "tall_male", "medium_male" };
    static const char* GARMENTS[]   = { "wrap_bodice", "structured_vest", "pleated_skirt", "fitted_shorts", "split_swallowtail", "draped_cape" };
    static const char* MATERIALS[]  = { "silk", "leather_matte", "velvet", "gold_metallic", "silver_metallic", "sheer_tulle", "gem_emissive" };

    char gbnf_path[256], json_path[256];
    snprintf(gbnf_path, sizeof(gbnf_path), "%s/celestia_gen.gbnf", out_dir);
    snprintf(json_path, sizeof(json_path), "%s/celestia_gen.schema.json", out_dir);

    FILE* fg = fopen(gbnf_path, "wb");
    if (!fg) return false;
    fprintf(fg, "# Auto-generated by celc --emit-schemas (Single Source of Truth)\n");
    fprintf(fg, "archetype-id ::= ");
    for (size_t i = 0; i < 5; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", ARCHETYPES[i]);
    fprintf(fg, "\ngarment-id   ::= ");
    for (size_t i = 0; i < 6; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", GARMENTS[i]);
    fprintf(fg, "\nmat-preset   ::= ");
    for (size_t i = 0; i < 7; i++) fprintf(fg, "%s\"%s\"", i ? " | " : "", MATERIALS[i]);
    fprintf(fg, "\n");
    fclose(fg);

    FILE* fj = fopen(json_path, "wb");
    if (!fj) return false;
    fprintf(fj, "{\"$schema\":\"https://json-schema.org/draft/2020-12/schema\",\"title\":\"CelestiaDSL v1.1\",\"type\":\"object\",\"properties\":{");
    fprintf(fj, "\"archetype\":{\"enum\":[");
    for (size_t i = 0; i < 5; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", ARCHETYPES[i]);
    fprintf(fj, "]},\"garment\":{\"enum\":[");
    for (size_t i = 0; i < 6; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", GARMENTS[i]);
    fprintf(fj, "]},\"material\":{\"enum\":[");
    for (size_t i = 0; i < 7; i++) fprintf(fj, "%s\"%s\"", i ? "," : "", MATERIALS[i]);
    fprintf(fj, "]}}}\n");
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
        float v = 1.0f - ((float)py + 0.5f) / (float)size; // 0=chin, 1=forehead
        for (uint32_t px = 0; px < size; px++) {
            float u = ((float)px + 0.5f) / (float)size;
            // Canonical idealized anime face proxy (ellipsoid cheek + soft nose wedge + Rembrandt triangle)
            float nx_c = (u - 0.5f) * 2.0f;
            float ny_c = (v - 0.48f) * 2.0f;
            float nose_ridge = 0.22f * expf(-powf(nx_c / 0.14f, 2.0f)) * expf(-powf((ny_c + 0.05f) / 0.35f, 2.0f));
            float cheek_tri  = 0.18f * expf(-powf((fabsf(nx_c) - 0.34f) / 0.20f, 2.0f)) * expf(-powf((ny_c + 0.10f) / 0.22f, 2.0f));
            float brow_shade = 0.12f * smoothstepf(0.18f, 0.42f, ny_c);

            // Binary search over 128 horizontal sun azimuth angles theta in [0, pi]
            float lo = 0.0f, hi = (float)M_PI;
            for (int step = 0; step < 8; step++) {
                float mid = 0.5f * (lo + hi);
                float lx = sinf(mid), lz = cosf(mid);
                float nz = sqrtf(fmaxf(0.05f, 1.0f - 0.65f * nx_c * nx_c - 0.45f * ny_c * ny_c));
                float ndotl = (nx_c * 0.85f) * lx + (nz + nose_ridge + cheek_tri - brow_shade) * lz;
                if (ndotl > 0.08f) lo = mid; else hi = mid;
            }
            float thresh = fminf(fmaxf((0.5f * (lo + hi)) / (float)M_PI, 0.0f), 1.0f);
            uint16_t val = (uint16_t)(thresh * 65535.0f + 0.5f);
            // PGM 16-bit is big-endian
            row[px * 2 + 0] = (uint8_t)(val >> 8);
            row[px * 2 + 1] = (uint8_t)(val & 0xFFu);
        }
        fwrite(row, 1, (size_t)size * 2u, f);
    }
    free(row);
    fclose(f);
    return true;
}

// Native C23 Quantitative QA Judge (Desafío 03: --strict-qa)
static bool cel_audit_strict_qa(const CelMeshSoA* mesh) {
    uint32_t total_tris = mesh->total_indices / 3;
    uint32_t degen_tris = 0;
    float max_norm_err = 0.0f;
    float max_weight_err = 0.0f;
    float cranial_ratio = 0.0f;

    for (uint32_t s = 0; s < mesh->submesh_count; s++) {
        const CelSubMesh* sm = &mesh->submeshes[s];
        if (strcmp(sm->name, "Head_AnimeFace") == 0) {
            float hh = sm->max_pos[1] - sm->min_pos[1];
            float hd = sm->max_pos[2] - sm->min_pos[2];
            cranial_ratio = hd / fmaxf(hh, 1e-6f);
        }
        for (uint32_t i = 0; i < sm->vert_count; i++) {
            uint32_t gi = sm->vert_offset + i;
            float nx = mesh->norm_x[gi], ny = mesh->norm_y[gi], nz = mesh->norm_z[gi];
            float nerr = fabsf(sqrtf(nx*nx + ny*ny + nz*nz) - 1.0f);
            if (nerr > max_norm_err) max_norm_err = nerr;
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

    bool ok_degen  = (degen_tris == 0);
    bool ok_budget = (total_tris >= 35000u && total_tris <= 55000u);
    bool ok_norm   = (max_norm_err < 1e-3f);
    bool ok_weight = (max_weight_err <= 1e-6f);
    bool ok_cran   = (cranial_ratio >= 0.88f && cranial_ratio <= 0.96f);
    bool all_ok    = ok_degen && ok_budget && ok_norm && ok_weight && ok_cran;

    printf("[CEL-AUDIT C23] %s | tris=%u | degen=%u | norm_err=%.6f | weight_err=%.1e | cranial=%.3f\n",
           all_ok ? "PASS" : "FAIL", total_tris, degen_tris, max_norm_err, max_weight_err, cranial_ratio);
    return all_ok;
}

// Zero-Dependency C23 Wavefront OBJ Base Mesh Loader (auto-normalized to character height H)
static bool load_obj_base_mesh(CelMeshSoA* mesh, const char* obj_path, float target_h) {
    FILE* f = fopen(obj_path, "rb");
    if (!f) return false;
    Vec3* raw_v = (Vec3*)malloc(sizeof(Vec3) * 65536u);
    Vec3* raw_n = (Vec3*)calloc(65536u, sizeof(Vec3));
    uint32_t* raw_i = (uint32_t*)malloc(sizeof(uint32_t) * 262144u);
    if (!raw_v || !raw_n || !raw_i) { free(raw_v); free(raw_n); free(raw_i); fclose(f); return false; }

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
    if (vc == 0 || ic == 0) { free(raw_v); free(raw_n); free(raw_i); return false; }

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

    CelSubMesh* body = begin_submesh(mesh, "Body_AnimeSkin", 0xFFE7D6u, 0.62f, 0.0f);
    for (uint32_t i = 0; i < vc; i++) {
        push_vert(mesh, body, raw_v[i], v3_norm(raw_n[i]), 0.5f, raw_v[i].y / fmaxf(target_h, 0.1f));
    }
    for (uint32_t t = 0; t + 2 < ic; t += 3) {
        push_tri(mesh, body, raw_i[t], raw_i[t + 1], raw_i[t + 2]);
    }
    free(raw_v); free(raw_n); free(raw_i);
    return true;
}

// ----------------------------------------------------------------------------
// 9. CLI ENTRYPOINT
// ----------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: celc <input.cel> [-o <out.glb|out.vrm>] [--base-mesh <mesh.obj>] [--check] [--strict-qa] [--no-cull] | --emit-schemas <dir> | --bake-sdf <out.pgm>\n");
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
    const char* in_file = argv[1];
    const char* out_file = "out/character.glb";
    const char* base_mesh_obj = NULL;
    bool check_only = false;
    bool enable_cull = true;
    bool strict_qa = false;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_file = argv[++i];
        else if (strcmp(argv[i], "--base-mesh") == 0 && i + 1 < argc) base_mesh_obj = argv[++i];
        else if (strcmp(argv[i], "--check") == 0) check_only = true;
        else if (strcmp(argv[i], "--no-cull") == 0) enable_cull = false;
        else if (strcmp(argv[i], "--strict-qa") == 0) strict_qa = true;
    }

    FILE* f = fopen(in_file, "rb");
    if (!f) { fprintf(stderr, "[CEL-ERR] Cannot read '%s'\n", in_file); return 1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* file_buf = (char*)malloc((size_t)sz + 1);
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
        printf("[CELESTIA v1.1 CHECK OK] \"%s\" | height=%.2fm | layers=%u | palette=%u | back_motion=%s | hair_dE=%.3f\n",
               ir.char_name, qlen_to_f32(ir.height_q), ir.layer_count, ir.palette_count,
               has_back_motion ? "yes" : "no", dE);
        free(file_buf);
        return 0;
    }

    static CelMeshSoA mesh;
    memset(&mesh, 0, sizeof(mesh));
    mesh.char_height_m = qlen_to_f32(ir.height_q);

    // 1. Base Body (External Studio OBJ via --base-mesh, or Procedural T-Pose)
    if (base_mesh_obj) {
        if (!load_obj_base_mesh(&mesh, base_mesh_obj, mesh.char_height_m)) {
            fprintf(stderr, "[CEL-ERR] Failed loading base mesh '%s'\n", base_mesh_obj);
            free(file_buf);
            return 1;
        }
    } else {
        CelSubMesh* body_sub = begin_submesh(&mesh, "Body_AnimeSkin", 0xFFE7D6u, 0.65f, 0.0f);
        const uint32_t bu = 68, bv = 52;
        for (uint32_t iv = 0; iv <= bv; iv++) {
            float t = (float)iv / (float)bv;
            for (uint32_t iu = 0; iu <= bu; iu++) {
                float u = (float)iu / (float)bu;
                Vec3 p, n; eval_torso(&ir, u, t, 0.0f, &p, &n);
                push_vert(&mesh, body_sub, p, n, u, t);
            }
        }
        uint32_t culled_quads = 0;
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
                        eval_wrap_seams(gl->kind, uc, &tb, &tt);
                        if (tc > tb + 0.025f && tc < tt - 0.025f) { occluded = true; break; }
                    }
                    if (occluded) { culled_quads++; continue; }
                }
                uint32_t a = iv * (bu + 1) + iu;
                push_quad(&mesh, body_sub, a, a + bu + 1, a + bu + 2, a + 1);
            }
        (void)culled_quads;

        build_limbs_and_limbwear(&mesh, &ir, body_sub);

        // 2. Head, Anime Eyes & StrandField Hair
        build_head_and_hair_system(&mesh, &ir);
    }

    // 3. Layered Geodesic Garments + Gold Trims + Swallowtails + Draped Capes
    for (uint32_t i = 0; i < ir.layer_count; i++) {
        const SemaGarmentLayer* gl = &ir.layers[i];
        if (gl->kind == GARMENT_SPLIT_SWALLOWTAIL) {
            build_swallowtail_mesh(&mesh, &ir, gl);
        } else if (gl->kind == GARMENT_DRAPED_CAPE) {
            build_draped_cape_mesh(&mesh, &ir, gl);
        } else {
            char lname[32]; snprintf(lname, sizeof(lname), "Layer%u_Garment", gl->layer_idx);
            build_wrap_layer_mesh(&mesh, &ir, lname, gl,
                                  gl->base_offset_q, gl->thickness_q,
                                  gl->color_hex, 0.42f, 0.04f, false);
            if (gl->has_gold_trim) {
                char tname[32]; snprintf(tname, sizeof(tname), "Layer%u_GoldTrim", gl->layer_idx);
                build_wrap_layer_mesh(&mesh, &ir, tname, gl,
                                      gl->base_offset_q + (QLEN_ONE_MM * 8) / 10,
                                      gl->thickness_q + (QLEN_ONE_MM * 4) / 10,
                                      gl->trim_color_hex, 0.22f, 0.88f, true);
            }
            if (gl->has_cutout) {
                build_cutout_bezel_mesh(&mesh, &ir, gl);
            }
        }
        if (gl->has_brooch) {
            // 3D Rigid Metallic Rhombus Vision Frame + Emissive Gem at waist.back
            const float H = qlen_to_f32(ir.height_q);
            Vec3 wb, wn; eval_torso(&ir, 0.0f, 0.44f, qlen_to_f32(gl->base_offset_q) + 0.008f, &wb, &wn);
            char fnm[32], gnm[32];
            snprintf(fnm, sizeof(fnm), "Layer%u_VisionFrame", gl->layer_idx);
            snprintf(gnm, sizeof(gnm), "Layer%u_VisionGem", gl->layer_idx);
            CelSubMesh* frm = begin_submesh(&mesh, fnm, 0xF4C465u, 0.20f, 0.92f);
            float fr = H * 0.026f, fd = H * 0.006f;
            Vec3 fc = v3_add(wb, v3(0.0f, 0.0f, -fd));
            uint32_t c0 = push_vert(&mesh, frm, fc, v3(0,0,-1), 0.5f, 0.5f);
            static const float dx[4] = { 0, 1, 0, -1 }, dy[4] = { 1, 0, -1, 0 };
            for (int k = 0; k < 4; k++)
                push_vert(&mesh, frm, v3_add(wb, v3(dx[k]*fr, dy[k]*fr, -fd*0.4f)), v3_norm(v3(dx[k]*0.4f, dy[k]*0.4f, -1.0f)), 0.5f, 0.5f);
            for (int k = 0; k < 4; k++) push_tri(&mesh, frm, c0, c0 + 1 + k, c0 + 1 + ((k + 1) % 4));

            CelSubMesh* gem = begin_submesh(&mesh, gnm, gl->brooch_gem_hex, 0.08f, 0.15f);
            float gr = H * 0.016f;
            Vec3 gc = v3_add(wb, v3(0.0f, 0.0f, -fd * 1.45f));
            uint32_t g0 = push_vert(&mesh, gem, gc, v3(0,0,-1), 0.5f, 0.5f);
            for (int k = 0; k < 4; k++)
                push_vert(&mesh, gem, v3_add(wb, v3(dx[k]*gr, dy[k]*gr, -fd*0.95f)), v3_norm(v3(dx[k]*0.3f, dy[k]*0.3f, -1.0f)), 0.5f, 0.5f);
            for (int k = 0; k < 4; k++) push_tri(&mesh, gem, g0, g0 + 1 + k, g0 + 1 + ((k + 1) % 4));
        }
    }

    if (strict_qa && !cel_audit_strict_qa(&mesh)) {
        fprintf(stderr, "[CEL-ERR] --strict-qa failed: aborting export.\n");
        free(file_buf);
        return 2;
    }

    if (!write_glb_binary(&mesh, out_file)) {
        fprintf(stderr, "[CEL-ERR] Failed writing '%s'\n", out_file);
        free(file_buf);
        return 1;
    }

    printf("[CELESTIA v1.1 OK] Compiled \"%s\" -> %s\n", ir.char_name, out_file);
    printf("  Sub-meshes      : %u\n", mesh.submesh_count);
    printf("  Humanoid Joints : %d (SKIN + JOINTS_0 + WEIGHTS_0)\n", NUM_JOINTS);
    printf("  Total Vertices  : %u\n", mesh.total_verts);
    printf("  Total Triangles : %u\n", mesh.total_indices / 3);
    free(file_buf);
    return 0;
}
