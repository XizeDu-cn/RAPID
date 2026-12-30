/*
 * bam_extract.c
 * High-throughput C99 + zlib streaming BAM molecule-multiplicity extractor for RAPID.
 *
 * Streams aligned single-cell / spatial BAM records from stdin or file path, supporting both:
 *   - Cell Ranger BAMs (CB:Z / CR:Z, UB:Z / UR:Z, GX:Z / GN:Z)
 *   - STARsolo BAMs (--outSAMattributes GX CR UR or CB UB GX)
 * Resolves 16-bp droplet barcodes (with 1-mismatch whitelist correction) or 12-bp Drop-seq
 * barcodes, filters secondary/supplementary alignments and homopolymer UMIs, and emits sorted
 * (cell_id, gene_id, umi_int) keys and per-molecule read counts at >10M reads/sec.
 *
 * Compile: cc -O3 bam_extract.c -lz -o bam_extract_bin
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

static uint8_t BASE_LUT[256];

static void init_lut(void) {
    memset(BASE_LUT, 255, sizeof(BASE_LUT));
    BASE_LUT[(unsigned char)'A'] = 0;
    BASE_LUT[(unsigned char)'C'] = 1;
    BASE_LUT[(unsigned char)'G'] = 2;
    BASE_LUT[(unsigned char)'T'] = 3;
    BASE_LUT[(unsigned char)'a'] = 0;
    BASE_LUT[(unsigned char)'c'] = 1;
    BASE_LUT[(unsigned char)'g'] = 2;
    BASE_LUT[(unsigned char)'t'] = 3;
}

/* ---------------- Gene ID / Symbol Open-Addressed Hash Table ---------------- */
#define GENE_HT_SIZE (1 << 18)
#define GENE_HT_MASK (GENE_HT_SIZE - 1)

typedef struct {
    char key[64];
    int32_t idx;
} GeneSlot;

static GeneSlot gene_ht[GENE_HT_SIZE];

static uint32_t hash_str(const char *s) {
    uint32_t h = 2166136261u;
    while (*s) {
        h ^= (uint8_t)(*s++);
        h *= 16777619u;
    }
    return h;
}

static void load_genes(const char *path) {
    for (int i = 0; i < GENE_HT_SIZE; i++) gene_ht[i].idx = -1;
    FILE *f = fopen(path, "r");
    if (!f) { perror("fopen genes"); exit(1); }
    char buf[256];
    int32_t idx = 0;
    while (fgets(buf, sizeof(buf), f)) {
        size_t l = strlen(buf);
        while (l > 0 && (buf[l - 1] == '\n' || buf[l - 1] == '\r')) buf[--l] = '\0';
        if (l == 0 || l >= 64) { idx++; continue; }
        uint32_t slot = hash_str(buf) & GENE_HT_MASK;
        while (gene_ht[slot].idx >= 0) {
            if (strcmp(gene_ht[slot].key, buf) == 0) break;
            slot = (slot + 1) & GENE_HT_MASK;
        }
        if (gene_ht[slot].idx < 0) {
            memcpy(gene_ht[slot].key, buf, l + 1);
            gene_ht[slot].idx = idx;
        }
        idx++;
    }
    fclose(f);
}

static inline int32_t lookup_gene(const char *gx) {
    uint32_t slot = hash_str(gx) & GENE_HT_MASK;
    while (gene_ht[slot].idx >= 0) {
        if (strcmp(gene_ht[slot].key, gx) == 0) return gene_ht[slot].idx;
        slot = (slot + 1) & GENE_HT_MASK;
    }
    return -1;
}

/* ---------------- Barcode Resolver (16bp Whitelist & 12bp Drop-seq) ---------------- */
static int is_dropseq = 0;
static uint32_t *wl_codes = NULL;
static int32_t *wl_ids = NULL;
static size_t n_wl = 0;

#define CB_CACHE_BITS 22
#define CB_CACHE_SIZE (1u << CB_CACHE_BITS)
#define CB_CACHE_MASK (CB_CACHE_SIZE - 1u)
static uint64_t *cb_cache = NULL;

static int32_t *drop_lut = NULL;
static uint8_t *drop_is_auth = NULL;

typedef struct {
    uint32_t code;
    int32_t id;
} CodePair;

static int cmp_codepair(const void *a, const void *b) {
    uint32_t ca = ((const CodePair *)a)->code;
    uint32_t cb = ((const CodePair *)b)->code;
    return (ca > cb) - (ca < cb);
}

static inline int32_t in_wl(uint32_t code) {
    size_t lo = 0, hi = n_wl;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        uint32_t v = wl_codes[mid];
        if (v < code) lo = mid + 1;
        else if (v > code) hi = mid;
        else return wl_ids[mid];
    }
    return -1;
}

static void init_barcode_resolver(const char *mode, const char *codes_bin_path) {
    FILE *f = fopen(codes_bin_path, "rb");
    if (!f) { perror("fopen codes_bin"); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t cnt = (size_t)(sz / sizeof(uint32_t));
    uint32_t *arr = (uint32_t *)malloc((cnt ? cnt : 1) * sizeof(uint32_t));
    if (!arr || (cnt > 0 && fread(arr, sizeof(uint32_t), cnt, f) != cnt)) {
        perror("fread codes");
        exit(1);
    }
    fclose(f);

    if (strcmp(mode, "dropseq") == 0) {
        is_dropseq = 1;
        const size_t N12 = 1u << 24;
        drop_lut = (int32_t *)malloc(N12 * sizeof(int32_t));
        drop_is_auth = (uint8_t *)calloc(N12, 1);
        int32_t *mm1 = (int32_t *)malloc(N12 * sizeof(int32_t));
        for (size_t i = 0; i < N12; i++) { drop_lut[i] = -1; mm1[i] = -1; }
        for (size_t i = 0; i < cnt; i++) {
            uint32_t c = arr[i] & 0xFFFFFFu;
            drop_is_auth[c] = 1;
            drop_lut[c] = (int32_t)i;
        }
        for (size_t i = 0; i < cnt; i++) {
            uint32_t code = arr[i] & 0xFFFFFFu;
            int32_t cid = (int32_t)i;
            for (int pos = 0; pos < 12; pos++) {
                int shift = 2 * pos;
                uint32_t orig = (code >> shift) & 3u;
                uint32_t base_clear = code & ~(3u << shift);
                for (uint32_t alt = 0; alt < 4u; alt++) {
                    if (alt == orig) continue;
                    uint32_t nb = base_clear | (alt << shift);
                    if (drop_is_auth[nb]) continue;
                    if (mm1[nb] == -1) mm1[nb] = cid;
                    else if (mm1[nb] != cid) mm1[nb] = -2;
                }
            }
        }
        for (size_t nb = 0; nb < N12; nb++) {
            if (!drop_is_auth[nb] && mm1[nb] >= 0) drop_lut[nb] = mm1[nb];
        }
        free(mm1);
        free(arr);
    } else {
        is_dropseq = 0;
        CodePair *pairs = (CodePair *)malloc((cnt ? cnt : 1) * sizeof(CodePair));
        for (size_t i = 0; i < cnt; i++) {
            pairs[i].code = arr[i];
            pairs[i].id = (int32_t)i;
        }
        qsort(pairs, cnt, sizeof(CodePair), cmp_codepair);
        wl_codes = (uint32_t *)malloc((cnt ? cnt : 1) * sizeof(uint32_t));
        wl_ids = (int32_t *)malloc((cnt ? cnt : 1) * sizeof(int32_t));
        for (size_t i = 0; i < cnt; i++) {
            wl_codes[i] = pairs[i].code;
            wl_ids[i] = pairs[i].id;
        }
        free(pairs);
        free(arr);
        n_wl = cnt;
        cb_cache = (uint64_t *)calloc(CB_CACHE_SIZE, sizeof(uint64_t));
    }
}

static inline int32_t resolve_barcode(const char *cr) {
    if (is_dropseq) {
        uint32_t code = 0;
        int n_pos = -1, n_cnt = 0;
        for (int i = 0; i < 12; i++) {
            unsigned char ch = (unsigned char)cr[i];
            if (ch == '\0') return -1;
            uint8_t b = BASE_LUT[ch];
            if (b != 255) { code = (code << 2) | b; }
            else if (ch == 'N' || ch == 'n') {
                n_cnt++; n_pos = i; code <<= 2;
                if (n_cnt > 1) return -1;
            } else return -1;
        }
        if (n_cnt == 0) return drop_lut[code];
        int shift = 2 * (11 - n_pos);
        int32_t hit = -1, hits = 0;
        for (uint32_t b = 0; b < 4u; b++) {
            uint32_t c2 = code | (b << shift);
            if (drop_is_auth[c2]) { hit = drop_lut[c2]; hits++; }
        }
        return (hits == 1) ? hit : -1;
    }

    uint32_t code = 0;
    int n_pos = -1, n_cnt = 0;
    for (int i = 0; i < 16; i++) {
        unsigned char ch = (unsigned char)cr[i];
        if (ch == '\0') return -1;
        uint8_t b = BASE_LUT[ch];
        if (b != 255) { code = (code << 2) | b; }
        else if (ch == 'N' || ch == 'n') {
            n_cnt++; n_pos = i; code <<= 2;
            if (n_cnt > 1) return -1;
        } else return -1;
    }
    if (n_cnt == 0) {
        uint32_t cslot = (code ^ (code >> 15)) & CB_CACHE_MASK;
        uint64_t entry = cb_cache[cslot];
        uint32_t tag = code ^ 0xA5A5A5A5u;
        if ((uint32_t)(entry >> 32) == tag && (uint32_t)entry != 0u) {
            return (int32_t)((uint32_t)entry) - 2;
        }
        int32_t res = in_wl(code);
        if (res < 0) {
            int32_t hit = -1, hits = 0;
            for (int pos = 0; pos < 16 && hits <= 1; pos++) {
                int shift = 2 * pos;
                uint32_t orig = (code >> shift) & 3u;
                uint32_t base_clear = code & ~(3u << shift);
                for (uint32_t alt = 0; alt < 4u; alt++) {
                    if (alt == orig) continue;
                    int32_t h = in_wl(base_clear | (alt << shift));
                    if (h >= 0) { hit = h; if (++hits > 1) break; }
                }
            }
            res = (hits == 1) ? hit : -1;
        }
        cb_cache[cslot] = ((uint64_t)tag << 32) | (uint32_t)(res + 2);
        return res;
    }
    int shift = 2 * (15 - n_pos);
    int32_t hit = -1, hits = 0;
    for (uint32_t b = 0; b < 4u; b++) {
        int32_t h = in_wl(code | (b << shift));
        if (h >= 0) { hit = h; hits++; }
    }
    return (hits == 1) ? hit : -1;
}

/* ---------------- Dynamic 64-bit Open-Addressed Accumulator ---------------- */
#define EMPTY_KEY UINT64_MAX

typedef struct {
    uint64_t *keys;
    int32_t *cnts;
    size_t cap;
    size_t used;
} TupleMap;

static inline uint64_t mix64(uint64_t k) {
    k ^= k >> 30; k *= 0xbf58476d1ce4e5b9ULL;
    k ^= k >> 27; k *= 0x94d049bb133111ebULL;
    k ^= k >> 31; return k;
}

static void map_init(TupleMap *m, size_t cap_pow2) {
    m->cap = cap_pow2; m->used = 0;
    m->keys = (uint64_t *)malloc(cap_pow2 * sizeof(uint64_t));
    m->cnts = (int32_t *)calloc(cap_pow2, sizeof(int32_t));
    if (!m->keys || !m->cnts) { perror("malloc TupleMap"); exit(1); }
    memset(m->keys, 0xFF, cap_pow2 * sizeof(uint64_t));
}

static void map_grow(TupleMap *m) {
    size_t old_cap = m->cap;
    uint64_t *old_k = m->keys;
    int32_t *old_c = m->cnts;
    map_init(m, old_cap << 1);
    size_t mask = m->cap - 1;
    for (size_t i = 0; i < old_cap; i++) {
        uint64_t k = old_k[i];
        if (k == EMPTY_KEY) continue;
        size_t s = (size_t)mix64(k) & mask;
        while (m->keys[s] != EMPTY_KEY) s = (s + 1) & mask;
        m->keys[s] = k; m->cnts[s] = old_c[i]; m->used++;
    }
    free(old_k); free(old_c);
}

static inline void map_inc(TupleMap *m, uint64_t key) {
    if (m->used * 10 >= m->cap * 7) map_grow(m);
    size_t mask = m->cap - 1;
    size_t s = (size_t)mix64(key) & mask;
    while (1) {
        uint64_t cur = m->keys[s];
        if (cur == key) { m->cnts[s]++; return; }
        if (cur == EMPTY_KEY) { m->keys[s] = key; m->cnts[s] = 1; m->used++; return; }
        s = (s + 1) & mask;
    }
}

typedef struct { uint64_t k; int32_t c; } PairKC;
static int cmp_pair(const void *a, const void *b) {
    uint64_t ka = ((const PairKC *)a)->k, kb = ((const PairKC *)b)->k;
    return (ka > kb) - (ka < kb);
}

static int gz_read_exact(gzFile gz, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        unsigned int chunk = (rem > 0x40000000u) ? 0x40000000u : (unsigned int)rem;
        int r = gzread(gz, p, chunk);
        if (r == 0) return (rem == len) ? 0 : -1;
        if (r < 0) return -1;
        p += r; rem -= (size_t)r;
    }
    return 1;
}

static inline size_t bam_type_size(uint8_t t) {
    switch (t) {
        case 'A': case 'c': case 'C': return 1;
        case 's': case 'S': return 2;
        case 'i': case 'I': case 'f': return 4;
        case 'd': return 8;
        default: return 0;
    }
}

int main(int argc, char **argv) {
    if (argc != 9) {
        fprintf(stderr, "Usage: %s <bam_or_dash> <genes.txt> <whitelist|dropseq> <codes.u32.bin> <umi_len> <out_keys.u64> <out_cnts.i32> <out_stats.json>\n", argv[0]);
        return 2;
    }
    const char *bam_path = argv[1];
    init_lut();
    load_genes(argv[2]);
    init_barcode_resolver(argv[3], argv[4]);
    int umi_len = atoi(argv[5]);
    const char *out_keys = argv[6];
    const char *out_cnts = argv[7];
    const char *out_stats = argv[8];

    gzFile gz = (strcmp(bam_path, "-") == 0) ? gzdopen(0, "rb") : gzopen(bam_path, "rb");
    if (!gz) { perror("gzopen bam"); return 1; }
    gzbuffer(gz, 1 << 20);

    char magic[4];
    if (gz_read_exact(gz, magic, 4) != 1 || memcmp(magic, "BAM\1", 4) != 0) {
        fprintf(stderr, "Invalid BAM magic header\n");
        return 1;
    }
    int32_t l_text = 0;
    if (gz_read_exact(gz, &l_text, 4) != 1 || l_text < 0) return 1;
    size_t skip_cap = (size_t)(l_text > 65536 ? l_text : 65536);
    char *skip_buf = (char *)malloc(skip_cap);
    if (l_text > 0 && gz_read_exact(gz, skip_buf, (size_t)l_text) != 1) return 1;

    int32_t n_ref = 0;
    if (gz_read_exact(gz, &n_ref, 4) != 1 || n_ref < 0) return 1;
    for (int32_t r = 0; r < n_ref; r++) {
        int32_t l_name = 0, l_ref = 0;
        if (gz_read_exact(gz, &l_name, 4) != 1 || l_name < 0) return 1;
        if ((size_t)l_name > skip_cap) {
            skip_cap = (size_t)l_name + 1024;
            skip_buf = (char *)realloc(skip_buf, skip_cap);
        }
        if (gz_read_exact(gz, skip_buf, (size_t)l_name) != 1) return 1;
        if (gz_read_exact(gz, &l_ref, 4) != 1) return 1;
    }
    free(skip_buf);

    TupleMap map;
    map_init(&map, 1ULL << 20);

    uint64_t n_primary = 0, n_gx = 0, n_valid = 0;
    size_t rec_cap = 65536;
    uint8_t *rec = (uint8_t *)malloc(rec_cap);

    uint32_t block_size = 0;
    int grc;
    while ((grc = gz_read_exact(gz, &block_size, 4)) == 1) {
        if (block_size > rec_cap) {
            while (rec_cap < block_size) rec_cap <<= 1;
            rec = (uint8_t *)realloc(rec, rec_cap);
        }
        if (gz_read_exact(gz, rec, block_size) != 1) {
            fprintf(stderr, "Truncated BAM record\n");
            return 1;
        }
        if (block_size < 32) continue;

        uint16_t n_cigar_op, flag;
        int32_t l_seq;
        memcpy(&n_cigar_op, rec + 12, 2);
        memcpy(&flag, rec + 14, 2);
        if (flag & 0x904u) continue; /* unmapped (0x4), secondary (0x100), supplementary (0x800) */
        n_primary++;

        uint8_t l_read_name = rec[8];
        memcpy(&l_seq, rec + 16, 4);
        size_t aux = 32u + (size_t)l_read_name + 4u * (size_t)n_cigar_op + (size_t)((l_seq + 1) >> 1) + (size_t)l_seq;

        const char *gx = NULL, *gn = NULL, *cb = NULL, *cr = NULL, *ub = NULL, *ur = NULL;
        while (aux + 3 <= block_size) {
            uint8_t t0 = rec[aux], t1 = rec[aux + 1], vt = rec[aux + 2];
            aux += 3;
            if (vt == 'Z' || vt == 'H') {
                const char *s = (const char *)(rec + aux);
                const void *nul = memchr(s, '\0', block_size - aux);
                if (!nul) break;
                aux += ((const char *)nul - s) + 1;
                if (vt == 'Z') {
                    if (t0 == 'G' && t1 == 'X') gx = s;
                    else if (t0 == 'G' && t1 == 'N') gn = s;
                    else if (t0 == 'C' && t1 == 'B') cb = s;
                    else if (t0 == 'C' && t1 == 'R') cr = s;
                    else if (t0 == 'U' && t1 == 'B') ub = s;
                    else if (t0 == 'U' && t1 == 'R') ur = s;
                }
            } else if (vt == 'B') {
                if (aux + 5 > block_size) break;
                uint8_t sub_t = rec[aux];
                uint32_t cnt_b;
                memcpy(&cnt_b, rec + aux + 1, 4);
                size_t esz = bam_type_size(sub_t);
                if (esz == 0) break;
                aux += 5 + (size_t)cnt_b * esz;
            } else {
                size_t esz = bam_type_size(vt);
                if (esz == 0) break;
                aux += esz;
            }
        }

        const char *gene_tag = gx ? gx : gn;
        if (!gene_tag || (gene_tag[0] == '-' && gene_tag[1] == '\0') || strchr(gene_tag, ';') != NULL) continue;
        int32_t g_idx = lookup_gene(gene_tag);
        if (g_idx < 0 && gx && gn) g_idx = lookup_gene(gn);
        if (g_idx < 0) continue;
        n_gx++;

        const char *umi_tag = ub ? ub : ur;
        if (!umi_tag || (umi_tag[0] == '-' && umi_tag[1] == '\0')) continue;
        uint32_t umi_int = 0;
        int bad_umi = 0, all_same = 1;
        char first_u = umi_tag[0];
        for (int i = 0; i < umi_len; i++) {
            unsigned char ch = (unsigned char)umi_tag[i];
            if (ch == '\0') { bad_umi = 1; break; }
            uint8_t b = BASE_LUT[ch];
            if (b == 255) { bad_umi = 1; break; }
            if ((ch & ~32) != (first_u & ~32)) all_same = 0;
            umi_int = (umi_int << 2) | b;
        }
        if (bad_umi || all_same) continue;

        const char *bc_tag = cb ? cb : cr;
        if (!bc_tag || (bc_tag[0] == '-' && bc_tag[1] == '\0')) continue;
        int32_t cb_id = resolve_barcode(bc_tag);
        if (cb_id < 0) continue;

        n_valid++;
        uint64_t key = ((uint64_t)cb_id << 40) | ((uint64_t)g_idx << 24) | (uint64_t)umi_int;
        map_inc(&map, key);
    }
    gzclose(gz);
    free(rec);

    PairKC *pairs = (PairKC *)malloc((map.used ? map.used : 1) * sizeof(PairKC));
    size_t j = 0;
    for (size_t i = 0; i < map.cap; i++) {
        if (map.keys[i] != EMPTY_KEY) { pairs[j].k = map.keys[i]; pairs[j].c = map.cnts[i]; j++; }
    }
    free(map.keys); free(map.cnts);
    qsort(pairs, j, sizeof(PairKC), cmp_pair);

    uint64_t *k_out = (uint64_t *)malloc((j ? j : 1) * sizeof(uint64_t));
    int32_t *c_out = (int32_t *)malloc((j ? j : 1) * sizeof(int32_t));
    for (size_t i = 0; i < j; i++) { k_out[i] = pairs[i].k; c_out[i] = pairs[i].c; }
    free(pairs);

    FILE *fk = fopen(out_keys, "wb"), *fc = fopen(out_cnts, "wb");
    if (!fk || !fc) { perror("fopen output"); return 1; }
    if (j > 0) { fwrite(k_out, sizeof(uint64_t), j, fk); fwrite(c_out, sizeof(int32_t), j, fc); }
    fclose(fk); fclose(fc);
    free(k_out); free(c_out);

    FILE *fs = fopen(out_stats, "w");
    fprintf(fs, "{\"primary_alignments\": %llu, \"exonic_gene_reads\": %llu, \"valid_barcoded_exonic_reads\": %llu, \"unique_raw_cb_gene_umi\": %zu}\n",
            (unsigned long long)n_primary, (unsigned long long)n_gx, (unsigned long long)n_valid, j);
    fclose(fs);
    return 0;
}
