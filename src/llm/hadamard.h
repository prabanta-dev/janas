/*
 * Weights stored in a rotated basis (PrismML's prism.hadamard metadata, the
 * ternary Bonsai models). Each folded weight is W_f = W D H: the +1/-1 signs
 * D of its input width and the normalized block Walsh-Hadamard rotation H
 * (Sylvester's order, blocks of 2^k values) folded in offline. H H = I and
 * D D = I, so W x = W_f (H (D x)): the activations a folded weight reads
 * are turned the same way before they are quantized for the product. The
 * token embedding stores its rows rotated too: a row read from it goes back
 * as D (H z).
 *
 * The rotation is computed with the fast transform (log2 block passes of
 * sums and differences), the same operations in the same order on every
 * token: a block of the prompt gives the bits of its tokens one by one.
 */
#ifndef JANAS_HADAMARD_H
#define JANAS_HADAMARD_H

#include <stddef.h>
#include <stdint.h>

#include "jns.h"
#include "quant.h"

#define JANAS_HD_WIDTHS 8
#define JANAS_HD_MAX_BLOCK 4096

struct janas_hadamard {
    uint32_t block; /* 0: the weights are not rotated */
    float scale;    /* 1 / sqrt(block) */
    uint32_t n_width;
    uint32_t width[JANAS_HD_WIDTHS];
    int8_t *sign[JANAS_HD_WIDTHS]; /* NULL: no signs for that width */
    /* the GDN output projection's input: its value heads come in tiled order
       [hd, nk, rep], the fold used grouped order [hd, rep, nk] */
    uint32_t perm_hd, perm_nk, perm_rep;
    int inverse_embd;   /* the token embedding's rows are rotated */
    int explicit_signs; /* every width read needs its signs */
};

/*
 * Reads prism.hadamard.* from the file. No such keys: h->block = 0 and 0.
 * n_folded is the number of products the model makes with its weights
 * (the head included), in its first n_layer layers: the file must name
 * exactly that many folded weights, every one of a kind this engine turns
 * the input of and none past those layers (an MTP block in the same file,
 * as Bonsai 2.5's, is not rotated: its inputs are not turned). -1 and err
 * otherwise.
 */
int janas_hadamard_open(struct janas_hadamard *h, const struct janas_jns *j,
                        uint32_t n_layer, uint32_t n_folded, char *err,
                        size_t err_len);
void janas_hadamard_close(struct janas_hadamard *h);

/* 0 if inputs of n values can be turned: a whole number of blocks, and
   their signs if the file has signs. -1 otherwise. */
int janas_hadamard_width_ok(const struct janas_hadamard *h, uint32_t n);

/* The geometry of the GDN value heads for janas_hadamard_quantize's perm:
   n values in n_v heads, n_k key groups. -1 if it does not divide. */
int janas_hadamard_gdn(struct janas_hadamard *h, uint32_t n, uint32_t n_v,
                       uint32_t n_k);

/*
 * x (n floats, n a multiple of the block) as a folded weight reads it,
 * quantized to Q8_K in y: the value heads regrouped first if perm (and the
 * file asks for it), then the signs of width n, then the rotation of each
 * block. det: janas_q8k_quantize_det (what a GPU reproduces). x unchanged.
 */
void janas_hadamard_quantize(const struct janas_hadamard *h, const float *x,
                             struct janas_block_q8k *y, uint32_t n, int perm,
                             int det);
/* The same for the values [o0, o1) of x only (whole blocks), into their
   groups of y: the bits janas_hadamard_quantize gives them, so that threads
   can take the blocks of one vector. */
void janas_hadamard_quantize_part(const struct janas_hadamard *h,
                                  const float *x, struct janas_block_q8k *y,
                                  uint32_t n, int perm, int det, uint32_t o0,
                                  uint32_t o1);

/*
 * rows rows of a folded weight (n floats each, as dequantized) back to the
 * model's basis in place, W = W_f H D (P): each row's blocks turned (H is
 * its own transpose), times the signs of width n, and with perm (and the
 * file asking for it) each value moved back to its tiled place - for
 * products whose input does not pass through janas_hadamard_quantize (the
 * NPU's graphs, where it is computed inside).
 */
void janas_hadamard_unfold(const struct janas_hadamard *h, float *w,
                           size_t rows, uint32_t n, int perm);

/* A row of the token embedding (n floats) back to the model's basis in
   place: x = D (H x). */
void janas_hadamard_inverse(const struct janas_hadamard *h, float *x,
                            uint32_t n);

#endif
