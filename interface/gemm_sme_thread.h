/***************************************************************************
Copyright (c) 2026, The OpenBLAS Project
All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:
1. Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in
the documentation and/or other materials provided with the
distribution.
3. Neither the name of the OpenBLAS project nor the names of
its contributors may be used to endorse or promote products
derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE OPENBLAS PROJECT OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
*****************************************************************************/

/*
 * Threaded real GEMM for cores that share SME units, included by gemm.c.
 *
 * Threads that use the same SME unit share its throughput, so one thread per
 * unit runs the SME kernel, restricted to the CPUs of its unit for the time
 * of the call, and the other threads run the level-3 driver with the kernels
 * of the target, which do not use SME, on the remaining cores.
 *
 * The rows or columns of C are handed out in chunks, to the SME threads from
 * one end and to the other threads from the other end.  The length of a
 * chunk is what its thread can do until all threads together are done with
 * what is left, so that they finish at the same time.  That takes the rate
 * of every thread, which is measured: per unit for the SME kernel and per
 * group of cores (those of a unit) for the other kernels, both remembered
 * between calls.
 */

#include <time.h>
#include <pthread.h>

/* multiply-adds of the smallest chunk of an SME thread and of another thread */
#ifndef GEMM_SME_MIN_WORK
#define GEMM_SME_MIN_WORK 1.2e7
#endif
#ifndef GEMM_SME_MIN_PLAIN_WORK
#define GEMM_SME_MIN_PLAIN_WORK 1.2e7
#endif
/*
 * A chunk costs the time of this many more rows or columns, mostly for packing the other operand: the SME kernel
 * of ARMV9SME reaches 96% of its rate at 1000 columns, 91% at 500, 82% at 250 and 70% at 125 (Oryon, m = k = 2000),
 * the SVE kernels 94% at 64.
 */
#define GEMM_SME_EXTRA 48
#define GEMM_SME_PLAIN_EXTRA 4
/* chunks are not made narrower than this to get several of them */
#define GEMM_SME_WIDTH 768
#define GEMM_SME_PLAIN_WIDTH 48
/* chunks of a thread in a large problem, to follow rates that differ from the expected ones */
#define GEMM_SME_CHUNKS 4

typedef struct {
  blas_arg_t *args;
  int trans, by_n, nsme, nthreads;
  BLASLONG total, lo, hi;          /* [lo, hi) is not handed out yet */
  BLASLONG min_sme, min_plain;
  double work;                     /* multiply-adds of one row or column */
  int unit[MAX_CPU_NUMBER];        /* the unit whose CPUs each thread runs on, or -1 */
  double rate[MAX_CPU_NUMBER];     /* multiply-adds per second expected of each thread, 0 once it is done */
  double free_at[MAX_CPU_NUMBER];  /* when it is expected to finish its chunk */
  pthread_mutex_t lock;
} gemm_sme_job_t;

/* measured rates of the SME kernel per unit and of the other kernels per group of cores */
static double gemm_sme_rate[BLAS_SME_MAX_UNITS];
static double gemm_plain_rate[BLAS_SME_MAX_UNITS + 1];
static pthread_mutex_t gemm_sme_rate_lock = PTHREAD_MUTEX_INITIALIZER;

static double gemm_sme_rate_get(const double *rate) {
  double value;
  pthread_mutex_lock(&gemm_sme_rate_lock);
  value = *rate;
  pthread_mutex_unlock(&gemm_sme_rate_lock);
  return value;
}

static double gemm_sme_now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1.e-9 * (double)t.tv_nsec;
}

/* Rates before anything was measured: only their ratios matter */
static double gemm_sme_plain_guess(int unit) {
  const int capacity = blas_sme_unit_capacity(unit);
  const double rate = gemm_sme_rate_get(&gemm_plain_rate[unit < 0 ? BLAS_SME_MAX_UNITS : unit]);
  if (rate > 0) return rate;
  return (sizeof(FLOAT) == 8 ? 2.e10 : 4.e10) * (capacity > 0 ? (double)capacity / 1024. : 1.);
}

static double gemm_sme_unit_guess(int unit) {
  const double rate = gemm_sme_rate_get(&gemm_sme_rate[unit < 0 ? 0 : unit]);
  if (rate > 0) return rate;
  return 6. * gemm_sme_plain_guess(unit);
}

static void gemm_sme_measured(double *rate, double measured) {
  pthread_mutex_lock(&gemm_sme_rate_lock);
  *rate = *rate > 0 ? 0.5 * (*rate + measured) : measured;
  pthread_mutex_unlock(&gemm_sme_rate_lock);
}

/* Hands out the next chunk of a thread: returns its length and sets *from, or 0 when the thread is done */
static BLASLONG gemm_sme_take(gemm_sme_job_t *job, int pos, double rate, BLASLONG *from) {
  const int sme = pos < job->nsme;
  const BLASLONG least = sme ? job->min_sme : job->min_plain;
  const BLASLONG width = sme ? GEMM_SME_WIDTH : GEMM_SME_PLAIN_WIDTH;
  const double extra = sme ? GEMM_SME_EXTRA : GEMM_SME_PLAIN_EXTRA;
  BLASLONG len = 0, left, most;
  double now, sum = 0, busy = 0, share;
  int i;

  pthread_mutex_lock(&job->lock);
  now = gemm_sme_now();
  job->rate[pos] = rate;
  job->free_at[pos] = now;
  left = job->hi - job->lo;
  if (left > 0) {
    /* what the threads have to do, in rows or columns: the rest of their chunks, or the extra cost of a new one */
    for (i = 0; i < job->nthreads; i++) {
      sum += job->rate[i];
      if (job->free_at[i] > now) busy += job->rate[i] * (job->free_at[i] - now) / job->work;
      else if (job->rate[i] > 0) busy += i < job->nsme ? GEMM_SME_EXTRA : GEMM_SME_PLAIN_EXTRA;
    }
    /* they are all done after ((left + busy) * work / sum) */
    share = rate * ((double)left + busy) / sum - extra;
    /* its part of a large problem in several chunks */
    most = (BLASLONG)((double)job->total * rate / sum);
    if (most > width * GEMM_SME_CHUNKS) most /= GEMM_SME_CHUNKS;
    else if (most >= 2 * width) most /= most / width;
    len = (BLASLONG)(share + 0.5);
    if (len > most) len = most;
    /* the SME threads do what is too little for the others */
    if (len < least) len = sme ? least : 0;
    if (len > 0) {
      len = (len + 7) & ~(BLASLONG)7;
      if (len + least / 2 >= left) len = left;
      if (sme) {
        *from = job->lo;
        job->lo += len;
      } else {
        job->hi -= len;
        *from = job->hi;
      }
      job->free_at[pos] = now + ((double)len + extra) * job->work / rate;
    }
  }
  if (len == 0) job->rate[pos] = 0;
  pthread_mutex_unlock(&job->lock);
  return len;
}

static int gemm_sme_worker(blas_arg_t *common, BLASLONG *range_m, BLASLONG *range_n, IFLOAT *sa, IFLOAT *sb, BLASLONG pos) {
  gemm_sme_job_t *job = (gemm_sme_job_t *)common->common;
  blas_arg_t *args = job->args;
  const int sme = pos < job->nsme;
  const int ta = job->trans & 1, tb = (job->trans >> 2) & 1;
  blas_sme_mask_t mask;
  BLASLONG from = 0, len;
  int bound = 0;
  const int unit = job->unit[pos];
  double *const rate = sme ? &gemm_sme_rate[unit < 0 ? 0 : unit] : &gemm_plain_rate[unit < 0 ? BLAS_SME_MAX_UNITS : unit];

  if (unit >= 0) bound = blas_sme_bind(unit, &mask);

  for (;;) {
    double begin, end;
    len = gemm_sme_take(job, (int)pos, sme ? gemm_sme_unit_guess(unit) : gemm_sme_plain_guess(unit), &from);
    if (len == 0) break;

    begin = gemm_sme_now();
    if (sme) {
      FLOAT *a = (FLOAT *)args->a, *b = (FLOAT *)args->b, *c = (FLOAT *)args->c;
      BLASLONG m = args->m, n = args->n;
      if (job->by_n) {
        b += tb ? from : from * args->ldb;
        c += from * args->ldc;
        n = len;
      } else {
        a += ta ? from * args->lda : from;
        c += from;
        m = len;
      }
#ifdef DOUBLE
      SME_DGEMM_KERNEL(ta ? "T" : "N", tb ? "T" : "N", m, n, args->k, (FLOAT *)args->alpha, a, args->lda, b, args->ldb,
                       (FLOAT *)args->beta, c, args->ldc);
#else
      SME_SGEMM_KERNEL(ta ? "T" : "N", tb ? "T" : "N", m, n, args->k, (FLOAT *)args->alpha, a, args->lda, b, args->ldb,
                       (FLOAT *)args->beta, c, args->ldc);
#endif
    } else {
      BLASLONG range[2];
      range[0] = from;
      range[1] = from + len;
      (gemm[job->trans])(args, job->by_n ? NULL : range, job->by_n ? range : NULL, sa, sb, 0);
    }
    end = gemm_sme_now();
    if (end > begin)
      gemm_sme_measured(rate, ((double)len + (sme ? GEMM_SME_EXTRA : GEMM_SME_PLAIN_EXTRA)) * job->work / (end - begin));
  }

  if (bound) blas_sme_unbind(&mask);
  return 0;
}

/*
 * C = alpha op(A) op(B) + beta C with one SME thread per unit and, if plain is set, the level-3 driver on the
 * other threads.  Returns 0 when the problem is left to a single thread.
 */
static int gemm_sme_thread(blas_arg_t *args, int transa, int transb, int plain) {
  gemm_sme_job_t job;
  blas_arg_t common;
  blas_queue_t queue[MAX_CPU_NUMBER];
  const double work = (double)args->m * (double)args->n * (double)args->k;
  double sme_rate = 0, plain_rate = 0;
  int avail, units, groups, nsme, nplain, i, u, cpus = 0;

  if (work < 2. * GEMM_SME_MIN_WORK || args->k <= 0 || *(FLOAT *)args->alpha == ZERO) return 0;
  avail = num_cpu_avail(3);
  if (avail < 2) return 0;
  if (avail > MAX_CPU_NUMBER) avail = MAX_CPU_NUMBER;
  /* without knowledge of the units one thread uses SME, as without threads */
  units = blas_sme_units();
  if (units < 1) units = 1;
  for (groups = 0; groups < units && blas_sme_unit_cpus(groups) > 0; groups++);

  job.args = args;
  job.trans = ((transb & 1) << 2) | (transa & 1);
  job.by_n = args->n >= args->m;
  job.total = job.by_n ? args->n : args->m;
  job.work = work / (double)job.total;
  job.min_sme = (BLASLONG)(GEMM_SME_MIN_WORK / job.work) + 1;
  if (job.min_sme < 64) job.min_sme = 64;
  job.min_plain = (BLASLONG)(GEMM_SME_MIN_PLAIN_WORK / job.work) + 1;
  if (job.min_plain < 16) job.min_plain = 16;

  nsme = units < avail ? units : avail;
  if (nsme > job.total / job.min_sme) nsme = (int)(job.total / job.min_sme);
  if (nsme < 1) nsme = 1;
  for (i = 0; i < nsme; i++) {
    job.unit[i] = i < groups ? i : -1;
    job.rate[i] = gemm_sme_unit_guess(job.unit[i]);
    sme_rate += job.rate[i];
  }

  /* the other threads go to the cores that the SME threads leave free, those of the first units first */
  nplain = plain ? avail - nsme : 0;
  for (i = nsme, u = 0; i < nsme + nplain; i++) {
    while (u < groups && cpus >= blas_sme_unit_cpus(u) - (u < nsme)) {
      u++;
      cpus = 0;
    }
    cpus++;
    job.unit[i] = u < groups ? u : -1;
    job.rate[i] = gemm_sme_plain_guess(job.unit[i]);
    plain_rate += job.rate[i];
  }
  /* fewer of them when the parts of the last ones get too small */
  while (nplain > 0 && (double)job.total * job.rate[nsme + nplain - 1] / (sme_rate + plain_rate) < (double)job.min_plain) {
    nplain--;
    plain_rate -= job.rate[nsme + nplain];
  }
  if (nsme + nplain < 2) return 0;

  job.nsme = nsme;
  job.nthreads = nsme + nplain;
  job.lo = 0;
  job.hi = job.total;
  for (i = 0; i < job.nthreads; i++) job.free_at[i] = 0;
  pthread_mutex_init(&job.lock, NULL);

  memset(&common, 0, sizeof(common));
  common.common = &job;
  for (i = 0; i < job.nthreads; i++) {
    memset(&queue[i], 0, sizeof(queue[i]));
#ifdef DOUBLE
    queue[i].mode = BLAS_DOUBLE | BLAS_REAL;
#else
    queue[i].mode = BLAS_SINGLE | BLAS_REAL;
#endif
    queue[i].routine = (void *)gemm_sme_worker;
    queue[i].args = &common;
    queue[i].next = i + 1 < job.nthreads ? &queue[i + 1] : NULL;
  }
  exec_blas(job.nthreads, queue);
  pthread_mutex_destroy(&job.lock);
  return 1;
}
