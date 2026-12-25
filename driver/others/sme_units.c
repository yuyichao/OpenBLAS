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
 * SME units of the CPUs that the process may use (Linux on arm64).
 *
 * The streaming mode of several cores can be served by one shared SME unit
 * (one per cluster on Apple M4/M5 and on Qualcomm Oryon), and threads that
 * use the same unit share its throughput.  The units are found from
 * SMIDR_EL1, which the kernel exports per CPU: cores whose SH field says
 * "shared" form one unit per value of the affinity fields, cores whose SH
 * field says "not shared" have a unit of their own.  The number of units is
 * not known where the register is not exported or does not describe the
 * sharing (SH is zero, as seen in a virtual machine on Apple M5).
 * OPENBLAS_SME_UNITS sets the number of units.
 */

#include "common.h"

#if defined(ARCH_ARM64) && defined(OS_LINUX) && defined(SMP)

#include <sched.h>
#include <pthread.h>

static pthread_once_t sme_once = PTHREAD_ONCE_INIT;
static int sme_nunits = 0;                         /* number of units, 0 when it is not known */
static int sme_ngroups = 0;                        /* units whose CPUs are known */
static cpu_set_t sme_cpus[BLAS_SME_MAX_UNITS];     /* CPUs of each unit, within the affinity mask of the process */
static int sme_capacity[BLAS_SME_MAX_UNITS];       /* largest cpu_capacity among them */
static signed char sme_cpu_unit[CPU_SETSIZE];

static int sme_read(int cpu, const char *name, char *buf, int len) {
  char path[128];
  FILE *f;
  snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/%s", cpu, name);
  f = fopen(path, "r");
  if (f == NULL) return 0;
  if (fgets(buf, len, f) == NULL) buf[0] = 0;
  fclose(f);
  return buf[0] != 0;
}

/* CPUs with the same key share an SME unit: 0 when the sharing is not known, 1 for a unit that is not shared */
static unsigned long long sme_cpu_key(int cpu) {
  char buf[128];
  if (sme_read(cpu, "regs/identification/smidr_el1", buf, sizeof(buf))) {
    unsigned long long smidr = strtoull(buf, NULL, 16);
    int sh = (int)((smidr >> 13) & 3);
    /* Affinity2 [51:32] and Affinity [11:0] */
    if (sh == 3) return (1ULL << 62) | (((smidr >> 32) & 0xfffff) << 12) | (smidr & 0xfff);
    if (sh == 2) return 1;
  }
  return 0;
}

static void sme_detect(void) {
  unsigned long long keys[BLAS_SME_MAX_UNITS];
  cpu_set_t allowed, cpus[BLAS_SME_MAX_UNITS];
  int capacity[BLAS_SME_MAX_UNITS], order[BLAS_SME_MAX_UNITS];
  char buf[64];
  int cpu, u, v, n = 0, single = 0, unknown = 0, env;

  memset(sme_cpu_unit, -1, sizeof(sme_cpu_unit));
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) unknown = 1;
  for (cpu = 0; cpu < CPU_SETSIZE && !unknown; cpu++) {
    unsigned long long key;
    int cap = 0;
    if (!CPU_ISSET(cpu, &allowed)) continue;
    key = sme_cpu_key(cpu);
    if (key == 0) {
      unknown = 1;
      break;
    }
    if (key == 1) single++;
    for (u = 0; u < n && (key == 1 || keys[u] != key); u++);
    if (u == n) {
      if (n == BLAS_SME_MAX_UNITS) continue;
      keys[n] = key;
      CPU_ZERO(&cpus[n]);
      capacity[n] = 0;
      n++;
    }
    CPU_SET(cpu, &cpus[u]);
    if (sme_read(cpu, "cpu_capacity", buf, sizeof(buf))) cap = atoi(buf);
    if (cap > capacity[u]) capacity[u] = cap;
  }

  if (unknown) {
    sme_nunits = 0;
  } else if (single > 0 && single >= n) {
    /* no shared units: every thread has its own, wherever it runs */
    sme_nunits = single;
  } else {
    /* the units of the fastest cores come first */
    for (u = 0; u < n; u++) {
      for (v = u; v > 0 && capacity[order[v - 1]] < capacity[u]; v--) order[v] = order[v - 1];
      order[v] = u;
    }
    for (u = 0; u < n; u++) {
      sme_cpus[u] = cpus[order[u]];
      sme_capacity[u] = capacity[order[u]];
      for (cpu = 0; cpu < CPU_SETSIZE; cpu++)
        if (CPU_ISSET(cpu, &sme_cpus[u])) sme_cpu_unit[cpu] = (signed char)u;
    }
    sme_ngroups = n;
    sme_nunits = n;
  }

  env = openblas_sme_units_env();
  if (env > 0) {
    /* the CPUs of more units than were found are not known */
    if (env > sme_ngroups) sme_ngroups = 0;
    sme_nunits = env;
  }
}

/* Number of SME units that the process can use, 0 when it is not known */
int blas_sme_units(void) {
  pthread_once(&sme_once, sme_detect);
  return sme_nunits;
}

/* The unit of a CPU, or -1 when it is not known */
int blas_sme_cpu_unit(int cpu) {
  pthread_once(&sme_once, sme_detect);
  if (sme_ngroups == 0 || cpu < 0 || cpu >= CPU_SETSIZE) return -1;
  return sme_cpu_unit[cpu];
}

/* The unit of the CPU that the calling thread runs on, or -1 */
int blas_sme_current_unit(void) {
  return blas_sme_cpu_unit(sched_getcpu());
}

/* Number of CPUs of a unit, 0 when they are not known */
int blas_sme_unit_cpus(int unit) {
  pthread_once(&sme_once, sme_detect);
  if (unit < 0 || unit >= sme_ngroups) return 0;
  return CPU_COUNT(&sme_cpus[unit]);
}

/* cpu_capacity of the cores of a unit, 0 when it is not known */
int blas_sme_unit_capacity(int unit) {
  pthread_once(&sme_once, sme_detect);
  if (unit < 0 || unit >= sme_ngroups) return 0;
  return sme_capacity[unit];
}

/*
 * Restricts the calling thread to the CPUs of a unit.  Returns 1 with the
 * previous affinity mask in *saved (for blas_sme_unbind), or 0 when the
 * affinity is left as it is.
 */
int blas_sme_bind(int unit, blas_sme_mask_t *saved) {
  cpu_set_t old, set;
  pthread_once(&sme_once, sme_detect);
  if (unit < 0 || unit >= sme_ngroups) return 0;
  if (sched_getaffinity(0, sizeof(old), &old) != 0) return 0;
  CPU_AND(&set, &old, &sme_cpus[unit]);
  if (CPU_COUNT(&set) == 0 || CPU_EQUAL(&set, &old)) return 0;
  if (sched_setaffinity(0, sizeof(set), &set) != 0) return 0;
  memcpy(saved, &old, sizeof(old));
  return 1;
}

void blas_sme_unbind(const blas_sme_mask_t *saved) {
  cpu_set_t old;
  memcpy(&old, saved, sizeof(old));
  sched_setaffinity(0, sizeof(old), &old);
}

#endif
