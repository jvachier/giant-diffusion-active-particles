// AOUP in a tilted periodic potential: Metal compute kernel. One GPU thread =
// one trajectory. The host prepends "#define SIG sigma", "#define DIM d" and
// "#define POT p" (0 sep = cos, 1 tri (2D), 2 fcc (3D), 3 gauss (any d)).
//
//   dr/dt = -grad V(r) + F + sqrt(2 Da) eta + sqrt(2 D) xi,   tau deta/dt =
//   -eta + xi_a
//
// Euler-Maruyama for r, exact OU update for eta, float32. Position = integer
// cell counts m (int32) plus fractional coordinates s in [0,1) of the lattice
// unit cell (r = A s), so precision does not degrade with distance travelled;
// the host rebuilds displacements in double. Random numbers: Philox4x32-10
// keyed by (trajectory, seed), counter (step, call, seed_hi, 0), so every
// (seed, trajectory, step) has its own independent numbers, independent of how
// the run is split into dispatches. Box-Muller gives the normals.
#include <metal_stdlib>
using namespace metal;

#ifndef DIM
#define DIM 2
#endif
#ifndef POT
#define POT 1
#endif
#ifndef SIG
#error "the host defines SIG, the width of the Gaussian wells"
#endif

struct Consts {
  float A[9];     // lattice vectors, row-major, r = A s
  float Ainv[9];  // inverse
  float V0;
  float dt;
  uint ntraj;  // trajectories per parameter point
  uint seed_lo, seed_hi;
  uint step0;   // global index of the first step of this dispatch (0-based)
  uint nsteps;  // steps in this dispatch
  uint N;       // total trajectories
};

struct Point {  // per parameter point
  float F[3];
  float sa;   // sqrt(2 Da)
  float sth;  // sqrt(2 D dt)
  float oa;   // exp(-dt/tau)
  float ob;   // sqrt((1 - oa^2) / (2 tau))
  float pad;
};

// Philox4x32-10: four random words from the counter c and the key k.
inline uint4 philox(uint4 c, uint2 k) {
  for (int r = 0; r < 10; r++) {
    uint lo0 = 0xD2511F53u * c.x, hi0 = mulhi(0xD2511F53u, c.x);
    uint lo1 = 0xCD9E8D57u * c.z, hi1 = mulhi(0xCD9E8D57u, c.z);
    c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k += uint2(0x9E3779B9u, 0xBB67AE85u);
  }
  return c;
}

// Two independent standard normal numbers from two random words.
inline float2 boxmuller(uint a, uint b) {
  float u1 = float((a >> 8) + 1u) * 5.9604644775390625e-8f;  // (0, 1]
  float u2 = float(b >> 8) * 5.9604644775390625e-8f;         // [0, 1)
  float r = precise::sqrt(-2.0f * precise::log(u1));
  float ph = 6.283185307179586f * u2;
  return float2(r * precise::cos(ph), r * precise::sin(ph));
}

// Force f = -grad V at the position r, for the potential POT. V0: amplitude.
inline void force(thread const float* r, thread float* f, float V0) {
#if POT == 0
  for (int i = 0; i < DIM; i++) f[i] = V0 * sin(r[i]);
#elif POT == 1 && DIM == 2
  const float h = 0.8660254037844386f;
  float s0 = sin(r[0]);
  float s1 = sin(-0.5f * r[0] + h * r[1]);
  float s2 = sin(-0.5f * r[0] - h * r[1]);
  f[0] = V0 * (s0 - 0.5f * (s1 + s2));
  f[1] = V0 * h * (s1 - s2);
#elif POT == 2 && DIM == 3
  float c0 = cos(r[0]), c1 = cos(r[1]), c2 = cos(r[2]);
  f[0] = V0 * sin(r[0]) * (c1 + c2);
  f[1] = V0 * sin(r[1]) * (c0 + c2);
  f[2] = V0 * sin(r[2]) * (c0 + c1);
#elif POT == 3
  // Gaussian wells on the simple cubic lattice 2*pi*Z^d:  V = -A * prod_i
  // g(x_i), g(x) = sum_n exp(-(x - 2 pi n)^2 / (2 sigma^2)), sigma = SIG. The
  // lattice sum factorises. x is folded into [-pi, pi); images n = -1, 0, 1
  // (next image is >= 3 pi away: relative error ~ e^-28 for sigma = L / 5).
  const float TWO_PI = 6.283185307179586f;
  const float is2 = 1.0f / (SIG * SIG);
  float g[DIM], gp[DIM];
  for (int i = 0; i < DIM; i++) {
    float x = r[i] - TWO_PI * floor(r[i] / TWO_PI + 0.5f);
    float a = 0.0f, b = 0.0f;
    for (int n = -1; n <= 1; n++) {
      float u = x - TWO_PI * float(n);
      float e = exp(-0.5f * u * u * is2);
      a += e;
      b -= u * is2 * e;
    }
    g[i] = a;
    gp[i] = b;
  }
  for (int i = 0; i < DIM; i++) {
    float pr = V0 * gp[i];  // V0 here is the amplitude A
    for (int j = 0; j < DIM; j++)
      if (j != i) pr *= g[j];
    f[i] = pr;
  }
#else
#error "potential not available in this dimension"
#endif
}

// Advances trajectory t by C.nsteps time steps. S: fractional positions, M:
// cell counts, E: active noise eta (each DIM values per trajectory), PT:
// parameters.
kernel void advance(device float* S [[buffer(0)]], device int* M [[buffer(1)]],
                    device float* E [[buffer(2)]],
                    device const Point* PT [[buffer(3)]],
                    constant Consts& C [[buffer(4)]],
                    uint t [[thread_position_in_grid]]) {
  if (t >= C.N) return;
  const Point P = PT[t / C.ntraj];
  float s[DIM], eta[DIM], r[DIM], f[DIM], dr[DIM];
  int m[DIM];
  for (int i = 0; i < DIM; i++) {
    s[i] = S[t * DIM + i];
    m[i] = M[t * DIM + i];
    eta[i] = E[t * DIM + i];
  }
  const uint2 key = uint2(t, C.seed_lo);
  const float dt = C.dt;

  for (uint k = 0; k < C.nsteps; k++) {
    const uint step = C.step0 + k;
    float z[8];  // z[2i]: thermal, z[2i+1]: active, i < DIM
    uint4 q = philox(uint4(step, 0u, C.seed_hi, 0u), key);
    float2 g = boxmuller(q.x, q.y);
    z[0] = g.x;
    z[1] = g.y;
    g = boxmuller(q.z, q.w);
    z[2] = g.x;
    z[3] = g.y;
#if DIM == 3
    q = philox(uint4(step, 1u, C.seed_hi, 0u), key);
    g = boxmuller(q.x, q.y);
    z[4] = g.x;
    z[5] = g.y;
#endif
    for (int i = 0; i < DIM; i++) {
      float acc = 0.0f;
      for (int j = 0; j < DIM; j++) acc += C.A[i * 3 + j] * s[j];
      r[i] = acc;
    }
    force(r, f, C.V0);
    for (int i = 0; i < DIM; i++) {
      dr[i] = dt * (f[i] + P.F[i] + P.sa * eta[i]) + P.sth * z[2 * i];
      eta[i] = P.oa * eta[i] + P.ob * z[2 * i + 1];
    }
    for (int i = 0; i < DIM; i++) {
      float ds = 0.0f;
      for (int j = 0; j < DIM; j++) ds += C.Ainv[i * 3 + j] * dr[j];
      float x = s[i] + ds;
      float fl = floor(x);
      s[i] = x - fl;
      m[i] += int(fl);
    }
  }
  for (int i = 0; i < DIM; i++) {
    S[t * DIM + i] = s[i];
    M[t * DIM + i] = m[i];
    E[t * DIM + i] = eta[i];
  }
}
