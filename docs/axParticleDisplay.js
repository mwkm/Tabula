/**
 * @file axParticleDisplay.js
 * @version 1.1.0
 * @license MIT
 *
 * Particle Display by artixels (`axParticleDisplay.js`) — Lightweight,
 * standalone 2.5D electrostatic particle stippling library for the browser
 * with live-switchable WebGL2 (GPGPU FBO) and WebGPU (WGSL compute) backends.
 *
 * v1.1.0 Acceleration
 * -------------------
 * - Mipmap Multilevel Summation (`solver: 'mipmap'`): 256x256 periodic monopole
 *   quadtree pyramid (7 levels, exact 178-cell FMM interaction list) reducing
 *   inter-particle force evaluation from O(N^2) to O(N). Exact O(N^2) solver
 *   remains available via `solver: 'exact'`.
 * - FIRE Relaxation (`integrator: 'fire'`): Fast Inertial Relaxation Engine
 *   velocity steering and overshoot braking for 3-5x faster convergence. Classic
 *   damped Velocity-Verlet remains available via `integrator: 'verlet'`.
 */

export const VERSION = '1.1.0';
export const API_VERSION = 1;

/** Default simulation parameters (v1.1.0: Mipmap Multilevel Summation + FIRE). */
export const DEFAULT_PARAMS = Object.freeze({
  numParticles: 4096,
  chargeFP: 0.4,
  blankLevel: 0.99,
  whiteRepulsion: 0.0,
  focus: 0.25,
  dofScale: 0.03,
  sustain: 0.95,
  dMax: 0.004,
  dt: 0.001,
  softening: 0.002,
  fieldResolution: 96,
  solver: 'mipmap',      // 'mipmap' (O(N) multilevel summation) | 'exact' (O(N^2))
  integrator: 'fire',    // 'fire' (Fast Inertial Relaxation) | 'verlet' (damped Verlet)
  fireAlpha: 0.15,
  seed: 1337,
});

/* ═══════════════════════════════════════════════════════════════════════════
 * 1. Deterministic PRNG & Field Ingestion Helpers
 * ═══════════════════════════════════════════════════════════════════════════ */

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Downsample and convert RGB (+ optional Z-buffer) into a compact F x F
 * Float32Array packed as [gray, normDepth, isValid, 0] per texel.
 */
function buildSourceGrid(field, fieldRes) {
  const { width, height, rgb, rgba, gray, zBuffer, zRange } = field;
  const srcCount = width * height;

  // Determine finite Z bounds if zBuffer is provided
  let zMin = Infinity;
  let zMax = -Infinity;
  if (zBuffer) {
    if (zRange && Number.isFinite(zRange[0]) && Number.isFinite(zRange[1])) {
      zMin = zRange[0];
      zMax = zRange[1];
    } else {
      for (let i = 0; i < srcCount; i++) {
        const z = zBuffer[i];
        if (Number.isFinite(z)) {
          if (z < zMin) zMin = z;
          if (z > zMax) zMax = z;
        }
      }
    }
  }
  const hasDepth = Number.isFinite(zMin) && Number.isFinite(zMax) && zMax > zMin;
  const zSpan = hasDepth ? zMax - zMin : 1.0;

  // Area-average onto fieldRes x fieldRes grid
  const out = new Float32Array(fieldRes * fieldRes * 4);
  for (let fy = 0; fy < fieldRes; fy++) {
    const y0 = Math.floor((fy * height) / fieldRes);
    const y1 = Math.max(y0 + 1, Math.floor(((fy + 1) * height) / fieldRes));
    for (let fx = 0; fx < fieldRes; fx++) {
      const x0 = Math.floor((fx * width) / fieldRes);
      const x1 = Math.max(x0 + 1, Math.floor(((fx + 1) * width) / fieldRes));

      let sumG = 0;
      let sumZ = 0;
      let validZ = 0;
      let count = 0;

      for (let y = y0; y < y1; y++) {
        const row = y * width;
        for (let x = x0; x < x1; x++) {
          const idx = row + x;
          let g = 1.0;
          if (gray) {
            g = gray[idx];
          } else if (rgb) {
            const p3 = idx * 3;
            g = (0.2989 * rgb[p3] + 0.5870 * rgb[p3 + 1] + 0.1140 * rgb[p3 + 2]) / 255.0;
          } else if (rgba) {
            const p4 = idx * 4;
            g = (0.2989 * rgba[p4] + 0.5870 * rgba[p4 + 1] + 0.1140 * rgba[p4 + 2]) / 255.0;
          }
          sumG += g;
          if (zBuffer) {
            const z = zBuffer[idx];
            if (Number.isFinite(z)) {
              sumZ += hasDepth ? Math.max(0, Math.min(1, (z - zMin) / zSpan)) : 0.5;
              validZ++;
            }
          } else {
            sumZ += 0.5;
            validZ++;
          }
          count++;
        }
      }

      const o4 = (fy * fieldRes + fx) * 4;
      out[o4] = count > 0 ? sumG / count : 1.0;
      out[o4 + 1] = validZ > 0 ? sumZ / validZ : 1.0;
      out[o4 + 2] = validZ > 0 ? 1.0 : 0.0; // 1 = foreground/valid depth, 0 = background
      out[o4 + 3] = 0.0;
    }
  }
  return { grid: out, fieldRes, zMin: hasDepth ? zMin : 0, zMax: hasDepth ? zMax : 1 };
}

/**
 * Compute per-cell charge q_BP and depth z into Float32Array[F * F * 4]:
 *   [q_BP, z_norm, 0, 0]
 * Balances total positive bitmap charge against `chargeFP * numParticles`.
 */
function buildChargeDepthGrid(sourceGrid, fieldRes, params) {
  const { numParticles, chargeFP, blankLevel, whiteRepulsion } = params;
  const n = fieldRes * fieldRes;
  const qz = new Float32Array(n * 4);

  let sumPosW = 0.0;
  for (let i = 0; i < n; i++) {
    const g = sourceGrid[i * 4];
    const valid = sourceGrid[i * 4 + 2];
    if (valid > 0.5 && g < blankLevel) {
      sumPosW += blankLevel - g;
    }
  }

  const totalCharge = chargeFP * numParticles;
  const chargeScale = sumPosW > 1e-6 ? totalCharge / sumPosW : 0.0;
  const avgCellCharge = totalCharge / Math.max(1, n);

  for (let i = 0; i < n; i++) {
    const g = sourceGrid[i * 4];
    const z = sourceGrid[i * 4 + 1];
    const valid = sourceGrid[i * 4 + 2];
    let q = 0.0;

    if (valid > 0.5 && g < blankLevel) {
      q = (blankLevel - g) * chargeScale;
    } else if (whiteRepulsion > 0.0) {
      // Negative charge repels free particles out of white / background zones
      q = -whiteRepulsion * avgCellCharge;
    }

    qz[i * 4] = q;
    qz[i * 4 + 1] = valid > 0.5 ? z : params.focus;
    qz[i * 4 + 2] = 0.0;
    qz[i * 4 + 3] = 0.0;
  }

  return qz;
}

/** Compute compact 2D texture dimensions for packing N particles in WebGL2. */
function particleTexDims(n) {
  const w = Math.min(256, Math.max(1, Math.ceil(Math.sqrt(n))));
  const h = Math.max(1, Math.ceil(n / w));
  return { w, h };
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 2. WebGL2 Backend (GPGPU Ping-Pong RGBA32F FBOs)
 * ═══════════════════════════════════════════════════════════════════════════ */

const GLSL_QUAD_VS = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 vUv;
void main() {
  vec2 p = POS[gl_VertexID];
  vUv = 0.5 * p + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const GLSL_FIELD_FS = `#version 300 es
precision highp float;
uniform sampler2D uQZTex;
uniform int uFieldRes;
uniform float uFocus;
uniform float uDofScale;
uniform float uSoftening;
in vec2 vUv;
out vec4 outField;

void main() {
  // Target point on [-1, 1]^2 (cell center)
  vec2 pos = vUv * 2.0 - 1.0;
  vec2 E = vec2(0.0);
  float eps2 = uSoftening * uSoftening;
  float invRes = 2.0 / float(uFieldRes);

  for (int y = 0; y < 256; y++) {
    if (y >= uFieldRes) break;
    float by = (float(y) + 0.5) * invRes - 1.0;
    float dy = by - pos.y;
    if (dy > 1.0) dy -= 2.0;
    else if (dy < -1.0) dy += 2.0;

    for (int x = 0; x < 256; x++) {
      if (x >= uFieldRes) break;
      vec2 qz = texelFetch(uQZTex, ivec2(x, y), 0).xy;
      float q = qz.x;
      if (abs(q) < 1e-8) continue;

      float bx = (float(x) + 0.5) * invRes - 1.0;
      float dx = bx - pos.x;
      if (dx > 1.0) dx -= 2.0;
      else if (dx < -1.0) dx += 2.0;

      float dd = abs(qz.y - uFocus);
      float s = uDofScale * dd;
      float r2 = dx * dx + dy * dy + s * s + eps2;
      float invR = inversesqrt(r2);
      float invR3 = invR * invR * invR;
      E += vec2(dx, dy) * (q * invR3);
    }
  }

  outField = vec4(E, 0.0, 1.0);
}`;

const GLSL_POS_FS = `#version 300 es
precision highp float;
uniform sampler2D uPosVelTex; // rg = p, ba = v
uniform sampler2D uAccTex;    // rg = a
uniform int uNumParticles;
uniform int uTexW;
uniform float uDt;
uniform float uDtt;
uniform float uDMax;
out vec4 outPosVel;

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int idx = coord.y * uTexW + coord.x;
  vec4 pv = texelFetch(uPosVelTex, coord, 0);
  if (idx >= uNumParticles) {
    outPosVel = pv;
    return;
  }

  vec2 pos = pv.xy;
  vec2 vel = pv.zw;
  vec2 acc = texelFetch(uAccTex, coord, 0).xy;

  vec2 dp = vel * uDt + 0.5 * acc * uDtt;
  float len = length(dp);
  if (len > uDMax) dp *= (uDMax / len);

  pos += dp;
  // Periodic wrap on [-1, 1] x [-1, 1]
  if (pos.x < -1.0) pos.x += 2.0;
  else if (pos.x > 1.0) pos.x -= 2.0;
  if (pos.y < -1.0) pos.y += 2.0;
  else if (pos.y > 1.0) pos.y -= 2.0;

  outPosVel = vec4(pos, vel);
}`;

const GLSL_ACC_FS = `#version 300 es
precision highp float;
uniform sampler2D uPosVelTex; // rg = p, ba = v
uniform sampler2D uAccTex;    // rg = old a
uniform sampler2D uFieldTex;  // rg = precomputed E_BP(x, y)
uniform int uNumParticles;
uniform int uTexW;
uniform int uTexH;
uniform float uChargeFP;
uniform float uDt2;
uniform float uVMax;
uniform float uSustain;
uniform float uSoftening;
uniform int uInitOnly;
uniform int uUseFire;
uniform float uFireAlpha;

layout(location = 0) out vec4 outPosVel;
layout(location = 1) out vec4 outAcc;

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int idx = coord.y * uTexW + coord.x;
  vec4 pv = texelFetch(uPosVelTex, coord, 0);
  if (idx >= uNumParticles) {
    outPosVel = pv;
    outAcc = vec4(0.0);
    return;
  }

  vec2 pos = pv.xy;
  vec2 oldVel = pv.zw;
  vec2 oldAcc = texelFetch(uAccTex, coord, 0).xy;

  // 1. Sample precomputed 2.5D bitmap electric field E_BP(pos)
  vec2 uv = 0.5 * pos + 0.5;
  vec2 acc = texture(uFieldTex, uv).xy;

  // 2. Inter-particle 2D Coulomb repulsion (periodic [-1, 1]^2)
  float eps2 = uSoftening * uSoftening;
  for (int ty = 0; ty < 256; ty++) {
    if (ty >= uTexH) break;
    for (int tx = 0; tx < 256; tx++) {
      if (tx >= uTexW) break;
      int j = ty * uTexW + tx;
      if (j >= uNumParticles) break;

      vec2 pj = texelFetch(uPosVelTex, ivec2(tx, ty), 0).xy;
      vec2 dp = pj - pos;
      if (dp.x > 1.0) dp.x -= 2.0;
      else if (dp.x < -1.0) dp.x += 2.0;
      if (dp.y > 1.0) dp.y -= 2.0;
      else if (dp.y < -1.0) dp.y += 2.0;

      float r2 = dot(dp, dp) + eps2;
      float invR = inversesqrt(r2);
      float invR3 = invR * invR * invR;
      acc -= dp * (uChargeFP * invR3);
    }
  }

  acc *= uChargeFP;

  vec2 vel = oldVel;
  if (uInitOnly == 0) {
    vel = uSustain * oldVel + uDt2 * (oldAcc + acc);
    if (uUseFire == 1) {
      float power = dot(vel, acc);
      if (power <= 0.0) {
        vel = vec2(0.0);
      } else {
        float accLen = length(acc);
        if (accLen > 1e-8) {
          vel = (1.0 - uFireAlpha) * vel + uFireAlpha * (length(vel) / accLen) * acc;
        }
      }
    }
    float len = length(vel);
    if (len > uVMax) vel *= (uVMax / len);
  }

  outPosVel = vec4(pos, vel);
  outAcc = vec4(acc, 0.0, 1.0);
}`;

/* ── v1.1.0 WebGL2 Mipmap Multilevel Summation Shaders (256 -> 4, 7 levels) ── */

const PYR_RES = [256, 128, 64, 32, 16, 8, 4];

const GLSL_SPLAT_VS = `#version 300 es
precision highp float;
uniform sampler2D uPosVelTex;
uniform int uTexW;
out vec4 vSplat;

void main() {
  int idx = gl_VertexID;
  ivec2 coord = ivec2(idx % uTexW, idx / uTexW);
  vec2 pos = texelFetch(uPosVelTex, coord, 0).xy;

  vec2 uv = clamp(0.5 * pos + 0.5, vec2(0.0), vec2(0.999999));
  ivec2 cell = clamp(ivec2(floor(uv * 256.0)), ivec2(0), ivec2(255));
  vec2 cellCenter = ((vec2(cell) + 0.5) / 256.0) * 2.0 - 1.0;

  vSplat = vec4(pos - cellCenter, 1.0, 0.0);
  gl_Position = vec4(cellCenter, 0.0, 1.0);
  gl_PointSize = 1.0;
}`;

const GLSL_SPLAT_FS = `#version 300 es
precision highp float;
in vec4 vSplat;
out vec4 outCell;
void main() {
  outCell = vSplat;
}`;

const GLSL_DOWNSAMPLE_FS = `#version 300 es
precision highp float;
uniform sampler2D uSrcTex;
uniform int uSrcRes;
out vec4 outCell;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float h = 2.0 / float(uSrcRes);
  vec4 acc = vec4(0.0);
  for (int oy = 0; oy < 2; oy++) {
    for (int ox = 0; ox < 2; ox++) {
      vec4 c = texelFetch(uSrcTex, p * 2 + ivec2(ox, oy), 0);
      vec2 delta = vec2(float(ox) - 0.5, float(oy) - 0.5) * h;
      acc.xy += c.xy + c.z * delta;
      acc.z += c.z;
    }
  }
  outCell = acc;
}`;

const GLSL_ACC_MIP_FS = `#version 300 es
precision highp float;
uniform sampler2D uPosVelTex;
uniform sampler2D uAccTex;
uniform sampler2D uFieldTex;
uniform sampler2D uPyr0;
uniform sampler2D uPyr1;
uniform sampler2D uPyr2;
uniform sampler2D uPyr3;
uniform sampler2D uPyr4;
uniform sampler2D uPyr5;
uniform sampler2D uPyr6;
uniform int uNumParticles;
uniform int uTexW;
uniform float uChargeFP;
uniform float uDt2;
uniform float uVMax;
uniform float uSustain;
uniform float uSoftening;
uniform int uInitOnly;
uniform int uUseFire;
uniform float uFireAlpha;

layout(location = 0) out vec4 outPosVel;
layout(location = 1) out vec4 outAcc;

vec2 evalPair(vec2 dp, float q, float eps2) {
  float r2 = dot(dp, dp) + eps2;
  float invR = inversesqrt(r2);
  float invR3 = invR * invR * invR;
  return -dp * (q * uChargeFP * invR3);
}

vec2 evalMonopole(vec2 pos, vec2 cellCenter, vec4 cell, float eps2, float h) {
  float q = cell.z;
  if (q < 1e-5) return vec2(0.0);
  vec2 centroidPos = cellCenter + cell.xy / q;
  vec2 dp = centroidPos - pos;
  if (dp.x > 1.0) dp.x -= 2.0;
  else if (dp.x < -1.0) dp.x += 2.0;
  if (dp.y > 1.0) dp.y -= 2.0;
  else if (dp.y < -1.0) dp.y += 2.0;

  // Smoothly split any coarse cell straddling the |dp| = 1.0 periodic antipode
  // across its opposite periodic image so no discontinuity line can trap particles.
  float band = max(h, 0.0625);
  float ax = abs(dp.x);
  float ay = abs(dp.y);
  if (ax <= 1.0 - band && ay <= 1.0 - band) {
    return evalPair(dp, q, eps2);
  }
  float wx = (ax > 1.0 - band) ? smoothstep(-band, band, 1.0 - ax) : 1.0;
  float wy = (ay > 1.0 - band) ? smoothstep(-band, band, 1.0 - ay) : 1.0;
  float dxAlt = dp.x - (dp.x >= 0.0 ? 2.0 : -2.0);
  float dyAlt = dp.y - (dp.y >= 0.0 ? 2.0 : -2.0);

  vec2 f = evalPair(dp, q * wx * wy, eps2);
  if (wx < 1.0) f += evalPair(vec2(dxAlt, dp.y), q * (1.0 - wx) * wy, eps2);
  if (wy < 1.0) f += evalPair(vec2(dp.x, dyAlt), q * wx * (1.0 - wy), eps2);
  if (wx < 1.0 && wy < 1.0) f += evalPair(vec2(dxAlt, dyAlt), q * (1.0 - wx) * (1.0 - wy), eps2);
  return f;
}

vec2 evalRing(sampler2D tex, int res, ivec2 C, vec2 pos, float eps2) {
  ivec2 P = C >> 1;
  float h = 2.0 / float(res);
  int mask = res - 1;
  vec2 f = vec2(0.0);
  for (int oy = -2; oy <= 3; oy++) {
    int uy = P.y * 2 + oy;
    int dy = uy - C.y;
    for (int ox = -2; ox <= 3; ox++) {
      int ux = P.x * 2 + ox;
      int dx = ux - C.x;
      if (abs(dx) <= 1 && abs(dy) <= 1) continue;
      ivec2 w = ivec2((ux + res) & mask, (uy + res) & mask);
      vec4 cell = texelFetch(tex, w, 0);
      vec2 center = (vec2(w) + 0.5) * h - 1.0;
      f += evalMonopole(pos, center, cell, eps2, h);
    }
  }
  return f;
}

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  int idx = coord.y * uTexW + coord.x;
  vec4 pv = texelFetch(uPosVelTex, coord, 0);
  if (idx >= uNumParticles) {
    outPosVel = pv;
    outAcc = vec4(0.0);
    return;
  }

  vec2 pos = pv.xy;
  vec2 oldVel = pv.zw;
  vec2 oldAcc = texelFetch(uAccTex, coord, 0).xy;

  // 1. Precomputed 2.5D bitmap electric field E_BP(pos)
  vec2 uv = 0.5 * pos + 0.5;
  vec2 acc = texture(uFieldTex, uv).xy;

  // 2. O(1) Mipmap Multilevel Summation (exact 178-cell periodic FMM interaction list)
  float eps2 = uSoftening * uSoftening;
  vec2 uvc = clamp(uv, vec2(0.0), vec2(0.999999));
  ivec2 C0 = clamp(ivec2(floor(uvc * 256.0)), ivec2(0), ivec2(255));

  // Level 0 (256x256): full 6x6 block of parent P1's 3x3 neighborhood (36 cells), subtracting self
  {
    ivec2 P1 = C0 >> 1;
    float h0 = 2.0 / 256.0;
    for (int oy = -2; oy <= 3; oy++) {
      int wy = (P1.y * 2 + oy + 256) & 255;
      for (int ox = -2; ox <= 3; ox++) {
        int wx = (P1.x * 2 + ox + 256) & 255;
        vec4 cell = texelFetch(uPyr0, ivec2(wx, wy), 0);
        vec2 center = (vec2(wx, wy) + 0.5) * h0 - 1.0;
        if (wx == C0.x && wy == C0.y) {
          cell.z -= 1.0;
          cell.xy -= (pos - center);
        }
        acc += evalMonopole(pos, center, cell, eps2, h0);
      }
    }
  }

  // Levels 1..4 (128, 64, 32, 16): 27-cell interaction rings
  acc += evalRing(uPyr1, 128, C0 >> 1, pos, eps2);
  acc += evalRing(uPyr2,  64, C0 >> 2, pos, eps2);
  acc += evalRing(uPyr3,  32, C0 >> 3, pos, eps2);
  acc += evalRing(uPyr4,  16, C0 >> 4, pos, eps2);

  // Level 5 (8x8): all 55 remaining periodic cells outside C5's 3x3 neighborhood
  // (avoids collapsing large clusters into coarse 4x4 monopoles)
  {
    ivec2 C5 = C0 >> 5;
    float h5 = 0.25;
    for (int wy = 0; wy < 8; wy++) {
      int dy = (wy - C5.y + 8) & 7;
      for (int wx = 0; wx < 8; wx++) {
        int dx = (wx - C5.x + 8) & 7;
        if ((dx <= 1 || dx == 7) && (dy <= 1 || dy == 7)) continue;
        vec4 cell = texelFetch(uPyr5, ivec2(wx, wy), 0);
        vec2 center = (vec2(wx, wy) + 0.5) * h5 - 1.0;
        acc += evalMonopole(pos, center, cell, eps2, h5);
      }
    }
  }

  acc *= uChargeFP;

  vec2 vel = oldVel;
  if (uInitOnly == 0) {
    vel = uSustain * oldVel + uDt2 * (oldAcc + acc);
    if (uUseFire == 1) {
      float power = dot(vel, acc);
      if (power <= 0.0) {
        vel = vec2(0.0);
      } else {
        float accLen = length(acc);
        if (accLen > 1e-8) {
          vel = (1.0 - uFireAlpha) * vel + uFireAlpha * (length(vel) / accLen) * acc;
        }
      }
    }
    float len = length(vel);
    if (len > uVMax) vel *= (uVMax / len);
  }

  outPosVel = vec4(pos, vel);
  outAcc = vec4(acc, 0.0, 1.0);
}`;

class WebGL2StippleBackend {
  constructor() {
    this.name = 'webgl2';
    this.canvas = null;
    this.gl = null;
    this.vao = null;
    this.progField = null;
    this.progPos = null;
    this.progAcc = null;
    this.progSplat = null;
    this.progDown = null;
    this.progAccMip = null;
    this.pyrTex = [];
    this.pyrFbo = [];
    this.fieldRes = 0;
    this.qzTex = null;
    this.fieldTex = null;
    this.fieldFbo = null;
    this.texW = 0;
    this.texH = 0;
    this.numParticles = 0;
    this.pvTex = [null, null];
    this.accTex = [null, null];
    this.pvMidTex = null;
    this.posFbo = null;
    this.accFbo = [null, null];
    this.readIdx = 0;
  }

  async init() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = 16;
    this.canvas.height = 16;
    const gl = this.canvas.getContext('webgl2', {
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
    });
    if (!gl) throw new Error('WebGL2 context unavailable');
    if (!gl.getExtension('EXT_color_buffer_float')) {
      throw new Error('WebGL2 EXT_color_buffer_float extension required');
    }
    this.hasLinearFloat = !!gl.getExtension('OES_texture_float_linear');
    this.hasFloatBlend = !!gl.getExtension('EXT_float_blend');
    this.gl = gl;
    this.vao = gl.createVertexArray();
    this.progField = this._createProgram(GLSL_QUAD_VS, GLSL_FIELD_FS);
    this.progPos = this._createProgram(GLSL_QUAD_VS, GLSL_POS_FS);
    this.progAcc = this._createProgram(GLSL_QUAD_VS, GLSL_ACC_FS);
    this.progSplat = this._createProgram(GLSL_SPLAT_VS, GLSL_SPLAT_FS);
    this.progDown = this._createProgram(GLSL_QUAD_VS, GLSL_DOWNSAMPLE_FS);
    this.progAccMip = this._createProgram(GLSL_QUAD_VS, GLSL_ACC_MIP_FS);

    // Pre-allocate 7-level monopole pyramid (256 -> 4) for O(N) multilevel summation
    const splatFmt = this.hasFloatBlend ? gl.RGBA32F : gl.RGBA16F;
    const splatType = this.hasFloatBlend ? gl.FLOAT : gl.HALF_FLOAT;
    this.pyrTex = [];
    this.pyrFbo = [];
    for (let l = 0; l < PYR_RES.length; l++) {
      const r = PYR_RES[l];
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(
        gl.TEXTURE_2D, 0,
        l === 0 ? splatFmt : gl.RGBA32F,
        r, r, 0,
        gl.RGBA,
        l === 0 ? splatType : gl.FLOAT,
        null
      );
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      this.pyrTex.push(tex);
      this.pyrFbo.push(fbo);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _compile(type, src) {
    const gl = this.gl;
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(s);
      gl.deleteShader(s);
      throw new Error(`WebGL2 shader compile error: ${log}`);
    }
    return s;
  }

  _createProgram(vsSrc, fsSrc) {
    const gl = this.gl;
    const vs = this._compile(gl.VERTEX_SHADER, vsSrc);
    const fs = this._compile(gl.FRAGMENT_SHADER, fsSrc);
    const p = gl.createProgram();
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(p);
      gl.deleteProgram(p);
      throw new Error(`WebGL2 program link error: ${log}`);
    }
    return p;
  }

  _makeFloatTex(w, h, data, linearWrap = false) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, data);
    const filter = linearWrap && this.hasLinearFloat ? gl.LINEAR : gl.NEAREST;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    const wrap = linearWrap ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
    return t;
  }

  updateField(qzGrid, fieldRes, params) {
    const gl = this.gl;
    if (this.fieldRes !== fieldRes) {
      if (this.qzTex) gl.deleteTexture(this.qzTex);
      if (this.fieldTex) gl.deleteTexture(this.fieldTex);
      if (this.fieldFbo) gl.deleteFramebuffer(this.fieldFbo);
      this.fieldRes = fieldRes;
      this.qzTex = this._makeFloatTex(fieldRes, fieldRes, qzGrid, false);
      this.fieldTex = this._makeFloatTex(fieldRes, fieldRes, null, true);
      this.fieldFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fieldFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.fieldTex, 0);
    } else {
      gl.bindTexture(gl.TEXTURE_2D, this.qzTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, fieldRes, fieldRes, gl.RGBA, gl.FLOAT, qzGrid);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fieldFbo);
    gl.viewport(0, 0, fieldRes, fieldRes);
    gl.useProgram(this.progField);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.qzTex);
    gl.uniform1i(gl.getUniformLocation(this.progField, 'uQZTex'), 0);
    gl.uniform1i(gl.getUniformLocation(this.progField, 'uFieldRes'), fieldRes);
    gl.uniform1f(gl.getUniformLocation(this.progField, 'uFocus'), params.focus);
    gl.uniform1f(gl.getUniformLocation(this.progField, 'uDofScale'), params.dofScale);
    gl.uniform1f(gl.getUniformLocation(this.progField, 'uSoftening'), params.softening);

    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  uploadParticles(p, v, a, numParticles) {
    const gl = this.gl;
    const { w, h } = particleTexDims(numParticles);
    const pvData = new Float32Array(w * h * 4);
    const aData = new Float32Array(w * h * 4);
    for (let i = 0; i < numParticles; i++) {
      pvData[i * 4] = p[i * 2];
      pvData[i * 4 + 1] = p[i * 2 + 1];
      pvData[i * 4 + 2] = v[i * 2];
      pvData[i * 4 + 3] = v[i * 2 + 1];
      aData[i * 4] = a[i * 2];
      aData[i * 4 + 1] = a[i * 2 + 1];
    }

    this._freeParticleResources();
    this.texW = w;
    this.texH = h;
    this.numParticles = numParticles;
    this.readIdx = 0;

    this.pvMidTex = this._makeFloatTex(w, h, null, false);
    this.posFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.posFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.pvMidTex, 0);

    for (let k = 0; k < 2; k++) {
      this.pvTex[k] = this._makeFloatTex(w, h, k === 0 ? pvData : null, false);
      this.accTex[k] = this._makeFloatTex(w, h, k === 0 ? aData : null, false);

      this.accFbo[k] = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.accFbo[k]);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.pvTex[k], 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this.accTex[k], 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _buildPyramid(pvSrcTex) {
    const gl = this.gl;
    gl.bindVertexArray(this.vao);

    // Level 0 (256x256): clear and additive-splat all particles as GL_POINTS
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pyrFbo[0]);
    gl.viewport(0, 0, 256, 256);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.useProgram(this.progSplat);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, pvSrcTex);
    gl.uniform1i(gl.getUniformLocation(this.progSplat, 'uPosVelTex'), 0);
    gl.uniform1i(gl.getUniformLocation(this.progSplat, 'uTexW'), this.texW);
    gl.drawArrays(gl.POINTS, 0, this.numParticles);
    gl.disable(gl.BLEND);

    // Levels 1..6 (128 -> 4): exact 2x2 monopole center-of-charge reduction
    gl.useProgram(this.progDown);
    const locSrcTex = gl.getUniformLocation(this.progDown, 'uSrcTex');
    const locSrcRes = gl.getUniformLocation(this.progDown, 'uSrcRes');
    for (let l = 1; l < PYR_RES.length; l++) {
      const dstRes = PYR_RES[l];
      const srcRes = PYR_RES[l - 1];
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.pyrFbo[l]);
      gl.viewport(0, 0, dstRes, dstRes);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.pyrTex[l - 1]);
      gl.uniform1i(locSrcTex, 0);
      gl.uniform1i(locSrcRes, srcRes);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
  }

  _runAccPass(pvSrcTex, accSrcTex, dst, params, initOnly) {
    const gl = this.gl;
    const useMipmap = params.solver !== 'exact';
    if (useMipmap) {
      this._buildPyramid(pvSrcTex);
    }

    const prog = useMipmap ? this.progAccMip : this.progAcc;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.accFbo[dst]);
    gl.viewport(0, 0, this.texW, this.texH);
    gl.useProgram(prog);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, pvSrcTex);
    gl.uniform1i(gl.getUniformLocation(prog, 'uPosVelTex'), 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, accSrcTex);
    gl.uniform1i(gl.getUniformLocation(prog, 'uAccTex'), 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.fieldTex);
    gl.uniform1i(gl.getUniformLocation(prog, 'uFieldTex'), 2);

    if (useMipmap) {
      for (let l = 0; l < PYR_RES.length; l++) {
        gl.activeTexture(gl.TEXTURE3 + l);
        gl.bindTexture(gl.TEXTURE_2D, this.pyrTex[l]);
        gl.uniform1i(gl.getUniformLocation(prog, `uPyr${l}`), 3 + l);
      }
    } else {
      gl.uniform1i(gl.getUniformLocation(prog, 'uTexH'), this.texH);
    }

    gl.uniform1i(gl.getUniformLocation(prog, 'uNumParticles'), this.numParticles);
    gl.uniform1i(gl.getUniformLocation(prog, 'uTexW'), this.texW);
    gl.uniform1f(gl.getUniformLocation(prog, 'uChargeFP'), params.chargeFP);
    gl.uniform1f(gl.getUniformLocation(prog, 'uDt2'), 0.5 * params.dt);
    gl.uniform1f(gl.getUniformLocation(prog, 'uVMax'), params.dMax / params.dt);
    gl.uniform1f(gl.getUniformLocation(prog, 'uSustain'), params.sustain);
    gl.uniform1f(gl.getUniformLocation(prog, 'uSoftening'), params.softening);
    gl.uniform1i(gl.getUniformLocation(prog, 'uInitOnly'), initOnly ? 1 : 0);
    gl.uniform1i(gl.getUniformLocation(prog, 'uUseFire'), params.integrator === 'fire' ? 1 : 0);
    gl.uniform1f(gl.getUniformLocation(prog, 'uFireAlpha'), params.fireAlpha ?? 0.15);

    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.readIdx = dst;
  }

  async initAcceleration(params) {
    const src = this.readIdx;
    this._runAccPass(this.pvTex[src], this.accTex[src], 1 - src, params, true);
    this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, null);
  }

  async step(steps, params) {
    const gl = this.gl;
    const dt = params.dt;
    const dtt = dt * dt;
    gl.bindVertexArray(this.vao);

    for (let s = 0; s < steps; s++) {
      // Pass 1: Position update (pvTex[src] + accTex[src] -> pvMidTex)
      const src = this.readIdx;
      const dst = 1 - src;
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.posFbo);
      gl.viewport(0, 0, this.texW, this.texH);
      gl.useProgram(this.progPos);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.pvTex[src]);
      gl.uniform1i(gl.getUniformLocation(this.progPos, 'uPosVelTex'), 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.accTex[src]);
      gl.uniform1i(gl.getUniformLocation(this.progPos, 'uAccTex'), 1);

      gl.uniform1i(gl.getUniformLocation(this.progPos, 'uNumParticles'), this.numParticles);
      gl.uniform1i(gl.getUniformLocation(this.progPos, 'uTexW'), this.texW);
      gl.uniform1f(gl.getUniformLocation(this.progPos, 'uDt'), dt);
      gl.uniform1f(gl.getUniformLocation(this.progPos, 'uDtt'), dtt);
      gl.uniform1f(gl.getUniformLocation(this.progPos, 'uDMax'), params.dMax);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // Pass 2: Acceleration & Velocity update (pvMidTex + accTex[src] -> pvTex[dst], accTex[dst])
      this._runAccPass(this.pvMidTex, this.accTex[src], dst, params, false);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  async readState() {
    const gl = this.gl;
    const n = this.numParticles;
    const pvBuf = new Float32Array(this.texW * this.texH * 4);
    const aBuf = new Float32Array(this.texW * this.texH * 4);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.accFbo[this.readIdx]);
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    gl.readPixels(0, 0, this.texW, this.texH, gl.RGBA, gl.FLOAT, pvBuf);
    gl.readBuffer(gl.COLOR_ATTACHMENT1);
    gl.readPixels(0, 0, this.texW, this.texH, gl.RGBA, gl.FLOAT, aBuf);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    const p = new Float32Array(n * 2);
    const v = new Float32Array(n * 2);
    const a = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      p[i * 2] = pvBuf[i * 4];
      p[i * 2 + 1] = pvBuf[i * 4 + 1];
      v[i * 2] = pvBuf[i * 4 + 2];
      v[i * 2 + 1] = pvBuf[i * 4 + 3];
      a[i * 2] = aBuf[i * 4];
      a[i * 2 + 1] = aBuf[i * 4 + 1];
    }
    return { p, v, a };
  }

  _freeParticleResources() {
    const gl = this.gl;
    if (!gl) return;
    if (this.pvMidTex) gl.deleteTexture(this.pvMidTex);
    if (this.posFbo) gl.deleteFramebuffer(this.posFbo);
    this.pvMidTex = this.posFbo = null;
    for (let k = 0; k < 2; k++) {
      if (this.pvTex[k]) gl.deleteTexture(this.pvTex[k]);
      if (this.accTex[k]) gl.deleteTexture(this.accTex[k]);
      if (this.accFbo[k]) gl.deleteFramebuffer(this.accFbo[k]);
      this.pvTex[k] = this.accTex[k] = this.accFbo[k] = null;
    }
  }

  dispose() {
    const gl = this.gl;
    if (!gl) return;
    this._freeParticleResources();
    for (let l = 0; l < this.pyrTex.length; l++) {
      if (this.pyrTex[l]) gl.deleteTexture(this.pyrTex[l]);
      if (this.pyrFbo[l]) gl.deleteFramebuffer(this.pyrFbo[l]);
    }
    this.pyrTex = [];
    this.pyrFbo = [];
    if (this.qzTex) gl.deleteTexture(this.qzTex);
    if (this.fieldTex) gl.deleteTexture(this.fieldTex);
    if (this.fieldFbo) gl.deleteFramebuffer(this.fieldFbo);
    if (this.progField) gl.deleteProgram(this.progField);
    if (this.progPos) gl.deleteProgram(this.progPos);
    if (this.progAcc) gl.deleteProgram(this.progAcc);
    if (this.progSplat) gl.deleteProgram(this.progSplat);
    if (this.progDown) gl.deleteProgram(this.progDown);
    if (this.progAccMip) gl.deleteProgram(this.progAccMip);
    if (this.vao) gl.deleteVertexArray(this.vao);
    const lose = gl.getExtension('WEBGL_lose_context');
    if (lose) lose.loseContext();
    this.gl = null;
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 3. WebGPU Backend (Native WGSL Compute Shaders + Shared-Memory Tiling)
 * ═══════════════════════════════════════════════════════════════════════════ */

const WGSL_FIELD_CS = /* wgsl */ `
struct FieldUniforms {
  fieldRes  : u32,
  focus     : f32,
  dofScale  : f32,
  softening : f32,
};

@group(0) @binding(0) var<uniform> u : FieldUniforms;
@group(0) @binding(1) var<storage, read> qzBuf : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fieldBuf : array<vec2<f32>>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let res = u.fieldRes;
  if (gid.x >= res || gid.y >= res) { return; }

  let invRes = 2.0 / f32(res);
  let pos = vec2<f32>((f32(gid.x) + 0.5) * invRes - 1.0, (f32(gid.y) + 0.5) * invRes - 1.0);
  let eps2 = u.softening * u.softening;
  var E = vec2<f32>(0.0, 0.0);

  for (var y : u32 = 0u; y < res; y = y + 1u) {
    let by = (f32(y) + 0.5) * invRes - 1.0;
    var dy = by - pos.y;
    if (dy > 1.0) { dy -= 2.0; }
    else if (dy < -1.0) { dy += 2.0; }
    let row = y * res;

    for (var x : u32 = 0u; x < res; x = x + 1u) {
      let qz = qzBuf[row + x];
      let q = qz.x;
      if (abs(q) < 1e-8) { continue; }

      let bx = (f32(x) + 0.5) * invRes - 1.0;
      var dx = bx - pos.x;
      if (dx > 1.0) { dx -= 2.0; }
      else if (dx < -1.0) { dx += 2.0; }

      let dd = abs(qz.y - u.focus);
      let s = u.dofScale * dd;
      let r2 = dx * dx + dy * dy + s * s + eps2;
      let invR = inverseSqrt(r2);
      let invR3 = invR * invR * invR;
      E += vec2<f32>(dx, dy) * (q * invR3);
    }
  }

  fieldBuf[gid.y * res + gid.x] = E;
}
`;

const WGSL_POS_CS = /* wgsl */ `
struct PosUniforms {
  numParticles : u32,
  dt           : f32,
  dtt          : f32,
  dMax         : f32,
};

@group(0) @binding(0) var<uniform> u : PosUniforms;
@group(0) @binding(1) var<storage, read_write> pBuf : array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> vBuf : array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> aBuf : array<vec2<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let idx = gid.x;
  if (idx >= u.numParticles) { return; }

  var pos = pBuf[idx];
  var dp = vBuf[idx] * u.dt + 0.5 * aBuf[idx] * u.dtt;
  let len = length(dp);
  if (len > u.dMax) {
    dp *= (u.dMax / len);
  }

  pos += dp;
  if (pos.x < -1.0) { pos.x += 2.0; }
  else if (pos.x > 1.0) { pos.x -= 2.0; }
  if (pos.y < -1.0) { pos.y += 2.0; }
  else if (pos.y > 1.0) { pos.y -= 2.0; }

  pBuf[idx] = pos;
}
`;

const WGSL_ACC_CS = /* wgsl */ `
struct AccUniforms {
  numParticles : u32,
  fieldRes     : u32,
  initOnly     : u32,
  useFire      : u32,
  chargeFP     : f32,
  dt2          : f32,
  vMax         : f32,
  sustain      : f32,
  softening    : f32,
  fireAlpha    : f32,
  pad2         : f32,
  pad3         : f32,
};

@group(0) @binding(0) var<uniform> u : AccUniforms;
@group(0) @binding(1) var<storage, read> pBuf : array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> vBuf : array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> aBuf : array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> fieldBuf : array<vec2<f32>>;

var<workgroup> shMem : array<vec2<f32>, 256>;

fn sampleFieldPeriodic(pos : vec2<f32>, res : u32) -> vec2<f32> {
  let rf = f32(res);
  let fx = fract(0.5 * pos.x + 0.5) * rf - 0.5;
  let fy = fract(0.5 * pos.y + 0.5) * rf - 0.5;
  let ix0 = i32(floor(fx));
  let iy0 = i32(floor(fy));
  let tx = fx - f32(ix0);
  let ty = fy - f32(iy0);

  let ri = i32(res);
  let x0 = u32((ix0 % ri + ri) % ri);
  let y0 = u32((iy0 % ri + ri) % ri);
  let x1 = (x0 + 1u) % res;
  let y1 = (y0 + 1u) % res;

  let c00 = fieldBuf[y0 * res + x0];
  let c10 = fieldBuf[y0 * res + x1];
  let c01 = fieldBuf[y1 * res + x0];
  let c11 = fieldBuf[y1 * res + x1];
  return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid : vec3<u32>,
  @builtin(local_invocation_index) lid : u32
) {
  let n = u.numParticles;
  let idx = gid.x;
  let isActive = idx < n;
  let pos = select(vec2<f32>(0.0, 0.0), pBuf[min(idx, n - 1u)], isActive);

  // 1. Sample precomputed 2.5D bitmap electric field
  var acc = select(vec2<f32>(0.0, 0.0), sampleFieldPeriodic(pos, u.fieldRes), isActive);

  // 2. Inter-particle 2D Coulomb repulsion with workgroup shared-memory tiling
  let eps2 = u.softening * u.softening;
  var tile : u32 = 0u;
  loop {
    if (tile >= n) { break; }
    let srcIdx = tile + lid;
    shMem[lid] = select(vec2<f32>(0.0, 0.0), pBuf[min(srcIdx, n - 1u)], srcIdx < n);
    workgroupBarrier();

    if (isActive) {
      let tileEnd = min(256u, n - tile);
      for (var i : u32 = 0u; i < tileEnd; i = i + 1u) {
        var dp = shMem[i] - pos;
        if (dp.x > 1.0) { dp.x -= 2.0; }
        else if (dp.x < -1.0) { dp.x += 2.0; }
        if (dp.y > 1.0) { dp.y -= 2.0; }
        else if (dp.y < -1.0) { dp.y += 2.0; }

        let r2 = dot(dp, dp) + eps2;
        let invR = inverseSqrt(r2);
        let invR3 = invR * invR * invR;
        acc -= dp * (u.chargeFP * invR3);
      }
    }

    workgroupBarrier();
    tile += 256u;
  }

  if (!isActive) { return; }

  acc *= u.chargeFP;

  if (u.initOnly == 0u) {
    var vel = u.sustain * vBuf[idx] + u.dt2 * (aBuf[idx] + acc);
    if (u.useFire == 1u) {
      let power = dot(vel, acc);
      if (power <= 0.0) {
        vel = vec2<f32>(0.0, 0.0);
      } else {
        let accLen = length(acc);
        if (accLen > 1e-8) {
          vel = (1.0 - u.fireAlpha) * vel + u.fireAlpha * (length(vel) / accLen) * acc;
        }
      }
    }
    let len = length(vel);
    if (len > u.vMax) {
      vel *= (u.vMax / len);
    }
    vBuf[idx] = vel;
  }
  aBuf[idx] = acc;
}
`;

/* ── v1.1.0 WebGPU Mipmap Multilevel Summation Compute Shaders ── */

// Pyramid flat layout offsets in vec4<f32> elements: 256^2, 128^2, 64^2, 32^2, 16^2, 8^2, 4^2
const PYR_OFFSETS = [0, 65536, 81920, 86016, 87040, 87296, 87360];
const PYR_TOTAL_CELLS = 87376;

const WGSL_SPLAT_CS = /* wgsl */ `
struct SplatUniforms {
  numParticles : u32,
  pad0 : u32,
  pad1 : u32,
  pad2 : u32,
};

@group(0) @binding(0) var<uniform> u : SplatUniforms;
@group(0) @binding(1) var<storage, read> pBuf : array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> atomicGrid : array<atomic<i32>>;

const FIXED_SCALE : f32 = 1048576.0; // 2^20

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let idx = gid.x;
  if (idx >= u.numParticles) { return; }

  let pos = pBuf[idx];
  let uv = clamp(0.5 * pos + 0.5, vec2<f32>(0.0), vec2<f32>(0.999999));
  let cell = clamp(vec2<u32>(floor(uv * 256.0)), vec2<u32>(0u), vec2<u32>(255u));
  let center = ((vec2<f32>(cell) + 0.5) / 256.0) * 2.0 - 1.0;
  let off = pos - center;

  let base = (cell.y * 256u + cell.x) * 4u;
  atomicAdd(&atomicGrid[base + 0u], i32(round(off.x * FIXED_SCALE)));
  atomicAdd(&atomicGrid[base + 1u], i32(round(off.y * FIXED_SCALE)));
  atomicAdd(&atomicGrid[base + 2u], 1);
}
`;

const WGSL_CONVERT_CS = /* wgsl */ `
@group(0) @binding(0) var<storage, read> atomicGrid : array<i32>;
@group(0) @binding(1) var<storage, read_write> pyrBuf : array<vec4<f32>>;

const INV_FIXED_SCALE : f32 = 1.0 / 1048576.0;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let idx = gid.x;
  if (idx >= 65536u) { return; }
  let base = idx * 4u;
  let ox = f32(atomicGrid[base + 0u]) * INV_FIXED_SCALE;
  let oy = f32(atomicGrid[base + 1u]) * INV_FIXED_SCALE;
  let q  = f32(atomicGrid[base + 2u]);
  pyrBuf[idx] = vec4<f32>(ox, oy, q, 0.0);
}
`;

const WGSL_DOWNSAMPLE_CS = /* wgsl */ `
struct DownUniforms {
  srcRes    : u32,
  dstRes    : u32,
  srcOffset : u32,
  dstOffset : u32,
};

@group(0) @binding(0) var<uniform> u : DownUniforms;
@group(0) @binding(1) var<storage, read_write> pyrBuf : array<vec4<f32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  if (gid.x >= u.dstRes || gid.y >= u.dstRes) { return; }
  let h = 2.0 / f32(u.srcRes);
  var acc = vec4<f32>(0.0);
  for (var oy : u32 = 0u; oy < 2u; oy = oy + 1u) {
    let sy = gid.y * 2u + oy;
    for (var ox : u32 = 0u; ox < 2u; ox = ox + 1u) {
      let sx = gid.x * 2u + ox;
      let c = pyrBuf[u.srcOffset + sy * u.srcRes + sx];
      let delta = vec2<f32>(f32(ox) - 0.5, f32(oy) - 0.5) * h;
      acc.x += c.x + c.z * delta.x;
      acc.y += c.y + c.z * delta.y;
      acc.z += c.z;
    }
  }
  pyrBuf[u.dstOffset + gid.y * u.dstRes + gid.x] = acc;
}
`;

const WGSL_ACC_MIP_CS = /* wgsl */ `
struct AccUniforms {
  numParticles : u32,
  fieldRes     : u32,
  initOnly     : u32,
  useFire      : u32,
  chargeFP     : f32,
  dt2          : f32,
  vMax         : f32,
  sustain      : f32,
  softening    : f32,
  fireAlpha    : f32,
  pad2         : f32,
  pad3         : f32,
};

@group(0) @binding(0) var<uniform> u : AccUniforms;
@group(0) @binding(1) var<storage, read> pBuf : array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> vBuf : array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> aBuf : array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> fieldBuf : array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> pyrBuf : array<vec4<f32>>;

fn sampleFieldPeriodic(pos : vec2<f32>, res : u32) -> vec2<f32> {
  let rf = f32(res);
  let fx = fract(0.5 * pos.x + 0.5) * rf - 0.5;
  let fy = fract(0.5 * pos.y + 0.5) * rf - 0.5;
  let ix0 = i32(floor(fx));
  let iy0 = i32(floor(fy));
  let tx = fx - f32(ix0);
  let ty = fy - f32(iy0);

  let ri = i32(res);
  let x0 = u32((ix0 % ri + ri) % ri);
  let y0 = u32((iy0 % ri + ri) % ri);
  let x1 = (x0 + 1u) % res;
  let y1 = (y0 + 1u) % res;

  let c00 = fieldBuf[y0 * res + x0];
  let c10 = fieldBuf[y0 * res + x1];
  let c01 = fieldBuf[y1 * res + x0];
  let c11 = fieldBuf[y1 * res + x1];
  return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn evalPair(dp : vec2<f32>, q : f32, eps2 : f32) -> vec2<f32> {
  let r2 = dot(dp, dp) + eps2;
  let invR = inverseSqrt(r2);
  let invR3 = invR * invR * invR;
  return -dp * (q * u.chargeFP * invR3);
}

fn evalMonopole(pos : vec2<f32>, cellCenter : vec2<f32>, cell : vec4<f32>, eps2 : f32, h : f32) -> vec2<f32> {
  let q = cell.z;
  if (q < 1e-5) { return vec2<f32>(0.0, 0.0); }
  let centroidPos = cellCenter + cell.xy / q;
  var dp = centroidPos - pos;
  if (dp.x > 1.0) { dp.x -= 2.0; }
  else if (dp.x < -1.0) { dp.x += 2.0; }
  if (dp.y > 1.0) { dp.y -= 2.0; }
  else if (dp.y < -1.0) { dp.y += 2.0; }

  // Smoothly split any coarse cell straddling the |dp| = 1.0 periodic antipode
  // across its opposite periodic image so no discontinuity line can trap particles.
  let band = max(h, 0.0625);
  let ax = abs(dp.x);
  let ay = abs(dp.y);
  if (ax <= 1.0 - band && ay <= 1.0 - band) {
    return evalPair(dp, q, eps2);
  }
  let wx = select(1.0, smoothstep(-band, band, 1.0 - ax), ax > 1.0 - band);
  let wy = select(1.0, smoothstep(-band, band, 1.0 - ay), ay > 1.0 - band);
  let dxAlt = dp.x - select(-2.0, 2.0, dp.x >= 0.0);
  let dyAlt = dp.y - select(-2.0, 2.0, dp.y >= 0.0);

  var f = evalPair(dp, q * wx * wy, eps2);
  if (wx < 1.0) { f += evalPair(vec2<f32>(dxAlt, dp.y), q * (1.0 - wx) * wy, eps2); }
  if (wy < 1.0) { f += evalPair(vec2<f32>(dp.x, dyAlt), q * wx * (1.0 - wy), eps2); }
  if (wx < 1.0 && wy < 1.0) { f += evalPair(vec2<f32>(dxAlt, dyAlt), q * (1.0 - wx) * (1.0 - wy), eps2); }
  return f;
}

fn evalRing(offset : u32, res : u32, C : vec2<i32>, pos : vec2<f32>, eps2 : f32) -> vec2<f32> {
  let P = vec2<i32>(C.x >> 1u, C.y >> 1u);
  let ri = i32(res);
  let mask = ri - 1;
  let h = 2.0 / f32(res);
  var f = vec2<f32>(0.0, 0.0);
  for (var oy : i32 = -2; oy <= 3; oy = oy + 1) {
    let uy = P.y * 2 + oy;
    let dy = uy - C.y;
    for (var ox : i32 = -2; ox <= 3; ox = ox + 1) {
      let ux = P.x * 2 + ox;
      let dx = ux - C.x;
      if (abs(dx) <= 1 && abs(dy) <= 1) { continue; }
      let wx = u32((ux + ri) & mask);
      let wy = u32((uy + ri) & mask);
      let cell = pyrBuf[offset + wy * res + wx];
      let center = (vec2<f32>(f32(wx), f32(wy)) + 0.5) * h - 1.0;
      f += evalMonopole(pos, center, cell, eps2, h);
    }
  }
  return f;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let idx = gid.x;
  if (idx >= u.numParticles) { return; }

  let pos = pBuf[idx];
  var acc = sampleFieldPeriodic(pos, u.fieldRes);
  let eps2 = u.softening * u.softening;

  let uvc = clamp(0.5 * pos + 0.5, vec2<f32>(0.0), vec2<f32>(0.999999));
  let C0 = clamp(vec2<i32>(floor(uvc * 256.0)), vec2<i32>(0), vec2<i32>(255));

  // Level 0 (256x256): 6x6 cells of P1's 3x3 neighborhood, subtracting self
  let P1 = vec2<i32>(C0.x >> 1u, C0.y >> 1u);
  let h0 = 2.0 / 256.0;
  for (var oy : i32 = -2; oy <= 3; oy = oy + 1) {
    let wy = (P1.y * 2 + oy + 256) & 255;
    for (var ox : i32 = -2; ox <= 3; ox = ox + 1) {
      let wx = (P1.x * 2 + ox + 256) & 255;
      var cell = pyrBuf[u32(wy) * 256u + u32(wx)];
      let center = (vec2<f32>(f32(wx), f32(wy)) + 0.5) * h0 - 1.0;
      if (wx == C0.x && wy == C0.y) {
        cell.z -= 1.0;
        cell.x -= (pos.x - center.x);
        cell.y -= (pos.y - center.y);
      }
      acc += evalMonopole(pos, center, cell, eps2, h0);
    }
  }

  // Levels 1..4 (128, 64, 32, 16)
  acc += evalRing(65536u, 128u, vec2<i32>(C0.x >> 1u, C0.y >> 1u), pos, eps2);
  acc += evalRing(81920u,  64u, vec2<i32>(C0.x >> 2u, C0.y >> 2u), pos, eps2);
  acc += evalRing(86016u,  32u, vec2<i32>(C0.x >> 3u, C0.y >> 3u), pos, eps2);
  acc += evalRing(87040u,  16u, vec2<i32>(C0.x >> 4u, C0.y >> 4u), pos, eps2);

  // Level 5 (8x8): all 55 remaining periodic cells outside C5's 3x3 neighborhood
  let C5 = vec2<i32>(C0.x >> 5u, C0.y >> 5u);
  let h5 = 0.25;
  for (var wy : i32 = 0; wy < 8; wy = wy + 1) {
    let dy = (wy - C5.y + 8) & 7;
    for (var wx : i32 = 0; wx < 8; wx = wx + 1) {
      let dx = (wx - C5.x + 8) & 7;
      if ((dx <= 1 || dx == 7) && (dy <= 1 || dy == 7)) { continue; }
      let cell = pyrBuf[87296u + u32(wy) * 8u + u32(wx)];
      let center = (vec2<f32>(f32(wx), f32(wy)) + 0.5) * h5 - 1.0;
      acc += evalMonopole(pos, center, cell, eps2, h5);
    }
  }

  acc *= u.chargeFP;

  if (u.initOnly == 0u) {
    var vel = u.sustain * vBuf[idx] + u.dt2 * (aBuf[idx] + acc);
    if (u.useFire == 1u) {
      let power = dot(vel, acc);
      if (power <= 0.0) {
        vel = vec2<f32>(0.0, 0.0);
      } else {
        let accLen = length(acc);
        if (accLen > 1e-8) {
          vel = (1.0 - u.fireAlpha) * vel + u.fireAlpha * (length(vel) / accLen) * acc;
        }
      }
    }
    let len = length(vel);
    if (len > u.vMax) {
      vel *= (u.vMax / len);
    }
    vBuf[idx] = vel;
  }
  aBuf[idx] = acc;
}
`;

class WebGPUStippleBackend {
  constructor() {
    this.name = 'webgpu';
    this.device = null;
    this.pipeField = null;
    this.pipePos = null;
    this.pipeAcc = null;
    this.pipeSplat = null;
    this.pipeConvert = null;
    this.pipeDown = null;
    this.pipeAccMip = null;
    this.uFieldBuf = null;
    this.uPosBuf = null;
    this.uAccBuf = null;
    this.uSplatBuf = null;
    this.uDownBufs = [];
    this.atomicGridBuf = null;
    this.pyrBuf = null;
    this.qzBuf = null;
    this.fieldBuf = null;
    this.fieldRes = 0;
    this.pBuf = null;
    this.vBuf = null;
    this.aBuf = null;
    this.numParticles = 0;
  }

  async init() {
    if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter found');
    const device = await adapter.requestDevice();
    this.device = device;

    const [pipeField, pipePos, pipeAcc, pipeSplat, pipeConvert, pipeDown, pipeAccMip] = await Promise.all([
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: WGSL_FIELD_CS }), entryPoint: 'main' },
      }),
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: WGSL_POS_CS }), entryPoint: 'main' },
      }),
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: WGSL_ACC_CS }), entryPoint: 'main' },
      }),
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: WGSL_SPLAT_CS }), entryPoint: 'main' },
      }),
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: WGSL_CONVERT_CS }), entryPoint: 'main' },
      }),
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: WGSL_DOWNSAMPLE_CS }), entryPoint: 'main' },
      }),
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: WGSL_ACC_MIP_CS }), entryPoint: 'main' },
      }),
    ]);
    this.pipeField = pipeField;
    this.pipePos = pipePos;
    this.pipeAcc = pipeAcc;
    this.pipeSplat = pipeSplat;
    this.pipeConvert = pipeConvert;
    this.pipeDown = pipeDown;
    this.pipeAccMip = pipeAccMip;

    const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.uFieldBuf = device.createBuffer({ size: 16, usage: U });
    this.uPosBuf = device.createBuffer({ size: 16, usage: U });
    this.uAccBuf = device.createBuffer({ size: 48, usage: U });
    this.uSplatBuf = device.createBuffer({ size: 16, usage: U });

    // Pre-allocate fixed-point atomic splat grid (256^2 * 4 * i32) & 7-level monopole pyramid
    this.atomicGridBuf = device.createBuffer({
      size: 65536 * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.pyrBuf = device.createBuffer({
      size: PYR_TOTAL_CELLS * 16,
      usage: GPUBufferUsage.STORAGE,
    });

    this.uDownBufs = [];
    for (let l = 1; l < PYR_RES.length; l++) {
      const buf = device.createBuffer({ size: 16, usage: U });
      device.queue.writeBuffer(
        buf,
        0,
        new Uint32Array([PYR_RES[l - 1], PYR_RES[l], PYR_OFFSETS[l - 1], PYR_OFFSETS[l]])
      );
      this.uDownBufs.push(buf);
    }
  }

  updateField(qzGrid, fieldRes, params) {
    const device = this.device;
    const qzBytes = fieldRes * fieldRes * 16;
    const fieldBytes = fieldRes * fieldRes * 8;

    if (this.fieldRes !== fieldRes) {
      if (this.qzBuf) this.qzBuf.destroy();
      if (this.fieldBuf) this.fieldBuf.destroy();
      this.fieldRes = fieldRes;
      this.qzBuf = device.createBuffer({
        size: qzBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.fieldBuf = device.createBuffer({
        size: fieldBytes,
        usage: GPUBufferUsage.STORAGE,
      });
    }

    device.queue.writeBuffer(this.qzBuf, 0, qzGrid);

    const uBuf = new ArrayBuffer(16);
    new Uint32Array(uBuf, 0, 1)[0] = fieldRes;
    const uf = new Float32Array(uBuf, 4, 3);
    uf[0] = params.focus;
    uf[1] = params.dofScale;
    uf[2] = params.softening;
    device.queue.writeBuffer(this.uFieldBuf, 0, uBuf);

    const bg = device.createBindGroup({
      layout: this.pipeField.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uFieldBuf } },
        { binding: 1, resource: { buffer: this.qzBuf } },
        { binding: 2, resource: { buffer: this.fieldBuf } },
      ],
    });

    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeField);
    pass.setBindGroup(0, bg);
    const wg = Math.ceil(fieldRes / 16);
    pass.dispatchWorkgroups(wg, wg, 1);
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  uploadParticles(p, v, a, numParticles) {
    const device = this.device;
    if (this.pBuf) this.pBuf.destroy();
    if (this.vBuf) this.vBuf.destroy();
    if (this.aBuf) this.aBuf.destroy();

    this.numParticles = numParticles;
    const bytes = numParticles * 8;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.pBuf = device.createBuffer({ size: bytes, usage });
    this.vBuf = device.createBuffer({ size: bytes, usage });
    this.aBuf = device.createBuffer({ size: bytes, usage });

    device.queue.writeBuffer(this.pBuf, 0, p);
    device.queue.writeBuffer(this.vBuf, 0, v);
    device.queue.writeBuffer(this.aBuf, 0, a);
  }

  _writeAccUniforms(params, initOnly) {
    const ab = new ArrayBuffer(48);
    const u32 = new Uint32Array(ab, 0, 4);
    u32[0] = this.numParticles;
    u32[1] = this.fieldRes;
    u32[2] = initOnly ? 1 : 0;
    u32[3] = params.integrator === 'fire' ? 1 : 0;
    const f32 = new Float32Array(ab, 16, 8);
    f32[0] = params.chargeFP;
    f32[1] = 0.5 * params.dt;
    f32[2] = params.dMax / params.dt;
    f32[3] = params.sustain;
    f32[4] = params.softening;
    f32[5] = params.fireAlpha ?? 0.15;
    this.device.queue.writeBuffer(this.uAccBuf, 0, ab);
  }

  _createPyramidBindGroups() {
    const device = this.device;
    const bgSplat = device.createBindGroup({
      layout: this.pipeSplat.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uSplatBuf } },
        { binding: 1, resource: { buffer: this.pBuf } },
        { binding: 2, resource: { buffer: this.atomicGridBuf } },
      ],
    });
    const bgConvert = device.createBindGroup({
      layout: this.pipeConvert.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.atomicGridBuf } },
        { binding: 1, resource: { buffer: this.pyrBuf } },
      ],
    });
    const bgDowns = this.uDownBufs.map((uBuf) =>
      device.createBindGroup({
        layout: this.pipeDown.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: this.pyrBuf } },
        ],
      })
    );
    return { bgSplat, bgConvert, bgDowns };
  }

  _encodePyramidPasses(enc, { bgSplat, bgConvert, bgDowns }, wgParticles) {
    enc.clearBuffer(this.atomicGridBuf);

    const pSplat = enc.beginComputePass();
    pSplat.setPipeline(this.pipeSplat);
    pSplat.setBindGroup(0, bgSplat);
    pSplat.dispatchWorkgroups(wgParticles, 1, 1);
    pSplat.end();

    const pConv = enc.beginComputePass();
    pConv.setPipeline(this.pipeConvert);
    pConv.setBindGroup(0, bgConvert);
    pConv.dispatchWorkgroups(256, 1, 1); // 65536 / 256
    pConv.end();

    for (let l = 1; l < PYR_RES.length; l++) {
      const wg = Math.max(1, Math.ceil(PYR_RES[l] / 8));
      const pDown = enc.beginComputePass();
      pDown.setPipeline(this.pipeDown);
      pDown.setBindGroup(0, bgDowns[l - 1]);
      pDown.dispatchWorkgroups(wg, wg, 1);
      pDown.end();
    }
  }

  async initAcceleration(params) {
    const device = this.device;
    const useMipmap = params.solver !== 'exact';
    this._writeAccUniforms(params, true);
    if (useMipmap) {
      device.queue.writeBuffer(this.uSplatBuf, 0, new Uint32Array([this.numParticles, 0, 0, 0]));
    }

    const pipe = useMipmap ? this.pipeAccMip : this.pipeAcc;
    const entries = [
      { binding: 0, resource: { buffer: this.uAccBuf } },
      { binding: 1, resource: { buffer: this.pBuf } },
      { binding: 2, resource: { buffer: this.vBuf } },
      { binding: 3, resource: { buffer: this.aBuf } },
      { binding: 4, resource: { buffer: this.fieldBuf } },
    ];
    if (useMipmap) entries.push({ binding: 5, resource: { buffer: this.pyrBuf } });

    const bgAcc = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries,
    });

    const wg = Math.ceil(this.numParticles / 256);
    const enc = device.createCommandEncoder();
    if (useMipmap) {
      this._encodePyramidPasses(enc, this._createPyramidBindGroups(), wg);
    }
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bgAcc);
    pass.dispatchWorkgroups(wg, 1, 1);
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  }

  async step(steps, params) {
    const device = this.device;
    const useMipmap = params.solver !== 'exact';
    const posAb = new ArrayBuffer(16);
    new Uint32Array(posAb, 0, 1)[0] = this.numParticles;
    const pf = new Float32Array(posAb, 4, 3);
    pf[0] = params.dt;
    pf[1] = params.dt * params.dt;
    pf[2] = params.dMax;
    device.queue.writeBuffer(this.uPosBuf, 0, posAb);
    this._writeAccUniforms(params, false);
    if (useMipmap) {
      device.queue.writeBuffer(this.uSplatBuf, 0, new Uint32Array([this.numParticles, 0, 0, 0]));
    }

    const bgPos = device.createBindGroup({
      layout: this.pipePos.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uPosBuf } },
        { binding: 1, resource: { buffer: this.pBuf } },
        { binding: 2, resource: { buffer: this.vBuf } },
        { binding: 3, resource: { buffer: this.aBuf } },
      ],
    });

    const accPipe = useMipmap ? this.pipeAccMip : this.pipeAcc;
    const accEntries = [
      { binding: 0, resource: { buffer: this.uAccBuf } },
      { binding: 1, resource: { buffer: this.pBuf } },
      { binding: 2, resource: { buffer: this.vBuf } },
      { binding: 3, resource: { buffer: this.aBuf } },
      { binding: 4, resource: { buffer: this.fieldBuf } },
    ];
    if (useMipmap) accEntries.push({ binding: 5, resource: { buffer: this.pyrBuf } });

    const bgAcc = device.createBindGroup({
      layout: accPipe.getBindGroupLayout(0),
      entries: accEntries,
    });
    const pyrBGs = useMipmap ? this._createPyramidBindGroups() : null;

    const wg = Math.ceil(this.numParticles / 256);
    const enc = device.createCommandEncoder();
    for (let s = 0; s < steps; s++) {
      const p1 = enc.beginComputePass();
      p1.setPipeline(this.pipePos);
      p1.setBindGroup(0, bgPos);
      p1.dispatchWorkgroups(wg, 1, 1);
      p1.end();

      if (useMipmap) {
        this._encodePyramidPasses(enc, pyrBGs, wg);
      }

      const p2 = enc.beginComputePass();
      p2.setPipeline(accPipe);
      p2.setBindGroup(0, bgAcc);
      p2.dispatchWorkgroups(wg, 1, 1);
      p2.end();
    }
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  }

  async _readBuffer(srcBuf, byteLength) {
    const device = this.device;
    const staging = device.createBuffer({
      size: byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(srcBuf, 0, staging, 0, byteLength);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    return copy;
  }

  async readState() {
    const bytes = this.numParticles * 8;
    const [p, v, a] = await Promise.all([
      this._readBuffer(this.pBuf, bytes),
      this._readBuffer(this.vBuf, bytes),
      this._readBuffer(this.aBuf, bytes),
    ]);
    return { p, v, a };
  }

  dispose() {
    if (this.pBuf) this.pBuf.destroy();
    if (this.vBuf) this.vBuf.destroy();
    if (this.aBuf) this.aBuf.destroy();
    if (this.qzBuf) this.qzBuf.destroy();
    if (this.fieldBuf) this.fieldBuf.destroy();
    if (this.uFieldBuf) this.uFieldBuf.destroy();
    if (this.uPosBuf) this.uPosBuf.destroy();
    if (this.uAccBuf) this.uAccBuf.destroy();
    if (this.uSplatBuf) this.uSplatBuf.destroy();
    for (const b of this.uDownBufs) b.destroy();
    this.uDownBufs = [];
    if (this.atomicGridBuf) this.atomicGridBuf.destroy();
    if (this.pyrBuf) this.pyrBuf.destroy();
    if (this.device) this.device.destroy();
    this.device = null;
  }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * 4. Public AxParticleDisplay Facade (API v1)
 * ═══════════════════════════════════════════════════════════════════════════ */

/**
 * Standalone 2.5D electrostatic particle display engine with switchable WebGL2 / WebGPU backends.
 */
export class AxParticleDisplay {
  /**
   * @param {Object} [options]
   * @param {'webgl2'|'webgpu'|'auto'} [options.backend='webgl2']
   * @param {Object} [options.params] Initial simulation parameter overrides.
   */
  constructor({ backend = 'webgl2', params = {} } = {}) {
    this.requestedBackend = backend;
    this.backend = null;
    this.backendName = null;
    this.params = { ...DEFAULT_PARAMS, ...params };

    this._rawField = null;
    this._sourceGrid = null;
    this._qzGrid = null;
    this._fieldDirty = true;
    this._particlesReady = false;
    this.iteration = 0;
    this.lastStepMs = 0;
  }

  /** Probe browser availability of WebGL2 (float FBO) and WebGPU compute. */
  static async probeBackends() {
    let webgl2 = false;
    try {
      const c = document.createElement('canvas');
      const gl = c.getContext('webgl2');
      webgl2 = !!(gl && gl.getExtension('EXT_color_buffer_float'));
    } catch {
      webgl2 = false;
    }

    let webgpu = false;
    try {
      if (navigator.gpu) {
        const adapter = await navigator.gpu.requestAdapter();
        webgpu = !!adapter;
      }
    } catch {
      webgpu = false;
    }
    return { webgl2, webgpu };
  }

  /** Initialize the selected GPU backend ('auto' prefers WebGPU with WebGL2 fallback). */
  async init() {
    let target = this.requestedBackend;
    if (target === 'auto') {
      const support = await AxParticleDisplay.probeBackends();
      target = support.webgpu ? 'webgpu' : 'webgl2';
    }
    await this._mountBackend(target, null);
    return this;
  }

  /**
   * Switch GPU backend live at runtime while preserving the current particle
   * state (p, v, a) and precomputed field.
   * @param {'webgl2'|'webgpu'} name
   */
  async setBackend(name) {
    if (name !== 'webgl2' && name !== 'webgpu') {
      throw new Error(`Unsupported backend "${name}". Expected "webgl2" or "webgpu".`);
    }
    if (this.backendName === name && this.backend) return name;

    let savedState = null;
    if (this.backend && this._particlesReady) {
      savedState = await this.backend.readState();
    }
    await this._mountBackend(name, savedState);
    return this.backendName;
  }

  async _mountBackend(name, savedState) {
    const next = name === 'webgpu' ? new WebGPUStippleBackend() : new WebGL2StippleBackend();
    await next.init();
    if (this.backend) this.backend.dispose();
    this.backend = next;
    this.backendName = name;

    if (this._rawField) {
      this._rebuildFieldOnGPU();
    }
    if (savedState) {
      this.backend.uploadParticles(savedState.p, savedState.v, savedState.a, this.params.numParticles);
      this._particlesReady = true;
    }
  }

  /**
   * Provide RGB (or RGBA / grayscale) and Z-buffer input arrays.
   * @param {Object} field
   * @param {number} field.width
   * @param {number} field.height
   * @param {Uint8Array} [field.rgb]      Packed [R,G,B,...] top-to-bottom.
   * @param {Uint8Array} [field.rgba]     Packed [R,G,B,A,...] top-to-bottom.
   * @param {Float32Array} [field.gray]   Normalized [0..1] luminance.
   * @param {Float32Array} [field.zBuffer] Depth values (Infinity = background).
   * @param {[number,number]} [field.zRange] Optional explicit [zMin, zMax].
   */
  setField(field) {
    if (!field || !field.width || !field.height) {
      throw new Error('setField requires { width, height, rgb|rgba|gray, zBuffer? }');
    }
    this._rawField = field;
    this._sourceGrid = buildSourceGrid(field, this.params.fieldResolution);
    this._fieldDirty = true;
    if (this.backend) this._rebuildFieldOnGPU();
    return {
      width: field.width,
      height: field.height,
      fieldResolution: this.params.fieldResolution,
      zMin: this._sourceGrid.zMin,
      zMax: this._sourceGrid.zMax,
    };
  }

  /**
   * Update simulation parameters. Rebuilds the static 2.5D electric field on
   * GPU automatically when field-affecting parameters change.
   */
  setParams(partial = {}) {
    const prev = this.params;
    const next = { ...prev, ...partial };
    next.numParticles = Math.max(64, Math.min(65536, Math.round(next.numParticles)));
    next.fieldResolution = Math.max(32, Math.min(256, Math.round(next.fieldResolution)));
    next.chargeFP = Math.max(0.01, next.chargeFP);
    next.blankLevel = Math.max(0.05, Math.min(1.0, next.blankLevel));
    next.solver = next.solver === 'exact' ? 'exact' : 'mipmap';
    next.integrator = next.integrator === 'verlet' ? 'verlet' : 'fire';
    next.fireAlpha = Math.max(0.0, Math.min(1.0, Number(next.fireAlpha ?? 0.15)));
    next.whiteRepulsion = Math.max(0.0, Math.min(5.0, next.whiteRepulsion));
    next.focus = Math.max(0.0, Math.min(1.0, next.focus));
    next.dofScale = Math.max(0.0, Math.min(0.5, next.dofScale));
    next.sustain = Math.max(0.0, Math.min(0.999, next.sustain));
    next.dMax = Math.max(0.0001, Math.min(0.05, next.dMax));
    next.dt = Math.max(0.0001, next.dt);
    next.softening = Math.max(0.0002, next.softening);

    const resChanged = next.fieldResolution !== prev.fieldResolution;
    const fieldChanged =
      resChanged ||
      next.focus !== prev.focus ||
      next.dofScale !== prev.dofScale ||
      next.blankLevel !== prev.blankLevel ||
      next.whiteRepulsion !== prev.whiteRepulsion ||
      next.chargeFP !== prev.chargeFP ||
      next.numParticles !== prev.numParticles ||
      next.softening !== prev.softening;

    this.params = next;

    if (resChanged && this._rawField) {
      this._sourceGrid = buildSourceGrid(this._rawField, next.fieldResolution);
    }
    if (fieldChanged) {
      this._fieldDirty = true;
      if (this.backend && this._sourceGrid) this._rebuildFieldOnGPU();
    }
  }

  _rebuildFieldOnGPU() {
    if (!this._sourceGrid || !this.backend) return;
    this._qzGrid = buildChargeDepthGrid(this._sourceGrid.grid, this.params.fieldResolution, this.params);
    this.backend.updateField(this._qzGrid, this.params.fieldResolution, this.params);
    this._fieldDirty = false;
  }

  /**
   * Initialize particles with uniform random positions in [-1, 1]^2, zero
   * velocity, and evaluate initial acceleration from the 2.5D field.
   */
  async reset(seedOverride) {
    if (!this.backend) await this.init();
    if (!this._sourceGrid) throw new Error('Call setField(...) before reset()');
    if (this._fieldDirty) this._rebuildFieldOnGPU();

    const n = this.params.numParticles;
    const rng = mulberry32(seedOverride ?? this.params.seed);
    const p = new Float32Array(n * 2);
    const v = new Float32Array(n * 2);
    const a = new Float32Array(n * 2);

    for (let i = 0; i < n; i++) {
      p[i * 2] = rng() * 2.0 - 1.0;
      p[i * 2 + 1] = rng() * 2.0 - 1.0;
    }

    this.backend.uploadParticles(p, v, a, n);
    await this.backend.initAcceleration(this.params);
    this._particlesReady = true;
    this.iteration = 0;
  }

  /**
   * Advance the Velocity-Verlet simulation by `steps` iterations on the GPU.
   * @param {number} [steps=1]
   */
  async step(steps = 1) {
    if (!this._particlesReady) await this.reset();
    if (this._fieldDirty) this._rebuildFieldOnGPU();
    const count = Math.max(1, Math.round(steps));
    const t0 = performance.now();
    await this.backend.step(count, this.params);
    this.lastStepMs = performance.now() - t0;
    this.iteration += count;
    return { iteration: this.iteration, stepMs: this.lastStepMs, backend: this.backendName };
  }

  /**
   * Read back particle positions as a packed Float32Array[N * 2] in [0, 1]^2
   * (top-to-bottom matching input RGB/Z coordinates) for downstream rendering.
   */
  async getPositions() {
    if (!this._particlesReady) await this.reset();
    const { p } = await this.backend.readState();
    const n = this.params.numParticles;
    const positions = new Float32Array(n * 2);
    for (let i = 0; i < n * 2; i++) {
      positions[i] = 0.5 * (p[i] + 1.0);
    }
    return {
      apiVersion: API_VERSION,
      libraryVersion: VERSION,
      backend: this.backendName,
      numParticles: n,
      iteration: this.iteration,
      stepMs: this.lastStepMs,
      positions,
    };
  }

  /** Release all GPU resources held by the active backend. */
  dispose() {
    if (this.backend) {
      this.backend.dispose();
      this.backend = null;
    }
    this._particlesReady = false;
  }
}

export { AxParticleDisplay as NanoStipple };
export default AxParticleDisplay;
