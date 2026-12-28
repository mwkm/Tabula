/**
 * nanoRGBZ.js — v1.0.0 (API v1)
 * Lightweight WebGL2 / WebGPU switchable 3D offscreen RGB + Z-buffer renderer.
 *
 * Architecture:
 *  1. Neutral CPU Scene IR — .obj, .glb, and .gltf files parse once into plain
 *     typed-array meshes so switching GPU backends requires zero re-parsing.
 *  2. Replaceable GPU Backends — WebGL2Backend (via OGL, ~29 KB minzipped) and
 *     WebGPUBackend (native WGSL single-pass MRT, 0 KB extra deps) share one
 *     4-method contract: setResolution, uploadScene, render, dispose.
 *  3. NanoRGBZRenderer Facade — passive offscreen state machine; callers update
 *     scene/camera/resolution/backend and explicitly await render() for buffers.
 */

import {
  Renderer,
  Camera,
  Transform,
  Geometry,
  Mesh,
  Program,
  RenderTarget,
  Texture,
  Vec3,
  GLTFLoader,
} from 'https://esm.sh/ogl@1.0.11';

/** Semantic version of the nanoRGBZ library. */
export const VERSION = '1.0.0';

/** Integer API contract version embedded in every rendered frame object. */
export const API_VERSION = 1;

/** Shading modes accepted by `setShadingMode(mode)`. */
export const SHADING = Object.freeze({
  LIT: 0,
  NORMAL: 1,
  ALBEDO: 2,
});

/* -------------------------------------------------------------------------- */
/* Minimal Column-Major Matrix Math (used by WebGPU backend)                  */
/* -------------------------------------------------------------------------- */

function mat4LookAt(eye, target, up = [0, 1, 0]) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  const zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl; zy /= zl; zz /= zl;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  const xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl; xy /= xl; xz /= xl;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

/** Right-handed perspective matrix with WebGPU clip-space Z in [0, 1]. */
function mat4PerspectiveZO(fovDeg, aspect, near, far) {
  const f = 1.0 / Math.tan((fovDeg * Math.PI) / 360);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far * nf, -1,
    0, 0, near * far * nf, 0,
  ]);
}

function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function mat4TranslationScale(tx, ty, tz, s) {
  return new Float32Array([
    s, 0, 0, 0,
    0, s, 0, 0,
    0, 0, s, 0,
    tx, ty, tz, 1,
  ]);
}

/* -------------------------------------------------------------------------- */
/* Neutral CPU Scene IR Loaders (.OBJ and .GLB / .GLTF)                       */
/* -------------------------------------------------------------------------- */

const COMP_TYPED = {
  5120: Int8Array,
  5121: Uint8Array,
  5122: Int16Array,
  5123: Uint16Array,
  5125: Uint32Array,
  5126: Float32Array,
};
const TYPE_COMPS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };

/**
 * Parse Wavefront .OBJ text into a normalized neutral Scene IR.
 * Fan-triangulates quads/ngons and synthesizes flat face normals if `vn` is absent.
 *
 * @param {string} text - Raw .obj file contents.
 * @param {string} [name='model.obj'] - Display filename stored in scene metadata.
 * @returns {object} Normalized Scene IR ready for either GPU backend.
 */
export function parseOBJToIR(text, name = 'model.obj') {
  const posList = [];
  const normList = [];
  const uvList = [];

  const outPos = [];
  const outNorm = [];
  const outUv = [];

  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line[0] === '#') continue;
    const parts = line.split(/\s+/);
    const cmd = parts[0];

    if (cmd === 'v' && parts.length >= 4) {
      posList.push(+parts[1], +parts[2], +parts[3]);
    } else if (cmd === 'vn' && parts.length >= 4) {
      normList.push(+parts[1], +parts[2], +parts[3]);
    } else if (cmd === 'vt' && parts.length >= 3) {
      uvList.push(+parts[1], +parts[2]);
    } else if (cmd === 'f' && parts.length >= 4) {
      const verts = [];
      for (let j = 1; j < parts.length; j++) {
        const seg = parts[j].split('/');
        const vi = parseInt(seg[0], 10);
        const ti = seg[1] ? parseInt(seg[1], 10) : 0;
        const ni = seg[2] ? parseInt(seg[2], 10) : 0;
        verts.push([
          vi < 0 ? posList.length / 3 + vi : vi - 1,
          ti < 0 ? uvList.length / 2 + ti : ti - 1,
          ni < 0 ? normList.length / 3 + ni : ni - 1,
        ]);
      }
      for (let j = 1; j < verts.length - 1; j++) {
        const tri = [verts[0], verts[j], verts[j + 1]];
        for (let k = 0; k < 3; k++) {
          const [vi, ti, ni] = tri[k];
          const p = vi * 3;
          outPos.push(posList[p] ?? 0, posList[p + 1] ?? 0, posList[p + 2] ?? 0);
          if (ni >= 0 && ni * 3 + 2 < normList.length) {
            outNorm.push(normList[ni * 3], normList[ni * 3 + 1], normList[ni * 3 + 2]);
          } else {
            outNorm.push(0, 0, 0);
          }
          if (ti >= 0 && ti * 2 + 1 < uvList.length) {
            outUv.push(uvList[ti * 2], uvList[ti * 2 + 1]);
          } else {
            outUv.push(0, 0);
          }
        }
      }
    }
  }

  if (outPos.length === 0) {
    throw new Error('OBJ file contains no triangle faces.');
  }

  if (normList.length === 0) {
    for (let i = 0; i < outPos.length; i += 9) {
      const ax = outPos[i], ay = outPos[i + 1], az = outPos[i + 2];
      const bx = outPos[i + 3] - ax, by = outPos[i + 4] - ay, bz = outPos[i + 5] - az;
      const cx = outPos[i + 6] - ax, cy = outPos[i + 7] - ay, cz = outPos[i + 8] - az;
      let nx = by * cz - bz * cy;
      let ny = bz * cx - bx * cz;
      let nz = bx * cy - by * cx;
      const len = Math.hypot(nx, ny, nz) || 1;
      nx /= len; ny /= len; nz /= len;
      for (let k = 0; k < 9; k += 3) {
        outNorm[i + k] = nx;
        outNorm[i + k + 1] = ny;
        outNorm[i + k + 2] = nz;
      }
    }
  }

  return normalizeSceneIR({
    name,
    format: 'OBJ',
    meshes: [
      {
        positions: new Float32Array(outPos),
        normals: new Float32Array(outNorm),
        uvs: new Float32Array(outUv),
        indices: null,
        baseColor: [0.86, 0.81, 0.72, 1.0],
        image: null,
        hasNormal: true,
        doubleSided: true,
      },
    ],
  });
}

function readAccessorFloat(desc, buffers, accIndex, targetComps) {
  const acc = desc.accessors[accIndex];
  const bv = desc.bufferViews[acc.bufferView];
  const buf = buffers[bv.buffer];
  const Typed = COMP_TYPED[acc.componentType];
  const comps = TYPE_COMPS[acc.type];
  const byteOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
  const stride = bv.byteStride || comps * Typed.BYTES_PER_ELEMENT;
  const out = new Float32Array(acc.count * targetComps);
  const view = new DataView(buf, byteOffset);

  for (let i = 0; i < acc.count; i++) {
    const base = i * stride;
    for (let c = 0; c < Math.min(comps, targetComps); c++) {
      const off = base + c * Typed.BYTES_PER_ELEMENT;
      let val = 0;
      if (acc.componentType === 5126) val = view.getFloat32(off, true);
      else if (acc.componentType === 5123) val = view.getUint16(off, true);
      else if (acc.componentType === 5121) val = view.getUint8(off);
      else if (acc.componentType === 5122) val = view.getInt16(off, true);
      else if (acc.componentType === 5120) val = view.getInt8(off);
      else if (acc.componentType === 5125) val = view.getUint32(off, true);
      out[i * targetComps + c] = val;
    }
  }
  return out;
}

function readAccessorIndices(desc, buffers, accIndex) {
  const acc = desc.accessors[accIndex];
  const bv = desc.bufferViews[acc.bufferView];
  const buf = buffers[bv.buffer];
  const Typed = COMP_TYPED[acc.componentType];
  const byteOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
  return new Uint32Array(new Typed(buf, byteOffset, acc.count));
}

function computeFlatNormals(positions, indices) {
  const triCount = indices ? Math.floor(indices.length / 3) : Math.floor(positions.length / 9);
  const normals = new Float32Array(positions.length);
  for (let t = 0; t < triCount; t++) {
    const i0 = indices ? indices[t * 3] : t * 3;
    const i1 = indices ? indices[t * 3 + 1] : t * 3 + 1;
    const i2 = indices ? indices[t * 3 + 2] : t * 3 + 2;
    const ax = positions[i0 * 3], ay = positions[i0 * 3 + 1], az = positions[i0 * 3 + 2];
    const bx = positions[i1 * 3] - ax, by = positions[i1 * 3 + 1] - ay, bz = positions[i1 * 3 + 2] - az;
    const cx = positions[i2 * 3] - ax, cy = positions[i2 * 3 + 1] - ay, cz = positions[i2 * 3 + 2] - az;
    let nx = by * cz - bz * cy;
    let ny = bz * cx - bx * cz;
    let nz = bx * cy - by * cx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;
    for (const idx of [i0, i1, i2]) {
      normals[idx * 3] += nx;
      normals[idx * 3 + 1] += ny;
      normals[idx * 3 + 2] += nz;
    }
  }
  for (let i = 0; i < normals.length; i += 3) {
    const l = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1;
    normals[i] /= l; normals[i + 1] /= l; normals[i + 2] /= l;
  }
  return normals;
}

/**
 * Parse a .glb or .gltf (+ optional companion .bin/texture files) into neutral Scene IR.
 * Uses OGL's GLTFLoader.unpackGLB and Transform hierarchy to bake node world matrices.
 */
async function parseGLTFToIR(mainFile, allFiles) {
  const blobUrls = [];
  try {
    let desc;
    const isGLB = /\.glb$/i.test(mainFile.name);
    if (isGLB) {
      desc = GLTFLoader.unpackGLB(await mainFile.arrayBuffer());
    } else {
      desc = JSON.parse(await mainFile.text());
      const companionMap = new Map();
      for (const f of allFiles) {
        if (f === mainFile) continue;
        const url = URL.createObjectURL(f);
        blobUrls.push(url);
        companionMap.set(f.name, url);
        companionMap.set(decodeURIComponent(f.name), url);
      }
      const remap = (arr) => {
        if (!arr) return;
        for (const item of arr) {
          if (!item.uri || item.uri.startsWith('data:') || item.uri.startsWith('blob:')) continue;
          const base = item.uri.split('/').pop();
          if (companionMap.has(base)) item.uri = companionMap.get(base);
        }
      };
      remap(desc.buffers);
      remap(desc.images);
    }

    const buffers = await Promise.all(
      (desc.buffers || []).map((b) => (b.binary ? b.binary : fetch(b.uri).then((r) => r.arrayBuffer())))
    );

    const images = await Promise.all(
      (desc.images || []).map(async (imgDef) => {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        let tempUrl = null;
        if (imgDef.uri) {
          img.src = imgDef.uri;
        } else if (imgDef.bufferView !== undefined) {
          const bv = desc.bufferViews[imgDef.bufferView];
          const slice = buffers[bv.buffer].slice(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength);
          tempUrl = URL.createObjectURL(new Blob([slice], { type: imgDef.mimeType || 'image/png' }));
          img.src = tempUrl;
        }
        await new Promise((res) => { img.onload = res; img.onerror = res; });
        if (tempUrl) URL.revokeObjectURL(tempUrl);
        return img.naturalWidth > 0 ? img : null;
      })
    );

    // Evaluate glTF node hierarchy world matrices once on CPU
    const nodeTransforms = (desc.nodes || []).map((n) => {
      const t = new Transform();
      if (n.matrix) {
        t.matrix.set(n.matrix);
        t.decompose();
      } else {
        if (n.translation) t.position.set(n.translation);
        if (n.rotation) t.quaternion.set(n.rotation);
        if (n.scale) t.scale.set(n.scale);
      }
      return t;
    });
    (desc.nodes || []).forEach((n, idx) => {
      if (n.children) for (const c of n.children) nodeTransforms[c].setParent(nodeTransforms[idx]);
    });
    const root = new Transform();
    const sceneDef = desc.scenes?.[desc.scene ?? 0];
    const rootIndices = sceneDef?.nodes || nodeTransforms.map((_, i) => i).filter((i) => !nodeTransforms[i].parent);
    for (const ri of rootIndices) nodeTransforms[ri].setParent(root);
    root.updateMatrixWorld(true);

    const meshes = [];
    const vTmp = new Vec3();

    (desc.nodes || []).forEach((n, ni) => {
      if (n.mesh === undefined) return;
      const meshDef = desc.meshes?.[n.mesh];
      if (!meshDef) return;
      const worldMat = nodeTransforms[ni].worldMatrix;

      for (const prim of meshDef.primitives || []) {
        if (prim.attributes?.POSITION === undefined) continue;
        const rawPos = readAccessorFloat(desc, buffers, prim.attributes.POSITION, 3);
        const vCount = rawPos.length / 3;
        const positions = new Float32Array(rawPos.length);
        for (let i = 0; i < vCount; i++) {
          vTmp.set(rawPos[i * 3], rawPos[i * 3 + 1], rawPos[i * 3 + 2]).applyMatrix4(worldMat);
          positions[i * 3] = vTmp.x;
          positions[i * 3 + 1] = vTmp.y;
          positions[i * 3 + 2] = vTmp.z;
        }

        const indices = prim.indices !== undefined ? readAccessorIndices(desc, buffers, prim.indices) : null;
        let normals;
        if (prim.attributes.NORMAL !== undefined) {
          const rawNorm = readAccessorFloat(desc, buffers, prim.attributes.NORMAL, 3);
          normals = new Float32Array(rawNorm.length);
          const m = worldMat;
          for (let i = 0; i < vCount; i++) {
            const x = rawNorm[i * 3], y = rawNorm[i * 3 + 1], z = rawNorm[i * 3 + 2];
            const nx = m[0] * x + m[4] * y + m[8] * z;
            const ny = m[1] * x + m[5] * y + m[9] * z;
            const nz = m[2] * x + m[6] * y + m[10] * z;
            const l = Math.hypot(nx, ny, nz) || 1;
            normals[i * 3] = nx / l;
            normals[i * 3 + 1] = ny / l;
            normals[i * 3 + 2] = nz / l;
          }
        } else {
          normals = computeFlatNormals(positions, indices);
        }

        const uvs =
          prim.attributes.TEXCOORD_0 !== undefined
            ? readAccessorFloat(desc, buffers, prim.attributes.TEXCOORD_0, 2)
            : new Float32Array(vCount * 2);

        const mat = prim.material !== undefined ? desc.materials?.[prim.material] : null;
        const pbr = mat?.pbrMetallicRoughness || {};
        const baseColor = pbr.baseColorFactor || [0.85, 0.82, 0.76, 1.0];
        let image = null;
        if (pbr.baseColorTexture !== undefined) {
          const texDef = desc.textures?.[pbr.baseColorTexture.index];
          if (texDef && texDef.source !== undefined) image = images[texDef.source] || null;
        }

        meshes.push({
          positions,
          normals,
          uvs,
          indices,
          baseColor,
          image,
          hasNormal: true,
          doubleSided: mat?.doubleSided ?? true,
        });
      }
    });

    if (meshes.length === 0) {
      throw new Error('glTF asset contained no renderable meshes.');
    }

    return normalizeSceneIR({
      name: mainFile.name,
      format: isGLB ? 'GLB' : 'glTF',
      meshes,
    });
  } finally {
    for (const u of blobUrls) URL.revokeObjectURL(u);
  }
}

/** Compute scene AABB, center offset, and scale factor to fit a 1.5-unit bounding sphere. */
function normalizeSceneIR(ir) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let vertices = 0;
  let triangles = 0;

  for (const m of ir.meshes) {
    const p = m.positions;
    const count = p.length / 3;
    vertices += count;
    triangles += m.indices ? Math.floor(m.indices.length / 3) : Math.floor(count / 3);
    for (let i = 0; i < p.length; i += 3) {
      if (p[i] < minX) minX = p[i];
      if (p[i + 1] < minY) minY = p[i + 1];
      if (p[i + 2] < minZ) minZ = p[i + 2];
      if (p[i] > maxX) maxX = p[i];
      if (p[i + 1] > maxY) maxY = p[i + 1];
      if (p[i + 2] > maxZ) maxZ = p[i + 2];
    }
  }

  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const radius = Math.max(Math.hypot((maxX - minX) * 0.5, (maxY - minY) * 0.5, (maxZ - minZ) * 0.5), 1e-4);
  const normScale = 1.5 / radius;

  return {
    ...ir,
    vertices,
    triangles,
    boundsRadius: radius,
    centerOffset: [-cx * normScale, -cy * normScale, -cz * normScale],
    normScale,
  };
}

/* -------------------------------------------------------------------------- */
/* Procedural Sample Models (built-in .OBJ generators for zero-asset testing) */
/* -------------------------------------------------------------------------- */

function buildTorusKnotOBJ(p = 2, q = 3, tubularSegs = 96, radialSegs = 18, R = 1.0, r = 0.28) {
  const lines = ['# Procedural Torus Knot OBJ'];
  const getPt = (t) => {
    const qp = q / p;
    const rad = R * (0.5 + 0.5 * Math.cos(qp * t) * 0.45 + 0.45);
    return [rad * Math.cos(t), R * 0.45 * Math.sin(qp * t), rad * Math.sin(t)];
  };

  for (let i = 0; i <= tubularSegs; i++) {
    const t = (i / tubularSegs) * Math.PI * 2 * p;
    const P = getPt(t);
    const P2 = getPt(t + 0.001);
    let tx = P2[0] - P[0], ty = P2[1] - P[1], tz = P2[2] - P[2];
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl; ty /= tl; tz /= tl;

    let bx = -tz, by = 0, bz = tx;
    const bl = Math.hypot(bx, by, bz) || 1;
    bx /= bl; bz /= bl;
    const nx = by * tz - bz * ty, ny = bz * tx - bx * tz, nz = bx * ty - by * tx;

    for (let j = 0; j < radialSegs; j++) {
      const a = (j / radialSegs) * Math.PI * 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      const vx = P[0] + r * (ca * nx + sa * bx);
      const vy = P[1] + r * (ca * ny + sa * by);
      const vz = P[2] + r * (ca * nz + sa * bz);
      const vnx = ca * nx + sa * bx, vny = ca * ny + sa * by, vnz = ca * nz + sa * bz;
      lines.push(`v ${vx.toFixed(5)} ${vy.toFixed(5)} ${vz.toFixed(5)}`);
      lines.push(`vn ${vnx.toFixed(5)} ${vny.toFixed(5)} ${vnz.toFixed(5)}`);
    }
  }

  for (let i = 0; i < tubularSegs; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const jNext = (j + 1) % radialSegs;
      const a = i * radialSegs + j + 1;
      const b = (i + 1) * radialSegs + j + 1;
      const c = (i + 1) * radialSegs + jNext + 1;
      const d = i * radialSegs + jNext + 1;
      lines.push(`f ${a}//${a} ${d}//${d} ${c}//${c} ${b}//${b}`);
    }
  }
  return lines.join('\n');
}

function buildDepthStepsOBJ() {
  const boxes = [
    { cx: -1.15, cy: -0.1, cz: -0.9, sx: 0.75, sy: 1.4, sz: 0.75 },
    { cx:  0.00, cy:  0.1, cz:  0.0, sx: 0.85, sy: 1.8, sz: 0.85 },
    { cx:  1.15, cy: -0.2, cz:  0.85, sx: 0.75, sy: 1.2, sz: 0.75 },
    { cx:  0.00, cy: -0.95, cz: 0.0, sx: 3.4, sy: 0.18, sz: 2.8 },
  ];
  const lines = ['# Depth Calibration Monoliths OBJ'];
  let offset = 1;
  for (const b of boxes) {
    const hx = b.sx / 2, hy = b.sy / 2, hz = b.sz / 2;
    const pts = [
      [-hx, -hy,  hz], [ hx, -hy,  hz], [ hx,  hy,  hz], [-hx,  hy,  hz],
      [-hx, -hy, -hz], [ hx, -hy, -hz], [ hx,  hy, -hz], [-hx,  hy, -hz],
    ];
    for (const [x, y, z] of pts) {
      lines.push(`v ${(b.cx + x).toFixed(4)} ${(b.cy + y).toFixed(4)} ${(b.cz + z).toFixed(4)}`);
    }
    const faces = [
      [0, 1, 2, 3], [5, 4, 7, 6], [4, 0, 3, 7],
      [1, 5, 6, 2], [3, 2, 6, 7], [4, 5, 1, 0],
    ];
    for (const f of faces) {
      lines.push(`f ${f[0] + offset} ${f[1] + offset} ${f[2] + offset} ${f[3] + offset}`);
    }
    offset += 8;
  }
  return lines.join('\n');
}

/** Procedural sample .OBJ generators bundled for quick testing and demos. */
export const SAMPLE_MODELS = {
  'torus-knot': { label: 'Torus Knot (.obj)', build: () => buildTorusKnotOBJ() },
  'depth-steps': { label: 'Depth Monoliths (.obj)', build: () => buildDepthStepsOBJ() },
};

/* -------------------------------------------------------------------------- */
/* Backend 1: WebGL2 (OGL, two-pass RGBA8 + RGBA32F readback)                 */
/* -------------------------------------------------------------------------- */

const GL_RGB_VERT = `#version 300 es
precision highp float;
in vec3 position;
in vec3 normal;
in vec2 uv;

uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
uniform mat3 normalMatrix;

out vec3 vViewPos;
out vec3 vViewNormal;
out vec2 vUv;

void main() {
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  vViewPos = mvPos.xyz;
  vViewNormal = normalMatrix * normal;
  vUv = uv;
  gl_Position = projectionMatrix * mvPos;
}
`;

const GL_RGB_FRAG = `#version 300 es
precision highp float;
in vec3 vViewPos;
in vec3 vViewNormal;
in vec2 vUv;

uniform vec4 uBaseColor;
uniform sampler2D uBaseMap;
uniform int uHasMap;
uniform int uHasNormal;
uniform int uShadingMode;
uniform float uLightIntensity;

out vec4 fragColor;

void main() {
  vec3 N = (uHasNormal == 1 && length(vViewNormal) > 0.0001)
    ? normalize(vViewNormal)
    : normalize(cross(dFdx(vViewPos), dFdy(vViewPos)));
  if (!gl_FrontFacing) N = -N;

  vec3 base = uBaseColor.rgb;
  if (uHasMap == 1) base *= texture(uBaseMap, vUv).rgb;

  if (uShadingMode == 1) { fragColor = vec4(N * 0.5 + 0.5, 1.0); return; }
  if (uShadingMode == 2) { fragColor = vec4(base, 1.0); return; }

  vec3 V = normalize(-vViewPos);
  // Camera-attached upper-left key point light (always in view space for strong 3D shading)
  vec3 lightPos = vec3(-2.8, 3.2, 1.2);
  vec3 toLight  = lightPos - vViewPos;
  float dist    = length(toLight);
  vec3 L1       = toLight / max(dist, 1e-4);
  float atten   = 1.0 / (0.55 + 0.012 * dist * dist);
  vec3 L2       = normalize(vec3(0.65, -0.35, 0.30));

  float diff1 = max(dot(N, L1), 0.0) * atten;
  float diff2 = max(dot(N, L2), 0.0) * 0.09;
  float rim   = pow(1.0 - max(dot(N, V), 0.0), 3.5) * 0.14;
  vec3 H1     = normalize(L1 + V);
  float spec  = pow(max(dot(N, H1), 0.0), 48.0) * 0.38 * atten;

  float hemi = N.y * 0.5 + 0.5;
  vec3 ambient = mix(vec3(0.015, 0.015, 0.02), vec3(0.055, 0.055, 0.065), hemi);

  float li = max(uLightIntensity, 0.0);
  vec3 col = base * (ambient + (diff1 * 1.55 + diff2) * li) + vec3(spec * li) + vec3(rim * li) * (0.3 + 0.7 * base);
  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
  fragColor = vec4(col, 1.0);
}
`;

const GL_DEPTH_VERT = `#version 300 es
precision highp float;
in vec3 position;
uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
out float vLinearZ;
void main() {
  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
  vLinearZ = -mvPos.z;
  gl_Position = projectionMatrix * mvPos;
}
`;

const GL_DEPTH_FRAG_FLOAT = `#version 300 es
precision highp float;
in float vLinearZ;
out vec4 fragColor;
void main() {
  fragColor = vec4(vLinearZ, gl_FragCoord.z, 1.0, 1.0);
}
`;

const GL_DEPTH_FRAG_PACKED = `#version 300 es
precision highp float;
in float vLinearZ;
uniform float uNear;
uniform float uFar;
out vec4 fragColor;
void main() {
  float norm = clamp((vLinearZ - uNear) / max(uFar - uNear, 1e-6), 0.0, 1.0);
  float v = floor(norm * 16777215.0 + 0.5);
  fragColor = vec4(floor(v / 65536.0) / 255.0, floor(mod(v, 65536.0) / 256.0) / 255.0, mod(v, 256.0) / 255.0, 1.0);
}
`;

class WebGL2Backend {
  constructor(width, height) {
    this.name = 'webgl2';
    this.width = width;
    this.height = height;

    this.renderer = new Renderer({
      width,
      height,
      dpr: 1,
      webgl: 2,
      alpha: false,
      depth: true,
      antialias: false,
    });
    this.gl = this.renderer.gl;
    if (!this.renderer.isWebgl2) throw new Error('WebGL2 is unavailable.');

    this.hasFloatZ = !!this.gl.getExtension('EXT_color_buffer_float');
    this.scene = new Transform();
    this.modelRoot = new Transform();
    this.modelRoot.setParent(this.scene);
    this.camera = new Camera(this.gl, { fov: 45, aspect: width / height, near: 0.1, far: 100 });
    this.meshes = [];

    // 1x1 white fallback so sampler2D uniform is always bound to a valid OGL Texture
    this.whiteTexture = new Texture(this.gl, {
      image: new Uint8Array([255, 255, 255, 255]),
      width: 1,
      height: 1,
      generateMipmaps: false,
    });

    this.depthProgram = new Program(this.gl, {
      vertex: GL_DEPTH_VERT,
      fragment: this.hasFloatZ ? GL_DEPTH_FRAG_FLOAT : GL_DEPTH_FRAG_PACKED,
      uniforms: { uNear: { value: 0.1 }, uFar: { value: 100 } },
      cullFace: null,
    });

    this._createTargets();
  }

  _upgradeDepth24(target) {
    const gl = this.gl;
    if (target.depthBuffer) {
      gl.bindRenderbuffer(gl.RENDERBUFFER, target.depthBuffer);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, this.width, this.height);
      gl.bindRenderbuffer(gl.RENDERBUFFER, null);
    }
  }

  _createTargets() {
    const gl = this.gl;
    this.rgbTarget = new RenderTarget(gl, {
      width: this.width,
      height: this.height,
      depth: true,
      minFilter: gl.NEAREST,
      magFilter: gl.NEAREST,
      type: gl.UNSIGNED_BYTE,
      format: gl.RGBA,
      internalFormat: gl.RGBA8,
    });
    this._upgradeDepth24(this.rgbTarget);

    this.zTarget = new RenderTarget(gl, {
      width: this.width,
      height: this.height,
      depth: true,
      minFilter: gl.NEAREST,
      magFilter: gl.NEAREST,
      type: this.hasFloatZ ? gl.FLOAT : gl.UNSIGNED_BYTE,
      format: gl.RGBA,
      internalFormat: this.hasFloatZ ? gl.RGBA32F : gl.RGBA8,
    });
    this._upgradeDepth24(this.zTarget);
    this._allocBuffers();
  }

  _allocBuffers() {
    const n = this.width * this.height;
    this._rawRGBA = new Uint8Array(n * 4);
    this._rawZ = this.hasFloatZ ? new Float32Array(n * 4) : new Uint8Array(n * 4);
    this.rgba = new Uint8Array(n * 4);
    this.rgb = new Uint8Array(n * 3);
    this.zBuffer = new Float32Array(n);
    this.zNDC = new Float32Array(n);
  }

  setResolution(width, height) {
    if (width === this.width && height === this.height) return;
    this.width = width;
    this.height = height;
    this.renderer.setSize(width, height);
    this.rgbTarget.setSize(width, height);
    this.zTarget.setSize(width, height);
    this._upgradeDepth24(this.rgbTarget);
    this._upgradeDepth24(this.zTarget);
    this._allocBuffers();
  }

  uploadScene(ir) {
    while (this.modelRoot.children.length) {
      this.modelRoot.removeChild(this.modelRoot.children[0]);
    }
    this.meshes = [];

    const [ox, oy, oz] = ir.centerOffset;
    this.modelRoot.position.set(ox, oy, oz);
    this.modelRoot.scale.set(ir.normScale, ir.normScale, ir.normScale);

    for (const m of ir.meshes) {
      const attrs = {
        position: { size: 3, data: m.positions },
        normal: { size: 3, data: m.normals },
        uv: { size: 2, data: m.uvs },
      };
      if (m.indices) attrs.index = { data: m.indices };
      const geometry = new Geometry(this.gl, attrs);

      const baseMap = m.image
        ? new Texture(this.gl, { image: m.image, flipY: false, wrapS: this.gl.REPEAT, wrapT: this.gl.REPEAT })
        : null;

      const rgbProgram = new Program(this.gl, {
        vertex: GL_RGB_VERT,
        fragment: GL_RGB_FRAG,
        uniforms: {
          uBaseColor: { value: m.baseColor },
          uBaseMap: { value: baseMap || this.whiteTexture },
          uHasMap: { value: baseMap ? 1 : 0 },
          uHasNormal: { value: m.hasNormal ? 1 : 0 },
          uShadingMode: { value: 0 },
          uLightIntensity: { value: 1.0 },
        },
        cullFace: m.doubleSided ? null : this.gl.BACK,
      });

      const mesh = new Mesh(this.gl, { geometry, program: rgbProgram });
      mesh.setParent(this.modelRoot);
      this.meshes.push({ mesh, rgbProgram });
    }
  }

  async render(cam, shadingMode, background, lightIntensity = 1.0) {
    const t0 = performance.now();
    const gl = this.gl;
    const w = this.width;
    const h = this.height;

    this.camera.perspective({ fov: cam.fov, aspect: w / h, near: cam.near, far: cam.far });
    this.camera.position.set(cam.eye[0], cam.eye[1], cam.eye[2]);
    this.camera.lookAt(cam.target);

    for (const entry of this.meshes) {
      entry.rgbProgram.uniforms.uShadingMode.value = shadingMode;
      entry.rgbProgram.uniforms.uLightIntensity.value = lightIntensity;
      entry.mesh.program = entry.rgbProgram;
    }

    // Pass 1: RGB8 color buffer
    gl.clearColor(background[0], background[1], background[2], 1.0);
    gl.clearDepth(1.0);
    this.renderer.render({ scene: this.scene, camera: this.camera, target: this.rgbTarget, clear: true });
    this.renderer.bindFramebuffer(this.rgbTarget);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, this._rawRGBA);

    // Pass 2: Float32 (or 24-bit packed) Z-buffer
    this.depthProgram.uniforms.uNear.value = cam.near;
    this.depthProgram.uniforms.uFar.value = cam.far;
    for (const entry of this.meshes) entry.mesh.program = this.depthProgram;

    if (this.hasFloatZ) gl.clearColor(0.0, 1.0, 0.0, 0.0);
    else gl.clearColor(1.0, 1.0, 1.0, 0.0);
    gl.clearDepth(1.0);
    this.renderer.render({ scene: this.scene, camera: this.camera, target: this.zTarget, clear: true });
    this.renderer.bindFramebuffer(this.zTarget);
    gl.readPixels(0, 0, w, h, gl.RGBA, this.hasFloatZ ? gl.FLOAT : gl.UNSIGNED_BYTE, this._rawZ);

    for (const entry of this.meshes) entry.mesh.program = entry.rgbProgram;
    this.renderer.bindFramebuffer();

    // Flip WebGL bottom-up rows to standard top-to-bottom image order
    const rawRGBA = this._rawRGBA, rawZ = this._rawZ;
    const rgba = this.rgba, rgb = this.rgb, zBuf = this.zBuffer, zNDC = this.zNDC;
    let zMin = Infinity, zMax = -Infinity, hitCount = 0;

    for (let y = 0; y < h; y++) {
      const srcRow = (h - 1 - y) * w;
      const dstRow = y * w;
      for (let x = 0; x < w; x++) {
        const s4 = (srcRow + x) * 4;
        const d4 = (dstRow + x) * 4;
        const d3 = (dstRow + x) * 3;
        const di = dstRow + x;

        const r = rawRGBA[s4], g = rawRGBA[s4 + 1], b = rawRGBA[s4 + 2];
        rgba[d4] = r; rgba[d4 + 1] = g; rgba[d4 + 2] = b; rgba[d4 + 3] = 255;
        rgb[d3] = r; rgb[d3 + 1] = g; rgb[d3 + 2] = b;

        if (this.hasFloatZ) {
          if (rawZ[s4 + 2] > 0.5) {
            const zLin = rawZ[s4];
            zBuf[di] = zLin;
            zNDC[di] = rawZ[s4 + 1];
            if (zLin < zMin) zMin = zLin;
            if (zLin > zMax) zMax = zLin;
            hitCount++;
          } else {
            zBuf[di] = Infinity;
            zNDC[di] = 1.0;
          }
        } else {
          if (rawZ[s4 + 3] > 127) {
            const packed = (rawZ[s4] * 65536 + rawZ[s4 + 1] * 256 + rawZ[s4 + 2]) / 16777215;
            const zLin = cam.near + packed * (cam.far - cam.near);
            zBuf[di] = zLin;
            zNDC[di] = packed;
            if (zLin < zMin) zMin = zLin;
            if (zLin > zMax) zMax = zLin;
            hitCount++;
          } else {
            zBuf[di] = Infinity;
            zNDC[di] = 1.0;
          }
        }
      }
    }

    return {
      apiVersion: API_VERSION,
      libraryVersion: VERSION,
      width: w,
      height: h,
      rgb,
      rgba,
      zBuffer: zBuf,
      zNDC,
      zMin: hitCount > 0 ? zMin : cam.near,
      zMax: hitCount > 0 ? zMax : cam.far,
      hitCount,
      near: cam.near,
      far: cam.far,
      hasFloatZ: this.hasFloatZ,
      depthFormatLabel: this.hasFloatZ ? 'WebGL2 · RGBA32F (float32)' : 'WebGL2 · RGBA8 (24-bit)',
      backend: 'webgl2',
      renderMs: performance.now() - t0,
    };
  }

  dispose() {}
}

/* -------------------------------------------------------------------------- */
/* Backend 2: Native WebGPU (Single-Pass MRT: RGBA8 + RGBA32F, 0 KB deps)     */
/* -------------------------------------------------------------------------- */

const WGSL_MRT_SHADER = /* wgsl */ `
struct FrameUniforms {
  modelView   : mat4x4<f32>,
  projection  : mat4x4<f32>,
  baseColor   : vec4<f32>,
  flags       : vec4<u32>, // x = hasMap, y = hasNormal, z = shadingMode
  lightParams : vec4<f32>, // x = lightIntensity
};

@group(0) @binding(0) var<uniform> u : FrameUniforms;
@group(0) @binding(1) var uSampler : sampler;
@group(0) @binding(2) var uBaseMap : texture_2d<f32>;

struct VSIn {
  @location(0) position : vec3<f32>,
  @location(1) normal   : vec3<f32>,
  @location(2) uv       : vec2<f32>,
};

struct VSOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) viewPos       : vec3<f32>,
  @location(1) viewNormal    : vec3<f32>,
  @location(2) uv            : vec2<f32>,
};

struct FSOut {
  @location(0) rgb   : vec4<f32>,
  @location(1) depth : vec4<f32>,
};

@vertex
fn vs_main(in : VSIn) -> VSOut {
  var out : VSOut;
  let mvPos = u.modelView * vec4<f32>(in.position, 1.0);
  out.viewPos = mvPos.xyz;
  out.viewNormal = (u.modelView * vec4<f32>(in.normal, 0.0)).xyz;
  out.uv = in.uv;
  out.clipPos = u.projection * mvPos;
  return out;
}

@fragment
fn fs_main(in : VSOut, @builtin(front_facing) frontFacing : bool) -> FSOut {
  var out : FSOut;
  out.depth = vec4<f32>(-in.viewPos.z, in.clipPos.z, 1.0, 1.0);

  let geoN = normalize(cross(dpdx(in.viewPos), dpdy(in.viewPos)));
  var N = select(geoN, normalize(in.viewNormal), u.flags.y == 1u && length(in.viewNormal) > 0.0001);
  if (!frontFacing) { N = -N; }

  let texCol = textureSample(uBaseMap, uSampler, in.uv).rgb;
  let base = select(u.baseColor.rgb, u.baseColor.rgb * texCol, u.flags.x == 1u);

  if (u.flags.z == 1u) { out.rgb = vec4<f32>(N * 0.5 + 0.5, 1.0); return out; }
  if (u.flags.z == 2u) { out.rgb = vec4<f32>(base, 1.0); return out; }

  let V = normalize(-in.viewPos);
  // Camera-attached upper-left key point light (always in view space for strong 3D shading)
  let lightPos = vec3<f32>(-2.8, 3.2, 1.2);
  let toLight = lightPos - in.viewPos;
  let dist = length(toLight);
  let L1 = toLight / max(dist, 1e-4);
  let atten = 1.0 / (0.55 + 0.012 * dist * dist);
  let L2 = normalize(vec3<f32>(0.65, -0.35, 0.30));

  let diff1 = max(dot(N, L1), 0.0) * atten;
  let diff2 = max(dot(N, L2), 0.0) * 0.09;
  let rim = pow(1.0 - max(dot(N, V), 0.0), 3.5) * 0.14;
  let H1 = normalize(L1 + V);
  let spec = pow(max(dot(N, H1), 0.0), 48.0) * 0.38 * atten;

  let hemi = N.y * 0.5 + 0.5;
  let ambient = mix(vec3<f32>(0.015, 0.015, 0.02), vec3<f32>(0.055, 0.055, 0.065), hemi);

  let li = max(u.lightParams.x, 0.0);
  var col = base * (ambient + (diff1 * 1.55 + diff2) * li) + vec3<f32>(spec * li) + vec3<f32>(rim * li) * (0.3 + 0.7 * base);
  col = pow(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
  out.rgb = vec4<f32>(col, 1.0);
  return out;
}
`;

function align256(n) {
  return Math.ceil(n / 256) * 256;
}

class WebGPUBackend {
  constructor(device, width, height) {
    this.name = 'webgpu';
    this.device = device;
    this.width = width;
    this.height = height;
    this.gpuMeshes = [];
    this.modelMatrix = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    });

    this.whiteTexture = device.createTexture({
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this.whiteTexture },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4 },
      [1, 1, 1]
    );

    const module = device.createShaderModule({ code: WGSL_MRT_SHADER });
    this.bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });

    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bindGroupLayout] });
    const makePipeline = (cullMode) =>
      device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: {
          module,
          entryPoint: 'vs_main',
          buffers: [
            { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] },
            { arrayStride: 12, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x3' }] },
            { arrayStride: 8,  attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x2' }] },
          ],
        },
        fragment: {
          module,
          entryPoint: 'fs_main',
          targets: [{ format: 'rgba8unorm' }, { format: 'rgba32float' }],
        },
        primitive: { topology: 'triangle-list', cullMode },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less-equal' },
      });

    this.pipelineDouble = makePipeline('none');
    this.pipelineBack = makePipeline('back');
    this._createTargets();
  }

  static async create(width, height) {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      throw new Error('WebGPU (navigator.gpu) is not available in this browser.');
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      throw new Error('No WebGPU adapter available on this system.');
    }
    return new WebGPUBackend(await adapter.requestDevice(), width, height);
  }

  _destroyTargets() {
    this.rgbTex?.destroy();
    this.zTex?.destroy();
    this.depthTex?.destroy();
    this.rgbReadBuf?.destroy();
    this.zReadBuf?.destroy();
  }

  _createTargets() {
    this._destroyTargets();
    const d = this.device;
    const w = this.width, h = this.height;

    this.rgbTex = d.createTexture({
      size: [w, h, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    this.zTex = d.createTexture({
      size: [w, h, 1],
      format: 'rgba32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    this.depthTex = d.createTexture({
      size: [w, h, 1],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    this.rgbBytesPerRow = align256(w * 4);
    this.zBytesPerRow = align256(w * 16);

    this.rgbReadBuf = d.createBuffer({
      size: this.rgbBytesPerRow * h,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.zReadBuf = d.createBuffer({
      size: this.zBytesPerRow * h,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const n = w * h;
    this.rgba = new Uint8Array(n * 4);
    this.rgb = new Uint8Array(n * 3);
    this.zBuffer = new Float32Array(n);
    this.zNDC = new Float32Array(n);
  }

  setResolution(width, height) {
    if (width === this.width && height === this.height) return;
    this.width = width;
    this.height = height;
    this._createTargets();
  }

  _clearMeshes() {
    for (const gm of this.gpuMeshes) {
      gm.posBuf.destroy();
      gm.normBuf.destroy();
      gm.uvBuf.destroy();
      gm.idxBuf?.destroy();
      gm.uniBuf.destroy();
      gm.ownTex?.destroy();
    }
    this.gpuMeshes = [];
  }

  uploadScene(ir) {
    this._clearMeshes();
    const d = this.device;
    const [ox, oy, oz] = ir.centerOffset;
    this.modelMatrix = mat4TranslationScale(ox, oy, oz, ir.normScale);

    const makeBuf = (arr, usage) => {
      const byteLength = Math.max(4, Math.ceil(arr.byteLength / 4) * 4);
      const buf = d.createBuffer({ size: byteLength, usage, mappedAtCreation: true });
      new arr.constructor(buf.getMappedRange()).set(arr);
      buf.unmap();
      return buf;
    };

    for (const m of ir.meshes) {
      const posBuf = makeBuf(m.positions, GPUBufferUsage.VERTEX);
      const normBuf = makeBuf(m.normals, GPUBufferUsage.VERTEX);
      const uvBuf = makeBuf(m.uvs, GPUBufferUsage.VERTEX);
      const idxBuf = m.indices ? makeBuf(m.indices, GPUBufferUsage.INDEX) : null;
      const uniBuf = d.createBuffer({ size: 176, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

      let ownTex = null;
      if (m.image && m.image.naturalWidth > 0) {
        ownTex = d.createTexture({
          size: [m.image.naturalWidth, m.image.naturalHeight, 1],
          format: 'rgba8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
        });
        d.queue.copyExternalImageToTexture(
          { source: m.image },
          { texture: ownTex },
          [m.image.naturalWidth, m.image.naturalHeight]
        );
      }

      const bindGroup = d.createBindGroup({
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: uniBuf } },
          { binding: 1, resource: this.sampler },
          { binding: 2, resource: (ownTex || this.whiteTexture).createView() },
        ],
      });

      this.gpuMeshes.push({
        posBuf, normBuf, uvBuf, idxBuf, uniBuf, ownTex, bindGroup,
        vertexCount: m.positions.length / 3,
        indexCount: m.indices ? m.indices.length : 0,
        baseColor: m.baseColor,
        hasMap: ownTex ? 1 : 0,
        hasNormal: m.hasNormal ? 1 : 0,
        doubleSided: m.doubleSided,
      });
    }
  }

  async render(cam, shadingMode, background, lightIntensity = 1.0) {
    const t0 = performance.now();
    const d = this.device;
    const w = this.width, h = this.height;

    const view = mat4LookAt(cam.eye, cam.target);
    const modelView = mat4Multiply(view, this.modelMatrix);
    const projection = mat4PerspectiveZO(cam.fov, w / h, cam.near, cam.far);

    const uniBytes = new ArrayBuffer(176);
    const uniF32 = new Float32Array(uniBytes);
    const uniU32 = new Uint32Array(uniBytes);
    uniF32.set(modelView, 0);
    uniF32.set(projection, 16);

    for (const gm of this.gpuMeshes) {
      uniF32[32] = gm.baseColor[0];
      uniF32[33] = gm.baseColor[1];
      uniF32[34] = gm.baseColor[2];
      uniF32[35] = gm.baseColor[3] ?? 1.0;
      uniU32[36] = gm.hasMap;
      uniU32[37] = gm.hasNormal;
      uniU32[38] = shadingMode;
      uniU32[39] = 0;
      uniF32[40] = lightIntensity;
      uniF32[41] = 0;
      uniF32[42] = 0;
      uniF32[43] = 0;
      d.queue.writeBuffer(gm.uniBuf, 0, uniBytes);
    }

    // Single-pass MRT render (RGB8 + RGBA32F written simultaneously)
    const encoder = d.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.rgbTex.createView(),
          clearValue: { r: background[0], g: background[1], b: background[2], a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
        {
          view: this.zTex.createView(),
          clearValue: { r: 0.0, g: 1.0, b: 0.0, a: 0.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: this.depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    for (const gm of this.gpuMeshes) {
      pass.setPipeline(gm.doubleSided ? this.pipelineDouble : this.pipelineBack);
      pass.setBindGroup(0, gm.bindGroup);
      pass.setVertexBuffer(0, gm.posBuf);
      pass.setVertexBuffer(1, gm.normBuf);
      pass.setVertexBuffer(2, gm.uvBuf);
      if (gm.idxBuf) {
        pass.setIndexBuffer(gm.idxBuf, 'uint32');
        pass.drawIndexed(gm.indexCount);
      } else {
        pass.draw(gm.vertexCount);
      }
    }
    pass.end();

    encoder.copyTextureToBuffer(
      { texture: this.rgbTex },
      { buffer: this.rgbReadBuf, bytesPerRow: this.rgbBytesPerRow, rowsPerImage: h },
      [w, h, 1]
    );
    encoder.copyTextureToBuffer(
      { texture: this.zTex },
      { buffer: this.zReadBuf, bytesPerRow: this.zBytesPerRow, rowsPerImage: h },
      [w, h, 1]
    );

    d.queue.submit([encoder.finish()]);

    await Promise.all([
      this.rgbReadBuf.mapAsync(GPUMapMode.READ),
      this.zReadBuf.mapAsync(GPUMapMode.READ),
    ]);

    const mappedRGBA = new Uint8Array(this.rgbReadBuf.getMappedRange());
    const mappedZ = new Float32Array(this.zReadBuf.getMappedRange());
    const rgba = this.rgba, rgb = this.rgb, zBuf = this.zBuffer, zNDC = this.zNDC;
    const zRowFloats = this.zBytesPerRow / 4;
    let zMin = Infinity, zMax = -Infinity, hitCount = 0;

    // WebGPU texture rows are natively top-to-bottom (no Y-flip needed)
    for (let y = 0; y < h; y++) {
      const srcRgbRow = y * this.rgbBytesPerRow;
      const srcZRow = y * zRowFloats;
      const dstRow = y * w;
      for (let x = 0; x < w; x++) {
        const sr = srcRgbRow + x * 4;
        const sz = srcZRow + x * 4;
        const di = dstRow + x;
        const d4 = di * 4;
        const d3 = di * 3;

        const r = mappedRGBA[sr], g = mappedRGBA[sr + 1], b = mappedRGBA[sr + 2];
        rgba[d4] = r; rgba[d4 + 1] = g; rgba[d4 + 2] = b; rgba[d4 + 3] = 255;
        rgb[d3] = r; rgb[d3 + 1] = g; rgb[d3 + 2] = b;

        if (mappedZ[sz + 2] > 0.5) {
          const zLin = mappedZ[sz];
          zBuf[di] = zLin;
          zNDC[di] = mappedZ[sz + 1];
          if (zLin < zMin) zMin = zLin;
          if (zLin > zMax) zMax = zLin;
          hitCount++;
        } else {
          zBuf[di] = Infinity;
          zNDC[di] = 1.0;
        }
      }
    }

    this.rgbReadBuf.unmap();
    this.zReadBuf.unmap();

    return {
      apiVersion: API_VERSION,
      libraryVersion: VERSION,
      width: w,
      height: h,
      rgb,
      rgba,
      zBuffer: zBuf,
      zNDC,
      zMin: hitCount > 0 ? zMin : cam.near,
      zMax: hitCount > 0 ? zMax : cam.far,
      hitCount,
      near: cam.near,
      far: cam.far,
      hasFloatZ: true,
      depthFormatLabel: 'WebGPU · MRT RGBA32F (float32)',
      backend: 'webgpu',
      renderMs: performance.now() - t0,
    };
  }

  dispose() {
    this._clearMeshes();
    this._destroyTargets();
    this.whiteTexture?.destroy();
  }
}

/* -------------------------------------------------------------------------- */
/* Public Facade: NanoRGBZRenderer (API v1)                                   */
/* -------------------------------------------------------------------------- */

/**
 * Passive offscreen 3D renderer that outputs CPU-accessible RGB8 and Float32
 * Z-buffers at any user-assigned resolution using WebGL2 or WebGPU.
 */
export class NanoRGBZRenderer {
  static VERSION = VERSION;
  static API_VERSION = API_VERSION;

  /**
   * @param {object} [options]
   * @param {number} [options.width=512] - Output buffer width in pixels (16–4096).
   * @param {number} [options.height=512] - Output buffer height in pixels (16–4096).
   * @param {number[]} [options.background=[0.06,0.06,0.06]] - Linear RGB clear color.
   * @param {'webgl2'|'webgpu'|'auto'} [options.backend='webgl2'] - Preferred GPU backend.
   */
  constructor({ width = 512, height = 512, background = [0.06, 0.06, 0.06], backend = 'webgl2' } = {}) {
    this.version = VERSION;
    this.apiVersion = API_VERSION;
    this.width = Math.max(16, Math.min(4096, Math.round(width)));
    this.height = Math.max(16, Math.min(4096, Math.round(height)));
    this.background = background;
    this.requestedBackend = backend;

    /** Spherical orbit state (radians & world units). */
    this.orbit = { yaw: 0.55, pitch: 0.32, distance: 4.2, target: [0, 0, 0] };
    /** Perspective lens & clip plane state. */
    this.camera = { fov: 45, near: 0.5, far: 10.0 };
    this.shadingMode = SHADING.LIT;
    this.lightIntensity = 1.0;

    this.sceneIR = null;
    this.modelMeta = { name: 'None', format: '-', vertices: 0, triangles: 0, boundsRadius: 1 };
    this.backends = { webgl2: null, webgpu: null };
    this.activeBackend = null;
    this.backendName = 'webgl2';
    this._renderQueue = Promise.resolve();
  }

  /**
   * Probe browser capabilities without instantiating a full renderer.
   * @returns {Promise<{webgl2: boolean, webgpu: boolean}>}
   */
  static async probeBackends() {
    let webgpu = false;
    try {
      if (typeof navigator !== 'undefined' && navigator.gpu) {
        webgpu = !!(await navigator.gpu.requestAdapter());
      }
    } catch {
      webgpu = false;
    }
    const testCanvas = typeof document !== 'undefined' ? document.createElement('canvas') : null;
    return { webgl2: !!(testCanvas && testCanvas.getContext('webgl2')), webgpu };
  }

  /**
   * Initialize the requested backend (called automatically on first render if omitted).
   * @returns {Promise<'webgl2'|'webgpu'>} Active backend name.
   */
  async init() {
    if (this.requestedBackend === 'webgpu' || this.requestedBackend === 'auto') {
      try {
        await this.setBackend('webgpu');
        return this.backendName;
      } catch (err) {
        if (this.requestedBackend === 'webgpu') {
          await this.setBackend('webgl2');
          throw err;
        }
      }
    }
    await this.setBackend('webgl2');
    return this.backendName;
  }

  /**
   * Switch GPU backend at runtime while preserving the loaded scene, camera, and resolution.
   * @param {'webgl2'|'webgpu'} name
   * @returns {Promise<'webgl2'|'webgpu'>}
   */
  async setBackend(name) {
    if (name !== 'webgl2' && name !== 'webgpu') {
      throw new Error(`Unknown backend "${name}". Use "webgl2" or "webgpu".`);
    }
    if (!this.backends[name]) {
      this.backends[name] =
        name === 'webgpu'
          ? await WebGPUBackend.create(this.width, this.height)
          : new WebGL2Backend(this.width, this.height);
    }
    this.activeBackend = this.backends[name];
    this.backendName = name;
    this.activeBackend.setResolution(this.width, this.height);
    if (this.sceneIR) this.activeBackend.uploadScene(this.sceneIR);
    return this.backendName;
  }

  /**
   * Resize offscreen RGB + Z targets and reallocate CPU output buffers.
   * @param {number} width - Pixels (16–4096).
   * @param {number} height - Pixels (16–4096).
   */
  setResolution(width, height) {
    const w = Math.max(16, Math.min(4096, Math.round(width)));
    const h = Math.max(16, Math.min(4096, Math.round(height)));
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    if (this.activeBackend) this.activeBackend.setResolution(w, h);
  }

  /**
   * Partially update orbit or perspective camera parameters (does not auto-render).
   * @param {{yaw?: number, pitch?: number, distance?: number, fov?: number, near?: number, far?: number, target?: number[]}} params
   */
  setCamera({ yaw, pitch, distance, fov, near, far, target } = {}) {
    if (yaw !== undefined) this.orbit.yaw = yaw;
    if (pitch !== undefined) this.orbit.pitch = Math.max(-1.52, Math.min(1.52, pitch));
    if (distance !== undefined) this.orbit.distance = Math.max(0.05, distance);
    if (target !== undefined) this.orbit.target = target;
    if (fov !== undefined) this.camera.fov = Math.max(10, Math.min(120, fov));
    if (near !== undefined) this.camera.near = Math.max(0.001, near);
    if (far !== undefined) this.camera.far = Math.max(this.camera.near + 0.01, far);
  }

  /**
   * Select RGB buffer shading mode (0 = LIT, 1 = NORMAL, 2 = ALBEDO).
   * @param {number} mode
   */
  setShadingMode(mode) {
    this.shadingMode = mode;
  }

  /**
   * Adjust key/fill/specular light intensity multiplier (default 1.0).
   * @param {number} intensity
   */
  setLightIntensity(intensity) {
    this.lightIntensity = Math.max(0, Number(intensity) || 0);
  }

  /** Reset camera distance and clip planes to frame the normalized 1.5-unit bounding sphere. */
  autoFitCamera() {
    const fitDist = (1.5 / Math.sin(((this.camera.fov || 45) * Math.PI) / 360)) * 1.15;
    this.setCamera({
      distance: fitDist,
      target: [0, 0, 0],
      near: Math.max(0.05, fitDist - 3.2),
      far: fitDist + 3.2,
    });
  }

  /**
   * Load raw Wavefront .OBJ text into the neutral IR and upload to the active backend.
   * @param {string} text
   * @param {string} [name='model.obj']
   * @returns {Promise<{name: string, format: string, vertices: number, triangles: number, boundsRadius: number}>}
   */
  async loadOBJText(text, name = 'model.obj') {
    return this._applySceneIR(parseOBJToIR(text, name));
  }

  /**
   * Load browser File/FileList containing .glb, .gltf (+ optional .bin/textures), or .obj.
   * @param {FileList|File[]} fileList
   * @returns {Promise<{name: string, format: string, vertices: number, triangles: number, boundsRadius: number}>}
   */
  async loadFiles(fileList) {
    const files = Array.from(fileList);
    if (!files.length) throw new Error('No files provided.');

    const mainFile =
      files.find((f) => /\.glb$/i.test(f.name)) ||
      files.find((f) => /\.gltf$/i.test(f.name)) ||
      files.find((f) => /\.obj$/i.test(f.name));

    if (!mainFile) {
      throw new Error('Unsupported file type. Upload a .glb, .gltf, or .obj file.');
    }
    if (/\.obj$/i.test(mainFile.name)) {
      return this.loadOBJText(await mainFile.text(), mainFile.name);
    }
    return this._applySceneIR(await parseGLTFToIR(mainFile, files));
  }

  /**
   * Render one offscreen frame and read back CPU RGB8 + Float32 Z-buffers.
   * Serialized internally so WebGPU staging buffers never double-map during rapid input.
   *
   * @returns {Promise<{
   *   apiVersion: number, libraryVersion: string, backend: 'webgl2'|'webgpu',
   *   width: number, height: number,
   *   rgb: Uint8Array, rgba: Uint8Array, zBuffer: Float32Array, zNDC: Float32Array,
   *   zMin: number, zMax: number, hitCount: number, near: number, far: number,
   *   hasFloatZ: boolean, depthFormatLabel: string, renderMs: number
   * }>}
   */
  render() {
    const run = async () => {
      if (!this.activeBackend) await this.init();
      return this.activeBackend.render(
        this._getCameraState(),
        this.shadingMode,
        this.background,
        this.lightIntensity
      );
    };
    this._renderQueue = this._renderQueue.then(run, run);
    return this._renderQueue;
  }

  /** Release GPU resources held by any initialized backends. */
  dispose() {
    this.backends.webgl2?.dispose();
    this.backends.webgpu?.dispose();
  }

  _getCameraState() {
    const { yaw, pitch, distance, target } = this.orbit;
    const cp = Math.cos(pitch);
    return {
      eye: [
        target[0] + distance * cp * Math.sin(yaw),
        target[1] + distance * Math.sin(pitch),
        target[2] + distance * cp * Math.cos(yaw),
      ],
      target,
      fov: this.camera.fov,
      near: this.camera.near,
      far: this.camera.far,
    };
  }

  _applySceneIR(ir) {
    this.sceneIR = ir;
    this.modelMeta = {
      name: ir.name,
      format: ir.format,
      vertices: ir.vertices,
      triangles: ir.triangles,
      boundsRadius: ir.boundsRadius,
    };
    this.autoFitCamera();
    if (this.activeBackend) this.activeBackend.uploadScene(ir);
    return this.modelMeta;
  }
}
