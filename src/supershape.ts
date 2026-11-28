// 3D supershapes: the spherical product of two superformulas, one giving the
// radius around the equator (longitude) and one from pole to pole (latitude).

export interface SuperParams {
  m: number;
  n1: number;
  n2: number;
  n3: number;
  a: number;
  b: number;
}

/**
 * Superformula radii at `count` angles from `from` to `to` inclusive.
 *
 * `spikeLimit` caps the ratio of the largest radius to the smallest. With
 * large exponents the raw formula gives spikes many orders of magnitude longer
 * than the body, which in 3D leaves nothing but needles. The cap is applied by
 * raising every radius to a power below 1, which is the same as increasing n1,
 * so the result is still a superformula curve.
 *
 * The radii keep their absolute size. In the 3D product the equatorial radius
 * scales width but not height, so rescaling it would change the proportions.
 */
export function superProfile(
  p: SuperParams, count: number, from: number, to: number, spikeLimit: number,
): Float64Array {
  // Work with log(radius): the radius itself can overflow.
  const logR = new Float64Array(count);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < count; i++) {
    const t = (p.m * (from + ((to - from) * i) / (count - 1))) / 4;
    const sum =
      Math.pow(Math.abs(Math.cos(t) / p.a), p.n2) + Math.pow(Math.abs(Math.sin(t) / p.b), p.n3);
    const l = -Math.log(sum) / p.n1;
    logR[i] = l;
    if (Number.isFinite(l)) { if (l < lo) lo = l; if (l > hi) hi = l; }
  }
  const out = new Float64Array(count);
  if (!Number.isFinite(lo)) return out.fill(NaN);
  const spread = hi - lo;
  const power = spread > 0 ? Math.min(1, Math.log(spikeLimit) / spread) : 1;
  for (let i = 0; i < count; i++) {
    const l = Math.min(Math.max(logR[i], lo), hi); // infinities sit at the extremes
    out[i] = Math.exp(power * l);
  }
  return out;
}

export interface ShapeBuffers {
  position: Float32Array;
  /** Surface tangents along longitude and latitude, for exact normals while morphing. */
  tangentU: Float32Array;
  tangentV: Float32Array;
}

export function makeBuffers(segU: number, segV: number): ShapeBuffers {
  const n = (segU + 1) * (segV + 1) * 3;
  return { position: new Float32Array(n), tangentU: new Float32Array(n), tangentV: new Float32Array(n) };
}

/**
 * Fills `out` with the supershape on a (segU + 1) x (segV + 1) grid, centred
 * and scaled so its bounding box fits [-1, 1]. Returns false if the shape is
 * degenerate (infinite or collapsed), in which case `out` is left untouched.
 */
export function fillShape(
  lon: SuperParams, lat: SuperParams, segU: number, segV: number, out: ShapeBuffers,
  spikeLimit = Infinity,
): boolean {
  const cols = segU + 1, rows = segV + 1;
  const cx = new Float64Array(cols), cz = new Float64Array(cols);
  const rLon = superProfile(lon, cols, -Math.PI, Math.PI, spikeLimit);
  for (let i = 0; i < cols; i++) {
    const theta = -Math.PI + (2 * Math.PI * i) / segU;
    cx[i] = rLon[i] * Math.cos(theta);
    cz[i] = rLon[i] * Math.sin(theta);
  }
  const ring = new Float64Array(rows), height = new Float64Array(rows);
  const rLat = superProfile(lat, rows, -Math.PI / 2, Math.PI / 2, spikeLimit);
  for (let j = 0; j < rows; j++) {
    const phi = -Math.PI / 2 + (Math.PI * j) / segV;
    ring[j] = rLat[j] * Math.cos(phi);
    height[j] = rLat[j] * Math.sin(phi);
  }

  // The product is separable, so the bounding box is too.
  const range = (a: Float64Array) => {
    let lo = Infinity, hi = -Infinity;
    for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; }
    return [lo, hi];
  };
  const [x0, x1] = range(cx), [z0, z1] = range(cz), [r0, r1] = range(ring), [y0, y1] = range(height);
  const corners = (lo: number, hi: number) => [lo * r0, lo * r1, hi * r0, hi * r1];
  const xs = corners(x0, x1), zs = corners(z0, z1);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minZ = Math.min(...zs), maxZ = Math.max(...zs);
  const extent = Math.max(maxX - minX, y1 - y0, maxZ - minZ);
  if (!Number.isFinite(extent) || extent <= 0) return false;
  const scale = 2 / extent;
  if (!Number.isFinite(scale)) return false;
  const ox = (minX + maxX) / 2, oy = (y0 + y1) / 2, oz = (minZ + maxZ) / 2;

  const pos = out.position;
  for (let j = 0, k = 0; j < rows; j++) {
    for (let i = 0; i < cols; i++, k += 3) {
      pos[k] = (cx[i] * ring[j] - ox) * scale;
      pos[k + 1] = (height[j] - oy) * scale;
      pos[k + 2] = (cz[i] * ring[j] - oz) * scale;
    }
  }

  // Tangents by central differences on the grid (wrapping around longitude).
  const tu = out.tangentU, tv = out.tangentV;
  for (let j = 0; j < rows; j++) {
    const jm = Math.max(j - 1, 0), jp = Math.min(j + 1, segV);
    for (let i = 0; i < cols; i++) {
      const im = i === 0 ? segU - 1 : i - 1, ip = i === segU ? 1 : i + 1;
      const k = (j * cols + i) * 3;
      const a = (j * cols + im) * 3, b = (j * cols + ip) * 3;
      const c = (jm * cols + i) * 3, d = (jp * cols + i) * 3;
      for (let e = 0; e < 3; e++) {
        tu[k + e] = pos[b + e] - pos[a + e];
        tv[k + e] = pos[d + e] - pos[c + e];
      }
    }
  }
  return true;
}

export function gridIndex(segU: number, segV: number): Uint32Array {
  const cols = segU + 1;
  const index = new Uint32Array(segU * segV * 6);
  let k = 0;
  for (let j = 0; j < segV; j++) {
    for (let i = 0; i < segU; i++) {
      const a = j * cols + i, b = a + 1, c = a + cols, d = c + 1;
      index[k++] = a; index[k++] = c; index[k++] = b;
      index[k++] = b; index[k++] = c; index[k++] = d;
    }
  }
  return index;
}
