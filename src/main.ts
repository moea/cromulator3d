import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { ShaderPass } from "three/examples/jsm/postprocessing/ShaderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import GUI from "lil-gui";
import { fillShape, gridIndex, makeBuffers, type SuperParams } from "./supershape";

// Cromulator in 3D: random supershapes, morphing the way cromulator does.
// It teases towards the next shape in four back-and-forth swings of growing
// reach, then snaps to a different shape altogether, and starts again.

const SEG_U = 768;
const SEG_V = 384;

// ------------------------------------------------------------- parameters ---
type ParamKey = keyof SuperParams;
interface Bound { min: number; max: number; step: number; clamp: boolean }

// Cromulator's default ranges for m and the exponents. a and b only matter
// through the balance a^n2 / b^n3 between the two terms, and with exponents
// this large anything far from 1 lets one term swamp the other, so they are
// kept close to 1.
const bounds: Record<ParamKey, Bound> = {
  a: { min: 0.8, max: 1.25, step: 0.05, clamp: false },
  b: { min: 0.8, max: 1.25, step: 0.05, clamp: false },
  m: { min: 2, max: 20, step: 2, clamp: false },
  n1: { min: 2, max: 80, step: 2, clamp: false },
  n2: { min: 4, max: 80, step: 2, clamp: false },
  n3: { min: 4, max: 80, step: 2, clamp: false },
};
const limits: Record<ParamKey, [number, number]> = {
  a: [0, 20], b: [0, 20], m: [0, 20], n1: [0, 80], n2: [0, 80], n3: [0, 80],
};

const settings = {
  // shapes
  sameFormula: false, // use one superformula for both longitude and latitude
  spikeLimit: 4, // longest radius / shortest, per formula; cromulator itself has no limit
  // motion
  speed: 1,
  // Every Nth switch swerves to a shape that was not teased, with a burst:
  // implode, flash, sparks. The others settle into the teased shape. 0 = never.
  burstEvery: 3,
  springy: false, // overshoot and settle; off gives cromulator's linear timing
  stagger: 0.8, // how far the morph lags from one pole to the other; 0 = all at once
  twist: 1.6, // radians each band is wrung about the vertical axis while it changes
  frontGlow: 0.5, // light given off by the part of the surface that is mid-change
  spinSeconds: 5, // one turn, as cromulator's CSS spin
  tumble: true, // slowly rock about the other two axes
  // light
  lightAngle: 215, // degrees around the vertical axis; 0 is from the camera, 180 from behind
  density: 7, // how quickly the material absorbs light passing through it
  glow: 1.6, // strength of the light that comes out the far side
  softness: 6, // blur of the transmitted light, in light-map texels
  // finish
  bloom: 0.35,
  blur: 9, // depth of field: pixels of blur per unit of distance from the focus
  darkBackground: false,
  randomColor: false, // a new hue for every shape; off keeps cromulator's pink
  lines: false,
  // testing
  seed: 0,
  still: false, // hold the choreography (for screenshots)
  at: 0, // with still: milliseconds into the choreography to hold at
  gui: true,
};

const query = new URLSearchParams(location.search);
for (const key of Object.keys(settings) as (keyof typeof settings)[]) {
  const raw = query.get(key);
  if (raw === null) continue;
  const target = settings as Record<string, number | boolean>;
  if (typeof settings[key] === "boolean") target[key] = raw !== "false" && raw !== "0";
  else if (Number.isFinite(Number(raw))) target[key] = Number(raw);
}

// Small seeded generator, so ?seed=N reproduces a sequence of shapes.
let rngState = (settings.seed || Math.floor(Math.random() * 2 ** 32)) >>> 0;
function random() {
  rngState = (rngState + 0x6d2b79f5) >>> 0;
  let t = rngState;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function randomParams(): SuperParams {
  const pick = (key: ParamKey) => {
    const b = bounds[key];
    if (b.clamp || b.max <= b.min) return b.min;
    const steps = Math.floor((b.max - b.min) / b.step + 1e-9);
    return b.min + b.step * Math.floor(random() * (steps + 1));
  };
  return {
    a: Math.max(pick("a"), 0.1), b: Math.max(pick("b"), 0.1),
    m: pick("m"), n1: pick("n1"), n2: pick("n2"), n3: pick("n3"),
  };
}

// ------------------------------------------------------------------ scene ---
// Antialiasing is done by the multisampled target the scene is rendered into.
const renderer = new THREE.WebGLRenderer({ antialias: false });
const pixelRatio = Math.min(window.devicePixelRatio, 2);
renderer.setPixelRatio(pixelRatio);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.NeutralToneMapping;
document.body.appendChild(renderer.domElement);
const canvas = renderer.domElement;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 0, 4.0);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;

// Layer 1 holds things only the main camera should see (the backdrop).
const BACKDROP_LAYER = 1;
camera.layers.enable(BACKDROP_LAYER);

// Two shapes live in the vertex buffers at once; the shader blends them.
const shapes = [makeBuffers(SEG_U, SEG_V), makeBuffers(SEG_U, SEG_V)];
const geometry = new THREE.BufferGeometry();
const attributes = shapes.map((s, i) => {
  const set = {
    position: new THREE.BufferAttribute(s.position, 3),
    tangentU: new THREE.BufferAttribute(s.tangentU, 3),
    tangentV: new THREE.BufferAttribute(s.tangentV, 3),
  };
  geometry.setAttribute(i === 0 ? "position" : "position1", set.position);
  geometry.setAttribute(`tangentU${i}`, set.tangentU);
  geometry.setAttribute(`tangentV${i}`, set.tangentV);
  return set;
});
{
  const uv = new Float32Array((SEG_U + 1) * (SEG_V + 1) * 2);
  for (let j = 0, k = 0; j <= SEG_V; j++) {
    for (let i = 0; i <= SEG_U; i++) { uv[k++] = i / SEG_U; uv[k++] = j / SEG_V; }
  }
  geometry.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  geometry.setIndex(new THREE.BufferAttribute(gridIndex(SEG_U, SEG_V), 1));
}

// Colour. Each shape has its own palette: a pale body colour, a lighter and
// slightly shifted colour towards its tips, the deeper colour of light that
// has passed through it, and a dark background tint. The two palettes are
// blended by the same per-vertex amount as the shapes, so colour sweeps
// across the surface with the morph.
interface Palette { body: THREE.Color; tip: THREE.Color; inner: THREE.Color; bgCentre: THREE.Color; bgEdge: THREE.Color }
const makePalette = (): Palette => ({
  body: new THREE.Color(), tip: new THREE.Color(), inner: new THREE.Color(),
  bgCentre: new THREE.Color(), bgEdge: new THREE.Color(),
});
const palettes = [makePalette(), makePalette()];
let lastHue = Math.random();
function choosePalette(slot: number) {
  const pal = palettes[slot];
  if (!settings.randomColor) {
    pal.body.setRGB(1.0, 0.753, 0.796, THREE.SRGBColorSpace); // pink
    pal.tip.setRGB(1.0, 0.86, 0.88, THREE.SRGBColorSpace);
    pal.inner.setRGB(1.0, 0.42, 0.5); // already linear
    pal.bgCentre.setRGB(0.165, 0.11, 0.18, THREE.SRGBColorSpace);
    pal.bgEdge.setRGB(0.03, 0.022, 0.04, THREE.SRGBColorSpace);
    return;
  }
  // Keep consecutive shapes at least a sixth of the colour wheel apart.
  const hue = (lastHue + 1 / 6 + (Math.random() * 2) / 3) % 1;
  lastHue = hue;
  pal.body.setHSL(hue, 0.85, 0.8, THREE.SRGBColorSpace);
  pal.tip.setHSL((hue + 0.07) % 1, 0.9, 0.88, THREE.SRGBColorSpace);
  pal.inner.setHSL((hue + 0.96) % 1, 1.0, 0.6, THREE.SRGBColorSpace);
  pal.bgCentre.setHSL((hue + 0.08) % 1, 0.45, 0.085, THREE.SRGBColorSpace);
  pal.bgEdge.setHSL((hue + 0.08) % 1, 0.5, 0.02, THREE.SRGBColorSpace);
}

// Translucency. A second camera looks at the shape from the light and records
// how far away the first surface it sees is. For any point being shaded, the
// difference between its own distance from the light and that first-surface
// distance is how far the light has travelled through (or behind) the shape to
// get there. Light is absorbed along that path, green and blue faster than
// red, so thin fins and spike tips glow pale and thicker parts deep red.
const LIGHT_MAP_SIZE = 2048;
const LIGHT_FAR = 10;
const lightCamera = new THREE.OrthographicCamera(-1.9, 1.9, 1.9, -1.9, 0.1, LIGHT_FAR);
const lightTarget = new THREE.WebGLRenderTarget(LIGHT_MAP_SIZE, LIGHT_MAP_SIZE, {
  type: THREE.FloatType,
  minFilter: THREE.NearestFilter,
  magFilter: THREE.NearestFilter,
});
const lightDirection = new THREE.Vector3(); // from the shape towards the light
function placeLight() {
  const az = THREE.MathUtils.degToRad(settings.lightAngle);
  lightDirection.set(Math.sin(az) * 0.9, 0.45, Math.cos(az) * 0.9).normalize();
  lightCamera.position.copy(lightDirection).multiplyScalar(5);
  lightCamera.lookAt(0, 0, 0);
  lightCamera.updateMatrixWorld();
}
placeLight();

// The morph, shared by both passes. uProgress is how far we are from the
// resting shape (uFrom) towards the other one; it can overshoot 0..1 a little.
// With stagger, the change sweeps from one pole to the other instead of
// happening everywhere at once.
const progressUniform = { value: 0 };
const fromUniform = { value: 0 };
const staggerUniform = { value: settings.stagger };
const twistUniform = { value: settings.twist };
const morphGLSL = /* glsl */ `
  attribute vec3 position1;
  attribute vec3 tangentU0;
  attribute vec3 tangentU1;
  attribute vec3 tangentV0;
  attribute vec3 tangentV1;
  uniform float uProgress;
  uniform float uFrom;
  uniform float uStagger;
  uniform float uTwist;

  struct Morph {
    float blend;    // from shape 0 to shape 1 at this vertex
    float dBlend;   // its rate of change per unit of uv.y
    float busy;     // 0 at rest, 1 when this vertex is half-way through changing
    float angle;    // twist about the vertical axis
    float dAngle;   // its rate of change per unit of uv.y
  };

  Morph morphState() {
    float base = clamp(uProgress, 0.0, 1.0);
    float over = uProgress - base;
    float raw = base * (1.0 + uStagger) - uStagger * uv.y;
    float c = clamp(raw, 0.0, 1.0);
    bool wave = uStagger > 0.0;
    float m = wave ? c * c * (3.0 - 2.0 * c) : c;
    float dm = wave && raw > 0.0 && raw < 1.0 ? -uStagger * 6.0 * c * (1.0 - c) : 0.0;

    // Each band is wrung most when it is half-way through its change, so the
    // twist travels with the wave. Without a wave, wring the two halves in
    // opposite directions instead, or the whole shape would just turn.
    float bump = 4.0 * m * (1.0 - m);
    float dBump = 4.0 * (1.0 - 2.0 * m) * dm;
    float f = wave ? 1.0 : 2.0 * uv.y - 1.0;
    float df = wave ? 0.0 : 2.0;

    Morph s;
    s.blend = uFrom < 0.5 ? m + over : 1.0 - m - over;
    s.dBlend = uFrom < 0.5 ? dm : -dm;
    s.busy = bump;
    s.angle = uTwist * bump * f;
    s.dAngle = uTwist * (dBump * f + bump * df);
    return s;
  }

  vec3 turnY(vec3 p, float angle) {
    float c = cos(angle), s = sin(angle);
    return vec3(p.x * c + p.z * s, p.y, -p.x * s + p.z * c);
  }
`;
const morphUniforms = {
  uProgress: progressUniform, uFrom: fromUniform, uStagger: staggerUniform, uTwist: twistUniform,
};

// Pass 1: distance from the light, stored as LIGHT_FAR - distance so that the
// cleared value 0 means "nothing here".
const lightDepthMaterial = new THREE.ShaderMaterial({
  side: THREE.DoubleSide,
  uniforms: { ...morphUniforms },
  vertexShader: /* glsl */ `
    ${morphGLSL}
    varying float vDepth;
    void main() {
      Morph s = morphState();
      vec4 mv = modelViewMatrix * vec4(turnY(mix(position, position1, s.blend), s.angle), 1.0);
      vDepth = -mv.z;
      gl_Position = projectionMatrix * mv;
    }
  `,
  fragmentShader: /* glsl */ `
    varying float vDepth;
    void main() {
      gl_FragColor = vec4(${LIGHT_FAR.toFixed(1)} - vDepth, 0.0, 0.0, 1.0);
    }
  `,
});

// Pass 2: the shape. Colour is linear and unclamped; alpha carries distance
// from the camera for the depth-of-field pass.
const material = new THREE.ShaderMaterial({
  side: THREE.DoubleSide,
  uniforms: {
    ...morphUniforms,
    uLines: { value: settings.lines ? 1 : 0 },
    uLightMap: { value: lightTarget.texture },
    uLightView: { value: lightCamera.matrixWorldInverse },
    uLightProjection: { value: lightCamera.projectionMatrix },
    uLightDirection: { value: lightDirection },
    uDensity: { value: settings.density },
    uGlow: { value: settings.glow },
    uSoftness: { value: settings.softness },
    uFrontGlow: { value: settings.frontGlow },
    uFlash: { value: 0 },
    uBody: { value: palettes.map((p) => p.body) },
    uTip: { value: palettes.map((p) => p.tip) },
    uInner: { value: palettes.map((p) => p.inner) },
  },
  vertexShader: /* glsl */ `
    ${morphGLSL}
    varying float vBlend;
    varying float vRadius;
    varying vec3 vNormal;
    varying vec3 vFallback;
    varying vec3 vViewPos;
    varying vec3 vWorldPos;
    varying vec2 vUv;
    varying float vActive;

    void main() {
      Morph s = morphState();
      vec3 p = turnY(mix(position, position1, s.blend), s.angle);
      // Blending tangents the same way as positions gives the exact normal of
      // the in-between surface. Where the blend or the twist varies over the
      // surface, the tangent in that direction picks up extra terms. (The
      // stored tangents span two grid rows, hence the 2 / rows.)
      float span = ${(2 / SEG_V).toFixed(8)};
      vec3 tu = turnY(mix(tangentU0, tangentU1, s.blend), s.angle);
      vec3 tv = turnY(mix(tangentV0, tangentV1, s.blend) + (position1 - position) * s.dBlend * span, s.angle)
              + vec3(p.z, 0.0, -p.x) * s.dAngle * span;
      vActive = s.busy;
      vBlend = clamp(s.blend, 0.0, 1.0);
      vRadius = length(mix(position, position1, vBlend));
      vNormal = normalMatrix * cross(tv, tu);
      vFallback = normalMatrix * p;
      vWorldPos = (modelMatrix * vec4(p, 1.0)).xyz;
      vec4 mv = modelViewMatrix * vec4(p, 1.0);
      vViewPos = mv.xyz;
      vUv = uv;
      gl_Position = projectionMatrix * mv;
    }
  `,
  fragmentShader: /* glsl */ `
    uniform float uLines;
    uniform sampler2D uLightMap;
    uniform mat4 uLightView;
    uniform mat4 uLightProjection;
    uniform vec3 uLightDirection;
    uniform float uDensity;
    uniform float uGlow;
    uniform float uSoftness;
    uniform float uFrontGlow;
    uniform float uFlash;
    uniform vec3 uBody[2];
    uniform vec3 uTip[2];
    uniform vec3 uInner[2];
    varying float vBlend;
    varying float vRadius;
    varying float vActive;
    varying vec3 vNormal;
    varying vec3 vFallback;
    varying vec3 vViewPos;
    varying vec3 vWorldPos;
    varying vec2 vUv;

    // Fraction of the light, per colour channel, that reaches this point.
    vec3 transmission(vec3 sigma) {
      vec4 inLight = uLightView * vec4(vWorldPos, 1.0);
      float depth = -inLight.z;
      vec2 uv = (uLightProjection * inLight).xy * 0.5 + 0.5;
      vec3 sum = vec3(0.0);
      // Averaging over a small disc softens the result, as scattering would.
      for (int i = 0; i < 16; i++) {
        float a = 2.39996323 * float(i);                 // golden angle spiral
        float r = sqrt((float(i) + 0.5) / 16.0) * uSoftness / ${LIGHT_MAP_SIZE.toFixed(1)};
        float stored = texture2D(uLightMap, uv + r * vec2(cos(a), sin(a))).r;
        float first = stored > 0.0 ? ${LIGHT_FAR.toFixed(1)} - stored : depth;
        float through = max(depth - first - 0.012, 0.0);
        sum += exp(-sigma * through);
      }
      return sum / 16.0;
    }

    void main() {
      // The tangents vanish at the poles; fall back to the radial direction.
      vec3 n = dot(vNormal, vNormal) > 1e-16 ? normalize(vNormal) : normalize(vFallback);
      vec3 v = normalize(-vViewPos);
      if (dot(n, v) < 0.0) n = -n;   // shade both sides alike

      // This shape's colours (see the palettes), blended as the shapes are.
      vec3 inner = mix(uInner[0], uInner[1], vBlend);
      vec3 pink = mix(mix(uBody[0], uBody[1], vBlend), mix(uTip[0], uTip[1], vBlend),
                      smoothstep(0.55, 1.25, vRadius));
      // The material absorbs least in the colour of its inner glow, as skin or
      // a petal passes red.
      float brightest = max(inner.r, max(inner.g, inner.b));
      vec3 sigma = uDensity * clamp(1.3 - inner / brightest, 0.25, 1.2);
      vec3 darkgrey = pow(vec3(0.663), vec3(2.2));
      vec3 lightColor = vec3(1.0, 0.93, 0.85) * 2.6;

      vec3 l = normalize((viewMatrix * vec4(uLightDirection, 0.0)).xyz);
      float nl = dot(n, l);
      vec3 through = transmission(sigma);

      // Light landing on the side we are looking at. For the first surface the
      // light meets this is full strength; behind other layers it arrives
      // already filtered, which gives coloured shadows.
      vec3 direct = pink * lightColor * max(nl, 0.0) * through;

      // Light that entered on the far side and comes out towards us: strongest
      // when looking towards the light.
      float towardsLight = pow(max(dot(v, -l), 0.0), 3.0);
      vec3 glow = inner * lightColor * through * max(-nl, 0.0) * (0.55 + 1.6 * towardsLight) * uGlow;

      // Soft fill from the camera side and the sky, so unlit parts keep form.
      float fill = 0.5 + 0.5 * n.y;
      float front = max(dot(n, normalize(vec3(0.3, 0.2, 1.0))), 0.0);
      vec3 ambient = pink * (0.05 + 0.07 * fill + 0.1 * front);

      float spec = pow(max(dot(n, normalize(l + v)), 0.0), 80.0) * step(0.0, nl);
      vec3 color = ambient + direct + glow + lightColor * 0.25 * spec * through.g;

      // Thin dark-grey lines along the two parameter directions, standing in
      // for cromulator's stroke.
      vec2 g = vUv * vec2(96.0, 48.0);
      vec2 dist = abs(fract(g - 0.5) - 0.5) / max(fwidth(g), 1e-6);
      float line = 1.0 - smoothstep(0.0, 1.0, min(dist.x, dist.y));
      // Fade the lines out where they crowd together.
      line *= 1.0 - smoothstep(0.15, 0.5, max(fwidth(g).x, fwidth(g).y));
      color = mix(color, darkgrey * 0.4, 0.55 * line * uLines);

      // The part of the surface that is mid-change gives off light of its own,
      // so a bright band travels through the shape with the morph.
      float clearest = max(through.r, max(through.g, through.b));
      color += mix(inner, vec3(1.0), 0.35) * uFrontGlow * vActive * vActive * (0.6 + 0.8 * clearest);

      // The flash at the moment of the switch.
      color += vec3(1.0, 0.85, 0.75) * uFlash * 2.5;

      gl_FragColor = vec4(color, -vViewPos.z);
    }
  `,
});

const mesh = new THREE.Mesh(geometry, material);
mesh.frustumCulled = false; // the buffers change under it
const tilt = new THREE.Group();
tilt.rotation.x = 0.35;
tilt.add(mesh);
scene.add(tilt);

// Backdrop: a soft vignette drawn behind everything. Its alpha is the focus
// distance, so the depth-of-field pass leaves it (and the shape's antialiased
// edges against it) alone.
const backdropMaterial = new THREE.ShaderMaterial({
  depthTest: false,
  depthWrite: false,
  uniforms: {
    uDark: { value: settings.darkBackground ? 1 : 0 },
    uFocus: { value: 5 },
    uAspect: { value: window.innerWidth / window.innerHeight },
    uFlash: { value: 0 },
    uShock: { value: -1 }, // seconds since the burst, or negative for none
    uCentre: { value: new THREE.Color() },
    uEdge: { value: new THREE.Color() },
    uRing: { value: new THREE.Color(1, 0.55, 0.6) },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = vec4(position.xy, 1.0, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform float uDark;
    uniform float uFocus;
    uniform float uAspect;
    uniform float uFlash;
    uniform float uShock;
    uniform vec3 uCentre;
    uniform vec3 uEdge;
    uniform vec3 uRing;
    varying vec2 vUv;
    void main() {
      vec2 p = (vUv - 0.5) * vec2(uAspect, 1.0);
      float t = smoothstep(0.0, 0.95, length(p));
      vec3 dark = mix(uCentre, uEdge, t);
      vec3 light = pow(mix(vec3(0.9), vec3(0.72), t), vec3(2.2));
      vec3 color = mix(light, dark, uDark);

      // The switch: a flash behind the shape, then a ring that races outward,
      // widening and fading as it goes.
      float len = length(p);
      color += mix(uRing, vec3(1.0), 0.3) * uFlash * 0.7 * exp(-len * len * 9.0);
      if (uShock >= 0.0) {
        float radius = 1.1 * pow(uShock, 0.6);
        float width = 0.012 + 0.05 * uShock;
        float ring = exp(-pow((len - radius) / width, 2.0)) * exp(-2.5 * uShock);
        // Light added to a pale background barely shows, so there the ring is
        // drawn as a band of deep, saturated colour instead.
        color += uRing * ring * 2.2 * uDark;
        color = mix(color, uRing * uRing * 0.9, (1.0 - uDark) * clamp(ring * 1.5, 0.0, 1.0));
      }
      gl_FragColor = vec4(color, uFocus);
    }
  `,
});
const backdrop = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), backdropMaterial);
backdrop.frustumCulled = false;
backdrop.renderOrder = -1;
backdrop.layers.set(BACKDROP_LAYER);
scene.add(backdrop);

// Sparks: at the switch, points scattered over the old shape fly outward from
// the core, so the burst briefly carries the outline of what was there.
const SPARKS = 7000;
const SPARK_LIFE = 1.6;
const sparkStart = new Float32Array(SPARKS * 3);
const sparkGeometry = new THREE.BufferGeometry();
sparkGeometry.setAttribute("position", new THREE.BufferAttribute(sparkStart, 3));
{
  const seed = new Float32Array(SPARKS);
  for (let i = 0; i < SPARKS; i++) seed[i] = Math.random();
  sparkGeometry.setAttribute("seed", new THREE.BufferAttribute(seed, 1));
}
const sparkMaterial = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite: false,
  // Add to the colour but leave alpha alone: it holds depth for the blur pass.
  blending: THREE.CustomBlending,
  blendEquation: THREE.AddEquation,
  blendSrc: THREE.OneFactor,
  blendDst: THREE.OneFactor,
  blendSrcAlpha: THREE.ZeroFactor,
  blendDstAlpha: THREE.OneFactor,
  uniforms: {
    uTime: { value: -1 },
    uSize: { value: 1 },
    uColor: { value: new THREE.Color(1, 0.5, 0.45) },
    uDark: { value: settings.darkBackground ? 1 : 0 },
  },
  vertexShader: /* glsl */ `
    attribute float seed;
    uniform float uTime;
    uniform float uSize;
    uniform float uDark;
    varying float vFade;
    void main() {
      float life = ${SPARK_LIFE.toFixed(2)} * (0.55 + 0.45 * fract(seed * 7.31));
      float t = clamp(uTime / life, 0.0, 1.0);
      // Fast at first, slowing as if through air.
      float travel = (1.2 + 2.6 * fract(seed * 3.17)) * (1.0 - exp(-3.0 * uTime)) * 0.73;
      vec3 jitter = vec3(fract(seed * 11.3), fract(seed * 17.7), fract(seed * 23.1)) - 0.5;
      vec3 dir = normalize(position + 0.25 * jitter);
      vec3 p = position * 0.1 + dir * travel * (0.4 + length(position));
      vec4 mv = modelViewMatrix * vec4(p, 1.0);
      vFade = (1.0 - t) * (1.0 - t);
      // Painted dots need to be larger than glowing ones to read as well.
      gl_PointSize = uSize * mix(1.8, 1.0, uDark) * (0.5 + fract(seed * 5.7)) * (0.4 + 0.6 * vFade) / -mv.z;
      gl_Position = projectionMatrix * mv;
    }
  `,
  fragmentShader: /* glsl */ `
    uniform vec3 uColor;
    uniform float uDark;
    varying float vFade;
    void main() {
      float a = smoothstep(0.5, 0.0, length(gl_PointCoord - 0.5));
      // On dark: bright points, added. On light: opaque dots of deep colour.
      vec3 glowing = mix(uColor, vec3(1.0), 0.15) * 4.0 * a * vFade;
      gl_FragColor = uDark > 0.5 ? vec4(glowing, 0.0) : vec4(uColor * uColor * 0.9, min(a * 1.6, 1.0) * min(vFade * 1.8, 1.0));
    }
  `,
});
const sparks = new THREE.Points(sparkGeometry, sparkMaterial);
sparks.frustumCulled = false;
sparks.visible = false;
sparks.renderOrder = 1;
sparks.layers.set(BACKDROP_LAYER); // keep them out of the light's view
tilt.add(sparks);

// Sparks are added light on a dark background and painted dots on a light
// one. Either way alpha in the framebuffer is left alone (it holds depth).
function applyBackground() {
  const dark = settings.darkBackground;
  backdropMaterial.uniforms.uDark.value = dark ? 1 : 0;
  sparkMaterial.uniforms.uDark.value = dark ? 1 : 0;
  sparkMaterial.blendSrc = dark ? THREE.OneFactor : THREE.SrcAlphaFactor;
  sparkMaterial.blendDst = dark ? THREE.OneFactor : THREE.OneMinusSrcAlphaFactor;
}
applyBackground();

function emitSparks(slot: number) {
  const source = shapes[slot].position;
  const count = source.length / 3;
  for (let i = 0; i < SPARKS; i++) {
    const k = Math.floor(Math.random() * count) * 3;
    sparkStart[3 * i] = source[k];
    sparkStart[3 * i + 1] = source[k + 1];
    sparkStart[3 * i + 2] = source[k + 2];
  }
  sparkGeometry.attributes.position.needsUpdate = true;
  sparks.rotation.copy(mesh.rotation);
  // Sparks take the colour of the shape that is going; the flash and the
  // shockwave take the colour of the one arriving.
  sparkMaterial.uniforms.uColor.value.copy(palettes[slot].inner);
  backdropMaterial.uniforms.uRing.value.copy(palettes[1 - slot].inner);
}

// ---------------------------------------------------------- post-process ---
// Depth of field: each pixel gathers from a disc of neighbours, taking a
// neighbour only if that neighbour is blurred enough to reach this far.
const dofShader = {
  uniforms: {
    tDiffuse: { value: null },
    uPixel: { value: new THREE.Vector2() },
    uFocus: { value: 5 },
    uAperture: { value: settings.blur },
    uMaxBlur: { value: 8 * pixelRatio },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform vec2 uPixel;
    uniform float uFocus;
    uniform float uAperture;
    uniform float uMaxBlur;
    varying vec2 vUv;

    float blurSize(float depth) {
      return min(abs(depth - uFocus) * uAperture, uMaxBlur);
    }

    void main() {
      vec4 centre = texture2D(tDiffuse, vUv);
      float centreSize = blurSize(centre.a);
      vec3 color = centre.rgb;
      float total = 1.0;
      float radius = 1.0;
      for (float angle = 0.0; radius < uMaxBlur; angle += 2.39996323) {
        vec4 s = texture2D(tDiffuse, vUv + vec2(cos(angle), sin(angle)) * uPixel * radius);
        float size = blurSize(s.a);
        // Something behind this pixel must not smear over it more than this
        // pixel is itself blurred.
        if (s.a > centre.a) size = min(size, centreSize * 2.0);
        color += mix(color / total, s.rgb, smoothstep(radius - 0.5, radius + 0.5, size));
        total += 1.0;
        radius += 1.5 / radius;
      }
      gl_FragColor = vec4(color / total, 1.0);
    }
  `,
};

const composer = new EffectComposer(
  renderer,
  new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 }),
);
composer.addPass(new RenderPass(scene, camera));
const dofPass = new ShaderPass(dofShader);
composer.addPass(dofPass);
const bloomPass = new UnrealBloomPass(new THREE.Vector2(1, 1), settings.bloom, 0.6, 1.0);
composer.addPass(bloomPass);
composer.addPass(new OutputPass());

function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  composer.setPixelRatio(pixelRatio);
  composer.setSize(w, h);
  dofPass.uniforms.uPixel.value.set(1 / (w * pixelRatio), 1 / (h * pixelRatio));
  backdropMaterial.uniforms.uAspect.value = w / h;
  sparkMaterial.uniforms.uSize.value = 0.03 * h * pixelRatio;
}
resize();
window.addEventListener("resize", resize);

// -------------------------------------------------------------- morphing ---
/** Puts a new random shape into one of the two buffer sets. */
function generateInto(slot: number) {
  for (let attempt = 0; attempt < 200; attempt++) {
    const lon = randomParams();
    const lat = settings.sameFormula ? lon : randomParams();
    if (!fillShape(lon, lat, SEG_U, SEG_V, shapes[slot], settings.spikeLimit)) continue; // unscalable; try again
    attributes[slot].position.needsUpdate = true;
    attributes[slot].tangentU.needsUpdate = true;
    attributes[slot].tangentV.needsUpdate = true;
    choosePalette(slot);
    return;
  }
  throw new Error("could not generate a shape from these ranges");
}

let from = 0; // which buffer set holds the shape we are resting on
let cycleMs = 0;
let snapping = false;
generateInto(0);
generateInto(1);

const TEASE_MS = 1000; // each way
const TEASES = 4;
const SNAP_MS = 400;
const SPRINGY_SNAP_MS = 900;
const BURST_MS = 1100;
const FLASH_AT = 0.33; // fraction of the burst at which the shape is smallest

let switches = 0;
let popping = false; // this switch is a burst into an unseen shape
let forcePop = false;
let burstPhase = -1; // 0..1 through the burst, or negative when not bursting
let burstClock = -1; // seconds since the flash, or negative when it has died away

/** Size of the shape through the burst: implode, then out past full size and settle. */
function burstScale(u: number) {
  if (u < FLASH_AT) return 1 - 0.9 * (u / FLASH_AT) ** 3;
  const v = (u - FLASH_AT) / (1 - FLASH_AT);
  return 0.1 + 0.9 * (1 - Math.exp(-7 * v) * Math.cos(9 * v));
}
const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};

// Shoots about 10% past the end, then comes back to it.
const backOut = (t: number) => 1 + 2.70158 * (t - 1) ** 3 + 1.70158 * (t - 1) ** 2;
// Arrives fast and rings down around the end.
const ringOut = (t: number) => 1 - Math.exp(-6 * t) * Math.cos(10 * t);

/** Advances the choreography; returns how far towards the other shape we are. */
function advance(dtMs: number): number {
  cycleMs += dtMs;
  if (burstClock >= 0) {
    burstClock += dtMs / 1000;
    if (burstClock > 3) burstClock = -1;
  }
  const teaseEnd = TEASES * 2 * TEASE_MS;
  if (cycleMs < teaseEnd) {
    const i = Math.floor(cycleMs / (2 * TEASE_MS));
    const q = (cycleMs - i * 2 * TEASE_MS) / TEASE_MS;
    const reach = (i + 0.2) / 2; // 10%, 60%, then all the way
    if (settings.springy) return (q < 1 ? backOut(q) : 1 - backOut(q - 1)) * Math.min(reach, 1);
    return Math.min((q < 1 ? q : 2 - q) * reach, 1);
  }
  if (!snapping) {
    // Back on the resting shape. Usually we now simply go to the shape that
    // was teased. Every so often, swap it for one nobody has seen and burst.
    switches++;
    popping = forcePop || (settings.burstEvery > 0 && switches % settings.burstEvery === 0);
    forcePop = false;
    if (popping) generateInto(1 - from);
    snapping = true;
  }
  const duration = popping ? BURST_MS : settings.springy ? SPRINGY_SNAP_MS : SNAP_MS;
  const x = (cycleMs - teaseEnd) / duration;
  if (x < 1 && !popping) return settings.springy ? ringOut(x) : x;
  if (x < 1) {
    if (burstPhase < FLASH_AT && x >= FLASH_AT) {
      emitSparks(from); // from the shape that is disappearing
      burstClock = 0;
    }
    burstPhase = x;
    // Swap shapes while it is too small and bright to see the change.
    return smoothstep(0.25, 0.45, x);
  }
  burstPhase = -1;
  // Arrived. The new shape becomes the resting one; pick the next to tease.
  from = 1 - from;
  generateInto(1 - from);
  snapping = false;
  cycleMs = 0;
  return 0;
}

// -------------------------------------------------------------------- gui ---
const gui = new GUI({ title: "Cromulator 3D" });
gui.add({ next: () => { cycleMs = TEASES * 2 * TEASE_MS; snapping = false; forcePop = true; } }, "next").name("new shape now");

const motion = gui.addFolder("motion");
motion.add(settings, "speed", 0.1, 4, 0.1);
motion.add(settings, "burstEvery", 0, 10, 1).name("burst every N switches");
motion.add(settings, "springy");
motion.add(settings, "stagger", 0, 2, 0.05).onChange((v: number) => (staggerUniform.value = v));
motion.add(settings, "twist", 0, 6.3, 0.05).onChange((v: number) => (twistUniform.value = v));
motion.add(settings, "frontGlow", 0, 4, 0.05).name("wavefront glow")
  .onChange((v: number) => (material.uniforms.uFrontGlow.value = v));
motion.add(settings, "spinSeconds", 1, 30, 0.5).name("seconds per turn");
motion.add(settings, "tumble");

const light = gui.addFolder("light");
light.add(settings, "lightAngle", 0, 360, 1).name("light angle").onChange(placeLight);
light.add(settings, "density", 0.5, 30, 0.1).onChange((v: number) => (material.uniforms.uDensity.value = v));
light.add(settings, "glow", 0, 4, 0.05).onChange((v: number) => (material.uniforms.uGlow.value = v));
light.add(settings, "softness", 0, 20, 0.5).onChange((v: number) => (material.uniforms.uSoftness.value = v));

const finish = gui.addFolder("finish");
finish.add(settings, "bloom", 0, 1.5, 0.01).onChange((v: number) => (bloomPass.strength = v));
finish.add(settings, "blur", 0, 30, 0.5).name("depth of field");
finish.add(settings, "darkBackground").name("dark background").onChange(applyBackground);
finish.add(settings, "randomColor").name("colour per shape").onChange(() => {
  choosePalette(0);
  choosePalette(1);
});
finish.add(settings, "lines").onChange((v: boolean) => (material.uniforms.uLines.value = v ? 1 : 0));

const shapeFolder = gui.addFolder("shapes");
shapeFolder.add(settings, "sameFormula").name("one formula for both");
shapeFolder.add(settings, "spikeLimit", 1.2, 200, 0.1).name("spike limit");
for (const key of Object.keys(bounds) as ParamKey[]) {
  const folder = shapeFolder.addFolder(key);
  const [lo, hi] = limits[key];
  folder.add(bounds[key], "min", lo, hi, 0.05);
  folder.add(bounds[key], "max", lo, hi, 0.05);
  folder.add(bounds[key], "step", [0.05, 0.1, 0.5, 1, 2]);
  folder.add(bounds[key], "clamp").name("clamp to min");
  folder.close();
}
shapeFolder.close();
gui.close(); // start collapsed; click the title to open
if (!settings.gui) gui.hide();

// ------------------------------------------------------------------- loop ---
// ?still=1&at=3000 fast-forwards the choreography to a moment and holds it.
let held = 0;
for (let t = 0; settings.still && t < settings.at; t += 10) held = advance(10);

const clock = new THREE.Clock();
let tumbleTime = 0;
renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.1);
  progressUniform.value = settings.still ? held : advance(dt * 1000 * settings.speed);
  fromUniform.value = from;

  // The background tint follows the shape's colour.
  const towards = Math.min(Math.max(progressUniform.value, 0), 1);
  backdropMaterial.uniforms.uCentre.value.lerpColors(palettes[from].bgCentre, palettes[1 - from].bgCentre, towards);
  backdropMaterial.uniforms.uEdge.value.lerpColors(palettes[from].bgEdge, palettes[1 - from].bgEdge, towards);

  // The switch: spin up and implode, flash, burst out.
  const bursting = burstPhase >= 0;
  const flash = bursting ? Math.exp(-(((burstPhase - FLASH_AT) / 0.06) ** 2)) : 0;
  const windUp = bursting ? Math.sin(Math.PI * burstPhase) ** 2 : 0;
  mesh.scale.setScalar(bursting ? burstScale(burstPhase) : 1);
  material.uniforms.uFlash.value = flash;
  backdropMaterial.uniforms.uFlash.value = flash;
  backdropMaterial.uniforms.uShock.value = burstClock;
  bloomPass.strength = settings.bloom + 0.45 * flash;
  sparks.visible = burstClock >= 0 && burstClock < SPARK_LIFE;
  sparkMaterial.uniforms.uTime.value = burstClock;
  const fov = 35 * (1 + 0.08 * flash); // a small recoil
  if (camera.fov !== fov) {
    camera.fov = fov;
    camera.updateProjectionMatrix();
  }

  if (!settings.still) {
    mesh.rotation.y += ((dt * 2 * Math.PI) / settings.spinSeconds) * (1 + 9 * windUp);
    if (settings.tumble) tumbleTime += dt;
  }
  tilt.rotation.x = 0.35 + 0.45 * Math.sin(0.31 * tumbleTime);
  tilt.rotation.z = 0.3 * Math.sin(0.23 * tumbleTime);


  controls.update();

  // Focus a little in front of the shape's centre, so the near side is sharp
  // and the far side falls away.
  const focus = Math.max(camera.position.length() - 0.7, 0.5);
  backdropMaterial.uniforms.uFocus.value = focus;
  dofPass.uniforms.uFocus.value = focus;
  dofPass.uniforms.uAperture.value = settings.blur * pixelRatio;
  dofPass.enabled = settings.blur > 0;

  // Pass 1: the shape as the light sees it.
  scene.overrideMaterial = lightDepthMaterial;
  renderer.setRenderTarget(lightTarget);
  renderer.setClearColor(0x000000, 0);
  renderer.clear();
  renderer.render(scene, lightCamera);
  scene.overrideMaterial = null;
  renderer.setRenderTarget(null);

  // Pass 2 and the finish: shape, depth of field, bloom, tone mapping.
  composer.render(dt);
});

if (import.meta.hot) {
  import.meta.hot.dispose(() => {
    renderer.setAnimationLoop(null);
    window.removeEventListener("resize", resize);
    controls.dispose();
    geometry.dispose();
    material.dispose();
    lightDepthMaterial.dispose();
    backdropMaterial.dispose();
    sparkGeometry.dispose();
    sparkMaterial.dispose();
    lightTarget.dispose();
    composer.dispose();
    renderer.dispose();
    canvas.remove();
    gui.destroy();
  });
}
