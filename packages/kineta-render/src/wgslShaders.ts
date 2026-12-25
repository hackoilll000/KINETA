export const KINETA_WGSL_PBR_SHADER = /* wgsl */ `
struct FrameUniforms {
  viewProj: mat4x4<f32>,
  model: mat4x4<f32>,
  cameraPos: vec4<f32>,
  keyLightDir: vec4<f32>,
  keyLightColor: vec4<f32>,
  rimLightPos: vec4<f32>,
  rimLightColor: vec4<f32>,
  baseColor: vec4<f32>,
  materialParams: vec4<f32>, // x: metalness, y: roughness, z: emissiveIntensity, w: opacity
  fogColor: vec4<f32>,       // rgb: fog color, w: fog enabled (0 or 1)
  fogParams: vec4<f32>,      // x: near, y: far, z: hasVertexColors, w: timeSec
  shaderFlags: vec4<f32>,    // x: shadingModel (0=pbr,1=cel,2=unlit,3=glass,4=water), y: celBands, z: rimPower, w: rimIntensity
  subsurfaceColor: vec4<f32>,// rgb: subsurface color, w: subsurfaceIntensity
  procColorA: vec4<f32>,     // rgb: proc color A, w: procType (0=none,1=perlin,2=worley,3=wood,4=marble,5=brick,6=waterRipple,7=grid)
  procColorB: vec4<f32>,     // rgb: proc color B, w: procScale
  procParams: vec4<f32>,     // x: seed, y: bumpStrength, z: speed, w: outlineWidth
  outlineColor: vec4<f32>,   // rgb: outline color, w: ior
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;

struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec3<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) vertexColor: vec3<f32>,
  @location(3) viewZ: f32,
};

fn hash3(p: vec3<f32>, seed: f32) -> f32 {
  let q = fract(p * 0.1031 + vec3<f32>(seed * 0.017, seed * 0.031, seed * 0.047));
  let d = dot(q, q.yzx + vec3<f32>(33.33));
  return fract((q.x + q.y) * d);
}

fn valueNoise3(x: vec3<f32>, seed: f32) -> f32 {
  let i = floor(x);
  let f = fract(x);
  let u3 = f * f * (3.0 - 2.0 * f);
  let n000 = hash3(i + vec3<f32>(0.0, 0.0, 0.0), seed);
  let n100 = hash3(i + vec3<f32>(1.0, 0.0, 0.0), seed);
  let n010 = hash3(i + vec3<f32>(0.0, 1.0, 0.0), seed);
  let n110 = hash3(i + vec3<f32>(1.0, 1.0, 0.0), seed);
  let n001 = hash3(i + vec3<f32>(0.0, 0.0, 1.0), seed);
  let n101 = hash3(i + vec3<f32>(1.0, 0.0, 1.0), seed);
  let n011 = hash3(i + vec3<f32>(0.0, 1.0, 1.0), seed);
  let n111 = hash3(i + vec3<f32>(1.0, 1.0, 1.0), seed);
  let nx00 = mix(n000, n100, u3.x);
  let nx10 = mix(n010, n110, u3.x);
  let nx01 = mix(n001, n101, u3.x);
  let nx11 = mix(n011, n111, u3.x);
  return mix(mix(nx00, nx10, u3.y), mix(nx01, nx11, u3.y), u3.z);
}

fn fbm3(p: vec3<f32>, seed: f32) -> f32 {
  var sum = 0.0;
  var amp = 0.5;
  var q = p;
  for (var i = 0; i < 4; i = i + 1) {
    sum = sum + amp * valueNoise3(q, seed + f32(i) * 19.0);
    q = q * 2.03;
    amp = amp * 0.5;
  }
  return sum / 0.9375;
}

fn sampleProcScalar(worldPos: vec3<f32>) -> f32 {
  let procType = i32(round(u.procColorA.w));
  let s = max(0.0001, u.procColorB.w);
  let tOff = u.procParams.z * u.fogParams.w;
  let p = worldPos * s;
  let seed = u.procParams.x;
  if (procType == 1) {
    return fbm3(p + vec3<f32>(tOff, 0.0, tOff * 0.5), seed);
  }
  if (procType == 2) {
    let cell = floor(p);
    let f = fract(p);
    let r = vec3<f32>(hash3(cell, seed), hash3(cell + vec3<f32>(7.0, 3.0, 5.0), seed), hash3(cell + vec3<f32>(2.0, 9.0, 1.0), seed));
    return clamp(1.0 - length(f - r), 0.0, 1.0);
  }
  if (procType == 3) {
    let n = fbm3(vec3<f32>(p.x * 0.45, p.y * 0.2, p.z * 0.45), seed);
    let rings = length(vec2<f32>(p.x, p.z)) + n * 4.5;
    return 0.5 + 0.5 * sin(rings * 6.28318);
  }
  if (procType == 4) {
    let n = fbm3(p, seed);
    return 0.5 + 0.5 * sin((p.x + p.z) * 2.2 + n * 6.5);
  }
  if (procType == 5) {
    let row = floor(p.y * 2.0);
    let off = select(0.0, 0.5, (i32(row) & 1) == 1);
    let bx = fract(p.x * 1.2 + off);
    let by = fract(p.y * 2.0);
    let mortar = bx < 0.08 || bx > 0.94 || by < 0.1 || by > 0.9;
    return select(0.78, 0.15, mortar);
  }
  if (procType == 6) {
    let w1 = sin(p.x * 3.1 + tOff * 3.4) * cos(p.z * 2.7 - tOff * 2.6);
    let w2 = fbm3(p + vec3<f32>(tOff * 0.7, 0.0, -tOff * 0.9), seed);
    return clamp(0.5 + w1 * 0.28 + (w2 - 0.5) * 0.55, 0.0, 1.0);
  }
  if (procType == 7) {
    let gx = abs(fract(p.x) - 0.5);
    let gz = abs(fract(p.z) - 0.5);
    return select(0.15, 0.95, gx > 0.44 || gz > 0.44);
  }
  return 0.5;
}

@vertex
fn vs_main(input: VertexIn) -> VertexOut {
  var out: VertexOut;
  let world = u.model * vec4<f32>(input.position, 1.0);
  out.worldPos = world.xyz;

  let c0 = cross(u.model[1].xyz, u.model[2].xyz);
  let c1 = cross(u.model[2].xyz, u.model[0].xyz);
  let c2 = cross(u.model[0].xyz, u.model[1].xyz);
  let detSign = select(-1.0, 1.0, dot(u.model[0].xyz, c0) >= 0.0);
  let nWorld = (c0 * input.normal.x + c1 * input.normal.y + c2 * input.normal.z) * detSign;
  out.worldNormal = normalize(nWorld);

  out.vertexColor = input.color;
  out.clipPos = u.viewProj * world;
  out.viewZ = out.clipPos.w;
  return out;
}

@vertex
fn vs_outline(input: VertexIn) -> VertexOut {
  var out: VertexOut;
  let extruded = input.position + normalize(input.normal) * u.procParams.w;
  let world = u.model * vec4<f32>(extruded, 1.0);
  out.worldPos = world.xyz;
  out.worldNormal = input.normal;
  out.vertexColor = u.outlineColor.rgb;
  out.clipPos = u.viewProj * world;
  out.viewZ = out.clipPos.w;
  return out;
}

@fragment
fn fs_outline(input: VertexOut) -> @location(0) vec4<f32> {
  let fogSpan = max(1.0, u.fogParams.y - u.fogParams.x);
  let fogFactor = clamp((input.viewZ - u.fogParams.x) / fogSpan, 0.0, 1.0) * u.fogColor.w;
  let col = mix(u.outlineColor.rgb, u.fogColor.rgb, fogFactor);
  return vec4<f32>(col, u.materialParams.w);
}

@fragment
fn fs_main(input: VertexOut) -> @location(0) vec4<f32> {
  var N = normalize(input.worldNormal);
  let V = normalize(u.cameraPos.xyz - input.worldPos);
  let L = normalize(u.keyLightDir.xyz);
  let H = normalize(L + V);

  var albedo = mix(u.baseColor.rgb, input.vertexColor, u.fogParams.z);
  let procType = i32(round(u.procColorA.w));
  if (procType > 0) {
    let f = sampleProcScalar(input.worldPos);
    albedo = mix(u.procColorA.rgb, u.procColorB.rgb, f);
    let bump = u.procParams.y;
    if (bump > 0.001) {
      let eps = 1.5;
      let hx = sampleProcScalar(input.worldPos + vec3<f32>(eps, 0.0, 0.0));
      let hy = sampleProcScalar(input.worldPos + vec3<f32>(0.0, eps, 0.0));
      let hz = sampleProcScalar(input.worldPos + vec3<f32>(0.0, 0.0, eps));
      N = normalize(N - vec3<f32>(hx - f, hy - f, hz - f) * (bump * 3.0 / eps));
    }
  }

  let mode = i32(round(u.shaderFlags.x));
  var color = albedo;
  var outAlpha = u.materialParams.w;

  if (mode == 2) {
    color = albedo * (1.0 + u.materialParams.z);
  } else if (mode == 1) {
    // NPR Cel / Anime Toon
    let bands = max(2.0, u.shaderFlags.y);
    let ndotl = max(dot(N, L), 0.0);
    let stepped = floor(ndotl * bands) / max(1.0, bands - 1.0);
    let lightGain = mix(0.28, 1.05, stepped) * u.keyLightColor.w;
    let ndoth = max(dot(N, H), 0.0);
    let celSpec = select(0.0, 0.65, ndoth > mix(0.96, 0.85, 1.0 - clamp(u.materialParams.y, 0.05, 1.0)));
    let rimFresnel = pow(1.0 - max(dot(N, V), 0.0), max(1.0, u.shaderFlags.z)) * u.shaderFlags.w;
    color = albedo * u.keyLightColor.rgb * lightGain + u.keyLightColor.rgb * celSpec + u.rimLightColor.rgb * rimFresnel + albedo * u.materialParams.z;
  } else if (mode == 3 || mode == 4) {
    // Glass / Reflective Water Fresnel
    let ndotv = max(dot(N, V), 0.0);
    let fresnel = mix(0.04, 1.0, pow(1.0 - ndotv, 4.0));
    let ndoth = max(dot(N, H), 0.0);
    let spec = pow(ndoth, 128.0) * 1.6;
    let skyReflect = mix(vec3<f32>(0.18, 0.24, 0.34), vec3<f32>(0.78, 0.88, 0.98), clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
    let waterLight = albedo * (0.35 + 0.65 * max(dot(N, L), 0.0)) * u.keyLightColor.rgb;
    color = mix(waterLight, skyReflect, fresnel * 0.72) + u.keyLightColor.rgb * spec + albedo * u.materialParams.z;
    if (mode == 3) {
      outAlpha = clamp(u.materialParams.w * (0.32 + fresnel * 0.68), 0.12, 1.0);
    }
  } else {
    // Cook-Torrance GGX PBR + Subsurface + Rim
    let metallic = clamp(u.materialParams.x, 0.0, 1.0);
    let rough = clamp(u.materialParams.y, 0.06, 1.0);
    let a = rough * rough;
    let a2 = a * a;
    let ndotl = max(dot(N, L), 0.0);
    let ndotv = max(dot(N, V), 0.001);
    let ndoth = max(dot(N, H), 0.0);
    let vdoth = max(dot(V, H), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let F = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdoth, 5.0);
    let denomD = (ndoth * ndoth) * (a2 - 1.0) + 1.0;
    let D = a2 / max(0.0001, 3.14159265 * denomD * denomD);
    let k = ((rough + 1.0) * (rough + 1.0)) / 8.0;
    let G = (ndotv / (ndotv * (1.0 - k) + k)) * (ndotl / (ndotl * (1.0 - k) + k));
    let specBRDF = (D * G * F) / max(0.001, 4.0 * ndotv * ndotl);
    let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic);

    let ambient = albedo * 0.22;
    let direct = (kD * albedo / 3.14159265 + specBRDF) * u.keyLightColor.rgb * u.keyLightColor.w * ndotl * 2.4;
    let rimFresnel = pow(1.0 - ndotv, max(1.0, u.shaderFlags.z));
    let rimDir = normalize(u.rimLightPos.xyz - input.worldPos);
    let rimContrib = u.rimLightColor.rgb * (max(dot(N, rimDir), 0.0) * rimFresnel * u.rimLightColor.w + rimFresnel * u.shaderFlags.w);
    let wrapSss = max(0.0, (dot(N, -L) + 0.5) / 1.5) * u.subsurfaceColor.rgb * u.subsurfaceColor.w;
    let emissive = albedo * u.materialParams.z;
    color = ambient + direct + rimContrib + wrapSss + emissive;
  }

  let fogSpan = max(1.0, u.fogParams.y - u.fogParams.x);
  let fogFactor = clamp((input.viewZ - u.fogParams.x) / fogSpan, 0.0, 1.0) * u.fogColor.w;
  color = mix(color, u.fogColor.rgb, fogFactor);
  return vec4<f32>(color, outAlpha);
}
`;

export type RenderBackend = 'auto' | 'webgpu' | 'webgl2' | 'cpu';

export interface BackendCapabilities {
  webgpuSupported: boolean;
  webgl2Supported: boolean;
  recommendedTier: 'webgpu' | 'webgl2' | 'cpu';
}

export async function detectRenderCapabilities(): Promise<BackendCapabilities> {
  let webgpuSupported = false;
  if (typeof navigator !== 'undefined' && 'gpu' in navigator) {
    try {
      const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu;
      if (gpu) {
        const adapter = await gpu.requestAdapter();
        webgpuSupported = Boolean(adapter);
      }
    } catch {
      webgpuSupported = false;
    }
  }

  let webgl2Supported = false;
  if (typeof document !== 'undefined') {
    try {
      const probeCanvas = document.createElement('canvas');
      webgl2Supported = Boolean(probeCanvas.getContext('webgl2'));
    } catch {
      webgl2Supported = false;
    }
  }

  return {
    webgpuSupported,
    webgl2Supported,
    recommendedTier: webgpuSupported ? 'webgpu' : webgl2Supported ? 'webgl2' : 'cpu',
  };
}
