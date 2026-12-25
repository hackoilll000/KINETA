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
  fogParams: vec4<f32>,      // x: near, y: far, z: hasVertexColors, w: 0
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

@vertex
fn vs_main(input: VertexIn) -> VertexOut {
  var out: VertexOut;
  let world = u.model * vec4<f32>(input.position, 1.0);
  out.worldPos = world.xyz;

  // Cofactor of upper 3x3 for non-uniform scale normals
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

@fragment
fn fs_main(input: VertexOut) -> @location(0) vec4<f32> {
  let N = normalize(input.worldNormal);
  let V = normalize(u.cameraPos.xyz - input.worldPos);
  let L = normalize(u.keyLightDir.xyz);
  let H = normalize(L + V);

  let ndotl = max(dot(N, L), 0.0);
  let ndoth = max(dot(N, H), 0.0);
  let specPow = mix(16.0, 96.0, 1.0 - clamp(u.materialParams.y, 0.05, 1.0));
  let spec = pow(ndoth, specPow) * mix(0.25, 1.15, u.materialParams.x);

  let fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  let rimDir = normalize(u.rimLightPos.xyz - input.worldPos);
  let rim = max(dot(N, rimDir), 0.0) * fresnel * u.rimLightColor.w;

  let albedo = mix(u.baseColor.rgb, input.vertexColor, u.fogParams.z);
  let ambient = albedo * 0.22;
  let diffuse = albedo * u.keyLightColor.rgb * ndotl * u.keyLightColor.w;
  let specular = u.keyLightColor.rgb * spec;
  let rimContrib = u.rimLightColor.rgb * rim;
  let emissive = albedo * u.materialParams.z;

  var color = ambient + diffuse + specular + rimContrib + emissive;
  let fogSpan = max(1.0, u.fogParams.y - u.fogParams.x);
  let fogFactor = clamp((input.viewZ - u.fogParams.x) / fogSpan, 0.0, 1.0) * u.fogColor.w;
  color = mix(color, u.fogColor.rgb, fogFactor);
  return vec4<f32>(color, u.materialParams.w);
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
