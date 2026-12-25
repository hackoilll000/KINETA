import { evaluateVoronoiFracture } from '@kineta/physics';
import type {
  EvaluatedCamera,
  EvaluatedLayer,
  FogConfig,
  LightRig,
  ProceduralTextureType,
  RenderPassMode,
  ShadingModel,
  Vec3,
} from '@kineta/schema';
import {
  getLayerMesh,
  mat4FromTRS,
  mat4LookAt,
  mat4Multiply,
  mat4Ortho,
  mat4Perspective,
  type Mat4,
  vec3Normalize,
} from './math3d';
import { applyLinearBlendSkinning } from './skeleton';

const SHADOW_VERTEX_SHADER = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPosition;
uniform mat4 uLightViewProj;
uniform mat4 uModel;
out float vDepth;
void main() {
  vec4 clip = uLightViewProj * uModel * vec4(aPosition, 1.0);
  vDepth = clip.z * 0.5 + 0.5;
  gl_Position = clip;
}
`;

const SHADOW_FRAGMENT_SHADER = `#version 300 es
precision highp float;
in float vDepth;
out vec4 fragColor;
void main() {
  float d = clamp(vDepth, 0.0, 1.0);
  float d255 = d * 255.0;
  float hi = floor(d255) / 255.0;
  float lo = fract(d255);
  fragColor = vec4(hi, lo, d, 1.0);
}
`;

const VERTEX_SHADER = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;

uniform mat4 uViewProj;
uniform mat4 uModel;
uniform mat4 uLightViewProj;
uniform float uOutlineExtrude;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec3 vVertexColor;
out vec4 vLightClipPos;
out float vViewZ;

void main() {
  vec3 localPos = aPosition + normalize(aNormal) * uOutlineExtrude;
  vec4 worldPos = uModel * vec4(localPos, 1.0);
  vWorldPos = worldPos.xyz;

  vec3 m0 = uModel[0].xyz;
  vec3 m1 = uModel[1].xyz;
  vec3 m2 = uModel[2].xyz;
  vec3 c0 = cross(m1, m2);
  vec3 c1 = cross(m2, m0);
  vec3 c2 = cross(m0, m1);
  float detSign = dot(m0, c0) >= 0.0 ? 1.0 : -1.0;
  vWorldNormal = (c0 * aNormal.x + c1 * aNormal.y + c2 * aNormal.z) * detSign;

  vVertexColor = aColor;
  vLightClipPos = uLightViewProj * worldPos;
  vec4 clip = uViewProj * worldPos;
  vViewZ = clip.w;
  gl_Position = clip;
}
`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec3 vVertexColor;
in vec4 vLightClipPos;
in float vViewZ;

uniform vec3 uCameraPos;
uniform vec3 uKeyDir;
uniform vec3 uKeyColor;
uniform float uKeyIntensity;
uniform vec3 uRimPos;
uniform vec3 uRimColor;
uniform float uRimIntensity;
uniform vec3 uAmbientColor;
uniform float uAmbientIntensity;

uniform vec3 uBaseColor;
uniform float uMetalness;
uniform float uRoughness;
uniform float uEmissiveIntensity;
uniform float uOpacity;
uniform float uIsWireframe;
uniform float uHasVertexColors;

uniform int uShadingModel; // 0=pbr, 1=cel, 2=unlit, 3=glass, 4=water
uniform float uCelBands;
uniform float uRimPower;
uniform float uMatRimIntensity;
uniform vec3 uSubsurfaceColor;
uniform float uSubsurfaceIntensity;
uniform int uIsOutlinePass;
uniform vec3 uOutlineColor;

uniform int uProcType; // 0=none, 1=perlin, 2=worley, 3=wood, 4=marble, 5=brick, 6=waterRipple, 7=grid
uniform float uProcScale;
uniform vec3 uProcColorA;
uniform vec3 uProcColorB;
uniform float uProcSeed;
uniform float uProcBump;
uniform float uProcSpeed;
uniform float uTimeSec;

uniform sampler2D uShadowMap;
uniform float uHasShadowMap;
uniform float uShadowBias;
uniform int uRenderPass; // 0=beauty, 1=depth, 2=normal, 3=wireframe, 4=silhouette

uniform vec3 uFogColor;
uniform float uFogEnabled;
uniform float uFogNear;
uniform float uFogFar;

out vec4 fragColor;

float hash3f(vec3 p, float seed) {
  vec3 q = fract(p * 0.1031 + vec3(seed * 0.017, seed * 0.031, seed * 0.047));
  float d = dot(q, q.yzx + vec3(33.33));
  return fract((q.x + q.y) * d);
}

float vnoise3(vec3 x, float seed) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  vec3 u = f * f * (3.0 - 2.0 * f);
  float n000 = hash3f(i + vec3(0.0, 0.0, 0.0), seed);
  float n100 = hash3f(i + vec3(1.0, 0.0, 0.0), seed);
  float n010 = hash3f(i + vec3(0.0, 1.0, 0.0), seed);
  float n110 = hash3f(i + vec3(1.0, 1.0, 0.0), seed);
  float n001 = hash3f(i + vec3(0.0, 0.0, 1.0), seed);
  float n101 = hash3f(i + vec3(1.0, 0.0, 1.0), seed);
  float n011 = hash3f(i + vec3(0.0, 1.0, 1.0), seed);
  float n111 = hash3f(i + vec3(1.0, 1.0, 1.0), seed);
  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);
  return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

float fbm3f(vec3 p, float seed) {
  float sum = 0.0;
  float amp = 0.5;
  vec3 q = p;
  for (int i = 0; i < 4; i++) {
    sum += amp * vnoise3(q, seed + float(i) * 19.0);
    q *= 2.03;
    amp *= 0.5;
  }
  return sum / 0.9375;
}

float sampleProcScalar(vec3 worldPos) {
  float s = max(0.0001, uProcScale);
  float tOff = uProcSpeed * uTimeSec;
  vec3 p = worldPos * s;
  if (uProcType == 1) {
    return fbm3f(p + vec3(tOff, 0.0, tOff * 0.5), uProcSeed);
  }
  if (uProcType == 2) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    vec3 r = vec3(
      hash3f(cell, uProcSeed),
      hash3f(cell + vec3(7.0, 3.0, 5.0), uProcSeed),
      hash3f(cell + vec3(2.0, 9.0, 1.0), uProcSeed)
    );
    return clamp(1.0 - length(f - r), 0.0, 1.0);
  }
  if (uProcType == 3) {
    float n = fbm3f(vec3(p.x * 0.45, p.y * 0.2, p.z * 0.45), uProcSeed);
    float rings = length(p.xz) + n * 4.5;
    return 0.5 + 0.5 * sin(rings * 6.28318);
  }
  if (uProcType == 4) {
    float n = fbm3f(p, uProcSeed);
    return 0.5 + 0.5 * sin((p.x + p.z) * 2.2 + n * 6.5);
  }
  if (uProcType == 5) {
    float row = floor(p.y * 2.0);
    float off = mod(row, 2.0) > 0.5 ? 0.5 : 0.0;
    float bx = fract(p.x * 1.2 + off);
    float by = fract(p.y * 2.0);
    bool mortar = bx < 0.08 || bx > 0.94 || by < 0.1 || by > 0.9;
    return mortar ? 0.15 : 0.78;
  }
  if (uProcType == 6) {
    float w1 = sin(p.x * 3.1 + tOff * 3.4) * cos(p.z * 2.7 - tOff * 2.6);
    float w2 = fbm3f(p + vec3(tOff * 0.7, 0.0, -tOff * 0.9), uProcSeed);
    return clamp(0.5 + w1 * 0.28 + (w2 - 0.5) * 0.55, 0.0, 1.0);
  }
  if (uProcType == 7) {
    float gx = abs(fract(p.x) - 0.5);
    float gz = abs(fract(p.z) - 0.5);
    return (gx > 0.44 || gz > 0.44) ? 0.95 : 0.15;
  }
  return 0.5;
}

float sampleShadowPcf3x3() {
  if (uHasShadowMap < 0.5) return 1.0;
  vec3 proj = vLightClipPos.xyz / max(0.0001, vLightClipPos.w);
  vec2 uv = proj.xy * 0.5 + 0.5;
  float curD = proj.z * 0.5 + 0.5;
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || curD > 1.0) return 1.0;
  vec2 texel = vec2(1.0 / 512.0);
  float lit = 0.0;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec4 enc = texture(uShadowMap, uv + vec2(float(dx), float(dy)) * texel);
      float mapD = enc.r + enc.g / 255.0;
      lit += (curD - uShadowBias <= mapD) ? 1.0 : 0.28;
    }
  }
  return lit / 9.0;
}

void main() {
  if (uRenderPass == 1) {
    float d = clamp(1.0 - (vViewZ - 120.0) / 1800.0, 0.0, 1.0);
    fragColor = vec4(vec3(d), uOpacity);
    return;
  }
  if (uRenderPass == 2) {
    vec3 nn = normalize(vWorldNormal) * 0.5 + 0.5;
    fragColor = vec4(nn, uOpacity);
    return;
  }
  if (uRenderPass == 4) {
    fragColor = vec4(1.0, 1.0, 1.0, uOpacity);
    return;
  }

  if (uIsOutlinePass == 1) {
    float fogFactor = clamp((vViewZ - uFogNear) / max(1.0, uFogFar - uFogNear), 0.0, 1.0) * uFogEnabled;
    fragColor = vec4(mix(uOutlineColor, uFogColor, fogFactor), uOpacity);
    return;
  }

  vec3 albedo = uHasVertexColors > 0.5 ? vVertexColor : uBaseColor;
  if (uIsWireframe > 0.5) {
    float fogFactor = clamp((vViewZ - uFogNear) / max(1.0, uFogFar - uFogNear), 0.0, 1.0) * uFogEnabled;
    fragColor = vec4(mix(uBaseColor, uFogColor, fogFactor), uOpacity);
    return;
  }

  vec3 N = normalize(vWorldNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(uCameraPos - vWorldPos);
  vec3 L = normalize(uKeyDir);
  vec3 H = normalize(L + V);

  if (uProcType > 0) {
    float f = sampleProcScalar(vWorldPos);
    albedo = mix(uProcColorA, uProcColorB, f);
    if (uProcBump > 0.001) {
      float eps = 1.5;
      float hx = sampleProcScalar(vWorldPos + vec3(eps, 0.0, 0.0));
      float hy = sampleProcScalar(vWorldPos + vec3(0.0, eps, 0.0));
      float hz = sampleProcScalar(vWorldPos + vec3(0.0, 0.0, eps));
      N = normalize(N - vec3(hx - f, hy - f, hz - f) * (uProcBump * 3.0 / eps));
    }
  }

  float shadow = sampleShadowPcf3x3();
  vec3 color = albedo;
  float outAlpha = uOpacity;

  if (uShadingModel == 2) {
    color = albedo * (1.0 + uEmissiveIntensity);
  } else if (uShadingModel == 1) {
    float bands = max(2.0, uCelBands);
    float ndotl = max(dot(N, L), 0.0) * shadow;
    float stepped = floor(ndotl * bands) / max(1.0, bands - 1.0);
    float lightGain = mix(0.28, 1.05, stepped) * uKeyIntensity;
    float ndoth = max(dot(N, H), 0.0);
    float celSpec = ndoth > mix(0.96, 0.85, 1.0 - clamp(uRoughness, 0.05, 1.0)) ? 0.65 * shadow : 0.0;
    float rimFresnel = pow(1.0 - max(dot(N, V), 0.0), max(1.0, uRimPower)) * uMatRimIntensity;
    color = albedo * uKeyColor * lightGain + uKeyColor * celSpec + uRimColor * rimFresnel + albedo * uEmissiveIntensity;
  } else if (uShadingModel == 3 || uShadingModel == 4) {
    float ndotv = max(dot(N, V), 0.0);
    float fresnel = mix(0.04, 1.0, pow(1.0 - ndotv, 4.0));
    float spec = pow(max(dot(N, H), 0.0), 128.0) * 1.6 * shadow;
    vec3 skyReflect = mix(vec3(0.18, 0.24, 0.34), vec3(0.78, 0.88, 0.98), clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
    vec3 waterLight = albedo * (0.35 + 0.65 * max(dot(N, L), 0.0) * shadow) * uKeyColor;
    color = mix(waterLight, skyReflect, fresnel * 0.72) + uKeyColor * spec + albedo * uEmissiveIntensity;
    if (uShadingModel == 3) {
      outAlpha = clamp(uOpacity * (0.32 + fresnel * 0.68), 0.12, 1.0);
    }
  } else {
    float metallic = clamp(uMetalness, 0.0, 1.0);
    float rough = clamp(uRoughness, 0.06, 1.0);
    float a = rough * rough;
    float a2 = a * a;
    float ndotl = max(dot(N, L), 0.0);
    float ndotv = max(dot(N, V), 0.001);
    float ndoth = max(dot(N, H), 0.0);
    float vdoth = max(dot(V, H), 0.0);

    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    vec3 F = f0 + (vec3(1.0) - f0) * pow(1.0 - vdoth, 5.0);
    float denomD = (ndoth * ndoth) * (a2 - 1.0) + 1.0;
    float D = a2 / max(0.0001, 3.14159265 * denomD * denomD);
    float k = ((rough + 1.0) * (rough + 1.0)) / 8.0;
    float G = (ndotv / (ndotv * (1.0 - k) + k)) * (ndotl / (ndotl * (1.0 - k) + k));
    vec3 specBRDF = (D * G * F) / max(0.001, 4.0 * ndotv * ndotl);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);

    vec3 ambient = albedo * uAmbientColor * max(0.25, uAmbientIntensity);
    vec3 direct = (kD * albedo / 3.14159265 + specBRDF) * uKeyColor * uKeyIntensity * ndotl * 2.4 * shadow;
    float rimFresnel = pow(1.0 - ndotv, max(1.0, uRimPower));
    vec3 rimDir = normalize(uRimPos - vWorldPos);
    vec3 rimContrib = uRimColor * (max(dot(N, rimDir), 0.0) * rimFresnel * uRimIntensity + rimFresnel * uMatRimIntensity);
    vec3 wrapSss = max(0.0, (dot(N, -L) + 0.5) / 1.5) * uSubsurfaceColor * uSubsurfaceIntensity;
    vec3 emissive = albedo * uEmissiveIntensity;
    color = ambient + direct + rimContrib + wrapSss + emissive;
  }

  float fogFactor = clamp((vViewZ - uFogNear) / max(1.0, uFogFar - uFogNear), 0.0, 1.0) * uFogEnabled;
  color = mix(color, uFogColor, fogFactor);
  fragColor = vec4(color, outAlpha);
}
`;

export function parseHexColorRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  if (clean.length >= 6) {
    const r = parseInt(clean.slice(0, 2), 16) / 255;
    const g = parseInt(clean.slice(2, 4), 16) / 255;
    const b = parseInt(clean.slice(4, 6), 16) / 255;
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r, g, b];
    }
  }
  return [0.9, 0.9, 0.88];
}

function shadingModelToInt(model?: ShadingModel): number {
  switch (model) {
    case 'cel':
      return 1;
    case 'unlit':
      return 2;
    case 'glass':
      return 3;
    case 'water':
      return 4;
    default:
      return 0;
  }
}

function procTypeToInt(type?: ProceduralTextureType): number {
  switch (type) {
    case 'perlin':
      return 1;
    case 'worley':
      return 2;
    case 'wood':
      return 3;
    case 'marble':
      return 4;
    case 'brick':
      return 5;
    case 'waterRipple':
      return 6;
    case 'grid':
      return 7;
    default:
      return 0;
  }
}

function renderPassToInt(pass?: RenderPassMode): number {
  switch (pass) {
    case 'depth':
      return 1;
    case 'normal':
      return 2;
    case 'wireframe':
      return 3;
    case 'silhouette':
      return 4;
    default:
      return 0;
  }
}

export class WebGL2MeshPipeline {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private shadowProgram: WebGLProgram | null = null;
  private shadowFbo: WebGLFramebuffer | null = null;
  private shadowTex: WebGLTexture | null = null;
  private shadowDepthRb: WebGLRenderbuffer | null = null;
  private lightViewProj: Mat4 | null = null;
  private shadowBias = 0.004;
  private contextLost = false;
  private preserveDrawingBuffer: boolean;

  constructor(options: { preserveDrawingBuffer?: boolean } = {}) {
    this.preserveDrawingBuffer = options.preserveDrawingBuffer ?? false;
    this.canvas = document.createElement('canvas');
    this.canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      this.contextLost = true;
    });
    this.canvas.addEventListener('webglcontextrestored', () => {
      this.contextLost = false;
      this.initGL();
    });
    this.initGL();
  }

  public isAvailable(): boolean {
    return Boolean(this.gl && this.program && !this.contextLost);
  }

  private initGL(): void {
    const gl = this.canvas.getContext('webgl2', {
      alpha: true,
      antialias: true,
      premultipliedAlpha: false,
      preserveDrawingBuffer: this.preserveDrawingBuffer,
    });
    if (!gl) return;

    const prog = this.linkProgram(gl, VERTEX_SHADER, FRAGMENT_SHADER);
    if (!prog) return;
    const shadowProg = this.linkProgram(gl, SHADOW_VERTEX_SHADER, SHADOW_FRAGMENT_SHADER);

    // Build 512x512 offscreen RGBA8+DEPTH_COMPONENT16 shadow FBO
    const shadowTex = gl.createTexture();
    const shadowFbo = gl.createFramebuffer();
    const shadowDepthRb = gl.createRenderbuffer();
    if (shadowTex && shadowFbo && shadowDepthRb) {
      gl.bindTexture(gl.TEXTURE_2D, shadowTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 512, 512, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      gl.bindRenderbuffer(gl.RENDERBUFFER, shadowDepthRb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, 512, 512);

      gl.bindFramebuffer(gl.FRAMEBUFFER, shadowFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, shadowTex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, shadowDepthRb);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    this.gl = gl;
    this.program = prog;
    this.shadowProgram = shadowProg;
    this.shadowFbo = shadowFbo;
    this.shadowTex = shadowTex;
    this.shadowDepthRb = shadowDepthRb;
  }

  private linkProgram(
    gl: WebGL2RenderingContext,
    vsSrc: string,
    fsSrc: string
  ): WebGLProgram | null {
    const vs = this.compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = this.compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) return null;
    const prog = gl.createProgram();
    if (!prog) return null;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      gl.deleteProgram(prog);
      return null;
    }
    return prog;
  }

  private compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
    const shader = gl.createShader(type);
    if (!shader) return null;
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      gl.deleteShader(shader);
      return null;
    }
    return shader;
  }

  public prepareShadowPass(
    layers: EvaluatedLayer[],
    lights: LightRig[],
    frameIndex: number,
    fps: number
  ): void {
    this.lightViewProj = null;
    if (!this.gl || !this.shadowProgram || !this.shadowFbo || !this.shadowTex || this.contextLost) {
      return;
    }
    const shadowLight = lights.find((l) => l.castShadow && (l.type === 'directional' || l.type === 'spot'));
    if (!shadowLight) return;

    const dir = vec3Normalize(
      (shadowLight.position as Vec3 | undefined) ??
        (shadowLight.direction as Vec3 | undefined) ?? [400, 600, 500]
    );
    const lightEye: Vec3 = [dir[0] * 1100, dir[1] * 1100, dir[2] * 1100];
    const lightView = mat4LookAt(lightEye, [0, 0, 0]);
    const lightProj = mat4Ortho(-750, 750, -750, 750, 50, 3200);
    const lvp = mat4Multiply(lightProj, lightView);
    this.lightViewProj = lvp;
    this.shadowBias = shadowLight.shadowBias ?? 0.004;

    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.viewport(0, 0, 512, 512);
    gl.clearColor(1, 1, 1, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.useProgram(this.shadowProgram);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.shadowProgram, 'uLightViewProj'), false, lvp);

    for (const evLayer of layers) {
      if (evLayer.layer.kind !== '3d') continue;
      const model =
        evLayer.worldMatrix.length === 16
          ? new Float32Array(evLayer.worldMatrix)
          : mat4FromTRS(evLayer.position, evLayer.rotation, evLayer.scale);
      const mesh = getLayerMesh(evLayer.layer, frameIndex, fps);
      const posBuf = gl.createBuffer();
      const idxBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.shadowProgram, 'uModel'), false, model);
      gl.drawElements(gl.TRIANGLES, mesh.indices.length, gl.UNSIGNED_INT, 0);
      gl.deleteBuffer(posBuf);
      gl.deleteBuffer(idxBuf);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  public renderSingleMesh(
    width: number,
    height: number,
    camera: EvaluatedCamera,
    lights: LightRig[],
    evLayer: EvaluatedLayer,
    fog?: FogConfig,
    frameIndex = 0,
    fps = 30,
    renderPass: RenderPassMode = 'beauty'
  ): HTMLCanvasElement | null {
    if (!this.gl || !this.program || this.contextLost) return null;
    if (evLayer.layer.kind !== '3d') return null;

    const gl = this.gl;
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.program);

    const aspect = width / Math.max(1, height);
    const proj = mat4Perspective(camera.fov, aspect, camera.near, camera.far);
    const view = mat4LookAt(camera.position, camera.target);
    const viewProj = mat4Multiply(proj, view);
    const model =
      evLayer.worldMatrix.length === 16
        ? new Float32Array(evLayer.worldMatrix)
        : mat4FromTRS(evLayer.position, evLayer.rotation, evLayer.scale);

    const ambient = lights.find((l) => l.type === 'ambient' || l.type === 'hemisphere');
    const key = lights.find((l) => l.type === 'directional' || l.type === 'spot') ?? lights[0];
    const rim = lights.find((l) => l.type === 'point');

    const keyDir = vec3Normalize(
      (key?.position as Vec3 | undefined) ?? (key?.direction as Vec3 | undefined) ?? [400, 500, 600]
    );
    const rimPos = (rim?.position as Vec3 | undefined) ?? [-420, -240, -320];

    const u = (name: string) => gl.getUniformLocation(this.program!, name);
    gl.uniformMatrix4fv(u('uViewProj'), false, viewProj);
    gl.uniformMatrix4fv(u('uModel'), false, model);
    gl.uniformMatrix4fv(u('uLightViewProj'), false, this.lightViewProj ?? viewProj);
    gl.uniform3fv(u('uCameraPos'), camera.position);
    gl.uniform3fv(u('uKeyDir'), keyDir);
    gl.uniform3fv(u('uKeyColor'), parseHexColorRgb(key?.color ?? '#F5F5F0'));
    gl.uniform1f(u('uKeyIntensity'), key?.intensity ?? 1.2);
    gl.uniform3fv(u('uRimPos'), rimPos);
    gl.uniform3fv(u('uRimColor'), parseHexColorRgb(rim?.color ?? '#B8C2D4'));
    gl.uniform1f(u('uRimIntensity'), rim?.intensity ?? 0.9);
    gl.uniform3fv(u('uAmbientColor'), parseHexColorRgb(ambient?.color ?? '#DCE2EE'));
    gl.uniform1f(u('uAmbientIntensity'), ambient?.intensity ?? 0.35);

    gl.uniform3fv(u('uFogColor'), parseHexColorRgb(fog?.color ?? '#121214'));
    gl.uniform1f(u('uFogEnabled'), fog?.enabled ? 1.0 : 0.0);
    gl.uniform1f(u('uFogNear'), fog?.near ?? 400);
    gl.uniform1f(u('uFogFar'), fog?.far ?? 2000);
    gl.uniform1f(u('uTimeSec'), frameIndex / Math.max(1, fps));
    gl.uniform1i(u('uRenderPass'), renderPassToInt(renderPass));

    if (this.lightViewProj && this.shadowTex) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
      gl.uniform1i(u('uShadowMap'), 0);
      gl.uniform1f(u('uHasShadowMap'), 1.0);
      gl.uniform1f(u('uShadowBias'), this.shadowBias);
    } else {
      gl.uniform1f(u('uHasShadowMap'), 0.0);
      gl.uniform1f(u('uShadowBias'), 0.004);
    }

    const layer = evLayer.layer;
    const mat = layer.material;
    gl.uniform3fv(u('uBaseColor'), parseHexColorRgb(evLayer.colorOverride ?? mat.color));
    gl.uniform1f(u('uMetalness'), mat.metalness);
    gl.uniform1f(u('uRoughness'), mat.roughness);
    gl.uniform1f(u('uEmissiveIntensity'), evLayer.emissiveIntensityOverride ?? mat.emissiveIntensity ?? 0);
    gl.uniform1f(u('uOpacity'), evLayer.opacity);
    gl.uniform1i(u('uShadingModel'), shadingModelToInt(mat.shadingModel));
    gl.uniform1f(u('uCelBands'), mat.celBands ?? 4);
    gl.uniform1f(u('uRimPower'), mat.rimPower ?? 3);
    gl.uniform1f(u('uMatRimIntensity'), mat.rimIntensity ?? 0.2);
    gl.uniform3fv(u('uSubsurfaceColor'), parseHexColorRgb(mat.subsurfaceColor ?? mat.color));
    gl.uniform1f(u('uSubsurfaceIntensity'), mat.subsurfaceIntensity ?? 0);
    gl.uniform3fv(u('uOutlineColor'), parseHexColorRgb(mat.outlineColor ?? '#0B0C10'));

    const rawProc = mat.proceduralTexture;
    const proc = typeof rawProc === 'string' ? { type: rawProc } : rawProc;
    gl.uniform1i(u('uProcType'), procTypeToInt(proc?.type));
    gl.uniform1f(u('uProcScale'), proc?.scale ?? 0.02);
    gl.uniform3fv(u('uProcColorA'), parseHexColorRgb(proc?.colorA ?? mat.color));
    gl.uniform3fv(u('uProcColorB'), parseHexColorRgb(proc?.colorB ?? '#FFFFFF'));
    gl.uniform1f(u('uProcSeed'), proc?.seed ?? 1);
    gl.uniform1f(u('uProcBump'), mat.bumpStrength ?? proc?.bumpStrength ?? 0);
    gl.uniform1f(u('uProcSpeed'), proc?.speed ?? 0);

    const drawGeometry = (
      positions: Float32Array,
      normals: Float32Array,
      indices: Uint32Array,
      wireEdges: Uint32Array,
      colors?: Float32Array,
      subModel: Mat4 = model
    ) => {
      gl.uniformMatrix4fv(u('uModel'), false, subModel);
      const posBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

      const normBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
      gl.bufferData(gl.ARRAY_BUFFER, normals, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

      let colorBuf: WebGLBuffer | null = null;
      const hasVertexColors = Boolean(colors && colors.length === positions.length);
      if (hasVertexColors && colors) {
        colorBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, colorBuf);
        gl.bufferData(gl.ARRAY_BUFFER, colors, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
      } else {
        gl.disableVertexAttribArray(2);
        gl.vertexAttrib3f(2, 1, 1, 1);
      }

      const idxBuf = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
      gl.uniform1f(u('uHasVertexColors'), hasVertexColors ? 1.0 : 0.0);

      if (renderPass === 'wireframe') {
        if (wireEdges.length > 0) {
          const wireBuf = gl.createBuffer();
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireBuf);
          gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, wireEdges, gl.STATIC_DRAW);
          gl.uniform1f(u('uOutlineExtrude'), 0.0);
          gl.uniform1i(u('uIsOutlinePass'), 0);
          gl.uniform1f(u('uIsWireframe'), 1.0);
          gl.drawElements(gl.LINES, wireEdges.length, gl.UNSIGNED_INT, 0);
          gl.deleteBuffer(wireBuf);
        }
      } else {
        if ((mat.outlineWidth ?? 0) > 0.01 && renderPass === 'beauty') {
          gl.enable(gl.CULL_FACE);
          gl.cullFace(gl.FRONT);
          gl.uniform1f(u('uOutlineExtrude'), mat.outlineWidth ?? 2);
          gl.uniform1i(u('uIsOutlinePass'), 1);
          gl.uniform1f(u('uIsWireframe'), 0.0);
          gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_INT, 0);
          gl.disable(gl.CULL_FACE);
        }

        gl.uniform1f(u('uOutlineExtrude'), 0.0);
        gl.uniform1i(u('uIsOutlinePass'), 0);
        gl.uniform1f(u('uIsWireframe'), 0.0);
        gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_INT, 0);

        if (mat.wireframe && wireEdges.length > 0 && renderPass === 'beauty') {
          const wireBuf = gl.createBuffer();
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireBuf);
          gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, wireEdges, gl.STATIC_DRAW);
          gl.uniform3fv(u('uBaseColor'), parseHexColorRgb(mat.wireframeColor ?? '#F5F5F0'));
          gl.uniform1f(u('uOpacity'), Math.min(1, evLayer.opacity * 0.42));
          gl.uniform1f(u('uIsWireframe'), 1.0);
          gl.drawElements(gl.LINES, wireEdges.length, gl.UNSIGNED_INT, 0);
          gl.deleteBuffer(wireBuf);
        }
      }

      gl.deleteBuffer(posBuf);
      gl.deleteBuffer(normBuf);
      if (colorBuf) gl.deleteBuffer(colorBuf);
      gl.deleteBuffer(idxBuf);
    };

    if (layer.fracture && evLayer.localTimeSec >= layer.fracture.triggerTimeSec) {
      const frac = evaluateVoronoiFracture(
        layer.fracture,
        layer.radius ?? 90,
        evLayer.localTimeSec,
        -620,
        layer.groundY ?? -140
      );
      for (const shard of frac.shards) {
        const subM = mat4Multiply(model, mat4FromTRS(shard.offset, shard.rotationDeg, [1, 1, 1]));
        const norms = new Float32Array(shard.vertices.length);
        for (let i = 0; i < norms.length; i += 3) {
          norms[i] = 0;
          norms[i + 1] = 1;
          norms[i + 2] = 0;
        }
        drawGeometry(shard.vertices, norms, shard.indices, new Uint32Array(0), undefined, subM);
      }
    } else {
      const mesh = getLayerMesh(layer, frameIndex, fps);
      const positions =
        layer.skinWeights && evLayer.evaluatedBones
          ? applyLinearBlendSkinning(mesh.positions, layer.skinWeights, evLayer.evaluatedBones)
          : mesh.positions;
      drawGeometry(positions, mesh.normals, mesh.indices, mesh.wireEdges, mesh.colors, model);
    }

    return this.canvas;
  }

  public dispose(): void {
    if (this.gl) {
      if (this.program) this.gl.deleteProgram(this.program);
      if (this.shadowProgram) this.gl.deleteProgram(this.shadowProgram);
      if (this.shadowFbo) this.gl.deleteFramebuffer(this.shadowFbo);
      if (this.shadowTex) this.gl.deleteTexture(this.shadowTex);
      if (this.shadowDepthRb) this.gl.deleteRenderbuffer(this.shadowDepthRb);
    }
    this.gl = null;
    this.program = null;
    this.shadowProgram = null;
  }
}
