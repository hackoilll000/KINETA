import type { EvaluatedCamera, EvaluatedLayer, FogConfig, LightRig, Vec3 } from '@kineta/schema';
import {
  getLayerMesh,
  mat4FromTRS,
  mat4LookAt,
  mat4Multiply,
  mat4Perspective,
  vec3Normalize,
} from './math3d';

const VERTEX_SHADER = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;

uniform mat4 uViewProj;
uniform mat4 uModel;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec3 vVertexColor;
out float vViewZ;

void main() {
  vec4 worldPos = uModel * vec4(aPosition, 1.0);
  vWorldPos = worldPos.xyz;

  // Cofactor of upper 3x3 for non-uniform scale normals
  vec3 m0 = uModel[0].xyz;
  vec3 m1 = uModel[1].xyz;
  vec3 m2 = uModel[2].xyz;
  vec3 c0 = cross(m1, m2);
  vec3 c1 = cross(m2, m0);
  vec3 c2 = cross(m0, m1);
  float detSign = dot(m0, c0) >= 0.0 ? 1.0 : -1.0;
  vWorldNormal = (c0 * aNormal.x + c1 * aNormal.y + c2 * aNormal.z) * detSign;

  vVertexColor = aColor;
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

uniform vec3 uFogColor;
uniform float uFogEnabled;
uniform float uFogNear;
uniform float uFogFar;

out vec4 fragColor;

void main() {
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

  float ndotl = max(dot(N, L), 0.0);
  float ndoth = max(dot(N, H), 0.0);
  float shininess = mix(14.0, 96.0, 1.0 - clamp(uRoughness, 0.05, 1.0));
  float spec = pow(ndoth, shininess) * mix(0.2, 1.15, uMetalness);

  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  vec3 rimDir = normalize(uRimPos - vWorldPos);
  float rim = max(dot(N, rimDir), 0.0) * fresnel * uRimIntensity;

  vec3 ambient = albedo * uAmbientColor * max(0.25, uAmbientIntensity);
  vec3 diffuse = albedo * uKeyColor * ndotl * uKeyIntensity * (1.0 - uMetalness * 0.45);
  vec3 specular = mix(vec3(1.0), albedo, uMetalness) * uKeyColor * spec;
  vec3 rimContrib = uRimColor * rim;
  vec3 emissive = albedo * uEmissiveIntensity;

  vec3 color = ambient + diffuse + specular + rimContrib + emissive;
  float fogFactor = clamp((vViewZ - uFogNear) / max(1.0, uFogFar - uFogNear), 0.0, 1.0) * uFogEnabled;
  color = mix(color, uFogColor, fogFactor);
  fragColor = vec4(color, uOpacity);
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

export class WebGL2MeshPipeline {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private program: WebGLProgram | null = null;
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

    const vs = this.compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER);
    const fs = this.compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
    if (!vs || !fs) return;

    const prog = gl.createProgram();
    if (!prog) return;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);

    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      gl.deleteProgram(prog);
      return;
    }

    this.gl = gl;
    this.program = prog;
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

  public renderSingleMesh(
    width: number,
    height: number,
    camera: EvaluatedCamera,
    lights: LightRig[],
    evLayer: EvaluatedLayer,
    fog?: FogConfig
  ): HTMLCanvasElement | null {
    if (!this.gl || !this.program || this.contextLost) return null;
    if (evLayer.layer.kind !== '3d') return null;

    const gl = this.gl;
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }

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

    const ambient = lights.find((l) => l.type === 'ambient');
    const key = lights.find((l) => l.type === 'directional') ?? lights[0];
    const rim = lights.find((l) => l.type === 'point');

    const keyDir = vec3Normalize((key?.position as Vec3 | undefined) ?? [400, 500, 600]);
    const rimPos = (rim?.position as Vec3 | undefined) ?? [-420, -240, -320];

    const u = (name: string) => gl.getUniformLocation(this.program!, name);
    gl.uniformMatrix4fv(u('uViewProj'), false, viewProj);
    gl.uniformMatrix4fv(u('uModel'), false, model);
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

    const mesh = getLayerMesh(evLayer.layer);

    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const normBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.normals, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    let colorBuf: WebGLBuffer | null = null;
    const hasVertexColors = Boolean(mesh.colors && mesh.colors.length === mesh.positions.length);
    if (hasVertexColors && mesh.colors) {
      colorBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, colorBuf);
      gl.bufferData(gl.ARRAY_BUFFER, mesh.colors, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
    } else {
      gl.disableVertexAttribArray(2);
      gl.vertexAttrib3f(2, 1, 1, 1);
    }

    const idxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);

    const mat = evLayer.layer.material;
    gl.uniform3fv(u('uBaseColor'), parseHexColorRgb(mat.color));
    gl.uniform1f(u('uMetalness'), mat.metalness);
    gl.uniform1f(u('uRoughness'), mat.roughness);
    gl.uniform1f(u('uEmissiveIntensity'), evLayer.emissiveIntensityOverride ?? mat.emissiveIntensity ?? 0);
    gl.uniform1f(u('uOpacity'), evLayer.opacity);
    gl.uniform1f(u('uIsWireframe'), 0.0);
    gl.uniform1f(u('uHasVertexColors'), hasVertexColors ? 1.0 : 0.0);

    gl.drawElements(gl.TRIANGLES, mesh.indices.length, gl.UNSIGNED_SHORT, 0);

    if (mat.wireframe && mesh.wireEdges.length > 0) {
      const wireBuf = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.wireEdges, gl.STATIC_DRAW);

      gl.uniform3fv(u('uBaseColor'), [0.96, 0.96, 0.94]);
      gl.uniform1f(u('uOpacity'), Math.min(1, evLayer.opacity * 0.42));
      gl.uniform1f(u('uIsWireframe'), 1.0);
      gl.drawElements(gl.LINES, mesh.wireEdges.length, gl.UNSIGNED_SHORT, 0);
      gl.deleteBuffer(wireBuf);
    }

    gl.deleteBuffer(posBuf);
    gl.deleteBuffer(normBuf);
    if (colorBuf) gl.deleteBuffer(colorBuf);
    gl.deleteBuffer(idxBuf);

    return this.canvas;
  }

  public dispose(): void {
    if (this.gl && this.program) {
      this.gl.deleteProgram(this.program);
    }
    this.gl = null;
    this.program = null;
  }
}

