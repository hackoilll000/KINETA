import { execFile } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import readline from 'node:readline';
import { promisify } from 'node:util';
import { evaluateSceneFrame } from '../../kineta-schema/src/evaluator';
import type { KinetaProject } from '../../kineta-schema/src/types';
import { validateKinetaProject } from '../../kineta-schema/src/validator';
import { renderHeadlessPreviewRgba } from './headlessRenderer';
import { encodeRgbaToPng } from './png';

const execFileAsync = promisify(execFile);

interface JsonRpcRequest {
  jsonrpc: '2.0';
  id?: string | number | null;
  method: string;
  params?: Record<string, unknown>;
}

const REPO_ROOT = path.resolve(process.cwd());

function readRepoFileSafe(relPath: string): string {
  const full = path.resolve(REPO_ROOT, relPath);
  if (!fs.existsSync(full)) {
    throw new Error(`File not found: ${relPath}`);
  }
  return fs.readFileSync(full, 'utf-8');
}

export class KinetaMcpServer {
  private readonly tools = [
    {
      name: 'kineta_get_schema',
      description:
        'Returns the KINETA Draft 2020-12 JSON Schema and concise authoring guidelines.',
      inputSchema: { type: 'object', properties: {} },
    },
    {
      name: 'kineta_validate_scene',
      description:
        'Validates a *.kineta.json scene payload and returns exact JSON paths with fix hints.',
      inputSchema: {
        type: 'object',
        required: ['scene'],
        properties: {
          scene: { type: 'object', description: 'Parsed *.kineta.json project object' },
        },
      },
    },
    {
      name: 'kineta_render_frame',
      description:
        'Deterministically renders a single frame (by frameIndex or timeSec) and returns a base64 PNG preview image for visual inspection.',
      inputSchema: {
        type: 'object',
        required: ['scene'],
        properties: {
          scene: { type: 'object' },
          frameIndex: { type: 'integer', minimum: 0 },
          timeSec: { type: 'number', minimum: 0 },
          previewWidth: { type: 'integer', minimum: 128, maximum: 1280 },
        },
      },
    },
    {
      name: 'kineta_render_video',
      description:
        'Executes a local deterministic render using the kineta Rust CLI (if compiled) and returns structured render metadata.',
      inputSchema: {
        type: 'object',
        required: ['scenePath', 'outputPath'],
        properties: {
          scenePath: { type: 'string' },
          outputPath: { type: 'string' },
          backend: { type: 'string', enum: ['auto', 'webgpu', 'webgl2', 'cpu'] },
          maxMemoryMb: { type: 'integer', minimum: 128 },
        },
      },
    },
    {
      name: 'kineta_list_templates',
      description: 'Lists built-in KINETA scene templates under examples/.',
      inputSchema: { type: 'object', properties: {} },
    },
    {
      name: 'kineta_cache_inspect',
      description: 'Inspects or prunes the .kineta-cache/ Blake3 delta render cache.',
      inputSchema: {
        type: 'object',
        properties: {
          cacheDir: { type: 'string' },
          clean: { type: 'boolean' },
        },
      },
    },
  ];

  private readonly resources = [
    {
      uri: 'kineta://schema/v1',
      name: 'KINETA Scene Schema v1.0',
      mimeType: 'application/schema+json',
    },
    {
      uri: 'kineta://examples/showcase',
      name: 'Flagship Showcase Scene',
      mimeType: 'application/json',
    },
    {
      uri: 'kineta://docs/motion-rules',
      name: 'KINETA AI Agent Motion Authoring Manual',
      mimeType: 'text/markdown',
    },
  ];

  public async handleRequest(req: JsonRpcRequest): Promise<Record<string, unknown> | null> {
    const id = req.id ?? null;

    if (req.method === 'notifications/initialized') {
      return null;
    }

    if (req.method === 'initialize') {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: '2024-11-05',
          capabilities: {
            tools: {},
            resources: {},
          },
          serverInfo: {
            name: 'kineta-mcp',
            version: '0.1.0',
          },
        },
      };
    }

    if (req.method === 'tools/list') {
      return { jsonrpc: '2.0', id, result: { tools: this.tools } };
    }

    if (req.method === 'resources/list') {
      return { jsonrpc: '2.0', id, result: { resources: this.resources } };
    }

    if (req.method === 'resources/read') {
      const uri = String(req.params?.uri ?? '');
      try {
        const text =
          uri === 'kineta://schema/v1'
            ? readRepoFileSafe('packages/kineta-schema/schema/kineta.schema.json')
            : uri === 'kineta://examples/showcase'
              ? readRepoFileSafe('examples/showcase.kineta.json')
              : readRepoFileSafe('AGENTS.md');
        return {
          jsonrpc: '2.0',
          id,
          result: {
            contents: [{ uri, mimeType: 'text/plain', text }],
          },
        };
      } catch (err) {
        return this.errorResponse(id, -32002, err instanceof Error ? err.message : 'Resource error');
      }
    }

    if (req.method === 'tools/call') {
      const name = String(req.params?.name ?? '');
      const args = (req.params?.arguments ?? {}) as Record<string, unknown>;
      return {
        jsonrpc: '2.0',
        id,
        result: await this.callTool(name, args),
      };
    }

    return this.errorResponse(id, -32601, `Unknown MCP method: ${req.method}`);
  }

  private async callTool(
    name: string,
    args: Record<string, unknown>
  ): Promise<Record<string, unknown>> {
    switch (name) {
      case 'kineta_get_schema': {
        const schema = readRepoFileSafe('packages/kineta-schema/schema/kineta.schema.json');
        return {
          content: [{ type: 'text', text: schema }],
        };
      }

      case 'kineta_validate_scene': {
        const result = validateKinetaProject(args.scene);
        return {
          content: [{ type: 'text', text: JSON.stringify(result, null, 2) }],
          isError: !result.valid,
        };
      }

      case 'kineta_render_frame': {
        const validation = validateKinetaProject(args.scene);
        if (!validation.valid) {
          return {
            content: [{ type: 'text', text: JSON.stringify(validation, null, 2) }],
            isError: true,
          };
        }
        const project = args.scene as KinetaProject;
        const fps = Math.max(1, project.canvas.fps);
        const frameIdx =
          typeof args.frameIndex === 'number'
            ? args.frameIndex
            : typeof args.timeSec === 'number'
              ? Math.round(args.timeSec * fps)
              : 0;
        const previewWidth = typeof args.previewWidth === 'number' ? args.previewWidth : 640;

        const { width, height, rgba, evaluated } = renderHeadlessPreviewRgba(
          project,
          frameIdx,
          previewWidth
        );
        const png = encodeRgbaToPng(width, height, rgba);
        const evalMeta = evaluateSceneFrame(project, frameIdx);

        return {
          content: [
            {
              type: 'image',
              data: png.toString('base64'),
              mimeType: 'image/png',
            },
            {
              type: 'text',
              text: JSON.stringify(
                {
                  frameIndex: evaluated.frameIndex,
                  timeSec: evaluated.timeSec,
                  contentHash: evalMeta.contentHash,
                  activeLayers: evaluated.layers.map((l) => l.id),
                },
                null,
                2
              ),
            },
          ],
        };
      }

      case 'kineta_render_video': {
        const scenePath = String(args.scenePath ?? 'examples/showcase.kineta.json');
        const outputPath = String(args.outputPath ?? 'output.mp4');
        const backend = String(args.backend ?? 'auto');
        const maxMemoryMb = Number(args.maxMemoryMb ?? 512);
        const binPath = path.resolve(REPO_ROOT, 'target/release/kineta');
        const cmd = fs.existsSync(binPath) ? binPath : 'cargo';
        const cmdArgs = fs.existsSync(binPath)
          ? [
              'render',
              scenePath,
              '-o',
              outputPath,
              '--backend',
              backend,
              '--max-memory-mb',
              String(maxMemoryMb),
              '--json',
            ]
          : [
              'run',
              '--release',
              '--manifest-path',
              'crates/kineta-core/Cargo.toml',
              '--',
              'render',
              scenePath,
              '-o',
              outputPath,
              '--backend',
              backend,
              '--max-memory-mb',
              String(maxMemoryMb),
              '--json',
            ];

        try {
          const { stdout } = await execFileAsync(cmd, cmdArgs, { cwd: REPO_ROOT });
          return { content: [{ type: 'text', text: stdout.trim() }] };
        } catch (err) {
          return {
            content: [
              {
                type: 'text',
                text: JSON.stringify({
                  error: err instanceof Error ? err.message : 'CLI render failed',
                }),
              },
            ],
            isError: true,
          };
        }
      }

      case 'kineta_list_templates': {
        const examplesDir = path.resolve(REPO_ROOT, 'examples');
        const files = fs.existsSync(examplesDir)
          ? fs.readdirSync(examplesDir).filter((f) => f.endsWith('.kineta.json'))
          : [];
        return {
          content: [{ type: 'text', text: JSON.stringify({ templates: files }, null, 2) }],
        };
      }

      case 'kineta_cache_inspect': {
        const cacheDir = path.resolve(REPO_ROOT, String(args.cacheDir ?? '.kineta-cache'));
        if (!fs.existsSync(cacheDir)) {
          return {
            content: [
              { type: 'text', text: JSON.stringify({ entries: 0, totalBytes: 0, exists: false }) },
            ],
          };
        }
        const entries = fs.readdirSync(cacheDir);
        let totalBytes = 0;
        for (const f of entries) {
          const full = path.join(cacheDir, f);
          const stat = fs.statSync(full);
          if (stat.isFile()) {
            totalBytes += stat.size;
            if (args.clean) fs.unlinkSync(full);
          }
        }
        return {
          content: [
            {
              type: 'text',
              text: JSON.stringify({
                cacheDir,
                entries: args.clean ? 0 : entries.length,
                cleaned: Boolean(args.clean),
                totalBytes: args.clean ? 0 : totalBytes,
              }),
            },
          ],
        };
      }

      default:
        return {
          content: [{ type: 'text', text: `Unknown tool: ${name}` }],
          isError: true,
        };
    }
  }

  private errorResponse(
    id: string | number | null,
    code: number,
    message: string
  ): Record<string, unknown> {
    return {
      jsonrpc: '2.0',
      id,
      error: { code, message },
    };
  }
}

export function startStdioMcp(): void {
  const server = new KinetaMcpServer();
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  rl.on('line', async (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    try {
      const req = JSON.parse(trimmed) as JsonRpcRequest;
      const resp = await server.handleRequest(req);
      if (resp) {
        process.stdout.write(`${JSON.stringify(resp)}\n`);
      }
    } catch (err) {
      process.stdout.write(
        `${JSON.stringify({
          jsonrpc: '2.0',
          id: null,
          error: { code: -32700, message: err instanceof Error ? err.message : 'Parse error' },
        })}\n`
      );
    }
  });
}

export function startHttpMcp(port = 4177): http.Server {
  const server = new KinetaMcpServer();
  const srv = http.createServer((req, res) => {
    if (req.method !== 'POST' || req.url !== '/mcp') {
      res.writeHead(404);
      res.end('Not Found');
      return;
    }
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', async () => {
      try {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf-8')) as JsonRpcRequest;
        const resp = await server.handleRequest(body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify(resp ?? { ok: true }));
      } catch (err) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            jsonrpc: '2.0',
            id: null,
            error: { code: -32700, message: err instanceof Error ? err.message : 'Invalid JSON' },
          })
        );
      }
    });
  });
  srv.listen(port, '127.0.0.1');
  return srv;
}
