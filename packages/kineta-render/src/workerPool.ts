import {
  evaluateSceneFrame,
  type EvaluatedFrame,
  type KinetaProject,
} from '@kineta/schema';
import type { EvalWorkerRequest, EvalWorkerResponse } from './evalWorker';

export interface WorkerEvaluationResult {
  evaluated: EvaluatedFrame;
  evalTimeMs: number;
  fromWorker: boolean;
  fromCache: boolean;
}

export interface WorkerPoolStats {
  activeWorkers: number;
  usingWorkers: boolean;
  cachedFrames: number;
  cacheHits: number;
  cacheMisses: number;
  cacheHitRate: number;
  pendingJobs: number;
}

interface PendingJob {
  resolve: (value: WorkerEvaluationResult) => void;
  reject: (err: Error) => void;
  workerIdx: number;
  frameIndex: number;
  projectVersion: number;
}

interface PendingBatch {
  resolve: (frames: Array<{ frameIndex: number; evaluated: EvaluatedFrame; evalTimeMs: number }>) => void;
  reject: (err: Error) => void;
  workerIdx: number;
}

interface WorkerSlot {
  worker: Worker;
  busy: number;
  syncedVersion: number;
}

export function detectOptimalWorkerCount(): number {
  const hw =
    typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
      ? navigator.hardwareConcurrency
      : 2;
  return Math.max(1, Math.min(8, hw - 1 || 1));
}

/**
 * Multi-core Web Worker evaluation pool for off-main-thread keyframe/tween math,
 * particle/physics simulation, and lookahead frame prefetching.
 * Automatically falls back cleanly to synchronous main-thread evaluation if
 * Web Workers are unsupported or blocked by the host environment.
 */
export class KinetaWorkerPool {
  private readonly workers: WorkerSlot[] = [];
  private readonly frameCache = new Map<string, { evaluated: EvaluatedFrame; evalTimeMs: number; lastUsed: number }>();
  private readonly inFlightFrames = new Map<string, Promise<WorkerEvaluationResult>>();
  private readonly pendingJobs = new Map<number, PendingJob>();
  private readonly pendingBatches = new Map<number, PendingBatch>();
  private readonly maxCachedFrames: number;
  private readonly maxWorkers: number;
  private nextJobId = 1;
  private useCounter = 0;
  private cacheHits = 0;
  private cacheMisses = 0;
  private lastProjectRef: KinetaProject | null = null;
  private projectVersion = 0;
  private disposed = false;

  constructor(options: { maxWorkers?: number; maxCachedFrames?: number } = {}) {
    this.maxWorkers = Math.max(1, options.maxWorkers ?? detectOptimalWorkerCount());
    this.maxCachedFrames = Math.max(16, options.maxCachedFrames ?? 96);
    this.initWorkers();
  }

  private initWorkers(): void {
    if (typeof Worker === 'undefined' || typeof window === 'undefined') {
      return;
    }
    try {
      for (let i = 0; i < this.maxWorkers; i++) {
        const worker = new Worker(new URL('./evalWorker.ts', import.meta.url), {
          type: 'module',
          name: `kineta-eval-${i}`,
        });
        const slotIdx = i;
        worker.onmessage = (ev: MessageEvent<EvalWorkerResponse>) => {
          this.handleMessage(slotIdx, ev.data);
        };
        worker.onerror = (ev) => {
          this.handleWorkerError(slotIdx, new Error(ev.message || 'Kineta eval worker error.'));
        };
        this.workers.push({ worker, busy: 0, syncedVersion: -1 });
      }
    } catch {
      // Clean single-thread fallback if worker creation is restricted
      for (const slot of this.workers) {
        slot.worker.terminate();
      }
      this.workers.length = 0;
    }
  }

  private handleMessage(slotIdx: number, msg: EvalWorkerResponse): void {
    const slot = this.workers[slotIdx];
    if (msg.type === 'frameResult') {
      const job = this.pendingJobs.get(msg.id);
      if (job) {
        this.pendingJobs.delete(msg.id);
        if (slot) slot.busy = Math.max(0, slot.busy - 1);
        const key = `${msg.projectVersion}:${msg.frameIndex}`;
        this.storeInCache(key, msg.evaluated, msg.evalTimeMs);
        job.resolve({
          evaluated: msg.evaluated,
          evalTimeMs: msg.evalTimeMs,
          fromWorker: true,
          fromCache: false,
        });
      }
      return;
    }

    if (msg.type === 'batchResult') {
      const batch = this.pendingBatches.get(msg.id);
      if (batch) {
        this.pendingBatches.delete(msg.id);
        if (slot) slot.busy = Math.max(0, slot.busy - 1);
        for (const f of msg.frames) {
          this.storeInCache(`${msg.projectVersion}:${f.frameIndex}`, f.evaluated, f.evalTimeMs);
        }
        batch.resolve(msg.frames);
      }
      return;
    }

    if (msg.type === 'error' && msg.id !== undefined) {
      const job = this.pendingJobs.get(msg.id);
      if (job) {
        this.pendingJobs.delete(msg.id);
        if (slot) slot.busy = Math.max(0, slot.busy - 1);
        job.reject(new Error(msg.message));
        return;
      }
      const batch = this.pendingBatches.get(msg.id);
      if (batch) {
        this.pendingBatches.delete(msg.id);
        if (slot) slot.busy = Math.max(0, slot.busy - 1);
        batch.reject(new Error(msg.message));
      }
    }
  }

  private handleWorkerError(slotIdx: number, err: Error): void {
    const slot = this.workers[slotIdx];
    if (slot) slot.busy = 0;
    for (const [id, job] of this.pendingJobs.entries()) {
      if (job.workerIdx === slotIdx) {
        this.pendingJobs.delete(id);
        job.reject(err);
      }
    }
    for (const [id, batch] of this.pendingBatches.entries()) {
      if (batch.workerIdx === slotIdx) {
        this.pendingBatches.delete(id);
        batch.reject(err);
      }
    }
  }

  private ensureProjectVersion(project: KinetaProject): number {
    if (project !== this.lastProjectRef) {
      this.lastProjectRef = project;
      this.projectVersion += 1;
      this.frameCache.clear();
      this.inFlightFrames.clear();
    }
    return this.projectVersion;
  }

  private syncWorker(slot: WorkerSlot, project: KinetaProject, version: number): void {
    if (slot.syncedVersion !== version) {
      const req: EvalWorkerRequest = {
        type: 'setProject',
        projectVersion: version,
        project,
      };
      slot.worker.postMessage(req);
      slot.syncedVersion = version;
    }
  }

  private pickWorkerSlot(): number {
    let bestIdx = 0;
    let bestBusy = this.workers[0].busy;
    for (let i = 1; i < this.workers.length; i++) {
      if (this.workers[i].busy < bestBusy) {
        bestBusy = this.workers[i].busy;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  private storeInCache(key: string, evaluated: EvaluatedFrame, evalTimeMs: number): void {
    this.useCounter += 1;
    this.frameCache.set(key, { evaluated, evalTimeMs, lastUsed: this.useCounter });
    if (this.frameCache.size > this.maxCachedFrames) {
      let oldestKey = '';
      let oldestTick = Infinity;
      for (const [k, v] of this.frameCache.entries()) {
        if (v.lastUsed < oldestTick) {
          oldestTick = v.lastUsed;
          oldestKey = k;
        }
      }
      if (oldestKey) {
        this.frameCache.delete(oldestKey);
      }
    }
  }

  /** Instant O(1) lookup for a previously evaluated frame (never blocks UI thread). */
  public getCachedFrame(project: KinetaProject, frameIndex: number): WorkerEvaluationResult | null {
    const version = this.ensureProjectVersion(project);
    const key = `${version}:${frameIndex}`;
    const entry = this.frameCache.get(key);
    if (!entry) return null;
    this.useCounter += 1;
    entry.lastUsed = this.useCounter;
    this.cacheHits += 1;
    return {
      evaluated: entry.evaluated,
      evalTimeMs: entry.evalTimeMs,
      fromWorker: this.workers.length > 0,
      fromCache: true,
    };
  }

  /** Evaluate a single frame asynchronously on the worker pool (or synchronously on fallback). */
  public evaluateFrame(project: KinetaProject, frameIndex: number): Promise<WorkerEvaluationResult> {
    if (this.disposed) {
      return Promise.reject(new Error('KinetaWorkerPool has been disposed.'));
    }
    const version = this.ensureProjectVersion(project);
    const key = `${version}:${frameIndex}`;
    const cached = this.frameCache.get(key);
    if (cached) {
      this.useCounter += 1;
      cached.lastUsed = this.useCounter;
      this.cacheHits += 1;
      return Promise.resolve({
        evaluated: cached.evaluated,
        evalTimeMs: cached.evalTimeMs,
        fromWorker: this.workers.length > 0,
        fromCache: true,
      });
    }

    const existing = this.inFlightFrames.get(key);
    if (existing) {
      return existing;
    }

    this.cacheMisses += 1;

    if (this.workers.length === 0) {
      const t0 = performance.now();
      const evaluated = evaluateSceneFrame(project, frameIndex);
      const evalTimeMs = performance.now() - t0;
      this.storeInCache(key, evaluated, evalTimeMs);
      return Promise.resolve({
        evaluated,
        evalTimeMs,
        fromWorker: false,
        fromCache: false,
      });
    }

    const workerIdx = this.pickWorkerSlot();
    const slot = this.workers[workerIdx];
    this.syncWorker(slot, project, version);

    const id = this.nextJobId++;
    slot.busy += 1;

    const promise = new Promise<WorkerEvaluationResult>((resolve, reject) => {
      this.pendingJobs.set(id, {
        resolve,
        reject,
        workerIdx,
        frameIndex,
        projectVersion: version,
      });
      const req: EvalWorkerRequest = {
        type: 'evaluateFrame',
        id,
        projectVersion: version,
        frameIndex,
      };
      slot.worker.postMessage(req);
    })
      .catch(() => {
        // Guaranteed deterministic fallback on transient worker error
        const t0 = performance.now();
        const evaluated = evaluateSceneFrame(project, frameIndex);
        const evalTimeMs = performance.now() - t0;
        this.storeInCache(key, evaluated, evalTimeMs);
        return {
          evaluated,
          evalTimeMs,
          fromWorker: false,
          fromCache: false,
        };
      })
      .finally(() => {
        this.inFlightFrames.delete(key);
      });

    this.inFlightFrames.set(key, promise);
    return promise;
  }

  /**
   * Distributes a batch of frame indices evenly across all active worker threads
   * so playback, scrubbing, and offline export run in parallel off the main thread.
   */
  public async prefetchFrames(project: KinetaProject, frameIndices: number[]): Promise<EvaluatedFrame[]> {
    if (this.disposed || frameIndices.length === 0) return [];
    const version = this.ensureProjectVersion(project);
    const missing: number[] = [];
    for (const f of frameIndices) {
      const key = `${version}:${f}`;
      if (!this.frameCache.has(key) && !this.inFlightFrames.has(key)) {
        missing.push(f);
      }
    }

    if (missing.length > 0 && this.workers.length > 0) {
      const chunks: number[][] = Array.from({ length: this.workers.length }, () => []);
      missing.forEach((f, idx) => chunks[idx % this.workers.length].push(f));

      await Promise.all(
        chunks.map((chunk, workerIdx) => {
          if (chunk.length === 0) return Promise.resolve();
          const slot = this.workers[workerIdx];
          this.syncWorker(slot, project, version);
          const id = this.nextJobId++;
          slot.busy += 1;
          return new Promise<void>((resolve) => {
            this.pendingBatches.set(id, {
              workerIdx,
              resolve: () => resolve(),
              reject: () => resolve(),
            });
            const req: EvalWorkerRequest = {
              type: 'evaluateBatch',
              id,
              projectVersion: version,
              frameIndices: chunk,
            };
            slot.worker.postMessage(req);
          });
        })
      );
    } else if (missing.length > 0) {
      for (const f of missing) {
        const t0 = performance.now();
        const ev = evaluateSceneFrame(project, f);
        this.storeInCache(`${version}:${f}`, ev, performance.now() - t0);
      }
    }

    return frameIndices.map((f) => {
      const entry = this.frameCache.get(`${version}:${f}`);
      if (entry) return entry.evaluated;
      return evaluateSceneFrame(project, f);
    });
  }

  public getWorkerCount(): number {
    return this.workers.length > 0 ? this.workers.length : 1;
  }

  public isUsingWorkers(): boolean {
    return this.workers.length > 0;
  }

  public getStats(): WorkerPoolStats {
    const total = this.cacheHits + this.cacheMisses;
    return {
      activeWorkers: this.getWorkerCount(),
      usingWorkers: this.isUsingWorkers(),
      cachedFrames: this.frameCache.size,
      cacheHits: this.cacheHits,
      cacheMisses: this.cacheMisses,
      cacheHitRate: total > 0 ? (this.cacheHits / total) * 100 : 0,
      pendingJobs: this.pendingJobs.size + this.pendingBatches.size,
    };
  }

  public clearCache(): void {
    this.frameCache.clear();
    this.inFlightFrames.clear();
    this.cacheHits = 0;
    this.cacheMisses = 0;
  }

  public dispose(): void {
    this.disposed = true;
    for (const slot of this.workers) {
      slot.worker.terminate();
    }
    this.workers.length = 0;
    this.pendingJobs.clear();
    this.pendingBatches.clear();
    this.frameCache.clear();
    this.inFlightFrames.clear();
  }
}
