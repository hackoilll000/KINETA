import {
  evaluateSceneFrame,
  type EvaluatedFrame,
  type KinetaProject,
} from '@kineta/schema';

export type EvalWorkerRequest =
  | {
      type: 'setProject';
      projectVersion: number;
      project: KinetaProject;
    }
  | {
      type: 'evaluateFrame';
      id: number;
      projectVersion: number;
      frameIndex: number;
    }
  | {
      type: 'evaluateBatch';
      id: number;
      projectVersion: number;
      frameIndices: number[];
    };

export type EvalWorkerResponse =
  | {
      type: 'frameResult';
      id: number;
      projectVersion: number;
      frameIndex: number;
      evaluated: EvaluatedFrame;
      evalTimeMs: number;
    }
  | {
      type: 'batchResult';
      id: number;
      projectVersion: number;
      frames: Array<{
        frameIndex: number;
        evaluated: EvaluatedFrame;
        evalTimeMs: number;
      }>;
    }
  | {
      type: 'error';
      id?: number;
      message: string;
    };

interface MinimalWorkerScope {
  onmessage: ((ev: MessageEvent<EvalWorkerRequest>) => void) | null;
  postMessage(msg: EvalWorkerResponse): void;
}

const workerScope = globalThis as unknown as MinimalWorkerScope;

let activeProjectVersion = -1;
let activeProject: KinetaProject | null = null;

workerScope.onmessage = (ev: MessageEvent<EvalWorkerRequest>) => {
  const msg = ev.data;
  try {
    if (msg.type === 'setProject') {
      activeProjectVersion = msg.projectVersion;
      activeProject = msg.project;
      return;
    }

    if (!activeProject || activeProjectVersion !== msg.projectVersion) {
      workerScope.postMessage({
        type: 'error',
        id: msg.id,
        message: `Worker project version mismatch (have ${activeProjectVersion}, need ${msg.projectVersion})`,
      });
      return;
    }

    if (msg.type === 'evaluateFrame') {
      const t0 = performance.now();
      const evaluated = evaluateSceneFrame(activeProject, msg.frameIndex);
      const evalTimeMs = performance.now() - t0;
      workerScope.postMessage({
        type: 'frameResult',
        id: msg.id,
        projectVersion: msg.projectVersion,
        frameIndex: msg.frameIndex,
        evaluated,
        evalTimeMs,
      });
      return;
    }

    if (msg.type === 'evaluateBatch') {
      const frames: Array<{
        frameIndex: number;
        evaluated: EvaluatedFrame;
        evalTimeMs: number;
      }> = [];
      for (const frameIndex of msg.frameIndices) {
        const t0 = performance.now();
        const evaluated = evaluateSceneFrame(activeProject, frameIndex);
        frames.push({
          frameIndex,
          evaluated,
          evalTimeMs: performance.now() - t0,
        });
      }
      workerScope.postMessage({
        type: 'batchResult',
        id: msg.id,
        projectVersion: msg.projectVersion,
        frames,
      });
    }
  } catch (err) {
    workerScope.postMessage({
      type: 'error',
      id: msg.type === 'setProject' ? undefined : msg.id,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
