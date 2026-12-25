import { startHttpMcp, startStdioMcp } from './server';

export * from './server';
export * from './png';
export * from './headlessRenderer';

const isCliEntry =
  typeof process !== 'undefined' &&
  Array.isArray(process.argv) &&
  process.argv[1]?.includes('kineta-mcp');

if (isCliEntry) {
  if (process.argv.includes('--http')) {
    const portIdx = process.argv.indexOf('--port');
    const port = portIdx >= 0 ? Number(process.argv[portIdx + 1]) || 4177 : 4177;
    startHttpMcp(port);
    process.stderr.write(`[kineta-mcp] Listening on http://127.0.0.1:${port}/mcp\n`);
  } else {
    startStdioMcp();
  }
}
