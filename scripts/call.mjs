import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';

const client = new Client({ name: 'dst-local-operator', version: '0.1.0' });
const transport = new StreamableHTTPClientTransport(new URL('http://127.0.0.1:8766/mcp'));
try {
  await client.connect(transport);
  const name = process.argv[2] ?? 'dst_observe';
  const result = name === 'list' ? await client.listTools() : await client.callTool({ name, arguments: JSON.parse(process.argv[3] ?? '{}') });
  console.log(JSON.stringify(result.structuredContent ?? result, null, 2));
  if (result.isError) process.exitCode = 1;
} finally {
  await client.close();
}
