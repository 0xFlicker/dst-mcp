import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { z } from 'zod';
import { planSurvival, createSurvivalMemory } from './survival.mjs';

const recipes = ['torch', 'axe', 'pickaxe', 'researchlab', 'backpack', 'shovel', 'rope', 'armorwood', 'spear', 'campfire'];
const products = ['twigs', 'cutgrass', 'flint', 'log', 'rocks', 'goldnugget', 'carrot', 'berries', 'seeds'];
const coordinate = z.number().finite().min(-10000).max(10000);
const entity = z.string().regex(/^\d+$/);
const goal = z.discriminatedUnion('type', [
  z.object({ type: z.literal('gather'), product: z.enum(products), count: z.number().int().min(1).max(80) }),
  z.object({ type: z.literal('craft'), recipe: z.enum(recipes), count: z.number().int().min(1).max(10).default(1) }),
  z.object({ type: z.literal('science_and_backpack') }),
  z.object({ type: z.literal('scout'), prefab: z.literal('spider') }),
  z.object({ type: z.literal('retreat') }),
  z.object({ type: z.literal('recover'), target_health: z.number().int().min(1).max(150).default(100) }),
  z.object({ type: z.literal('survive'), until_day: z.number().int().min(1).max(10000).optional() }),
  z.object({ type: z.literal('travel'), waypoints: z.array(z.object({ x: coordinate, z: coordinate })).min(1).max(16) }),
]);

function output(value, isError = false) {
  return { content: [{ type: 'text', text: JSON.stringify(value) }], structuredContent: value, ...(isError ? { isError } : {}) };
}

async function waitFor(read, waitMs) {
  const deadline = Date.now() + waitMs;
  let value;
  do {
    value = read();
    if (['succeeded', 'failed', 'cancelled'].includes(value.status) || Date.now() >= deadline) break;
    await new Promise(resolve => setTimeout(resolve, 100));
  } while (true);
  return value;
}

export function createMcp(bridge) {
  const server = new McpServer({ name: 'dst-mcp', version: '0.2.0' });
  const register = (name, description, inputSchema, handler) => server.registerTool(name, { description, inputSchema }, async args => {
    try {
      const value = await handler(args);
      return output(value, [value.action?.status, value.task?.status].some(status => ['failed', 'cancelled'].includes(status)));
    } catch (error) { return output({ error: error.message }, true); }
  });
  register('dst_observe', 'Read fresh client-visible player, inventory/equipment, recipes, resources, threats, world clock, and current action/task. Check connected and age_ms.', {}, () => bridge.snapshot());
  register('dst_join', 'Join the local development game from the authenticated main menu. Completion requires actual character selection or gameplay.', {
    host: z.enum(['127.0.0.1', 'localhost']).default('127.0.0.1'),
    port: z.number().int().min(1).max(65535).default(10999), password: z.string().max(128).optional(),
  }, args => bridge.command('join', args));
  register('dst_select_character', 'Choose Wilson in the native lobby. An existing survivor cannot be replaced.', {
    character: z.literal('wilson').default('wilson'),
  }, args => bridge.command('select_character', args));
  register('dst_move_to', 'One low-level walk to x,z within 64 units, without food/light management. Arrival must be observed. Use dst_task_start with a travel goal for guarded routes; stop an active task before manual control.', {
    x: coordinate, z: coordinate,
  }, args => bridge.command('move_to', args));
  register('dst_harvest', 'Collect one visible natural resource or loose item. Requires an inventory increase; waits are reported by action status.', {
    target_id: entity,
  }, args => bridge.command('harvest', args));
  register('dst_work', 'Repeatedly chop, mine, or dig one observed target using an equipped suitable tool. Drops remain on the ground for harvest. Work is bounded and interrupts for danger.', {
    target_id: entity,
  }, args => bridge.command('work', args));
  register('dst_craft', 'Craft one supported recipe through native builder APIs. researchlab is the science machine. Optional x,z place structures; omitted coordinates use a nearby validated spot. Requires observed output.', {
    recipe: z.enum(recipes), x: coordinate.optional(), z: coordinate.optional(),
  }, args => {
    if ((args.x === undefined) !== (args.z === undefined)) throw new Error('Structure placement needs both x and z, or neither.');
    return bridge.command('craft', args);
  });
  register('dst_equip', 'Equip one observed inventory item through its native equipment action. Completes only when the equipment replica changes.', {
    item_id: entity,
  }, args => bridge.command('equip', args));
  register('dst_eat', 'Eat one observed edible inventory item through its native action. The local survival planner chooses safe foods; manual calls select the item explicitly.', {
    item_id: entity,
  }, args => bridge.command('eat', args));
  register('dst_attack', 'Explicitly attack one nearby observed ordinary spider or butterfly through normal combat. Stops for unsafe health, darkness, or timeout; target disappearance alone is not proof of a kill.', {
    target_id: entity,
  }, args => bridge.command('attack', args));
  register('dst_recipes', 'Read supported recipe ingredients, knowledge, nearby technology requirements, and build availability from this game client.', {}, () => {
    const state = bridge.snapshot();
    return { connected: state.connected, age_ms: state.age_ms, recipes: state.observation.recipes ?? {} };
  });
  register('dst_plan', 'Preview the local survival planner without playing. Reports the next action, missing ingredients, or a blocker using current client-visible state.', { goal }, ({ goal }) => {
    const state = bridge.snapshot();
    if (!state.connected || state.lifecycle !== 'in_game') throw new Error('Planning requires a connected, living player.');
    return { plan: planSurvival(state.observation, goal, createSurvivalMemory(state.observation, goal, bridge.tasks.navigation)) };
  });
  register('dst_task_start', 'Delegate bounded local play: gather inventory totals, craft with prerequisites, build a science machine and backpack, survive until dawn, scout for an ordinary spider, retreat from visible threats, recover health using food and daylight butterfly hunting, or travel through up to 16 short observed waypoints. Keeps food/light/threat checks active, escapes close threats before resuming, and never initiates hostile combat. Raw dst_move_to has no survival management. The deadline is optional. Stops on lost telemetry, blocker, stop, or an explicitly supplied deadline; guards end when the task ends. Inspect dst_task_status for evidence or blockers.', {
    goal, timeout_seconds: z.number().int().min(30).optional(),
  }, ({ goal, timeout_seconds }) => bridge.tasks.start(goal, timeout_seconds));
  register('dst_task_status', 'Read progress and recent verified actions for a delegated task; optionally wait up to 30 seconds. Failed tasks include their actionable reason.', {
    id: z.string().min(1), wait_ms: z.number().int().min(0).max(30000).default(0),
  }, async ({ id, wait_ms }) => ({ task: await waitFor(() => bridge.tasks.status(id), wait_ms), state: bridge.snapshot() }));
  register('dst_stop', 'Cancel the active survival task/action and release native player controls. No task resumes automatically after stop.', {}, () => bridge.command('stop', {}));
  register('dst_action_status', 'Read a native action result; optionally wait up to 30 seconds. Dispatch and animation are not completion.', {
    id: z.string().min(1), wait_ms: z.number().int().min(0).max(30000).default(0),
  }, async ({ id, wait_ms }) => ({ action: await waitFor(() => bridge.action(id), wait_ms), state: bridge.snapshot() }));
  return server;
}
