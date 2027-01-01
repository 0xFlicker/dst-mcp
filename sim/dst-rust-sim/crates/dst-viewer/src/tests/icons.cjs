// Execute the resolver embedded in the browser bundle using only synthetic paths.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const page = fs.readFileSync(path.join(__dirname, '../web/index.html'), 'utf8');
const source = page.slice(page.indexOf('  function roleColor'), page.indexOf('  function legend'));
const state = { sprites: new Map(), manifest: { available: true }, cam: { scale: 24 } };
const { manifest } = state;
const images = [];
const js = {
  state, console: { warn() {} }, renderFrame() {}, requestAnimationFrame() {},
  Image: class { constructor() { images.push(this); } },
};
vm.runInNewContext(source, js);
const icon = (name, anim) => js.resolveSpritePath(name, false, anim);
const atlas = (prefix, names) => Object.fromEntries(names.map(name => [name, prefix + '/' + name]));

// The two label toggles are independent and start off. An unavailable
// animation and an empty label must not leave a stray pair of brackets.
for (const id of ['optNames', 'optStatus']) {
  assert.ok(page.includes('<input type="checkbox" id="' + id + '">'));
}
for (const entity of [
  {prefab: 'wilson', anim: 'run_pre', anim_frame: 1},
  {prefab: 'pillar_ruins', anim: 'idle', anim_frame: 2},
]) {
  const status = '[' + entity.anim + ':' + entity.anim_frame + ']';
  assert.equal(js.replayLabel(entity, false, false), '');
  assert.equal(js.replayLabel(entity, true, false), entity.prefab);
  assert.equal(js.replayLabel(entity, false, true), status);
  assert.equal(js.replayLabel(entity, true, true), entity.prefab + ' ' + status);
}
assert.equal(js.replayLabel({prefab: 'rock1'}, false, true), '');
assert.equal(js.replayLabel({prefab: 'rock1'}, true, true), 'rock1');
assert.equal(js.replayLabel({anim: 'idle', anim_frame: 0}, false, true), '[idle:0]');

// The vitals row keeps its space at rest. Dense combinations retain every
// full state name in the accessible label as well as the hover text.
const row = { classList: { toggle(key, active) { row[key] = active; } } };
js.$ = (id) => { assert.equal(id, 'status'); return row; };
vm.runInNewContext(page.slice(page.indexOf('  const playerStates'), page.indexOf('  function hud(')), js);
js.playerStatus(0, false);
assert.equal(row.innerHTML, '');
assert.ok(page.includes('min-block-size: calc(1lh + 4px)'));
js.playerStatus(5, false);
assert.equal(row.compact, false);
assert.ok(row.innerHTML.includes('>MOVING</span>'));
assert.ok(row.innerHTML.includes('>ATTACKING</span>'));
js.playerStatus(2047, true);
assert.equal(row.compact, true);
assert.equal(row.innerHTML.split('aria-label=').length - 1, 12);
assert.ok(row.innerHTML.includes('title="ELECTROCUTED" aria-label="ELECTROCUTED"'));
js.playerStatus(0, true);
assert.equal(row.compact, false);
assert.ok(row.innerHTML.includes('>NV</span>'));

// Avoid duplicating (or later reviving) opening obstacles that have live
// records. Imported geometry can share an unrelated creature's numeric ID.
const obstacles = [
  {id: 1, prefab: 'pillar_ruins'}, {id: 2, prefab: 'wall_ruins'},
  {id: 3, prefab: 'ruins_cavein_obstacle'}, {id: 4, prefab: 'warningshadow'},
];
const scenery = js.staticScenery(obstacles, [
  {guid: 1, prefab: 'minotaur'}, {guid: 2, prefab: 'wall_ruins'},
]);
assert.deepEqual(scenery, [obstacles[0]]);
assert.equal(obstacles.length, 4);

const aliases = {
  mushtree_tall: 'mushroom_tree', mushtree_medium: 'mushroom_tree_med',
  mushtree_small: 'mushroom_tree_small', mushtree_tall_webbed: 'mushroom_tree_webbed',
  flower_cave: 'bulb_plant', flower_cave_double: 'bulb_plant', flower_cave_triple: 'bulb_plant',
  flower_cave_double_withered: 'bulb_plant_withered', flower_cave_triple_withered: 'bulb_plant_withered',
  rock1: 'rock', rock2: 'rock_gold', rock_flintless_low: 'rock_flintless',
  rabbithouse: 'rabbit_house', dropperweb: 'whitespider_den', spiderhole: 'cavespider_den',
  evergreen_sparse_tall: 'evergreen_lumpy', deciduoustree_short: 'tree_leaf',
  ruins_chipbowl: 'relic', ruins_rubble_chair: 'relic', ruins_rubble_vase: 'relic',
  ruins_statue_mage: 'statue_ruins', ruins_statue_head_nogem: 'statue_ruins',
  ancient_altar_broken: 'tab_crafting_table', cave_entrance_ruins: 'cave_closed',
  cave_exit: 'cave_open2', mushtree_tall_stump: 'mushroom_tree_stump',
  evergreen_sparse_burnt: 'evergreen_burnt', twiggytree_stump: 'twiggy_stump',
  evergreen_sparse_stump: 'evergreen_stump', deciduoustree_burnt: 'tree_leaf_burnt',
};
manifest.minimap = atlas('map', [...Object.values(aliases), 'mushroom_tree_stump', 'mushtree_moon',
  'spiderden', 'spiderden_1', 'spiderden_2', 'spiderden_3', 'ruins_cavein_obstacle', 'backpack']);
manifest.inventory = atlas('inv', [...Object.keys(aliases), 'backpack', 'rocks', 'lantern', 'lantern_lit']);
manifest.entities = atlas('portrait', [...Object.keys(aliases), 'minotaur', 'mushtree_moon',
  'shadowtentacle', 'ruins_statue_mage', 'basalt', 'pighouse', 'stalagmite', 'wall_ruins',
  'avatar_wilson', 'avatar_ghost_wilson', 'avatar_ghost_wendy', 'unknown', 'spiderhole_rock',
  'pigman', 'monkey', 'lightninggoat']);
manifest.objects = atlas('pose', ['pillar_ruins', 'pillar_cave', 'wall_ruins', 'brokenwall_ruins',
  'wall_ruins_threequarter', 'wall_ruins_half', 'wall_ruins_onequarter', 'brokenwall_ruins_2',
  'fissure', 'fissure_open', 'spider_web_spit', 'werepig', 'frankenpig', 'bunnyman_beardlord',
  'lightninggoat_charged', 'monkey_nightmare', 'ruins_cavein_obstacle_rubble_fx',
  'ruins_cavein_obstacle_rubble_fx_big', 'ground_chunks_breaking']);
for (const [prefab, id] of Object.entries(aliases)) assert.equal(icon(prefab), 'map/' + id, prefab);
assert.equal(icon('mushtree_moon'), 'map/mushtree_moon');
assert.equal(icon('mushtree_small', 'idle_stump'), 'map/mushroom_tree_stump');
assert.equal(icon('flower_cave', 'withered'), 'map/bulb_plant_withered');
assert.equal(icon('flower_cave_triple', 'off'), 'map/bulb_plant');
assert.equal(icon('spiderhole_rock'), 'portrait/spiderhole_rock');
assert.equal(icon('spider_spit'), 'pose/spider_web_spit');
assert.equal(icon('pigman', 'were_atk_pre'), 'pose/werepig');
assert.equal(icon('pigman', 'halloween_idle_loop'), 'pose/frankenpig');
assert.equal(icon('pigman', 'idle_loop'), 'portrait/pigman');
assert.equal(icon('bunnyman', 'beard_atk'), 'pose/bunnyman_beardlord');
assert.equal(icon(js.spriteVariant('monkey', 'idle_loop', ['nightmare'])), 'pose/monkey_nightmare');
assert.equal(icon(js.spriteVariant('lightninggoat', 'idle_loop', ['charged'])), 'pose/lightninggoat_charged');
assert.equal(icon('monkey', 'idle_loop'), 'portrait/monkey');
assert.equal(icon('evergreen_sparse', 'burnt_tall'), 'map/evergreen_burnt');
assert.equal(icon('evergreen', 'burnt_stump_short'), 'map/evergreen_stump');
assert.equal(icon('deciduoustree', 'idle_chop_burnt_tall'), 'map/tree_leaf_burnt');
assert.equal(icon('twiggytree', 'stump_old'), 'map/twiggy_stump');
for (const [i, size] of ['small', 'medium', 'large'].entries()) {
  assert.equal(icon('spiderden', 'cocoon_' + size + '_hit_combat'), 'map/spiderden_' + (i + 1));
}
assert.equal(icon('spiderden'), 'map/spiderden');
assert.equal(icon('backpack'), 'map/backpack');
assert.equal(js.itemIcon('backpack'), 'inv/backpack');
assert.equal(js.itemIcon('rabbithouse'), 'inv/rabbithouse');
assert.equal(icon('lantern', 'idle_on'), 'inv/lantern_lit');
assert.equal(icon('lantern', 'idle_off'), 'inv/lantern');
assert.equal(icon('ancient_guardian'), 'portrait/minotaur');
assert.equal(icon('bigshadowtentacle'), 'portrait/shadowtentacle');
assert.equal(icon('pillar_ruins'), 'pose/pillar_ruins');
assert.equal(icon('ruins_cavein_obstacle'), 'map/ruins_cavein_obstacle');
for (const anim of ['fall2', 'full3', 'break_small']) {
  assert.equal(icon('ruins_cavein_obstacle', anim), 'map/ruins_cavein_obstacle');
}
assert.equal(icon('ruins_cavein_obstacle_rubble_fx', 'break_big'), 'pose/ruins_cavein_obstacle_rubble_fx_big');
assert.equal(icon('ground_chunks_breaking'), 'pose/ground_chunks_breaking');
assert.equal(icon('warningshadow'), null);
manifest.minimap.warningshadow = 'map/warningshadow';
assert.equal(icon('warningshadow'), 'map/warningshadow');
delete manifest.minimap.warningshadow;
assert.equal(icon('wall_ruins'), 'pose/wall_ruins');
for (const stage of ['threequarter', 'half', 'onequarter']) {
  assert.equal(icon('wall_ruins', stage + '_hit'), 'pose/wall_ruins_' + stage);
}
assert.equal(icon('wall_ruins', 'broken'), 'pose/brokenwall_ruins');
assert.equal(icon('wall_ruins_2', 'broken'), 'pose/brokenwall_ruins_2');
assert.equal(icon('brokenwall_ruins'), 'pose/brokenwall_ruins');
assert.equal(icon('fissure', 'idle_open'), 'pose/fissure_open');
assert.equal(icon('fissure', 'idle_closed'), 'pose/fissure');
assert.equal(icon('wilson'), 'portrait/avatar_wilson');
assert.equal(js.resolveSpritePath('player', true), 'portrait/avatar_ghost_wilson');
assert.equal(js.resolveSpritePath('wendy', true), 'portrait/avatar_ghost_wendy');
delete manifest.entities.avatar_ghost_wilson;
assert.equal(js.resolveSpritePath('wilson', true), null);

// Cropped poses stay centered without stretching a tall pillar or flat rubble.
const ctx = { save() {}, restore() {}, drawImage(_image, ...coordinates) { this.dest = coordinates; } };
js.drawIcon(ctx, { naturalWidth: 60, naturalHeight: 180 }, 100, 90, 90);
assert.deepEqual(ctx.dest, [85, 45, 30, 90]);
js.drawIcon(ctx, { naturalWidth: 180, naturalHeight: 90 }, 100, 90, 80);
assert.deepEqual(ctx.dest, [60, 70, 80, 40]);
js.drawIcon(ctx, { naturalWidth: 180, naturalHeight: 90 }, 100, 90, 80, 'brokenwall_ruins');
assert.deepEqual(ctx.dest, [88, 84, 24, 12]);

// Missing files must not poison subsequent renders or trigger a request loop.
const first = js.getSprite('flower_cave');
assert.equal(js.getSprite('flower_cave_double'), first);
assert.equal(images.length, 1);
first.onerror();
assert.equal(js.getSprite('flower_cave').src, '/assets/inv/flower_cave');
js.getSprite('pillar_ruins').onerror();
assert.equal(js.getSprite('pillar_ruins'), null);
js.missingIcon('inv/backpack');
assert.equal(js.itemIcon('backpack'), 'map/backpack');
js.missingIcon('map/backpack');
assert.equal(js.itemIcon('backpack'), null);

delete manifest.objects;
delete manifest.minimap;
delete manifest.inventory;
assert.equal(icon('mushtree_small'), 'portrait/mushtree_small');
assert.equal(icon('wall_ruins'), 'portrait/wall_ruins');
assert.equal(icon('wall_ruins', 'broken'), null);
for (const key of ['brokenwall_ruins', 'pillar_ruins', 'pillar_cave', 'pigtorch', 'unknown',
  'pillar_cave_rock', 'ruins_statue_mage_2', 'toString', '__proto__']) {
  assert.equal(icon(key), null, key);
}
manifest.available = false;
assert.equal(icon('mushtree_small'), null);
const strokes = [];
js.drawGroundEffect(new Proxy({}, {get: (_, op) => (...args) => strokes.push([op, ...args])}),
  {prefab: 'warningshadow'}, 12, 18, 20);
const ellipse = strokes.find(([op]) => op === 'ellipse');
assert.deepEqual(ellipse.slice(1, 3), [12, 18]);
assert.ok(ellipse[3] > ellipse[4]);
assert.ok(!strokes.some(([op]) => op === 'fillText' || op === 'drawImage'));
for (const [prefab, kind] of Object.entries({
  pillar_ruins: 'pillar', ruins_cavein_obstacle: 'rock', wall_ruins: 'wall',
  brokenwall_ruins: 'rubble', mushtree_small: 'mushroom', flower_cave_double: 'flower',
  beefaloherd: 'marker', teamleader: 'marker', rook_charge_lane: 'hazard',
  fissure_lower: 'fissure', rook_nightmare: 'clockwork', ruins_bat: 'other', spiderhole_rock: 'rock',
})) {
  assert.equal(js.family({ prefab }), kind, prefab);
  const ops = [];
  const ctx = new Proxy({}, { get: (_, op) => (...args) => {
    assert.ok(args.every(arg => typeof arg !== 'number' || Number.isFinite(arg)));
    ops.push(op);
  } });
  js.shape(ctx, kind, 0, 0, 10, '#ffffff');
  assert.ok(ops.includes('stroke'));
  assert.equal(ops.at(-1), 'restore');
}
