// Surface sites are estimates from Wilson's map and sightings. A naturally
// generated meteor spawner has no network entity that a client can inspect.
const exclusion = {
  multiplayer_portal: [64, 'the spawn portal'], multiplayer_portal_moonrock: [64, 'the spawn portal'],
  rock_moon: [136, 'a witnessed moon boulder'], rock_moon_shell: [136, 'a witnessed moon boulder'],
  burntground: [136, 'scorched dirt in a boulder field'],
  gravestone: [24, 'a visible gravestone'], mound: [24, 'a visible grave mound'],
  cave_entrance: [32, 'a cave mouth'], cave_entrance_open: [32, 'a cave mouth'],
};
export const baseLandmarks = new Set([...Object.keys(exclusion), 'wormhole', 'pigking']);
const firmGround = new Set(['grassland', 'savanna', 'forest', 'desert']);
const distance = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
const valid = p => Number.isFinite(p?.x) && Number.isFinite(p?.z);

// A short walk to grass, wood or food is useful after prototyping. Count
// remaining sources, not bare stumps or plants already harvested. When
// checking the actual placement, use only what Wilson can still see.
export function surveyScienceSites(observation, navigation) {
  const base = surveyBaseSites(observation, navigation);
  const coast = [...(navigation?.coverage ?? []), ...(observation.map_samples ?? [])]
    .filter(t => valid(t) && ['water','shore'].includes(t.terrain_class));
  const live = (observation.targets ?? []).filter(t => valid(t) && t.approach?.reachable !== false);
  const remembered = [...live, ...(navigation?.resources ?? [])];
  const goods = new Set(['cutgrass','twigs','log','rocks','goldnugget','pigskin','carrot','berries','berries_juicy']);
  return site => {
    const result = base(site);
    if (result.reason) return result;
    const shore = coast.reduce((gap,t) => Math.min(gap,distance(site,t)-16),Infinity);
    if (shore <= 0) return { reason:'a shoreline too close to the worksite', clearance:shore };
    const supplies = new Set();
    for (const t of distance(observation.player,site) <= 6 ? live : remembered) {
      if (!['PICK','PICKUP','CHOP','MINE','HAMMER'].includes(t.action) || distance(t,site) > 28) continue;
      for (const p of [t.product,...(t.products ?? [])]) if (goods.has(p)) supplies.add(p);
    }
    if (!supplies.size || (supplies.size < 2 && !result.access))
      return { reason:'too few remaining supplies around the worksite', clearance:result.clearance };
    return { ...result, access:result.access + supplies.size };
  };
}

export function surveyBaseSites(observation, navigation) {
  const landmarks = [...(navigation?.structures ?? []), ...(observation.structures ?? [])].filter(valid);
  // Even a mined moon boulder or faded scorch is evidence about its location.
  const formerMarkers = (navigation?.landmark_history ?? []).filter(s => s.present && exclusion[s.prefab]);
  const markers = [...landmarks, ...formerMarkers].filter(s => exclusion[s.prefab]);
  const samples = [...(navigation?.coverage ?? []), ...(observation.map_samples ?? []), observation.terrain]
    .filter(s => valid(s) && s.terrain_class && s.passable !== false);

  function assess(site) {
    let clearance = Infinity, nearest;
    for (const marker of markers) {
      const [radius, reason] = exclusion[marker.prefab];
      const gap = distance(site, marker) - radius;
      if (gap < clearance) { clearance = gap; nearest = reason; }
    }
    if (clearance <= 0) return { reason: nearest, clearance };
    // A gold vein, a single dirt tile and a road across grass are common far
    // outside Mosaic. Require positive evidence of surrounding settleable turf.
    const directions = new Map(), localTurfs = new Set();
    let central;
    const nearby = new Set();
    for (const sample of samples) {
      const dx = sample.x - site.x, dz = sample.z - site.z;
      const gap = Math.hypot(dx, dz);
      if (gap > 96) continue;
      if (gap <= 5 && (!central || gap < central.gap)) central = { sample, gap };
      if (gap <= 32) localTurfs.add(sample.terrain_class);
      if (gap >= 8 && gap <= 28 && firmGround.has(sample.terrain_class)) {
        if (!directions.has(sample.terrain_class)) directions.set(sample.terrain_class, new Set());
        directions.get(sample.terrain_class).add(Math.abs(dx) >= Math.abs(dz) ? (dx < 0 ? 'W' : 'E') : (dz < 0 ? 'S' : 'N'));
      }
      if (gap <= 24 && sample.road) nearby.add('road');
      if (sample.terrain_class === 'desert' || sample.terrain_class === 'marsh') nearby.add(sample.terrain_class);
    }
    if (localTurfs.has('dirt') && localTurfs.has('rocky') && [...firmGround].filter(type => localTurfs.has(type)).length >= 2)
      return { reason: 'a Mosaic-like patchwork of rocky, dirt and vegetated turf', clearance };
    if (!central || (directions.get(central.sample.terrain_class)?.size ?? 0) < 3)
      return { reason: 'insufficient surrounding forest, grassland, savanna or desert on the revealed map', clearance };
    for (const mark of landmarks) {
      if (distance(site, mark) > 96) continue;
      if (mark.prefab === 'wormhole') nearby.add('wormhole');
      if (['pighouse', 'pigking'].includes(mark.prefab)) nearby.add('pigs');
      if (mark.prefab === 'spiderden') nearby.add('spiders');
      if (['cave_entrance', 'cave_entrance_open'].includes(mark.prefab)) nearby.add('cave');
    }
    return { clearance, access: nearby.size + Number(nearby.has('wormhole')),
      terrain: central.sample.terrain_class, nearby: [...nearby] };
  }
  return assess;
}
