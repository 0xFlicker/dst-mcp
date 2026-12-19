// These refinements are always requested in the compact observation. A
// missing record means their cost is unknown. Other named dependencies
// arrive from the native recipe tree when a task requests their parent.
const expectedRefinements = new Set(['rope', 'boards', 'cutstone', 'transistor']);

// Each root count is the additional output requested. The caller supplies
// spendable inventory, after protecting supplies for light and other needs.
export function recipeBatch(recipes, goals, available, gathered) {
  const committed = new Map();
  const surplus = new Map();
  const missing = new Map();
  const raw = new Map();
  const components = new Set();
  const crafts = new Set();
  let unavailable;

  // The caller already credited existing finished items when computing each
  // additional count. A second root can itself use that product as an input.
  for (const { recipe, count = 1 } of goals) {
    const product = recipes[recipe]?.product ?? recipe;
    const carried = available(product) ?? 0;
    if (count > 0 && carried > 0) committed.set(product, carried);
  }

  function useSurplus(prefab, quantity) {
    const extra = surplus.get(prefab) ?? 0;
    const used = Math.min(extra, quantity);
    if (used) surplus.set(prefab, extra - used);
    return quantity - used;
  }

  function consume(prefab, quantity, parents) {
    // A directly named refinement is part of the recipe tree. Alternate
    // sources such as transmute_goldnugget remain choices for the gatherer.
    const refinement = !gathered?.has(prefab) && (recipes[prefab] || expectedRefinements.has(prefab))
      && (recipes[prefab]?.product ?? prefab) === prefab;
    if (!refinement) raw.set(prefab, (raw.get(prefab) ?? 0) + quantity);
    const allocated = committed.get(prefab) ?? 0;
    const carried = Math.max(0, (available(prefab) ?? 0) - allocated);
    const used = Math.min(carried, quantity);
    if (used) committed.set(prefab, allocated + used);
    const needed = useSurplus(prefab, quantity - used);
    if (!needed) return;

    if (!refinement) {
      missing.set(prefab, (missing.get(prefab) ?? 0) + needed);
      return;
    }
    components.add(prefab);
    if (expand(prefab, needed, parents)) crafts.add(prefab);
  }

  function expand(name, quantity, parents) {
    const recipe = recipes[name];
    const output = recipe?.amount ?? 1;
    if (!recipe?.ingredients?.length || recipe.supported === false || parents.includes(name)
      || !Number.isInteger(output) || output <= 0
      || recipe.ingredients.some(i => typeof i?.prefab !== 'string' || !Number.isInteger(i.amount) || i.amount <= 0)) {
      unavailable ??= name;
      return false;
    }
    const batches = Math.ceil(quantity / output);
    const chain = [...parents, name];
    for (const ingredient of recipe.ingredients) consume(ingredient.prefab, ingredient.amount * batches, chain);
    const extra = batches * output - quantity;
    const product = recipe.product ?? name;
    if (extra) surplus.set(product, (surplus.get(product) ?? 0) + extra);
    return true;
  }

  for (const { recipe, count = 1 } of goals) {
    if (count <= 0) continue;
    const needed = useSurplus(recipes[recipe]?.product ?? recipe, count);
    if (needed > 0) expand(recipe, needed, []);
  }
  return { missing: [...missing].map(([prefab, amount]) => ({ prefab, amount })),
    raw, components, committed, crafts: [...crafts], unavailable };
}
