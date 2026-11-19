// These are the refinements made for the alchemy engine. Gold stays a raw
// requirement; Wilson may mine it or use his own observed transmutation recipe.
const engineComponents = new Set(['boards', 'cutstone', 'transistor']);

export function alchemyBatch(recipes, available) {
  const stock = new Map();
  const committed = new Map();
  const missing = new Map();
  const crafts = new Set();
  const components = new Set();
  let unavailable;
  function consume(prefab, quantity, chain) {
    const carried = stock.get(prefab) ?? Math.max(0, available(prefab));
    const used = Math.min(quantity, carried);
    stock.set(prefab, carried - used);
    committed.set(prefab, (committed.get(prefab) ?? 0) + used);
    const remainder = quantity - used;
    if (!remainder) return;
    if (!engineComponents.has(prefab)) {
      missing.set(prefab, (missing.get(prefab) ?? 0) + remainder);
      return;
    }
    components.add(prefab);
    const recipe = recipes[prefab];
    if (chain.includes(prefab) || !recipe?.ingredients?.length || recipe.supported === false) {
      unavailable ??= prefab;
      return;
    }
    const batches = Math.ceil(remainder / (recipe.amount ?? 1));
    for (const ingredient of recipe.ingredients) {
      consume(ingredient.prefab, ingredient.amount * batches, [...chain, prefab]);
    }
    // Retain the unused part of a multi-output refinement for other parents.
    stock.set(prefab, batches * (recipe.amount ?? 1) - remainder);
    crafts.add(prefab);
  }
  for (const ingredient of recipes.researchlab2.ingredients) consume(ingredient.prefab, ingredient.amount, []);
  return {
    missing: [...missing].map(([prefab, amount]) => ({ prefab, amount })),
    components, committed, crafts: [...crafts], unavailable,
  };
}
