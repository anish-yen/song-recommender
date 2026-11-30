// Results per page, and the most "Show more" can reach (the engine's MAX_K).
export const PAGE_SIZE = 10;
export const MAX_RESULTS = 50;
// Combined search: how many of the seed's nearest songs the words rank
// (api/service.py SEED_NEIGHBORHOOD). Smaller stays closer to the seed.
export const CLOSENESS = { close: 50, balanced: 200, loose: 800 };
// Parts of the query interpretation a user can remove ("Read as high energy ×").
export const INTERPRETATION_PARTS = ['energy', 'tempo', 'sound'];

export function buildRecommendationRequest(body) {
  const query = String(body?.query || '').trim().slice(0, 400);
  const seed = body?.seed && typeof body.seed === 'object' ? body.seed : null;
  if (!query && !seed?.providerId && !seed?.title) return { error: 'Describe what you want or select a seed song.' };
  const asked = Number.parseInt(body?.k, 10);
  const k = Number.isFinite(asked) ? Math.min(Math.max(asked, 1), MAX_RESULTS) : PAGE_SIZE;
  const payload = { query, seed, filters: body?.filters || {}, k };
  if (query && seed) payload.seed_neighborhood = CLOSENESS[body?.closeness] ?? CLOSENESS.balanced;
  const ignored = Array.isArray(body?.ignore_inferred) ? body.ignore_inferred.filter((part) => INTERPRETATION_PARTS.includes(part)) : [];
  if (ignored.length) payload.ignore_inferred = ignored;
  if (body?.show_weak === true) payload.show_weak = true;
  return { payload };
}
