import test from 'node:test';
import assert from 'node:assert/strict';
import { buildRecommendationRequest, CLOSENESS, MAX_RESULTS, PAGE_SIZE } from '../src/lib/recommendation-request.js';

test('a search asks for one page of results by default', () => {
  const { payload } = buildRecommendationRequest({ query: '  calm piano  ', filters: { mood: '' } });
  assert.deepEqual(payload, { query: 'calm piano', seed: null, filters: { mood: '' }, k: PAGE_SIZE });
});

test('show more asks for more, never past the engine limit', () => {
  assert.equal(buildRecommendationRequest({ query: 'x', k: 20 }).payload.k, 20);
  assert.equal(buildRecommendationRequest({ query: 'x', k: '30' }).payload.k, 30);
  assert.equal(buildRecommendationRequest({ query: 'x', k: 500 }).payload.k, MAX_RESULTS);
  assert.equal(buildRecommendationRequest({ query: 'x', k: 0 }).payload.k, 1);
  assert.equal(buildRecommendationRequest({ query: 'x', k: 'lots' }).payload.k, PAGE_SIZE);
});

test('closeness travels only with a combined search', () => {
  const seed = { providerId: 'fma-1', title: 'T', artist: 'A' };
  assert.equal(buildRecommendationRequest({ query: 'sad', seed, closeness: 'close' }).payload.seed_neighborhood, CLOSENESS.close);
  assert.equal(buildRecommendationRequest({ query: 'sad', seed, closeness: 'nonsense' }).payload.seed_neighborhood, CLOSENESS.balanced);
  assert.equal('seed_neighborhood' in buildRecommendationRequest({ query: '', seed, closeness: 'close' }).payload, false);
  assert.equal('seed_neighborhood' in buildRecommendationRequest({ query: 'sad', closeness: 'close' }).payload, false);
});

test('removed interpretation parts and show-weak reach the engine, unknown parts do not', () => {
  const { payload } = buildRecommendationRequest({ query: 'gym', ignore_inferred: ['energy', 'mood', 'tempo'], show_weak: true });
  assert.deepEqual(payload.ignore_inferred, ['energy', 'tempo']);
  assert.equal(payload.show_weak, true);
  const plain = buildRecommendationRequest({ query: 'gym', ignore_inferred: 'energy', show_weak: 'yes' }).payload;
  assert.equal('ignore_inferred' in plain, false);
  assert.equal('show_weak' in plain, false);
});

test('an empty request is refused before reaching the engine', () => {
  assert.match(buildRecommendationRequest({ query: '   ', seed: null }).error, /seed song/);
  assert.match(buildRecommendationRequest({}).error, /seed song/);
  assert.ok(buildRecommendationRequest({ seed: { providerId: 'fma-1' } }).payload);
});

test('long queries are cut to the engine limit', () => {
  assert.equal(buildRecommendationRequest({ query: 'a'.repeat(450) }).payload.query.length, 400);
});

test('the engine summary reaches the page', async () => {
  const realFetch = globalThis.fetch;
  process.env.RECOMMENDATION_API_URL = 'http://engine.test';
  globalThis.fetch = async () => new Response(JSON.stringify({ mode: 'search', queryId: 'q1', summary: 'Ranked by sound', results: [], hidden: { mismatch: 0, unknown: 0 } }), { status: 200 });
  try {
    const { getRecommendations } = await import('../src/lib/recommendation-client.js');
    assert.equal((await getRecommendations({ query: 'x', k: 10 })).summary, 'Ranked by sound');
  } finally {
    globalThis.fetch = realFetch;
    delete process.env.RECOMMENDATION_API_URL;
  }
});
