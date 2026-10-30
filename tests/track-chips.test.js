import test from 'node:test';
import assert from 'node:assert/strict';
import { trackChips } from '../src/lib/track-chips.js';

const evidence = {
  estimates: { kind: 'ast-audioset', vocals: 'instrumental', genre: 'ambient', mood: ['calm', 'sad'] },
  measured: { kind: 'measured', tempo_bpm: 136, energy: { band: 'low', percentile: 0.12 } },
};

test('chips list the known attributes in a fixed order, estimates marked', () => {
  assert.deepEqual(trackChips(evidence).map((c) => c.label), [
    'ambient (est.)', 'instrumental (est.)', 'calm (est.)', 'sad (est.)', '~136 BPM (est.)', 'low energy · 12th pct',
  ]);
});

test('chips that passed a filter are marked, and only those', () => {
  const filtered = { ...evidence, filters_passed: [
    { attribute: 'energy', value: 'low', kind: 'measured', percentile: 0.12 },
    { attribute: 'mood', value: 'calm', kind: 'ast-audioset', score: 0.02 },
  ] };
  assert.deepEqual(trackChips(filtered).filter((c) => c.matched).map((c) => c.key), ['mood-calm', 'energy']);
});

test('a tempo filter marks the tempo chip', () => {
  const filtered = { ...evidence, filters_passed: [{ attribute: 'tempo', value: [120, 140], kind: 'measured', bpm: 136 }] };
  assert.deepEqual(trackChips(filtered).filter((c) => c.matched).map((c) => c.key), ['tempo']);
});

test('missing attributes produce no chip', () => {
  assert.deepEqual(trackChips({}), []);
  assert.deepEqual(trackChips(undefined), []);
  const noTempo = { estimates: { genre: 'rock' }, measured: { energy: { band: 'high', percentile: 0.91 } } };
  assert.deepEqual(trackChips(noTempo).map((c) => c.label), ['rock (est.)', 'high energy · 91st pct']);
});
