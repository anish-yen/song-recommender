// One chip per known attribute of a result, built only from the engine's evidence:
// model estimates are marked "est.", tempo is a beat-tracker estimate (it can read
// half or double time), energy is a within-catalog percentile. A chip is "matched"
// when a filter the user applied kept the track because of that attribute.

function ordinal(n) {
  const suffix = n % 100 >= 10 && n % 100 <= 20 ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] || 'th');
  return `${n}${suffix}`;
}

export function trackChips(evidence) {
  const est = evidence?.estimates || {};
  const meas = evidence?.measured || {};
  const passed = evidence?.filters_passed || [];
  const filtered = (attribute, value) => passed.some((f) => f.attribute === attribute && (value === undefined || f.value === value));
  const chips = [];
  if (est.genre) chips.push({ key: 'genre', label: `${est.genre} (est.)`, matched: filtered('genre') });
  if (est.vocals) chips.push({ key: 'vocals', label: `${est.vocals} (est.)`, matched: filtered('vocals') });
  for (const mood of est.mood || []) chips.push({ key: `mood-${mood}`, label: `${mood} (est.)`, matched: filtered('mood', mood) });
  if (typeof meas.tempo_bpm === 'number') chips.push({ key: 'tempo', label: `~${Math.round(meas.tempo_bpm)} BPM (est.)`, matched: filtered('tempo') });
  if (meas.energy) chips.push({ key: 'energy', label: `${meas.energy.band} energy · ${ordinal(Math.round(meas.energy.percentile * 100))} pct`, matched: filtered('energy') });
  return chips;
}
