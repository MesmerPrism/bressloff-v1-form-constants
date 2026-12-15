const test = require('node:test');
const assert = require('node:assert/strict');
const { decodePixels, historyWithRun, runUrl, reportRows } = require('../viewer/experiments.js');
const fs = require('node:fs');
test('validation viewer reports have coherent dimensions and counts', () => {
  const load = name => JSON.parse(fs.readFileSync(__dirname + '/../reports/' + name + '.json'));
  const empirical = load('empirical-validation');
  const observations = empirical.amaya.observed.cells;
  assert.equal(observations.length, 12);
  assert.ok(observations.every(c => c.n === 20));
  assert.deepEqual(observations.map(c => c.mode).join(''), 'RRRRNNNNFFFF');
  for (const p of empirical.amaya.probes) assert.equal(p.mean_contrast.length, observations.length);
  assert.equal(empirical.pearson.rows.flatMap(r => r.probes).length, 12);
  const rule = load('rule-independent-validation');
  assert.equal(rule.figure8d.rows.flatMap(r => r.width_unit_errors).length, 22);
  for (const field of rule.figure2) {
    assert.equal(Buffer.from(field.data_base64, 'base64').length, field.width*field.height);
    assert.ok(Number.isFinite(field.corr_t) && Number.isFinite(field.corr_2t));
  }
  const images = load('recreation-checks');
  assert.equal(images.drawings.trials+images.interface.trials, 763);
  assert.equal(images.generated.length, 16);
  for (const study of [images.drawings, images.interface]) {
    assert.equal(study.trials, 7*study.participants);
    assert.equal(study.metrics.ring_bias.means.length, 3);
  }
  const panels = load('bressloff-holdout').panels;
  assert.equal(panels.filter(p => Number.isFinite(p.mean_axial_error_deg)).length, 12);
  const n = load('nicks-independent-validation');
  assert.equal(n.nicks.figure10.baseline.length, 12);
  assert.ok(n.localized.figure13_fine_long_run.converged);
  const localized = load('localized-validation');
  assert.equal(localized.mackay.controls.length, 32);
  assert.equal(localized.bolelli.figure8.length, 8);
  for (const row of localized.bolelli.figure8) assert.equal(row.converged, row.closure < 1e-8);
});
for (const name of ['figure-targets/bressloff-generated-stills','rule-2011-sweep',
  'mackay-localized-input','bolelli-time-periodic-input','nicks-orthogonal-response','exploratory-fields']) {
  test(name + ' provides named, decodable frames', () => {
    const report = JSON.parse(fs.readFileSync(__dirname + '/../reports/' + name + '.json'));
    const rows = reportRows(name,report);
    assert.ok(rows.length);
    for (const row of rows) {
      assert.ok(row.label && row.model_family);
      const {data_base64,width,height,channels} = row.image;
      assert.ok(decodePixels(data_base64,width,height,channels).length);
    }
  });
}
test('one and three channel frames decode with no spatial rearrangement', () => {
  assert.deepEqual([...decodePixels('AP8=', 2, 1, 1)], [0,0,0,255,255,255,255,255]);
  assert.deepEqual([...decodePixels('/4AA', 1, 1, 3)], [255,128,0,255]);
  assert.throws(() => decodePixels('', 1, 1, 1));
});
test('only latest four local runs are retained, links preserve numerical zeros', () => {
  assert.deepEqual(historyWithRun([4,3,2,1], 5), [5,4,3,2]);
  assert.equal(runUrl({seed:0,trim_warmup:false}), 'index.html?seed=0&trim_warmup=false');
});
