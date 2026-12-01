const test = require('node:test');
const assert = require('node:assert/strict');
const {
  SVAZY,
  SEASONS,
  YOUTH_RE,
  normalizeDate,
  parseScore,
  requireHtmlPageResponse
} = require('../scraper.js');

test('covers all five Zlin associations and seasons', () => {
  assert.deepEqual(SVAZY, ['420107', '420707', '420710', '420712', '420810']);
  assert.deepEqual(SEASONS, [2022, 2023, 2024, 2025, 2026]);
});

test('normalizes schedule dates and scores', () => {
  assert.equal(normalizeDate('5.10.2025', '08:00'), '2025-10-05T08:00:00');
  assert.equal(parseScore('10:8'), '10:8');
});

test('filters youth competition names', () => {
  assert.equal(YOUTH_RE.test('Okresni liga dorost'), true);
  assert.equal(YOUTH_RE.test('Krajsky prebor'), false);
});

test('rejects non-success STIS responses without treating them as empty data', () => {
  assert.throws(
    () => requireHtmlPageResponse({ status: () => 203 }, 'https://stis.example/data'),
    /HTTP 203/
  );
  assert.throws(
    () => requireHtmlPageResponse({ status: () => 202 }, 'https://stis.example/data'),
    /HTTP 202/
  );
  assert.doesNotThrow(
    () => requireHtmlPageResponse({ status: () => 200 }, 'https://stis.example/data')
  );
  assert.throws(
    () => requireHtmlPageResponse(null, 'https://stis.example/data'),
    /no response/
  );
});
