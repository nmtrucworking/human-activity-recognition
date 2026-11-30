const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, '..', 'web', 'har-de-hieu.inline.html'), 'utf8');
function helper(name) {
  const match = html.match(new RegExp(`    function ${name}\\([^]*?\\n    \\}`));
  assert.ok(match, `Missing ${name}`);
  return match[0];
}
const context = vm.createContext({});
vm.runInContext(`${helper('boundedIndex')}\n${helper('frameForTimestamp')}`, context);
const { boundedIndex, frameForTimestamp } = context;
const data = JSON.parse(html.match(/<script type="application\/json" id="har3-data">([^]*?)<\/script>/)[1]);

test('first animation callback cannot select the -1 row (reported TypeError)', () => {
  const frame = frameForTimestamp(999.9, 1000, 0, 128);
  assert.equal(frame, 0);
  const reading = data.configs['signal-2-total_acc'].rows[frame];
  assert.equal(reading[1], data.configs['signal-2-total_acc'].rows[0][1]);
  assert.ok(!html.includes('startTime=performance.now()'));
  assert.ok(html.includes('if (state.startTime === null) state.startTime = now;'));
});

test('playback supports resume and clamps a delayed callback to the last measurement', () => {
  assert.equal(frameForTimestamp(5000, 5000, 64, 128), 64);
  assert.equal(frameForTimestamp(5020, 5000, 64, 128), 65);
  assert.equal(frameForTimestamp(6000, 5000, 120, 128), 127);
  assert.equal(frameForTimestamp(6000, 5000, 0, 17), 16);
});

test('invalid indices never produce an undefined measurement in any actual window', () => {
  for (let sample = 0; sample < data.samples.length; sample++) {
    for (const sensor of ['total_acc', 'body_gyro']) {
      const rows = data.configs[`signal-${sample}-${sensor}`].rows;
      for (const value of [-Infinity, -10, -0.1, 0, 63.8, 127, 128, 999, NaN, Infinity, undefined]) {
        const index = boundedIndex(value, rows.length, rows.length - 1);
        assert.ok(Number.isInteger(index) && index >= 0 && index < rows.length);
        assert.equal(rows[index].length, 4);
        assert.ok(rows[index].every(Number.isFinite));
      }
    }
  }
});

test('nonfinite clocks remain safe and an empty dataset fails explicitly', () => {
  assert.equal(frameForTimestamp(NaN, 1000, 0, 128), 0);
  assert.equal(frameForTimestamp(1000, NaN, 0, 128), 0);
  assert.throws(() => boundedIndex(0, 0), { name: 'RangeError' });
});
