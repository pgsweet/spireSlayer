const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

const source = readFileSync(require.resolve("../src/web/benchmark.js"), "utf8");
const progress = vm.runInNewContext(source + "\ntrialProgress", { document: { addEventListener() {} } });

test("two-room outcomes use progress, never enemy points or remaining HP", () => {
  assert.equal(progress(null), null);
  assert.equal(progress({ first_won: false, second_won: null, enemy_points: 3 }), 0);
  const second = progress({ first_won: true, second_won: false });
  const won = progress({ first_won: true, second_won: true });
  assert.ok(0 < second && second < won && won < 100);
  assert.equal(progress({ first_won: true, second_won: true, hp: [80, 80], enemy_points: 4 }), won);
});

test("Act 1 progress increases by rooms cleared, with the endpoint reserved for the boss result", () => {
  const death = (row) => progress({ outcome: "death", route: Array.from({ length: row }, (_, i) => ({ row: i + 1 })) });
  assert.equal(death(1), 0);
  assert.equal(death(3), progress({ first_won: true, second_won: true }));
  for (let i = 2; i <= 16; i++) assert.ok(death(i) > death(i - 1));
  assert.ok(death(16) < 100);
  assert.equal(progress({ outcome: "boss_clear" }), 100);
  assert.equal(progress({ outcome: "death", route: [] }), null);
  assert.equal(progress({ outcome: "timeout" }), null);
});
