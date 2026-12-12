const assert = require('node:assert/strict');
const test = require('node:test');
const { portfolioWeights, simulatePortfolio } = require('./bist_portfolio');

function market(bars, regimes = bars.map(() => 'BULLISH'), costBps = 0) {
 return {
  dates: bars.map((_, i) => `2026-01-0${i + 1}`),
  regimes,
  prices: { ABC: bars },
  rules: { commission_bps: costBps, slippage_bps: costBps, neutral_exposure: .75, bearish_exposure: .50 },
 };
}

test('parses Turkish decimal weights and validates duplicates and cash share', () => {
 assert.deepEqual(portfolioWeights('abc 40,5\nxyz 25%'), { ABC: .405, XYZ: .25 });
 assert.throws(() => portfolioWeights('ABC 50\nABC 20'), /iki kez/);
 assert.throws(() => portfolioWeights('ABC 80\nXYZ 25'), /aşamaz/);
});

test('uses the preceding regime and closes after the stop signal at the next opening', () => {
 const data = market([[100, 100], [100, 80], [70, 70], [70, 100]], ['BEARISH', 'BULLISH', 'BULLISH', 'BULLISH']);
 const outcome = simulatePortfolio(data, { ABC: 1 }, 3, .05);
 assert.equal(outcome.triggerDate, '2026-01-02');
 assert.equal(outcome.cashDate, '2026-01-03');
 assert.equal(outcome.curve[1].risk, .9);
 assert.equal(outcome.risk.shares.ABC, 0);
 assert.ok(Math.abs(outcome.risk.value - .85) < 1e-12);
 assert.ok(Math.abs(outcome.risk.drawdown - .15) < 1e-12);
 assert.equal(outcome.baseline.value, 1);
});

test('applies entry costs to both portfolios and excludes breaks in price history', () => {
 const data = market([[100, 100], [100, 100], null, [100, 100], [100, 100]], undefined, 10);
 const outcome = simulatePortfolio(data, { ABC: 1 }, 4, .05);
 assert.equal(outcome.sessions, 2);
 assert.ok(outcome.risk.fees > 0);
 assert.ok(Math.abs(outcome.risk.value - (1 / 1.001 ** 2)) < 1e-12);
 assert.equal(outcome.risk.value, outcome.baseline.value);
 assert.throws(() => simulatePortfolio(data, { ZZZ: 1 }, 4, .05), /kapsamı/);
});
