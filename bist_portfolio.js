"use strict";

function portfolioWeights(input) {
 const weights = {};
 for (const line of input.trim().split(/\r?\n/)) {
  const match = line.trim().toUpperCase().match(/^([A-Z0-9]{3,8})\s+(\d+(?:[.,]\d+)?)\s*%?$/);
  if (!match) throw new Error('Her satıra bir hisse kodu ve ağırlık yaz. Örnek: AKBNK 25');
  const [, symbol, percent] = match;
  if (Object.hasOwn(weights, symbol)) throw new Error(`${symbol} iki kez girildi.`);
  const weight = Number(percent.replace(',', '.')) / 100;
  if (weight <= 0 || weight > 1) throw new Error(`${symbol} ağırlığı 0 ile 100 arasında olmalı.`);
  weights[symbol] = weight;
 }
 const total = Object.values(weights).reduce((sum, weight) => sum + weight, 0);
 if (total > 1 + 1e-10) throw new Error('Hisse ağırlıkları toplamı %100’ü aşamaz. Kalan pay nakitte kalır.');
 return weights;
}

function bookValue(book, prices) {
 return book.cash + Object.entries(book.shares).reduce((sum, [symbol, quantity]) => sum + quantity * prices[symbol], 0);
}

function rebalanceBook(book, prices, weights, exposure, costs) {
 const value = bookValue(book, prices);
 const buys = [];
 for (const [symbol, weight] of Object.entries(weights)) {
  const current = book.shares[symbol] * prices[symbol];
  const delta = value * weight * exposure - current;
  if (delta >= 0) {
   buys.push([symbol, delta]);
  } else {
   book.shares[symbol] += delta / prices[symbol];
   book.cash -= delta * costs.sell;
   book.fees -= delta * (1 - costs.sell);
  }
 }
 const total = buys.reduce((sum, [, delta]) => sum + delta, 0) * costs.buy;
 const fraction = total > 0 ? Math.min(1, Math.max(0, book.cash) / total) : 0;
 for (const [symbol, delta] of buys) {
  const paid = fraction * delta;
  book.shares[symbol] += paid / prices[symbol];
  book.cash -= paid * costs.buy;
  book.fees += paid * (costs.buy - 1);
 }
}

function recordClose(book, prices) {
 const value = bookValue(book, prices);
 book.worstDay = Math.min(book.worstDay, value / book.value - 1);
 book.peak = Math.max(book.peak, value);
 book.drawdown = Math.max(book.drawdown, 1 - value / book.peak);
 book.value = value;
}

function simulatePortfolio(market, weights, sessions, lossLimit) {
 const symbols = Object.keys(weights);
 const missing = symbols.filter(symbol => !Object.hasOwn(market.prices, symbol));
 if (missing.length) throw new Error(`Veri kapsamı dışında kalan hisseler: ${missing.join(', ')}`);
 const end = market.dates.length - 1;
 const requestedStart = Math.max(1, end - sessions + 1);
 let start = end + 1;
 for (let i = end; i >= requestedStart; i--) {
  if (market.regimes[i - 1] == null || symbols.some(symbol => market.prices[symbol][i] == null)) break;
  start = i;
 }
 if (end - start + 1 < 2) throw new Error('Seçilen hisseler için son iki ortak seansta eksiksiz fiyat bulunamadı.');

 const { rules } = market;
 const commission = rules.commission_bps / 10000;
 const slippage = rules.slippage_bps / 10000;
 const costs = { buy: (1 + commission) * (1 + slippage), sell: (1 - commission) * (1 - slippage) };
 const makeBook = () => ({
  cash: 1, shares: Object.fromEntries(symbols.map(symbol => [symbol, 0])),
  fees: 0, peak: 1, value: 1, drawdown: 0, worstDay: Infinity,
 });
 const baseline = makeBook();
 const risk = makeBook();
 const regimeExposure = { BULLISH: 1, NEUTRAL: rules.neutral_exposure, BEARISH: rules.bearish_exposure };
 const curve = [{ date: market.dates[start - 1], baseline: 1, risk: 1 }];
 let previousExposure;
 let triggerDate = null;
 let cashDate = null;
 for (let i = start; i <= end; i++) {
  const opening = Object.fromEntries(symbols.map(symbol => [symbol, market.prices[symbol][i][0]]));
  const closing = Object.fromEntries(symbols.map(symbol => [symbol, market.prices[symbol][i][1]]));
  const exposure = triggerDate ? 0 : regimeExposure[market.regimes[i - 1]];
  if (i === start) rebalanceBook(baseline, opening, weights, 1, costs);
  if (exposure !== previousExposure) rebalanceBook(risk, opening, weights, exposure, costs);
  if (triggerDate && cashDate === null) cashDate = market.dates[i];
  previousExposure = exposure;

  recordClose(baseline, closing);
  recordClose(risk, closing);
  if (triggerDate === null && risk.drawdown >= lossLimit) triggerDate = market.dates[i];
  curve.push({ date: market.dates[i], baseline: baseline.value, risk: risk.value });
 }
 return { baseline, risk, curve, triggerDate, cashDate, sessions: end - start + 1 };
}

if (typeof module === 'object' && module.exports) module.exports = { portfolioWeights, simulatePortfolio };

if (typeof document !== 'undefined') {
 const element = id => document.getElementById(id);
 const form = element('portfolioForm');
 const status = element('portfolioStatus');
 const results = element('portfolioResult');
 const storageKey = 'vast-paper-portfolio-v1';
 const percent = value => new Intl.NumberFormat('tr-TR', { style: 'percent', maximumFractionDigits: 2 }).format(value);
 let chart;

 try {
  const saved = JSON.parse(localStorage.getItem(storageKey));
  if (typeof saved?.holdings === 'string') element('portfolioHoldings').value = saved.holdings;
  if ([20, 60, 120, 252].includes(saved?.sessions)) element('portfolioSessions').value = saved.sessions;
  if (Number.isFinite(saved?.limit)) element('portfolioLimit').value = saved.limit;
 } catch { /* The simulator also works with browser storage disabled. */ }

 function renderPortfolio(report, requestedSessions) {
  const tbody = element('portfolioComparison');
  tbody.replaceChildren();
  for (const [label, book] of [['Al ve tut', report.baseline], ['VaST risk kuralları', report.risk]]) {
   const row = tbody.insertRow();
   const header = document.createElement('th');
   header.scope = 'row';
   header.textContent = label;
   row.append(header);
   for (const value of [book.value - 1, book.drawdown, book.worstDay, book.fees, book.cash / book.value]) {
    row.insertCell().textContent = percent(value);
   }
  }
  const end = report.curve.at(-1).date;
  const start = report.curve[1].date;
  const shortened = report.sessions < requestedSessions ? ' · Ortak, kesintisiz veri aralığı' : '';
  status.textContent = `${start} – ${end} · ${report.sessions} seans${shortened}`;
  const stop = element('portfolioStop');
  if (report.cashDate) stop.textContent = `Düşüş eşiğine ${report.triggerDate} kapanışında ulaşıldı. Pozisyonlar ${report.cashDate} açılışında kapatıldı.`;
  else if (report.triggerDate) stop.textContent = `Düşüş eşiğine ${report.triggerDate} kapanışında ulaşıldı. Sonraki açılış henüz veri aralığında yok.`;
  else stop.textContent = 'Bu dönemde düşüş freni tetiklenmedi.';
  results.hidden = false;
  if (typeof Chart === 'undefined') return;
  element('portfolioChartBox').hidden = false;
  if (chart) chart.destroy();
  chart = new Chart(element('portfolioChart'), {
   type: 'line',
   data: {
    labels: report.curve.map(point => point.date),
    datasets: [['Al ve tut', 'baseline', '#a3aef8'], ['VaST risk kuralları', 'risk', '#36e5a1']].map(([label, key, color]) => ({
     label, data: report.curve.map(point => (point[key] - 1) * 100),
     borderColor: color, backgroundColor: color, pointRadius: 0, borderWidth: 2,
    })),
   },
   options: {
    maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
    plugins: { legend: { labels: { color: '#c3cad2' } } },
    scales: { x: { ticks: { color: '#8192a8', maxTicksLimit: 8 } }, y: { ticks: { color: '#8192a8', callback: value => percent(value / 100) } } },
   },
  });
 }

 form.addEventListener('submit', async event => {
  event.preventDefault();
  const button = element('portfolioRun');
  button.disabled = true;
  element('portfolioClear').disabled = true;
  results.hidden = true;
  status.textContent = 'Piyasa verisi yükleniyor…';
  try {
   const holdings = element('portfolioHoldings').value;
   const weights = portfolioWeights(holdings);
   const sessions = Number(element('portfolioSessions').value);
   const limit = Number(element('portfolioLimit').value);
   if (!Number.isFinite(limit) || limit < 1 || limit > 50) throw new Error('Düşüş eşiği %1 ile %50 arasında olmalı.');
   const response = await fetch('/api/portfolio-market', { cache: 'no-store' });
   if (!response.ok) throw new Error('Piyasa verisi alınamadı.');
   const payload = await response.json();
   if (payload.status !== 'ready') throw new Error('Son tarama verisi henüz hazır değil. Biraz sonra yeniden dene.');
   const report = simulatePortfolio(payload.market, weights, sessions, limit / 100);
   renderPortfolio(report, sessions);
   try { localStorage.setItem(storageKey, JSON.stringify({ holdings, sessions, limit })); } catch { /* Inputs still work for this session. */ }
  } catch (error) {
   status.textContent = error.message;
  } finally {
   button.disabled = false;
   element('portfolioClear').disabled = false;
  }
 });

 element('portfolioClear').addEventListener('click', () => {
  try { localStorage.removeItem(storageKey); } catch { /* No saved settings to remove. */ }
  form.reset();
  results.hidden = true;
  status.textContent = '';
 });
}
