const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '../..');
const js = fs.readFileSync(path.join(root, 'operations/static/app.js'), 'utf8');
const html = fs.readFileSync(path.join(root, 'operations/static/index.html'), 'utf8');
test('untrusted content has no HTML execution sink or credential persistence', () => {
  assert.doesNotMatch(js, /\.innerHTML|insertAdjacentHTML|document\.write|eval\(|localStorage|sessionStorage/);
  assert.match(js, /textContent/);
  assert.match(js, /X-Ops-UI/);
});
test('UI references real elements and six panels', () => {
  for (const match of js.matchAll(/\$\('([^']+)'\)/g))
    assert.ok(html.includes('id="' + match[1] + '"'), match[1]);
  for (const panel of ['chat','knowledge','approvals','feedback','audit','settings'])
    assert.ok(html.includes('id="panel-' + panel + '"'));
});
