// Offline smoke test for the inline script. Run with node tests/playground.cjs.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const page = fs.readFileSync(path.join(__dirname, "../docs/leakguard_playground.html"), "utf8");
const elements = Object.fromEntries([...page.matchAll(/id="([^"]+)"/g)].map(m => [m[1], {}]));
const controls = Array.from({length: 4}, () => ({ setAttribute(k,v){this[k]=v;} }));
const document = {
  getElementById(id){return elements[id];},
  querySelectorAll(){return controls;}
};
elements.gap.value = 2;
elements.radius.value = 10;
const context = vm.createContext({document});
vm.runInContext(page.split("<script>")[1].split("</script>")[0], context);
for (let i=0;i<4;i++) {
  controls[i].onclick();
  const result=context.evaluate(i,2,10);
  console.log(i,result.verdict,result.shared,result.late,result.near,result.train.length);
  assert.equal(result.verdict, i===3?"PASS":"FAIL");
  assert.equal(elements.verdict.textContent,result.verdict);
  assert.equal(elements.tr.textContent+elements.va.textContent+elements.drop.textContent,24);
  assert.equal(result.shared>0,i===0);
  assert.equal(result.late>0,i<2);
  assert.equal(result.near>0,i<3);
  assert.ok(!/NaN|undefined/.test(elements.plot.innerHTML));
}
elements.gap.value=12;
elements.gap.oninput();
assert.equal(elements.verdict.textContent,"EMPTY");
elements.reset.onclick();
assert.equal(elements.verdict.textContent,"FAIL");
assert.equal(context.evaluate(3,2,3).train.length-context.evaluate(3,2,4).train.length,3);
elements.radius.value=0;
elements.radius.oninput();
assert.match(elements.checks.innerHTML,/SKIP/);
