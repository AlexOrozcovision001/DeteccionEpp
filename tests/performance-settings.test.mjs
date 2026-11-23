import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const app = readFileSync(new URL('../js/app.js', import.meta.url), 'utf8');
const migration = app.slice(
  app.indexOf('function migrateUncappedPerformance()'),
  app.indexOf('function applyDeviceProfile()')
);

function migrate(config) {
  const storage = new Map([['config', config]]);
  const selector = { value: '1500' };
  const context = {
    CONFIG_KEY: 'config',
    state: { inferenceMinIntervalMs: 1500 },
    localStorage: {
      getItem: key => storage.get(key) ?? null,
      setItem: (key, value) => storage.set(key, value)
    },
    $: () => selector
  };
  vm.createContext(context);
  vm.runInContext(migration + '\nmigrateUncappedPerformance();', context);
  return { context, storage, selector };
}

test('la actualización elimina el intervalo antiguo y conserva los ajustes de la estación', () => {
  const { context, storage, selector } = migrate(JSON.stringify({
    inferenceMinIntervalMs: 1500, cameraId: 'camera', required: [1, 2]
  }));
  assert.equal(context.state.inferenceMinIntervalMs, 0);
  assert.equal(selector.value, '0');
  assert.equal(storage.get('eppInferenceMinIntervalMs'), '0');
  assert.deepEqual(JSON.parse(storage.get('config')), {
    inferenceMinIntervalMs: 0, cameraId: 'camera', required: [1, 2]
  });
});

test('una elección manual posterior a la actualización se conserva', () => {
  const { context, storage, selector } = migrate(null);
  context.state.inferenceMinIntervalMs = 500;
  selector.value = '500';
  storage.set('eppInferenceMinIntervalMs', '500');
  vm.runInContext('migrateUncappedPerformance();', context);
  assert.equal(context.state.inferenceMinIntervalMs, 500);
  assert.equal(selector.value, '500');
  assert.equal(storage.get('eppInferenceMinIntervalMs'), '500');
});

test('una configuración antigua corrupta permite activar máxima velocidad', () => {
  const { context, storage } = migrate('{invalid');
  assert.equal(context.state.inferenceMinIntervalMs, 0);
  assert.equal(storage.get('eppUncappedPerformance'), '1');
});
