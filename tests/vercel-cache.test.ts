import assert from 'node:assert/strict';
import test from 'node:test';
import { createSnapshotEtag, requestMatchesEtag } from '../server/httpCache.ts';

test('identical JSON content produces deterministic SHA-256 ETags',()=>{
  assert.equal(createSnapshotEtag('{"ok":true}'),createSnapshotEtag('{"ok":true}'));
});
test('a changed payload produces a different validator',()=>{
  assert.notEqual(createSnapshotEtag('{"count":1}'),createSnapshotEtag('{"count":2}'));
});
test('conditional requests accept strong, weak and wildcard validators',()=>{
  const etag=createSnapshotEtag('{"ready":true}');
  assert.equal(requestMatchesEtag(etag,etag),true);
  assert.equal(requestMatchesEtag('W/'+etag,etag),true);
  assert.equal(requestMatchesEtag('*',etag),true);
  assert.equal(requestMatchesEtag('"different"',etag),false);
});
test('a missing validator never matches',()=>{
  assert.equal(requestMatchesEtag(undefined,createSnapshotEtag('{}')),false);
});
