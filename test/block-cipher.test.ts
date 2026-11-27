// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
// core/block-cipher.ts: records round-trip, are bound to their block and
// store, and a wrong key is refused.
import test from "node:test";
import assert from "node:assert/strict";
import { BLOCK_CIPHER_OVERHEAD, BlockCipher, DiskKeyError } from "../js/core/block-cipher.ts";

const newKey = (extractable = false) => crypto.subtle.generateKey({ name: "AES-GCM", length: 256 }, extractable, ["encrypt", "decrypt"]);
const block = (v: number) => new Uint8Array(4096).fill(v);

test("a record round-trips, and grows by the overhead", async () => {
	const c = new BlockCipher(await newKey(), "kwdisk:t");
	const rec = await c.seal(7, block(3));
	assert.equal(rec.length, 4096 + BLOCK_CIPHER_OVERHEAD);
	assert.deepEqual(await c.open(7, rec), block(3));
});

test("an empty record (a zero block) round-trips and is not empty", async () => {
	const c = new BlockCipher(await newKey(), "kwdisk:t");
	const rec = await c.seal(1, new Uint8Array(0));
	assert.equal(rec.length, BLOCK_CIPHER_OVERHEAD);
	assert.equal((await c.open(1, rec)).length, 0);
});

test("the same data seals differently each time", async () => {
	const c = new BlockCipher(await newKey(), "kwdisk:t");
	assert.notDeepEqual(await c.seal(1, block(1)), await c.seal(1, block(1)));
});

test("a record moved to another block, or another store, does not open", async () => {
	const key = await newKey();
	const a = new BlockCipher(key, "kwdisk:a"), b = new BlockCipher(key, "kwdisk:b");
	const rec = await a.seal(5, block(9));
	await assert.rejects(a.open(6, rec), DiskKeyError);
	await assert.rejects(b.open(5, rec), DiskKeyError);
});

test("a changed byte, a short record, and another key are refused", async () => {
	const c = new BlockCipher(await newKey(), "kwdisk:t");
	const rec = await c.seal(2, block(4));
	const bad = rec.slice();
	bad[100]! ^= 1;
	await assert.rejects(c.open(2, bad), DiskKeyError);
	await assert.rejects(c.open(2, block(4).subarray(0, 10)), DiskKeyError);
	const other = new BlockCipher(await newKey(), "kwdisk:t");
	await assert.rejects(other.open(2, rec), DiskKeyError);
	await assert.rejects(other.verify(await c.check()), DiskKeyError);
	await c.verify(await c.check());
});

test("a view of shared memory is sealed (copied first)", async () => {
	const c = new BlockCipher(await newKey(), "kwdisk:t");
	const shared = new Uint8Array(new SharedArrayBuffer(4096)).fill(6);
	assert.deepEqual(await c.open(0, await c.seal(0, shared)), block(6));
});

test("a key that is not AES-GCM is refused", async () => {
	const hmac = await crypto.subtle.generateKey({ name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
	assert.throws(() => new BlockCipher(hmac, "kwdisk:t"), TypeError);
});

test("sealAll and openAll keep block numbers", async () => {
	const c = new BlockCipher(await newKey(), "kwdisk:t");
	const sealed = await c.sealAll([[1, block(1)], [9, block(9)]]);
	const opened = await c.openAll(new Map(sealed));
	assert.deepEqual([...opened.keys()], [1, 9]);
	assert.deepEqual(opened.get(9), block(9));
});
