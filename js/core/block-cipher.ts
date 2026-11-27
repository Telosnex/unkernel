// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
// Encryption of stored disk records (web/disk.ts IdbStore `key`): each
// record is AES-GCM with a random 96-bit nonce, bound to the store's name
// and the block number (the additional data), so a record cannot be moved
// to another block or another store without failing to decrypt.
//
// Record layout: nonce (12 bytes) | ciphertext | tag (16 bytes); an empty
// record (a block of zeros) is encrypted like any other, so the stored
// records do not show which blocks are zero.
//
// Random nonces: keep a key under 2^32 encryptions (NIST SP 800-38D 8.3),
// about 16 TiB of block writes.

const NONCE = 12;
const TAG = 16;
/** Bytes a record grows by. */
export const BLOCK_CIPHER_OVERHEAD = NONCE + TAG;
const enc = new TextEncoder();

/** WebCrypto refuses views of shared memory: copy those. */
const own = (u: Uint8Array): Uint8Array<ArrayBuffer> =>
	u.buffer instanceof ArrayBuffer ? u as Uint8Array<ArrayBuffer> : u.slice() as Uint8Array<ArrayBuffer>;

/**
 * The key did not decrypt the store (another key, or a damaged record).
 * The message starts with "disk key: ", so it can be told apart after it
 * crossed from a worker as text (a left-out optional disk's reason).
 */
export class DiskKeyError extends Error {
	constructor(message: string) {
		super(`disk key: ${message}`);
		this.name = "DiskKeyError";
	}
}

export class BlockCipher {
	readonly key: CryptoKey;
	readonly context: string;

	/** `key`: AES-GCM (128 or 256), usages encrypt and decrypt; it may be non-extractable. `context`: the store's name. */
	constructor(key: CryptoKey, context: string) {
		if (key.algorithm.name !== "AES-GCM") throw new TypeError(`disk key: ${key.algorithm.name}, need AES-GCM`);
		this.key = key;
		this.context = context;
	}

	#ad(block: number): Uint8Array<ArrayBuffer> {
		return enc.encode(`unkernel-block-v1\0${this.context}\0${block}`);
	}

	async seal(block: number, data: Uint8Array): Promise<Uint8Array> {
		const nonce = crypto.getRandomValues(new Uint8Array(NONCE));
		const ct = new Uint8Array(await crypto.subtle.encrypt({ name: "AES-GCM", iv: nonce, additionalData: this.#ad(block) }, this.key, own(data)));
		const out = new Uint8Array(NONCE + ct.length);
		out.set(nonce);
		out.set(ct, NONCE);
		return out;
	}

	async open(block: number, rec: Uint8Array): Promise<Uint8Array> {
		if (rec.length < BLOCK_CIPHER_OVERHEAD) throw new DiskKeyError(`${this.context}: block ${block}: record of ${rec.length} bytes is not encrypted`);
		try {
			return new Uint8Array(await crypto.subtle.decrypt({ name: "AES-GCM", iv: own(rec).subarray(0, NONCE), additionalData: this.#ad(block) },
				this.key, own(rec).subarray(NONCE)));
		} catch {
			throw new DiskKeyError(`${this.context}: block ${block} does not decrypt with this key`);
		}
	}

	sealAll(puts: Iterable<[number, Uint8Array]>): Promise<Array<[number, Uint8Array]>> {
		return Promise.all(Array.from(puts, async ([b, v]): Promise<[number, Uint8Array]> => [b, await this.seal(b, v)]));
	}

	async openAll(recs: Map<number, Uint8Array>): Promise<Map<number, Uint8Array>> {
		return new Map(await Promise.all(Array.from(recs, async ([b, v]): Promise<[number, Uint8Array]> => [b, await this.open(b, v)])));
	}

	/** The store's key check (meta "cipher"): a sealed constant under block -1. */
	check(): Promise<Uint8Array> {
		return this.seal(-1, enc.encode("unkernel-store-key"));
	}

	/** Throws DiskKeyError unless `rec` is this key's check. */
	async verify(rec: Uint8Array): Promise<void> {
		const v = await this.open(-1, rec).catch(() => null);
		if (!v || new TextDecoder().decode(v) !== "unkernel-store-key") throw new DiskKeyError(`${this.context}: the store was encrypted with another key`);
	}
}
