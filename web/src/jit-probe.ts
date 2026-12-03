// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
// /jit-probe.html: chaining between kwemu's compiled modules (tail calls,
// js/core/jit.ts jitTail()) off against on in this browser. One boot per
// page load, so a boot never shares the engine's heap or compiled code
// with the one before it: the plan and the results so far are in
// localStorage, and the page loads itself again for the next boot. The
// order of the two variants turns round each round. Each boot runs the
// kernel on the page's thread (the override is a global of that thread) on
// one CPU, with the Debian image, and times each row in the guest:
// test/guest/work/work.pl's six Perl kernels (code that stays hot), and
// Perl starting up with a few modules and a loop of short processes (much
// code run a few times).
//
//   ?auto=1          start at once
//   ?rounds=N        boots per variant (default 3)
//   ?runs=N          runs of a row per boot; the first is reported apart (default 4)
//   ?size=N          the rows' size (default 1)
//   ?mem=MiB         guest memory (default 512)
//   ?rows=a,b        rows (default all: k1..k6, ps, sh)
//   ?label=NAME      a name for the report
//   ?post=URL        also POST the JSON report there when done
import workPl from "../../test/guest/work/work.pl?raw";
import { DEFAULT_DISTRO, DISTROS_OFFERED } from "./config.ts";
import { MemoryFs, createKernel, jitFma, jitSimd, jitTail, kernelUrl, loadKernelModule, type KernelHandle } from "./sdk.ts";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const q = new URLSearchParams(location.search);
const KEY = "kw-jit-probe";
const ALL_ROWS = ["k1", "k2", "k3", "k4", "k5", "k6", "ps", "sh"];
const ROW_NAME: Record<string, string> = { k1: "perl 1 sieve", k2: "perl 2 hashes", k3: "perl 3 sort", k4: "perl 4 regex", k5: "perl 5 calls", k6: "perl 6 float", ps: "perl start-up", sh: "shell procs" };
type Variant = "off" | "on";

interface Run { row: string; ms: number; hostMs: number; rc: number; compiled: number; bytes: number; compileMs: number }
interface Boot { variant: Variant; round: number; bootMs: number; tail: boolean; runs: Run[]; jit: Record<string, number>; hidden: boolean }
interface Env { ua: string; label: string; origin: string; secure: boolean; isolated: boolean; threads: number; tailDefault: boolean; simd: boolean; fma: boolean; jspi: boolean }
interface State {
	started: string; rounds: number; runs: number; size: number; mem: number; rows: string[]; post: string;
	steps: { variant: Variant; round: number }[]; next: number; tries: number; boots: Boot[]; env: Env; done: boolean; error?: string;
}

const local = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname) || location.hostname.endsWith(".localhost");
const env: Env = {
	ua: navigator.userAgent, label: q.get("label") ?? "", origin: location.protocol === "https:" ? "https" : local ? "http, localhost" : "plain http, not localhost",
	secure: isSecureContext, isolated: crossOriginIsolated, threads: navigator.hardwareConcurrency || 1,
	tailDefault: jitTail(), simd: jitSimd(), fma: jitFma(),
	jspi: typeof (WebAssembly as { Suspending?: unknown }).Suspending === "function",
};
$("env").textContent = [
	env.ua,
	`origin: ${env.origin}, secure context: ${env.secure}, cross-origin isolated: ${env.isolated}, threads: ${env.threads}`,
	`this browser's defaults: chaining ${env.tailDefault ? "on" : "off"}, SIMD ${env.simd}, fused multiply-add ${env.fma}, JSPI ${env.jspi}`,
].join("\n");
if (!env.secure) $("warn").textContent = "Not a secure context: Safari runs such a page without its JIT, so the numbers would say nothing. Open the page over https.";

const logEl = $("log");
function log(m: string) {
	logEl.textContent += `${m}\n`;
	logEl.scrollTop = logEl.scrollHeight;
	console.log(`[jit-probe] ${m}`);
}
const status = (m: string) => { $("status").textContent = m; };

const load = (): State | null => { try { return JSON.parse(localStorage.getItem(KEY) ?? "null") as State | null; } catch { return null; } };
const save = (s: State) => localStorage.setItem(KEY, JSON.stringify(s));

for (const k of ["rounds", "runs", "size", "mem"]) if (q.has(k)) $<HTMLInputElement>(k).value = q.get(k)!;
$<HTMLInputElement>("rows").value = q.get("rows") ?? ALL_ROWS.join(",");

// --- the report -----------------------------------------------------------------
const median = (a: number[]) => { const s = [...a].sort((x, y) => x - y), n = s.length; return n ? (n % 2 ? s[(n - 1) / 2]! : (s[n / 2 - 1]! + s[n / 2]!) / 2) : NaN; };
const pad = (s: string, n: number) => s.padStart(n);
const pct = (a: number, b: number) => Number.isFinite(a) && Number.isFinite(b) && a > 0 ? `${b >= a ? "+" : ""}${((b / a - 1) * 100).toFixed(1)}%` : "-";

/** Per row: the medians of the first runs and of the later runs of each variant's boots. */
function table(s: State) {
	return s.rows.map((row) => {
		const of = (v: Variant, later: boolean) => s.boots.filter((b) => b.variant === v).flatMap((b) => b.runs.filter((r) => r.row === row && r.rc === 0).filter((_, i) => (i > 0) === later).map((r) => r.ms));
		const range = (a: number[]) => a.length ? `${Math.min(...a)}-${Math.max(...a)}` : "-";
		return { row, offFirst: median(of("off", false)), onFirst: median(of("on", false)), off: median(of("off", true)), on: median(of("on", true)), offRange: range(of("off", true)), onRange: range(of("on", true)) };
	});
}

function reportText(s: State): string {
	const L = [
		`unkernel JIT probe${s.env.label ? ` (${s.env.label})` : ""}, ${s.started}`,
		s.env.ua,
		`origin ${s.env.origin}, isolated ${s.env.isolated}, threads ${s.env.threads}, default chaining ${s.env.tailDefault ? "on" : "off"}, fma ${s.env.fma}, simd ${s.env.simd}`,
		`${s.boots.length} of ${s.steps.length} boots, ${s.runs} runs per row, size ${s.size}, ${s.mem} MiB, kernel on the page's thread, 1 CPU`,
		"",
		"guest ms, medians; later = every run but a boot's first; on against off (negative: chaining is faster)",
		`${"row".padEnd(14)}${pad("off first", 10)}${pad("on first", 10)}${pad("diff", 8)}${pad("off later", 11)}${pad("on later", 10)}${pad("diff", 8)}   ranges later (off | on)`,
	];
	const f = (x: number) => Number.isFinite(x) ? String(Math.round(x)) : "-";
	for (const t of table(s)) L.push(`${(ROW_NAME[t.row] ?? t.row).padEnd(14)}${pad(f(t.offFirst), 10)}${pad(f(t.onFirst), 10)}${pad(pct(t.offFirst, t.onFirst), 8)}${pad(f(t.off), 11)}${pad(f(t.on), 10)}${pad(pct(t.off, t.on), 8)}   ${t.offRange} | ${t.onRange}`);
	L.push("", "boots:");
	for (const b of s.boots) {
		const c = b.runs.reduce((a, r) => ({ n: a.n + r.compiled, kb: a.kb + r.bytes / 1024, ms: a.ms + r.compileMs }), { n: 0, kb: 0, ms: 0 });
		const bad = b.runs.filter((r) => r.rc !== 0).length;
		L.push(`  round ${b.round} ${b.variant.padEnd(3)} (tail calls ${b.tail}): shell after ${Math.round(b.bootMs)} ms; rows compiled ${c.n} modules, ${Math.round(c.kb)} KiB, ${Math.round(c.ms)} ms; failed ${b.jit.failed ?? 0}, refused ${b.jit.refused ?? 0}${bad ? `; ${bad} runs FAILED` : ""}${b.hidden ? "; TAB WAS HIDDEN" : ""}`);
	}
	if (s.error) L.push("", `ERROR: ${s.error}`);
	return L.join("\n");
}

function render(s: State) {
	const el = $("report");
	el.textContent = reportText(s);
	el.classList.remove("dim");
	$<HTMLButtonElement>("copytext").disabled = $<HTMLButtonElement>("copyjson").disabled = false;
}

async function copy(text: string) {
	try {
		await navigator.clipboard.writeText(text);
		status("copied");
	} catch {
		$("log").textContent = text;
		status("clipboard unavailable: the log shows it to copy");
	}
}
$("copytext").onclick = () => { const s = load(); if (s) void copy(reportText(s)); };
$("copyjson").onclick = () => { const s = load(); if (s) void copy(JSON.stringify(s)); };

// --- one boot ---------------------------------------------------------------------
const CMD: Record<string, (n: number) => string> = {
	ps: (n) => `i=0; while [ $i -lt ${3 * n} ]; do i=$((i+1)); perl -MPOSIX -MGetopt::Long -MList::Util -MFile::Temp -MSocket -MIO::Handle -MText::ParseWords -MCwd -e 1 || exit 1; done`,
	sh: (n) => `i=0; while [ $i -lt ${6 * n} ]; do i=$((i+1)); ls -l /usr/bin | grep -c x; sed -n "s/:.*//p" /etc/passwd | sort | uniq | wc -l; find /etc -maxdepth 1 -name "*.conf" | xargs cat | awk "{ n += NF } END { print n }"; basename /a/b/c; dirname /a/b/c; expr 3 + 4; date +%s; head -c 4096 /usr/bin/ls | md5sum; done`,
};
for (const k of [1, 2, 3, 4, 5, 6]) CMD[`k${k}`] = (n) => `perl /t/work.pl ${n} a ${k}`;

async function boot(s: State, step: { variant: Variant; round: number }): Promise<Boot> {
	(globalThis as { KW_JIT_TAIL?: string }).KW_JIT_TAIL = step.variant === "on" ? "1" : "0";
	let hidden = document.hidden;
	const onHide = () => { if (document.hidden) { hidden = true; log("the tab was hidden: this boot's timings may be off"); } };
	document.addEventListener("visibilitychange", onHide);
	const what = `boot ${s.next + 1}/${s.steps.length} (chaining ${step.variant})`;
	status(`${what}: loading the kernel`);
	let vm: KernelHandle | undefined;
	try {
		const kernel = await loadKernelModule(kernelUrl.href, { what: "kernel" });
		const distro = DISTROS_OFFERED.find((d) => d.name === DEFAULT_DISTRO)?.url;
		if (!distro) throw new Error("this page has no distro image");
		status(`${what}: booting`);
		const t0 = performance.now();
		vm = await createKernel({
			kernel, memoryMiB: s.mem, jit: true, distro, vsock: true, worker: false, display: false, sound: false,
			consoleSize: { cols: 80, rows: 24 }, log: (m: string) => console.log(m),
			mounts: { "/t": { fs: new MemoryFs({ "work.pl": workPl }), readOnly: true } },
		});
		await vm.exec("true", [], { timeout: 300000 });
		const bootMs = performance.now() - t0;
		log(`${what}: shell after ${Math.round(bootMs)} ms`);
		const jit = () => ({ ...(vm!.stats().jit as unknown as Record<string, number>) });
		const runs: Run[] = [];
		for (const row of s.rows) {
			for (let i = 1; i <= s.runs; i++) {
				if (load()?.done) throw new Error("stopped");
				status(`${what}: ${ROW_NAME[row] ?? row}, run ${i}/${s.runs}`);
				const a = jit(), h0 = performance.now();
				const r = await vm.exec("sh", ["-c", `s=$(date +%s%N); ( ${CMD[row]!(s.size)} ) >/dev/null 2>/tmp/e; rc=$?; e=$(date +%s%N); echo "RES $(( (e - s) / 1000000 )) $rc"; [ $rc = 0 ] || tail -2 /tmp/e >&2`], { timeout: 600000 });
				const hostMs = performance.now() - h0, b = jit();
				const m = /^RES (\d+) (\d+)$/m.exec(r.stdout);
				if (!m) throw new Error(`${row}: no result: ${r.stdout}${r.stderr}`.slice(0, 300));
				const run: Run = { row, ms: Number(m[1]), hostMs: Math.round(hostMs), rc: Number(m[2]), compiled: b.compiled! - a.compiled!, bytes: b.bytes! - a.bytes!, compileMs: Math.round((b.compileMs! - a.compileMs!) * 10) / 10 };
				if (run.rc) log(`${row}: exit ${run.rc}: ${r.stderr.trim().slice(-200)}`);
				log(`  ${(ROW_NAME[row] ?? row).padEnd(14)} ${String(run.ms).padStart(6)} ms${i === 1 ? ` (first; ${run.compiled} modules)` : ""}`);
				runs.push(run);
			}
		}
		return { variant: step.variant, round: step.round, bootMs, tail: jitTail(), runs, jit: jit(), hidden };
	} finally {
		document.removeEventListener("visibilitychange", onHide);
		await vm?.stop().catch(() => {});
	}
}

// --- the plan -----------------------------------------------------------------------
function finish(s: State, error?: string) {
	s.done = true;
	if (error) s.error = error;
	save(s);
	render(s);
	status(error ? `stopped: ${error}` : "done: press Copy text");
	$<HTMLButtonElement>("run").disabled = false;
	$<HTMLButtonElement>("stop").disabled = true;
	if (s.post) fetch(s.post, { method: "POST", mode: "cors", headers: { "content-type": "text/plain" }, body: JSON.stringify(s) }).then((r) => log(`posted: ${r.status}`), (e) => log(`post failed: ${e}`));
}

async function step(s: State) {
	$<HTMLButtonElement>("run").disabled = true;
	$<HTMLButtonElement>("stop").disabled = false;
	if (s.boots.length) render(s);
	// A load that did not get to the end of its boot (the browser reloaded the tab) is tried once more.
	if (s.tries >= 2) return finish(s, `boot ${s.next + 1} did not finish twice (the browser reloaded the tab: try less memory)`);
	s.tries++;
	save(s);
	// The screen stays on where the browser allows it.
	try { await (navigator as Navigator & { wakeLock?: { request(t: string): Promise<unknown> } }).wakeLock?.request("screen"); } catch {}
	try {
		const b = await boot(s, s.steps[s.next]!);
		const now = load();
		if (now?.done) return finish(now, now.error ?? "stopped");
		s.boots.push(b);
		s.next++;
		s.tries = 0;
		save(s);
	} catch (e) {
		return finish(load()?.done ? load()! : s, e instanceof Error ? e.message : String(e));
	}
	if (s.next >= s.steps.length) return finish(s);
	render(s);
	status("loading the page again for the next boot");
	const u = new URL(location.href);
	u.searchParams.set("resume", "1");
	u.searchParams.delete("auto");
	setTimeout(() => location.replace(u.href), 300);
}

function start() {
	const num = (id: string, lo: number, hi: number) => Math.max(lo, Math.min(hi, Math.round(Number($<HTMLInputElement>(id).value)) || lo));
	const rounds = num("rounds", 1, 6);
	const rows = $<HTMLInputElement>("rows").value.split(",").map((r) => r.trim()).filter((r) => r in CMD);
	const steps: State["steps"] = [];
	for (let r = 1; r <= rounds; r++) for (const v of (r % 2 ? ["off", "on"] : ["on", "off"]) as Variant[]) steps.push({ variant: v, round: r });
	const s: State = {
		started: new Date().toISOString(), rounds, runs: num("runs", 2, 8), size: num("size", 1, 8), mem: num("mem", 128, 4096),
		rows: rows.length ? rows : ALL_ROWS, post: q.get("post") ?? "", steps, next: 0, tries: 0, boots: [], env, done: false,
	};
	logEl.textContent = "";
	void step(s);
}

$("run").onclick = start;
$("stop").onclick = () => {
	const s = load();
	if (s && !s.done) { s.done = true; s.error = "stopped"; save(s); status("stopping after this run"); }
};

const prev = load();
if (prev && !prev.done && q.get("resume") === "1") void step(prev);
else if (q.get("auto") === "1") start();
else if (prev?.boots.length) { render(prev); status(prev.done ? "an earlier result (Run starts a new one)" : "an unfinished earlier run (Run starts a new one)"); }
