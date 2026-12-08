// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
// opencode: the open source coding agent's terminal interface, its native
// linux-arm64 build (musl on Alpine, glibc on Debian). Every distro image has
// the kw layer's shim /usr/lib/kw/bin/opencode, which installs the newest
// release into ~/.opencode/bin on its first call (symlinked from
// ~/.local/bin) and runs it (.agents/kernel/guest.md, Shims). The first call
// downloads about 130 MB and unpacks it to about 260 MB, so it needs the data
// disk (or 1 GiB of memory); the shim says so when there is too little space.
// The musl build links libstdc++, which Alpine's image lacks: the app
// installs it first.
//
// It runs with --standalone: by default the interface connects to a
// background service it spawns (`opencode serve --service`, detached) and
// gives up when that has not answered within 120 s, which is too short for
// its first start here; a standalone server is the interface's own child,
// waited for without a time limit, and ends with it. The two take about
// 700 MB of memory (Debian, 2026-12-08).
import type { TerminalApp } from "../types.ts";

export default {
	id: "opencode",
	title: "opencode",
	desc: "The opencode coding agent, installed into ~/.opencode/bin on first use",
	// The OpenCode logo, from Simple Icons (CC0 1.0), slug opencode.
	icon: { svg: '<path d="M22 24H2V0h20zM17 4.8H7v14.4h10z"/>', viewBox: "-3 -3 30 30" },
	colors: ["#4b4646", "#131010"],
	needs: { net: true },
	// The shim is on both distros; the musl build needs libstdc++.
	packages: { alpine: ["libstdc++"], debian: [] },
	terminal: "window",
	commands: [
		"echo 'The first run installs opencode into ~/.opencode/bin (about 130 MB to download, 260 MB on disk); it takes minutes to start'",
		"opencode --standalone",
	],
} satisfies TerminalApp;
