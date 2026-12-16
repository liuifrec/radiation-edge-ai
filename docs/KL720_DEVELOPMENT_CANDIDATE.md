# KL720 development candidate on Windows

This checkout includes the four qualified routes, earlier startup and packet work,
the DNAi reconstruction cache and the resident workspace. The registered models and
scientific settings are unchanged. The four qualified routes are NASA R1 v2,
ResNet18 INT16, Spotiflow general and DNAi v3. StarDist V5, V6 and V7 remain rejected. The
[matched results](KL720_SUCCESSIVE_RUNS_20261215.md) describe the measured revisions.
The candidate adds lifecycle checks and has its own delivery checks. No timings are
transferred to the new build.

## Install and operate

From this reviewed checkout in PowerShell, with the configured environments present,
run the following. Setup uses committed HEAD. A candidate cannot install dependencies,
repair the GUI, create a shortcut or activate the permanent launcher.

```powershell
$head = git rev-parse --verify HEAD
$root = 'D:\radiation-edge-ai-data'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\setup_local_npu.ps1 -DataRoot $root -Commit $head -Candidate
if ($LASTEXITCODE) { throw 'Candidate setup failed' }
$folder = Join-Path $root ('candidates\kl720-' + $head.Substring(0,12))
& (Join-Path $folder 'Start Radiation Edge AI.cmd')
```

1. Check **Development candidate** and the short revision in the title. The first
   launch reads current preferences. Candidate changes, including recent results,
   go to a separate revision-specific file. The advanced launcher also saves its
   own settings per candidate. Setup refuses candidate activation for older
   revisions that share these settings. The same external runtimes, registered
   assets and export root are used. Keep other KL720 clients closed, including
   frozen replay tools. Only cooperating research workers honor the device lock.
2. Choose **Research inputs**, a qualified model and **KL720 USB**. Leave **Keep KL720
   loaded** checked. Select the named example or compatible images, check inputs,
   then run. Inspect the measurements and select a row to view its overlay.
3. Submit a different batch. Expect the same session ID, no additional upload and
   new numbered replies. Every image runs again, including a repeat. Each DNAi
   field sends nine windows. The session counter counts batches.
4. Select a recent result and choose **Open selected**. Use **Release KL720**
   before switching to other device software. A model change, deselection, refresh,
   exit, failure during resident execution or Stop retires the session.
   A change to the manifest detected before dispatch is rejected without a
   device submission. The previous session may still be loaded. Check the
   session indicator and release it if needed. An export in progress can
   finish after Stop. There is no automatic replay or CPU fallback.
5. After 32 successful batch submissions, the workspace releases the session, including
   the complete anti-replay history. The next explicit submission loads a fresh
   model. The GUI retains the latest 2,000 log lines. Job logs remain on disk.
   Close the workspace before changing runtimes, sources or registrations.
   Use smaller batches if a long preparation or export hits the 300-second
   worker inactivity timeout.

## Confirming release

Wait for **KL720 released**. The workspace checks the worker's disconnect
acknowledgement, process exit and availability of the device lock. On Windows
this includes the virtual environment launchers and their descendants.
**KL720 shutdown unverified** blocks further device submissions in that workspace.
Keep any completed export, inspect the log, check that no other client is using
the device and reopen the workspace before submitting another job. There is
no automatic retry. A Stop received while the final result is waiting for
display still retires the matching session. If an export was saved before
shutdown failed, check the existing result before considering another run.
The launcher records the shutdown failure independently of the saved files.

Saved one-shot results must start at reply zero. Historical receipts can omit
the starting offset if their headers give the correct sequence. A reused job
must have consistent resident-session evidence. This checks individual exports
and does not establish that all earlier jobs are present.

## What was verified on December 15

The permanent installation stayed at `98b66fa75165c97bb325bbefd2a3ab90d2f857ed`.
The [timed KL720 comparison](KL720_SUCCESSIVE_RUNS_20261215.md) used earlier revisions.

| Revision | Delivery evidence |
| --- | --- |
| Staged physical build `ad404db6aaf7923104db7fe550f893f3ae2021b4` | All four routes passed offline preflight against the registered NEFs and 12 archived tensors. The staged workspace received 41 fresh physical replies across two uploads. |
| Reviewed candidate `12dcda60d1480d9792c13a8fb6756a16faca297f` | Only the Tk polling timer teardown changed. The launcher, saved settings, two open/close cycles and reopening three results and overlays passed. No repeat inference was needed for this GUI fix. |

Spotiflow processed two different crops followed by 30 repeats of the first.
Its single upload produced verified replies 0–31. After submission 32 the session
retired automatically. Submission 33 in the same workspace loaded DNAi v3 and
verified all nine windows of one field, followed by manual release. All 41
replies matched the saved scientific references. The same-model restart after
retirement has [offline coverage](../tests/test_research_resident.py) using a
reduced test limit.

## Review and rollback

For offline arithmetic, extract the separate local review ZIP and run
`python -B verify.py` in its root. The package includes summary tables and hashes.
The local review ZIP and supporting workstation artifacts stay outside Git. For physical
reproduction use the original, byte-verified measurement checkout named in
the linked report. The delivery checkout differs from the timed source.

Promotion is a separate operator decision. Close both apps. Confirm the full hash
against this candidate's `active-workspace.json` and keep the existing permanent
receipt and release for rollback. From the reviewed checkout rerun the above setup
command with the same full hash and data root, omitting `-Candidate`. Confirm the
permanent receipt and shortcut target, then check discovery and run a named example.
To revert, repeat permanent setup with the previous full commit. Each install uses
the permanent preferences independently of the candidate.

For removal, close the candidate and confirm the full commit, source and
`development_candidate` flag in its receipt. In Explorer move only its
`candidates\kl720-<12 hex>` directory to the Recycle Bin and, optionally, its
`config\research_workspace-<40 hex>.json` and `config\desktop-<40 hex>.json`
files for that revision if present. Preserve exports, evidence,
models, environments and the entire `research-software` directory.
