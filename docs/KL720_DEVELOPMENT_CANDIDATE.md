# KL720 development candidate on Windows

This checkout includes the four qualified routes, earlier startup and packet work,
the DNAi reconstruction cache and the resident workspace. The registered models and
scientific settings are unchanged. StarDist remains unqualified. The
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
   go to a separate revision-specific file. The same external runtimes, registered
   assets and export root are used. Keep other KL720 clients closed, including
   frozen replay tools. Only cooperating research workers honor the device lock.
2. Choose **Research inputs**, a qualified model and **KL720**. Leave **Keep KL720
   loaded** checked. Select the named example or compatible images, check inputs,
   then run. Inspect the measurements and select a row to view its overlay.
3. Submit a different batch. Expect the same session ID, no additional upload and
   new numbered replies. Every image runs again, including a repeat. Each DNAi
   field sends nine windows. The session counter counts batches.
4. Select a recent result and choose **Open selected**. Use **Release KL720**
   before switching to other device software. A model change, deselection, refresh,
   exit, failed job or Stop retires the session. An export already in progress can
   finish after Stop. There is no automatic replay or CPU fallback.
5. After 32 successful submissions, the workspace releases the session, including
   the complete anti-replay history. The next explicit submission loads a fresh
   model. The GUI retains the latest 2,000 log lines. Job logs remain on disk.
   Close the workspace before changing runtimes, sources or registrations.
   Use smaller batches if a long preparation or export hits the 300-second
   worker inactivity timeout.

## Review and rollback

Use the supplied ZIP's README and verifier for offline arithmetic. For physical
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
`config\research_workspace-<40 hex>.json` file. Preserve exports, evidence,
models, environments and the entire `research-software` directory.
