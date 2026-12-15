# Set up the local Windows application

The setup command gives the research workspace a permanent launcher outside the development checkout. It pins a committed source revision, prepares or reuses the lightweight GUI environment, and creates a desktop shortcut. The four physical inference routes continue to use the workstation's existing model files, scientific interpreters and Kneron PLUS runtime.

To stage a side-by-side development build with a separate launcher and preferences, use the [candidate setup instructions](KL720_DEVELOPMENT_CANDIDATE.md). The default setup below selects the permanent application.

## On the configured research workstation

To try the current checkout on an already configured workstation, double-click `Start-KL720-Workspace.cmd` in the repository root. This uses the local scientific environments and does not replace the permanent launcher. To inspect discovery without starting the GUI, run `.\Start-KL720-Workspace.cmd -Discover`.

Some dataset tools set `RADEDGE_DATA_ROOT` to the `data` subfolder. The checkout launcher recognizes its parent when that parent contains the managed workspace Python and models, and the subfolder contains neither models nor environments. An explicit `-DataRoot` takes precedence. The launcher leaves the workstation environment unchanged.

For a permanent installation, run setup from a checkout containing the committed revision you want to use.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\setup_local_npu.ps1 -DataRoot D:\radiation-edge-ai-data -Launch
```

Alternatively, double-click `Setup-Radiation-Edge-AI.cmd` in that checkout. The default data root is `D:\radiation-edge-ai-data`, or `RADEDGE_DATA_ROOT` when set. Use the explicit command to choose another data root.

Setup prints the selected commit. By default it uses the checkout's committed `HEAD`; uncommitted source edits are not part of the installed application. It does not fetch or switch Git branches. Select the reviewed source revision before running setup, or pass its full 40-character identity with `-Commit` after fetching it.

After setup, use the **Radiation Edge AI** desktop shortcut or `Start Radiation Edge AI.cmd` in the release root. The default release root is `D:\radiation-edge-ai-data\research-software`. You can close the terminal, change development branches or remove an unneeded development worktree without changing the staged application.

| Location under the data root | Purpose |
| --- | --- |
| `research-software\<commit>\source` | Source for a specific installed revision |
| `research-software\<commit>\release.json` | Revision and source-archive identity |
| `research-software\Start Radiation Edge AI.cmd` | Everyday launcher for the selected installed revision |
| `envs\research-workspace` | Managed GUI environment with NumPy, Pillow and Tk |
| `config\research_workspace.json` | Saved pipeline choices, runtime paths and recent-result locations |
| `research_runs` | New measurements, overlays and execution receipts |
| `desktop_jobs` | Commands, process logs and launch receipts |

`-ReleaseRoot` can put the installed source and launcher elsewhere. It does not move model files, inputs or results.

## Everyday use

1. Open the shortcut and connect the registered KL720. Use **Refresh discovery** if you connect the device after opening the application.
2. Choose a **Pipeline**, **Research inputs**, and **KL720 USB**. The app remembers each pipeline's input and backend for the next session. Restoring a selection does not run it.
3. Select a compatible input or choose **Use KL720 example**. Optionally select **Check KL720 inputs**, then choose **Run on KL720**. The app shows the selected pipeline and fresh result directory before execution. [Input requirements and examples](RESEARCH_ACQUISITIONS.md#run-a-registered-example-through-the-application)
4. Open **Measurements** to inspect the table and overlays. Choose a case in the table or the case selector. **Show export files** opens the saved files. **Recent results → Open selected** reopens a previous result without another inference.

To point to existing runtimes, open **Settings**. Browse to the relevant `python.exe`, then select **Save and refresh**. Empty fields use the normal discovery locations. Explicit `RADEDGE_*_PYTHON` environment variables override saved settings and are shown in the application. A missing explicitly selected interpreter remains an error; the application does not replace a requested KL720 run with CPU inference.

The data folder is displayed in Settings and can be opened there. To use a different data root, rerun setup with that root; its preferences and outputs are separate. Viewing a recent result uses the existing viewer and does not repeat its original physical run.

## Updates and returning to a previous revision

Run setup from the next reviewed committed checkout, using the same data root. It creates a new version directory and selects it in the everyday launcher. Previous versions remain available.

Repeating setup for the same revision verifies its source archive and expected extracted files, then reuses the existing release. A changed or incomplete release is reported rather than overwritten. Keep it for investigation and choose another release root if necessary.

To return to an earlier locally available revision, pass its full Git commit:

```powershell
.\scripts\windows\setup_local_npu.ps1 -DataRoot D:\radiation-edge-ai-data -Commit <full-40-character-commit>
```

Replace the placeholder with the actual commit. A healthy managed GUI environment is reused. `-Repair` explicitly reinstalls the GUI package and dependencies if repair is needed; it does not repair or reinstall the scientific or PLUS environments.

## First setup and offline installation

Creating a new GUI environment requires Git and a Windows Python 3.9 or newer with Tcl/Tk. Setup looks for the Windows Python launcher and a suitable `python` executable. `-Python C:\path\to\python.exe` selects a particular installation. It rejects an existing unmanaged directory at the GUI-environment location.

Without a wheelhouse, creating or repairing the GUI environment uses the configured Python package index. For offline installation:

```powershell
.\scripts\windows\setup_local_npu.ps1 -DataRoot D:\radiation-edge-ai-data -Python C:\path\to\python.exe -Wheelhouse D:\wheelhouse
```

The wheelhouse must contain compatible GUI dependencies and package build dependencies, including Hatchling and its dependencies. A healthy existing GUI environment can be reused without downloading packages. The normal application launcher does not install packages, download models or start Docker.

On a new computer, restore the qualified external model artifacts and configure the corresponding scientific and PLUS environments separately. The application lists missing prerequisites. Compiled NEFs, proprietary SDKs and scientific image collections are not included in the source installer. [Artifact acquisition and recovery](RELEASE_CANDIDATE.md#acquire-or-restore-the-inputs)

## Troubleshooting

| Message or symptom | Next action |
| --- | --- |
| Python with Tk was not found | Supply `-Python` pointing to an installed Windows Python with Tcl/Tk |
| A saved runtime path is missing | Select the existing interpreter in Settings, or clear that field to return to discovery |
| An environment-variable override is active | Correct that variable or clear it before relaunching if you want to use the saved setting |
| Required model or reference file is missing | Restore the named artifact at its registered location under the data root; installing Python packages does not supply model binaries |
| KL720 is unavailable | Connect the device and choose Refresh discovery; inspect Runtime and log if enumeration fails |
| An installed source file was changed | Preserve the existing release; stage into a new release root and investigate the changed file |
| GUI dependency installation failed | Keep the package-manager error, correct the dependency or wheelhouse problem, and rerun setup |
| A recent result was moved or deleted | Use Open result folder to select its current location; the missing entry does not trigger a new run |

Use `-NoShortcut` to skip desktop-shortcut creation, or `-ShortcutDirectory` to place it in another directory. Setup without `-Launch` prepares the application and prints the launcher location without opening it.

These setup and usability changes preserve the model and input contracts. Their software tests do not add a new physical qualification or an independent biological accuracy result.
