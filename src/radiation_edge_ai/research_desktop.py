"""Windows research workspace for frozen references and supported research inputs."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import queue
import threading
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .desktop_runtime import outside_repository, sha256
from .hardware.deployment_catalogue import NASA, RESEARCH_EXAMPLES, SPOT, catalogue
from .research_examples import example_path, prepare_example
from .research_resident import MAX_SUBMISSIONS, WorkspaceSession
from .research_session_proof import read_json
from .research_kl720_review import compare_example, completed_transport, preflight_summary
from .research_preferences import (
    candidate_revision, checked_runtime_paths, load_preferences, preferences_path, remember_result,
    remember_selection, save_preferences,
)
from .research_workflow import (
    ARCHIVE, FROZEN, INPUT_SCOPE, MODELS, NPU, ONNX, PREFLIGHT, RESEARCH, TORCH, choices,
    discover, job_result_directory, make_job, research_usb_issues, run_workflow, source_checkout,
)


class Workspace:
    def __init__(self, root, data_root):
        import tkinter as tk
        from tkinter import ttk
        self.root, self.data = root, Path(data_root).expanduser().resolve()
        self.repo = source_checkout()
        outside_repository(self.data, self.repo)
        self.preferences, preference_warning = load_preferences(self.data)
        self.events = queue.Queue()
        self.busy = self.scanning = False
        self.inventory = self.result_dir = self.cancel_path = self.launcher = None
        self._submission = self._stop_requested = None
        self.figures = {}
        self.session = WorkspaceSession()
        self._close_warning = None
        self.keep_loaded = tk.BooleanVar(value=True)
        self.session_text = tk.StringVar(value="KL720 released")
        revision = candidate_revision()
        label = f"Development candidate {revision[:12]} | " if revision else ""
        root.title(f"Radiation Edge AI | {label}Research workspace")
        root.geometry("1120x770")
        root.minsize(850, 620)
        self.model_ids = {value[0]: key for key, value in MODELS.items()}
        initial_model = self.preferences["last_model"]
        if initial_model not in MODELS:
            initial_model = NASA
        self._selection_model = initial_model
        self.model = tk.StringVar(value=MODELS[initial_model][0])
        self.mode = tk.StringVar(value=RESEARCH)
        self.backend = tk.StringVar(value=NPU)
        self.source = tk.StringVar()
        self.restore_selection(initial_model)
        self.status = tk.StringVar(value="Discovering local runtimes, model files and USB devices…")
        self.scope = tk.StringVar()
        self.device = tk.StringVar()
        self.progress = tk.DoubleVar()
        self.case = tk.StringVar()
        self.recent = tk.StringVar()
        shell = ttk.Frame(root, padding=15)
        shell.pack(fill="both", expand=True)
        bar = ttk.Frame(shell)
        bar.pack(fill="x", pady=(0, 9))
        ttk.Label(bar, text="Radiation Edge AI", font=("Segoe UI", 18, "bold")).pack(side="left")
        self.refresh = ttk.Button(bar, text="Refresh discovery", command=self.scan)
        self.refresh.pack(side="right")
        ttk.Label(bar, textvariable=self.device).pack(side="right", padx=12)
        self.book = ttk.Notebook(shell)
        self.book.pack(fill="both", expand=True)
        run = ttk.Frame(self.book, padding=12)
        results = ttk.Frame(self.book, padding=12)
        system = ttk.Frame(self.book, padding=10)
        settings = ttk.Frame(self.book, padding=12)
        self.book.add(run, text="Run assay")
        self.book.add(results, text="Measurements")
        self.book.add(system, text="Runtime and log")
        self.book.add(settings, text="Settings")
        self.results_tab = results
        run.columnconfigure(1, weight=1)
        self.selectors = []
        for row, (label, var, values) in enumerate((
            ("Pipeline", self.model, list(self.model_ids)), ("Inputs", self.mode, (FROZEN, RESEARCH)),
            ("Backend", self.backend, ()))):
            ttk.Label(run, text=label).grid(row=row, column=0, sticky="w", pady=6)
            box = ttk.Combobox(run, textvariable=var, values=values, state="readonly")
            box.grid(row=row, column=1, sticky="ew", padx=8)
            box.bind("<<ComboboxSelected>>", self.selected)
            self.selectors.append(box)
        ttk.Label(run, textvariable=self.scope, wraplength=760, justify="left").grid(
            row=3, column=0, columnspan=2, pady=12, sticky="w")
        ttk.Label(run, text="Research input").grid(row=4, column=0, sticky="w")
        inputs = ttk.Frame(run)
        inputs.grid(row=4, column=1, sticky="ew", padx=8)
        inputs.columnconfigure(1, weight=1)
        self.example = tk.StringVar()
        self.example_box = ttk.Combobox(inputs, textvariable=self.example, state="readonly", width=47)
        self.example_box.grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.example_box.bind("<<ComboboxSelected>>", self.choose_example)
        self.input_box = ttk.Entry(inputs, textvariable=self.source)
        self.input_box.grid(row=0, column=1, sticky="ew")
        self.input_box.bind("<FocusOut>", lambda _: self.remember_current())
        self.source.trace_add("write", lambda *_: self.sync_example())
        actions = ttk.Frame(run)
        actions.grid(row=5, column=1, sticky="w", pady=6)
        self.input_buttons = []
        for label, action in (("Image or manifest…", self.pick_file), ("Folder…", self.pick_folder),
                              ("Select channels…", self.build_acquisition), ("Preview input", self.preview_input)):
            button = ttk.Button(actions, text=label, command=action)
            button.pack(side="left", padx=3)
            self.input_buttons.append(button)
        controls = ttk.Frame(run)
        controls.grid(row=6, column=0, columnspan=2, sticky="w", pady=15)
        self.demo = ttk.Button(controls, text="Use KL720 example", command=self.use_kl720_example)
        self.check = ttk.Button(controls, text="Check KL720 inputs", command=lambda: self.submit(preflight=True))
        self.start = ttk.Button(controls, text="Run", command=self.submit)
        self.resume = ttk.Button(controls, text="Resume CPU batch…", command=self.resume_batch)
        self.cancel = ttk.Button(controls, text="Stop after current image", command=self.stop, state="disabled")
        for b in (self.demo, self.check, self.start, self.resume, self.cancel):
            b.pack(side="left", padx=3)
        ttk.Progressbar(run, variable=self.progress, maximum=100).grid(
            row=7, column=0, columnspan=2, sticky="ew", pady=5)
        self.scope_info = ttk.Label(run, wraplength=800, justify="left")
        self.scope_info.grid(row=8, column=0, columnspan=2, sticky="w", pady=12)
        resident = ttk.Frame(run)
        resident.grid(row=9, column=0, columnspan=2, sticky="w")
        self.keep = ttk.Checkbutton(resident, text="Keep KL720 loaded", variable=self.keep_loaded,
                                    command=self.selected)
        self.keep.pack(side="left")
        self.release = ttk.Button(resident, text="Release KL720", command=self.release_session)
        self.release.pack(side="left", padx=8)
        ttk.Label(resident, textvariable=self.session_text).pack(side="left")
        toolbar = ttk.Frame(results)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Open result folder…", command=self.pick_result).pack(side="left")
        ttk.Button(toolbar, text="Compare two runs…", command=self.compare_results).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Show export files", command=self.open_files).pack(side="left", padx=6)
        self.case_box = ttk.Combobox(toolbar, textvariable=self.case, state="readonly", width=32)
        self.case_box.pack(side="right")
        self.case_box.bind("<<ComboboxSelected>>", lambda _: self.show_overlay())
        recent_bar = ttk.Frame(results)
        recent_bar.pack(fill="x", pady=(6, 0))
        ttk.Label(recent_bar, text="Recent results").pack(side="left")
        self.recent_box = ttk.Combobox(recent_bar, textvariable=self.recent, state="readonly")
        self.recent_box.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(recent_bar, text="Open selected", command=self.open_recent).pack(side="left")
        self.verify_session = ttk.Button(recent_bar, text="Verify session", command=self.audit_session)
        self.verify_session.pack(side="left", padx=(6, 0))
        self.update_recents()
        self.timing = ttk.Label(results, wraplength=950, justify="left")
        self.timing.pack(fill="x", pady=3)
        pane = ttk.Panedwindow(results, orient="vertical")
        pane.pack(fill="both", expand=True, pady=6)
        grid = ttk.Frame(pane)
        self.table = ttk.Treeview(grid, show="headings", height=6)
        scroll_x = ttk.Scrollbar(grid, orient="horizontal", command=self.table.xview)
        scroll_y = ttk.Scrollbar(grid, orient="vertical", command=self.table.yview)
        self.table.configure(xscrollcommand=scroll_x.set, yscrollcommand=scroll_y.set)
        scroll_x.pack(side="bottom", fill="x")
        scroll_y.pack(side="right", fill="y")
        self.table.pack(fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.select_measurement)
        pane.add(grid, weight=1)
        self.image = ttk.Label(pane, anchor="center")
        pane.add(self.image, weight=2)
        from tkinter.scrolledtext import ScrolledText
        self.log = ScrolledText(system, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True)
        self.build_settings(settings)
        if preference_warning:
            self.note(preference_warning)
        ttk.Label(shell, textvariable=self.status, wraplength=1020).pack(anchor="w", pady=(8, 0))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.selected()
        self.scan()
        self._poll_id = root.after(100, self.poll)

    @property
    def current(self):
        return self.model_ids[self.model.get()]

    def sync_example(self):
        named = self.source.get() and Path(self.source.get()) == example_path(self.data, self.current)
        self.example.set(RESEARCH_EXAMPLES[self.current]["label"] if named else "Custom input")

    def choose_example(self, event=None):
        if self.busy:
            self.sync_example()
            return
        if self.example.get() == "Custom input":
            if Path(self.source.get()) == example_path(self.data, self.current):
                self.source.set("")
        else:
            try:
                path = prepare_example(self.data, self.current)
            except (ValueError, OSError) as exc:
                self.sync_example()
                self.error(str(exc))
                return
            self.source.set(str(path))
            self.status.set(f"Selected {self.example.get()} • {path}")
        self.remember_current()

    def use_kl720_example(self):
        """Select an authenticated example without starting a job or uploading a model."""
        if self.busy:
            return
        try:
            path = prepare_example(self.data, self.current)
        except (OSError, ValueError) as exc:
            self.error(str(exc))
            return
        self.mode.set(RESEARCH)
        self.backend.set(NPU)
        self.source.set(str(path))
        self.selected()
        self.remember_current()
        self.status.set("KL720 example selected. Preview the input, check it offline or run on the device.")

    def restore_selection(self, model):
        saved = self.preferences["selections"].get(model, {})
        mode = saved.get("mode", RESEARCH)
        if mode not in (FROZEN, RESEARCH):
            mode = RESEARCH
        self.mode.set(mode)
        self._selection_mode = mode
        backend = saved.get("backend", NPU if mode == RESEARCH else ARCHIVE)
        # Runtime availability never changes a saved NPU choice to CPU.
        if backend not in choices(model, mode):
            backend = NPU if NPU in choices(model, mode) else ARCHIVE
        self.backend.set(backend)
        self.source.set(saved.get("source", "") if mode == RESEARCH else "")

    def remember_current(self, *, save=True):
        remember_selection(self.preferences, self._selection_model, self.mode.get(),
                           self.backend.get(), self.source.get(), research_mode=RESEARCH)
        if save:
            self.persist_preferences()

    def persist_preferences(self):
        try:
            save_preferences(self.data, self.preferences)
            return True
        except (OSError, ValueError) as exc:
            message = f"Could not save workspace preferences: {exc}"
            self.note(message)
            self.status.set(message)
            return False

    def report_close_warning(self):
        warning = self.session.close_record_error
        if warning and warning != self._close_warning:
            self.note(warning)
        self._close_warning = warning

    def release_session(self, reason="release"):
        """Finish teardown before a model switch, scan or window close can proceed."""
        import tkinter as tk

        self.release.configure(state="disabled")
        if self.session.needs_close:
            self.session_text.set("Releasing KL720…")
            previous = self.busy
            self.busy = True
            errors = []

            def retire():
                try:
                    self.session.close(reason)
                except Exception as exc:
                    errors.append(str(exc) or "Unverified KL720 shutdown")

            try:
                if isinstance(self.root, tk.Misc):
                    # Keep Tk painting and handling events without letting a
                    # second submission or window close race teardown.
                    finished = tk.BooleanVar(master=self.root)
                    thread = threading.Thread(target=retire, daemon=True)
                    thread.start()

                    def check():
                        if thread.is_alive():
                            self.root.after(30, check)
                        else:
                            finished.set(True)

                    controls = [
                        *self.selectors, *self.input_buttons, self.example_box, self.input_box,
                        self.keep, self.refresh, self.start, self.demo, self.check, self.resume,
                        self.save_runtime_button,
                    ]
                    enabled = [widget for widget in controls if widget.instate(["!disabled"])]
                    for widget in enabled:
                        widget.state(["disabled"])
                    try:
                        self.root.after(1, check)
                        self.root.wait_variable(finished)
                    finally:
                        for widget in enabled:
                            widget.state(["!disabled"])
                else:
                    retire()
            finally:
                self.busy = previous
            if errors:
                self.session.shutdown_error = errors[0]
                self.note(errors[0])
        self.report_close_warning()
        if self.session.shutdown_error:
            self.session_text.set("KL720 shutdown unverified")
            self.status.set(f"{self.session.shutdown_error} • Check the device and restart the workspace.")
            self.start.configure(state="disabled")
            return False
        message = "KL720 released"
        if self.session.close_record_error:
            message += " • Close record unavailable. See Runtime and log."
        self.session_text.set(message)
        return True

    def selected(self, event=None):
        mode_changed = (event and event.widget == self.selectors[1]
                        and self.mode.get() != self._selection_mode)
        if event and event.widget == self.selectors[0]:
            self.remember_current(save=False)
            self._selection_model = self.current
            self.restore_selection(self.current)
        elif mode_changed:
            saved = self.preferences["selections"].setdefault(self.current, {})
            if self.mode.get() == FROZEN:
                if self.source.get():
                    saved["source"] = self.source.get()
                if self.backend.get() in choices(self.current, RESEARCH):
                    saved["research_backend"] = self.backend.get()
            elif self.mode.get() == RESEARCH:
                self.source.set(saved.get("source", ""))
                self.backend.set(saved.get("research_backend") or NPU)
        modes = (FROZEN, RESEARCH) if choices(self.current, RESEARCH) else (FROZEN,)
        self.selectors[1].configure(values=modes)
        if self.mode.get() not in modes:
            self.mode.set(FROZEN)
        frozen = self.mode.get() == FROZEN
        values = choices(self.current, self.mode.get())
        if frozen and mode_changed:
            self.backend.set(ARCHIVE)
        if self.backend.get() not in values:
            self.backend.set(NPU if not frozen and NPU in values else next(iter(values), ""))
        self.selectors[2].configure(values=values)
        if frozen:
            self.source.set("")
        self.sync_example()
        self.example_box.configure(values=("Custom input", RESEARCH_EXAMPLES[self.current]["label"]),
                                   state="disabled" if frozen or self.busy else "readonly")
        self.input_box.configure(state="disabled" if frozen or self.busy else "normal")
        for b in self.input_buttons:
            b.configure(state="disabled" if frozen or self.busy else "normal")
        if self.current == SPOT:
            self.input_buttons[2].configure(state="disabled")
        self.input_buttons[0].configure(text="Image or manifest…" if self.current == SPOT else "Choose manifest…")
        self.scope.set((f"{MODELS[self.current][1]} • {MODELS[self.current][2]}. "
                        "Review exports archived measurements. An inference backend runs the registered panel.")
                       if frozen else INPUT_SCOPE[self.current])
        scientific = catalogue()[self.current]["scientific"]
        if isinstance(scientific, dict):
            scientific = ("Exploratory spot detection. NASA training burden MAE "
                          f"{scientific['nasa_training_bag_mae_foci_per_nucleus']:.3f} foci/nucleus; "
                          "independent NASA biological validation is not established.")
        self.scope.set(self.scope.get() + "\n\nResearch scope: " + scientific)
        physical_batch = not frozen and self.backend.get() == NPU
        self.keep.configure(state="normal" if physical_batch and not self.busy else "disabled")
        if not self.busy:
            if not (physical_batch and self.keep_loaded.get() and self.session.model == self.current):
                if self.session.model and self.session.model != self.current:
                    self.release_session("model_change")
                else:
                    self.release_session("keep_disabled" if physical_batch else "configuration_change")
            elif self.session.active:
                self.release.configure(state="normal")
                self.session_text.set(f"Loaded {self.model.get()} | session {self.session.session_id[:8]} "
                                      f"| {self.session.submissions}/{MAX_SUBMISSIONS} batches")
        else:
            self.release.configure(state="disabled")
        issues = research_usb_issues(self.inventory, self.current) if physical_batch and self.inventory else []
        ready = values and self.inventory and not self.busy and not issues
        if self.backend.get() == NPU and self.session.shutdown_error:
            ready = False
        self.demo.configure(state="disabled" if self.busy else "normal")
        checkable = (physical_batch and self.inventory and not self.busy
                     and not research_usb_issues(self.inventory, self.current, require_device=False))
        self.check.configure(state="normal" if checkable else "disabled")
        button = {ARCHIVE: "Export reference results", NPU: "Run on KL720"}.get(self.backend.get(), "Run on CPU")
        self.start.configure(state="normal" if ready else "disabled", text=button)
        batch = not frozen and self.backend.get() in (ONNX, TORCH)
        self.resume.configure(state="normal" if batch and self.inventory and not self.busy else "disabled")
        if physical_batch and self.inventory:
            self.scope_info.configure(text="\n".join(issues) if issues else
                                      f"Check inputs offline. Keep the same model loaded for successive runs. "
                                      f"Results go to {self.data / 'research_runs'}.")
        elif self.inventory and not frozen:
            self.scope_info.configure(text=f"Results will be saved under {self.data / 'research_runs'}.")
        elif self.inventory:
            entries = self.inventory["artifacts"][self.current]
            missing = [name for name, a in entries.items() if a["state"] == "missing"]
            self.scope_info.configure(text="Missing registered artifacts: " + ", ".join(missing) if missing
                                      else f"Located {len(entries)} registered artifacts. The runner checks the required identities.")
        else:
            self.scope_info.configure(text="")
        self.save_runtime_button.configure(state="disabled" if self.busy or self.scanning else "normal")
        self._selection_mode = self.mode.get()
        if event:
            self.remember_current()

    def build_settings(self, panel):
        import tkinter as tk
        from tkinter import ttk
        panel.columnconfigure(1, weight=1)
        ttk.Label(panel, text=f"Data and results: {self.data}", wraplength=850).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        ttk.Button(panel, text="Open data folder", command=lambda: self.open_directory(self.data)).grid(
            row=1, column=0, sticky="w", pady=(0, 10))
        ttk.Label(panel, text=("Choose existing Python executables. Blank fields use automatic discovery. "
                              "Environment variables take precedence. No dependencies are installed here."),
                  wraplength=850).grid(row=2, column=0, columnspan=3, sticky="w", pady=(0, 8))
        labels = {"nasa": "NASA / ResNet Python", "dnai": "DNAi Python",
                  "spotiflow": "Spotiflow Python", "plus": "Kneron PLUS Python"}
        self.runtime_vars, self.runtime_status = {}, {}
        for index, (kind, label) in enumerate(labels.items()):
            row = 3 + 2 * index
            self.runtime_vars[kind] = tk.StringVar(value=self.preferences["runtimes"].get(kind, ""))
            self.runtime_status[kind] = tk.StringVar()
            ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", pady=4)
            ttk.Entry(panel, textvariable=self.runtime_vars[kind]).grid(row=row, column=1, sticky="ew", padx=8)
            ttk.Button(panel, text="Browse…", command=lambda k=kind: self.pick_runtime(k)).grid(row=row, column=2)
            ttk.Label(panel, textvariable=self.runtime_status[kind], wraplength=850).grid(
                row=row + 1, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self.save_runtime_button = ttk.Button(panel, text="Save and refresh", command=self.save_runtime_settings)
        self.save_runtime_button.grid(row=11, column=0, sticky="w", pady=8)
        ttk.Label(panel, text=f"Preferences: {preferences_path(self.data)}", wraplength=850).grid(
            row=12, column=0, columnspan=3, sticky="w", pady=6)

    def pick_runtime(self, kind):
        from tkinter import filedialog
        path = filedialog.askopenfilename(parent=self.root, title=f"Choose the existing {kind} Python executable",
                                         filetypes=[("Python executable", "*.exe"), ("All files", "*")])
        if path:
            self.runtime_vars[kind].set(path)

    def save_runtime_settings(self):
        if self.busy or self.scanning:
            return
        try:
            paths = checked_runtime_paths({kind: value.get() for kind, value in self.runtime_vars.items()})
        except (OSError, ValueError) as exc:
            self.error(str(exc))
            return
        self.preferences["runtimes"] = paths
        self.remember_current(save=False)
        if self.persist_preferences():
            self.scan()

    def update_runtime_status(self):
        for kind, variable in self.runtime_status.items():
            value = self.inventory["runtimes"][kind]
            source = self.inventory.get("runtime_sources", {}).get(kind, "Discovery")
            variable.set(f"{source}: {value or 'not found — choose an installed Python above'}")

    def update_recents(self):
        self.recent_box.configure(values=self.preferences["recent_results"])
        if self.recent.get() not in self.preferences["recent_results"]:
            self.recent.set(next(iter(self.preferences["recent_results"]), ""))

    def audit_session(self):
        from .research_session_dialog import show_session_audit

        return show_session_audit(self.root, tuple(self.preferences["recent_results"]), self.recent.get())

    def open_recent(self):
        if not self.recent.get():
            return
        folder = Path(self.recent.get())
        if not folder.is_dir():
            self.error(f"Results directory is no longer available: {folder}. Use Open result folder to locate it.")
            return
        self.review(folder)

    def select_measurement(self, event=None):
        selected = self.table.selection()
        columns = self.table.cget("columns")
        if selected and "item_id" in columns:
            values = self.table.item(selected[0], "values")
            index = columns.index("item_id")
            if index >= len(values):
                return
            name = values[index]
            if name in self.figures:
                self.case.set(name)
                self.show_overlay()

    def note(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line.rstrip() + "\n")
        # Full per-job logs remain on disk. Keep a bounded view in Tk.
        lines = int(self.log.index("end-1c").split(".")[0])
        if lines > 2001:
            self.log.delete("1.0", f"{lines - 2000}.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def scan(self):
        if self.busy or self.scanning:
            return
        if not self.release_session("refresh"):
            return
        self.scanning = True
        self.refresh.configure(state="disabled")
        self.inventory = None
        self.selected()
        self.device.set("Checking KL720…")
        def worker():
            try:
                self.events.put(("inventory", discover(self.data, scan=True)))
            except Exception as exc:
                self.events.put(("scan_error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def pick_file(self):
        from tkinter import filedialog
        if self.current == SPOT:
            formats = ("Grayscale crop or CSV manifest", "*.npy *.tif *.tiff *.csv")
        elif self.current == NASA and self.backend.get() == ONNX:
            formats = ("Acquisition CSV or prepared assay JSON", "*.csv *.json")
        else:
            formats = ("Acquisition CSV", "*.csv")
        path = filedialog.askopenfilename(parent=self.root, filetypes=[formats])
        if path:
            self.source.set(path)
            self.remember_current()

    def pick_folder(self):
        from tkinter import filedialog
        path = filedialog.askdirectory(parent=self.root)
        if path:
            self.source.set(path)
            self.remember_current()

    def build_acquisition(self):
        from tkinter import filedialog, simpledialog
        from .hardware.deployment_catalogue import DNAI
        from .research_manifest import META, folder_rows, load_acquisitions
        keys = ("image",) if self.current == DNAI else ("fitc", "dapi")
        directories = {}
        for name in keys:
            selected = filedialog.askdirectory(parent=self.root, title=f"Select the {name.upper()} image folder for this sample")
            if not selected:
                return
            directories[name] = Path(selected)
        metadata = {}
        for name in ("sample_id", "source_id"):
            value = simpledialog.askstring("Acquisition details", name.replace("_", " ").title(), parent=self.root)
            if not value or not value.strip():
                return
            metadata[name] = value.strip()
        if self.current == DNAI:
            value = simpledialog.askfloat("Acquisition details", "Acquired physical pixel size (µm/pixel)", parent=self.root)
            if value is None:
                return
            if value != .26:
                self.error("The registered DNAi preparation requires 0.26 µm/pixel.")
                return
            metadata["pixel_size_um"] = value
        try:
            rows = folder_rows(directories, metadata)
            if not rows:
                raise ValueError("No matching research images in the selected channel folders.")
            folder = self.data / "research_manifests" / uuid4().hex
            folder.mkdir(parents=True, exist_ok=False)
            path = folder / "acquisitions.csv"
            with path.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["item_id", *META, *keys])
                writer.writeheader()
                writer.writerows(rows)
            load_acquisitions(path, self.current)
            self.source.set(str(path))
            self.remember_current()
            self.status.set(f"Imported {len(rows)} acquisitions • {path}. Additional replicate and exposure metadata can be entered in the CSV.")
        except (OSError, ValueError) as exc:
            self.error(str(exc))

    def preview_input(self):
        import numpy as np
        from PIL import Image
        try:
            if not self.source.get().strip():
                raise ValueError("Select a registered example or a research image, folder or manifest to preview.")
            path = Path(self.source.get())
            if self.current != SPOT and (path.suffix.lower() == ".csv" or path.is_dir()):
                from .hardware.deployment_catalogue import DNAI
                from .research_assay_batch import plane, prepare_burden
                from .research_manifest import load_acquisitions
                row = load_acquisitions(path, self.current)[0]
                if self.current == DNAI:
                    with Image.open(row["image"]) as raw:
                        if raw.mode != "RGB" or raw.size != (1024, 1024):
                            raise ValueError("Select a 1024 × 1024 RGB DNAi field.")
                        self.display(raw.copy())
                    channels = "RGB field"
                else:
                    tensor = prepare_burden(plane(row, "fitc"), plane(row, "dapi"))
                    rgb = np.stack((tensor[0, 2], tensor[0, 0], tensor[0, 1]), axis=-1)
                    self.display(Image.fromarray(np.rint(rgb * 255).astype("uint8")))
                    channels = "FITC green • DAPI blue • normalized padded model input"
                self.book.select(self.results_tab)
                self.status.set(f"{row['item_id']} • sample {row['sample_id']} • source {row['source_id']} • {channels}")
                return
            description = ""
            if self.current == SPOT and (path.suffix.lower() == ".csv" or path.is_dir()):
                from .research_batch import _plan
                item = _plan(path.resolve(strict=True))[0]
                path = Path(item["image"])
                description = f"{item['item_id']} • {item['source_id']} • {item['channel']}"
                if item["target_label"] is not None:
                    description += f" • target label {item['target_label']}"
            if path.suffix.lower() == ".npy":
                frame = np.load(path, mmap_mode="r", allow_pickle=False)
            elif path.suffix.lower() in (".tif", ".tiff"):
                with Image.open(path) as image:
                    frame = np.array(image)
            else:
                raise ValueError("Select one grayscale TIFF or NPY to preview.")
            if frame.ndim != 2 or not np.isfinite(frame).all() or not frame.size:
                raise ValueError("Preview requires a finite two-dimensional image.")
            if self.current == SPOT:
                from .hardware.spotiflow import _check_geometry
                try:
                    _check_geometry(frame.shape)
                except ValueError as exc:
                    raise ValueError("Spotiflow requires a native grayscale crop of 113–128 pixels on each axis.") from exc
            frame = frame.astype("float64")
            lo, hi = np.percentile(frame, [1, 99.8])
            mapped = np.clip((frame - lo) / max(hi - lo, 1e-10), 0, 1)
            self.display(Image.fromarray((255 * mapped).astype("uint8")))
            self.book.select(self.results_tab)
            self.status.set(f"Input preview • {description or path.name} • {frame.shape[1]} × {frame.shape[0]} • display percentiles 1–99.8")
        except Exception as exc:
            self.error(str(exc))

    def display(self, image):
        from PIL import ImageTk
        image.thumbnail((900, 365))
        self.photo = ImageTk.PhotoImage(image)
        self.image.configure(image=self.photo, text="")

    def error(self, message):
        from tkinter import messagebox
        self.status.set(message)
        messagebox.showerror("Research workspace", message, parent=self.root)

    def resume_batch(self):
        from tkinter import filedialog
        path = filedialog.askdirectory(title="Select the original interrupted batch directory", parent=self.root)
        if path:
            self.submit(path)

    def submit(self, resume_dir=None, *, preflight=False):
        from tkinter import messagebox
        if self.busy:
            return
        self.remember_current()
        signal = self.data / "research_runs" / (".cancel_" + uuid4().hex)
        try:
            settings, job = make_job(self.repo, self.inventory, self.current, self.mode.get(), self.backend.get(),
                                     self.source.get(), resume_dir or "", resume=bool(resume_dir), cancel=signal,
                                     preflight=preflight)
        except (ValueError, OSError) as exc:
            self.error(str(exc))
            return
        if job.hardware_requested:
            if self.session.shutdown_error:
                self.error("KL720 shutdown unverified. Check the device and restart the workspace.")
                return
            prompt = f"Run the selected inputs on the KL720 with {self.model.get()}?"
            if job.output:
                prompt += f"\n\nSave results to {job.output}"
            if not messagebox.askyesno("Run physical inference", prompt, parent=self.root):
                return
        self.busy = True
        self.job = job
        self._submission = signal
        self._stop_requested = None
        resident = self.keep_loaded.get() and self.mode.get() == RESEARCH and job.hardware_requested
        self.cancel_path = signal if resident or "--cancel-file" in job.argv else None
        self.cancel.configure(text="Stop KL720" if resident else "Stop after current image")
        if resident:
            self.session_text.set("Checking KL720 session...")
        self.cancel.configure(state="normal" if self.cancel_path else "disabled")
        if preflight:
            self.status.set("Checking KL720 inputs offline. No model upload or inference.")
        else:
            self.status.set("Verifying inputs for " + self.model.get() if self.job.backend != ARCHIVE
                            else "Authenticating archived measurements")
        self.progress.set(0)
        self.refresh.configure(state="disabled")
        self.selected()
        if job.output:
            self.scope_info.configure(text=f"Saving results to {job.output}")
        for box in self.selectors:
            box.configure(state="disabled")
        self.note(subprocess_command(job.argv))
        def worker():
            try:
                p = run_workflow(job, settings, self.repo, lambda s: self.events.put(("log", s)),
                                 session=self.session if resident else None, cancel_file=signal)
                kind, value = "done", p
            except Exception as exc:
                kind, value = "error", str(exc)
            self.events.put((kind, value, signal, self.session.session_id if resident else None))
        threading.Thread(target=worker, daemon=True).start()

    def stop(self):
        if self.busy and self.cancel_path and self._stop_requested != self.cancel_path:
            try:
                self.cancel_path.parent.mkdir(parents=True, exist_ok=True)
                self.cancel_path.touch(exist_ok=False)
                self._stop_requested = self.cancel_path
                self.cancel.configure(state="disabled")
                self.status.set("Stopping at a safe boundary. An export in progress will finish."
                                if self.job.hardware_requested else
                                "Stopping after this image. Completed measurements will be available for resume.")
            except OSError as exc:
                self.error(str(exc))

    def pick_result(self):
        from tkinter import filedialog
        path = filedialog.askdirectory(parent=self.root, title="Select a completed or interrupted results directory")
        if path:
            self.review(Path(path))

    def show_input_check(self, folder, receipt):
        message = preflight_summary(folder, receipt)
        self.status.set(message)
        self.scope_info.configure(text=message + " Run on KL720 checks inputs again.")
        self.note(message + " " + str(folder))

    def review(self, folder, *, launcher=None):
        self.result_dir = folder
        self.timing.configure(text="")
        self.figures = {}
        self.case.set("")
        self.case_box.configure(values=())
        self.image.configure(image="", text="")
        self.table.delete(*self.table.get_children())
        self.table.configure(displaycolumns="#all", columns=())
        try:
            path = next((folder / filename for filename in ("receipt.json", "hardware_receipt.json",
                        "replay_receipt.json", "launcher_receipt.json") if (folder / filename).is_file()),
                        folder / "receipt.json")
            raw = path.read_bytes() if path.is_file() else None
            if self.session.export_path == folder and (
                path.name != "receipt.json" or not raw
                or hashlib.sha256(raw).hexdigest() != self.session.export_digest
            ):
                raise ValueError("The completed KL720 export receipt changed after verification.")
            receipt = read_json(raw) if raw is not None else {}
            if not isinstance(receipt, dict):
                raise ValueError("Invalid result receipt.")
            if receipt.get("status") == "offline_preflight" and receipt.get("schema") == "research_usb_measurements_v1":
                self.show_input_check(folder, receipt)
                return
            checksums = receipt.get("exports", receipt.get("outputs", {}))
            has_diagnostics = receipt.get("status") == "failed" and receipt.get("transport_receipt_sha256")
            # A missing or changed schema must not turn a physical export
            # into an unchecked generic CSV folder.
            usb_files = (folder / "transport/receipt.json").is_file()
            plan_file = (folder / "inputs/plan.json").is_file()
            usb_export = (receipt.get("schema") == "research_usb_measurements_v1"
                          or (usb_files and plan_file)
                          or (receipt.get("backend") == "kl720" and (usb_files or plan_file)))
            if usb_export and receipt.get("status") not in ("complete", "failed", "cancelled"):
                raise ValueError("Invalid KL720 result status or missing host receipt.")
            if usb_export and (receipt.get("status") == "complete" or has_diagnostics):
                timing = physical_timings(folder, receipt, launcher=launcher)
                if receipt["status"] == "complete":
                    checksums = receipt.get("outputs")
                    if (not isinstance(checksums, dict) or not checksums.get("measurements.csv")
                            or not (folder / "measurements.csv").is_file()):
                        raise ValueError("Missing KL720 measurement table or its recorded hash.")
                    if self.session.shutdown_error and self.session.export_path == folder:
                        # Only assure the operator that an export survived a failed
                        # retirement after checking transport files, cases and tables.
                        from .research_kl720_review import completed_batch
                        from .research_session_audit import verify_outputs, verify_transport_files

                        plan, worker = completed_batch(folder, receipt, receipt["model"])
                        verify_transport_files(folder.resolve(), plan, worker)
                        verify_outputs(folder.resolve(), receipt, plan, worker)
                    else:
                        # Ordinary submissions need no additional scan of the cases.
                        # The primary table is checked just before display below.
                        for name, digest in checksums.items():
                            if name == "measurements.csv":
                                continue
                            if name != "sample_measurements.csv":
                                raise ValueError(f"Unexpected KL720 output: {name}")
                            summary = (folder / name).resolve(strict=True)
                            if folder.resolve() not in summary.parents or sha256(summary) != digest:
                                raise ValueError(f"Changed KL720 output: {name}")
                    try:
                        comparison = compare_example(folder, receipt, self.data)
                    except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
                        comparison = f"KL720 example comparison failed: {exc}"
                    if comparison:
                        timing = comparison + "\n" + timing
                self.timing.configure(text=timing)
            self.figure_hashes = {}
            for item in receipt.get("items", []):
                if item.get("overlay"):
                    image = (folder / item["overlay"]).resolve()
                    if folder.resolve() not in image.parents:
                        raise ValueError("Figure path escapes the result directory.")
                    self.figures[item["item_id"]] = image
                    self.figure_hashes[item["item_id"]] = checksums.get(item["overlay"]) or item.get(
                        "files", {}).get(Path(item["overlay"]).name)
            if self.figures:
                self.case_box.configure(values=list(self.figures))
                self.case.set(next(iter(self.figures)))
                if not self.show_overlay():
                    return
            table = folder / "measurements.csv"
            if table.is_file():
                if folder.resolve() not in table.resolve().parents:
                    raise ValueError("Measurement table escapes the results directory.")
                expected = checksums.get("measurements.csv")
                if expected and sha256(table) != expected:
                    raise ValueError("The measurement table differs from its result receipt.")
                with table.open(encoding="utf-8-sig", newline="") as handle:
                    reader = csv.reader(handle)
                    columns = next(reader)
                    endpoints = [c for c in ("item_id", "crop_count", "target_count", "valid_fibers",
                                             "latent_burden") if c in columns]
                    self.table.configure(columns=columns, displaycolumns=endpoints + [c for c in columns if c not in endpoints])
                    for c in columns:
                        self.table.heading(c, text=c)
                        self.table.column(c, width=max(105, min(230, len(c) * 8)), stretch=False)
                    for i, row in enumerate(reader):
                        if i >= 500:
                            break
                        self.table.insert("", "end", values=row)
            self.book.select(self.results_tab)
            evidence = "recorded file hashes" if checksums else "original runner files • review provenance"
            self.status.set(f"{receipt.get('status', 'Review output files')} • {evidence} • {folder}")
            self.remember_review(folder)
            return True
        except (OSError, ValueError, KeyError, TypeError, StopIteration, AttributeError,
                IndexError, OverflowError, csv.Error, RuntimeError) as exc:
            self.error(str(exc))

    def show_overlay(self):
        from PIL import Image
        try:
            name = self.case.get()
            path = self.figures[name]
            self.image.configure(image="", text="")
            expected = self.figure_hashes.get(name)
            if expected and sha256(path) != expected:
                raise ValueError("The displayed figure differs from its result receipt.")
            with Image.open(path) as im:
                self.display(im.copy())
            return True
        except (OSError, KeyError, ValueError) as exc:
            self.error(str(exc))
            return False

    def remember_review(self, folder):
        remember_result(self.preferences, folder)
        self.recent.set(str(Path(folder).resolve()))
        self.update_recents()
        self.persist_preferences()

    def compare_results(self):
        from tkinter import filedialog
        if self.busy:
            return
        left = filedialog.askdirectory(parent=self.root, title="Choose the first completed research batch", initialdir=self.data)
        if not left:
            return
        right = filedialog.askdirectory(parent=self.root, title="Choose the matching batch from the other backend", initialdir=Path(left).parent)
        if not right:
            return
        out = self.data / "research_comparisons" / uuid4().hex
        self.busy = True
        self.selected()
        self.refresh.configure(state="disabled")
        self.status.set("Verifying both research batches and pairing acquisitions…")
        def worker():
            try:
                from .research_compare import compare
                compare(left, right, out, self.data)
                self.events.put(("comparison", out))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def open_files(self):
        if self.result_dir:
            self.open_directory(self.result_dir)

    def open_directory(self, folder):
        try:
            if os.name == "nt":
                os.startfile(str(folder))
            else:
                self.status.set(str(folder))
        except OSError as exc:
            self.error(str(exc))

    def poll(self):
        while True:
            try:
                kind, value, *origin = self.events.get_nowait()
            except queue.Empty:
                break
            if origin and origin[0] != self._submission:
                continue  # Stale or already consumed completion.
            if kind == "inventory":
                self.scanning = False
                self.inventory = value
                self.device.set("KL720 • " + value["device"]["state"])
                self.note(json.dumps({k: value[k] for k in ("data_root", "runtimes", "device")}, indent=2))
                for warning in value.get("warnings", []):
                    self.note(warning)
                self.update_runtime_status()
                self.refresh.configure(state="normal")
                self.status.set(("Review settings warnings in Runtime and log • " if value.get("warnings")
                                 else "Ready • ") + str(self.data))
                self.selected()
            elif kind == "scan_error":
                self.scanning = False
                self.refresh.configure(state="normal")
                self.device.set("Discovery failed")
                self.note(value)
                self.status.set(value)
                self.selected()
            elif kind == "log":
                self.note(value)
                try:
                    msg = json.loads(value)
                    if isinstance(msg, dict) and msg.get("event") == "kl720_stage":
                        self.status.set(msg["message"])
                    elif isinstance(msg, dict) and msg.get("event") == "progress":
                        # A USB reply still needs reconstruction and export.
                        maximum = 95 if self.job.hardware_requested else 100
                        self.progress.set(maximum * msg["completed"] / msg["total"])
                        self.status.set(f"{msg['completed']} / {msg['total']} • {msg.get('item_id', '')}")
                except (ValueError, KeyError, ZeroDivisionError):
                    pass
            else:
                if not self.busy:
                    continue
                # Stop can arrive after execute() checked the marker and queued
                # the verified export. Retire only the still-loaded owner of this job.
                stopped = (self.cancel_path is not None and self.job.hardware_requested
                           and (self._stop_requested == self.cancel_path or self.cancel_path.is_file()))
                self._submission = self._stop_requested = self.cancel_path = None
                self.cancel.configure(state="disabled")
                if stopped and self.session.active and (not origin or origin[1] == self.session.session_id):
                    self.release_session("stop")
                self.busy = False
                self.refresh.configure(state="normal")
                for box in self.selectors:
                    box.configure(state="readonly")
                self.selected()
                self.report_close_warning()
                if kind == "comparison":
                    self.review(value)
                elif kind == "done":
                    self.launcher = value
                    rec = json.loads(value.read_bytes())
                    output = job_result_directory(self.job, value, self.data)
                    if self.job.action == PREFLIGHT:
                        # Keep the open measurement table bound to its original export directory.
                        try:
                            check = json.loads((output / "receipt.json").read_bytes())
                            if rec["exit_code"] != 0:
                                raise ValueError(check.get("error") or "See Runtime and log.")
                            self.show_input_check(output, check)
                            self.progress.set(100)
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            self.error(f"KL720 input check failed: {exc}")
                        continue
                    self.result_dir = output
                    if rec["exit_code"] == 0:
                        self.progress.set(100)
                        opened = self.review(self.result_dir, launcher=rec)
                        if stopped and (opened or self.session.shutdown_error):
                            self.status.set(f"{self.status.get()} • {self.session_text.get()}")
                    elif rec["exit_code"] == 130:
                        self.review(self.result_dir)
                        if not self.job.hardware_requested:
                            self.status.set("Batch stopped. Select the same inputs and Resume CPU batch.")
                        elif self.session.shutdown_error or self.session.active:
                            self.status.set("KL720 shutdown unverified. Check the device and restart the workspace.")
                        else:
                            self.status.set("KL720 stopped and released. Start a new batch when ready.")
                    else:
                        unverified = self.session.shutdown_error and self.session.export_path == self.result_dir
                        if self.job.hardware_requested and (unverified or (self.result_dir / "receipt.json").is_file()):
                            opened = self.review(self.result_dir, launcher=rec)
                            if unverified:
                                if opened:
                                    self.progress.set(100)
                                outcome = "Export saved" if opened else "Export could not be verified"
                                self.status.set(f"{outcome} • KL720 shutdown unverified • "
                                                f"Check the device and restart the workspace • {self.result_dir}")
                                continue
                        reason = rec.get("error") or "See Runtime and log."
                        for receipt in ("transport/receipt.json", "receipt.json"):
                            file = self.result_dir / receipt
                            if file.is_file():
                                try:
                                    saved = json.loads(file.read_bytes())
                                    details = saved.get("error") if isinstance(saved, dict) else None
                                except (ValueError, OSError):
                                    continue
                                if details:
                                    reason = details
                                    break
                        self.note(f"Failed run output: {self.result_dir}")
                        self.status.set(f"Run failed • {reason} • {self.result_dir}")
                else:
                    self.error(value)
        if not self.busy and self.session.model and not self.session.active:
            if self.release_session("host_exit"):
                self.status.set("KL720 host exited. Check the device before starting a new run.")
        self._poll_id = self.root.after(100, self.poll)

    def close(self):
        if self.busy:
            self.status.set("A job is active. Use Stop when available or wait for the guarded runner to finish.")
        else:
            self.remember_current()
            if not self.release_session("workspace_exit"):
                from tkinter import messagebox
                messagebox.showwarning("KL720 shutdown unverified", self.status.get(), parent=self.root)
            self.root.after_cancel(self._poll_id)
            self.root.destroy()


def physical_timings(folder, receipt, *, launcher=None):
    """Show only timings actually recorded by the host or its authenticated worker."""
    if receipt.get("status") == "complete":
        worker = completed_transport(folder, receipt)
    else:
        path = folder / "transport" / "receipt.json"
        if sha256(path) != receipt["transport_receipt_sha256"]:
            raise ValueError("The USB timing receipt differs from its recorded hash.")
        worker = json.loads(path.read_bytes())
    rows = worker["rows"]
    submitted = worker.get("submitted", receipt.get("submitted"))
    startup_ms = launch_ms = None
    if launcher:
        start = datetime.fromisoformat(launcher["started_utc"])
        launch_ms = (datetime.fromisoformat(launcher["finished_utc"]) - start).total_seconds() * 1000
        if receipt.get("host_entry_utc"):
            entry = datetime.fromisoformat(receipt["host_entry_utc"])
            startup_ms = (entry - start).total_seconds() * 1000
    warm = worker.get("resident_reused")
    timings = (("dispatch to resident host" if warm else "cold launch to host batch entry", startup_ms),
               ("PLUS import", worker.get("plus_import_ms")),
               ("device connection and check", worker.get("device_connect_and_identity_ms")),
               ("model upload", worker.get("load_ms")),
               ("USB send/receive for verified replies", sum(r["send_receive_ms"] for r in rows) if rows else None),
               ("DNAi reconstruction and export", receipt.get("dnai_export_ms")),
               ("host elapsed before final receipt", receipt.get("elapsed_host_to_files_ms")),
               ("submission through export" if "session_id" in worker else "launch through process exit", launch_ms))
    observed = [f"{name} {value:,.1f} ms" for name, value in timings if value is not None]
    if "session_id" in worker:
        observed.append(f"session {worker['session_id'][:8]}, connections this batch {worker['device_connections']}")
        observed.append(f"NEF {worker.get('nef_sha256', '')[:12]}, decoder {worker['decoder_sha256'][:12]}")
    cache = receipt.get("dnai_compilation_cache", {})
    if cache.get("enabled") and "hits" in cache and "misses" in cache:
        observed.append(f"DNAi compiled functions reused {cache['hits']}, compiled {cache['misses']}")
        if "in_memory_signatures_before" in cache:
            observed.append(f"DNAi signatures in memory at entry {cache['in_memory_signatures_before']}")
    loop = worker.get("resident_loop_ms")
    if worker.get("status") == "complete" and rows and loop and loop > 0:
        exchange_ms = sum(r["send_receive_ms"] for r in rows)
        if 0 <= exchange_ms <= loop:
            observed.append(f"resident loop {loop:,.1f} ms ({100*exchange_ms/loop:.1f}% in USB exchange)")
            if worker.get("input_lookahead") == 1:
                observed.append("one input prepared ahead")
    sent = f"submitted {submitted}" if submitted is not None else "submission count unrecorded"
    return " • ".join(["KL720", f"model uploads {worker['model_uploads']}", sent,
                       f"verified replies {len(rows)}", *observed])


def subprocess_command(argv):
    from subprocess import list2cmdline
    return list2cmdline(list(argv))


def launch(data_root):
    import tkinter as tk
    root = tk.Tk()
    Workspace(root, data_root)
    root.mainloop()
    return 0
