"""Windows research workspace for frozen references and supported research inputs."""
from __future__ import annotations

import csv
import json
import os
import queue
import threading
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .desktop_runtime import sha256
from .hardware.deployment_catalogue import NASA, SPOT
from .research_workflow import (
    ARCHIVE, FROZEN, INPUT_SCOPE, MODELS, NPU, ONNX, RESEARCH, TORCH, choices,
    discover, job_result_directory, make_job, research_usb_issues, run_workflow, source_checkout,
)


class Workspace:
    def __init__(self, root, data_root):
        import tkinter as tk
        from tkinter import ttk
        self.root, self.data = root, Path(data_root).expanduser().resolve()
        self.repo = source_checkout()
        self.events = queue.Queue()
        self.busy = False
        self.inventory = self.result_dir = self.cancel_path = self.launcher = None
        self.figures = {}
        root.title("Radiation Edge AI | Research workspace")
        root.geometry("1120x770")
        root.minsize(850, 620)
        self.model_ids = {value[0]: key for key, value in MODELS.items()}
        self.model = tk.StringVar(value=MODELS[SPOT][0])
        self.mode = tk.StringVar(value=RESEARCH)
        self.backend = tk.StringVar(value=NPU)
        self.source = tk.StringVar()
        self.status = tk.StringVar(value="Discovering local runtimes, model files and USB devices…")
        self.scope = tk.StringVar()
        self.device = tk.StringVar()
        self.progress = tk.DoubleVar()
        self.case = tk.StringVar()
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
        self.book.add(run, text="Run assay")
        self.book.add(results, text="Measurements")
        self.book.add(system, text="Runtime and log")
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
        self.input_box = ttk.Entry(run, textvariable=self.source)
        self.input_box.grid(row=4, column=1, sticky="ew", padx=8)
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
        self.start = ttk.Button(controls, text="Run", command=self.submit)
        self.resume = ttk.Button(controls, text="Resume CPU batch…", command=self.resume_batch)
        self.cancel = ttk.Button(controls, text="Stop after current image", command=self.stop, state="disabled")
        for b in (self.start, self.resume, self.cancel):
            b.pack(side="left", padx=3)
        ttk.Progressbar(run, variable=self.progress, maximum=100).grid(
            row=7, column=0, columnspan=2, sticky="ew", pady=5)
        self.scope_info = ttk.Label(run, wraplength=800, justify="left")
        self.scope_info.grid(row=8, column=0, columnspan=2, sticky="w", pady=12)
        toolbar = ttk.Frame(results)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Open result folder…", command=self.pick_result).pack(side="left")
        ttk.Button(toolbar, text="Compare two runs…", command=self.compare_results).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Show export files", command=self.open_files).pack(side="left", padx=6)
        self.case_box = ttk.Combobox(toolbar, textvariable=self.case, state="readonly", width=32)
        self.case_box.pack(side="right")
        self.case_box.bind("<<ComboboxSelected>>", lambda _: self.show_overlay())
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
        pane.add(grid, weight=1)
        self.image = ttk.Label(pane, anchor="center")
        pane.add(self.image, weight=2)
        from tkinter.scrolledtext import ScrolledText
        self.log = ScrolledText(system, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True)
        ttk.Label(shell, textvariable=self.status, wraplength=1020).pack(anchor="w", pady=(8, 0))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.selected()
        self.scan()
        root.after(100, self.poll)

    @property
    def current(self):
        return self.model_ids[self.model.get()]

    def selected(self, event=None):
        modes = (FROZEN, RESEARCH) if choices(self.current, RESEARCH) else (FROZEN,)
        self.selectors[1].configure(values=modes)
        if self.mode.get() not in modes:
            self.mode.set(FROZEN)
        frozen = self.mode.get() == FROZEN
        values = choices(self.current, self.mode.get())
        if frozen and event and event.widget == self.selectors[1]:
            self.backend.set(ARCHIVE)
        if self.backend.get() not in values:
            self.backend.set(NPU if not frozen and NPU in values else next(iter(values), ""))
        self.selectors[2].configure(values=values)
        if frozen:
            self.source.set("")
        self.input_box.configure(state="disabled" if frozen or self.busy else "normal")
        for b in self.input_buttons:
            b.configure(state="disabled" if frozen or self.busy else "normal")
        if self.current == SPOT:
            self.input_buttons[2].configure(state="disabled")
        self.input_buttons[0].configure(text="Image or manifest…" if self.current == SPOT else "Choose manifest…")
        self.scope.set((f"{MODELS[self.current][1]} • {MODELS[self.current][2]}. "
                        "Review exports archived measurements. An inference backend runs the registered panel.")
                       if frozen else INPUT_SCOPE[self.current])
        physical_batch = not frozen and self.backend.get() == NPU
        issues = research_usb_issues(self.inventory, self.current) if physical_batch and self.inventory else []
        ready = values and self.inventory and not self.busy and not issues
        self.start.configure(state="normal" if ready else "disabled",
                             text="Export reference results" if self.backend.get() == ARCHIVE else "Run assay")
        batch = not frozen and self.backend.get() in (ONNX, TORCH)
        self.resume.configure(state="normal" if batch and self.inventory and not self.busy else "disabled")
        if physical_batch and self.inventory:
            self.scope_info.configure(text="\n".join(issues) if issues else
                                      f"One KL720 model upload per batch. Results will be saved under {self.data / 'research_runs'}.")
        elif self.inventory and not frozen:
            self.scope_info.configure(text=f"Results will be saved under {self.data / 'research_runs'}.")
        elif self.inventory:
            entries = self.inventory["artifacts"][self.current]
            missing = [name for name, a in entries.items() if a["state"] == "missing"]
            self.scope_info.configure(text="Missing registered artifacts: " + ", ".join(missing) if missing
                                      else f"Located {len(entries)} registered artifacts. The runner checks the required identities.")
        else:
            self.scope_info.configure(text="")

    def note(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def scan(self):
        if self.busy:
            return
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

    def pick_folder(self):
        from tkinter import filedialog
        path = filedialog.askdirectory(parent=self.root)
        if path:
            self.source.set(path)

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
            self.status.set(f"Imported {len(rows)} acquisitions • {path}. Additional replicate and exposure metadata can be entered in the CSV.")
        except (OSError, ValueError) as exc:
            self.error(str(exc))

    def preview_input(self):
        import numpy as np
        from PIL import Image
        try:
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
            if path.suffix.lower() == ".npy":
                frame = np.load(path, mmap_mode="r", allow_pickle=False)
            elif path.suffix.lower() in (".tif", ".tiff"):
                with Image.open(path) as image:
                    frame = np.array(image)
            else:
                raise ValueError("Select one grayscale TIFF or NPY to preview.")
            if frame.ndim != 2 or not np.isfinite(frame).all() or not frame.size:
                raise ValueError("Preview requires a finite two-dimensional image.")
            frame = frame.astype("float64")
            lo, hi = np.percentile(frame, [1, 99.8])
            mapped = np.clip((frame - lo) / max(hi - lo, 1e-10), 0, 1)
            self.display(Image.fromarray((255 * mapped).astype("uint8")))
            self.book.select(self.results_tab)
            self.status.set(f"Input preview • {path.name} • {frame.shape[1]} × {frame.shape[0]} • display percentiles 1–99.8")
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

    def submit(self, resume_dir=None):
        from tkinter import messagebox
        if self.busy:
            return
        signal = self.data / "research_runs" / (".cancel_" + uuid4().hex)
        try:
            settings, job = make_job(self.repo, self.inventory, self.current, self.mode.get(), self.backend.get(),
                                     self.source.get(), resume_dir or "", resume=bool(resume_dir), cancel=signal)
        except (ValueError, OSError) as exc:
            self.error(str(exc))
            return
        if job.hardware_requested:
            prompt = f"Load {self.model.get()} on the KL720 and run the selected inputs?"
            if job.output:
                prompt += f"\n\nSave results to {job.output}"
            if not messagebox.askyesno("Run physical inference", prompt, parent=self.root):
                return
        self.busy = True
        self.job = job
        self.cancel_path = signal if "--cancel-file" in job.argv else None
        self.cancel.configure(state="normal" if self.cancel_path else "disabled")
        self.status.set("Verifying inputs and loading " + self.model.get() if self.job.backend != ARCHIVE
                        else "Authenticating archived measurements")
        self.progress.set(0)
        self.refresh.configure(state="disabled")
        self.selected()
        for box in self.selectors:
            box.configure(state="disabled")
        self.note(subprocess_command(job.argv))
        def worker():
            try:
                p = run_workflow(job, settings, self.repo, lambda s: self.events.put(("log", s)))
                self.events.put(("done", p))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def stop(self):
        if self.cancel_path:
            try:
                self.cancel_path.parent.mkdir(parents=True, exist_ok=True)
                self.cancel_path.touch(exist_ok=False)
                self.cancel.configure(state="disabled")
                self.status.set("Stopping after this image. Completed measurements will be available for resume.")
            except OSError as exc:
                self.error(str(exc))

    def pick_result(self):
        from tkinter import filedialog
        path = filedialog.askdirectory(parent=self.root, title="Select a completed or interrupted results directory")
        if path:
            self.review(Path(path))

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
            receipt = json.loads(path.read_bytes()) if path.is_file() else {}
            checksums = receipt.get("exports", receipt.get("outputs", {}))
            if (receipt.get("schema") == "research_usb_measurements_v1"
                    and receipt.get("transport_receipt_sha256")
                    and receipt.get("status") in ("complete", "failed")):
                self.timing.configure(text=physical_timings(folder, receipt, launcher=launcher))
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
        except (OSError, ValueError, KeyError, StopIteration) as exc:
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
            if os.name == "nt":
                os.startfile(str(self.result_dir))
            else:
                self.status.set(str(self.result_dir))

    def poll(self):
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "inventory":
                self.inventory = value
                self.device.set("KL720 • " + value["device"]["state"])
                self.note(json.dumps({k: value[k] for k in ("data_root", "runtimes", "device")}, indent=2))
                self.refresh.configure(state="normal")
                self.status.set("Ready • " + str(self.data))
                self.selected()
            elif kind == "scan_error":
                self.refresh.configure(state="normal")
                self.device.set("Discovery failed")
                self.note(value)
                self.status.set(value)
            elif kind == "log":
                self.note(value)
                try:
                    msg = json.loads(value)
                    if isinstance(msg, dict) and msg.get("event") == "progress":
                        self.progress.set(100 * msg["completed"] / msg["total"])
                        self.status.set(f"{msg['completed']} / {msg['total']} • {msg.get('item_id', '')}")
                except (ValueError, KeyError, ZeroDivisionError):
                    pass
            else:
                self.busy = False
                self.cancel.configure(state="disabled")
                self.refresh.configure(state="normal")
                for box in self.selectors:
                    box.configure(state="readonly")
                self.selected()
                if kind == "comparison":
                    self.review(value)
                elif kind == "done":
                    self.launcher = value
                    rec = json.loads(value.read_bytes())
                    self.result_dir = job_result_directory(self.job, value, self.data)
                    if rec["exit_code"] == 0:
                        self.progress.set(100)
                        self.review(self.result_dir, launcher=rec)
                    elif rec["exit_code"] == 130:
                        self.review(self.result_dir)
                        self.status.set("Batch stopped. Select the same inputs and Resume CPU batch.")
                    else:
                        if self.job.hardware_requested and (self.result_dir / "receipt.json").is_file():
                            self.review(self.result_dir, launcher=rec)
                        reason = rec.get("error") or "See Runtime and log."
                        for receipt in ("transport/receipt.json", "receipt.json"):
                            file = self.result_dir / receipt
                            if file.is_file():
                                try:
                                    details = json.loads(file.read_bytes()).get("error")
                                except (ValueError, OSError):
                                    continue
                                if details:
                                    reason = details
                                    break
                        self.note(f"Failed run output: {self.result_dir}")
                        self.status.set(f"Run failed • {reason} • {self.result_dir}")
                else:
                    self.error(value)
        self.root.after(100, self.poll)

    def close(self):
        if self.busy:
            self.status.set("A job is active. Stop the CPU batch or wait for the guarded runner to finish.")
        else:
            self.root.destroy()


def physical_timings(folder, receipt, *, launcher=None):
    """Show only timings actually recorded by the host or its authenticated worker."""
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
    timings = (("cold launch to host batch entry", startup_ms),
               ("PLUS import", worker.get("plus_import_ms")),
               ("device connection and check", worker.get("device_connect_and_identity_ms")),
               ("model upload", worker.get("load_ms")),
               ("USB send/receive for verified replies", sum(r["send_receive_ms"] for r in rows) if rows else None),
               ("host elapsed before final receipt", receipt.get("elapsed_host_to_files_ms")),
               ("launch through process exit", launch_ms))
    observed = [f"{name} {value:,.1f} ms" for name, value in timings if value is not None]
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
