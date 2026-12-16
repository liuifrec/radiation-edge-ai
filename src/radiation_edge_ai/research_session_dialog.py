"""Read-only session verification for saved KL720 batches."""

import queue
import threading
from pathlib import Path

from .research_session_audit import describe, verify_session


def show_session_audit(parent, recent, selected):
    """Keep one modeless audit window per workspace without changing its selections."""
    dialog = getattr(parent, "_session_audit", None)
    if dialog is None:
        dialog = parent._session_audit = _SessionAudit(parent, recent, selected)
    elif selected and dialog.pending is None:
        dialog._include(selected)
    dialog.window.deiconify()
    dialog.window.lift()
    return dialog


def _verify(paths, result):
    # The worker never owns a Tk object, even when the workspace exits mid-read.
    try:
        report = verify_session(paths)
        states = {session["cleanup"] for session in report["sessions"]}
        states.update(error["cleanup"] for error in report["errors"] if "cleanup" in error)
        summary = f"History {report['status']}    •    Cleanup {report['cleanup']}"
        help_text = []
        if report["status"] == "incomplete":
            help_text.append("Include the original upload and any missing batches, then verify again.")
        if report["status"] == "contradictory":
            help_text.append("Preserve the exports and inspect the reported folders and fields.")
        if "unverified" in states or report["cleanup"] == "unverified":
            help_text.append("Shutdown was unverified. Check the device and shutdown log before reuse.")
        if "unknown" in states:
            help_text.append("Some results lack close evidence. Later jobs may be missing. "
                             "Unknown cleanup does not establish a device failure.")
        result.put((summary, "\n".join([*help_text, "", *describe(report)]).strip()))
    except Exception as exc:
        result.put(("Verification interrupted", f"{exc}\nCheck the selected folders and try again."))


class _SessionAudit:
    def __init__(self, parent, recent, selected):
        import tkinter as tk
        from tkinter import ttk
        from tkinter.scrolledtext import ScrolledText

        self.pending = None
        self.timer = None
        self.paths = ()
        self.window = window = tk.Toplevel(parent)
        window.title("Verify KL720 session")
        window.transient(parent)
        window.minsize(680, 440)
        window.bind("<Destroy>", self._destroyed)
        window.bind("<Escape>", lambda _: window.destroy())
        body = ttk.Frame(window, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=1)
        body.rowconfigure(6, weight=2)

        ttk.Label(body, text="Saved batch folders", font="TkHeadingFont").grid(row=0, sticky="w")
        hint = "Include the first batch and subsequent jobs. Use Ctrl or Shift for multiple folders."
        ttk.Label(body, text=hint).grid(row=1, sticky="w", pady=(3, 8))
        panel = ttk.Frame(body)
        panel.grid(row=2, sticky="nsew")
        panel.rowconfigure(0, weight=1)
        panel.columnconfigure(0, weight=1)
        self.folders = tk.Listbox(panel, selectmode="extended", exportselection=False, height=7)
        self.folders.grid(row=0, column=0, sticky="nsew")
        horizontal = ttk.Scrollbar(panel, orient="horizontal", command=self.folders.xview)
        vertical = ttk.Scrollbar(panel, orient="vertical", command=self.folders.yview)
        self.folders.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        horizontal.grid(row=1, column=0, sticky="ew")
        vertical.grid(row=0, column=1, sticky="ns")
        self.folders.bind("<<ListboxSelect>>", self._selection)

        controls = ttk.Frame(body)
        controls.grid(row=3, sticky="ew", pady=8)
        self.add = ttk.Button(controls, text="Add folder…", command=self._add)
        self.all = ttk.Button(controls, text="Select all", command=self._all)
        self.remove = ttk.Button(controls, text="Remove from list", command=self._remove)
        self.run = ttk.Button(controls, text="Verify selected", command=self.verify)
        self.count = ttk.Label(controls)
        for widget in (self.add, self.all, self.remove):
            widget.pack(side="left", padx=(0, 5))
        self.run.pack(side="right")
        self.count.pack(side="right", padx=8)

        ttk.Separator(body).grid(row=4, sticky="ew", pady=4)
        self.status = ttk.Label(body, font="TkHeadingFont")
        self.status.grid(row=5, sticky="w", pady=6)
        self.details = ScrolledText(body, width=96, height=13, wrap="word", state="disabled")
        self.details.grid(row=6, sticky="nsew")
        footer = ttk.Frame(body)
        footer.grid(row=7, sticky="ew", pady=(8, 0))
        ttk.Label(footer, text="Read only. No device access or changes to saved files.").pack(side="left")
        ttk.Button(footer, text="Close", command=window.destroy).pack(side="right")
        for folder in dict.fromkeys(Path(name) for name in recent if name):
            self.folders.insert("end", str(folder))
        if selected:
            self._include(selected)
        else:
            self._selection()

    def _include(self, path):
        paths = [Path(name) for name in self.folders.get(0, "end")]
        path = Path(path)
        if path not in paths:
            self.folders.insert("end", str(path))
            paths.append(path)
        index = paths.index(path)
        self.folders.selection_set(index)
        self.folders.see(index)
        self._selection()

    def _add(self):
        from tkinter import filedialog

        chosen = filedialog.askdirectory(parent=self.window, title="Choose a KL720 batch folder", mustexist=True)
        if chosen:
            self._include(chosen)

    def _all(self):
        self.folders.selection_set(0, "end")
        self._selection()

    def _remove(self):
        for index in reversed(self.folders.curselection()):
            self.folders.delete(index)
        self._selection()

    def _show(self, status, text=""):
        self.status.configure(text=status)
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", text)
        self.details.configure(state="disabled")

    def _selection(self, event=None):
        if self.pending is not None:
            return
        chosen = tuple(Path(self.folders.get(i)) for i in self.folders.curselection())
        if self.paths != chosen or not chosen:
            self._show("Ready to verify" if chosen else "Select one or more batch folders")
        self.paths = chosen
        self.count.configure(text=f"{len(chosen)} selected")
        for widget in (self.run, self.remove):
            widget.configure(state="normal" if chosen else "disabled")
        self.all.configure(state="normal" if self.folders.size() else "disabled")

    def verify(self):
        if self.pending is not None or not self.paths:
            return
        self.pending = queue.Queue()
        self._show("Checking saved receipts and files…")
        for widget in (self.add, self.all, self.remove, self.run, self.folders):
            widget.configure(state="disabled")
        try:
            threading.Thread(target=_verify, args=(self.paths, self.pending), daemon=True).start()
        except RuntimeError as exc:
            self.pending.put(("Could not start verification", str(exc)))
        self._poll()

    def _poll(self):
        self.timer = None
        try:
            message = self.pending.get_nowait()
        except queue.Empty:
            self.timer = self.window.after(60, self._poll)
            return
        self.pending = None
        self._show(*message)
        self.folders.configure(state="normal")
        self.add.configure(state="normal")
        self._selection()

    def _destroyed(self, event):
        if event.widget is self.window:
            if self.timer is not None:
                self.window.after_cancel(self.timer)
                self.timer = None
            self.window.master._session_audit = None
