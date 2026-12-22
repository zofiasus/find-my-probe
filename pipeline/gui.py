"""
A small window over the same steps:

    python -m pipeline gui

Left: the mice in configs/, and 'New mouse', a form that writes the config of a new mouse.
Right: where the chosen mouse stands (what 'python -m pipeline status' prints) with a button for
every step, and below it what the step prints. 'Open' on the trace row opens napari with the mouse
loaded, to trace or fix its tracks ('Check' runs check-tracks); 'Open' on an 'align' row opens the
alignment GUI for that probe. A button runs the same command you would type, so nothing here does
anything the commands do not.
"""

import shlex
import sys
from pathlib import Path

from qtpy import QtCore, QtGui, QtWidgets

from . import new_mouse, status
from .config import DEFAULT_OUTPUT_ROOT, REPO, PipelineError, load_config

COLORS = {"done": "#c8e6c9", "todo": "#ffe0b2", "redo": "#ffcdd2", "?": "#e0e0e0"}


def program(argv):
    """A command as typed in a terminal -> (program, arguments) of this environment."""
    exe = Path(sys.executable)
    return (str(exe), ["-u", *argv[1:]]) if argv[0] == "python" else (str(exe.with_name(argv[0])), list(argv[1:]))


def opens_window(command):
    """Commands that open a program of their own (napari, the alignment GUI): started and left running."""
    return command[0] != "python" or command[3] == "trace"


class Window(QtWidgets.QWidget):
    def __init__(self, configs=None):
        super().__init__()
        self.setWindowTitle("Probe localisation")
        self.resize(1250, 760)
        self.mice = QtWidgets.QListWidget()
        self.mice.setFixedWidth(110)
        self.fill_mice(configs or status.config_files())
        self.title = QtWidgets.QLabel()
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["", "step", "", ""])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.proc = QtCore.QProcess(self)                    # one step at a time
        self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.proc.readyRead.connect(lambda: self.say(bytes(self.proc.readAll()).decode(errors="replace")))
        self.proc.finished.connect(self.refresh)
        refresh = QtWidgets.QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        add = QtWidgets.QPushButton("New mouse")
        add.clicked.connect(self.new_mouse)

        left = QtWidgets.QVBoxLayout()
        for w in (QtWidgets.QLabel("Mouse"), self.mice, refresh, add):
            left.addWidget(w)
        right = QtWidgets.QVBoxLayout()
        right.addWidget(self.title)
        right.addWidget(self.table, 2)
        right.addWidget(self.log, 3)
        layout = QtWidgets.QHBoxLayout(self)
        layout.addLayout(left)
        layout.addLayout(right, 1)
        self.mice.currentRowChanged.connect(self.refresh)
        self.mice.setCurrentRow(0)

    def fill_mice(self, files, select=None):
        self.mice.clear()
        for f in files:
            item = QtWidgets.QListWidgetItem(Path(f).stem, self.mice)
            item.setData(QtCore.Qt.UserRole, str(f))
            if select and Path(f) == Path(select):
                self.mice.setCurrentItem(item)

    def new_mouse(self):
        item = self.mice.currentItem()
        try:
            root = load_config(item.data(QtCore.Qt.UserRole)).out.parent if item else DEFAULT_OUTPUT_ROOT
        except (PipelineError, OSError):
            root = DEFAULT_OUTPUT_ROOT
        dialog = NewMouse(self, root)
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            self.say(f"\nwrote {dialog.saved}\n")
            self.fill_mice(status.config_files(), select=dialog.saved)

    def say(self, text):
        self.log.moveCursor(QtGui.QTextCursor.End)
        self.log.insertPlainText(text)
        self.log.ensureCursorVisible()

    def refresh(self, *_):
        """Read where the chosen mouse stands and fill the table."""
        # shortcut: read in the window's own thread (about a second on the network drives); move to a thread if it gets slow
        self.table.setRowCount(0)
        self.table.setEnabled(self.proc.state() == QtCore.QProcess.NotRunning)
        item = self.mice.currentItem()
        if item is None:
            return
        try:
            cfg = load_config(item.data(QtCore.Qt.UserRole))
            steps = status.rows(cfg)
        except (PipelineError, OSError) as e:
            self.title.setText(f"{item.text()}: {e}")
            return
        self.title.setText(f"{cfg.mouse}   results in {cfg.out}")
        self.table.setRowCount(len(steps))
        for r, (step, state, note, command) in enumerate(steps):
            for c, text in enumerate((state, step, note)):
                cell = QtWidgets.QTableWidgetItem(text)
                if c == 0:
                    cell.setBackground(QtGui.QColor(COLORS[state]))
                self.table.setItem(r, c, cell)
            if command:
                buttons = [("Open" if opens_window(command) else "Run", command)]
                if command[3:4] == ["trace"]:
                    buttons.append(("Check", [*command[:3], "check-tracks", *command[4:]]))
                cell = QtWidgets.QWidget()
                row = QtWidgets.QHBoxLayout(cell)
                row.setContentsMargins(0, 0, 0, 0)
                for label, cmd in buttons:
                    button = QtWidgets.QPushButton(label)
                    button.setToolTip(shlex.join(cmd))
                    button.clicked.connect(lambda _, cmd=cmd: self.open(cmd) if opens_window(cmd) else self.run(cmd))
                    row.addWidget(button)
                self.table.setCellWidget(r, 3, cell)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)

    def run(self, command):
        """Run one step and show what it prints; the table is locked until it ends."""
        self.say(f"\n$ {shlex.join(command)}\n")
        self.table.setEnabled(False)
        self.proc.start(*program(command))

    def open(self, command):
        """Start another program (napari, the alignment GUI) and leave it running on its own."""
        self.say(f"\n$ {shlex.join(command)}\n")
        if not QtCore.QProcess.startDetached(*program(command)):
            self.say(f"could not start {command[0]}: is it installed in this environment? (uv sync)\n")


class NewMouse(QtWidgets.QDialog):
    """A form for the config of a new mouse: what every mouse needs. The rest can be added to the file later."""

    def __init__(self, parent, output_root):
        super().__init__(parent)
        self.setWindowTitle("New mouse")
        self.resize(760, 640)
        self.saved = None
        form = QtWidgets.QFormLayout()
        line = lambda text="": QtWidgets.QLineEdit(str(text))
        self.mouse = line()
        self.output_root = line(output_root)
        form.addRow("Mouse name", self.mouse)
        form.addRow("Results go to", self.browse(self.output_root, folder=True, note="a folder <mouse> is made inside it"))

        self.hist = QtWidgets.QGroupBox("Histology (leave unticked for a mouse that is still alive: probe survey only)")
        self.hist.setCheckable(True)
        h = QtWidgets.QFormLayout(self.hist)
        self.brainreg_dir, self.raw_dir = line(), line()
        self.background, self.signal, self.other = line("*_green.tif"), line("*_red.tif"), line()
        self.voxel, self.orientation = line("25, 25, 25"), line("psl")
        self.atlas = QtWidgets.QComboBox()
        self.atlas.addItems(["allen_mouse_25um", "allen_mouse_10um", "allen_mouse_50um"])
        h.addRow("brainreg folder", self.browse(self.brainreg_dir, folder=True, note="a new folder: register writes into it"))
        h.addRow("raw images folder", self.browse(self.raw_dir, folder=True))
        h.addRow("background image", self.browse(self.background, within=self.raw_dir, note="name or pattern with *"))
        h.addRow("dye (signal) image", self.browse(self.signal, within=self.raw_dir))
        h.addRow("other images", self.browse(self.other, within=self.raw_dir, note="optional, comma separated"))
        h.addRow("voxel size (µm)", self.voxel)
        h.addRow("orientation", self.orientation)
        h.addRow("atlas", self.atlas)

        self.ephys = QtWidgets.QGroupBox("Probe survey (electrophysiology)")
        self.ephys.setCheckable(True)
        self.ephys.setChecked(False)
        e = QtWidgets.QFormLayout(self.ephys)
        self.survey_dir, self.kilosort_dir = line(), line()
        e.addRow("survey folder", self.browse(self.survey_dir, folder=True))
        e.addRow("Kilosort folder", self.browse(self.kilosort_dir, folder=True, note="optional: leave empty until sorted"))

        self.probes = QtWidgets.QTableWidget(1, 4)
        self.probes.setHorizontalHeaderLabels(["probe name", "shanks", "onix name (ephys only)", "recording config (optional)"])
        self.probes.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        for c, text in enumerate(("probe", "4", "", "")):
            self.probes.setItem(0, c, QtWidgets.QTableWidgetItem(text))
        more, fewer = QtWidgets.QPushButton("Add probe"), QtWidgets.QPushButton("Remove probe")
        more.clicked.connect(lambda: self.probes.insertRow(self.probes.rowCount()))
        fewer.clicked.connect(lambda: self.probes.removeRow(self.probes.rowCount() - 1))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.hist)
        layout.addWidget(self.ephys)
        layout.addWidget(QtWidgets.QLabel("Probes: one track per shank is made, named <probe>_shank0, ... "
                                          "(a one-shank probe: <probe>). Trace them in napari under these names."))
        layout.addWidget(self.probes)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(more)
        row.addWidget(fewer)
        row.addStretch()
        layout.addLayout(row)
        layout.addWidget(buttons)

    def browse(self, edit, folder=False, within=None, note=""):
        """A line edit with a '...' button that fills it from a file or folder dialog."""
        def pick():
            start = (within.text() if within else "") or edit.text() or str(Path.home())
            if folder:
                got = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose a folder", start)
            else:
                got = QtWidgets.QFileDialog.getOpenFileName(self, "Choose a file", start)[0]
                got = Path(got).name if got and within else got     # images: the name inside the raw folder
            if got:
                edit.setText(got)
        box = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        button = QtWidgets.QPushButton("...")
        button.clicked.connect(pick)
        row.addWidget(button)
        if note:
            row.addWidget(QtWidgets.QLabel(note))
        return box

    def save(self):
        text = lambda r, c: (self.probes.item(r, c).text().strip() if self.probes.item(r, c) else "")
        try:
            probes = []
            for r in range(self.probes.rowCount()):
                if not text(r, 0):
                    continue
                shanks = text(r, 1) or "1"
                if not shanks.isdigit() or int(shanks) < 1:
                    raise PipelineError(f"Probe {text(r, 0)}: shanks must be a whole number (1 for a flexible electrode).")
                probes.append({"name": text(r, 0), "shanks": int(shanks), "onix_name": text(r, 2), "recording_config": text(r, 3)})
            if not probes:
                raise PipelineError("Add at least one probe.")
            mouse = self.mouse.text().strip()
            histology = None
            if self.hist.isChecked():
                try:
                    voxel = [float(v) for v in self.voxel.text().replace(",", " ").split()]
                except ValueError:
                    raise PipelineError("voxel size: three numbers, e.g. 25, 25, 25.") from None
                histology = {"brainreg_dir": self.brainreg_dir.text().strip(), "raw_dir": self.raw_dir.text().strip(),
                             "background_image": self.background.text().strip(), "signal_image": self.signal.text().strip(),
                             "other_images": [x.strip() for x in self.other.text().split(",") if x.strip()],
                             "voxel_um": [int(v) if v.is_integer() else v for v in voxel],
                             "orientation": self.orientation.text().strip(), "atlas": self.atlas.currentText()}
            ephys = ({"survey_dir": self.survey_dir.text().strip(), "kilosort_dir": self.kilosort_dir.text().strip()}
                     if self.ephys.isChecked() else None)
            root = self.output_root.text().strip()
            cfg = new_mouse.build(mouse, probes, output_dir=Path(root) / mouse if root and mouse else None,
                                  histology=histology, ephys=ephys)
            self.saved = new_mouse.write(cfg, REPO / "configs")
        except PipelineError as e:
            QtWidgets.QMessageBox.warning(self, "Not saved", str(e))
            return
        self.accept()


def run():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    window = Window()
    window.show()
    return app.exec_()
