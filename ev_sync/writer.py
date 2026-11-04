from __future__ import annotations

import csv
import json
import os
import queue
import threading

import cv2

from .types import EPOC_CHANNELS, OutputAligned


class Writer:
    def __init__(self, folder: str, offset: float, fps: float, size: tuple[int, int], info: dict,
                 channels: list[str] = EPOC_CHANNELS, flush_every: int = 30, background: bool = False):
        os.makedirs(folder, exist_ok=True)
        self.folder = folder
        self.offset = offset
        self.flush_every = flush_every
        self.frames = 0
        self.incomplete = 0
        self.samples = 0
        self.per_fase = {}

        self._eeg_f = open(os.path.join(folder, "eeg.csv"), "w", newline="")
        self._eeg = csv.writer(self._eeg_f)
        self._eeg.writerow(["n", "t"] + list(channels) + ["frontal", "frame"])

        self._i_af3 = channels.index("AF3") if "AF3" in channels else None
        self._i_af4 = channels.index("AF4") if "AF4" in channels else None

        self._frames_f = open(os.path.join(folder, "frames.csv"), "w", newline="")
        self._frames = csv.writer(self._frames_f)
        self._frames.writerow(["frame", "t_video", "t_eeg", "n_campioni", "completo", "attesa_ms", "fase", "ear",
                               "n_primo", "n_ultimo"])


        self._video = cv2.VideoWriter(os.path.join(folder, "video.mp4"),
                                      cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

        self.info = dict(info)
        self._write_info()

        self._coda = None
        if background:
            self._coda = queue.Queue()
            self._thread = threading.Thread(target=self._lavora, daemon=True)
            self._thread.start()

    def write(self, out: OutputAligned, img, fase: str = "registrazione", ear: float | None = None) -> None:
        if self._coda is not None:
            self._coda.put((out, img, fase, ear))
        else:
            self._write_now(out, img, fase, ear)

    def pending(self) -> int:
        return 0 if self._coda is None else self._coda.qsize()

    def _lavora(self) -> None:
        while True:
            lavoro = self._coda.get()
            if lavoro is None:
                return
            self._write_now(*lavoro)

    def _write_now(self, out: OutputAligned, img, fase: str, ear: float | None) -> None:
        f = out.frame
        for t, n, v in zip(out.eeg.t, out.eeg.n, out.eeg.data):
            fr = "" if self._i_af3 is None or self._i_af4 is None else f"{(v[self._i_af3] + v[self._i_af4]) / 2:.3f}"
            self._eeg.writerow([n, f"{t:.6f}"] + [f"{x:.3f}" for x in v] + [fr, f.id])
        self._frames.writerow([f.id, f"{f.t_c - self.offset:.6f}", f"{f.t_c:.6f}", out.eeg.size(),
                               1 if out.complete else 0, f"{(out.emit_time - f.t_a) * 1e3:.1f}", fase,
                               "" if ear is None else f"{ear:.4f}",
                               out.eeg.n[0] if out.eeg.n else "", out.eeg.n[-1] if out.eeg.n else ""])
        if img is not None and img.ndim == 1:
            img = cv2.imdecode(img, cv2.IMREAD_COLOR)
        if img is not None:
            self._video.write(img)

        self.frames += 1
        self.samples += out.eeg.size()
        self.per_fase[fase] = self.per_fase.get(fase, 0) + 1
        if not out.complete:
            self.incomplete += 1
        if self.frames % self.flush_every == 0:
            self._eeg_f.flush()
            self._frames_f.flush()

    def close(self, extra: dict | None = None) -> None:
        if self._coda is not None:
            self._coda.put(None)
            self._thread.join()
        self._eeg_f.close()
        self._frames_f.close()
        self._video.release()
        self.info.update({"frame_scritti": self.frames, "frame_incompleti": self.incomplete,
                          "campioni_eeg": self.samples, "frame_per_fase": self.per_fase})
        if extra:
            self.info.update(extra)
        self._write_info()

    def _write_info(self) -> None:
        with open(os.path.join(self.folder, "info.json"), "w") as fh:
            json.dump(self.info, fh, indent=2)
