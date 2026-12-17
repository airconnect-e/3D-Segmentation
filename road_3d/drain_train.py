"""Train YOLO11 instance segmentation on the Road Drain dataset made by drain_dataset.py.

The drains in the walk frames are small (a grate 20-60 px wide in a 1920 px frame), so the default size is 1280 px.
Weights end up in <project>/<name>/weights/best.pt; the scores on the val frames are printed at the end.

ultralytics 8.4 rolls the model back to last.pt whenever an epoch's val fitness is exactly 0 after a better one
("Fitness collapse"). With drains this small the first epochs score ~0 as a matter of course, so it rolled back every
epoch and the model never learned (val losses frozen, mAP 0). Here only real NaN/Inf triggers a rollback.

Optimizer: SGD lr 0.01. With optimizer=auto ultralytics picks AdamW lr 0.002 for a set this small, and on this data
YOLO11m-seg at 1280 blew up as the warm-up reached ~0.001 (train losses rising, val loss inf/NaN from epoch 2; same
with torch 2.9.1 and 2.13, ultralytics 8.3.253 and 8.4.98). SGD: val mAP50 0.61 after 4 epochs.

usage: python drain_train.py <data.yaml> [--model yolo11m-seg.pt] [--imgsz 1280] [--epochs 150] [--project runs dir]
(on this PC: .venv-yolo = Python 3.11, torch 2.9.1 cu128, ultralytics 8.3.253)
"""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--model", default="yolo11m-seg.pt", help="pretrained start (downloaded by ultralytics if missing)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--project", type=Path, help="default: <data folder>/runs")
    ap.add_argument("--name", default=None, help="default: <model>_<imgsz>")
    ap.add_argument("--device", default="0")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="mixed precision (fp32 at 1280 needs --batch 4)")
    ap.add_argument("--optimizer", default="SGD", help="SGD, AdamW, auto (= AdamW lr 0.002 here, which diverged)")
    ap.add_argument("--lr0", type=float, default=0.01, help="start learning rate (ignored with --optimizer auto)")
    ap.add_argument("--cache", default="ram", help="ram, disk or none (frames are 1920x1080 PNGs, slow to decode every epoch)")
    args = ap.parse_args()

    import numpy as np
    from ultralytics import YOLO
    from ultralytics.engine import trainer as T

    roll_back = getattr(T.BaseTrainer, "_handle_nan_recovery", None)

    def only_nan(self, epoch):
        loss_ok = self.loss is None or bool(self.loss.isfinite().all())
        if loss_ok and self.fitness is not None and np.isfinite(self.fitness):
            return False  # a val score of 0 early on is not a broken model
        return roll_back(self, epoch)

    if roll_back:
        T.BaseTrainer._handle_nan_recovery = only_nan
    project = (args.project or args.data.parent / "runs").resolve()
    name = args.name or f"{Path(args.model).stem}_{args.imgsz}"
    model = YOLO(args.model)
    model.train(data=str(args.data.resolve()), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
                patience=args.patience, workers=args.workers, device=args.device, project=str(project), name=name,
                exist_ok=False, seed=0, plots=True, amp=args.amp, cache=False if args.cache == "none" else args.cache,
                optimizer=args.optimizer, lr0=args.lr0)
    best = Path(model.trainer.best)
    m = YOLO(best).val(data=str(args.data.resolve()), imgsz=args.imgsz, batch=args.batch, device=args.device,
                       project=str(project), name=f"{name}_val", plots=True, half=args.amp)
    print(f"best weights: {best}")
    print(f"val box : P {m.box.mp:.3f} R {m.box.mr:.3f} mAP50 {m.box.map50:.3f} mAP50-95 {m.box.map:.3f}")
    print(f"val mask: P {m.seg.mp:.3f} R {m.seg.mr:.3f} mAP50 {m.seg.map50:.3f} mAP50-95 {m.seg.map:.3f}")


if __name__ == "__main__":
    main()
