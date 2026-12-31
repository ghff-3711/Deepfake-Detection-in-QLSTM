"""
Hybrid classical-quantum deepfake video detector (ResNet50 features + QLSTM).

Pipeline
  extract  : sample N frames/video (OpenCV) -> MTCNN face crop 224x224 (margin 20)
             -> frozen ResNet50 (ImageNet, fc=Identity) -> (N, 2048) cached per video.
  train    : Linear(2048->16)+ReLU -> QLSTM (4 VQC gates) or classical LSTM/GRU
             -> Linear(hidden->1), BCEWithLogitsLoss, Adam; best checkpoint by val AUC,
             decision threshold tuned on val; best checkpoint then scored on the test split.
  eval     : metrics for a checkpoint on any split of any cached dataset.
  cross    : same as eval on --split all (e.g. train on FF++, test on all of Celeb-DF).
  predict  : P(fake) for a single video file.
  report   : aggregate runs/ into results/ (table over seeds, ROC curves, training curves).
  selftest : random-tensor smoke test + timing of quantum simulators, no data needed.

Label convention everywhere in this script: real = 0, fake = 1.
(Celeb-DF's List_of_testing_videos.txt uses the opposite (1 = real); only the file
names are read from it.)

See README.md for the full reproduction recipe.
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# QLSTM_THREADS=2 runs cooler/slower on a laptop; default uses every logical CPU
torch.set_num_threads(int(os.environ.get("QLSTM_THREADS", 0)) or max(1, os.cpu_count() or 1))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- #
# Dataset indexing and video-level splits
# --------------------------------------------------------------------------- #
def index_celebdf(root):
    """Celeb-DF v1/v2 layout: Celeb-real/, YouTube-real/, Celeb-synthesis/, List_of_testing_videos.txt"""
    root = Path(root)
    official_test = set()
    test_list = root / "List_of_testing_videos.txt"
    if test_list.exists():
        for line in test_list.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                official_test.add(parts[1].replace("\\", "/"))
    else:
        print("WARNING: List_of_testing_videos.txt not found; falling back to a random split.")

    items = []
    for sub, label in (("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)):
        folder = root / sub
        if not folder.is_dir():
            raise FileNotFoundError(f"Expected folder {folder}")
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in VIDEO_EXTS:
                continue
            rel = f"{sub}/{p.name}"
            # group = identity of the source video, so train/val do not share people.
            # id0_0003 -> id0 ; id0_id16_0003 -> id0 ; YouTube clips are their own group.
            group = f"yt_{p.stem}" if sub == "YouTube-real" else p.stem.split("_")[0]
            items.append(dict(path=str(p), rel=rel, label=label, group=group,
                              official_test=rel in official_test))
    return items


def index_folders(root):
    """Generic layout: root/real/**/*.mp4 and root/fake/**/*.mp4"""
    root = Path(root)
    items = []
    for sub, label in (("real", 0), ("fake", 1)):
        folder = root / sub
        if not folder.is_dir():
            raise FileNotFoundError(f"Expected folder {folder}")
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() in VIDEO_EXTS:
                rel = p.relative_to(root).as_posix()
                items.append(dict(path=str(p), rel=rel, label=label, group=rel, official_test=False))
    return items


def make_splits(items, seed, val_frac=0.15, test_frac=0.15):
    """Split by VIDEO (or by identity group where available) - never by frame."""
    rng = random.Random(seed)
    if any(i["official_test"] for i in items):
        test = [i for i in items if i["official_test"]]
        rest = [i for i in items if not i["official_test"]]
        groups = sorted({i["group"] for i in rest})
        rng.shuffle(groups)
        target = int(round(len(rest) * val_frac / (1 - test_frac)))
        by_group = {}
        for i in rest:
            by_group.setdefault(i["group"], []).append(i)
        val, train = [], []
        for g in groups:
            (val if len(val) < target else train).extend(by_group[g])
        return {"train": train, "val": val, "test": test}

    # stratified 70/15/15 by video
    splits = {"train": [], "val": [], "test": []}
    for label in (0, 1):
        vids = [i for i in items if i["label"] == label]
        rng.shuffle(vids)
        n_test = int(round(len(vids) * test_frac))
        n_val = int(round(len(vids) * val_frac))
        splits["test"] += vids[:n_test]
        splits["val"] += vids[n_test:n_test + n_val]
        splits["train"] += vids[n_test + n_val:]
    return splits


def cache_name(rel):
    return rel.replace("/", "__").replace("\\", "__") + ".pt"


# --------------------------------------------------------------------------- #
# Frame sampling, face cropping, CNN features
# --------------------------------------------------------------------------- #
def _resize_max_side(frame, max_side):
    import cv2
    h, w = frame.shape[:2]
    s = max(h, w)
    if max_side and s > max_side:
        scale = max_side / s
        frame = cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return frame


def sample_frames(path, n, max_side=640):
    """n frames spread uniformly over the video, RGB, longest side <= max_side."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total > 0:
        wanted = set(np.linspace(0, total - 1, n).round().astype(int).tolist())
        last = max(wanted)
        idx = 0
        while idx <= last:
            if not cap.grab():
                break
            if idx in wanted:
                ok, f = cap.retrieve()
                if ok:
                    frames.append(_resize_max_side(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), max_side))
            idx += 1
    else:  # frame count unknown: read everything, then subsample
        allf = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            allf.append(f)
        if allf:
            frames = [_resize_max_side(cv2.cvtColor(allf[i], cv2.COLOR_BGR2RGB), max_side)
                      for i in np.linspace(0, len(allf) - 1, n).round().astype(int)]
    cap.release()
    while frames and len(frames) < n:  # pad short videos by repeating the last frame
        frames.append(frames[-1])
    return frames


def center_crop_tensor(frame, size=224):
    """Fallback when MTCNN finds no face: centre square crop, 0-255 float CHW."""
    h, w, _ = frame.shape
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    t = torch.from_numpy(np.ascontiguousarray(frame[y:y + s, x:x + s])).permute(2, 0, 1).float().unsqueeze(0)
    return torch.nn.functional.interpolate(t, size=(size, size), mode="bilinear",
                                           align_corners=False)[0]


def crop_faces(mtcnn, frames):
    from PIL import Image
    pil = [Image.fromarray(f) for f in frames]
    try:
        faces = mtcnn(pil)  # batched; frames of one video share a size
    except Exception:
        faces = [mtcnn(im) for im in pil]
    out, last_good, n_missing = [], None, 0
    for f, frame in zip(faces, frames):
        if f is None:
            n_missing += 1
            f = last_good if last_good is not None else center_crop_tensor(frame)
        else:
            last_good = f
        out.append(f)
    return torch.stack(out), n_missing  # (N,3,224,224), values 0..255


BACKBONES = {"resnet50": 2048, "mobilenet_v2": 1280}  # name -> feature size per frame


def build_backbone(name, device):
    """Frozen ImageNet CNN with the classification layer removed (outputs pooled features)."""
    import torchvision
    if name == "resnet50":
        net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        net.fc = nn.Identity()                      # -> 2048-d
    elif name == "mobilenet_v2":
        net = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2)
        net.classifier = nn.Identity()              # global-avg-pooled features -> 1280-d
    else:
        raise ValueError(f"unknown backbone {name}")
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval().to(device)


class FeatureExtractor:
    """frames -> MTCNN faces -> frozen CNN features. Shared by `extract` and `predict`."""

    def __init__(self, device, backbone="mobilenet_v2"):
        from facenet_pytorch import MTCNN
        self.device = device
        self.mtcnn = MTCNN(image_size=224, margin=20, select_largest=True, post_process=False, device=device)
        self.cnn = build_backbone(backbone, device)
        self.mean, self.std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    @torch.no_grad()
    def __call__(self, video_path, n_frames, max_side=640):
        frames = sample_frames(video_path, n_frames, max_side)
        if not frames:
            return None, 0
        faces, n_missing = crop_faces(self.mtcnn, frames)
        x = (faces.to(self.device) / 255.0 - self.mean) / self.std
        return self.cnn(x).cpu(), n_missing  # (N, feat_dim)


def cache_meta(cache):
    """Backbone/feature info of a cache dir (caches made before meta.json existed are ResNet50)."""
    f = Path(cache) / "meta.json"
    if f.exists():
        return json.load(open(f))
    return {"backbone": "resnet50", "feat_dim": 2048}


def get_device(cpu_flag=False):
    return torch.device("cuda" if torch.cuda.is_available() and not cpu_flag else "cpu")


def cmd_extract(args):
    from tqdm import tqdm

    device = get_device(args.cpu)
    print(f"Feature extraction on {device} with {torch.get_num_threads()} threads", flush=True)
    items = index_celebdf(args.root) if args.dataset == "celebdf" else index_folders(args.root)
    print(f"Found {len(items)} videos "
          f"({sum(i['label'] == 0 for i in items)} real / {sum(i['label'] == 1 for i in items)} fake)", flush=True)

    cache = Path(args.cache)
    feat_dir = cache / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    # one backbone per cache dir: refuse to mix feature types
    meta_file = cache / "meta.json"
    meta = {"backbone": args.backbone, "feat_dim": BACKBONES[args.backbone], "frames": args.frames}
    if meta_file.exists() or any(feat_dir.glob("*.pt")):
        old = cache_meta(cache)
        if old["backbone"] != args.backbone:
            raise SystemExit(f"{cache} holds {old['backbone']} features; use a different --cache for {args.backbone}")
    json.dump(meta, open(meta_file, "w"), indent=1)
    print(f"Backbone: {args.backbone} ({meta['feat_dim']}-d per frame)")

    split_file = cache / "splits.json"
    if not split_file.exists() and args.splits_from:
        import shutil
        shutil.copy(args.splits_from, split_file)  # identical splits across backbones
        print(f"Copied splits from {args.splits_from}")
    if split_file.exists():
        print(f"Keeping existing splits in {split_file}")
        splits = json.load(open(split_file))
    else:
        splits = make_splits(items, args.seed)
        splits = {k: [dict(rel=i["rel"], label=i["label"]) for i in v] for k, v in splits.items()}
        json.dump(splits, open(split_file, "w"), indent=1)
    for k, v in splits.items():
        print(f"  {k:5s}: {len(v):4d} videos ({sum(i['label'] for i in v)} fake)")

    if args.limit:  # quick sanity pass on a subset spread over the classes
        rng = random.Random(0)
        items = rng.sample(items, min(args.limit, len(items)))

    fx = FeatureExtractor(device, args.backbone)
    failed, missing_total, done, t0 = [], 0, 0, time.time()
    for k, it in enumerate(tqdm(items, desc="videos", mininterval=10)):
        out = feat_dir / cache_name(it["rel"])
        if out.exists():
            continue
        try:
            feats, n_missing = fx(it["path"], args.frames, args.max_side)
        except Exception as ex:  # corrupt video etc.
            feats, n_missing = None, 0
            print(f"ERROR {it['rel']}: {ex}", flush=True)
        if feats is None:
            failed.append(it["rel"])
            continue
        missing_total += n_missing
        done += 1
        # fp16 halves disk use; write to temp then rename so an interrupted run never leaves a half file
        tmp = out.with_suffix(".tmp")
        torch.save({"feat": feats.half(), "label": it["label"], "rel": it["rel"],
                    "no_face_frames": n_missing, "backbone": args.backbone}, tmp)
        os.replace(tmp, out)
        if done % 50 == 0:
            el = time.time() - t0
            print(f"[{k + 1}/{len(items)}] extracted {done} new videos, {el / done:.1f}s/video, "
                  f"no-face frames so far {missing_total}/{done * args.frames}", flush=True)

    print(f"Done. Newly extracted: {done}. Frames with no detected face (filled): "
          f"{missing_total}/{max(done, 1) * args.frames}", flush=True)
    if failed:
        print(f"{len(failed)} unreadable videos skipped: {failed}")


# --------------------------------------------------------------------------- #
# Cached-feature dataset (kept fully in RAM: ~1.2k videos x 16 x 2048 fp16 ~ 80 MB)
# --------------------------------------------------------------------------- #
class FeatureDataset(Dataset):
    def __init__(self, cache, split):
        cache = Path(cache)
        splits = json.load(open(cache / "splits.json"))
        names = splits[split] if split != "all" else [i for v in splits.values() for i in v]
        self.feats, self.labels, self.rels = [], [], []
        for i in names:
            f = cache / "features" / cache_name(i["rel"])
            if f.exists():
                self.feats.append(torch.load(f, map_location="cpu")["feat"])
                self.labels.append(i["label"])
                self.rels.append(i["rel"])
        if not self.feats:
            raise RuntimeError(f"No cached features for split '{split}' in {cache}")
        missing = len(names) - len(self.feats)
        if missing:
            print(f"WARNING: {missing} videos of split '{split}' have no cached features")

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, idx):
        return self.feats[idx].float(), torch.tensor(float(self.labels[idx]))


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class VQC(nn.Module):
    """AngleEmbedding -> BasicEntanglerLayers -> <Z> on every qubit."""

    def __init__(self, n_qubits, n_layers, device_name="default.qubit"):
        super().__init__()
        import pennylane as qml
        dev = qml.device(device_name, wires=n_qubits)
        diff_method = "backprop" if device_name == "default.qubit" else "adjoint"

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

        # small initial angles: circuit starts near identity -> milder barren plateau
        def init(t):
            return nn.init.normal_(t, mean=0.0, std=0.1)

        self.layer = qml.qnn.TorchLayer(circuit, {"weights": (n_layers, n_qubits)}, init_method=init)

    def forward(self, x):
        return self.layer(x).float()


class QLSTMCell(nn.Module):
    """LSTM cell whose four gates are each computed by a variational quantum circuit."""

    def __init__(self, input_size, hidden_size, n_qubits=4, n_layers=2, device_name="default.qubit"):
        super().__init__()
        self.hidden_size = hidden_size
        self.down = nn.Linear(input_size + hidden_size, n_qubits)
        self.vqc = nn.ModuleDict({g: VQC(n_qubits, n_layers, device_name) for g in "fiuo"})
        self.up = nn.ModuleDict({g: nn.Linear(n_qubits, hidden_size) for g in "fiuo"})

    def forward(self, x, state):
        h, c = state
        q_in = torch.tanh(self.down(torch.cat([x, h], dim=1))) * (math.pi / 2)  # angles in [-pi/2, pi/2]
        f = torch.sigmoid(self.up["f"](self.vqc["f"](q_in)))   # forget gate
        i = torch.sigmoid(self.up["i"](self.vqc["i"](q_in)))   # input gate
        g = torch.tanh(self.up["u"](self.vqc["u"](q_in)))      # update / candidate
        o = torch.sigmoid(self.up["o"](self.vqc["o"](q_in)))   # output gate
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


class TemporalDetector(nn.Module):
    def __init__(self, kind="qlstm", feat_dim=2048, reduced=16, hidden=16,
                 n_qubits=4, n_layers=2, device_name="default.qubit", dropout=0.3):
        super().__init__()
        self.kind, self.hidden = kind, hidden
        self.reduce = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, reduced), nn.ReLU())
        if kind == "qlstm":
            self.cell = QLSTMCell(reduced, hidden, n_qubits, n_layers, device_name)
        elif kind == "lstm":
            self.rnn = nn.LSTM(reduced, hidden, batch_first=True)
        elif kind == "gru":
            self.rnn = nn.GRU(reduced, hidden, batch_first=True)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):  # x: (B, T, 2048)
        z = self.reduce(x)
        if self.kind == "qlstm":
            B, T, _ = z.shape
            h = z.new_zeros(B, self.hidden)
            c = z.new_zeros(B, self.hidden)
            for t in range(T):
                h, c = self.cell(z[:, t], (h, c))
        else:
            _, hn = self.rnn(z)
            h = (hn[0] if isinstance(hn, tuple) else hn)[-1]
        return self.head(h).squeeze(-1)  # logits


def model_config(args):
    return dict(kind=args.model, reduced=args.reduced, hidden=args.hidden,
                n_qubits=args.n_qubits, n_layers=args.n_layers, device_name=args.qdevice,
                dropout=args.dropout)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def temporal_params(m):
    """Parameters excluding the shared 2048->reduced projection (fair size comparison)."""
    return count_params(m) - count_params(m.reduce)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(labels, probs, threshold=0.5):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
    labels, probs = np.asarray(labels), np.asarray(probs)
    preds = (probs >= threshold).astype(int)
    auc = roc_auc_score(labels, probs) if len(set(labels.tolist())) > 1 else float("nan")
    return dict(acc=float(accuracy_score(labels, preds)),
                bacc=float(balanced_accuracy_score(labels, preds)),
                auc=float(auc), f1=float(f1_score(labels, preds, zero_division=0)),
                threshold=float(threshold), n=int(len(labels)))


def tune_threshold(labels, probs):
    """Threshold maximising F1 on the given (validation) predictions."""
    from sklearn.metrics import f1_score
    labels, probs = np.asarray(labels), np.asarray(probs)
    best_t, best_f1 = 0.5, -1.0
    for t in np.unique(np.concatenate([probs, [0.5]])):
        f1 = f1_score(labels, (probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


# --------------------------------------------------------------------------- #
# Training / evaluation
# --------------------------------------------------------------------------- #
def run_epoch(model, loader, criterion, device, optimizer=None, desc=""):
    from tqdm import tqdm
    train = optimizer is not None
    model.train(train)
    total, labels, probs = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, desc=desc, leave=False, mininterval=30):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(y)
            labels += y.long().tolist()
            probs += torch.sigmoid(logits).detach().cpu().tolist()
    return total / len(loader.dataset), labels, probs


def pick_device(model_kind, cpu_flag=False):
    # PennyLane's simulators run on CPU; keep the QLSTM there.
    if model_kind == "qlstm" or cpu_flag or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


def default_run_dir(args, backbone):
    name = f"{args.model}_h{args.hidden}_s{args.seed}"
    if args.tag:
        name += f"_{args.tag}"
    return Path("runs") / backbone / name


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = TemporalDetector(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def cmd_train(args):
    set_seed(args.seed)
    device = pick_device(args.model, args.cpu)
    train_ds, val_ds = FeatureDataset(args.cache, "train"), FeatureDataset(args.cache, "val")
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)

    n_pos = sum(train_ds.labels)
    n_neg = len(train_ds.labels) - n_pos
    pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=device)  # balance real vs fake
    backbone = cache_meta(args.cache)["backbone"]
    feat_dim = int(train_ds.feats[0].shape[-1])
    out = Path(args.out) if args.out else default_run_dir(args, backbone)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{out.name}] train={len(train_ds)} (real {n_neg}, fake {n_pos}), val={len(val_ds)}, "
          f"pos_weight={pos_weight.item():.3f}, device={device}", flush=True)

    cfg = model_config(args)
    cfg["feat_dim"] = feat_dim
    model = TemporalDetector(**cfg).to(device)
    print(f"Backbone {backbone} ({feat_dim}-d) | model {args.model}: {count_params(model):,} trainable params "
          f"({temporal_params(model):,} excluding the {feat_dim}->{args.reduced} projection)", flush=True)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_auc, bad_epochs, history, epoch_times = -1.0, 0, [], []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_y, tr_p = run_epoch(model, train_dl, criterion, device, optimizer, f"train {epoch}")
        va_loss, va_y, va_p = run_epoch(model, val_dl, criterion, device, None, f"val {epoch}")
        epoch_times.append(time.time() - t0)
        tr_m, va_m = compute_metrics(tr_y, tr_p), compute_metrics(va_y, va_p)
        history.append(dict(epoch=epoch, train_loss=tr_loss, val_loss=va_loss, train=tr_m, val=va_m,
                            seconds=epoch_times[-1]))
        print(f"epoch {epoch:2d} | {epoch_times[-1]:6.1f}s | train loss {tr_loss:.4f} auc {tr_m['auc']:.3f} "
              f"| val loss {va_loss:.4f} acc {va_m['acc']:.3f} auc {va_m['auc']:.3f} f1 {va_m['f1']:.3f}",
              flush=True)
        if va_m["auc"] > best_auc:
            best_auc, bad_epochs = va_m["auc"], 0
            threshold = tune_threshold(va_y, va_p)
            torch.save({"state_dict": model.state_dict(), "config": cfg, "epoch": epoch, "backbone": backbone,
                        "val": va_m, "threshold": threshold, "cache": str(args.cache)}, out / "best.pt")
        else:
            bad_epochs += 1
        json.dump(history, open(out / "history.json", "w"), indent=1)
        if args.patience and bad_epochs >= args.patience:
            print(f"Early stopping: no val AUC gain for {args.patience} epochs", flush=True)
            break

    # score the best checkpoint on the held-out test split
    model, ckpt = load_model(out / "best.pt", device)
    test_ds = FeatureDataset(args.cache, "test")
    _, te_y, te_p = run_epoch(model, DataLoader(test_ds, batch_size=args.batch_size),
                              nn.BCEWithLogitsLoss(), device, None, "test")
    summary = dict(
        run=out.name, backbone=backbone, feat_dim=feat_dim,
        model=args.model, hidden=args.hidden, seed=args.seed, tag=args.tag,
        params=count_params(model), temporal_params=temporal_params(model),
        best_epoch=ckpt["epoch"], epochs_run=len(history), sec_per_epoch=float(np.mean(epoch_times)),
        val=ckpt["val"], threshold=ckpt["threshold"],
        test_at_0_5=compute_metrics(te_y, te_p, 0.5),
        test_at_val_threshold=compute_metrics(te_y, te_p, ckpt["threshold"]),
    )
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    json.dump(dict(rels=test_ds.rels, labels=te_y, probs=te_p), open(out / "test_predictions.json", "w"))
    t5, tv = summary["test_at_0_5"], summary["test_at_val_threshold"]
    print(f"[{out.name}] best epoch {ckpt['epoch']} val AUC {best_auc:.4f} | TEST auc {t5['auc']:.4f} "
          f"acc@0.5 {t5['acc']:.4f} f1@0.5 {t5['f1']:.4f} | acc@{tv['threshold']:.2f} {tv['acc']:.4f} "
          f"f1 {tv['f1']:.4f}", flush=True)


def cmd_eval(args):
    ckpt = torch.load(args.ckpt, map_location="cpu")
    device = pick_device(ckpt["config"]["kind"], args.cpu)
    model, ckpt = load_model(args.ckpt, device)
    ds = FeatureDataset(args.cache, args.split)
    loss, y, p = run_epoch(model, DataLoader(ds, batch_size=args.batch_size), nn.BCEWithLogitsLoss(),
                           device, None, "eval")
    m5, mt = compute_metrics(y, p, 0.5), compute_metrics(y, p, ckpt.get("threshold", 0.5))
    print(f"{ckpt['config']['kind']} on {args.cache} [{args.split}] (trained on {ckpt.get('cache')}, "
          f"best epoch {ckpt.get('epoch')}), n={m5['n']} ({sum(y)} fake), loss={loss:.4f}")
    for m in (m5, mt):
        print(f"  threshold {m['threshold']:.3f}: acc={m['acc']:.4f} bacc={m['bacc']:.4f} "
              f"auc={m['auc']:.4f} f1={m['f1']:.4f}")
    if args.save:
        json.dump(dict(at_0_5=m5, at_val_threshold=mt, loss=loss, ckpt=args.ckpt, cache=args.cache,
                       split=args.split, rels=ds.rels, labels=y, probs=p), open(args.save, "w"), indent=1)


def cmd_predict(args):
    device = get_device(args.cpu)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model, ckpt = load_model(args.ckpt, pick_device(ckpt["config"]["kind"], args.cpu))
    fx = FeatureExtractor(device, ckpt.get("backbone", "resnet50"))
    for video in args.videos:
        feats, n_missing = fx(video, args.frames)
        if feats is None:
            print(f"{video}: could not read video")
            continue
        with torch.no_grad():
            # match the cached-feature path exactly (fp16 round trip)
            p = torch.sigmoid(model(feats.half().float().unsqueeze(0))).item()
        thr = ckpt.get("threshold", 0.5)
        verdict = "FAKE" if p >= thr else "REAL"
        print(f"{video}: P(fake)={p:.4f} -> {verdict} (threshold {thr:.3f}; "
              f"{n_missing}/{args.frames} frames without a detected face)")


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def cmd_report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    runs = sorted(Path(args.runs).glob("**/summary.json"))
    if not runs:
        raise SystemExit(f"No finished runs under {args.runs}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    groups = {}
    for f in runs:
        s = json.load(open(f))
        key = f"{s['model']}_h{s['hidden']}" + (f"_{s['tag']}" if s.get("tag") else "")
        s["dir"] = f.parent
        groups.setdefault(key, []).append(s)

    def ms(vals):
        vals = np.asarray(vals, dtype=float)
        return f"{vals.mean():.3f} ± {vals.std(ddof=1) if len(vals) > 1 else 0.0:.3f}"

    order = sorted(groups, key=lambda k: (not k.startswith("qlstm"), k))
    header = ["model", "seeds", "temporal params", "sec/epoch", "val AUC", "test AUC",
              "test acc@0.5", "test bacc@0.5", "test F1@0.5", "test acc@thr", "test F1@thr"]
    rows, csv_rows = [], [",".join(["model", "seed", "temporal_params", "sec_per_epoch", "best_epoch",
                                    "val_auc", "test_auc", "test_acc", "test_bacc", "test_f1",
                                    "threshold", "test_acc_thr", "test_f1_thr"])]
    for k in order:
        g = groups[k]
        rows.append([k, str(len(g)), str(g[0]["temporal_params"]), f"{np.mean([s['sec_per_epoch'] for s in g]):.1f}",
                     ms([s["val"]["auc"] for s in g]),
                     ms([s["test_at_0_5"]["auc"] for s in g]),
                     ms([s["test_at_0_5"]["acc"] for s in g]),
                     ms([s["test_at_0_5"]["bacc"] for s in g]),
                     ms([s["test_at_0_5"]["f1"] for s in g]),
                     ms([s["test_at_val_threshold"]["acc"] for s in g]),
                     ms([s["test_at_val_threshold"]["f1"] for s in g])])
        for s in g:
            t, tv = s["test_at_0_5"], s["test_at_val_threshold"]
            csv_rows.append(",".join(str(v) for v in [
                k, s["seed"], s["temporal_params"], f"{s['sec_per_epoch']:.2f}", s["best_epoch"],
                f"{s['val']['auc']:.4f}", f"{t['auc']:.4f}", f"{t['acc']:.4f}", f"{t['bacc']:.4f}",
                f"{t['f1']:.4f}", f"{s['threshold']:.4f}", f"{tv['acc']:.4f}", f"{tv['f1']:.4f}"]))

    first = groups[order[0]][0]
    n_test = first["test_at_0_5"]["n"]
    backbones = sorted({s.get("backbone", "resnet50") for g in groups.values() for s in g})
    fd = first.get("feat_dim", 2048)
    red = first["params"] - first["temporal_params"]  # = feat_dim*reduced + reduced
    md = ["# Results", "",
          f"Backbone: {', '.join(backbones)} (frozen, ImageNet). "
          f"Celeb-DF test split (n = {n_test} videos). Mean ± sample std over seeds. "
          f"'temporal params' excludes the shared {fd}→16 projection ({red:,} params). "
          "'thr' = decision threshold tuned for F1 on the validation split.", "",
          "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "results.csv").write_text("\n".join(csv_rows) + "\n", encoding="utf-8")

    # ROC curves on the test split (one line per seed, one colour per model)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    plt.figure(figsize=(5.5, 5))
    for ci, k in enumerate(order):
        for si, s in enumerate(groups[k]):
            pred = json.load(open(s["dir"] / "test_predictions.json"))
            fpr, tpr, _ = roc_curve(pred["labels"], pred["probs"])
            plt.plot(fpr, tpr, color=colors[ci % len(colors)], alpha=0.8, lw=1.4,
                     label=f"{k} (AUC {np.mean([x['test_at_0_5']['auc'] for x in groups[k]]):.3f})"
                     if si == 0 else None)
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"ROC on Celeb-DF test split ({', '.join(backbones)})")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "roc_test.png", dpi=150)
    plt.close()

    # training curves per model
    for k in order:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        for si, s in enumerate(groups[k]):
            h = json.load(open(s["dir"] / "history.json"))
            ep = [e["epoch"] for e in h]
            c = colors[si % len(colors)]
            a1.plot(ep, [e["train_loss"] for e in h], color=c, lw=1.2, label=f"train s{s['seed']}")
            a1.plot(ep, [e["val_loss"] for e in h], color=c, lw=1.2, ls="--", label=f"val s{s['seed']}")
            a2.plot(ep, [e["train"]["auc"] for e in h], color=c, lw=1.2, label=f"train s{s['seed']}")
            a2.plot(ep, [e["val"]["auc"] for e in h], color=c, lw=1.2, ls="--", label=f"val s{s['seed']}")
        a1.set(title=f"{k}: loss", xlabel="epoch", ylabel="BCE loss")
        a2.set(title=f"{k}: AUC", xlabel="epoch", ylabel="AUC")
        a1.legend(fontsize=7)
        a2.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"curves_{k}.png", dpi=130)
        plt.close(fig)

    print((out / "results.md").read_text(encoding="utf-8"))
    print(f"Wrote {out / 'results.md'}, results.csv, roc_test.png and curves_*.png")


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #
def cmd_selftest(args):
    """No data needed: checks the PennyLane/torch wiring and times one training step."""
    B, T = args.batch_size, args.frames
    x = torch.randn(B, T, BACKBONES[args.backbone])
    y = torch.randint(0, 2, (B,)).float()
    configs = [("qlstm", "default.qubit"), ("qlstm", "lightning.qubit"), ("lstm", None), ("gru", None)]
    for kind, qdev in configs:
        set_seed(0)
        args.model = kind
        if qdev:
            args.qdevice = qdev
        try:
            model = TemporalDetector(**model_config(args), feat_dim=BACKBONES[args.backbone])
        except Exception as ex:
            print(f"{kind:5s} {qdev or '':16s}: unavailable ({ex.__class__.__name__}: {ex})")
            continue
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        times = []
        for _ in range(args.repeats):
            t0 = time.time()
            opt.zero_grad()
            loss = nn.BCEWithLogitsLoss()(model(x), y)
            loss.backward()
            opt.step()
            times.append(time.time() - t0)
        msg = (f"{kind:5s} {qdev or '':16s}: temporal params={temporal_params(model):,}  loss={loss.item():.4f}  "
               f"train step for batch {B}x{T} = {min(times):.2f}s")
        if kind == "qlstm":
            grads = [p.grad.abs().mean().item() for n, p in model.named_parameters()
                     if "vqc" in n and p.grad is not None]
            msg += f"  mean|grad| VQC = {np.mean(grads) if grads else 0:.2e}"
            assert grads and np.mean(grads) > 0, "VQC weights received no gradient"
        print(msg, flush=True)


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def model_args(sp):
        sp.add_argument("--model", choices=["qlstm", "lstm", "gru"], default="qlstm")
        sp.add_argument("--reduced", type=int, default=16)
        sp.add_argument("--hidden", type=int, default=16)
        sp.add_argument("--n-qubits", dest="n_qubits", type=int, default=4)
        sp.add_argument("--n-layers", dest="n_layers", type=int, default=2)
        sp.add_argument("--qdevice", default="default.qubit",
                        help="PennyLane device: default.qubit (backprop) or lightning.qubit (adjoint)")
        sp.add_argument("--dropout", type=float, default=0.3)

    e = sub.add_parser("extract", help="frames -> faces -> ResNet50 features (cached, resumable)")
    e.add_argument("--dataset", choices=["celebdf", "folders"], required=True)
    e.add_argument("--root", required=True)
    e.add_argument("--cache", required=True)
    e.add_argument("--frames", type=int, default=16)
    e.add_argument("--backbone", choices=sorted(BACKBONES), default="mobilenet_v2",
                   help="frozen ImageNet CNN used for per-frame features")
    e.add_argument("--splits-from", dest="splits_from",
                   help="copy splits.json from another cache so backbones share identical splits")
    e.add_argument("--max-side", dest="max_side", type=int, default=640,
                   help="downscale frames so the longest side is at most this before face detection")
    e.add_argument("--limit", type=int, default=0, help="only process a random subset (sanity check)")
    e.add_argument("--seed", type=int, default=42, help="seed of the train/val split")
    e.add_argument("--cpu", action="store_true")

    t = sub.add_parser("train")
    t.add_argument("--cache", required=True)
    t.add_argument("--out", help="run directory (default runs/<model>_h<hidden>_s<seed>[_tag])")
    t.add_argument("--tag", default="")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch-size", dest="batch_size", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    t.add_argument("--patience", type=int, default=5, help="early stopping (0 = off)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--cpu", action="store_true")
    model_args(t)

    for name, default_split in (("eval", "test"), ("cross", "all")):
        v = sub.add_parser(name, help="evaluate a checkpoint" if name == "eval"
                           else "cross-dataset: evaluate on every video of another cache")
        v.add_argument("--ckpt", required=True)
        v.add_argument("--cache", required=True)
        v.add_argument("--split", choices=["train", "val", "test", "all"], default=default_split)
        v.add_argument("--batch-size", dest="batch_size", type=int, default=16)
        v.add_argument("--save", help="write metrics + predictions JSON here")
        v.add_argument("--cpu", action="store_true")

    pr = sub.add_parser("predict", help="P(fake) for video files")
    pr.add_argument("--ckpt", required=True)
    pr.add_argument("videos", nargs="+")
    pr.add_argument("--frames", type=int, default=16)
    pr.add_argument("--cpu", action="store_true")

    r = sub.add_parser("report", help="aggregate runs into tables and plots")
    r.add_argument("--runs", default="runs")
    r.add_argument("--out", default="results")

    s = sub.add_parser("selftest")
    s.add_argument("--batch-size", dest="batch_size", type=int, default=8)
    s.add_argument("--frames", type=int, default=16)
    s.add_argument("--repeats", type=int, default=2)
    s.add_argument("--backbone", choices=sorted(BACKBONES), default="mobilenet_v2")
    model_args(s)

    args = p.parse_args()
    {"extract": cmd_extract, "train": cmd_train, "eval": cmd_eval, "cross": cmd_eval,
     "predict": cmd_predict, "report": cmd_report, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
