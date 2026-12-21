# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Inception pool3 features and paired FID on a fixed reference."""

import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DIMS = 2048
WEIGHTS = "pt_inception-2015-12-05-6726825d.pth"


def encoder(device):
    from pytorch_fid.inception import InceptionV3

    if version("pytorch-fid") != "0.3.0":
        raise ValueError("Install pytorch-fid==0.3.0 for this feature protocol")
    net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[DIMS]], use_fid_inception=True)
    path = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2":
        raise ValueError("Unexpected official FID Inception weights")
    return net.to(device).eval().requires_grad_(False)


def embed(files, net, device, batch_size, expected_size=(256, 256)):
    from torchvision.transforms.functional import to_tensor

    output = []
    with torch.inference_mode():
        for offset in range(0, len(files), batch_size):
            batch = []
            for path in files[offset : offset + batch_size]:
                with Image.open(path) as image:
                    if image.size != expected_size:
                        raise ValueError(f"Expected a {expected_size} image at {path}")
                    batch.append(to_tensor(image.convert("RGB")))
            # The official extractor performs its own bilinear resize and normalization.
            features = net(torch.stack(batch).to(device))[0].flatten(1)
            output.append(features.cpu().numpy())
    out = np.concatenate(output)
    if out.shape != (len(files), DIMS) or not np.isfinite(out).all():
        raise ValueError("Invalid Inception activations")
    return out


def real_features(path, count, net, device):
    """Extract Inception features from the prepared 256px RGB images."""
    files = sorted(
        p for p in path.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if len(files) != count:
        raise ValueError(f"Expected exactly {count} images under {path}")
    data = embed(files, net, device, batch_size=16)
    x = torch.as_tensor(data, dtype=torch.float32)
    if x.shape != (count, DIMS) or not torch.isfinite(x).all():
        raise ValueError(f"Expected {count} finite pool3 vectors with {DIMS} features each")
    return x


class FidReference:
    def __init__(self, features):
        y = np.asarray(features, dtype=np.float64)
        if y.ndim != 2 or len(y) < 2 or not np.isfinite(y).all():
            raise ValueError("FID needs at least two finite real feature vectors")
        self.mean = y.mean(axis=0)
        self.factor = (y - self.mean) / np.sqrt(len(y) - 1)
        self.trace = np.square(self.factor).sum()


class FidCohort:
    """Exact sample-covariance FID, including when the sample covariance is singular."""

    def __init__(self, features, ref):
        self.ref = ref
        self.x = np.asarray(features, dtype=np.float64) - ref.mean
        self.norms = np.einsum("ij,ij->i", self.x, self.x)
        self.projection = self.x @ ref.factor.T
        self.gram = None
        if len(self.x) <= len(ref.factor):
            self.gram = self.projection @ self.projection.T

    def score(self, indices):
        n = len(indices)
        if n < 2:
            raise ValueError("FID needs at least two generated images")
        mean_delta = self.x[indices].mean(axis=0)
        mean_sq = mean_delta @ mean_delta
        trace = (self.norms[indices].sum() - n * mean_sq) / (n - 1)
        if self.gram is not None:
            product = self.gram[np.ix_(indices, indices)]
            col = product.mean(axis=0, keepdims=True)
            product = product - col - col.T + col.mean()
        else:
            centered = self.projection[indices]
            centered = centered - centered.mean(axis=0)
            if len(centered) > centered.shape[1]:
                product = centered.T @ centered
            else:
                product = centered @ centered.T
        # The square roots of the nonzero eigenvalues are singular values of
        # the product of the generated and real sample-covariance factors.
        eig = np.linalg.eigvalsh(product / (n - 1))
        tiny = max(0.0, eig[-1]) * len(eig) * np.finfo(np.float64).eps
        cross_trace = np.sqrt(eig[eig > tiny]).sum()
        return float(max(0.0, mean_sq + trace + self.ref.trace - 2 * cross_trace))


def comparison(left, right, indices, blocks, confidence=True):
    score = left.score(indices)
    baseline = right.score(indices)
    delta = score - baseline
    row = dict(n=len(indices), fid=score, full_fid=baseline, delta=delta)
    if not confidence or len(indices) < 8:
        return row
    from scipy.stats import t

    # Paired delete-group jackknife; real reference is fixed. Use unequal-group
    # pseudovalues if the requested sample count is not divisible by blocks.
    groups = np.array_split(indices, min(len(indices) // 2, blocks))
    weights = np.array([len(g) / len(indices) for g in groups])
    pseudo = []
    for group, w in zip(groups, weights, strict=True):
        keep = np.setdiff1d(indices, group, assume_unique=True)
        sub_delta = left.score(keep) - right.score(keep)
        pseudo.append(delta + (1 - w) * (delta - sub_delta) / w)
    avg = np.dot(weights, pseudo)
    se = np.sqrt(np.dot(weights, np.square(pseudo - avg)) / (len(groups) - 1))
    radius = t.ppf(0.975, len(groups) - 1) * se
    row["paired_jackknife_95"] = [delta - radius, delta + radius]
    row["groups"] = len(groups)
    return row


def paired_fid(ref, endpoint, full, decoded_endpoint, decoded_full):
    """Each input maps seed to a pool3 vector. Missing decoded values may be absent or None."""
    seeds = sorted(full)
    if (
        len(seeds) < 2
        or endpoint.keys() != full.keys()
        or not decoded_endpoint.keys() <= full.keys()
        or not decoded_full.keys() <= full.keys()
    ):
        raise ValueError("Expected paired raw cohorts and decoded subsets")

    def cohort(features, keys):
        x = np.asarray([features[key] for key in keys], dtype=np.float64)
        if x.shape != (len(keys), DIMS) or not np.isfinite(x).all():
            raise ValueError("Invalid generated features")
        return FidCohort(x, ref)

    def compare(left, right, keys):
        if len(keys) < 2:
            return dict(n=len(keys), fid=None, full_fid=None, delta=None)
        return comparison(cohort(left, keys), cohort(right, keys), np.arange(len(keys)), 16)

    common = [
        s for s in seeds if decoded_endpoint.get(s) is not None and decoded_full.get(s) is not None
    ]
    return dict(
        raw=compare(endpoint, full, seeds), paired=compare(decoded_endpoint, decoded_full, common)
    )
