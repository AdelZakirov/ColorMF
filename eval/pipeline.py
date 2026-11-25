"""Evaluate records independently of their producer or checkpoint runner."""

from __future__ import annotations

import os

from concurrent.futures import ThreadPoolExecutor

from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
from time import perf_counter

import numpy as np

from .config import EvalConfig
from ._parallel import ordered_map
from .data import ImageRecord, discover, load_rgb, validate_pair
from .metrics.color import colorfulness, delta_e00_lab, to_lab
from .fid_cache import DECODER_PROTOCOL, cache_metadata, load_statistics, save_statistics
from .metrics.fid import FIDMetric, frechet_distance
from .metrics.lpips import LPIPSMetric
from .metrics.pixel import psnr, ssim


def _means(rows: Iterable[dict]) -> dict:
    values = defaultdict(list)
    for row in rows:
        for name, value in row.items():
            if value is not None:
                values[name].append(value)
    return {name: float(np.mean(values[name])) for name in sorted(values)}


def _versions() -> dict:
    result = {}
    for package in ("numpy", "Pillow", "opencv-python-headless", "scikit-image", "scipy", "torch",
                    "torchvision", "lpips", "pytorch-fid", "PyYAML"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


class _DecodeCache:
    """Decode each file once per evaluation: the CPU, LPIPS and FID passes share uint8 copies
    (~200 KB per 256 px image). A cached image is returned as ``uint8 / 255`` in float32,
    bit-identical to ``load_rgb``, which computes exactly that from the decoded 8-bit pixels."""

    def __init__(self, config: EvalConfig, decoded: dict[str, np.ndarray] | None = None):
        self.config = config
        # Optional uint8 images the producer already holds (e.g. predictions it just wrote as
        # lossless PNG), keyed by path: their files are then never read back.
        # Shared, not copied: a concurrent producer may keep adding entries.
        self.store: dict[str, np.ndarray] = {} if decoded is None or config.resize else decoded
        # COLORMF_EVAL_NO_DECODE_CACHE=1: keep nothing (each pass re-reads the files). The cache
        # holds every image of the evaluation (~30 GB for val50k with two samples); results are
        # identical either way.
        self.keep = os.environ.get("COLORMF_EVAL_NO_DECODE_CACHE") != "1"

    def __call__(self, path) -> np.ndarray:
        cached = self.store.get(str(path))
        if cached is not None:
            return cached.astype(np.float32) / 255.0
        image = load_rgb(path, self.config.resize, resize_backend=self.config.resize_backend)
        if self.keep:
            self.store[str(path)] = np.rint(image * 255.0).astype(np.uint8)
        return image


def _load_record(record: ImageRecord, config: EvalConfig,
                 load: Callable | None = None) -> tuple[np.ndarray, list[np.ndarray]]:
    if load is None:
        load = lambda path: load_rgb(path, config.resize, resize_backend=config.resize_backend)  # noqa: E731
    target = load(record.ground_truth)
    predictions = [load(sample.path) for sample in record.samples]
    for prediction in predictions:
        try:
            validate_pair(prediction, target)
        except ValueError as error:
            raise ValueError(f"image {record.image_id!r}: {error}") from error
    return target, predictions


def _gpu_pixel_metrics(items: list[tuple[np.ndarray, list[np.ndarray]]],
                       config: EvalConfig) -> list[dict[str, list[float]]] | None:
    """PSNR, SSIM and CIEDE2000 on the GPU (eval.metrics.gpu: PSNR bit-identical to
    scikit-image, SSIM/CIEDE2000 within ~1e-7 relative) for several images at once; each
    item is (target, predictions). Values do not depend on how images are batched.
    None on CPU devices."""
    wanted = [name for name in ("psnr", "ssim", "delta_e00") if name in config.metrics]
    if not wanted or not str(config.device).startswith("cuda"):
        return None
    import torch
    from .metrics import gpu
    shapes = {target.shape for target, _ in items}
    if len(shapes) > 1:  # mixed sizes: one image at a time
        return [result for item in items for result in _gpu_pixel_metrics([item], config)]
    if "ssim" in wanted and min(next(iter(shapes))[:2]) < 11:
        raise ValueError("SSIM requires images at least 11x11 for the fixed protocol")
    owner = [index for index, (_, predictions) in enumerate(items) for _ in predictions]
    with torch.no_grad():
        device = torch.device(config.device)
        stacked = torch.from_numpy(np.stack([p for _, predictions in items for p in predictions])).to(device)
        targets = torch.from_numpy(np.stack([target for target, _ in items])).to(device)
        index = torch.tensor(owner, device=device)
        reference = targets.index_select(0, index)
        out = {}
        if "psnr" in wanted:
            out["psnr"] = gpu.psnr(stacked, reference)
        if "ssim" in wanted:
            out["ssim"] = gpu.ssim(stacked, targets, owner=index)
        if "delta_e00" in wanted:
            out["delta_e00"] = gpu.delta_e00(stacked, gpu.rgb_to_lab(targets).index_select(0, index))
    results = [{name: [] for name in out} for _ in items]
    for position, item_index in enumerate(owner):
        for name, values in out.items():
            results[item_index][name].append(float(values[position]))
    return results


def _evaluate_image(record: ImageRecord, config: EvalConfig,
                    load: Callable | None = None, loaded=None,
                    gpu_values: dict[str, list[float]] | None = None) -> tuple[dict, list[dict]]:
    target, predictions = loaded if loaded is not None else _load_record(record, config, load)

    target_colorfulness = None
    if "colorfulness" in config.metrics or "delta_colorfulness" in config.metrics:
        target_colorfulness = colorfulness(target, config.colorfulness_variant)
    sample_metrics = []
    if gpu_values is None:
        batch = _gpu_pixel_metrics([(target, predictions)], config)
        gpu_values = batch[0] if batch else None
    target_lab = to_lab(target) if "delta_e00" in config.metrics and gpu_values is None else None
    for index, prediction in enumerate(predictions):
        values = {}
        if "psnr" in config.metrics:
            values["psnr"] = gpu_values["psnr"][index] if gpu_values else psnr(prediction, target)
        if "ssim" in config.metrics:
            values["ssim"] = gpu_values["ssim"][index] if gpu_values else ssim(prediction, target)
        if target_colorfulness is not None:
            cf = colorfulness(prediction, config.colorfulness_variant)
            if "colorfulness" in config.metrics:
                values.update(colorfulness=cf, colorfulness_gt=target_colorfulness)
            if "delta_colorfulness" in config.metrics:
                values.update(delta_colorfulness=abs(cf - target_colorfulness),
                              signed_delta_colorfulness=cf - target_colorfulness)
        if "delta_e00" in config.metrics:
            values["delta_e00"] = (gpu_values["delta_e00"][index] if gpu_values else
                                   delta_e00_lab(to_lab(prediction), target_lab))
        sample_metrics.append(values)

    k = len(predictions)
    pair_count = k * (k - 1) // 2
    best = {}
    if "delta_e00" in config.metrics:
        sample, values = min(zip(record.samples, sample_metrics),
                             key=lambda item: item[1]["delta_e00"])
        best["delta_e00"] = {"value": values["delta_e00"], "sample_id": sample.sample_id}

    sample_rows = [{"image_id": record.image_id, "sample_id": sample.sample_id,
                    "prediction": str(sample.path), "ground_truth": str(record.ground_truth),
                    "height": target.shape[0], "width": target.shape[1], "metrics": values}
                   for sample, values in zip(record.samples, sample_metrics)]
    image_row = {"image_id": record.image_id, "k": k,
                 "first_sample_id": record.samples[0].sample_id,
                 "mean_over_samples": _means(sample_metrics),
                 "first_sample": dict(sample_metrics[0]), "best_of_k": best,
                 "lpips_diversity": None,
                 "diversity_pairs": pair_count if "lpips" in config.metrics else None}
    return image_row, sample_rows


def _lpips_scores(records: list[ImageRecord], config: EvalConfig, metric: LPIPSMetric,
                  progress: Callable[[int, int], None] | None = None,
                  load: Callable | None = None,
                  before_image: Callable[[ImageRecord], None] | None = None) -> list[list[float]]:
    """Per record: LPIPS to GT for every sample, then every unordered sample pair."""
    # Stream ordered pairs from bounded decoded-record prefetch, retaining only
    # the queued records and a neural batch rather than the entire dataset.
    def fetch(record):
        if before_image:
            before_image(record)
        return _load_record(record, config, load)

    def pairs():
        for target, predictions in ordered_map(fetch, records, config.workers):
            yield from ((prediction, target) for prediction in predictions)
            yield from combinations(predictions, 2)

    scores = metric.iter_distances(pairs())
    out = []
    for index, record in enumerate(records, start=1):
        k = len(record.samples)
        out.append([next(scores) for _ in range(k + k * (k - 1) // 2)])
        if progress:
            progress(index, len(records))
    return out


def _assign_lpips(records: list[ImageRecord], per_record: list[list[float]],
                  image_rows: list[dict], sample_rows: list[dict]) -> None:
    samples = iter(sample_rows)
    for record, row, scores_list in zip(records, image_rows, per_record):
        scores = iter(scores_list)
        values = [next(scores) for _ in record.samples]
        for value in values:
            next(samples)["metrics"]["lpips"] = value
        row["mean_over_samples"]["lpips"] = float(np.mean(values))
        row["first_sample"]["lpips"] = values[0]
        selected = min(range(len(values)), key=values.__getitem__)
        row["best_of_k"]["lpips"] = {"value": values[selected],
                                     "sample_id": record.samples[selected].sample_id}
        if row["diversity_pairs"]:
            pair_count = row["diversity_pairs"]
            row["lpips_diversity"] = sum(next(scores) for _ in range(pair_count)) / pair_count


def _image_results(records: list[ImageRecord], config: EvalConfig,
                   before_image: Callable[[ImageRecord], None] | None = None,
                   load: Callable | None = None, chunk: int = 16):
    def fetch(record):
        if before_image:
            before_image(record)
        return record, _load_record(record, config, load)

    if not str(config.device).startswith("cuda"):
        # CPU metrics: whole per-image evaluation on the worker threads.
        def score(record):
            record, loaded = fetch(record)
            return _evaluate_image(record, config, loaded=loaded)
        yield from ordered_map(score, records, config.workers)
        return

    # GPU pixel metrics in chunks of images (few large kernels instead of ~100 tiny ones
    # per image); decoding and the remaining CPU metrics stay on the worker threads.
    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        pending = []

        def flush():
            values = _gpu_pixel_metrics([loaded for _, loaded in pending], config)
            rows = list(pool.map(lambda item: _evaluate_image(
                item[0][0], config, loaded=item[0][1], gpu_values=item[1]),
                zip(pending, values or [None] * len(pending))))
            pending.clear()
            return rows

        for item in ordered_map(fetch, records, config.workers):
            pending.append(item)
            if len(pending) == chunk:
                yield from flush()
        if pending:
            yield from flush()


def evaluate_records(records: Iterable[ImageRecord], config: EvalConfig, *,
                     lpips_metric: LPIPSMetric | None = None,
                     fid_metric: FIDMetric | None = None,
                     coverage: dict | None = None,
                     progress: Callable[[int, int], None] | None = None,
                     phase_progress: Callable[[str, int, int], None] | None = None,
                     before_image: Callable[[ImageRecord], None] | None = None,
                     decoded: dict[str, np.ndarray] | None = None,
                     concurrent_stages: bool = True) -> dict:
    """The inference stage only needs to produce these disk records.

    NFE/inference latency/throughput remain unmeasured unless a generation runner
    explicitly supplies those measurements.
    Injected neural backends are marked in the report and are not paper scores.
    A concurrent disk producer can supply before_image to wait for each record's
    atomically saved predictions before CPU scoring. Neural stages follow CPU
    scoring, when all predictions are available. The callback runs on workers.
    Evaluation wall time then includes producer readiness waits.
    """
    started = perf_counter()
    records = list(records)
    if not records or any(not record.samples for record in records):
        raise ValueError("evaluation needs nonempty records and samples")
    if len({record.image_id for record in records}) != len(records):
        raise ValueError("image IDs must be unique")
    if any(len({s.sample_id for s in record.samples}) != len(record.samples)
           for record in records):
        raise ValueError("sample IDs must be unique within each image")
    counts = [len(record.samples) for record in records]
    if len(set(counts)) > 1 and not config.allow_variable_k:
        raise ValueError("variable K requires allow_variable_k")
    if "fid" in config.metrics and len(records) < 2:
        raise ValueError("FID needs at least two ground-truth images")
    if "lpips" in config.metrics and lpips_metric is None:
        lpips_metric = LPIPSMetric(config.lpips_net, config.device, config.batch_size)
    if "fid" in config.metrics and fid_metric is None:
        fid_metric = FIDMetric(config.device, config.batch_size)
    real, real_cache, real_metadata = None, None, None
    if "fid" in config.metrics and config.fid_real_stats is not None:
        if fid_metric.injected:
            raise ValueError("GT FID disk caches require the production extractor, not an injected network")
        real_metadata = cache_metadata(records, config, fid_metric)
        if config.fid_real_stats.exists():
            real, cache_status = load_statistics(config.fid_real_stats, real_metadata)
            real_cache = {"path": str(config.fid_real_stats), "status": cache_status}
            if phase_progress:
                phase_progress("fid_real_cached", real.count, real.count)
    load = _DecodeCache(config, decoded)

    # The three stages run concurrently (threads; the GPU interleaves their kernels):
    # pixel metrics, LPIPS and FID features each stream the records in order, and a
    # concurrent producer (before_image) can still be writing later records. Each stage
    # sees the same ordered inputs and batches as when run one after another.
    def pixel_stage():
        sample_rows, image_rows = [], []
        for index, (image_row, samples) in enumerate(
                _image_results(records, config, before_image, load), start=1):
            image_rows.append(image_row)
            sample_rows.extend(samples)
            if progress and "lpips" not in config.metrics:
                progress(index, len(records))
            if phase_progress:
                phase_progress("image_metrics", index, len(records))
        return image_rows, sample_rows

    def lpips_stage():
        def lpips_progress(done, total):
            if progress:
                progress(done, total)
            if phase_progress:
                phase_progress("lpips", done, total)
        return _lpips_scores(records, config, lpips_metric, lpips_progress, load, before_image)

    def fid_images(items, phase):
        def fetch(item):
            record, path = item
            if record is not None and before_image:
                before_image(record)
            return load(path)
        for index, image in enumerate(ordered_map(fetch, items, config.workers), start=1):
            yield image
            if phase_progress:
                phase_progress(phase, index, len(items))

    def fid_stage():
        nonlocal real, real_cache
        if real is None:
            real = fid_metric.statistics(fid_images(
                [(None, record.ground_truth) for record in records], "fid_real"))
            if config.fid_real_stats is not None:
                if real_metadata != cache_metadata(records, config, fid_metric):
                    raise ValueError("GT files changed while computing FID statistics; cache was not saved")
                save_statistics(config.fid_real_stats, real, real_metadata)
                real_cache = {"path": str(config.fid_real_stats), "status": "computed"}
        items = [(record, sample.path) for record in records for sample in
                 (record.samples[:1] if config.fid_sampling == "first" else record.samples)]
        return fid_metric.statistics(fid_images(items, "fid_generated"))

    with ThreadPoolExecutor(max_workers=3 if concurrent_stages else 1) as stages:
        pixel_future = stages.submit(pixel_stage)
        lpips_future = stages.submit(lpips_stage) if "lpips" in config.metrics else None
        fid_future = stages.submit(fid_stage) if "fid" in config.metrics else None
        image_rows, sample_rows = pixel_future.result()
        if lpips_future is not None:
            _assign_lpips(records, lpips_future.result(), image_rows, sample_rows)
        generated = fid_future.result() if fid_future is not None else None

    aggregate = {scope: _means(row[scope] for row in image_rows)
                 for scope in ("mean_over_samples", "first_sample")}
    if "delta_colorfulness" in config.metrics:
        for metrics in aggregate.values():
            # Some papers instead report |mean(CF_pred) - mean(CF_GT)|.
            metrics["delta_mean_colorfulness"] = abs(metrics["signed_delta_colorfulness"])
    aggregate["stochastic"] = _means(
        {**{f"best_of_k_{name}": score["value"] for name, score in row["best_of_k"].items()},
         "lpips_diversity": row["lpips_diversity"]}
        for row in image_rows)
    if "lpips" in config.metrics:
        aggregate["stochastic"]["diversity_images"] = sum(row["lpips_diversity"] is not None
                                                          for row in image_rows)
    fid_result = None
    messages = []
    if "fid" in config.metrics:
        fid_result = {"value": frechet_distance(real, generated),
                      "real_count": real.count, "generated_count": generated.count,
                      "sampling": config.fid_sampling}
        if real_cache is not None:
            fid_result["real_statistics_cache"] = real_cache
        if min(real.count, generated.count) <= fid_metric.dims:
            messages.append("FID sample count is <= feature dimension; covariance is rank-deficient. "
                            "This small-data score is not a reliable paper comparison.")
        if config.fid_sampling == "all":
            messages.append("FID uses all generated samples against one GT per input; "
                            "counts/conditional weights differ from single-sample FID.")
        if not fid_metric.injected:
            messages.append("FID uses the pytorch-fid protocol, which differs from DDColor's "
                            "public evaluation backend. Match the target paper's protocol or "
                            "re-evaluate baseline images with this evaluator before comparing scores.")
    if min(counts) != max(counts):
        messages.append("K varies by image: best-of-K scores are not directly comparable to fixed-K runs.")
    injected = (("lpips" in config.metrics and lpips_metric.injected) or
                ("fid" in config.metrics and fid_metric.injected))
    if injected:
        messages.append("Injected neural backend(s): technical validation only, not pretrained metric scores.")
    return {
        "schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(), "versions": _versions(),
        "coverage": coverage or {"evaluated_images": len(records), "predictions": sum(counts),
                                 "k_min": min(counts), "k_max": max(counts)},
        "protocol": {
            "images": DECODER_PROTOCOL,
            "resize": "none" if config.resize is None else
                      ("OpenCV INTER_CUBIC" if config.resize_backend == "opencv" else "Pillow bicubic")
                      + ", both sets, no crop; unchanged if already at target size",
            "pixel_metrics": "RGB, data_range=1; per-image then macro average"
                             + ("; PSNR/SSIM/CIEDE2000 on GPU (eval.metrics.gpu, ~1e-7 relative to scikit-image)"
                                if str(config.device).startswith("cuda") else ""),
            "ssim": "Gaussian 11x11, sigma=1.5, population covariance, K1=.01 K2=.03",
            "colorfulness": f"RGB [0,255], {config.colorfulness_variant} opponent channels, ddof=0",
            "delta_colorfulness": "mean per-image absolute CF difference; signed difference also reported; "
                                  "delta_mean_colorfulness is abs difference of dataset means",
            "delta_e00": "sRGB -> physical CIELAB D65/2deg; kL=kC=kH=1; mean over pixels",
            "aggregation": "equal weight per input image, equal sample weight within each image",
            "best_of_k": "minimum whole-image score, independently for LPIPS and delta_e00",
            "diversity": "mean LPIPS over all unordered pairs per image, macro mean over K>=2 inputs",
            "sample_order": "sample_ids config order, otherwise lexicographic",
            "lpips": lpips_metric.protocol() if "lpips" in config.metrics else None,
            "fid": fid_metric.protocol() if "fid" in config.metrics else None,
            "injected_neural_backends": bool(injected)},
        "aggregate": aggregate, "fid": fid_result, "per_image": image_rows,
        "per_sample": sample_rows, "warnings": messages,
        "timing": {"evaluation_seconds": perf_counter() - started,
                   "evaluation_scope": "metric pipeline wall time" +
                       (", including producer readiness waits" if before_image else ""),
                   "inference": {"status": "not_measured", "nfe": None,
                                 "latency_seconds": None, "throughput_images_per_second": None}},
    }


def evaluate(config: EvalConfig, **kwargs) -> dict:
    records, coverage = discover(config)
    return evaluate_records(records, config, coverage=coverage, **kwargs)
