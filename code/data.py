import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def build_augmented_features(frame, feature_columns, rolling_window=100):
    """
    Append one causal rolling-volatility feature to the original inputs.

    The feature is the row-wise mean of rolling sample standard deviations
    over i1_v0 ... i1_v21.

    Statistics use current and previous observations only.
    min_periods=1 plus fillna(0) keeps warm-up inputs finite.
    """
    volume_columns = [c for c in feature_columns if c.startswith("i1_v")]
    if len(volume_columns) != 22:
        raise ValueError(
            f"Expected 22 i1_v features, found {len(volume_columns)}: {volume_columns}"
        )

    x_base = frame[feature_columns].to_numpy(dtype=np.float32, copy=True)

    rolling_vol = (
        frame[volume_columns]
        .rolling(window=rolling_window, min_periods=1)
        .std(ddof=1)
        .mean(axis=1)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )

    return np.column_stack((x_base, rolling_vol)).astype(np.float32, copy=False)


def causal_normalize(x, window=1000):
    """
    Causal expanding -> rolling z-score per feature, per sequence.

    Rows 0..window-1 use all available history (expanding).
    Rows >= window use a rolling window of `window` samples.

    Row 0 has undefined sample std; substitute 1.0 so (x - mean) / std
    is finite. It will be exactly 0 there, which is neutral for the GRU.
    """
    T, Fdim = x.shape
    min_p = max(1, min(50, T))

    df = pd.DataFrame(x)

    roll_mean = df.rolling(window, min_periods=min_p).mean().values
    roll_std = df.rolling(window, min_periods=min_p).std().values

    exp_mean = df.expanding().mean().values
    exp_std = df.expanding().std().values

    mean = np.where(np.isnan(roll_mean), exp_mean, roll_mean)
    std = np.where(np.isnan(roll_std), exp_std, roll_std)

    # Row 0 and any residual NaN get neutral substitutions.
    mean = np.where(np.isnan(mean), 0.0, mean)
    std = np.where(np.isnan(std), 1.0, std)
    std = np.maximum(std, 1e-6)

    return ((x - mean) / std).astype(np.float32)


def iter_sequence_chunks(
    parquet_file,
    group_idx,
    feature_columns,
    target_columns,
    feature_mean,
    feature_std,
    chunk_size,
    device,
    warmup=99,
    rolling_window=100,
    normalization="causal",
    causal_window=1000,
):
    """
    Yield chunks for one sequence with the chosen normalization applied.
    """
    frame = parquet_file.read_row_group(group_idx).to_pandas()

    x = build_augmented_features(frame, feature_columns, rolling_window)
    y = frame[list(target_columns)].to_numpy(dtype=np.float32, copy=True)

    del frame

    if normalization == "causal":
        x = causal_normalize(x, window=causal_window)

    elif normalization == "global":
        if feature_mean is None or feature_std is None:
            raise ValueError("global normalization requires feature_mean/feature_std")

        mean = np.asarray(feature_mean, dtype=np.float32)
        std = np.maximum(np.asarray(feature_std, dtype=np.float32), 1e-6)

        if x.shape[1] != mean.size or mean.size != std.size:
            raise ValueError(
                f"Feature/scaler mismatch: data={x.shape[1]}, "
                f"mean={mean.size}, std={std.size}"
            )

        x -= mean
        x /= std

    else:
        raise ValueError(f"Unknown normalization mode: {normalization}")

    for start in range(0, len(x), chunk_size):
        end = min(start + chunk_size, len(x))
        valid_start = max(start, warmup)

        mask = np.zeros(end - start, dtype=np.bool_)
        if valid_start < end:
            mask[valid_start - start:] = True

        xb = torch.from_numpy(x[start:end]).unsqueeze(0).to(device)
        yb = torch.from_numpy(y[start:end]).unsqueeze(0).to(device)
        mb = torch.from_numpy(mask).unsqueeze(0).to(device)

        yield xb, yb, mb


def compute_feature_scaler(
    parquet_file,
    feature_columns,
    sample_size=None,
    seed=42,
    rolling_window=100,
    group_indices=None,
):
    """
    Welford-style population mean/std over original + derived features.

    Used in normalization='global' mode.

    If group_indices is provided, those exact row groups are used.
    Otherwise, if sample_size is provided and smaller than the number of
    row groups, a random subset is selected using seed.
    """
    n_groups = parquet_file.num_row_groups

    if group_indices is not None:
        indices = [int(i) for i in group_indices]
    elif sample_size is not None:
        sample_size = int(sample_size)
        if sample_size <= 0:
            indices = []
        elif sample_size >= n_groups:
            indices = list(range(n_groups))
        else:
            rng = np.random.default_rng(seed)
            indices = rng.choice(n_groups, size=sample_size, replace=False).tolist()
    else:
        indices = list(range(n_groups))

    count = 0
    n_features = len(feature_columns) + 1

    mean = np.zeros(n_features, dtype=np.float64)
    m2 = np.zeros(n_features, dtype=np.float64)

    volume_columns = [c for c in feature_columns if c.startswith("i1_v")]
    needed_columns = list(dict.fromkeys(list(feature_columns) + volume_columns))

    for group_idx in indices:
        frame = parquet_file.read_row_group(
            group_idx,
            columns=needed_columns,
        ).to_pandas()

        values = build_augmented_features(
            frame,
            feature_columns,
            rolling_window,
        ).astype(np.float64, copy=False)

        batch_count = values.shape[0]
        batch_mean = values.mean(axis=0)
        batch_m2 = ((values - batch_mean) ** 2).sum(axis=0)

        delta = batch_mean - mean
        total = count + batch_count

        mean += delta * (batch_count / total)
        m2 += batch_m2 + (delta ** 2) * count * batch_count / total
        count = total

        del frame, values

    if count == 0:
        return (
            np.zeros(n_features, dtype=np.float32),
            np.ones(n_features, dtype=np.float32),
            0,
        )

    variance = m2 / max(count, 1)
    std = np.sqrt(np.maximum(variance, 1e-12))

    return mean.astype(np.float32), std.astype(np.float32), count


def masked_huber_and_corr(
    pred,
    target,
    mask,
    delta=1.0,
    corr_weight=0.05,
    metric_clip=2.0,
    eps=1e-8,
):
    """
    Original loss:
      unweighted Huber + chunk-local weighted-correlation proxy.

    Kept for backward compatibility.
    """
    valid = mask.reshape(-1).bool()
    p = pred.reshape(-1, pred.shape[-1])[valid]
    y = target.reshape(-1, target.shape[-1])[valid]

    if p.numel() == 0:
        return pred.sum() * 0.0, 0.0, 0.0

    huber = F.huber_loss(p, y, reduction="mean", delta=delta)

    if corr_weight <= 0 or p.shape[0] < 2:
        return huber, float(huber.detach()), 0.0

    pc = torch.clamp(p, -metric_clip, metric_clip)
    yc = torch.clamp(y, -metric_clip, metric_clip)

    corr_losses = []
    for j in range(p.shape[1]):
        w = torch.abs(yc[:, j]).clamp_min(eps)
        w_sum = w.sum().clamp_min(eps)

        pm = (w * pc[:, j]).sum() / w_sum
        ym = (w * yc[:, j]).sum() / w_sum

        dp = pc[:, j] - pm
        dy = yc[:, j] - ym

        cov = (w * dp * dy).sum() / w_sum
        vp = (w * dp.square()).sum() / w_sum
        vy = (w * dy.square()).sum() / w_sum

        corr = cov / torch.sqrt((vp * vy).clamp_min(eps))
        corr_losses.append(1.0 - corr.clamp(-1.0, 1.0))

    corr_loss = torch.stack(corr_losses).mean()
    total = huber + corr_weight * corr_loss

    return total, float(huber.detach()), float(corr_loss.detach())


def masked_weighted_huber_and_corr(
    pred,
    target,
    mask,
    delta=1.0,
    corr_weight=0.10,
    metric_clip=2.0,
    eps=1e-8,
):
    """
    Metric-aligned loss:
      weighted Huber loss + chunk-local weighted correlation proxy.

    Weighting follows the competition metric:
      w_i = abs(clip(target_i, -2, 2))

    Vectorized across targets for lower Python overhead.
    """
    valid = mask.reshape(-1).bool()
    p = pred.reshape(-1, pred.shape[-1])[valid]
    y = target.reshape(-1, target.shape[-1])[valid]

    if p.numel() == 0:
        return pred.sum() * 0.0, 0.0, 0.0

    # Clip targets to match scoring behavior.
    yc = torch.clamp(y, -metric_clip, metric_clip)

    # ------------------------------------------------------------------
    # Weighted Huber loss
    # ------------------------------------------------------------------
    huber_elem = F.huber_loss(p, yc, reduction="none", delta=delta)

    w = torch.abs(yc)
    w_sum = w.sum(dim=0)

    weighted_huber_per_target = (
        (w * huber_elem).sum(dim=0) / w_sum.clamp_min(eps)
    )

    # If a target has essentially zero weight in this chunk,
    # fall back to unweighted Huber for that target to avoid dead gradients.
    fallback_huber_per_target = huber_elem.mean(dim=0)
    zero_weight = w_sum <= eps

    weighted_huber_per_target = torch.where(
        zero_weight,
        fallback_huber_per_target,
        weighted_huber_per_target,
    )

    huber = weighted_huber_per_target.mean()

    if corr_weight <= 0 or p.shape[0] < 2:
        return huber, float(huber.detach()), 0.0

    # ------------------------------------------------------------------
    # Weighted correlation proxy loss
    # ------------------------------------------------------------------
    pc = torch.clamp(p, -metric_clip, metric_clip)

    raw_w = torch.abs(yc)
    raw_w_sum = raw_w.sum(dim=0)

    w = raw_w.clamp_min(eps)
    w_sum = w.sum(dim=0).clamp_min(eps)

    p_mean = (w * pc).sum(dim=0) / w_sum
    y_mean = (w * yc).sum(dim=0) / w_sum

    dp = pc - p_mean
    dy = yc - y_mean

    cov = (w * dp * dy).sum(dim=0)
    var_p = (w * dp * dp).sum(dim=0)
    var_y = (w * dy * dy).sum(dim=0)

    corr = cov / torch.sqrt((var_p * var_y).clamp_min(eps))
    corr = corr.clamp(-1.0, 1.0)

    corr_loss_per_target = 1.0 - corr

    # If a target has no metric weight in this chunk, do not penalize it.
    corr_loss_per_target = torch.where(
        raw_w_sum <= eps,
        torch.zeros_like(corr_loss_per_target),
        corr_loss_per_target,
    )

    corr_loss = corr_loss_per_target.mean()

    total = huber + corr_weight * corr_loss

    return total, float(huber.detach()), float(corr_loss.detach())