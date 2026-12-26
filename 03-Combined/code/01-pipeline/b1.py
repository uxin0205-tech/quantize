"""S16 single-class detection, then two-class score-first integer geometry."""

import torch

from integer_ops import ONE, F, rshift, sigmoid

DETECT = "23.detect_head.one2one_cv"
POSE = "23.pose_head.one2one_cv"
PERSON = 8192
BALL = 9012
BAT = 4916


def person_rows(boxes, scores):
    if scores.shape != (1, boxes.shape[1], 1) or boxes.shape != (1, scores.shape[1], 4):
        raise ValueError("Expected B1 and a single person class")
    mask = scores[0, :, 0] >= PERSON
    conf = scores[0, mask]
    row = torch.cat((boxes[0, mask], conf, torch.zeros_like(conf)), 1)
    return row[conf[:, 0].argsort(descending=True, stable=True)][None]


def chosen(scores):
    if scores.ndim != 3 or scores.shape[0] != 1 or scores.shape[2] != 2:
        raise ValueError("Expected B1 and exactly two BBAT classes")
    count = min(300, scores.shape[1])
    # Preserve both top-k operations in the upstream detector, including tied locations.
    pool = scores.max(-1).values.topk(count).indices
    candidates = scores.gather(1, pool[..., None].expand(-1, -1, 2))
    values, flat = candidates.flatten(1).topk(count)
    labels = (flat[0] & 1).short()
    sites = pool[0, flat[0] >> 1]
    keep = ((labels == 0) & (values[0] >= BALL)) | ((labels == 1) & (values[0] >= BAT))
    return values[0, keep], labels[keep], sites[keep]


def classes(net, z, prefix):
    out = z
    for seq in ("0.0", "0.1", "1.0", "1.1"):
        out = net.cv(prefix + "." + seq, out)
    return net.linear(prefix + ".2", out).flatten(1, 2)


def centers(loc, width, coordinates):
    return torch.stack(coordinates(loc.int(), width), -1) * ONE + ONE // 2


def decode_box(values, center, stride):
    xy = torch.cat((center - values[..., :2], center + values[..., 2:]), -1)
    return rshift(xy * stride, F - 4).clamp(-32768, 32767).short()


def decode_points(values, center, stride, table):
    pts = values.reshape(-1, 2, 3)
    xy = rshift((pts[..., :2] + center[:, None]) * stride, F - 4).clamp(-32768, 32767)
    return torch.cat((xy.short(), sigmoid(pts[..., 2:], table)), -1).flatten(-2)


def dense(net, z, prefix, key):
    return net.linear(key, net.cv(prefix + ".1", net.cv(prefix + ".0", z)))


def people(net, levels, coordinates, development=False):
    boxes = []
    logits = []
    for i, (z, stride) in enumerate(zip(levels, (8, 16, 32), strict=True)):
        n, h, w, _ = z.shape
        prefix = DETECT + "2." + str(i)
        values = dense(net, z, prefix, prefix + ".2").reshape(n, -1, 4)
        idx = torch.arange(h * w, dtype=torch.int32, device=z.device)
        boxes.append(decode_box(values, centers(idx, w, coordinates), stride))
        logits.append(classes(net, z, DETECT + "3." + str(i)))
    score = sigmoid(torch.cat(logits, 1), net.logistic)
    box = torch.cat(boxes, 1)
    if development:
        # Batch several independent images for AP measurement. Zero score rows
        # are discarded before class filtering by the existing COCO evaluator.
        if score.shape[-1] != 1:
            raise ValueError("Use the reduced detector in development")
        conf = score.masked_fill(score < PERSON, 0)
        order = conf[:, :, 0].argsort(dim=1, descending=True, stable=True)
        kept = max(1, int((conf[:, :, 0] > 0).sum(1).max()))
        rows = torch.cat((box, conf, torch.zeros_like(conf)), 2)
        return rows.gather(1, order[:, :kept, None].expand(-1, -1, 6))
    return person_rows(box, score)


def patch(net, z, prefix, key, loc, coordinates):
    """Exact 5x5 receptive field of two padded 3x3 layers and a pointwise layer."""
    h, w = z.shape[1:3]
    x, y = coordinates(loc, w)
    delta = torch.arange(-2, 3, device=z.device)
    yy = y[:, None, None] + delta[None, :, None]
    xx = x[:, None, None] + delta[None, None, :]
    outside = ((yy < 0) | (xx < 0) | (xx >= w) | (yy >= h))[..., None]
    raw = z[0, yy.clamp(0, h - 1), xx.clamp(0, w - 1)].masked_fill(outside, 0)
    first = net.cv(prefix + ".0", raw)
    # An activation outside the original feature map is zero even when a bias exists.
    valid = first[:, 1:4, 1:4].masked_fill(outside[:, 1:4, 1:4], 0)
    center = net.cv(prefix + ".1", valid)[:, 1:2, 1:2]
    return net.linear(key, center).flatten(1)


def geometry(net, levels, values, labels, sites, coordinates, force_dense=False):
    rows = torch.zeros((sites.numel(), 12), dtype=torch.int16, device=sites.device)
    rows[:, 4], rows[:, 5] = values, labels
    offset = 0
    for i, (z, stride) in enumerate(zip(levels, (8, 16, 32), strict=True)):
        _, h, w, _ = z.shape
        take = ((sites >= offset) & (sites < offset + h * w)).nonzero().flatten()
        for points in (False, True):
            group = take[labels[take] == 1] if points else take
            if len(group) == 0:
                continue
            loc = sites[group] - offset
            center = centers(loc, w, coordinates)
            p = POSE + ("4." if points else "2.") + str(i)
            key = POSE + "4_kpts." + str(i) if points else p + ".2"
            if force_dense or 25 * len(group) >= h * w:
                mat = dense(net, z, p, key).flatten(1, 2)[0, loc]
            else:
                mat = patch(net, z, p, key, loc, coordinates)
            if points:
                rows[group, 6:] = decode_points(mat, center, stride, net.logistic)
            else:
                rows[group, :4] = decode_box(mat, center, stride)
        offset += h * w
    return rows[None]


def pose(net, levels, coordinates, force_dense=False):
    logits = [classes(net, z, POSE + "3." + str(i)) for i, z in enumerate(levels)]
    selection = chosen(sigmoid(torch.cat(logits, 1), net.logistic))
    return geometry(net, levels, *selection, coordinates, force_dense)


def forward(net, pixels, coordinates):
    if len(pixels) != 1:
        raise ValueError("One RGB image per call")
    levels = net.trunk(pixels)
    return {
        "detect": people(net, levels, coordinates),
        "pose": pose(net, levels, coordinates),
    }


def check_geometry(net, levels, coordinates):
    # Force both classes and repeated sites even when the synthetic image has no objects.
    offset = 0
    ids = []
    for z in levels:
        h, w = z.shape[1:3]
        ids.extend(
            (
                offset,
                offset + h * w - 1,
                offset + h * w // 2 + w // 2,
                offset + h * w // 2 + w // 2,
            )
        )
        offset += h * w
    sites = torch.tensor(ids, device=z.device, dtype=torch.int64)
    labels = torch.tensor([1, 1, 0, 1] * 3, device=z.device, dtype=torch.int16)
    scores = torch.full_like(labels, 20000)
    reference = geometry(net, levels, scores, labels, sites, coordinates, True)
    trial = geometry(net, levels, scores, labels, sites, coordinates)
    if not torch.equal(reference, trial):
        raise ValueError("Sparse geometry mismatch at edges or repeated sites")
