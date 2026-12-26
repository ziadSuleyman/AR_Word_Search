"""Cached straight-alpha BGRA highlights in T2 coordinates."""
import cv2
import numpy as np


class WordOverlay:
    def __init__(self):
        self.key = self.layer = None
        self.colors = {}

    def render(self, grid, hits):
        cells = grid["cells"]
        h, w = grid["warped"].shape[:2]
        words = tuple(dict.fromkeys(hit["word"] for hit in hits))
        paths = tuple((hit["word"], hit["status"],
                       tuple(tuple(np.rint(cells[tuple(pos)]["warped_center"]).astype(int))
                             for pos in match["source_cells"]))
                      for hit in hits if hit["status"] in ("exact", "uncertain", "held")
                      for match in hit["matches"])
        width = max(1, round(.58 * min(h / grid["rows"], w / grid["cols"])))
        key = h, w, width, words, paths
        if key == self.key:
            return self.layer
        layer = np.zeros((h, w, 4), np.uint8)
        self.colors = {}
        for i, word in enumerate(words):
            hsv = np.uint8([[[round(i * 180 / len(words)), 220, 240]]])
            self.colors[word] = tuple(map(int, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]))
        for word, status, points in paths:
            color = (*self.colors[word], 112 if status in ("exact", "held") else 72)
            cv2.line(layer, points[0], points[-1], color, width)
            for end in (points[0], points[-1]):
                cv2.circle(layer, end, width // 2, color, -1)
        self.key, self.layer = key, layer
        return layer


def blend(frame, layer):
    alpha = layer[:, :, 3:] / np.float32(255)
    return np.rint(frame * (1 - alpha) + layer[:, :, :3] * alpha).astype(np.uint8)


class PathMemory:
    """Short display-only grace period for previously exact matches."""

    def __init__(self, seconds=.65):
        self.seconds = seconds
        self.reset()

    def reset(self):
        self.paths = {}
        self.current = []
        self.expiry = None

    def update(self, hits, vote, now):
        self.current = hits
        self.valid_until = now + self.seconds
        for i, hit in enumerate(hits):
            if hit["status"] == "exact":
                self.paths[i] = (now + self.seconds, hit)
            elif i in self.paths:
                _, previous = self.paths[i]
                if hit["status"] != "missing" or any(
                    vote["reliable"][pos] and vote["letters"][pos] != ch
                    for match in previous["matches"]
                    for pos, ch in zip(match["cells"], hit["word"])
                ):
                    del self.paths[i]
        return self.visible(now)

    def visible(self, now):
        self.paths = {i: pair for i, pair in self.paths.items() if pair[0] > now}
        self.expiry = min((end for end, _ in self.paths.values()), default=None)
        if any(h["status"] == "uncertain" for h in self.current) and now < self.valid_until:
            self.expiry = min(self.expiry or self.valid_until, self.valid_until)
        result = []
        for i, hit in enumerate(self.current):
            if i in self.paths and not hit["found"]:
                result.append(dict(self.paths[i][1], status="held"))
            elif hit["found"] and now >= self.valid_until:
                result.append(dict(hit, found=False, matches=[], status="missing"))
            else:
                result.append(hit)
        return result


def draw_status(frame, words, hits, colors, state, fps, *, corners=None,
                debug_lines=(), mask=None):
    """Draw a compact in-frame HUD on the side with more vertical clearance."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    unit = min(w / 1280, h / 720)
    pad, step = max(4, round(18*unit)), max(14, round(36*unit))
    scale = step / 54
    white, muted, accent = (248, 246, 240), (175, 164, 151), (183, 226, 85)

    def label(text, x, y, color, size, room):
        width = cv2.getTextSize(text, font, size, 1)[0][0]
        size *= min(1., max(1, room) / max(1, width))
        cv2.putText(frame, text, (x, y), font, size, color, 1, cv2.LINE_AA)

    statuses = [hit["status"] for hit in hits] if hits else ["pending"] * len(words)
    assert len(statuses) == len(words)
    rows, x = [[]], pad
    for word, status in zip(words, statuses):
        mark = {"held": "~", "uncertain": "?", "ambiguous": "?", "missing": "- "}.get(status, "")
        text = mark + word
        width = cv2.getTextSize(text, font, scale, 1)[0][0] + 2*pad
        if rows[-1] and x + width > w:
            rows.append([])
            x = pad
        rows[-1].append((text, word, status, x))
        x += width

    height = step*(1+len(rows)) + pad//2
    top = corners is not None and h-corners[:,1].max() < height and corners[:,1].min() > h-corners[:,1].max()
    y = 0 if top else h-height
    frame[y:y+height] = (34, 24, 17)
    baseline = y + round(step*.73)
    summary = (f'{state}    {fps:.1f} FPS    |    {statuses.count("exact")}/{len(words)} exact'
               f'    {statuses.count("uncertain")} tentative    {statuses.count("held")} held')
    label(summary, pad, baseline, accent, scale*.88, int(w*.78))
    label('D  DEBUG    Q  EXIT', int(w*.81), baseline, white, scale*.78, int(w*.18))
    for row in rows:
        baseline += step
        for text, word, status, x in row:
            active = status in ("exact", "uncertain", "held")
            color = colors[word] if active else muted
            # Tint the text for contrast while keeping the exact path color below.
            ink = tuple(round(.65*v + .35*255) for v in color) if active else muted
            label(text, x, baseline, ink, scale, w-x-pad)
            if active:
                end = min(w-pad, x+cv2.getTextSize(text,font,scale,1)[0][0])
                cv2.line(frame,(x,baseline+4),(end,baseline+4),color,max(2,step//9))
    if debug_lines:
        if corners is not None:
            pts = np.rint(corners).astype(np.int32)
            cv2.polylines(frame,[pts],True,accent,2)
            for i, point in enumerate(pts):
                cv2.circle(frame,tuple(point),5,accent,-1)
                label(str(i),int(point[0])+6,int(point[1])-5,accent,scale,step)
        dy = 0 if not top else h-step*len(debug_lines)
        frame[dy:dy+step*len(debug_lines), :int(.82*w)] = (34,24,17)
        for i, line in enumerate(debug_lines):
            label(line,pad,dy+int((i+.72)*step),white,scale*.8,int(.8*w))
        if mask is not None:
            ratio = min(.16*w/mask.shape[1], .23*h/mask.shape[0])
            sample = cv2.resize(mask,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_NEAREST)
            mh,mw = sample.shape
            my = h-mh if top else 0
            frame[my:my+mh,w-mw:] = sample[...,None]
    return frame
